// Thin C++ TORCH_LIBRARY dispatcher for CuBeans.
//
// Strictly follows the Bean vs. CuBeans architectural boundary:
//   - Contains ZERO CUDA kernels.
//   - Only `dlopen`s upstream Bean-compiled `.so` kernels and calls their
//     `extern "C" int cubeans_launch_<name>(...)` ABI directly on PyTorch's
//     active CUDA stream (`c10::cuda::getCurrentCUDAStream`) with zero Python
//     and zero `ctypes` overhead on the hot path (~2-4 us launch overhead).

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace cubeans {

// ============================================================================
// Compact Bytecode Evaluator for Bean LaunchMeta Grid Expressions
// ============================================================================

enum class OpCode : uint8_t { PUSH_CONST, PUSH_DIM, ADD, SUB, MUL, DIV };

struct GridInstr {
  OpCode op;
  int64_t val;
};

struct GridProg {
  std::vector<GridInstr> code;

  int eval(const int* dims) const {
    if (code.empty()) return 1;
    int64_t stk[32];
    int sp = 0;
    for (const auto& ins : code) {
      switch (ins.op) {
        case OpCode::PUSH_CONST: stk[sp++] = ins.val; break;
        case OpCode::PUSH_DIM:   stk[sp++] = dims[ins.val]; break;
        case OpCode::ADD:        stk[sp - 2] += stk[sp - 1]; --sp; break;
        case OpCode::SUB:        stk[sp - 2] -= stk[sp - 1]; --sp; break;
        case OpCode::MUL:        stk[sp - 2] *= stk[sp - 1]; --sp; break;
        case OpCode::DIV:        stk[sp - 2] = (stk[sp - 1] != 0) ? (stk[sp - 2] / stk[sp - 1]) : 1; --sp; break;
      }
    }
    int64_t res = (sp > 0) ? stk[sp - 1] : 1;
    return res < 1 ? 1 : static_cast<int>(res);
  }
};

struct ExprParser {
  const std::string& s;
  size_t pos = 0;
  const std::vector<std::string>& dim_names;
  std::vector<GridInstr> out;

  void skip_ws() {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
  }

  void parse_expr() {
    parse_term();
    while (true) {
      skip_ws();
      if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
        char c = s[pos++];
        parse_term();
        out.push_back({c == '+' ? OpCode::ADD : OpCode::SUB, 0});
      } else {
        break;
      }
    }
  }

  void parse_term() {
    parse_factor();
    while (true) {
      skip_ws();
      if (pos < s.size() && (s[pos] == '*' || s[pos] == '/')) {
        char c = s[pos++];
        if (c == '/' && pos < s.size() && s[pos] == '/') ++pos; // support '//'
        parse_factor();
        out.push_back({c == '*' ? OpCode::MUL : OpCode::DIV, 0});
      } else {
        break;
      }
    }
  }

  void parse_factor() {
    skip_ws();
    if (pos >= s.size()) return;
    if (s[pos] == '(') {
      ++pos;
      parse_expr();
      skip_ws();
      if (pos < s.size() && s[pos] == ')') ++pos;
      return;
    }
    if (s[pos] >= '0' && s[pos] <= '9') {
      int64_t v = 0;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        v = v * 10 + (s[pos++] - '0');
      }
      out.push_back({OpCode::PUSH_CONST, v});
      return;
    }
    // Identifier (dim name)
    size_t start = pos;
    while (pos < s.size() && (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_')) ++pos;
    std::string ident = s.substr(start, pos - start);
    for (size_t i = 0; i < dim_names.size(); ++i) {
      if (dim_names[i] == ident) {
        out.push_back({OpCode::PUSH_DIM, static_cast<int64_t>(i)});
        return;
      }
    }
    throw std::runtime_error("Unknown dim '" + ident + "' in grid expr '" + s + "'");
  }
};

static GridProg compile_grid_prog(const std::string& expr, const std::vector<std::string>& dim_names) {
  ExprParser p{expr, 0, dim_names, {}};
  p.parse_expr();
  return GridProg{std::move(p.out)};
}

// ============================================================================
// Flat O(1) Kernel Registry (No Mutex, No Hash Map on Hot Path)
// ============================================================================

enum OpId : int {
  OP_RMSNORM_FWD = 0,
  OP_RMSNORM_BWD = 1,
  OP_LAYERNORM_FWD = 2,
  OP_LAYERNORM_BWD = 3,
  OP_RES_RMSNORM_FWD = 4,
  OP_RES_RMSNORM_BWD = 5,
  OP_SWIGLU_FWD = 6,
  OP_SWIGLU_BWD = 7,
  OP_GEGLU_FWD = 8,
  OP_GEGLU_BWD = 9,
  OP_ROPE_FWD = 10,
  OP_ROPE_BWD = 11,
  OP_SOFTMAX_FWD = 12,
  OP_SOFTMAX_BWD = 13,
  OP_CE_FWD = 14,
  OP_CE_BWD = 15,
  OP_FLASH_ATTN_D64_ROW = 16,
  OP_FLASH_ATTN_D64_GQA = 17,
  OP_FLASH_ATTN_D128_ROW = 18,
  OP_FLASH_ATTN_D128_GQA = 19,
  OP_FLEX_WIN_D64 = 20,
  OP_FLEX_WIN_D128 = 21,
  OP_FP8_QUANT = 22,
  OP_RES_RMSNORM_FP8_QUANT = 23,
  OP_FLEX_SINKWIN_D64 = 24,
  OP_FLEX_SINKWIN_D128 = 25,
  OP_GEMM_RES_BF16 = 26,
  OP_GEMM_SILU_BF16 = 27,
  OP_FP8_GEMM = 28,
  OP_LIN_REC_SCAN = 29,
  OP_GRN_DECAY_SCAN = 30,
  OP_ADAMW_STEP = 31,
  OP_COUNT = 32
};

static constexpr int NUM_DTYPES = 3; // 0=bf16, 1=f16, 2=f32
static constexpr int MAX_SLOTS = OP_COUNT * NUM_DTYPES;

static inline int dtype_code(at::ScalarType st) {
  switch (st) {
    case at::kBFloat16: return 0;
    case at::kHalf:     return 1;
    case at::kFloat:    return 2;
    default:            return -1;
  }
}

static inline const char* dtype_name(int dt) {
  switch (dt) {
    case 0: return "bf16";
    case 1: return "f16";
    case 2: return "f32";
    default: return "unknown";
  }
}

struct KernelSlot {
  std::shared_ptr<void> lib;
  void* fn = nullptr;
  GridProg gx;
  GridProg gy;
  GridProg gz;
};

using HintDims = std::vector<int64_t>;
using SlotPtr = std::shared_ptr<const KernelSlot>;

// A null slot has not been loaded yet. A non-null slot with no function
// records a failed lookup for that shape only. All unseen shapes share the
// fallback slot, so dynamic sequence lengths do not grow the native cache.
struct SlotTable {
  SlotPtr fallback;
  std::map<HintDims, SlotPtr> variants;
};

using TablePtr = std::shared_ptr<const SlotTable>;
// Different CUDA devices can require different binaries for the same op and dtype.
static std::map<int, std::array<TablePtr, MAX_SLOTS>> g_slots;
static std::atomic<uint64_t> g_slot_generation{1};
static std::mutex g_reg_mu;
static py::object* g_loader_cb = nullptr;

static inline int slot_index(int op_id, int dt) {
  return op_id * NUM_DTYPES + dt;
}

static SlotPtr read_slot(int idx, const HintDims& dims, int device) {
  // Avoid taking the publication mutex on every GPU launch. Each thread
  // only refreshes its immutable view after a registration or cache clear.
  struct View {
    uint64_t generation = 0;
    int device = -1;
    TablePtr table;
  };
  static thread_local View views[MAX_SLOTS];
  auto& view = views[idx];
  const auto generation = g_slot_generation.load(std::memory_order_acquire);
  if (__builtin_expect(view.generation != generation || view.device != device, 0)) {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    view.table = g_slots[device][idx];
    view.device = device;
    view.generation = generation;
  }
  const auto& table = view.table;
  if (!table) return nullptr;
  if (table->variants.empty()) return table->fallback;
  auto it = table->variants.find(dims);
  return it == table->variants.end() ? table->fallback : it->second;
}

// Publish immutable slots. Readers retain the grid program for the duration
// of their launch even if another thread clears or replaces the table.
static void publish_slot(
    int idx, SlotPtr slot, const HintDims& dims, const std::vector<HintDims>& variants, int device) {
  std::lock_guard<std::mutex> lk(g_reg_mu);
  auto& old = g_slots[device][idx];
  auto table = old ? std::make_shared<SlotTable>(*old) : std::make_shared<SlotTable>();
  if (!old) {
    for (const auto& shape : variants) table->variants.emplace(shape, nullptr);
  }
  auto it = table->variants.find(dims);
  (it == table->variants.end() ? table->fallback : it->second) = std::move(slot);
  old = std::move(table);
  g_slot_generation.fetch_add(1, std::memory_order_release);
}

static void register_kernel(
    int op_id,
    int dt,
    const std::string& so_path,
    const std::string& symbol,
    const std::string& gx_expr,
    const std::string& gy_expr,
    const std::string& gz_expr,
    const std::vector<std::string>& dim_names,
    const HintDims& dims,
    const std::vector<HintDims>& variants,
    int device) {
  if (op_id < 0 || op_id >= OP_COUNT || dt < 0 || dt >= NUM_DTYPES) {
    throw std::runtime_error("Invalid op_id or dtype_code");
  }
  auto slot = std::make_shared<KernelSlot>();
  slot->gx = compile_grid_prog(gx_expr, dim_names);
  slot->gy = compile_grid_prog(gy_expr, dim_names);
  slot->gz = compile_grid_prog(gz_expr, dim_names);
  void* lib = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    throw std::runtime_error(std::string("dlopen failed for ") + so_path + ": " + dlerror());
  }
  void* fn = dlsym(lib, symbol.c_str());
  if (!fn) {
    const char* error = dlerror();
    std::string detail = error ? error : "null symbol";
    dlclose(lib);
    throw std::runtime_error(std::string("dlsym failed for ") + symbol + ": " + detail);
  }
  slot->lib = std::shared_ptr<void>(lib, dlclose);
  slot->fn = fn;
  publish_slot(slot_index(op_id, dt), slot, dims, variants, device);
}

static void mark_slot_failed(
    int op_id, int dt, const HintDims& dims, const std::vector<HintDims>& variants, int device) {
  if (op_id < 0 || op_id >= OP_COUNT || dt < 0 || dt >= NUM_DTYPES) return;
  publish_slot(slot_index(op_id, dt), std::make_shared<KernelSlot>(), dims, variants, device);
}

static void clear_kernels() {
  std::lock_guard<std::mutex> lk(g_reg_mu);
  g_slots.clear();
  g_slot_generation.fetch_add(1, std::memory_order_release);
}

static void set_loader_callback(py::object cb) {
  std::lock_guard<std::mutex> lk(g_reg_mu);
  if (g_loader_cb) {
    delete g_loader_cb;
    g_loader_cb = nullptr;
  }
  if (!cb.is_none()) {
    g_loader_cb = new py::object(std::move(cb));
  }
}

static void shutdown_runtime();

// Only cold lookups acquire the GIL. Recheck after waiting for another loader.
static inline SlotPtr get_slot(int op_id, int dt, const HintDims& hint_dims, int device) {
  if (dt < 0 || dt >= NUM_DTYPES) return nullptr;
  const int idx = slot_index(op_id, dt);
  auto slot = read_slot(idx, hint_dims, device);
  if (__builtin_expect(slot != nullptr, 1)) {
    if (!slot->fn) return nullptr;
    return slot;
  }

  py::gil_scoped_acquire gil;
  slot = read_slot(idx, hint_dims, device);
  if (!slot) {
    if (g_loader_cb && !g_loader_cb->is_none()) {
      (*g_loader_cb)(op_id, dt, dtype_name(dt), hint_dims, device);
    } else {
      mark_slot_failed(op_id, dt, hint_dims, {}, device);
    }
    slot = read_slot(idx, hint_dims, device);
  }
  if (slot && !slot->fn) return nullptr;
  return slot;
}

static inline at::Tensor ensure_contig_dtype(const at::Tensor& t, at::ScalarType st) {
  if (__builtin_expect(t.scalar_type() == st && t.is_contiguous(), 1)) return t;
  if (t.scalar_type() == st) return t.contiguous();
  return t.to(st).contiguous();
}

static inline at::Tensor ensure_contig(const at::Tensor& t) {
  return __builtin_expect(t.is_contiguous(), 1) ? t : t.contiguous();
}

static inline void check_launch(int rc, const char* name) {
  if (__builtin_expect(rc != 0, 0)) {
    throw std::runtime_error(std::string("CuBeans CUDA kernel launch failed in ") + name + " with error " + std::to_string(rc));
  }
}

// Cached float32 head_scale tensors for FlashAttention (zero alloc on hot path)
struct HeadScaleKey {
  int device;
  int64_t H;
  uint32_t scale_bits;
  bool operator==(const HeadScaleKey& o) const {
    return device == o.device && H == o.H && scale_bits == o.scale_bits;
  }
};
struct HeadScaleHash {
  size_t operator()(const HeadScaleKey& k) const {
    return (static_cast<size_t>(k.device) << 40) ^ (static_cast<size_t>(k.H) << 16) ^ k.scale_bits;
  }
};
static std::unordered_map<HeadScaleKey, at::Tensor, HeadScaleHash>* g_head_scale_cache =
    new std::unordered_map<HeadScaleKey, at::Tensor, HeadScaleHash>();
static std::unordered_map<HeadScaleKey, at::Tensor, HeadScaleHash>* g_zero_buf_cache =
    new std::unordered_map<HeadScaleKey, at::Tensor, HeadScaleHash>();
static std::mutex g_hs_mu;

static void shutdown_runtime() {
  {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    if (g_loader_cb) {
      delete g_loader_cb;
      g_loader_cb = nullptr;
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_hs_mu);
    if (g_head_scale_cache) {
      g_head_scale_cache->clear();
    }
    if (g_zero_buf_cache) {
      g_zero_buf_cache->clear();
    }
  }
}

static at::Tensor get_zero_vec_tensor(const at::Device& dev, int64_t N, at::ScalarType st) {
  HeadScaleKey key{dev.index(), N, static_cast<uint32_t>(st)};
  std::lock_guard<std::mutex> lk(g_hs_mu);
  auto it = g_zero_buf_cache->find(key);
  if (__builtin_expect(it != g_zero_buf_cache->end(), 1)) return it->second;
  auto t = at::zeros({N}, at::TensorOptions().dtype(st).device(dev));
  g_zero_buf_cache->emplace(key, t);
  return t;
}

static at::Tensor get_head_scale_tensor(const at::Device& dev, int64_t H, float scale) {
  uint32_t bits = 0;
  std::memcpy(&bits, &scale, sizeof(float));
  HeadScaleKey key{dev.index(), H, bits};
  std::lock_guard<std::mutex> lk(g_hs_mu);
  auto it = g_head_scale_cache->find(key);
  if (__builtin_expect(it != g_head_scale_cache->end(), 1)) return it->second;
  auto t = at::full({H}, scale, at::TensorOptions().dtype(at::kFloat).device(dev));
  g_head_scale_cache->emplace(key, t);
  return t;
}

// ============================================================================
// Bean C Launcher Function Pointer Types (Exact Match to jit.py Shim)
// ============================================================================

using FnRmsFwd = int (*)(void*, void*, float, float, void*, void*, int, int, int, int, int, void*);
using FnRmsBwd = int (*)(void*, void*, void*, void*, float, void*, void*, int, int, int, int, int, void*);
using FnLnFwd = int (*)(void*, void*, void*, float, void*, int, int, int, int, int, void*);
using FnLnBwd = int (*)(void*, void*, void*, float, void*, void*, void*, int, int, int, int, int, void*);
using FnResRmsFwd = int (*)(void*, void*, void*, float, float, void*, void*, void*, int, int, int, int, int, void*);
using FnResRmsBwd = int (*)(void*, void*, void*, void*, void*, float, void*, void*, void*, int, int, int, int, int, void*);
using FnGluFwd = int (*)(void*, void*, void*, int, int, int, int, int, void*);
using FnGluBwd = int (*)(void*, void*, void*, void*, void*, int, int, int, int, int, void*);
using FnRope = int (*)(void*, void*, void*, void*, int, int, int, int, int, int, void*);
using FnSoftmaxFwd = int (*)(void*, float, int, void*, int, int, int, int, int, void*);
using FnSoftmaxBwd = int (*)(void*, void*, float, int, void*, int, int, int, int, int, void*);
using FnCeFwd = int (*)(void*, void*, float, float, float, int, void*, void*, int, int, int, int, int, void*);
using FnCeBwd = int (*)(void*, void*, void*, void*, float, float, float, int, void*, int, int, int, int, int, void*);
using FnFlashFwd = int (*)(void*, void*, void*, void*, int, int, void*, void*, int, int, int, int, int, int, int, int, int, void*);
using FnFlexWinFwd = int (*)(void*, void*, void*, float, float, int, int, void*, int, int, int, int, int, int, int, int, int, void*);
using FnFp8Quant = int (*)(void*, float, void*, void*, int, int, int, int, int, void*);
using FnResRmsFp8 = int (*)(void*, void*, void*, float, float, float, float, void*, void*, void*, int, int, int, int, int, void*);
using FnFlexSinkWinFwd = int (*)(void*, void*, void*, float, float, int, int, int, void*, int, int, int, int, int, int, int, int, int, void*);
using FnDenseGemmEpi = int (*)(void*, void*, void*, void*, float, float, float, int, void*, int, int, int, int, int, int, void*);
using FnFp8Gemm = int (*)(void*, void*, void*, void*, void*, float, void*, int, int, int, int, int, int, void*);
using FnScan3D = int (*)(void*, void*, void*, int, int, int, int, int, int, void*);
using FnAdamW = int (*)(void*, void*, void*, void*, float, float, float, float, float, float, float, void*, void*, void*, int, int, int, int, void*);

// ============================================================================
// 1. RMSNorm (Fwd + Bwd)
// ============================================================================

static std::tuple<at::Tensor, at::Tensor> rmsnorm_fwd_cuda(
    const at::Tensor& x, const at::Tensor& weight, double eps, double weight_offset) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, D});
  int64_t R = x2.size(0);
  auto w = ensure_contig_dtype(weight, x2.scalar_type());
  int dt = dtype_code(x2.scalar_type());
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_RMSNORM_FWD, dt, {R, D}, guard.current_device().index())) {
      auto y = at::empty_like(x2);
      auto rstd = at::empty({R}, x2.options());
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnRmsFwd>(s->fn)(
          x2.data_ptr(), w.data_ptr(), static_cast<float>(eps), static_cast<float>(weight_offset),
          y.data_ptr(), rstd.data_ptr(), dims[0], dims[1],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "rmsnorm_fwd");
      return {y.view(orig_sizes), rstd};
    }
  }
  auto xf = x2.to(at::kFloat);
  auto rstd_f = at::rsqrt(xf.pow(2).mean(-1, true) + eps);
  auto y = (xf * rstd_f * (weight.to(at::kFloat) + weight_offset)).to(x2.scalar_type());
  return {y.view(orig_sizes), rstd_f.squeeze(-1).to(x2.scalar_type())};
}

static std::tuple<at::Tensor, at::Tensor> rmsnorm_fwd_meta(
    const at::Tensor& x, const at::Tensor& /*weight*/, double /*eps*/, double /*weight_offset*/) {
  c10::SymInt R = x.sym_numel() / x.sym_size(-1);
  return {at::empty_like(x, at::MemoryFormat::Contiguous), x.new_empty_symint({R})};
}

static std::tuple<at::Tensor, at::Tensor> rmsnorm_fwd_cpu(
    const at::Tensor& x, const at::Tensor& weight, double eps, double weight_offset) {
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = x.contiguous().view({-1, D});
  auto xf = x2.to(at::kFloat);
  auto rstd_f = at::rsqrt(xf.pow(2).mean(-1, true) + eps);
  auto y = (xf * rstd_f * (weight.to(at::kFloat) + weight_offset)).to(x2.scalar_type());
  return {y.view(orig_sizes), rstd_f.squeeze(-1).to(x2.scalar_type())};
}

static std::tuple<at::Tensor, at::Tensor> rmsnorm_bwd_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& dy,
    const at::Tensor& rstd, double weight_offset) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, D});
  auto st = x2.scalar_type();
  auto dy2 = ensure_contig_dtype(dy, st).view({-1, D});
  auto w = ensure_contig_dtype(weight, st);
  auto rs = ensure_contig_dtype(rstd, st).view({-1});
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_RMSNORM_BWD, dt, {R, D}, guard.current_device().index())) {
      auto dx = at::empty_like(x2);
      auto dw_f32 = at::empty({D}, x2.options().dtype(at::kFloat));
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnRmsBwd>(s->fn)(
          x2.data_ptr(), w.data_ptr(), dy2.data_ptr(), rs.data_ptr(),
          static_cast<float>(weight_offset), dx.data_ptr(), dw_f32.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "rmsnorm_bwd");
      auto dw = (weight.scalar_type() == at::kFloat) ? dw_f32 : dw_f32.to(weight.scalar_type());
      return {dx.view(orig_sizes), dw};
    }
  }
  auto xf = x2.to(at::kFloat), wf = weight.to(at::kFloat) + weight_offset, dyf = dy2.to(at::kFloat);
  auto rsf = rs.to(at::kFloat).unsqueeze(-1);
  auto x_hat = xf * rsf;
  auto dw = (dyf * x_hat).sum(0);
  auto m = (dyf * wf * x_hat).mean(-1, true);
  auto dx = (dyf * wf - x_hat * m) * rsf;
  return {dx.view(orig_sizes).to(x.scalar_type()), dw.to(weight.scalar_type())};
}

static std::tuple<at::Tensor, at::Tensor> rmsnorm_bwd_meta(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor&, const at::Tensor&, double) {
  return {at::empty_like(x, at::MemoryFormat::Contiguous), at::empty_like(weight, at::MemoryFormat::Contiguous)};
}

static std::tuple<at::Tensor, at::Tensor> rmsnorm_bwd_cpu(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& dy,
    const at::Tensor& rstd, double weight_offset) {
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto xf = x.contiguous().view({-1, D}).to(at::kFloat);
  auto dyf = dy.contiguous().view({-1, D}).to(at::kFloat);
  auto wf = weight.to(at::kFloat) + weight_offset;
  auto rsf = rstd.contiguous().view({-1}).to(at::kFloat).unsqueeze(-1);
  auto x_hat = xf * rsf;
  auto dw = (dyf * x_hat).sum(0);
  auto m = (dyf * wf * x_hat).mean(-1, true);
  auto dx = (dyf * wf - x_hat * m) * rsf;
  return {dx.view(orig_sizes).to(x.scalar_type()), dw.to(weight.scalar_type())};
}

// ============================================================================
// 2. LayerNorm (Fwd + Bwd)
// ============================================================================

static at::Tensor layernorm_fwd_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias, double eps) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, D});
  auto st = x2.scalar_type();
  auto w = ensure_contig_dtype(weight, st);
  auto b = ensure_contig_dtype(bias, st);
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_LAYERNORM_FWD, dt, {R, D}, guard.current_device().index())) {
      auto y = at::empty_like(x2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnLnFwd>(s->fn)(
          x2.data_ptr(), w.data_ptr(), b.data_ptr(), static_cast<float>(eps), y.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "layernorm_fwd");
      return y.view(orig_sizes);
    }
  }
  return at::layer_norm(x.to(at::kFloat), {D}, weight.to(at::kFloat), bias.to(at::kFloat), eps).to(st);
}

static at::Tensor layernorm_fwd_meta(const at::Tensor& x, const at::Tensor&, const at::Tensor&, double) {
  return at::empty_like(x, at::MemoryFormat::Contiguous);
}

static at::Tensor layernorm_fwd_cpu(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias, double eps) {
  int64_t D = x.size(-1);
  return at::layer_norm(x.to(at::kFloat), {D}, weight.to(at::kFloat), bias.to(at::kFloat), eps).to(x.scalar_type());
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> layernorm_bwd_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& dy, double eps) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, D});
  auto st = x2.scalar_type();
  auto dy2 = ensure_contig_dtype(dy, st).view({-1, D});
  auto w = ensure_contig_dtype(weight, st);
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_LAYERNORM_BWD, dt, {R, D}, guard.current_device().index())) {
      auto dx = at::empty_like(x2);
      auto dw_f32 = at::empty({D}, x2.options().dtype(at::kFloat));
      auto db_f32 = at::empty({D}, x2.options().dtype(at::kFloat));
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnLnBwd>(s->fn)(
          x2.data_ptr(), w.data_ptr(), dy2.data_ptr(), static_cast<float>(eps),
          dx.data_ptr(), dw_f32.data_ptr(), db_f32.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "layernorm_bwd");
      auto wt = weight.scalar_type();
      return {dx.view(orig_sizes), wt == at::kFloat ? dw_f32 : dw_f32.to(wt), wt == at::kFloat ? db_f32 : db_f32.to(wt)};
    }
  }
  auto xf = x2.to(at::kFloat), wf = weight.to(at::kFloat), dyf = dy2.to(at::kFloat);
  auto mean = xf.mean(-1, true);
  auto var = (xf - mean).pow(2).mean(-1, true);
  auto rstd = at::rsqrt(var + eps);
  auto x_hat = (xf - mean) * rstd;
  auto dw = (dyf * x_hat).sum(0);
  auto db = dyf.sum(0);
  auto dyw = dyf * wf;
  auto dx = (dyw - dyw.mean(-1, true) - x_hat * (dyw * x_hat).mean(-1, true)) * rstd;
  return {dx.view(orig_sizes).to(st), dw.to(weight.scalar_type()), db.to(weight.scalar_type())};
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> layernorm_bwd_meta(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor&, double) {
  return {
      at::empty_like(x, at::MemoryFormat::Contiguous),
      at::empty_like(weight, at::MemoryFormat::Contiguous),
      at::empty_like(weight, at::MemoryFormat::Contiguous),
  };
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> layernorm_bwd_cpu(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& dy, double eps) {
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto xf = x.contiguous().view({-1, D}).to(at::kFloat);
  auto dyf = dy.contiguous().view({-1, D}).to(at::kFloat);
  auto wf = weight.to(at::kFloat);
  auto mean = xf.mean(-1, true);
  auto rstd = at::rsqrt((xf - mean).pow(2).mean(-1, true) + eps);
  auto x_hat = (xf - mean) * rstd;
  auto dw = (dyf * x_hat).sum(0);
  auto db = dyf.sum(0);
  auto dyw = dyf * wf;
  auto dx = (dyw - dyw.mean(-1, true) - x_hat * (dyw * x_hat).mean(-1, true)) * rstd;
  return {dx.view(orig_sizes).to(x.scalar_type()), dw.to(weight.scalar_type()), db.to(weight.scalar_type())};
}

// ============================================================================
// 3. Fused Residual + RMSNorm (1-pass training with saved Rstd!)
// ============================================================================

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_fwd_cuda(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
    double eps, double weight_offset) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, D});
  auto st = x2.scalar_type();
  auto r2 = ensure_contig_dtype(residual, st).view({-1, D});
  auto w = ensure_contig_dtype(weight, st);
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_RES_RMSNORM_FWD, dt, {R, D}, guard.current_device().index())) {
      auto y = at::empty_like(x2);
      auto h = at::empty_like(x2);
      auto rstd = at::empty({R}, x2.options());
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnResRmsFwd>(s->fn)(
          x2.data_ptr(), r2.data_ptr(), w.data_ptr(),
          static_cast<float>(eps), static_cast<float>(weight_offset),
          y.data_ptr(), h.data_ptr(), rstd.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "residual_rmsnorm_fwd");
      return {y.view(orig_sizes), h.view(orig_sizes), rstd};
    }
  }
  auto hf = x2.to(at::kFloat) + r2.to(at::kFloat);
  auto rstd_f = at::rsqrt(hf.pow(2).mean(-1, true) + eps);
  auto y = (hf * rstd_f * (weight.to(at::kFloat) + weight_offset)).to(st);
  return {y.view(orig_sizes), hf.to(st).view(orig_sizes), rstd_f.squeeze(-1).to(st)};
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_fwd_meta(
    const at::Tensor& x, const at::Tensor&, const at::Tensor&, double, double) {
  c10::SymInt R = x.sym_numel() / x.sym_size(-1);
  return {
      at::empty_like(x, at::MemoryFormat::Contiguous),
      at::empty_like(x, at::MemoryFormat::Contiguous),
      x.new_empty_symint({R}),
  };
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_fwd_cpu(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
    double eps, double weight_offset) {
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto hf = x.contiguous().view({-1, D}).to(at::kFloat) + residual.contiguous().view({-1, D}).to(at::kFloat);
  auto rstd_f = at::rsqrt(hf.pow(2).mean(-1, true) + eps);
  auto y = (hf * rstd_f * (weight.to(at::kFloat) + weight_offset)).to(x.scalar_type());
  return {y.view(orig_sizes), hf.to(x.scalar_type()).view(orig_sizes), rstd_f.squeeze(-1).to(x.scalar_type())};
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_bwd_cuda(
    const at::Tensor& h, const at::Tensor& weight, const at::Tensor& dy,
    const at::Tensor& dh_next, const at::Tensor& rstd, double weight_offset) {
  c10::cuda::CUDAGuard guard(h.device());
  auto orig_sizes = h.sizes();
  int64_t D = orig_sizes.back();
  auto h2 = ensure_contig(h).view({-1, D});
  auto st = h2.scalar_type();
  auto dy2 = ensure_contig_dtype(dy, st).view({-1, D});
  auto dh2 = ensure_contig_dtype(dh_next, st).view({-1, D});
  auto w = ensure_contig_dtype(weight, st);
  auto rs = ensure_contig_dtype(rstd, st).view({-1});
  int64_t R = h2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_RES_RMSNORM_BWD, dt, {R, D}, guard.current_device().index())) {
      auto dx = at::empty_like(h2);
      auto dres = at::empty_like(h2);
      auto dw_f32 = at::empty({D}, h2.options().dtype(at::kFloat));
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(h.get_device()).stream();
      int rc = reinterpret_cast<FnResRmsBwd>(s->fn)(
          h2.data_ptr(), w.data_ptr(), dy2.data_ptr(), dh2.data_ptr(), rs.data_ptr(),
          static_cast<float>(weight_offset), dx.data_ptr(), dres.data_ptr(), dw_f32.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "residual_rmsnorm_bwd");
      auto dw = (weight.scalar_type() == at::kFloat) ? dw_f32 : dw_f32.to(weight.scalar_type());
      return {dx.view(orig_sizes), dres.view(orig_sizes), dw};
    }
  }
  auto hf = h2.to(at::kFloat), wf = weight.to(at::kFloat) + weight_offset;
  auto dyf = dy2.to(at::kFloat), dhf = dh2.to(at::kFloat), rsf = rs.to(at::kFloat).unsqueeze(-1);
  auto x_hat = hf * rsf;
  auto dw = (dyf * x_hat).sum(0);
  auto m = (dyf * wf * x_hat).mean(-1, true);
  auto dh = ((dyf * wf - x_hat * m) * rsf + dhf).to(st).view(orig_sizes);
  return {dh, dh, dw.to(weight.scalar_type())};
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_bwd_meta(
    const at::Tensor& h, const at::Tensor& weight, const at::Tensor&, const at::Tensor&, const at::Tensor&, double) {
  return {
      at::empty_like(h, at::MemoryFormat::Contiguous),
      at::empty_like(h, at::MemoryFormat::Contiguous),
      at::empty_like(weight, at::MemoryFormat::Contiguous),
  };
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_bwd_cpu(
    const at::Tensor& h, const at::Tensor& weight, const at::Tensor& dy,
    const at::Tensor& dh_next, const at::Tensor& rstd, double weight_offset) {
  auto orig_sizes = h.sizes();
  int64_t D = orig_sizes.back();
  auto hf = h.contiguous().view({-1, D}).to(at::kFloat);
  auto dyf = dy.contiguous().view({-1, D}).to(at::kFloat);
  auto dhf = dh_next.contiguous().view({-1, D}).to(at::kFloat);
  auto wf = weight.to(at::kFloat) + weight_offset;
  auto rsf = rstd.contiguous().view({-1}).to(at::kFloat).unsqueeze(-1);
  auto x_hat = hf * rsf;
  auto dw = (dyf * x_hat).sum(0);
  auto m = (dyf * wf * x_hat).mean(-1, true);
  auto dh = ((dyf * wf - x_hat * m) * rsf + dhf).to(h.scalar_type()).view(orig_sizes);
  return {dh, dh, dw.to(weight.scalar_type())};
}

// ============================================================================
// 4. SwiGLU & GeGLU (Fwd + Bwd)
// ============================================================================

static at::Tensor swiglu_fwd_cuda(const at::Tensor& gate, const at::Tensor& up) {
  c10::cuda::CUDAGuard guard(gate.device());
  auto orig_sizes = gate.sizes();
  int64_t D = orig_sizes.back();
  auto g2 = ensure_contig(gate).view({-1, D});
  auto st = g2.scalar_type();
  auto u2 = ensure_contig_dtype(up, st).view({-1, D});
  int64_t R = g2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_SWIGLU_FWD, dt, {R, D}, guard.current_device().index())) {
      auto y = at::empty_like(g2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(gate.get_device()).stream();
      int rc = reinterpret_cast<FnGluFwd>(s->fn)(
          g2.data_ptr(), u2.data_ptr(), y.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "swiglu_fwd");
      return y.view(orig_sizes);
    }
  }
  return (at::silu(gate.to(at::kFloat)) * up.to(at::kFloat)).to(st);
}

static at::Tensor swiglu_fwd_meta(const at::Tensor& gate, const at::Tensor&) {
  return at::empty_like(gate, at::MemoryFormat::Contiguous);
}

static at::Tensor swiglu_fwd_cpu(const at::Tensor& gate, const at::Tensor& up) {
  return (at::silu(gate.to(at::kFloat)) * up.to(at::kFloat)).to(gate.scalar_type());
}

static std::tuple<at::Tensor, at::Tensor> swiglu_bwd_cuda(
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor& dy) {
  c10::cuda::CUDAGuard guard(gate.device());
  auto orig_sizes = gate.sizes();
  int64_t D = orig_sizes.back();
  auto g2 = ensure_contig(gate).view({-1, D});
  auto st = g2.scalar_type();
  auto u2 = ensure_contig_dtype(up, st).view({-1, D});
  auto dy2 = ensure_contig_dtype(dy, st).view({-1, D});
  int64_t R = g2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_SWIGLU_BWD, dt, {R, D}, guard.current_device().index())) {
      auto dg = at::empty_like(g2);
      auto du = at::empty_like(u2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(gate.get_device()).stream();
      int rc = reinterpret_cast<FnGluBwd>(s->fn)(
          g2.data_ptr(), u2.data_ptr(), dy2.data_ptr(), dg.data_ptr(), du.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "swiglu_bwd");
      return {dg.view(orig_sizes), du.view(orig_sizes)};
    }
  }
  auto gf = g2.to(at::kFloat), uf = u2.to(at::kFloat), dyf = dy2.to(at::kFloat);
  auto sig = at::sigmoid(gf);
  auto silu = gf * sig;
  auto du = (dyf * silu).to(up.scalar_type()).view(orig_sizes);
  auto dg = (dyf * uf * (sig + silu * (1.0 - sig))).to(st).view(orig_sizes);
  return {dg, du};
}

static std::tuple<at::Tensor, at::Tensor> swiglu_bwd_meta(
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor&) {
  return {at::empty_like(gate, at::MemoryFormat::Contiguous), at::empty_like(up, at::MemoryFormat::Contiguous)};
}

static std::tuple<at::Tensor, at::Tensor> swiglu_bwd_cpu(
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor& dy) {
  auto gf = gate.to(at::kFloat), uf = up.to(at::kFloat), dyf = dy.to(at::kFloat);
  auto sig = at::sigmoid(gf);
  auto silu = gf * sig;
  return {(dyf * uf * (sig + silu * (1.0 - sig))).to(gate.scalar_type()), (dyf * silu).to(up.scalar_type())};
}

static at::Tensor geglu_fwd_cuda(const at::Tensor& gate, const at::Tensor& up) {
  c10::cuda::CUDAGuard guard(gate.device());
  auto orig_sizes = gate.sizes();
  int64_t D = orig_sizes.back();
  auto g2 = ensure_contig(gate).view({-1, D});
  auto st = g2.scalar_type();
  auto u2 = ensure_contig_dtype(up, st).view({-1, D});
  int64_t R = g2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_GEGLU_FWD, dt, {R, D}, guard.current_device().index())) {
      auto y = at::empty_like(g2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(gate.get_device()).stream();
      int rc = reinterpret_cast<FnGluFwd>(s->fn)(
          g2.data_ptr(), u2.data_ptr(), y.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "geglu_fwd");
      return y.view(orig_sizes);
    }
  }
  return (at::gelu(gate.to(at::kFloat), "tanh") * up.to(at::kFloat)).to(st);
}

static at::Tensor geglu_fwd_meta(const at::Tensor& gate, const at::Tensor&) {
  return at::empty_like(gate, at::MemoryFormat::Contiguous);
}

static at::Tensor geglu_fwd_cpu(const at::Tensor& gate, const at::Tensor& up) {
  return (at::gelu(gate.to(at::kFloat), "tanh") * up.to(at::kFloat)).to(gate.scalar_type());
}

static std::tuple<at::Tensor, at::Tensor> geglu_bwd_cuda(
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor& dy) {
  c10::cuda::CUDAGuard guard(gate.device());
  auto orig_sizes = gate.sizes();
  int64_t D = orig_sizes.back();
  auto g2 = ensure_contig(gate).view({-1, D});
  auto st = g2.scalar_type();
  auto u2 = ensure_contig_dtype(up, st).view({-1, D});
  auto dy2 = ensure_contig_dtype(dy, st).view({-1, D});
  int64_t R = g2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_GEGLU_BWD, dt, {R, D}, guard.current_device().index())) {
      auto dg = at::empty_like(g2);
      auto du = at::empty_like(u2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(gate.get_device()).stream();
      int rc = reinterpret_cast<FnGluBwd>(s->fn)(
          g2.data_ptr(), u2.data_ptr(), dy2.data_ptr(), dg.data_ptr(), du.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "geglu_bwd");
      return {dg.view(orig_sizes), du.view(orig_sizes)};
    }
  }
  auto gf = g2.to(at::kFloat), uf = u2.to(at::kFloat), dyf = dy2.to(at::kFloat);
  auto du = (dyf * at::gelu(gf, "tanh")).to(up.scalar_type()).view(orig_sizes);
  auto dg = at::gelu_backward(dyf * uf, gf, "tanh").to(st).view(orig_sizes);
  return {dg, du};
}

static std::tuple<at::Tensor, at::Tensor> geglu_bwd_meta(
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor&) {
  return {at::empty_like(gate, at::MemoryFormat::Contiguous), at::empty_like(up, at::MemoryFormat::Contiguous)};
}

static std::tuple<at::Tensor, at::Tensor> geglu_bwd_cpu(
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor& dy) {
  auto gf = gate.to(at::kFloat), uf = up.to(at::kFloat), dyf = dy.to(at::kFloat);
  return {at::gelu_backward(dyf * uf, gf, "tanh").to(gate.scalar_type()), (dyf * at::gelu(gf, "tanh")).to(up.scalar_type())};
}

// ============================================================================
// 5. RoPE (Fwd + Bwd)
// ============================================================================

static at::Tensor rope_fwd_cuda(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t T = orig_sizes[orig_sizes.size() - 2];
  int64_t D = orig_sizes[orig_sizes.size() - 1];
  int64_t Dh = D / 2;
  int64_t BH = x.numel() / (T * D);
  auto x4 = ensure_contig(x).view({BH, T, 2, Dh});
  auto st = x4.scalar_type();
  auto c2 = ensure_contig_dtype(cos, st).view({T, Dh});
  auto s2 = ensure_contig_dtype(sin, st).view({T, Dh});
  int dt = dtype_code(st);
  if ((D % 2 == 0) && BH > 0 && T > 0 && Dh > 0) {
    if (const auto s = get_slot(OP_ROPE_FWD, dt, {BH, T, Dh}, guard.current_device().index())) {
      auto out = at::empty_like(x4);
      int dims[3] = {static_cast<int>(BH), static_cast<int>(T), static_cast<int>(Dh)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnRope>(s->fn)(
          x4.data_ptr(), c2.data_ptr(), s2.data_ptr(), out.data_ptr(),
          dims[0], dims[1], dims[2], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "rope_fwd");
      return out.view(orig_sizes);
    }
  }
  auto xf = x4.to(at::kFloat);
  auto cf = c2.to(at::kFloat).unsqueeze(0), sf = s2.to(at::kFloat).unsqueeze(0);
  auto x0 = xf.select(2, 0), x1 = xf.select(2, 1);
  return at::stack({x0 * cf - x1 * sf, x1 * cf + x0 * sf}, 2).view(orig_sizes).to(st);
}

static at::Tensor rope_fwd_meta(const at::Tensor& x, const at::Tensor&, const at::Tensor&) {
  return at::empty_like(x, at::MemoryFormat::Contiguous);
}

static at::Tensor rope_fwd_cpu(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin) {
  auto orig_sizes = x.sizes();
  int64_t T = orig_sizes[orig_sizes.size() - 2], D = orig_sizes[orig_sizes.size() - 1], Dh = D / 2;
  int64_t BH = x.numel() / (T * D);
  auto xf = x.contiguous().view({BH, T, 2, Dh}).to(at::kFloat);
  auto cf = cos.contiguous().view({T, Dh}).to(at::kFloat).unsqueeze(0);
  auto sf = sin.contiguous().view({T, Dh}).to(at::kFloat).unsqueeze(0);
  auto x0 = xf.select(2, 0), x1 = xf.select(2, 1);
  return at::stack({x0 * cf - x1 * sf, x1 * cf + x0 * sf}, 2).view(orig_sizes).to(x.scalar_type());
}

static at::Tensor rope_bwd_cuda(const at::Tensor& dout, const at::Tensor& cos, const at::Tensor& sin) {
  c10::cuda::CUDAGuard guard(dout.device());
  auto orig_sizes = dout.sizes();
  int64_t T = orig_sizes[orig_sizes.size() - 2];
  int64_t D = orig_sizes[orig_sizes.size() - 1];
  int64_t Dh = D / 2;
  int64_t BH = dout.numel() / (T * D);
  auto d4 = ensure_contig(dout).view({BH, T, 2, Dh});
  auto st = d4.scalar_type();
  auto c2 = ensure_contig_dtype(cos, st).view({T, Dh});
  auto s2 = ensure_contig_dtype(sin, st).view({T, Dh});
  int dt = dtype_code(st);
  if ((D % 2 == 0) && BH > 0 && T > 0 && Dh > 0) {
    if (const auto s = get_slot(OP_ROPE_BWD, dt, {BH, T, Dh}, guard.current_device().index())) {
      auto dq = at::empty_like(d4);
      int dims[3] = {static_cast<int>(BH), static_cast<int>(T), static_cast<int>(Dh)};
      void* stream = c10::cuda::getCurrentCUDAStream(dout.get_device()).stream();
      int rc = reinterpret_cast<FnRope>(s->fn)(
          d4.data_ptr(), c2.data_ptr(), s2.data_ptr(), dq.data_ptr(),
          dims[0], dims[1], dims[2], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "rope_bwd");
      return dq.view(orig_sizes);
    }
  }
  auto df = d4.to(at::kFloat);
  auto cf = c2.to(at::kFloat).unsqueeze(0), sf = s2.to(at::kFloat).unsqueeze(0);
  auto d0 = df.select(2, 0), d1 = df.select(2, 1);
  return at::stack({d0 * cf + d1 * sf, d1 * cf - d0 * sf}, 2).view(orig_sizes).to(st);
}

static at::Tensor rope_bwd_meta(const at::Tensor& dout, const at::Tensor&, const at::Tensor&) {
  return at::empty_like(dout, at::MemoryFormat::Contiguous);
}

static at::Tensor rope_bwd_cpu(const at::Tensor& dout, const at::Tensor& cos, const at::Tensor& sin) {
  auto orig_sizes = dout.sizes();
  int64_t T = orig_sizes[orig_sizes.size() - 2], D = orig_sizes[orig_sizes.size() - 1], Dh = D / 2;
  int64_t BH = dout.numel() / (T * D);
  auto df = dout.contiguous().view({BH, T, 2, Dh}).to(at::kFloat);
  auto cf = cos.contiguous().view({T, Dh}).to(at::kFloat).unsqueeze(0);
  auto sf = sin.contiguous().view({T, Dh}).to(at::kFloat).unsqueeze(0);
  auto d0 = df.select(2, 0), d1 = df.select(2, 1);
  return at::stack({d0 * cf + d1 * sf, d1 * cf - d0 * sf}, 2).view(orig_sizes).to(dout.scalar_type());
}

// ============================================================================
// 6. Softmax / LogSoftmax (Fwd + Bwd)
// ============================================================================

static at::Tensor softmax_fwd_cuda(const at::Tensor& x, double scale, bool log_mode) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t C = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, C});
  auto st = x2.scalar_type();
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && C > 0) {
    if (const auto s = get_slot(OP_SOFTMAX_FWD, dt, {R, C}, guard.current_device().index())) {
      auto y = at::empty_like(x2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(C)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnSoftmaxFwd>(s->fn)(
          x2.data_ptr(), static_cast<float>(scale), log_mode ? 1 : 0, y.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "softmax_fwd");
      return y.view(orig_sizes);
    }
  }
  auto xf = x.to(at::kFloat) * scale;
  return (log_mode ? at::log_softmax(xf, -1) : at::softmax(xf, -1)).to(st);
}

static at::Tensor softmax_fwd_meta(const at::Tensor& x, double, bool) {
  return at::empty_like(x, at::MemoryFormat::Contiguous);
}

static at::Tensor softmax_fwd_cpu(const at::Tensor& x, double scale, bool log_mode) {
  auto xf = x.to(at::kFloat) * scale;
  return (log_mode ? at::log_softmax(xf, -1) : at::softmax(xf, -1)).to(x.scalar_type());
}

static at::Tensor softmax_bwd_cuda(const at::Tensor& y, const at::Tensor& dy, double scale, bool log_mode) {
  c10::cuda::CUDAGuard guard(y.device());
  auto orig_sizes = y.sizes();
  int64_t C = orig_sizes.back();
  auto y2 = ensure_contig(y).view({-1, C});
  auto st = y2.scalar_type();
  auto dy2 = ensure_contig_dtype(dy, st).view({-1, C});
  int64_t R = y2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && C > 0) {
    if (const auto s = get_slot(OP_SOFTMAX_BWD, dt, {R, C}, guard.current_device().index())) {
      auto dx = at::empty_like(y2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(C)};
      void* stream = c10::cuda::getCurrentCUDAStream(y.get_device()).stream();
      int rc = reinterpret_cast<FnSoftmaxBwd>(s->fn)(
          y2.data_ptr(), dy2.data_ptr(), static_cast<float>(scale), log_mode ? 1 : 0, dx.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "softmax_bwd");
      return dx.view(orig_sizes);
    }
  }
  auto yf = y2.to(at::kFloat), dyf = dy2.to(at::kFloat);
  auto dx = log_mode ? (dyf - at::exp(yf) * dyf.sum(-1, true)) * scale : yf * (dyf - (dyf * yf).sum(-1, true)) * scale;
  return dx.view(orig_sizes).to(st);
}

static at::Tensor softmax_bwd_meta(const at::Tensor& y, const at::Tensor&, double, bool) {
  return at::empty_like(y, at::MemoryFormat::Contiguous);
}

static at::Tensor softmax_bwd_cpu(const at::Tensor& y, const at::Tensor& dy, double scale, bool log_mode) {
  auto yf = y.to(at::kFloat), dyf = dy.to(at::kFloat);
  auto dx = log_mode ? (dyf - at::exp(yf) * dyf.sum(-1, true)) * scale : yf * (dyf - (dyf * yf).sum(-1, true)) * scale;
  return dx.to(y.scalar_type());
}

// ============================================================================
// 7. Cross-Entropy (Fwd + Bwd)
// ============================================================================

static std::tuple<at::Tensor, at::Tensor> ce_fwd_cuda(
    const at::Tensor& logits, const at::Tensor& targets,
    double label_smoothing, double z_loss_weight, double softcap, bool use_softcap) {
  c10::cuda::CUDAGuard guard(logits.device());
  int64_t V = logits.size(-1);
  auto z2 = ensure_contig(logits).view({-1, V});
  auto st = z2.scalar_type();
  auto t1 = ensure_contig_dtype(targets, at::kInt).view({-1});
  int64_t R = z2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && V > 0) {
    if (const auto s = get_slot(OP_CE_FWD, dt, {R, V}, guard.current_device().index())) {
      auto loss = at::empty({R}, z2.options());
      auto lse = at::empty({R}, z2.options());
      int dims[2] = {static_cast<int>(R), static_cast<int>(V)};
      void* stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
      int rc = reinterpret_cast<FnCeFwd>(s->fn)(
          z2.data_ptr(), t1.data_ptr(),
          static_cast<float>(label_smoothing), static_cast<float>(z_loss_weight),
          static_cast<float>(softcap), use_softcap ? 1 : 0,
          loss.data_ptr(), lse.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "cross_entropy_fwd");
      return {loss, lse};
    }
  }
  auto zf = z2.to(at::kFloat);
  if (use_softcap && softcap > 0.0) zf = softcap * at::tanh(zf / softcap);
  auto lse_f = at::logsumexp(zf, -1);
  auto valid = (t1 >= 0) & (t1 < V);
  auto safe_t = t1.clamp(0, V - 1).to(at::kLong);
  auto nll = lse_f - zf.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1);
  auto smooth = lse_f - zf.mean(-1);
  auto loss_f = (1.0 - label_smoothing) * nll + label_smoothing * smooth + z_loss_weight * (lse_f * lse_f);
  loss_f = at::where(valid, loss_f, at::zeros_like(loss_f));
  return {loss_f.to(st), lse_f.to(st)};
}

static std::tuple<at::Tensor, at::Tensor> ce_fwd_meta(
    const at::Tensor& logits, const at::Tensor&, double, double, double, bool) {
  c10::SymInt R = logits.sym_numel() / logits.sym_size(-1);
  return {logits.new_empty_symint({R}), logits.new_empty_symint({R})};
}

static std::tuple<at::Tensor, at::Tensor> ce_fwd_cpu(
    const at::Tensor& logits, const at::Tensor& targets,
    double label_smoothing, double z_loss_weight, double softcap, bool use_softcap) {
  int64_t V = logits.size(-1);
  auto z2 = logits.contiguous().view({-1, V});
  auto t1 = targets.contiguous().view({-1});
  auto zf = z2.to(at::kFloat);
  if (use_softcap && softcap > 0.0) zf = softcap * at::tanh(zf / softcap);
  auto lse_f = at::logsumexp(zf, -1);
  auto valid = (t1 >= 0) & (t1 < V);
  auto safe_t = t1.clamp(0, V - 1).to(at::kLong);
  auto nll = lse_f - zf.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1);
  auto smooth = lse_f - zf.mean(-1);
  auto loss_f = (1.0 - label_smoothing) * nll + label_smoothing * smooth + z_loss_weight * (lse_f * lse_f);
  loss_f = at::where(valid, loss_f, at::zeros_like(loss_f));
  return {loss_f.to(z2.scalar_type()), lse_f.to(z2.scalar_type())};
}

static at::Tensor ce_bwd_cuda(
    const at::Tensor& logits, const at::Tensor& lse, const at::Tensor& dloss, const at::Tensor& targets,
    double label_smoothing, double z_loss_weight, double softcap, bool use_softcap) {
  c10::cuda::CUDAGuard guard(logits.device());
  auto orig_sizes = logits.sizes();
  int64_t V = orig_sizes.back();
  auto z2 = ensure_contig(logits).view({-1, V});
  auto st = z2.scalar_type();
  auto t1 = ensure_contig_dtype(targets, at::kInt).view({-1});
  auto lse1 = ensure_contig_dtype(lse, st).view({-1});
  auto dl1 = ensure_contig_dtype(dloss, st).view({-1});
  int64_t R = z2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && V > 0) {
    if (const auto s = get_slot(OP_CE_BWD, dt, {R, V}, guard.current_device().index())) {
      auto dz = at::empty_like(z2);
      int dims[2] = {static_cast<int>(R), static_cast<int>(V)};
      void* stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
      int rc = reinterpret_cast<FnCeBwd>(s->fn)(
          z2.data_ptr(), lse1.data_ptr(), dl1.data_ptr(), t1.data_ptr(),
          static_cast<float>(label_smoothing), static_cast<float>(z_loss_weight),
          static_cast<float>(softcap), use_softcap ? 1 : 0, dz.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "cross_entropy_bwd");
      return dz.view(orig_sizes);
    }
  }
  auto zf = z2.to(at::kFloat);
  auto t_val = (use_softcap && softcap > 0.0) ? at::tanh(zf / softcap) : at::Tensor();
  auto zc = (use_softcap && softcap > 0.0) ? (softcap * t_val) : zf;
  auto lse_f = lse1.to(at::kFloat).unsqueeze(-1);
  auto p = at::exp(zc - lse_f);
  auto valid = ((t1 >= 0) & (t1 < V)).to(at::kFloat).unsqueeze(-1);
  auto safe_t = t1.clamp(0, V - 1).to(at::kLong);
  auto one_hot = at::zeros_like(p);
  one_hot.scatter_(-1, safe_t.unsqueeze(-1), 1.0);
  auto dl = dl1.to(at::kFloat).unsqueeze(-1) * valid;
  auto dzc = dl * ((1.0 + 2.0 * z_loss_weight * lse_f) * p - (1.0 - label_smoothing) * one_hot - label_smoothing / static_cast<double>(V));
  if (use_softcap && softcap > 0.0) dzc = dzc * (1.0 - t_val * t_val);
  return dzc.view(orig_sizes).to(st);
}

static at::Tensor ce_bwd_meta(
    const at::Tensor& logits, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    double, double, double, bool) {
  return at::empty_like(logits, at::MemoryFormat::Contiguous);
}

static at::Tensor ce_bwd_cpu(
    const at::Tensor& logits, const at::Tensor& lse, const at::Tensor& dloss, const at::Tensor& targets,
    double label_smoothing, double z_loss_weight, double softcap, bool use_softcap) {
  auto orig_sizes = logits.sizes();
  int64_t V = orig_sizes.back();
  auto zf = logits.contiguous().view({-1, V}).to(at::kFloat);
  auto t1 = targets.contiguous().view({-1});
  auto t_val = (use_softcap && softcap > 0.0) ? at::tanh(zf / softcap) : at::Tensor();
  auto zc = (use_softcap && softcap > 0.0) ? (softcap * t_val) : zf;
  auto lse_f = lse.contiguous().view({-1}).to(at::kFloat).unsqueeze(-1);
  auto p = at::exp(zc - lse_f);
  auto valid = ((t1 >= 0) & (t1 < V)).to(at::kFloat).unsqueeze(-1);
  auto safe_t = t1.clamp(0, V - 1).to(at::kLong);
  auto one_hot = at::zeros_like(p);
  one_hot.scatter_(-1, safe_t.unsqueeze(-1), 1.0);
  auto dl = dloss.contiguous().view({-1}).to(at::kFloat).unsqueeze(-1) * valid;
  auto dzc = dl * ((1.0 + 2.0 * z_loss_weight * lse_f) * p - (1.0 - label_smoothing) * one_hot - label_smoothing / static_cast<double>(V));
  if (use_softcap && softcap > 0.0) dzc = dzc * (1.0 - t_val * t_val);
  return dzc.view(orig_sizes).to(logits.scalar_type());
}

// ============================================================================
// 8. FlashAttention / GQA Attention Forward (Bean v0.3 Pattern-4)
// ============================================================================

static std::tuple<at::Tensor, at::Tensor> flash_attn_fwd_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal, double scale) {
  c10::cuda::CUDAGuard guard(q.device());
  int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
  int64_t H_kv = k.size(1), M = k.size(2);
  int64_t gqa_groups = H / H_kv;
  auto q_c = ensure_contig(q);
  auto st = q_c.scalar_type();
  auto k_c = ensure_contig_dtype(k, st);
  auto v_c = ensure_contig_dtype(v, st);
  float eff_scale = (scale <= 0.0) ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))) : static_cast<float>(scale);
  int dt = dtype_code(st);

  if ((dt == 0 || dt == 1) && (D == 64 || D == 128) && (H % H_kv == 0)) {
    int op_id = (D == 64)
                    ? (gqa_groups > 1 ? OP_FLASH_ATTN_D64_GQA : OP_FLASH_ATTN_D64_ROW)
                    : (gqa_groups > 1 ? OP_FLASH_ATTN_D128_GQA : OP_FLASH_ATTN_D128_ROW);
    if (const auto s = get_slot(op_id, dt, {B, H, N, D, H_kv, M}, guard.current_device().index())) {
      auto o = at::empty_like(q_c);
      auto lse = at::empty({B, H, N}, q_c.options().dtype(at::kFloat));
      auto hs = get_head_scale_tensor(q_c.device(), H, eff_scale);
      int dims[6] = {static_cast<int>(B), static_cast<int>(H), static_cast<int>(N),
                     static_cast<int>(D), static_cast<int>(H_kv), static_cast<int>(M)};
      void* stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
      int rc = reinterpret_cast<FnFlashFwd>(s->fn)(
          q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), hs.data_ptr(),
          causal ? 1 : 0, static_cast<int>(gqa_groups), o.data_ptr(), lse.data_ptr(),
          dims[0], dims[1], dims[2], dims[3], dims[4], dims[5],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "flash_attention_fwd");
      return {o, lse};
    }
  }
  auto k_exp = (gqa_groups > 1) ? k_c.repeat_interleave(gqa_groups, 1) : k_c;
  auto v_exp = (gqa_groups > 1) ? v_c.repeat_interleave(gqa_groups, 1) : v_c;
  auto o = at::scaled_dot_product_attention(q_c, k_exp, v_exp, c10::nullopt, 0.0, causal, static_cast<double>(eff_scale));
  auto lse = at::zeros({B, H, N}, q_c.options().dtype(at::kFloat));
  return {o, lse};
}

static std::tuple<at::Tensor, at::Tensor> flash_attn_fwd_meta(
    const at::Tensor& q, const at::Tensor&, const at::Tensor&, bool, double) {
  return {
      at::empty_like(q, at::MemoryFormat::Contiguous),
      q.new_empty_symint({q.sym_size(0), q.sym_size(1), q.sym_size(2)}, q.options().dtype(at::kFloat)),
  };
}

static std::tuple<at::Tensor, at::Tensor> flash_attn_fwd_cpu(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal, double scale) {
  int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
  int64_t gqa = H / k.size(1);
  double eff_scale = (scale <= 0.0) ? (1.0 / std::sqrt(static_cast<double>(D))) : scale;
  auto k_exp = (gqa > 1) ? k.repeat_interleave(gqa, 1) : k;
  auto v_exp = (gqa > 1) ? v.repeat_interleave(gqa, 1) : v;
  auto o = at::scaled_dot_product_attention(q, k_exp, v_exp, c10::nullopt, 0.0, causal, eff_scale);
  return {o, at::zeros({B, H, N}, q.options().dtype(at::kFloat))};
}

// ============================================================================
// 9. FlexAttention Sliding-Window + Softcap Fast Path (Bean v0.3 IntervalSkip)
// ============================================================================

static at::Tensor flex_window_fwd_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double scale, double softcap, int64_t window) {
  c10::cuda::CUDAGuard guard(q.device());
  int64_t B = q.size(0), H = q.size(1), Nq = q.size(2), D = q.size(3);
  int64_t H_kv = k.size(1), Nkv = k.size(2);
  int64_t gqa_groups = H / H_kv;
  auto q_c = ensure_contig(q);
  auto st = q_c.scalar_type();
  auto k_c = ensure_contig_dtype(k, st);
  auto v_c = ensure_contig_dtype(v, st);
  float eff_scale = (scale <= 0.0) ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))) : static_cast<float>(scale);
  int eff_win = (window > 0) ? static_cast<int>(window) : static_cast<int>(Nkv + Nq);
  int dt = dtype_code(st);

  if ((dt == 0 || dt == 1) && (D == 64 || D == 128) && (H % H_kv == 0)) {
    int op_id = (D == 64) ? OP_FLEX_WIN_D64 : OP_FLEX_WIN_D128;
    if (const auto s = get_slot(op_id, dt, {B, H, Nq, D, H_kv, Nkv}, guard.current_device().index())) {
      auto o = at::empty_like(q_c);
      int dims[6] = {static_cast<int>(B), static_cast<int>(H), static_cast<int>(Nq),
                     static_cast<int>(D), static_cast<int>(H_kv), static_cast<int>(Nkv)};
      void* stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
      int rc = reinterpret_cast<FnFlexWinFwd>(s->fn)(
          q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
          eff_scale, static_cast<float>(softcap), eff_win, static_cast<int>(gqa_groups), o.data_ptr(),
          dims[0], dims[1], dims[2], dims[3], dims[4], dims[5],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "flex_window_fwd");
      return o;
    }
  }
  throw std::runtime_error("flex_window_fwd_cuda requires bf16/f16 CUDA tensors with D in {64, 128}");
}

static at::Tensor flex_window_fwd_meta(
    const at::Tensor& q, const at::Tensor&, const at::Tensor&, double, double, int64_t) {
  return at::empty_like(q, at::MemoryFormat::Contiguous);
}

// ============================================================================
// 10. FP8 Rowwise Quantization + Fused Residual + RMSNorm + FP8 Quantization
// ============================================================================

static std::tuple<at::Tensor, at::Tensor> fp8_quant_rowwise_cuda(const at::Tensor& x, double q_eps) {
  c10::cuda::CUDAGuard guard(x.device());
  int64_t D = x.size(-1);
  auto x2 = ensure_contig(x).view({-1, D});
  auto st = x2.scalar_type();
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_FP8_QUANT, dt, {R, D}, guard.current_device().index())) {
      auto q_fp8 = at::empty({R, D}, x2.options().dtype(at::kFloat8_e4m3fn));
      auto scale = at::empty({R}, x2.options().dtype(at::kFloat));
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnFp8Quant>(s->fn)(
          x2.data_ptr(), static_cast<float>(q_eps), q_fp8.data_ptr(), scale.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "fp8_quant_rowwise");
      return {q_fp8, scale.unsqueeze(1)};
    }
  }
  auto xf = x2.to(at::kFloat);
  auto amax = std::get<0>(xf.abs().max(-1, true));
  auto scale = (amax / 448.0).clamp_min(q_eps);
  auto q_fp8 = (xf / scale).clamp(-448.0, 448.0).to(at::kFloat8_e4m3fn);
  return {q_fp8, scale};
}

static std::tuple<at::Tensor, at::Tensor> fp8_quant_rowwise_meta(const at::Tensor& x, double) {
  c10::SymInt D = x.sym_size(-1);
  c10::SymInt R = x.sym_numel() / D;
  return {
      x.new_empty_symint({R, D}, x.options().dtype(at::kFloat8_e4m3fn)),
      x.new_empty_symint({R, c10::SymInt(1)}, x.options().dtype(at::kFloat)),
  };
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_fp8_quant_fwd_cuda(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight,
    double eps, double weight_offset, double res_scale, double q_eps) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = x.sizes();
  int64_t D = orig_sizes.back();
  auto x2 = ensure_contig(x).view({-1, D});
  auto st = x2.scalar_type();
  auto r2 = ensure_contig_dtype(residual, st).view({-1, D});
  auto w = ensure_contig_dtype(weight, st);
  int64_t R = x2.size(0);
  int dt = dtype_code(st);
  if (R > 0 && D > 0) {
    if (const auto s = get_slot(OP_RES_RMSNORM_FP8_QUANT, dt, {R, D}, guard.current_device().index())) {
      auto h = at::empty_like(x2);
      auto q_fp8 = at::empty({R, D}, x2.options().dtype(at::kFloat8_e4m3fn));
      auto scale = at::empty({R}, x2.options().dtype(at::kFloat));
      int dims[2] = {static_cast<int>(R), static_cast<int>(D)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnResRmsFp8>(s->fn)(
          x2.data_ptr(), r2.data_ptr(), w.data_ptr(),
          static_cast<float>(eps), static_cast<float>(weight_offset),
          static_cast<float>(res_scale), static_cast<float>(q_eps),
          h.data_ptr(), q_fp8.data_ptr(), scale.data_ptr(),
          dims[0], dims[1], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "residual_rmsnorm_fp8_quant");
      return {h.view(orig_sizes), q_fp8, scale.unsqueeze(1)};
    }
  }
  auto hf = x2.to(at::kFloat) + res_scale * r2.to(at::kFloat);
  auto y = hf * at::rsqrt(hf.pow(2).mean(-1, true) + eps) * (weight.to(at::kFloat) + weight_offset);
  auto amax = std::get<0>(y.abs().max(-1, true));
  auto scale = (amax / 448.0).clamp_min(q_eps);
  auto q_fp8 = (y / scale).clamp(-448.0, 448.0).to(at::kFloat8_e4m3fn);
  return {hf.to(st).view(orig_sizes), q_fp8, scale};
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> res_rmsnorm_fp8_quant_fwd_meta(
    const at::Tensor& x, const at::Tensor&, const at::Tensor&, double, double, double, double) {
  c10::SymInt D = x.sym_size(-1);
  c10::SymInt R = x.sym_numel() / D;
  return {
      at::empty_like(x, at::MemoryFormat::Contiguous),
      x.new_empty_symint({R, D}, x.options().dtype(at::kFloat8_e4m3fn)),
      x.new_empty_symint({R, c10::SymInt(1)}, x.options().dtype(at::kFloat)),
  };
}

// ============================================================================
// 11. FlexAttention Sinks + Window + Softcap (Bean 7194933 2-segment IntervalSkip)
// ============================================================================

static at::Tensor flex_sinks_window_fwd_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    double scale, double softcap, int64_t window, int64_t sinks) {
  c10::cuda::CUDAGuard guard(q.device());
  int64_t B = q.size(0), H = q.size(1), Nq = q.size(2), D = q.size(3);
  int64_t H_kv = k.size(1), Nkv = k.size(2);
  int64_t gqa_groups = H / H_kv;
  auto q_c = ensure_contig(q);
  auto st = q_c.scalar_type();
  auto k_c = ensure_contig_dtype(k, st);
  auto v_c = ensure_contig_dtype(v, st);
  float eff_scale = (scale <= 0.0) ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))) : static_cast<float>(scale);
  int eff_win = (window > 0) ? static_cast<int>(window) : static_cast<int>(Nkv + Nq);
  int dt = dtype_code(st);

  if ((dt == 0 || dt == 1) && (D == 64 || D == 128) && (H % H_kv == 0)) {
    int op_id = (D == 64) ? OP_FLEX_SINKWIN_D64 : OP_FLEX_SINKWIN_D128;
    if (const auto s = get_slot(op_id, dt, {B, H, Nq, D, H_kv, Nkv}, guard.current_device().index())) {
      auto o = at::empty_like(q_c);
      int dims[6] = {static_cast<int>(B), static_cast<int>(H), static_cast<int>(Nq),
                     static_cast<int>(D), static_cast<int>(H_kv), static_cast<int>(Nkv)};
      void* stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
      int rc = reinterpret_cast<FnFlexSinkWinFwd>(s->fn)(
          q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
          eff_scale, static_cast<float>(softcap), eff_win, static_cast<int>(sinks), static_cast<int>(gqa_groups),
          o.data_ptr(), dims[0], dims[1], dims[2], dims[3], dims[4], dims[5],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "flex_sinks_window_fwd");
      return o;
    }
  }
  throw std::runtime_error("flex_sinks_window_fwd_cuda requires bf16/f16 CUDA tensors with D in {64, 128}");
}

static at::Tensor flex_sinks_window_fwd_meta(
    const at::Tensor& q, const at::Tensor&, const at::Tensor&, double, double, int64_t, int64_t) {
  return at::empty_like(q, at::MemoryFormat::Contiguous);
}

// ============================================================================
// 12. Fused BF16 TC-MMA GEMM + Residual / Epilogue (1.17x vs cuBLAS+Inductor!)
// ============================================================================

static at::Tensor linear_residual_fwd_cuda(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& residual) {
  c10::cuda::CUDAGuard guard(x.device());
  auto orig_sizes = residual.sizes();
  int64_t K = x.size(-1);
  int64_t N = weight.size(0);
  int64_t M = x.numel() / K;
  auto x2 = ensure_contig(x).view({M, K});
  auto st = x2.scalar_type();
  auto w2 = ensure_contig_dtype(weight, st);
  auto r2 = ensure_contig_dtype(residual, st).view({M, N});
  if (st == at::kBFloat16 && M >= 64 && (K % 32 == 0) && (N % 32 == 0)) {
    if (const auto s = get_slot(OP_GEMM_RES_BF16, 0, {M, K, N}, guard.current_device().index())) {
      auto out = at::empty({M, N}, x2.options());
      auto zero_bias = get_zero_vec_tensor(x2.device(), N, at::kBFloat16);
      int dims[3] = {static_cast<int>(M), static_cast<int>(K), static_cast<int>(N)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnDenseGemmEpi>(s->fn)(
          x2.data_ptr(), w2.data_ptr(), zero_bias.data_ptr(), r2.data_ptr(),
          1.0f, 1.0f, 0.0f, 0, out.data_ptr(),
          dims[0], dims[1], dims[2],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "linear_residual_fwd");
      return out.view(orig_sizes);
    }
  }
  return (at::mm(x2, w2.t()) + r2).view(orig_sizes);
}

static at::Tensor linear_residual_fwd_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor& residual) {
  return at::empty_like(residual, at::MemoryFormat::Contiguous);
}

static at::Tensor linear_residual_fwd_cpu(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& residual) {
  return at::linear(x, weight) + residual;
}

// ============================================================================
// 13. Native FP8 E4M3 TC-MMA GEMM (1.16x vs cuBLASLt _scaled_mm!)
// ============================================================================

static at::Tensor fp8_gemm_fwd_cuda(
    const at::Tensor& a_fp8, const at::Tensor& b_fp8,
    const at::Tensor& scale_a, const at::Tensor& scale_b) {
  c10::cuda::CUDAGuard guard(a_fp8.device());
  int64_t M = a_fp8.size(0), K = a_fp8.size(1), N = b_fp8.size(0);
  auto a2 = ensure_contig(a_fp8);
  auto b2 = ensure_contig(b_fp8);
  auto sa = ensure_contig_dtype(scale_a, at::kFloat).view({M});
  auto sb = ensure_contig_dtype(scale_b, at::kFloat).view({N});
  if (M >= 64 && (K % 64 == 0) && (N % 64 == 0)) {
    if (const auto s = get_slot(OP_FP8_GEMM, 0, {M, K, N}, guard.current_device().index())) {
      auto out = at::empty({M, N}, a2.options().dtype(at::kBFloat16));
      auto zero_bias = get_zero_vec_tensor(a2.device(), N, at::kFloat);
      int dims[3] = {static_cast<int>(M), static_cast<int>(K), static_cast<int>(N)};
      void* stream = c10::cuda::getCurrentCUDAStream(a_fp8.get_device()).stream();
      int rc = reinterpret_cast<FnFp8Gemm>(s->fn)(
          a2.data_ptr(), b2.data_ptr(), sa.data_ptr(), sb.data_ptr(),
          zero_bias.data_ptr(), 0.0f, out.data_ptr(),
          dims[0], dims[1], dims[2],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "fp8_gemm_fwd");
      return out;
    }
  }
  return at::_scaled_mm(a2, b2.t(), sa.unsqueeze(1), sb.unsqueeze(0), c10::nullopt, c10::nullopt, at::kBFloat16);
}

static at::Tensor fp8_gemm_fwd_meta(
    const at::Tensor& a_fp8, const at::Tensor& b_fp8, const at::Tensor&, const at::Tensor&) {
  return a_fp8.new_empty_symint({a_fp8.sym_size(0), b_fp8.sym_size(0)}, a_fp8.options().dtype(at::kBFloat16));
}

// ============================================================================
// 14. SSM Parallel-Prefix Scans (`tile_scan` — 2x-5x vs torch.compile!)
// ============================================================================

static at::Tensor linear_recurrence_scan_cuda(const at::Tensor& a, const at::Tensor& x) {
  c10::cuda::CUDAGuard guard(x.device());
  int64_t B = x.size(0), H = x.size(1), T = x.size(2);
  auto x3 = ensure_contig(x);
  auto st = x3.scalar_type();
  auto a3 = ensure_contig_dtype(a, st);
  int dt = dtype_code(st);
  if (B > 0 && H > 0 && T > 0) {
    if (const auto s = get_slot(OP_LIN_REC_SCAN, dt, {B, H, T}, guard.current_device().index())) {
      auto y = at::empty_like(x3);
      int dims[3] = {static_cast<int>(B), static_cast<int>(H), static_cast<int>(T)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnScan3D>(s->fn)(
          a3.data_ptr(), x3.data_ptr(), y.data_ptr(),
          dims[0], dims[1], dims[2],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "linear_recurrence_scan");
      return y;
    }
  }
  auto af = a3.to(at::kFloat), xf = x3.to(at::kFloat);
  auto h = at::zeros({B, H}, af.options());
  std::vector<at::Tensor> ys;
  ys.reserve(T);
  for (int64_t t = 0; t < T; ++t) {
    h = af.select(2, t) * h + xf.select(2, t);
    ys.push_back(h);
  }
  return at::stack(ys, -1).to(st);
}

static at::Tensor linear_recurrence_scan_meta(const at::Tensor&, const at::Tensor& x) {
  return at::empty_like(x, at::MemoryFormat::Contiguous);
}

static at::Tensor linear_recurrence_scan_cpu(const at::Tensor& a, const at::Tensor& x) {
  int64_t B = x.size(0), H = x.size(1), T = x.size(2);
  auto af = a.to(at::kFloat), xf = x.to(at::kFloat);
  auto h = at::zeros({B, H}, af.options());
  std::vector<at::Tensor> ys;
  ys.reserve(T);
  for (int64_t t = 0; t < T; ++t) {
    h = af.select(2, t) * h + xf.select(2, t);
    ys.push_back(h);
  }
  return at::stack(ys, -1).to(x.scalar_type());
}

static at::Tensor grn_decay_scan_cuda(const at::Tensor& g, const at::Tensor& x) {
  c10::cuda::CUDAGuard guard(x.device());
  int64_t B = x.size(0), H = x.size(1), T = x.size(2);
  auto x3 = ensure_contig(x);
  auto st = x3.scalar_type();
  auto g3 = ensure_contig_dtype(g, st);
  int dt = dtype_code(st);
  if (B > 0 && H > 0 && T > 0) {
    if (const auto s = get_slot(OP_GRN_DECAY_SCAN, dt, {B, H, T}, guard.current_device().index())) {
      auto y = at::empty_like(x3);
      int dims[3] = {static_cast<int>(B), static_cast<int>(H), static_cast<int>(T)};
      void* stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
      int rc = reinterpret_cast<FnScan3D>(s->fn)(
          g3.data_ptr(), x3.data_ptr(), y.data_ptr(),
          dims[0], dims[1], dims[2],
          s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
      check_launch(rc, "grn_decay_scan");
      return y;
    }
  }
  auto gf = g3.to(at::kFloat), xf = x3.to(at::kFloat);
  auto h = at::zeros({B, H}, gf.options());
  std::vector<at::Tensor> ys;
  ys.reserve(T);
  for (int64_t t = 0; t < T; ++t) {
    auto gt = gf.select(2, t);
    h = gt * h + (1.0 - gt) * xf.select(2, t);
    ys.push_back(h);
  }
  return at::stack(ys, -1).to(st);
}

static at::Tensor grn_decay_scan_meta(const at::Tensor&, const at::Tensor& x) {
  return at::empty_like(x, at::MemoryFormat::Contiguous);
}

static at::Tensor grn_decay_scan_cpu(const at::Tensor& g, const at::Tensor& x) {
  int64_t B = x.size(0), H = x.size(1), T = x.size(2);
  auto gf = g.to(at::kFloat), xf = x.to(at::kFloat);
  auto h = at::zeros({B, H}, gf.options());
  std::vector<at::Tensor> ys;
  ys.reserve(T);
  for (int64_t t = 0; t < T; ++t) {
    auto gt = gf.select(2, t);
    h = gt * h + (1.0 - gt) * xf.select(2, t);
    ys.push_back(h);
  }
  return at::stack(ys, -1).to(x.scalar_type());
}

// ============================================================================
// 15. Fused Multi-Tensor Bean AdamW Optimizer Step (2.29x vs PyTorch fused AdamW!)
// ============================================================================

static bool adamw_step_multi(
    const std::vector<at::Tensor>& params,
    const std::vector<at::Tensor>& grads,
    const std::vector<at::Tensor>& exp_avgs,
    const std::vector<at::Tensor>& exp_avg_sqs,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay,
    double inv_bc1,
    double inv_bc2) {
  const size_t n = params.size();
  if (n == 0) return true;
  if (!params[0].is_cuda()) return false;
  c10::cuda::CUDAGuard guard(params[0].device());
  void* stream = c10::cuda::getCurrentCUDAStream(params[0].get_device()).stream();
  const float f_lr = static_cast<float>(lr);
  const float f_b1 = static_cast<float>(beta1);
  const float f_b2 = static_cast<float>(beta2);
  const float f_eps = static_cast<float>(eps);
  const float f_wd = static_cast<float>(weight_decay);
  const float f_ibc1 = static_cast<float>(inv_bc1);
  const float f_ibc2 = static_cast<float>(inv_bc2);

  for (size_t i = 0; i < n; ++i) {
    const auto& p = params[i];
    const auto& g = grads[i];
    const auto& m = exp_avgs[i];
    const auto& v = exp_avg_sqs[i];
    int64_t numel = p.numel();
    if (numel <= 0) continue;
    int dt = dtype_code(p.scalar_type());
    if (dt < 0 || !p.is_contiguous() || !m.is_contiguous() || !v.is_contiguous() ||
        g.scalar_type() != p.scalar_type() || m.scalar_type() != p.scalar_type() || v.scalar_type() != p.scalar_type()) {
      return false;
    }
    const auto s = get_slot(OP_ADAMW_STEP, dt, {numel}, guard.current_device().index());
    if (!s) return false;
    auto g_c = g.is_contiguous() ? g : g.contiguous();
    int dims[1] = {static_cast<int>(numel)};
    int rc = reinterpret_cast<FnAdamW>(s->fn)(
        p.data_ptr(), g_c.data_ptr(), m.data_ptr(), v.data_ptr(),
        f_lr, f_b1, f_b2, f_eps, f_wd, f_ibc1, f_ibc2,
        p.data_ptr(), m.data_ptr(), v.data_ptr(),
        dims[0], s->gx.eval(dims), s->gy.eval(dims), s->gz.eval(dims), stream);
    check_launch(rc, "fused_adamw");
  }
  return true;
}

// ============================================================================
// TORCH_LIBRARY Schema & Dispatch Registrations
// ============================================================================

TORCH_LIBRARY_FRAGMENT(cubeans, m) {
  m.def("rmsnorm_fwd(Tensor x, Tensor weight, float eps, float weight_offset) -> (Tensor, Tensor)");
  m.def("rmsnorm_bwd(Tensor x, Tensor weight, Tensor dy, Tensor rstd, float weight_offset) -> (Tensor, Tensor)");
  m.def("layernorm_fwd(Tensor x, Tensor weight, Tensor bias, float eps) -> Tensor");
  m.def("layernorm_bwd(Tensor x, Tensor weight, Tensor dy, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("residual_rmsnorm_fwd(Tensor x, Tensor residual, Tensor weight, float eps, float weight_offset) -> (Tensor, Tensor, Tensor)");
  m.def("residual_rmsnorm_bwd(Tensor h, Tensor weight, Tensor dy, Tensor dh_next, Tensor rstd, float weight_offset) -> (Tensor, Tensor, Tensor)");
  m.def("swiglu_fwd(Tensor gate, Tensor up) -> Tensor");
  m.def("swiglu_bwd(Tensor gate, Tensor up, Tensor dy) -> (Tensor, Tensor)");
  m.def("geglu_fwd(Tensor gate, Tensor up) -> Tensor");
  m.def("geglu_bwd(Tensor gate, Tensor up, Tensor dy) -> (Tensor, Tensor)");
  m.def("rope_fwd(Tensor x, Tensor cos, Tensor sin) -> Tensor");
  m.def("rope_bwd(Tensor dout, Tensor cos, Tensor sin) -> Tensor");
  m.def("softmax_fwd(Tensor x, float scale, bool log_mode) -> Tensor");
  m.def("softmax_bwd(Tensor y, Tensor dy, float scale, bool log_mode) -> Tensor");
  m.def("cross_entropy_fwd(Tensor logits, Tensor targets, float label_smoothing, float z_loss_weight, float softcap, bool use_softcap) -> (Tensor, Tensor)");
  m.def("cross_entropy_bwd(Tensor logits, Tensor lse, Tensor dloss, Tensor targets, float label_smoothing, float z_loss_weight, float softcap, bool use_softcap) -> Tensor");
  m.def("flash_attention_fwd(Tensor q, Tensor k, Tensor v, bool causal, float scale) -> (Tensor, Tensor)");
  m.def("flex_window_fwd(Tensor q, Tensor k, Tensor v, float scale, float softcap, int window) -> Tensor");
  m.def("fp8_quant_rowwise(Tensor x, float q_eps) -> (Tensor, Tensor)");
  m.def("residual_rmsnorm_fp8_quant(Tensor x, Tensor residual, Tensor weight, float eps, float weight_offset, float res_scale, float q_eps) -> (Tensor, Tensor, Tensor)");
  m.def("flex_sinks_window_fwd(Tensor q, Tensor k, Tensor v, float scale, float softcap, int window, int sinks) -> Tensor");
  m.def("linear_residual_fwd(Tensor x, Tensor weight, Tensor residual) -> Tensor");
  m.def("fp8_gemm_fwd(Tensor a_fp8, Tensor b_fp8, Tensor scale_a, Tensor scale_b) -> Tensor");
  m.def("linear_recurrence_scan(Tensor a, Tensor x) -> Tensor");
  m.def("grn_decay_scan(Tensor g, Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(cubeans, CUDA, m) {
  m.impl("rmsnorm_fwd", &rmsnorm_fwd_cuda);
  m.impl("rmsnorm_bwd", &rmsnorm_bwd_cuda);
  m.impl("layernorm_fwd", &layernorm_fwd_cuda);
  m.impl("layernorm_bwd", &layernorm_bwd_cuda);
  m.impl("residual_rmsnorm_fwd", &res_rmsnorm_fwd_cuda);
  m.impl("residual_rmsnorm_bwd", &res_rmsnorm_bwd_cuda);
  m.impl("swiglu_fwd", &swiglu_fwd_cuda);
  m.impl("swiglu_bwd", &swiglu_bwd_cuda);
  m.impl("geglu_fwd", &geglu_fwd_cuda);
  m.impl("geglu_bwd", &geglu_bwd_cuda);
  m.impl("rope_fwd", &rope_fwd_cuda);
  m.impl("rope_bwd", &rope_bwd_cuda);
  m.impl("softmax_fwd", &softmax_fwd_cuda);
  m.impl("softmax_bwd", &softmax_bwd_cuda);
  m.impl("cross_entropy_fwd", &ce_fwd_cuda);
  m.impl("cross_entropy_bwd", &ce_bwd_cuda);
  m.impl("flash_attention_fwd", &flash_attn_fwd_cuda);
  m.impl("flex_window_fwd", &flex_window_fwd_cuda);
  m.impl("fp8_quant_rowwise", &fp8_quant_rowwise_cuda);
  m.impl("residual_rmsnorm_fp8_quant", &res_rmsnorm_fp8_quant_fwd_cuda);
  m.impl("flex_sinks_window_fwd", &flex_sinks_window_fwd_cuda);
  m.impl("linear_residual_fwd", &linear_residual_fwd_cuda);
  m.impl("fp8_gemm_fwd", &fp8_gemm_fwd_cuda);
  m.impl("linear_recurrence_scan", &linear_recurrence_scan_cuda);
  m.impl("grn_decay_scan", &grn_decay_scan_cuda);
}

TORCH_LIBRARY_IMPL(cubeans, Meta, m) {
  m.impl("rmsnorm_fwd", &rmsnorm_fwd_meta);
  m.impl("rmsnorm_bwd", &rmsnorm_bwd_meta);
  m.impl("layernorm_fwd", &layernorm_fwd_meta);
  m.impl("layernorm_bwd", &layernorm_bwd_meta);
  m.impl("residual_rmsnorm_fwd", &res_rmsnorm_fwd_meta);
  m.impl("residual_rmsnorm_bwd", &res_rmsnorm_bwd_meta);
  m.impl("swiglu_fwd", &swiglu_fwd_meta);
  m.impl("swiglu_bwd", &swiglu_bwd_meta);
  m.impl("geglu_fwd", &geglu_fwd_meta);
  m.impl("geglu_bwd", &geglu_bwd_meta);
  m.impl("rope_fwd", &rope_fwd_meta);
  m.impl("rope_bwd", &rope_bwd_meta);
  m.impl("softmax_fwd", &softmax_fwd_meta);
  m.impl("softmax_bwd", &softmax_bwd_meta);
  m.impl("cross_entropy_fwd", &ce_fwd_meta);
  m.impl("cross_entropy_bwd", &ce_bwd_meta);
  m.impl("flash_attention_fwd", &flash_attn_fwd_meta);
  m.impl("flex_window_fwd", &flex_window_fwd_meta);
  m.impl("fp8_quant_rowwise", &fp8_quant_rowwise_meta);
  m.impl("residual_rmsnorm_fp8_quant", &res_rmsnorm_fp8_quant_fwd_meta);
  m.impl("flex_sinks_window_fwd", &flex_sinks_window_fwd_meta);
  m.impl("linear_residual_fwd", &linear_residual_fwd_meta);
  m.impl("fp8_gemm_fwd", &fp8_gemm_fwd_meta);
  m.impl("linear_recurrence_scan", &linear_recurrence_scan_meta);
  m.impl("grn_decay_scan", &grn_decay_scan_meta);
}

TORCH_LIBRARY_IMPL(cubeans, CPU, m) {
  m.impl("rmsnorm_fwd", &rmsnorm_fwd_cpu);
  m.impl("rmsnorm_bwd", &rmsnorm_bwd_cpu);
  m.impl("layernorm_fwd", &layernorm_fwd_cpu);
  m.impl("layernorm_bwd", &layernorm_bwd_cpu);
  m.impl("residual_rmsnorm_fwd", &res_rmsnorm_fwd_cpu);
  m.impl("residual_rmsnorm_bwd", &res_rmsnorm_bwd_cpu);
  m.impl("swiglu_fwd", &swiglu_fwd_cpu);
  m.impl("swiglu_bwd", &swiglu_bwd_cpu);
  m.impl("geglu_fwd", &geglu_fwd_cpu);
  m.impl("geglu_bwd", &geglu_bwd_cpu);
  m.impl("rope_fwd", &rope_fwd_cpu);
  m.impl("rope_bwd", &rope_bwd_cpu);
  m.impl("softmax_fwd", &softmax_fwd_cpu);
  m.impl("softmax_bwd", &softmax_bwd_cpu);
  m.impl("cross_entropy_fwd", &ce_fwd_cpu);
  m.impl("cross_entropy_bwd", &ce_bwd_cpu);
  m.impl("flash_attention_fwd", &flash_attn_fwd_cpu);
  m.impl("linear_residual_fwd", &linear_residual_fwd_cpu);
  m.impl("linear_recurrence_scan", &linear_recurrence_scan_cpu);
  m.impl("grn_decay_scan", &grn_decay_scan_cpu);
}

} // namespace cubeans

PYBIND11_MODULE(_cubeans_C, m) {
  m.doc() = "CuBeans thin C++ TORCH_LIBRARY dispatcher for Bean-compiled CUDA .so kernels";
  m.def("register_kernel", &cubeans::register_kernel,
        py::arg("op_id"), py::arg("dt"), py::arg("so_path"), py::arg("symbol"),
        py::arg("gx_expr"), py::arg("gy_expr"), py::arg("gz_expr"), py::arg("dim_names"),
        py::arg("dims") = cubeans::HintDims{}, py::arg("variants") = std::vector<cubeans::HintDims>{},
        py::arg("device") = 0);
  m.def("mark_slot_failed", &cubeans::mark_slot_failed, py::arg("op_id"), py::arg("dt"),
        py::arg("dims") = cubeans::HintDims{}, py::arg("variants") = std::vector<cubeans::HintDims>{},
        py::arg("device") = 0);
  m.def("clear_kernels", &cubeans::clear_kernels);
  m.def("set_loader_callback", &cubeans::set_loader_callback);
  m.def("shutdown", &cubeans::shutdown_runtime);
  m.def("adamw_step_multi", &cubeans::adamw_step_multi);
  m.attr("OP_RMSNORM_FWD") = static_cast<int>(cubeans::OP_RMSNORM_FWD);
  m.attr("OP_RMSNORM_BWD") = static_cast<int>(cubeans::OP_RMSNORM_BWD);
  m.attr("OP_LAYERNORM_FWD") = static_cast<int>(cubeans::OP_LAYERNORM_FWD);
  m.attr("OP_LAYERNORM_BWD") = static_cast<int>(cubeans::OP_LAYERNORM_BWD);
  m.attr("OP_RES_RMSNORM_FWD") = static_cast<int>(cubeans::OP_RES_RMSNORM_FWD);
  m.attr("OP_RES_RMSNORM_BWD") = static_cast<int>(cubeans::OP_RES_RMSNORM_BWD);
  m.attr("OP_SWIGLU_FWD") = static_cast<int>(cubeans::OP_SWIGLU_FWD);
  m.attr("OP_SWIGLU_BWD") = static_cast<int>(cubeans::OP_SWIGLU_BWD);
  m.attr("OP_GEGLU_FWD") = static_cast<int>(cubeans::OP_GEGLU_FWD);
  m.attr("OP_GEGLU_BWD") = static_cast<int>(cubeans::OP_GEGLU_BWD);
  m.attr("OP_ROPE_FWD") = static_cast<int>(cubeans::OP_ROPE_FWD);
  m.attr("OP_ROPE_BWD") = static_cast<int>(cubeans::OP_ROPE_BWD);
  m.attr("OP_SOFTMAX_FWD") = static_cast<int>(cubeans::OP_SOFTMAX_FWD);
  m.attr("OP_SOFTMAX_BWD") = static_cast<int>(cubeans::OP_SOFTMAX_BWD);
  m.attr("OP_CE_FWD") = static_cast<int>(cubeans::OP_CE_FWD);
  m.attr("OP_CE_BWD") = static_cast<int>(cubeans::OP_CE_BWD);
  m.attr("OP_FLASH_ATTN_D64_ROW") = static_cast<int>(cubeans::OP_FLASH_ATTN_D64_ROW);
  m.attr("OP_FLASH_ATTN_D64_GQA") = static_cast<int>(cubeans::OP_FLASH_ATTN_D64_GQA);
  m.attr("OP_FLASH_ATTN_D128_ROW") = static_cast<int>(cubeans::OP_FLASH_ATTN_D128_ROW);
  m.attr("OP_FLASH_ATTN_D128_GQA") = static_cast<int>(cubeans::OP_FLASH_ATTN_D128_GQA);
  m.attr("OP_FLEX_WIN_D64") = static_cast<int>(cubeans::OP_FLEX_WIN_D64);
  m.attr("OP_FLEX_WIN_D128") = static_cast<int>(cubeans::OP_FLEX_WIN_D128);
  m.attr("OP_FP8_QUANT") = static_cast<int>(cubeans::OP_FP8_QUANT);
  m.attr("OP_RES_RMSNORM_FP8_QUANT") = static_cast<int>(cubeans::OP_RES_RMSNORM_FP8_QUANT);
  m.attr("OP_FLEX_SINKWIN_D64") = static_cast<int>(cubeans::OP_FLEX_SINKWIN_D64);
  m.attr("OP_FLEX_SINKWIN_D128") = static_cast<int>(cubeans::OP_FLEX_SINKWIN_D128);
  m.attr("OP_GEMM_RES_BF16") = static_cast<int>(cubeans::OP_GEMM_RES_BF16);
  m.attr("OP_GEMM_SILU_BF16") = static_cast<int>(cubeans::OP_GEMM_SILU_BF16);
  m.attr("OP_FP8_GEMM") = static_cast<int>(cubeans::OP_FP8_GEMM);
  m.attr("OP_LIN_REC_SCAN") = static_cast<int>(cubeans::OP_LIN_REC_SCAN);
  m.attr("OP_GRN_DECAY_SCAN") = static_cast<int>(cubeans::OP_GRN_DECAY_SCAN);
  m.attr("OP_ADAMW_STEP") = static_cast<int>(cubeans::OP_ADAMW_STEP);
}
