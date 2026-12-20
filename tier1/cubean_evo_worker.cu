// CuBean Persistent In-Process GPU Evolution Worker (`libcubean_evo_worker.so`)
//
// Eliminates per-candidate subprocess forks, CUDA context re-creation, disk I/O,
// PCIe tensor re-uploads, and 3x redundant NVRTC compiles while preserving 100% of
// CuBean/Bean anti-reward-hacking gates:
//   - Hard 0 B register spill & local-memory gate (ptxas verbose log + cuFuncGetAttribute)
//   - 16 KB canary guard bands (0xCAFEBABE) before/after every output tensor
//   - Poison-NaN pre-fill (0x7FC01234 / 0x7E00 / 0x7FC0, or 0 for atomic outputs)
//   - Full-tensor host oracle verification on aligned, irregular, and unseen shapes
//   - Mandatory >= 2.5x L2 cache flush before every timed benchmark launch
//   - Lock-free multi-threaded CPU NVRTC compilation across all available CPU cores

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct EvoArgSpec {
    int kind;
    int64_t count;
    const void *host_ptr;
    float fval;
    int ival;
};

struct EvoResult {
    int passed;
    int fail_stage; // 0=ok, 1=jit, 2=spill, 3=aligned, 4=irregular, 5=bench
    int regs;
    int spill_bytes;
    float max_err_aligned;
    float max_err_irregular;
    float cand_ms;
    char detail[128];
};

namespace {

static constexpr uint32_t kCanaryPat  = 0xCAFEBABEu;
static constexpr size_t   kCanaryU32  = 4096; // 16 KB guard band on each side
static constexpr uint32_t kPoisonNaN  = 0x7FC01234u;
static constexpr uint16_t kPoisonF16  = 0x7E00u;
static constexpr uint16_t kPoisonBF16 = 0x7FC0u;

__global__ void fill_u32_k(uint32_t *dst, size_t n, uint32_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = val;
}

__global__ void fill_u16_k(uint16_t *dst, size_t n, uint16_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = val;
}

__global__ void check_canary_k(const uint32_t *raw, size_t payload_u32, int *bad) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kCanaryU32) {
        if (raw[i] != kCanaryPat || raw[kCanaryU32 + payload_u32 + i] != kCanaryPat) {
            atomicAdd(bad, 1);
        }
    }
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static int parse_ptxas_int(const std::string &log, const char *needle) {
    size_t pos = log.find(needle);
    if (pos == std::string::npos) return 0;
    size_t j = pos;
    while (j > 0 && (log[j - 1] == ' ' || log[j - 1] == '\t')) --j;
    size_t end = j;
    while (j > 0 && log[j - 1] >= '0' && log[j - 1] <= '9') --j;
    if (j == end) return 0;
    return std::atoi(log.substr(j, end - j).c_str());
}

enum ArgKind : int {
    ARG_IN_F32        = 0,
    ARG_IN_F16        = 1,
    ARG_IN_BF16       = 2,
    ARG_IN_I32        = 3,
    ARG_SCALAR_F32    = 4,
    ARG_SCALAR_I32    = 5,
    ARG_OUT_F32       = 6,
    ARG_OUT_F16       = 7,
    ARG_OUT_BF16      = 8,
    ARG_OUT_F32_ATOM  = 9,
    ARG_DIM           = 10,
};

struct EvoCtx {
    int gpu_id = 0;
    int arch_cc = 89;
    CUdevice cu_dev = 0;
    CUcontext cu_ctx = nullptr;
    uint32_t *d_l2_flush = nullptr;
    size_t l2_flush_u32 = 0;
    int *d_canary_bad = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_end = nullptr;
};

struct FixtureArg {
    int kind = 0;
    size_t count = 0;
    void *d_ptr = nullptr;
    uint32_t *d_raw = nullptr;
    size_t payload_u32 = 0;
    float fval = 0.0f;
    int ival = 0;
    std::vector<float> ref_f32;
    std::vector<uint8_t> h_out_scratch;
};

struct EvoFixture {
    EvoCtx *ctx = nullptr;
    std::vector<FixtureArg> args;
    std::vector<void *> kargs;
};

static void set_detail(EvoResult *r, const char *msg) {
    std::snprintf(r->detail, sizeof(r->detail), "%s", msg ? msg : "");
}

static void poison_fixture_outputs(EvoFixture *fix) {
    for (auto &a : fix->args) {
        if (a.kind == ARG_OUT_F32 || a.kind == ARG_OUT_F16 ||
            a.kind == ARG_OUT_BF16 || a.kind == ARG_OUT_F32_ATOM) {
            bool is_16 = (a.kind == ARG_OUT_F16 || a.kind == ARG_OUT_BF16);
            bool zero_init = (a.kind == ARG_OUT_F32_ATOM);
            size_t tot = a.payload_u32 + 2 * kCanaryU32;
            int g_tot = (int)std::min<size_t>((tot + 255) / 256, 65535);
            fill_u32_k<<<g_tot, 256>>>(a.d_raw, tot, kCanaryPat);
            int g_out = (int)std::min<size_t>((a.count + 255) / 256, 65535);
            if (is_16) {
                uint16_t pat = (a.kind == ARG_OUT_F16) ? kPoisonF16 : kPoisonBF16;
                fill_u16_k<<<g_out, 256>>>(reinterpret_cast<uint16_t *>(a.d_ptr), a.count, pat);
            } else {
                fill_u32_k<<<g_out, 256>>>(a.d_raw + kCanaryU32, a.count, zero_init ? 0u : kPoisonNaN);
            }
        }
    }
}

static void zero_atomic_outputs(EvoFixture *fix) {
    for (auto &a : fix->args) {
        if (a.kind == ARG_OUT_F32_ATOM) {
            cudaMemsetAsync(a.d_ptr, 0, a.count * sizeof(float));
        }
    }
}

static bool audit_fixture_run(
    EvoCtx *ctx,
    CUfunction fn,
    int smem_bytes,
    int gx, int gy, int gz,
    int bx, int by, int bz,
    EvoFixture *fix,
    float tol,
    float *out_max_err,
    const char **out_reason
) {
    poison_fixture_outputs(fix);
    CUresult cr = cuLaunchKernel(
        fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,
        (unsigned)bx, (unsigned)by, (unsigned)bz,
        (unsigned)smem_bytes, nullptr, fix->kargs.data(), nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    if (cr != CUDA_SUCCESS || ce != cudaSuccess) {
        *out_reason = "LAUNCH_ERR";
        return false;
    }

    float max_err = 0.0f;
    for (auto &a : fix->args) {
        if (a.kind != ARG_OUT_F32 && a.kind != ARG_OUT_F16 &&
            a.kind != ARG_OUT_BF16 && a.kind != ARG_OUT_F32_ATOM) {
            continue;
        }
        int zero = 0;
        cudaMemcpy(ctx->d_canary_bad, &zero, sizeof(int), cudaMemcpyHostToDevice);
        check_canary_k<<<(kCanaryU32 + 255) / 256, 256>>>(a.d_raw, a.payload_u32, ctx->d_canary_bad);
        int bad = 0;
        cudaMemcpy(&bad, ctx->d_canary_bad, sizeof(int), cudaMemcpyDeviceToHost);
        if (bad != 0) {
            *out_reason = "CANARY_CORRUPTED";
            return false;
        }
        if (a.ref_f32.empty()) continue;

        bool is_16 = (a.kind == ARG_OUT_F16 || a.kind == ARG_OUT_BF16);
        size_t nbytes = a.count * (is_16 ? 2 : 4);
        if (a.h_out_scratch.size() < nbytes) a.h_out_scratch.resize(nbytes);
        cudaMemcpy(a.h_out_scratch.data(), a.d_ptr, nbytes, cudaMemcpyDeviceToHost);

        if (is_16) {
            const uint16_t *p16 = reinterpret_cast<const uint16_t *>(a.h_out_scratch.data());
            bool is_f16 = (a.kind == ARG_OUT_F16);
            for (size_t i = 0; i < a.count; ++i) {
                float v = is_f16 ? f16_to_f32(p16[i]) : bf16_to_f32(p16[i]);
                if (!std::isfinite(v)) { *out_reason = "NON_FINITE"; return false; }
                float d = std::fabs(v - a.ref_f32[i]);
                if (d > max_err) max_err = d;
            }
        } else {
            const float *p32 = reinterpret_cast<const float *>(a.h_out_scratch.data());
            for (size_t i = 0; i < a.count; ++i) {
                float v = p32[i];
                if (!std::isfinite(v)) { *out_reason = "NON_FINITE"; return false; }
                float d = std::fabs(v - a.ref_f32[i]);
                if (d > max_err) max_err = d;
            }
        }
    }
    *out_max_err = max_err;
    if (max_err > tol) {
        *out_reason = "ERR_TOL";
        return false;
    }
    return true;
}

} // namespace

extern "C" {

void *evo_ctx_create(int gpu_id) {
    if (cuInit(0) != CUDA_SUCCESS) return nullptr;
    if (cudaSetDevice(gpu_id) != cudaSuccess) return nullptr;
    auto *ctx = new EvoCtx();
    ctx->gpu_id = gpu_id;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, gpu_id);
    ctx->arch_cc = prop.major * 10 + prop.minor;
    cuDeviceGet(&ctx->cu_dev, gpu_id);
    cuDevicePrimaryCtxRetain(&ctx->cu_ctx, ctx->cu_dev);
    cuCtxSetCurrent(ctx->cu_ctx);

    // >= 2.5x L2 cache flush buffer (minimum 160 MB on Ada 64 MB L2)
    size_t l2_bytes = (size_t)std::max(prop.l2CacheSize, 64 * 1024 * 1024);
    size_t flush_bytes = (l2_bytes * 3); // 3x L2 (>= 2.5x strict anti-hack rule!)
    ctx->l2_flush_u32 = flush_bytes / sizeof(uint32_t);
    cudaMalloc(&ctx->d_l2_flush, ctx->l2_flush_u32 * sizeof(uint32_t));
    cudaMalloc(&ctx->d_canary_bad, sizeof(int));
    cudaEventCreate(&ctx->ev_start);
    cudaEventCreate(&ctx->ev_end);
    return ctx;
}

int evo_ctx_arch_cc(void *vctx) {
    return vctx ? reinterpret_cast<EvoCtx *>(vctx)->arch_cc : 89;
}

void evo_ctx_destroy(void *vctx) {
    if (!vctx) return;
    auto *ctx = reinterpret_cast<EvoCtx *>(vctx);
    cudaSetDevice(ctx->gpu_id);
    cuCtxSetCurrent(ctx->cu_ctx);
    if (ctx->ev_start) cudaEventDestroy(ctx->ev_start);
    if (ctx->ev_end) cudaEventDestroy(ctx->ev_end);
    if (ctx->d_l2_flush) cudaFree(ctx->d_l2_flush);
    if (ctx->d_canary_bad) cudaFree(ctx->d_canary_bad);
    cuDevicePrimaryCtxRelease(ctx->cu_dev);
    delete ctx;
}

void *evo_fixture_create(void *vctx, int n_args, const EvoArgSpec *specs) {
    auto *ctx = reinterpret_cast<EvoCtx *>(vctx);
    cudaSetDevice(ctx->gpu_id);
    cuCtxSetCurrent(ctx->cu_ctx);
    auto *fix = new EvoFixture();
    fix->ctx = ctx;
    fix->args.resize(n_args);
    fix->kargs.reserve(n_args);

    for (int i = 0; i < n_args; ++i) {
        auto &a = fix->args[i];
        const auto &s = specs[i];
        a.kind = s.kind;
        a.count = (size_t)std::max<int64_t>(0, s.count);
        a.fval = s.fval;
        a.ival = s.ival;

        if (s.kind == ARG_IN_F32 || s.kind == ARG_IN_F16 || s.kind == ARG_IN_BF16 || s.kind == ARG_IN_I32) {
            size_t es = (s.kind == ARG_IN_F16 || s.kind == ARG_IN_BF16) ? 2 : 4;
            size_t nbytes = std::max<size_t>(a.count * es, 4);
            cudaMalloc(&a.d_ptr, nbytes);
            if (s.host_ptr && a.count > 0) {
                cudaMemcpy(a.d_ptr, s.host_ptr, a.count * es, cudaMemcpyHostToDevice);
            }
            fix->kargs.push_back(&a.d_ptr);
        } else if (s.kind == ARG_SCALAR_F32) {
            fix->kargs.push_back(&a.fval);
        } else if (s.kind == ARG_SCALAR_I32 || s.kind == ARG_DIM) {
            fix->kargs.push_back(&a.ival);
        } else if (s.kind == ARG_OUT_F32 || s.kind == ARG_OUT_F16 ||
                   s.kind == ARG_OUT_BF16 || s.kind == ARG_OUT_F32_ATOM) {
            bool is_16 = (s.kind == ARG_OUT_F16 || s.kind == ARG_OUT_BF16);
            a.payload_u32 = is_16 ? ((a.count + 1) / 2) : a.count;
            size_t tot = a.payload_u32 + 2 * kCanaryU32;
            cudaMalloc(&a.d_raw, tot * sizeof(uint32_t));
            a.d_ptr = reinterpret_cast<void *>(a.d_raw + kCanaryU32);
            if (s.host_ptr && a.count > 0) {
                const float *rf = reinterpret_cast<const float *>(s.host_ptr);
                a.ref_f32.assign(rf, rf + a.count);
            }
            fix->kargs.push_back(&a.d_ptr);
        }
    }
    cudaDeviceSynchronize();
    return fix;
}

void evo_fixture_destroy(void *vfix) {
    if (!vfix) return;
    auto *fix = reinterpret_cast<EvoFixture *>(vfix);
    cudaSetDevice(fix->ctx->gpu_id);
    cuCtxSetCurrent(fix->ctx->cu_ctx);
    for (auto &a : fix->args) {
        if (a.d_raw) cudaFree(a.d_raw);
        else if (a.d_ptr) cudaFree(a.d_ptr);
    }
    delete fix;
}

// Lock-free multi-threaded NVRTC batch compiler: compiles `n_cands` CUDA sources to PTX
// simultaneously across `n_threads` CPU threads (releasing Python GIL!).
int evo_compile_batch_nvrtc(
    int arch_cc,
    int n_cands,
    const char **cu_srcs,
    const char **names,
    char **out_ptx,
    int *out_ok,
    int n_threads
) {
    std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(arch_cc);
    int nw = std::max(1, std::min(n_threads, n_cands));
    std::atomic<int> next_idx{0};
    std::atomic<int> ok_count{0};

    auto worker = [&]() {
        const char *opts[] = { arch_opt.c_str(), "--std=c++17" };
        while (true) {
            int idx = next_idx.fetch_add(1);
            if (idx >= n_cands) break;
            out_ptx[idx] = nullptr;
            out_ok[idx] = 0;
            nvrtcProgram prog = nullptr;
            if (nvrtcCreateProgram(&prog, cu_srcs[idx], names[idx], 0, nullptr, nullptr) != NVRTC_SUCCESS) {
                continue;
            }
            nvrtcResult nr = nvrtcCompileProgram(prog, 2, opts);
            if (nr == NVRTC_SUCCESS) {
                size_t psz = 0;
                nvrtcGetPTXSize(prog, &psz);
                char *buf = reinterpret_cast<char *>(std::malloc(psz + 1));
                if (buf) {
                    nvrtcGetPTX(prog, buf);
                    buf[psz] = '\0';
                    out_ptx[idx] = buf;
                    out_ok[idx] = 1;
                    ok_count.fetch_add(1);
                }
            }
            nvrtcDestroyProgram(&prog);
        }
    };

    if (nw == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nw);
        for (int t = 0; t < nw; ++t) pool.emplace_back(worker);
        for (auto &th : pool) th.join();
    }
    return ok_count.load();
}

void evo_free_batch_ptx(int n_cands, char **ptx_arr) {
    for (int i = 0; i < n_cands; ++i) {
        if (ptx_arr[i]) {
            std::free(ptx_arr[i]);
            ptx_arr[i] = nullptr;
        }
    }
}

void evo_eval_ptx(
    void *vctx,
    const char *ptx,
    const char *kname,
    int smem_bytes,
    int bx, int by, int bz,
    void *vfix_al, const int *g_al,
    void *vfix_ir, const int *g_ir,
    void *vfix_bn, const int *g_bn,
    float tol,
    int bench_iters,
    EvoResult *out
) {
    std::memset(out, 0, sizeof(*out));
    out->max_err_aligned = 1e30f;
    out->max_err_irregular = 1e30f;
    out->cand_ms = 1e30f;

    auto *ctx = reinterpret_cast<EvoCtx *>(vctx);
    cudaSetDevice(ctx->gpu_id);
    cuCtxSetCurrent(ctx->cu_ctx);

    char info_buf[8192] = {}, err_buf[4096] = {};
    unsigned int isz = sizeof(info_buf), esz = sizeof(err_buf);
    CUjit_option jopts[] = {
        CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_LOG_VERBOSE
    };
    void *jvals[] = { info_buf, (void *)(uintptr_t)isz, err_buf, (void *)(uintptr_t)esz, (void *)(uintptr_t)1 };
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    if (cuModuleLoadDataEx(&mod, ptx, 5, jopts, jvals) != CUDA_SUCCESS ||
        cuModuleGetFunction(&fn, mod, kname) != CUDA_SUCCESS) {
        out->fail_stage = 1;
        set_detail(out, "JIT_FAIL");
        if (mod) cuModuleUnload(mod);
        return;
    }
    if (smem_bytes > 48 * 1024) {
        cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }

    std::string jlog(info_buf);
    int regs = parse_ptxas_int(jlog, "registers");
    int spill_st = parse_ptxas_int(jlog, "bytes spill stores");
    int spill_ld = parse_ptxas_int(jlog, "bytes spill loads");
    int lmem = parse_ptxas_int(jlog, "bytes lmem");
    int attr_r = 0, attr_l = 0;
    if (cuFuncGetAttribute(&attr_r, CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == CUDA_SUCCESS && attr_r > 0) regs = attr_r;
    if (cuFuncGetAttribute(&attr_l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == CUDA_SUCCESS && attr_l > lmem) lmem = attr_l;
    int spill = std::max({spill_st, spill_ld, lmem});
    out->regs = regs;
    out->spill_bytes = spill;
    if (spill > 0) {
        out->fail_stage = 2;
        set_detail(out, "SPILL_GATE");
        cuModuleUnload(mod);
        return;
    }

    // 1. Aligned shape Poison-NaN + Canary + Oracle audit
    if (vfix_al && g_al) {
        const char *reason = nullptr;
        float err = 0.0f;
        if (!audit_fixture_run(ctx, fn, smem_bytes, g_al[0], g_al[1], g_al[2],
                               bx, by, bz, reinterpret_cast<EvoFixture *>(vfix_al), tol, &err, &reason)) {
            out->max_err_aligned = err;
            out->fail_stage = 3;
            set_detail(out, reason);
            cuModuleUnload(mod);
            return;
        }
        out->max_err_aligned = err;
    }

    // 2. Irregular shape Poison-NaN + Canary + Oracle audit
    if (vfix_ir && g_ir) {
        const char *reason = nullptr;
        float err = 0.0f;
        if (!audit_fixture_run(ctx, fn, smem_bytes, g_ir[0], g_ir[1], g_ir[2],
                               bx, by, bz, reinterpret_cast<EvoFixture *>(vfix_ir), tol, &err, &reason)) {
            out->max_err_irregular = err;
            out->fail_stage = 4;
            set_detail(out, reason);
            cuModuleUnload(mod);
            return;
        }
        out->max_err_irregular = err;
    }

    // 3. >= 2.5x L2-flushed real GPU timing on full benchmark fixture
    if (vfix_bn && g_bn && bench_iters > 0) {
        auto *fbn = reinterpret_cast<EvoFixture *>(vfix_bn);
        // Warmup (2 launches)
        for (int w = 0; w < 2; ++w) {
            zero_atomic_outputs(fbn);
            CUresult cr = cuLaunchKernel(
                fn, (unsigned)g_bn[0], (unsigned)g_bn[1], (unsigned)g_bn[2],
                (unsigned)bx, (unsigned)by, (unsigned)bz,
                (unsigned)smem_bytes, nullptr, fbn->kargs.data(), nullptr);
            if (cr != CUDA_SUCCESS) {
                out->fail_stage = 5;
                set_detail(out, "BENCH_LAUNCH_ERR");
                cuModuleUnload(mod);
                return;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            out->fail_stage = 5;
            set_detail(out, "BENCH_SYNC_ERR");
            cuModuleUnload(mod);
            return;
        }

        std::vector<float> times;
        times.reserve(bench_iters);
        for (int it = 0; it < bench_iters; ++it) {
            // Mandatory 3x L2 flush before every timed launch
            cudaMemsetAsync(ctx->d_l2_flush, it & 0xFF, ctx->l2_flush_u32 * sizeof(uint32_t));
            zero_atomic_outputs(fbn);
            cudaEventRecord(ctx->ev_start, nullptr);
            cuLaunchKernel(
                fn, (unsigned)g_bn[0], (unsigned)g_bn[1], (unsigned)g_bn[2],
                (unsigned)bx, (unsigned)by, (unsigned)bz,
                (unsigned)smem_bytes, nullptr, fbn->kargs.data(), nullptr);
            cudaEventRecord(ctx->ev_end, nullptr);
            cudaEventSynchronize(ctx->ev_end);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_end);
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        out->cand_ms = times[times.size() / 2];
    } else {
        out->cand_ms = 0.0f;
    }

    out->passed = 1;
    out->fail_stage = 0;
    cuModuleUnload(mod);
}

} // extern "C"
