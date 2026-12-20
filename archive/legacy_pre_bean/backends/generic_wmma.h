#pragma once
// CuBean — Portable Generic WMMA Backend (Works on ANY CUDA GPU SM >= 70)
//
// Guarantees zero-rewrite portability across Volta, Turing, Ampere, Ada, Hopper,
// and Blackwell via standard nvcuda::wmma + bounds-safe SMEM double buffering.

#include "../include/cubean/arch_backend.h"
#include <sstream>
#include <cstdio>

namespace cubean {

// Emit Stage 4 post_final SSA micro-ops operating on a scalar float `val`
inline std::string emit_ssa_scalar_chain(const SsaInstr *prog, int len, const char *in_var, uint8_t out_reg) {
    // Check if all NOPs -> zero overhead!
    bool all_nop = true;
    for (int i = 0; i < len; ++i) {
        if (prog[i].op != static_cast<uint8_t>(MicroOp::NOP)) { all_nop = false; break; }
    }
    if (all_nop && out_reg == 0) return "";

    std::ostringstream os;
    os << "  {\n"
       << "    float _r[" << (4 + len) << "];\n"
       << "    _r[0] = " << in_var << "; _r[1] = 0.0f; _r[2] = 1.0f; _r[3] = -1.0f;\n";
    for (int i = 0; i < len; ++i) {
        const SsaInstr &ins = prog[i];
        int dst = 4 + i;
        int r1 = std::min<int>(ins.r1, dst - 1);
        int r2 = std::min<int>(ins.r2, dst - 1);
        int r3 = std::min<int>(ins.r3, dst - 1);
        float c = kConstPool[ins.cidx % NUM_CONST_POOL];
        char cbuf[32], abuf[32];
        std::snprintf(cbuf, sizeof(cbuf), "%.8ef", c);
        std::snprintf(abuf, sizeof(abuf), "%.8ef", fabsf(c));
        os << "    _r[" << dst << "] = ";
        switch (static_cast<MicroOp>(ins.op)) {
            case MicroOp::NOP:        os << "_r[" << r1 << "]"; break;
            case MicroOp::ADD:        os << "(_r[" << r1 << "] + _r[" << r2 << "])"; break;
            case MicroOp::SUB:        os << "(_r[" << r1 << "] - _r[" << r2 << "])"; break;
            case MicroOp::NEG:        os << "(-_r[" << r1 << "])"; break;
            case MicroOp::ADD_C:      os << "(_r[" << r1 << "] + " << cbuf << ")"; break;
            case MicroOp::MUL:        os << "(_r[" << r1 << "] * _r[" << r2 << "])"; break;
            case MicroOp::MUL_C:      os << "(_r[" << r1 << "] * " << cbuf << ")"; break;
            case MicroOp::FMA:        os << "fmaf(_r[" << r1 << "], _r[" << r2 << "], _r[" << r3 << "])"; break;
            case MicroOp::ABS:        os << "fabsf(_r[" << r1 << "])"; break;
            case MicroOp::RINT:       os << "rintf(_r[" << r1 << "])"; break;
            case MicroOp::CLAMP_C:    os << "fmaxf(-" << abuf << ", fminf(" << abuf << ", _r[" << r1 << "]))"; break;
            case MicroOp::RCP_APPROX: os << "((fabsf(_r[" << r1 << "]) > 1e-6f) ? (1.0f / _r[" << r1 << "]) : 0.0f)"; break;
            case MicroOp::EX2_APPROX: os << "exp2f(fmaxf(-20.0f, fminf(20.0f, _r[" << r1 << "])))"; break;
            case MicroOp::SEL_LT_C:   os << "((_r[" << r1 << "] < " << cbuf << ") ? _r[" << r2 << "] : _r[" << r3 << "])"; break;
            case MicroOp::SEL_GT_C:   os << "((_r[" << r1 << "] > " << cbuf << ") ? _r[" << r2 << "] : _r[" << r3 << "])"; break;
            default:                  os << "_r[" << r1 << "]"; break;
        }
        os << ";\n";
    }
    int oreg = std::min<int>(out_reg, 4 + len - 1);
    os << "    " << in_var << " = _r[" << oreg << "];\n"
       << "  }\n";
    return os.str();
}

class GenericWmmaBackend : public ArchBackend {
public:
    const char *backend_name() const override { return "generic_wmma"; }

    void populate_atoms(ArchProfile &prof) const override {
        prof.num_atoms = 1;
        MatMulAtomSpec &a = prof.atoms[0];
        std::memset(&a, 0, sizeof(a));
        a.id = 0;
        std::snprintf(a.name, sizeof(a.name), "wmma.m16n16k16.f16");
        a.m = 16; a.n = 16; a.k = 16;
        a.warps_per_group = 1;
        a.dtype_a   = static_cast<uint8_t>(ElemDtype::FP16);
        a.dtype_b   = static_cast<uint8_t>(ElemDtype::FP16);
        a.dtype_acc = static_cast<uint8_t>(ElemDtype::FP32);
        a.regs_a = 8; a.regs_b = 8; a.regs_c = 8;
        a.reads_smem_direct = 0;
        a.is_ptx_native = 0;
        a.sustained_tflops = prof.wmma_fp16_tflops;
        a.issue_cycles = 32.0f;
    }

    // Logical 1-to-1 warp output bijection for 16x16 WMMA accumulator (32 lanes x 8 elems = 256)
    FragCoord frag_C_coord(int /*atom_id*/, int lane, int elem) const override {
        int idx = lane * 8 + elem;
        return {idx / 16, idx % 16};
    }

    ResourceEst estimate_resources(const CuBeanGenome &g, const ArchProfile &p) const override {
        ResourceEst r{};
        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(p, BM, BN, BK, WM, WN, wm, wn, thr);
        int stages = std::min(2, g.num_stages());
        int wm_t = WM / 16;
        int wn_t = WN / 16;
        int sm_stride = BK + 8; // bank-conflict padding for WMMA half loads
        int ab_smem = stages * (BM + BN) * sm_stride * 2;
        // Epilogue staging buffer for portable WMMA store_matrix_sync
        int epi_smem = wm * wn * 16 * 16 * 4;
        r.smem_bytes = std::max(ab_smem, epi_smem);
        int pack_mult = g.pack_factor_m() * g.pack_factor_n();
        int acc_regs = wm_t * wn_t * 8 * (pack_mult > 1 ? (1 + pack_mult) : 1);
        r.est_regs_per_thread = acc_regs + 40;
        r.est_spill_bytes = (r.est_regs_per_thread > p.max_regs_per_thread)
                                ? (r.est_regs_per_thread - p.max_regs_per_thread) * 4
                                : 0;
        r.threads_per_cta = thr;
        if (thr > 1024 || r.smem_bytes > p.max_smem_per_block_optin) {
            r.fits_hardware = false;
            r.reason = (thr > 1024) ? "threads_per_cta > 1024" : "smem_bytes > max_smem_optin";
            return r;
        }
        int ctas_smem = p.max_smem_per_sm / std::max(r.smem_bytes, 1);
        int ctas_thr  = p.max_threads_per_sm / std::max(thr, 1);
        int ctas_reg  = p.max_regs_per_sm / std::max(thr * std::min(r.est_regs_per_thread, 255), 1);
        r.ctas_per_sm = std::max(1, std::min({ctas_smem, ctas_thr, ctas_reg, p.max_blocks_per_sm}));
        r.occupancy   = static_cast<float>(r.ctas_per_sm * thr) / static_cast<float>(p.max_threads_per_sm);
        r.est_bank_conflict_factor = 1.0f;
        r.fits_hardware = true;
        r.reason = "OK";
        return r;
    }

    std::string emit_gemm_kernel(
        const CuBeanGenome &g,
        const ArchProfile &p,
        const std::string &kernel_name
    ) const override {
        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(p, BM, BN, BK, WM, WN, wm, wn, thr);
        int wm_t = WM / 16;
        int wn_t = WN / 16;
        int stages = std::min(2, g.num_stages());
        int sm_stride = BK + 8;
        int cta_swz = (g.tile.cta_swizzle == 0) ? 1 : (1 << g.tile.cta_swizzle);
        int pm = g.pack_factor_m();
        int pn = g.pack_factor_n();
        int k_dec = g.k_dec_value();
        if (pm == 1 && pn == 1) k_dec = 0; // no inner decode needed for dense FP16
        else if (k_dec > 0 && (k_dec < BK || (k_dec % BK) != 0)) k_dec = BK;

        std::string post_ssa = emit_ssa_scalar_chain(g.post.post_final, L_FINAL_OPS, "v", g.post.final_out_regs[0]);

        std::ostringstream os;
        os << "#include <cuda_fp16.h>\n"
           << "#include <mma.h>\n"
           << "using namespace nvcuda;\n\n"
           << "extern \"C\" __global__ void __launch_bounds__(" << thr << ")\n"
           << kernel_name << "(\n"
           << "    const unsigned short* __restrict__ Ap_u16,\n"
           << "    const unsigned short* __restrict__ Bp_u16,\n"
           << "    const float*          __restrict__ SA,\n"
           << "    const float*          __restrict__ SB,\n"
           << "    float*                __restrict__ Out,\n"
           << "    int M_unpacked, int N_unpacked, int K, float beta)\n"
           << "{\n"
           << "  constexpr int BM = " << BM << ", BN = " << BN << ", BK = " << BK << ";\n"
           << "  constexpr int WM_T = " << wm_t << ", WN_T = " << wn_t << ";\n"
           << "  constexpr int WARPS_M = " << wm << ", WARPS_N = " << wn << ";\n"
           << "  constexpr int SM_STRIDE = " << sm_stride << ";\n"
           << "  constexpr int STAGES = " << stages << ";\n"
           << "  constexpr int PM = " << pm << ", PN = " << pn << ";\n"
           << "  constexpr int SWZ = " << cta_swz << ";\n"
           << "  const __half* Ap = reinterpret_cast<const __half*>(Ap_u16);\n"
           << "  const __half* Bp = reinterpret_cast<const __half*>(Bp_u16);\n"
           << "  int M_p = (M_unpacked + PM - 1) / PM;\n"
           << "  int N_p = (N_unpacked + PN - 1) / PN;\n"
           << "  int grid_m = (M_p + BM - 1) / BM;\n"
           << "  int grid_n = (N_p + BN - 1) / BN;\n"
           << "  int lin = blockIdx.y * gridDim.x + blockIdx.x;\n"
           << "  int grp_sz = grid_m * SWZ;\n"
           << "  int grp_id = lin / grp_sz;\n"
           << "  int first_n = grp_id * SWZ;\n"
           << "  int grp_n = (grid_n - first_n < SWZ) ? (grid_n - first_n) : SWZ;\n"
           << "  if (grp_n <= 0) return;\n"
           << "  int in_grp = lin - grp_id * grp_sz;\n"
           << "  int cta_m = (in_grp / grp_n) * BM;\n"
           << "  int cta_n = (first_n + (in_grp % grp_n)) * BN;\n"
           << "  if (cta_m >= M_p || cta_n >= N_p) return;\n\n"
           << "  extern __shared__ char smem_raw[];\n"
           << "  __half* smA = reinterpret_cast<__half*>(smem_raw);\n"
           << "  __half* smB = smA + STAGES * BM * SM_STRIDE;\n"
           << "  float*  smEpi = reinterpret_cast<float*>(smem_raw);\n\n"
           << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
           << "  int wy = wid / WARPS_N, wx = wid % WARPS_N;\n"
           << "  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WM_T][WN_T];\n"
           << "  #pragma unroll\n"
           << "  for (int i = 0; i < WM_T; ++i)\n"
           << "    #pragma unroll\n"
           << "    for (int j = 0; j < WN_T; ++j)\n"
           << "      wmma::fill_fragment(acc[i][j], 0.0f);\n\n"
           << "  int n_k = (K + BK - 1) / BK;\n"
           << "  for (int ks = 0; ks < n_k; ++ks) {\n"
           << "    int k0 = ks * BK;\n"
           << "    int buf = (STAGES == 2) ? (ks & 1) : 0;\n"
           << "    __half* sA = smA + buf * BM * SM_STRIDE;\n"
           << "    __half* sB = smB + buf * BN * SM_STRIDE;\n"
           << "    for (int idx = tid; idx < BM * BK; idx += " << thr << ") {\n"
           << "      int r = idx / BK, c = idx - r * BK;\n"
           << "      int gr = cta_m + r, gc = k0 + c;\n"
           << "      sA[r * SM_STRIDE + c] = (gr < M_p && gc < K) ? Ap[(size_t)gr * K + gc] : __float2half(0.0f);\n"
           << "    }\n"
           << "    for (int idx = tid; idx < BN * BK; idx += " << thr << ") {\n"
           << "      int r = idx / BK, c = idx - r * BK;\n"
           << "      int gr = cta_n + r, gc = k0 + c;\n"
           << "      sB[r * SM_STRIDE + c] = (gr < N_p && gc < K) ? Bp[(size_t)gr * K + gc] : __float2half(0.0f);\n"
           << "    }\n"
           << "    __syncthreads();\n"
           << "    #pragma unroll\n"
           << "    for (int kk = 0; kk < BK; kk += 16) {\n"
           << "      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[WM_T];\n"
           << "      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[WN_T];\n"
           << "      #pragma unroll\n"
           << "      for (int i = 0; i < WM_T; ++i)\n"
           << "        wmma::load_matrix_sync(fa[i], sA + (wy * WM_T * 16 + i * 16) * SM_STRIDE + kk, SM_STRIDE);\n"
           << "      #pragma unroll\n"
           << "      for (int j = 0; j < WN_T; ++j)\n"
           << "        wmma::load_matrix_sync(fb[j], sB + (wx * WN_T * 16 + j * 16) * SM_STRIDE + kk, SM_STRIDE);\n"
           << "      #pragma unroll\n"
           << "      for (int i = 0; i < WM_T; ++i)\n"
           << "        #pragma unroll\n"
           << "        for (int j = 0; j < WN_T; ++j)\n"
           << "          wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);\n"
           << "    }\n"
           << "    __syncthreads();\n"
           << "  }\n\n"
           << "  // Write-only epilogue staged cleanly per warp through SMEM (bounds-safe for arbitrary M,N)\n"
           << "  float* my_epi = smEpi + wid * 256;\n"
           << "  #pragma unroll\n"
           << "  for (int i = 0; i < WM_T; ++i) {\n"
           << "    #pragma unroll\n"
           << "    for (int j = 0; j < WN_T; ++j) {\n"
           << "      wmma::store_matrix_sync(my_epi, acc[i][j], 16, wmma::mem_row_major);\n"
           << "      __syncwarp();\n"
           << "      int base_r = cta_m + wy * WM_T * 16 + i * 16;\n"
           << "      int base_c = cta_n + wx * WN_T * 16 + j * 16;\n"
           << "      #pragma unroll\n"
           << "      for (int e = 0; e < 8; ++e) {\n"
           << "        int idx = lane + e * 32;\n"
           << "        int rr = base_r + (idx >> 4);\n"
           << "        int cc = base_c + (idx & 15);\n"
           << "        if (rr < M_unpacked && cc < N_unpacked) {\n"
           << "          float v = my_epi[idx];\n"
           << "          if (SA) v *= SA[rr];\n"
           << "          if (SB) v *= SB[cc];\n"
           << post_ssa
           << "          Out[(size_t)rr * N_unpacked + cc] = v;\n"
           << "        }\n"
           << "      }\n"
           << "      __syncwarp();\n"
           << "    }\n"
           << "  }\n"
           << "}\n";
        return os.str();
    }
};

} // namespace cubean
