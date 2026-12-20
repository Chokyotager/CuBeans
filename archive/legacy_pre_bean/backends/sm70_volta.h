#pragma once
// CuBean — Specialized Volta sm_70 Backend (Direct PTX mma.sync.aligned.m8n8k4)
//
// Zero-header NVRTC emission (~10-25ms compile!) supporting:
//   - Dense FP16 Tensor Core GEMM (HMMA.884)
//   - ReverseBean 2x Packed FP4 GEMM (K_DEC in-register decode + optional 96KB SPLIT_SMEM_50!)
//   - ReverseBean 4x Bilateral Kronecker Ternary GEMM (K_DEC 6-op balanced base-beta decode!)
//   - Arbitrary non-divisible (M, N, K) boundary masking + zero-spill register layouts
//   - Bijective XOR-swizzled SMEM double buffering + snake/row/col HMMA ordering

#include "../include/cubean/arch_backend.h"
#include "generic_wmma.h"
#include <sstream>
#include <cstdio>

namespace cubean {

class Sm70VoltaBackend : public ArchBackend {
public:
    const char *backend_name() const override { return "sm70_volta"; }

    void populate_atoms(ArchProfile &prof) const override {
        prof.num_atoms = 2;

        // Atom 0: Native Volta PTX mma.sync.aligned.m8n8k4 (warp-level 16x16x4)
        {
            MatMulAtomSpec &a = prof.atoms[0];
            std::memset(&a, 0, sizeof(a));
            a.id = 0;
            std::snprintf(a.name, sizeof(a.name), "ptx.hmma884.16x16x4");
            a.m = 16; a.n = 16; a.k = 4;
            a.warps_per_group = 1;
            a.dtype_a   = static_cast<uint8_t>(ElemDtype::FP16);
            a.dtype_b   = static_cast<uint8_t>(ElemDtype::FP16);
            a.dtype_acc = static_cast<uint8_t>(ElemDtype::FP32);
            a.regs_a = 2; a.regs_b = 2; a.regs_c = 8;
            a.reads_smem_direct = 0;
            a.is_ptx_native = 1;
            a.sustained_tflops = prof.wmma_fp16_tflops * 1.04f;
            a.issue_cycles = 8.0f;
        }

        // Atom 1: Portable WMMA 16x16x16 fallback
        {
            MatMulAtomSpec &a = prof.atoms[1];
            std::memset(&a, 0, sizeof(a));
            a.id = 1;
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
    }

    // Exact hardware-probed Volta sm_70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 mapping!
    FragCoord frag_C_coord(int atom_id, int lane, int elem) const override {
        if (atom_id == 1) {
            int idx = lane * 8 + elem;
            return {idx / 16, idx % 16};
        }
        int qp_m = (lane >> 2) & 1;
        int qp_n = (lane >> 3) & 1;
        int hi   = (lane >> 4) & 1;
        int out_r0 = 8 * qp_m + 4 * hi + (lane & 1);
        int out_r1 = out_r0 + 2;
        int out_c0 = 8 * qp_n + (lane & 2);
        int out_c2 = out_c0 + 4;
        switch (elem) {
            case 0: return {out_r0, out_c0 + 0};
            case 1: return {out_r0, out_c0 + 1};
            case 2: return {out_r1, out_c0 + 0};
            case 3: return {out_r1, out_c0 + 1};
            case 4: return {out_r0, out_c2 + 0};
            case 5: return {out_r0, out_c2 + 1};
            case 6: return {out_r1, out_c2 + 0};
            default: return {out_r1, out_c2 + 1};
        }
    }

    ResourceEst estimate_resources(const CuBeanGenome &g, const ArchProfile &p) const override {
        if (g.tile.atom_idx == 1) {
            GenericWmmaBackend gw;
            CuBeanGenome g0 = g;
            g0.tile.atom_idx = 0;
            ArchProfile p0 = p;
            gw.populate_atoms(p0);
            return gw.estimate_resources(g0, p0);
        }

        ResourceEst r{};
        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(p, BM, BN, BK, WM, WN, wm, wn, thr);
        int wm_t = WM / 16;
        int wn_t = WN / 16;
        int stages = std::min(2, g.num_stages());
        int k4 = BK / 4;
        // Double-buffered uint2 (4 halfs = 8B) XOR-swizzled SMEM
        int ab_smem = stages * (BM + BN) * k4 * 8;
        int pack_mode = g.pre.hdr.pack_mode;
        bool use_split_smem = (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) &&
                              (g.tile.accum_placement == 1);
        // Split-SMEM stages odd-row accumulators as float2[warps][wm_t*wn_t*4][32] = zero bank conflicts
        int c1_smem = use_split_smem ? (wm * wn * wm_t * wn_t * 4 * 32 * 8) : 0;
        r.smem_bytes = ab_smem + c1_smem;

        // Register footprint model (calibrated directly to Volta ptxas!)
        int tile_regs = wm_t * wn_t * 8;
        int acc_sets = 1;
        if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            acc_sets = use_split_smem ? 2 : 3; // p + c0 (+ c1 if all-reg)
        } else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) {
            acc_sets = 5; // p + c00 + c01 + c10 + c11
        }
        int frag_regs = 2 * (wm_t + wn_t) * 2; // double-buffered LDS.64 fragments
        r.est_regs_per_thread = acc_sets * tile_regs + frag_regs + 44;
        r.est_spill_bytes = (r.est_regs_per_thread > p.max_regs_per_thread)
                                ? (r.est_regs_per_thread - p.max_regs_per_thread) * 4
                                : 0;
        r.threads_per_cta = thr;

        if (thr > 1024 || r.smem_bytes > p.max_smem_per_block_optin || (BK != 16 && BK != 32)) {
            r.fits_hardware = false;
            if (BK != 16 && BK != 32) r.reason = "sm70 PTX backend requires BK in {16, 32}";
            else if (thr > 1024)      r.reason = "threads_per_cta > 1024";
            else                      r.reason = "smem_bytes(" + std::to_string(r.smem_bytes) + ") > max_smem_optin";
            return r;
        }
        int ctas_smem = p.max_smem_per_sm / std::max(r.smem_bytes, 1);
        int ctas_thr  = p.max_threads_per_sm / std::max(thr, 1);
        int ctas_reg  = p.max_regs_per_sm / std::max(thr * std::min(r.est_regs_per_thread, 255), 1);
        r.ctas_per_sm = std::max(1, std::min({ctas_smem, ctas_thr, ctas_reg, p.max_blocks_per_sm}));
        r.occupancy   = static_cast<float>(r.ctas_per_sm * thr) / static_cast<float>(p.max_threads_per_sm);
        r.est_bank_conflict_factor = (g.tile.swz_B >= 2) ? 1.0f : 1.35f;
        r.fits_hardware = true;
        r.reason = "OK";
        return r;
    }

    std::string emit_gemm_kernel(
        const CuBeanGenome &g,
        const ArchProfile &p,
        const std::string &kernel_name
    ) const override {
        if (g.tile.atom_idx == 1) {
            GenericWmmaBackend gw;
            CuBeanGenome g0 = g;
            g0.tile.atom_idx = 0;
            ArchProfile p0 = p;
            gw.populate_atoms(p0);
            return gw.emit_gemm_kernel(g0, p0, kernel_name);
        }

        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(p, BM, BN, BK, WM, WN, wm, wn, thr);
        int wm_t = WM / 16;
        int wn_t = WN / 16;
        int k4_steps = BK / 4; // 4 (BK=16) or 8 (BK=32)
        int stages   = (g.num_stages() >= 2) ? 2 : 1;
        int swz_mask = (g.tile.swz_B > 0) ? ((1 << std::min<int>(g.tile.swz_B, (BK == 32 ? 3 : 2))) - 1) : 0;
        int cta_swz  = (g.tile.cta_swizzle == 0) ? 1 : (1 << g.tile.cta_swizzle);
        int pack_mode = g.pre.hdr.pack_mode;
        int pm = g.pack_factor_m();
        int pn = g.pack_factor_n();
        bool use_split_smem = (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) &&
                              (g.tile.accum_placement == 1);
        int k_dec = g.k_dec_value();
        if (pack_mode == 0) k_dec = 0;
        else if (k_dec <= 0 || k_dec < BK || (k_dec % BK) != 0) k_dec = BK;
        int stages_per_dec = (k_dec > 0) ? (k_dec / BK) : 0;

        int est_ctas = (wm_t * wn_t <= 2 && !use_split_smem) ? 2 : 1;
        std::string post_ssa = emit_ssa_scalar_chain(g.post.post_final, L_FINAL_OPS, "v", g.post.final_out_regs[0]);

        std::ostringstream os;
        // Zero headers needed — pure NVRTC built-in types + inline Volta PTX!
        os << "// Auto-generated by CuBean Sm70VoltaBackend\n"
           << "typedef unsigned int   u32;\n"
           << "typedef unsigned short u16;\n"
           << "typedef unsigned long long u64;\n\n"
           << "__device__ __forceinline__ void mma_m8n8k4_f32(float d[8], const u32 a[2], const u32 b[2]) {\n"
           << "  asm volatile(\n"
           << "    \"mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 \"\n"
           << "    \"{%0, %1, %2, %3, %4, %5, %6, %7}, \"\n"
           << "    \"{%8, %9}, {%10, %11}, \"\n"
           << "    \"{%0, %1, %2, %3, %4, %5, %6, %7};\\n\"\n"
           << "    : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3]),\n"
           << "      \"+f\"(d[4]), \"+f\"(d[5]), \"+f\"(d[6]), \"+f\"(d[7])\n"
           << "    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(b[0]), \"r\"(b[1])\n"
           << "  );\n"
           << "}\n\n"
           << "__device__ __forceinline__ uint2 load_u16x4_safe(const u16* base, int r, int k0, int R_lim, int K_lim) {\n"
           << "  if (r >= R_lim || k0 >= K_lim) return make_uint2(0u, 0u);\n"
           << "  if (k0 + 4 <= K_lim && (((u64)(base + (u64)r * K_lim + k0) & 7ULL) == 0ULL)) {\n"
           << "    return *reinterpret_cast<const uint2*>(base + (u64)r * K_lim + k0);\n"
           << "  }\n"
           << "  u16 t[4] = {0, 0, 0, 0};\n"
           << "  const u16* rowp = base + (u64)r * K_lim + k0;\n"
           << "  #pragma unroll\n"
           << "  for (int i = 0; i < 4; ++i) if (k0 + i < K_lim) t[i] = rowp[i];\n"
           << "  return make_uint2((u32)t[0] | ((u32)t[1] << 16), (u32)t[2] | ((u32)t[3] << 16));\n"
           << "}\n\n"
           << "__device__ __forceinline__ float apply_post_final(float v) {\n"
           << post_ssa
           << "  return v;\n"
           << "}\n\n"
           << "extern \"C\" __global__ void __launch_bounds__(" << thr << ", " << est_ctas << ")\n"
           << kernel_name << "(\n"
           << "    const u16*   __restrict__ Ap,\n"
           << "    const u16*   __restrict__ Bp,\n"
           << "    const float* __restrict__ SA,\n"
           << "    const float* __restrict__ SB,\n"
           << "    float*       __restrict__ Out,\n"
           << "    int M_unpacked, int N_unpacked, int K, float beta)\n"
           << "{\n"
           << "  constexpr int BM_P = " << BM << ", BN_P = " << BN << ", BK = " << BK << ";\n"
           << "  constexpr int K4_STEPS = " << k4_steps << ", STAGES = " << stages << ";\n"
           << "  constexpr int WM_T = " << wm_t << ", WN_T = " << wn_t << ";\n"
           << "  constexpr int WARPS_M = " << wm << ", WARPS_N = " << wn << ";\n"
           << "  constexpr int THR = " << thr << ";\n"
           << "  constexpr int SWZ_MASK = " << swz_mask << ";\n"
           << "  constexpr int CTA_SWZ = " << cta_swz << ";\n"
           << "  constexpr int PM = " << pm << ", PN = " << pn << ";\n"
           << "  constexpr int PACK_MODE = " << pack_mode << ";\n"
           << "  constexpr int STAGES_PER_DEC = " << stages_per_dec << ";\n"
           << "  const float inv_beta = (beta > 0.0f) ? (1.0f / beta) : 0.0f;\n\n"
           << "  int M_p = (M_unpacked + PM - 1) / PM;\n"
           << "  int N_p = (N_unpacked + PN - 1) / PN;\n"
           << "  int grid_m = (M_p + BM_P - 1) / BM_P;\n"
           << "  int grid_n = (N_p + BN_P - 1) / BN_P;\n"
           << "  int lin = blockIdx.y * gridDim.x + blockIdx.x;\n"
           << "  int grp_sz = grid_m * CTA_SWZ;\n"
           << "  int grp_id = lin / grp_sz;\n"
           << "  int first_n = grp_id * CTA_SWZ;\n"
           << "  int grp_n = (grid_n - first_n < CTA_SWZ) ? (grid_n - first_n) : CTA_SWZ;\n"
           << "  if (grp_n <= 0) return;\n"
           << "  int in_grp = lin - grp_id * grp_sz;\n"
           << "  int cta_m_p = (in_grp / grp_n) * BM_P;\n"
           << "  int cta_n_p = (first_n + (in_grp % grp_n)) * BN_P;\n"
           << "  if (cta_m_p >= M_p || cta_n_p >= N_p) return;\n\n"
           << "  extern __shared__ char smem_raw[];\n"
           << "  auto smA = reinterpret_cast<uint2 (*)[BM_P][K4_STEPS]>(smem_raw);\n"
           << "  auto smB = reinterpret_cast<uint2 (*)[BN_P][K4_STEPS]>(smem_raw + STAGES * BM_P * K4_STEPS * 8);\n";

        if (use_split_smem) {
            os << "  float2* smC1 = reinterpret_cast<float2*>(smem_raw + STAGES * (BM_P + BN_P) * K4_STEPS * 8);\n";
        }

        os << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
           << "  int wm = wid / WARPS_N, wn = wid % WARPS_N;\n"
           << "  int qp_m = (lane >> 2) & 1, qp_n = (lane >> 3) & 1, hi = (lane >> 4) & 1, sub = lane & 3;\n"
           << "  int ar = 8 * qp_m + 4 * hi + sub;\n"
           << "  int bc = 8 * qp_n + 4 * hi + sub;\n"
           << "  int out_r0 = 8 * qp_m + 4 * hi + (lane & 1);\n"
           << "  int out_r1 = out_r0 + 2;\n"
           << "  int out_c0 = 8 * qp_n + (lane & 2);\n"
           << "  int out_c2 = out_c0 + 4;\n\n";

        // Declare accumulators
        os << "  float p[WM_T][WN_T][8];\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm)\n"
           << "    #pragma unroll\n"
           << "    for (int tn = 0; tn < WN_T; ++tn)\n"
           << "      #pragma unroll\n"
           << "      for (int i = 0; i < 8; ++i) p[tm][tn][i] = 0.0f;\n";

        if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            os << "  float c0[WM_T][WN_T][8];\n"
               << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm)\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn)\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < 8; ++i) c0[tm][tn][i] = 0.0f;\n";
            if (use_split_smem) {
                os << "  float2* my_c1 = smC1 + wid * (WM_T * WN_T * 4 * 32) + lane;\n"
                   << "  #pragma unroll\n"
                   << "  for (int idx = 0; idx < WM_T * WN_T * 4; ++idx) my_c1[idx * 32] = make_float2(0.0f, 0.0f);\n";
            } else {
                os << "  float c1[WM_T][WN_T][8];\n"
                   << "  #pragma unroll\n"
                   << "  for (int tm = 0; tm < WM_T; ++tm)\n"
                   << "    #pragma unroll\n"
                   << "    for (int tn = 0; tn < WN_T; ++tn)\n"
                   << "      #pragma unroll\n"
                   << "      for (int i = 0; i < 8; ++i) c1[tm][tn][i] = 0.0f;\n";
            }
        } else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) {
            os << "  float c00[WM_T][WN_T][8], c01[WM_T][WN_T][8], c10[WM_T][WN_T][8], c11[WM_T][WN_T][8];\n"
               << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm)\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn)\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < 8; ++i) {\n"
               << "        c00[tm][tn][i] = 0.0f; c01[tm][tn][i] = 0.0f;\n"
               << "        c10[tm][tn][i] = 0.0f; c11[tm][tn][i] = 0.0f;\n"
               << "      }\n";
        }

        // Precompute warp SMEM row offsets & XOR swizzle tags
        os << "  int am[WM_T], asw[WM_T], bm[WN_T], bsw[WN_T];\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) { am[tm] = wm * (WM_T * 16) + tm * 16 + ar; asw[tm] = (am[tm] >> 1) & SWZ_MASK; }\n"
           << "  #pragma unroll\n"
           << "  for (int tn = 0; tn < WN_T; ++tn) { bm[tn] = wn * (WN_T * 16) + tn * 16 + bc; bsw[tn] = (bm[tn] >> 1) & SWZ_MASK; }\n\n";

        // Fast vectorized global load helper:
        // Uses 128-bit LDG.128 (uint4 = 8 halfs = 2 uint2s) when BK==32 and vec_load==128b,
        // otherwise 64-bit LDG.64 (uint2), with automatic exact fallback on boundary tiles.
        bool use_ldg128 = (BK == 32) && (g.sched.vec_load_a == 2) && (g.sched.vec_load_b == 2);
        os << "  bool full_tile = (cta_m_p + BM_P <= M_p) && (cta_n_p + BN_P <= N_p) && ((K & (BK - 1)) == 0);\n";
        if (use_ldg128) {
            os << "  constexpr int K8_STEPS = K4_STEPS / 2;\n"
               << "  constexpr int A_ELEMS = BM_P * K8_STEPS;\n"
               << "  constexpr int B_ELEMS = BN_P * K8_STEPS;\n"
               << "  constexpr int A_ITERS = (A_ELEMS + THR - 1) / THR;\n"
               << "  constexpr int B_ITERS = (B_ELEMS + THR - 1) / THR;\n"
               << "  uint4 rA[A_ITERS], rB[B_ITERS];\n\n"
               << "  auto load_gmem = [&](int st) {\n"
               << "    int k_base = st * BK;\n"
               << "    if (full_tile) {\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < A_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < A_ELEMS) {\n"
               << "          int r = idx / K8_STEPS, k8 = idx - r * K8_STEPS;\n"
               << "          rA[i] = *reinterpret_cast<const uint4*>(Ap + (u64)(cta_m_p + r) * K + k_base + k8 * 8);\n"
               << "        }\n"
               << "      }\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < B_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < B_ELEMS) {\n"
               << "          int r = idx / K8_STEPS, k8 = idx - r * K8_STEPS;\n"
               << "          rB[i] = *reinterpret_cast<const uint4*>(Bp + (u64)(cta_n_p + r) * K + k_base + k8 * 8);\n"
               << "        }\n"
               << "      }\n"
               << "    } else {\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < A_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < A_ELEMS) {\n"
               << "          int r = idx / K8_STEPS, k8 = idx - r * K8_STEPS;\n"
               << "          uint2 lo = load_u16x4_safe(Ap, cta_m_p + r, k_base + k8 * 8,     M_p, K);\n"
               << "          uint2 hi = load_u16x4_safe(Ap, cta_m_p + r, k_base + k8 * 8 + 4, M_p, K);\n"
               << "          rA[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n"
               << "        }\n"
               << "      }\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < B_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < B_ELEMS) {\n"
               << "          int r = idx / K8_STEPS, k8 = idx - r * K8_STEPS;\n"
               << "          uint2 lo = load_u16x4_safe(Bp, cta_n_p + r, k_base + k8 * 8,     N_p, K);\n"
               << "          uint2 hi = load_u16x4_safe(Bp, cta_n_p + r, k_base + k8 * 8 + 4, N_p, K);\n"
               << "          rB[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n"
               << "        }\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n"
               << "  auto store_smem = [&](int buf) {\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < A_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < A_ELEMS) {\n"
               << "        int r = idx / K8_STEPS, k8 = idx - r * K8_STEPS, sw = (r >> 1) & SWZ_MASK;\n"
               << "        smA[buf][r][(2 * k8) ^ sw]     = make_uint2(rA[i].x, rA[i].y);\n"
               << "        smA[buf][r][(2 * k8 + 1) ^ sw] = make_uint2(rA[i].z, rA[i].w);\n"
               << "      }\n"
               << "    }\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < B_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < B_ELEMS) {\n"
               << "        int r = idx / K8_STEPS, k8 = idx - r * K8_STEPS, sw = (r >> 1) & SWZ_MASK;\n"
               << "        smB[buf][r][(2 * k8) ^ sw]     = make_uint2(rB[i].x, rB[i].y);\n"
               << "        smB[buf][r][(2 * k8 + 1) ^ sw] = make_uint2(rB[i].z, rB[i].w);\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n";
        } else {
            os << "  constexpr int A_ELEMS = BM_P * K4_STEPS;\n"
               << "  constexpr int B_ELEMS = BN_P * K4_STEPS;\n"
               << "  constexpr int A_ITERS = (A_ELEMS + THR - 1) / THR;\n"
               << "  constexpr int B_ITERS = (B_ELEMS + THR - 1) / THR;\n"
               << "  uint2 rA[A_ITERS], rB[B_ITERS];\n\n"
               << "  auto load_gmem = [&](int st) {\n"
               << "    int k_base = st * BK;\n"
               << "    if (full_tile) {\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < A_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < A_ELEMS) {\n"
               << "          int r = idx / K4_STEPS, k4 = idx - r * K4_STEPS;\n"
               << "          rA[i] = *reinterpret_cast<const uint2*>(Ap + (u64)(cta_m_p + r) * K + k_base + k4 * 4);\n"
               << "        }\n"
               << "      }\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < B_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < B_ELEMS) {\n"
               << "          int r = idx / K4_STEPS, k4 = idx - r * K4_STEPS;\n"
               << "          rB[i] = *reinterpret_cast<const uint2*>(Bp + (u64)(cta_n_p + r) * K + k_base + k4 * 4);\n"
               << "        }\n"
               << "      }\n"
               << "    } else {\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < A_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < A_ELEMS) {\n"
               << "          int r = idx / K4_STEPS, k4 = idx - r * K4_STEPS;\n"
               << "          rA[i] = load_u16x4_safe(Ap, cta_m_p + r, k_base + k4 * 4, M_p, K);\n"
               << "        }\n"
               << "      }\n"
               << "      #pragma unroll\n"
               << "      for (int i = 0; i < B_ITERS; ++i) {\n"
               << "        int idx = tid + i * THR;\n"
               << "        if (idx < B_ELEMS) {\n"
               << "          int r = idx / K4_STEPS, k4 = idx - r * K4_STEPS;\n"
               << "          rB[i] = load_u16x4_safe(Bp, cta_n_p + r, k_base + k4 * 4, N_p, K);\n"
               << "        }\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n"
               << "  auto store_smem = [&](int buf) {\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < A_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < A_ELEMS) {\n"
               << "        int r = idx / K4_STEPS, k4 = idx - r * K4_STEPS;\n"
               << "        smA[buf][r][k4 ^ ((r >> 1) & SWZ_MASK)] = rA[i];\n"
               << "      }\n"
               << "    }\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < B_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < B_ELEMS) {\n"
               << "        int r = idx / K4_STEPS, k4 = idx - r * K4_STEPS;\n"
               << "        smB[buf][r][k4 ^ ((r >> 1) & SWZ_MASK)] = rB[i];\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n";
        }

        // Main double-buffered pipeline loop
        os << "  int nst = (K + BK - 1) / BK;\n"
           << "  if (nst > 0) { load_gmem(0); store_smem(0); }\n"
           << "  __syncthreads();\n\n"
           << "  for (int st = 0; st < nst; ++st) {\n"
           << "    int cb = (STAGES == 2) ? (st & 1) : 0;\n"
           << "    int nb = (STAGES == 2) ? (cb ^ 1) : 0;\n"
           << "    if (st + 1 < nst) load_gmem(st + 1);\n\n"
           << "    u32 fA[2][WM_T][2], fB[2][WN_T][2];\n"
           << "    #pragma unroll\n"
           << "    for (int tm = 0; tm < WM_T; ++tm) { uint2 v = smA[cb][am[tm]][0 ^ asw[tm]]; fA[0][tm][0] = v.x; fA[0][tm][1] = v.y; }\n"
           << "    #pragma unroll\n"
           << "    for (int tn = 0; tn < WN_T; ++tn) { uint2 v = smB[cb][bm[tn]][0 ^ bsw[tn]]; fB[0][tn][0] = v.x; fB[0][tn][1] = v.y; }\n\n"
           << "    #pragma unroll\n"
           << "    for (int k4 = 0; k4 < K4_STEPS; ++k4) {\n"
           << "      int fc = k4 & 1, fn = fc ^ 1;\n"
           << "      if (k4 + 1 < K4_STEPS) {\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) { uint2 v = smA[cb][am[tm]][(k4 + 1) ^ asw[tm]]; fA[fn][tm][0] = v.x; fA[fn][tm][1] = v.y; }\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn) { uint2 v = smB[cb][bm[tn]][(k4 + 1) ^ bsw[tn]]; fB[fn][tn][0] = v.x; fB[fn][tn][1] = v.y; }\n"
           << "      }\n";

        // Emit MMA order (row_major / col_major / snake_m / snake_n)
        if (g.sched.mma_order == 2) {
            // Snake M (minimizes register-reuse cache thrashing on Volta!)
            for (int tm = 0; tm < wm_t; ++tm) {
                if ((tm & 1) == 0) {
                    for (int tn = 0; tn < wn_t; ++tn)
                        os << "      mma_m8n8k4_f32(p[" << tm << "][" << tn << "], fA[fc][" << tm << "], fB[fc][" << tn << "]);\n";
                } else {
                    for (int tn = wn_t - 1; tn >= 0; --tn)
                        os << "      mma_m8n8k4_f32(p[" << tm << "][" << tn << "], fA[fc][" << tm << "], fB[fc][" << tn << "]);\n";
                }
            }
        } else if (g.sched.mma_order == 1) {
            for (int tn = 0; tn < wn_t; ++tn)
                for (int tm = 0; tm < wm_t; ++tm)
                    os << "      mma_m8n8k4_f32(p[" << tm << "][" << tn << "], fA[fc][" << tm << "], fB[fc][" << tn << "]);\n";
        } else {
            for (int tm = 0; tm < wm_t; ++tm)
                for (int tn = 0; tn < wn_t; ++tn)
                    os << "      mma_m8n8k4_f32(p[" << tm << "][" << tn << "], fA[fc][" << tm << "], fB[fc][" << tn << "]);\n";
        }
        os << "    }\n\n";

        // Stage 4b: Periodic in-register K_DEC decode for packed modes
        if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            os << "    if (((st + 1) % STAGES_PER_DEC) == 0 || (st + 1) == nst) {\n"
               << "      #pragma unroll\n"
               << "      for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "        #pragma unroll\n"
               << "        for (int tn = 0; tn < WN_T; ++tn) {\n";
            if (use_split_smem) {
                os << "          int base = (tm * WN_T + tn) * 4;\n"
                   << "          #pragma unroll\n"
                   << "          for (int q = 0; q < 4; ++q) {\n"
                   << "            float p0 = p[tm][tn][2 * q], p1 = p[tm][tn][2 * q + 1];\n"
                   << "            float y0_0 = rintf(p0 * inv_beta), y0_1 = rintf(p1 * inv_beta);\n"
                   << "            float y1_0 = fmaf(-beta, y0_0, p0), y1_1 = fmaf(-beta, y0_1, p1);\n"
                   << "            c0[tm][tn][2 * q]     += y0_0;\n"
                   << "            c0[tm][tn][2 * q + 1] += y0_1;\n"
                   << "            float2 old = my_c1[(base + q) * 32];\n"
                   << "            my_c1[(base + q) * 32] = make_float2(old.x + y1_0, old.y + y1_1);\n"
                   << "            p[tm][tn][2 * q] = 0.0f; p[tm][tn][2 * q + 1] = 0.0f;\n"
                   << "          }\n";
            } else {
                os << "          #pragma unroll\n"
                   << "          for (int i = 0; i < 8; ++i) {\n"
                   << "            float pv = p[tm][tn][i];\n"
                   << "            float y0 = rintf(pv * inv_beta);\n"
                   << "            float y1 = fmaf(-beta, y0, pv);\n"
                   << "            c0[tm][tn][i] += y0;\n"
                   << "            c1[tm][tn][i] += y1;\n"
                   << "            p[tm][tn][i] = 0.0f;\n"
                   << "          }\n";
            }
            os << "        }\n"
               << "      }\n"
               << "    }\n";
        } else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) {
            os << "    if (((st + 1) % STAGES_PER_DEC) == 0 || (st + 1) == nst) {\n"
               << "      #pragma unroll\n"
               << "      for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "        #pragma unroll\n"
               << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "          #pragma unroll\n"
               << "          for (int i = 0; i < 8; ++i) {\n"
               << "            float s  = p[tm][tn][i];\n"
               << "            float q1 = rintf(s * inv_beta);\n"
               << "            float d0 = fmaf(-beta, q1, s);   // odd M, odd N (c11)\n"
               << "            float q2 = rintf(q1 * inv_beta);\n"
               << "            float d1 = fmaf(-beta, q2, q1);  // even M, odd N (c01)\n"
               << "            float d3 = rintf(q2 * inv_beta); // even M, even N (c00)\n"
               << "            float d2 = fmaf(-beta, d3, q2);  // odd M, even N (c10)\n"
               << "            c00[tm][tn][i] += d3; c01[tm][tn][i] += d1;\n"
               << "            c10[tm][tn][i] += d2; c11[tm][tn][i] += d0;\n"
               << "            p[tm][tn][i] = 0.0f;\n"
               << "          }\n"
               << "        }\n"
               << "      }\n"
               << "    }\n";
        }

        os << "    if (st + 1 < nst) { if (STAGES == 1) __syncthreads(); store_smem(nb); __syncthreads(); }\n"
           << "  }\n\n";

        // Stage 4c: Write-only Epilogue (coalesced float2/float4 fast path when epilogue_mode==1 & aligned)
        bool use_coal_epi = (g.sched.epilogue_mode == 1);
        os << "  auto write_elem = [&](int r, int c, float val) {\n"
           << "    if (r < M_unpacked && c < N_unpacked) {\n"
           << "      if (SA) val *= SA[r];\n"
           << "      if (SB) val *= SB[c];\n"
           << "      Out[(u64)r * N_unpacked + c] = apply_post_final(val);\n"
           << "    }\n"
           << "  };\n";
        if (use_coal_epi) {
            os << "  bool fast_epi = full_tile && ((M_unpacked & 1) == 0) && ((N_unpacked & 3) == 0);\n"
               << "  auto write_f2 = [&](int r, int c, float v0, float v1) {\n"
               << "    if (fast_epi) {\n"
               << "      float sa = SA ? SA[r] : 1.0f;\n"
               << "      float2 sb = SB ? *reinterpret_cast<const float2*>(SB + c) : make_float2(1.0f, 1.0f);\n"
               << "      *reinterpret_cast<float2*>(Out + (u64)r * N_unpacked + c) =\n"
               << "          make_float2(apply_post_final(v0 * sa * sb.x), apply_post_final(v1 * sa * sb.y));\n"
               << "    } else { write_elem(r, c, v0); write_elem(r, c + 1, v1); }\n"
               << "  };\n"
               << "  auto write_f4 = [&](int r, int c, float v0, float v1, float v2, float v3) {\n"
               << "    if (fast_epi) {\n"
               << "      float sa = SA ? SA[r] : 1.0f;\n"
               << "      float4 sb = SB ? *reinterpret_cast<const float4*>(SB + c) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);\n"
               << "      *reinterpret_cast<float4*>(Out + (u64)r * N_unpacked + c) =\n"
               << "          make_float4(apply_post_final(v0 * sa * sb.x), apply_post_final(v1 * sa * sb.y),\n"
               << "                      apply_post_final(v2 * sa * sb.z), apply_post_final(v3 * sa * sb.w));\n"
               << "    } else {\n"
               << "      write_elem(r, c, v0); write_elem(r, c + 1, v1); write_elem(r, c + 2, v2); write_elem(r, c + 3, v3);\n"
               << "    }\n"
               << "  };\n\n";
        } else {
            os << "  auto write_f2 = [&](int r, int c, float v0, float v1) { write_elem(r, c, v0); write_elem(r, c + 1, v1); };\n"
               << "  auto write_f4 = [&](int r, int c, float v0, float v1, float v2, float v3) {\n"
               << "    write_elem(r, c, v0); write_elem(r, c + 1, v1); write_elem(r, c + 2, v2); write_elem(r, c + 3, v3);\n"
               << "  };\n\n";
        }

        if (pack_mode == static_cast<int>(PackMode::NONE)) {
            os << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "    int r0 = cta_m_p + wm * (WM_T * 16) + tm * 16 + out_r0;\n"
               << "    int r1 = cta_m_p + wm * (WM_T * 16) + tm * 16 + out_r1;\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "      int c0 = cta_n_p + wn * (WN_T * 16) + tn * 16 + out_c0;\n"
               << "      int c2 = cta_n_p + wn * (WN_T * 16) + tn * 16 + out_c2;\n"
               << "      write_f2(r0, c0, p[tm][tn][0], p[tm][tn][1]);\n"
               << "      write_f2(r1, c0, p[tm][tn][2], p[tm][tn][3]);\n"
               << "      write_f2(r0, c2, p[tm][tn][4], p[tm][tn][5]);\n"
               << "      write_f2(r1, c2, p[tm][tn][6], p[tm][tn][7]);\n"
               << "    }\n"
               << "  }\n";
        } else if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            os << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "    int rb = cta_m_p + wm * (WM_T * 16) + tm * 16;\n"
               << "    int r0e = 2 * (rb + out_r0), r0o = r0e + 1;\n"
               << "    int r1e = 2 * (rb + out_r1), r1o = r1e + 1;\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "      int col0 = cta_n_p + wn * (WN_T * 16) + tn * 16 + out_c0;\n"
               << "      int col2 = cta_n_p + wn * (WN_T * 16) + tn * 16 + out_c2;\n";
            if (use_split_smem) {
                os << "      int base = (tm * WN_T + tn) * 4;\n"
                   << "      float2 v0 = my_c1[(base + 0) * 32], v1 = my_c1[(base + 1) * 32];\n"
                   << "      float2 v2 = my_c1[(base + 2) * 32], v3 = my_c1[(base + 3) * 32];\n"
                   << "      write_f2(r0e, col0, c0[tm][tn][0], c0[tm][tn][1]);\n"
                   << "      write_f2(r0o, col0, v0.x,          v0.y);\n"
                   << "      write_f2(r1e, col0, c0[tm][tn][2], c0[tm][tn][3]);\n"
                   << "      write_f2(r1o, col0, v1.x,          v1.y);\n"
                   << "      write_f2(r0e, col2, c0[tm][tn][4], c0[tm][tn][5]);\n"
                   << "      write_f2(r0o, col2, v2.x,          v2.y);\n"
                   << "      write_f2(r1e, col2, c0[tm][tn][6], c0[tm][tn][7]);\n"
                   << "      write_f2(r1o, col2, v3.x,          v3.y);\n";
            } else {
                os << "      write_f2(r0e, col0, c0[tm][tn][0], c0[tm][tn][1]);\n"
                   << "      write_f2(r0o, col0, c1[tm][tn][0], c1[tm][tn][1]);\n"
                   << "      write_f2(r1e, col0, c0[tm][tn][2], c0[tm][tn][3]);\n"
                   << "      write_f2(r1o, col0, c1[tm][tn][2], c1[tm][tn][3]);\n"
                   << "      write_f2(r0e, col2, c0[tm][tn][4], c0[tm][tn][5]);\n"
                   << "      write_f2(r0o, col2, c1[tm][tn][4], c1[tm][tn][5]);\n"
                   << "      write_f2(r1e, col2, c0[tm][tn][6], c0[tm][tn][7]);\n"
                   << "      write_f2(r1o, col2, c1[tm][tn][6], c1[tm][tn][7]);\n";
            }
            os << "    }\n"
               << "  }\n";
        } else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) {
            os << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "    int rb = cta_m_p + wm * (WM_T * 16) + tm * 16;\n"
               << "    int r0e = 2 * (rb + out_r0), r0o = r0e + 1;\n"
               << "    int r1e = 2 * (rb + out_r1), r1o = r1e + 1;\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "      int cb = cta_n_p + wn * (WN_T * 16) + tn * 16;\n"
               << "      int c0_e = 2 * (cb + out_c0);\n"
               << "      int c2_e = 2 * (cb + out_c2);\n"
               << "      write_f4(r0e, c0_e, c00[tm][tn][0], c01[tm][tn][0], c00[tm][tn][1], c01[tm][tn][1]);\n"
               << "      write_f4(r0o, c0_e, c10[tm][tn][0], c11[tm][tn][0], c10[tm][tn][1], c11[tm][tn][1]);\n"
               << "      write_f4(r1e, c0_e, c00[tm][tn][2], c01[tm][tn][2], c00[tm][tn][3], c01[tm][tn][3]);\n"
               << "      write_f4(r1o, c0_e, c10[tm][tn][2], c11[tm][tn][2], c10[tm][tn][3], c11[tm][tn][3]);\n"
               << "      write_f4(r0e, c2_e, c00[tm][tn][4], c01[tm][tn][4], c00[tm][tn][5], c01[tm][tn][5]);\n"
               << "      write_f4(r0o, c2_e, c10[tm][tn][4], c11[tm][tn][4], c10[tm][tn][5], c11[tm][tn][5]);\n"
               << "      write_f4(r1e, c2_e, c00[tm][tn][6], c01[tm][tn][6], c00[tm][tn][7], c01[tm][tn][7]);\n"
               << "      write_f4(r1o, c2_e, c10[tm][tn][6], c11[tm][tn][6], c10[tm][tn][7], c11[tm][tn][7]);\n"
               << "    }\n"
               << "  }\n";
        }

        os << "}\n";
        return os.str();
    }
};

} // namespace cubean
