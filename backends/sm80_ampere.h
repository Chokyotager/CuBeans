#pragma once
// CuBean — Ampere/Ada sm_80/86/89 Backend
//
// Native PTX lowering using:
//   - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (16x8x16 warp atom)
//   - cp.async.cg.shared.global + commit_group / wait_group (2-4 stage pipeline!)
//   - ldmatrix.sync.aligned.m8n8.x4.shared.b16 / x2 (conflict-free XOR-swizzled SMEM loads)
//   - Supports Dense FP16, ReverseBean 2x FP4 (with optional SPLIT_SMEM_50), and 4x Bilateral Ternary
//   - Compiles cleanly via NVRTC with --gpu-architecture=compute_80 (zero external headers!)

#include "../include/cubean/arch_backend.h"
#include "generic_wmma.h"
#include <sstream>
#include <cstdio>

namespace cubean {

class Sm80AmpereBackend : public ArchBackend {
public:
    const char *backend_name() const override { return "sm80_ampere"; }

    void populate_atoms(ArchProfile &prof) const override {
        prof.num_atoms = 2;

        // Atom 0: Native Ampere/Ada PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {
            MatMulAtomSpec &a = prof.atoms[0];
            std::memset(&a, 0, sizeof(a));
            a.id = 0;
            std::snprintf(a.name, sizeof(a.name), "ptx.mma16816.f16");
            a.m = 16; a.n = 8; a.k = 16;
            a.warps_per_group = 1;
            a.dtype_a   = static_cast<uint8_t>(ElemDtype::FP16);
            a.dtype_b   = static_cast<uint8_t>(ElemDtype::FP16);
            a.dtype_acc = static_cast<uint8_t>(ElemDtype::FP32);
            a.regs_a = 4; a.regs_b = 2; a.regs_c = 4; // 32 lanes x 4 floats = 128 = 16x8 exact!
            a.reads_smem_direct = 0;
            a.is_ptx_native = 1;
            a.sustained_tflops = (prof.wmma_fp16_tflops > 1.0f) ? (prof.wmma_fp16_tflops * 1.05f) : 280.0f;
            a.issue_cycles = 16.0f;
        }

        // Atom 1: Portable WMMA fallback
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
            a.sustained_tflops = (prof.wmma_fp16_tflops > 1.0f) ? prof.wmma_fp16_tflops : 250.0f;
            a.issue_cycles = 32.0f;
        }
    }

    // Exact IEEE/PTX ISA fragment C mapping for mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32:
    //   groupID = lane >> 2 (0..7), threadID_in_group = lane & 3 (0..3)
    //   d[0] -> (groupID,     2*tid + 0)
    //   d[1] -> (groupID,     2*tid + 1)
    //   d[2] -> (groupID + 8, 2*tid + 0)
    //   d[3] -> (groupID + 8, 2*tid + 1)
    // Exact 1-to-1 bijection of 32 lanes x 4 elems onto 16 x 8!
    FragCoord frag_C_coord(int atom_id, int lane, int elem) const override {
        if (atom_id == 1) {
            int idx = lane * 8 + elem;
            return {idx / 16, idx % 16};
        }
        int grp = lane >> 2;
        int tid = lane & 3;
        switch (elem) {
            case 0: return {grp,     2 * tid + 0};
            case 1: return {grp,     2 * tid + 1};
            case 2: return {grp + 8, 2 * tid + 0};
            default: return {grp + 8, 2 * tid + 1};
        }
    }

    ResourceEst estimate_resources(const CuBeanGenome &g, const ArchProfile &p) const override {
        if (g.tile.atom_idx == 1) {
            GenericWmmaBackend gw;
            CuBeanGenome g0 = g; g0.tile.atom_idx = 0;
            ArchProfile p0 = p; gw.populate_atoms(p0);
            return gw.estimate_resources(g0, p0);
        }
        ResourceEst r{};
        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(p, BM, BN, BK, WM, WN, wm, wn, thr);
        int wm_t = WM / 16;
        int wn_t = WN / 8;
        int stages = std::max(2, std::min(4, g.num_stages()));
        int k8 = BK / 8; // 8 halfs = 16B (1 cp.async.cg line!)
        int ab_smem = stages * (BM + BN) * k8 * 16;
        int pack_mode = g.pre.hdr.pack_mode;
        bool use_split_smem = (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) &&
                              (g.tile.accum_placement == 1);
        int c1_smem = use_split_smem ? (wm * wn * wm_t * wn_t * 2 * 32 * 8) : 0;
        r.smem_bytes = ab_smem + c1_smem;

        int tile_regs = wm_t * wn_t * 4;
        int acc_sets = 1;
        if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) acc_sets = use_split_smem ? 2 : 3;
        else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) acc_sets = 5;
        int frag_regs = (wm_t * 4 + wn_t * 2) * 2;
        r.est_regs_per_thread = acc_sets * tile_regs + frag_regs + 40;
        int cta_cap = (thr > 0) ? (p.max_regs_per_sm / thr) : p.max_regs_per_thread;
        int eff_lim = std::min(p.max_regs_per_thread, cta_cap);
        r.est_spill_bytes = (r.est_regs_per_thread > eff_lim) ? (r.est_regs_per_thread - eff_lim) * 4 : 0;
        r.threads_per_cta = thr;

        if (thr > 1024 || r.smem_bytes > p.max_smem_per_block_optin || (BK % 16) != 0) {
            r.fits_hardware = false;
            if ((BK % 16) != 0) r.reason = "sm80 requires BK multiple of 16";
            else if (thr > 1024) r.reason = "threads_per_cta > 1024";
            else r.reason = "smem_bytes > max_smem_optin";
            return r;
        }
        int ctas_smem = p.max_smem_per_sm / std::max(r.smem_bytes, 1);
        int ctas_thr  = p.max_threads_per_sm / std::max(thr, 1);
        int ctas_reg  = p.max_regs_per_sm / std::max(thr * std::min(r.est_regs_per_thread, 255), 1);
        r.ctas_per_sm = std::max(1, std::min({ctas_smem, ctas_thr, ctas_reg, p.max_blocks_per_sm}));
        r.occupancy   = static_cast<float>(r.ctas_per_sm * thr) / static_cast<float>(p.max_threads_per_sm);
        r.est_bank_conflict_factor = (g.tile.swz_B >= 2) ? 1.0f : 1.25f;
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
            CuBeanGenome g0 = g; g0.tile.atom_idx = 0;
            ArchProfile p0 = p; gw.populate_atoms(p0);
            return gw.emit_gemm_kernel(g0, p0, kernel_name);
        }

        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(p, BM, BN, BK, WM, WN, wm, wn, thr);
        int wm_t = WM / 16;
        int wn_t = WN / 8;
        int k16_steps = BK / 16;
        int k8_steps  = BK / 8;
        int stages = std::max(2, std::min(4, g.num_stages()));
        int swz_mask = (g.tile.swz_B > 0) ? ((1 << std::min<int>(g.tile.swz_B, (k8_steps >= 4 ? 2 : 1))) - 1) : 0;
        int cta_swz  = (g.tile.cta_swizzle == 0) ? 1 : (1 << g.tile.cta_swizzle);
        int pack_mode = g.pre.hdr.pack_mode;
        int pm = g.pack_factor_m();
        int pn = g.pack_factor_n();
        int k_dec = g.k_dec_value();
        if (pack_mode == 0) k_dec = 0;
        else if (k_dec <= 0 || k_dec < BK || (k_dec % BK) != 0) k_dec = BK;
        int stages_per_dec = (k_dec > 0) ? (k_dec / BK) : 0;
        std::string post_ssa = emit_ssa_scalar_chain(g.post.post_final, L_FINAL_OPS, "v", g.post.final_out_regs[0]);

        std::ostringstream os;
        os << "// Auto-generated by CuBean Sm80AmpereBackend (cp.async + ldmatrix + mma.m16n8k16)\n"
           << "typedef unsigned int   u32;\n"
           << "typedef unsigned short u16;\n"
           << "typedef unsigned long long u64;\n\n"
           << "__device__ __forceinline__ u32 smem_u32_ptr(const void* p) {\n"
           << "  u32 addr;\n"
           << "  asm volatile(\"{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\" : \"=r\"(addr) : \"l\"(p));\n"
           << "  return addr;\n"
           << "}\n\n"
           << "__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {\n"
           << "  u32 dst = smem_u32_ptr(smem_dst);\n"
           << "  int src_bytes = pred ? 16 : 0;\n"
           << "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\\n\"\n"
           << "               :: \"r\"(dst), \"l\"(gmem_src), \"r\"(src_bytes));\n"
           << "}\n\n"
           << "__device__ __forceinline__ void cp_async_commit() { asm volatile(\"cp.async.commit_group;\\n\"); }\n"
           << "template <int N> __device__ __forceinline__ void cp_async_wait() {\n"
           << "  asm volatile(\"cp.async.wait_group %0;\\n\" :: \"n\"(N));\n"
           << "}\n\n"
           << "__device__ __forceinline__ void ldmatrix_x4(u32 d[4], const void* smem_ptr) {\n"
           << "  u32 addr = smem_u32_ptr(smem_ptr);\n"
           << "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\\n\"\n"
           << "               : \"=r\"(d[0]), \"=r\"(d[1]), \"=r\"(d[2]), \"=r\"(d[3]) : \"r\"(addr));\n"
           << "}\n\n"
           << "__device__ __forceinline__ void ldmatrix_x2(u32 d[2], const void* smem_ptr) {\n"
           << "  u32 addr = smem_u32_ptr(smem_ptr);\n"
           << "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\\n\"\n"
           << "               : \"=r\"(d[0]), \"=r\"(d[1]) : \"r\"(addr));\n"
           << "}\n\n"
           << "__device__ __forceinline__ void mma_m16n8k16_f32(float d[4], const u32 a[4], const u32 b[2]) {\n"
           << "  asm volatile(\n"
           << "    \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
           << "    \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\\n\"\n"
           << "    : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3])\n"
           << "    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b[0]), \"r\"(b[1])\n"
           << "  );\n"
           << "}\n\n"
           << "__device__ __forceinline__ float apply_post_final(float v) {\n"
           << post_ssa
           << "  return v;\n"
           << "}\n\n"
           << "extern \"C\" __global__ void __launch_bounds__(" << thr << ")\n"
           << kernel_name << "(\n"
           << "    const u16*   __restrict__ Ap,\n"
           << "    const u16*   __restrict__ Bp,\n"
           << "    const float* __restrict__ SA,\n"
           << "    const float* __restrict__ SB,\n"
           << "    float*       __restrict__ Out,\n"
           << "    int M_unpacked, int N_unpacked, int K, float beta)\n"
           << "{\n"
           << "  constexpr int BM_P = " << BM << ", BN_P = " << BN << ", BK = " << BK << ";\n"
           << "  constexpr int K8 = " << k8_steps << ", K16 = " << k16_steps << ", STAGES = " << stages << ";\n"
           << "  constexpr int WM_T = " << wm_t << ", WN_T = " << wn_t << ";\n"
           << "  constexpr int WARPS_N = " << wn << ", THR = " << thr << ";\n"
           << "  constexpr int SWZ_MASK = " << swz_mask << ", CTA_SWZ = " << cta_swz << ";\n"
           << "  constexpr int PM = " << pm << ", PN = " << pn << ", PACK_MODE = " << pack_mode << ";\n"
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
           << "  auto smA = reinterpret_cast<uint4 (*)[BM_P][K8]>(smem_raw);\n"
           << "  auto smB = reinterpret_cast<uint4 (*)[BN_P][K8]>(smem_raw + STAGES * BM_P * K8 * 16);\n\n"
           << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
           << "  int wm = wid / WARPS_N, wn = wid % WARPS_N;\n"
           << "  int grp = lane >> 2, sub = lane & 3;\n\n"
           << "  float p[WM_T][WN_T][4];\n"
           << "  #pragma unroll\n"
           << "  for (int i = 0; i < WM_T; ++i)\n"
           << "    #pragma unroll\n"
           << "    for (int j = 0; j < WN_T; ++j)\n"
           << "      #pragma unroll\n"
           << "      for (int e = 0; e < 4; ++e) p[i][j][e] = 0.0f;\n";

        if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            os << "  float c0[WM_T][WN_T][4], c1[WM_T][WN_T][4];\n"
               << "  #pragma unroll\n"
               << "  for (int i = 0; i < WM_T; ++i)\n"
               << "    #pragma unroll\n"
               << "    for (int j = 0; j < WN_T; ++j)\n"
               << "      #pragma unroll\n"
               << "      for (int e = 0; e < 4; ++e) { c0[i][j][e] = 0.0f; c1[i][j][e] = 0.0f; }\n";
        } else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) {
            os << "  float c00[WM_T][WN_T][4], c01[WM_T][WN_T][4], c10[WM_T][WN_T][4], c11[WM_T][WN_T][4];\n"
               << "  #pragma unroll\n"
               << "  for (int i = 0; i < WM_T; ++i)\n"
               << "    #pragma unroll\n"
               << "    for (int j = 0; j < WN_T; ++j)\n"
               << "      #pragma unroll\n"
               << "      for (int e = 0; e < 4; ++e) { c00[i][j][e]=0; c01[i][j][e]=0; c10[i][j][e]=0; c11[i][j][e]=0; }\n";
        }

        // Multi-stage cp.async.cg ring-buffer pipeline
        os << "  auto issue_stage = [&](int st, int buf) {\n"
           << "    int k_base = st * BK;\n"
           << "    for (int idx = tid; idx < BM_P * K8; idx += THR) {\n"
           << "      int r = idx / K8, k8 = idx - r * K8;\n"
           << "      bool ok = (cta_m_p + r < M_p) && (k_base + k8 * 8 + 7 < K);\n"
           << "      cp_async_cg_16(&smA[buf][r][k8 ^ (r & SWZ_MASK)], Ap + (u64)(cta_m_p + r) * K + k_base + k8 * 8, ok);\n"
           << "    }\n"
           << "    for (int idx = tid; idx < BN_P * K8; idx += THR) {\n"
           << "      int r = idx / K8, k8 = idx - r * K8;\n"
           << "      bool ok = (cta_n_p + r < N_p) && (k_base + k8 * 8 + 7 < K);\n"
           << "      cp_async_cg_16(&smB[buf][r][k8 ^ (r & SWZ_MASK)], Bp + (u64)(cta_n_p + r) * K + k_base + k8 * 8, ok);\n"
           << "    }\n"
           << "    cp_async_commit();\n"
           << "  };\n\n"
           << "  int nst = (K + BK - 1) / BK;\n"
           << "  int pre = (nst < STAGES - 1) ? nst : (STAGES - 1);\n"
           << "  for (int s = 0; s < pre; ++s) issue_stage(s, s);\n\n"
           << "  for (int st = 0; st < nst; ++st) {\n"
           << "    if (st + STAGES - 1 < nst) issue_stage(st + STAGES - 1, (st + STAGES - 1) % STAGES);\n"
           << "    cp_async_wait<STAGES - 2>();\n"
           << "    __syncthreads();\n"
           << "    int cb = st % STAGES;\n"
           << "    #pragma unroll\n"
           << "    for (int k16 = 0; k16 < K16; ++k16) {\n"
           << "      u32 fA[WM_T][4], fB[WN_T][2];\n"
           << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "        int rA = wm * (WM_T * 16) + tm * 16 + (lane & 15);\n"
           << "        int k8 = k16 * 2 + ((lane >> 4) & 1);\n"
           << "        ldmatrix_x4(fA[tm], &smA[cb][rA][k8 ^ (rA & SWZ_MASK)]);\n"
           << "      }\n"
           << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "        int rB = wn * (WN_T * 8) + tn * 8 + (lane & 7);\n"
           << "        int k8 = k16 * 2 + ((lane >> 3) & 1);\n"
           << "        ldmatrix_x2(fB[tn], &smB[cb][rB][k8 ^ (rB & SWZ_MASK)]);\n"
           << "      }\n"
           << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm)\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn)\n"
           << "          mma_m16n8k16_f32(p[tm][tn], fA[tm], fB[tn]);\n"
           << "    }\n";

        if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            os << "    if (((st + 1) % STAGES_PER_DEC) == 0 || (st + 1) == nst) {\n"
               << "      #pragma unroll\n"
               << "      for (int tm = 0; tm < WM_T; ++tm)\n"
               << "        #pragma unroll\n"
               << "        for (int tn = 0; tn < WN_T; ++tn)\n"
               << "          #pragma unroll\n"
               << "          for (int e = 0; e < 4; ++e) {\n"
               << "            float pv = p[tm][tn][e]; float y0 = rintf(pv * inv_beta);\n"
               << "            c0[tm][tn][e] += y0; c1[tm][tn][e] += fmaf(-beta, y0, pv); p[tm][tn][e] = 0.0f;\n"
               << "          }\n"
               << "    }\n";
        } else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) {
            os << "    if (((st + 1) % STAGES_PER_DEC) == 0 || (st + 1) == nst) {\n"
               << "      #pragma unroll\n"
               << "      for (int tm = 0; tm < WM_T; ++tm)\n"
               << "        #pragma unroll\n"
               << "        for (int tn = 0; tn < WN_T; ++tn)\n"
               << "          #pragma unroll\n"
               << "          for (int e = 0; e < 4; ++e) {\n"
               << "            float s = p[tm][tn][e], q1 = rintf(s * inv_beta), d0 = fmaf(-beta, q1, s);\n"
               << "            float q2 = rintf(q1 * inv_beta), d1 = fmaf(-beta, q2, q1);\n"
               << "            float d3 = rintf(q2 * inv_beta), d2 = fmaf(-beta, d3, q2);\n"
               << "            c00[tm][tn][e]+=d3; c01[tm][tn][e]+=d1; c10[tm][tn][e]+=d2; c11[tm][tn][e]+=d0;\n"
               << "            p[tm][tn][e] = 0.0f;\n"
               << "          }\n"
               << "    }\n";
        }

        os << "    __syncthreads();\n"
           << "  }\n\n"
           << "  auto write_elem = [&](int r, int c, float val) {\n"
           << "    if (r < M_unpacked && c < N_unpacked) {\n"
           << "      if (SA) val *= SA[r]; if (SB) val *= SB[c];\n"
           << "      Out[(u64)r * N_unpacked + c] = apply_post_final(val);\n"
           << "    }\n"
           << "  };\n";

        if (pack_mode == static_cast<int>(PackMode::NONE)) {
            os << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "    int r0 = cta_m_p + wm * (WM_T * 16) + tm * 16 + grp;\n"
               << "    int r1 = r0 + 8;\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "      int c0 = cta_n_p + wn * (WN_T * 8) + tn * 8 + 2 * sub;\n"
               << "      write_elem(r0, c0, p[tm][tn][0]); write_elem(r0, c0 + 1, p[tm][tn][1]);\n"
               << "      write_elem(r1, c0, p[tm][tn][2]); write_elem(r1, c0 + 1, p[tm][tn][3]);\n"
               << "    }\n"
               << "  }\n";
        } else if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            os << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "    int rb = cta_m_p + wm * (WM_T * 16) + tm * 16;\n"
               << "    int r0e = 2 * (rb + grp), r0o = r0e + 1, r1e = 2 * (rb + grp + 8), r1o = r1e + 1;\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "      int c0p = cta_n_p + wn * (WN_T * 8) + tn * 8 + 2 * sub;\n"
               << "      write_elem(r0e, c0p, c0[tm][tn][0]); write_elem(r0e, c0p+1, c0[tm][tn][1]);\n"
               << "      write_elem(r0o, c0p, c1[tm][tn][0]); write_elem(r0o, c0p+1, c1[tm][tn][1]);\n"
               << "      write_elem(r1e, c0p, c0[tm][tn][2]); write_elem(r1e, c0p+1, c0[tm][tn][3]);\n"
               << "      write_elem(r1o, c0p, c1[tm][tn][2]); write_elem(r1o, c0p+1, c1[tm][tn][3]);\n"
               << "    }\n"
               << "  }\n";
        } else {
            os << "  #pragma unroll\n"
               << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "    int rb = cta_m_p + wm * (WM_T * 16) + tm * 16;\n"
               << "    int r0e = 2 * (rb + grp), r0o = r0e + 1, r1e = 2 * (rb + grp + 8), r1o = r1e + 1;\n"
               << "    #pragma unroll\n"
               << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
               << "      int cb = cta_n_p + wn * (WN_T * 8) + tn * 8 + 2 * sub;\n"
               << "      int c0e = 2 * cb, c0o = c0e + 1, c1e = 2 * (cb + 1), c1o = c1e + 1;\n"
               << "      write_elem(r0e, c0e, c00[tm][tn][0]); write_elem(r0e, c0o, c01[tm][tn][0]);\n"
               << "      write_elem(r0o, c0e, c10[tm][tn][0]); write_elem(r0o, c0o, c11[tm][tn][0]);\n"
               << "      write_elem(r0e, c1e, c00[tm][tn][1]); write_elem(r0e, c1o, c01[tm][tn][1]);\n"
               << "      write_elem(r0o, c1e, c10[tm][tn][1]); write_elem(r0o, c1o, c11[tm][tn][1]);\n"
               << "      write_elem(r1e, c0e, c00[tm][tn][2]); write_elem(r1e, c0o, c01[tm][tn][2]);\n"
               << "      write_elem(r1o, c0e, c10[tm][tn][2]); write_elem(r1o, c0o, c11[tm][tn][2]);\n"
               << "      write_elem(r1e, c1e, c00[tm][tn][3]); write_elem(r1e, c1o, c01[tm][tn][3]);\n"
               << "      write_elem(r1o, c1e, c10[tm][tn][3]); write_elem(r1o, c1o, c11[tm][tn][3]);\n"
               << "    }\n"
               << "  }\n";
        }
        os << "}\n";
        return os.str();
    }
};

} // namespace cubean
