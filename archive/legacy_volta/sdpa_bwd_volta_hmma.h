#pragma once
// CuBean — Volta sm_70 Tensor-Core FlashAttention-2 Backward (dQ, dK, dV) DSL
//
// Evolves BOTH major FlashAttention-2 Backward architectures across 18 coordinates:
//   - bwd_arch = 0 (SPLIT_2K): Zero-atomic 2-kernel split (Kernel 1: KV-outer dK/dV [4 GEMMs];
//                              Kernel 2: Q-outer dQ [3 GEMMs])
//   - bwd_arch = 1 (FUSED_1K): Single 5-GEMM KV-outer kernel with Lean-verified 100% in-register
//                              dS_T -> dS shuffle transpose + optional cyclic Q-staggered atomicAdd!
//
// Zero-transpose Volta HMMA.884 math:
//   - KV-outer computes S_T = K @ Q^T and dP_T = V @ dO^T via mma.m8n8k4.row.col,
//     so P_T and dS_T land ALREADY TRANSPOSED in D-registers!
//   - dV += P_T @ dO and dK += dS_T @ Q use Lean-proved `volta_reg_shfl_P_routing_exact`
//     + row-major LDS.64 `mma.m8n8k4.row.row` (0 B SMEM for P/dS!).
//   - FUSED_1K GEMM 5 (dQ += dS @ K) uses Lean-proved `volta_reg_shfl_dS_transpose_exact`
//     (0 B SMEM transpose!).

#include "arch_profile.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <algorithm>

namespace cubean {

__host__ __device__ __forceinline__ int hd_bwd_warps(int idx) {
    switch (idx & 3) {
        case 0: return 2;
        case 1: return 4;
        case 2: return 6;
        default: return 8;
    }
}

__host__ __device__ __forceinline__ int hd_bwd_dq_warps(int idx) {
    switch (idx % 3) {
        case 0: return 4;
        case 1: return 6;
        default: return 8;
    }
}

__host__ __device__ __forceinline__ int hd_bwd_maxrreg(int idx) {
    switch (idx & 7) {
        case 1: return 128;
        case 2: return 144;
        case 3: return 160;
        case 4: return 168;
        case 5: return 192;
        case 6: return 224;
        case 7: return 255;
        default: return 0; // auto
    }
}

struct SdpaBwdVoltaGenome {
    uint8_t bwd_arch;       // 0: {0:SPLIT_2K (0-atomic), 1:FUSED_1K (5-GEMM atomic dQ)}
    uint8_t warps_idx;      // 1: {0:2, 1:4, 2:6, 3:8} warps for KV-outer (dKdV / FUSED_1K)
    uint8_t wm_t_idx;       // 2: {0:1, 1:2} 16-row KV tiles per warp -> Bc = warps * wm_t * 16
    uint8_t br_idx;         // 3: {0:16, 1:32, 2:64} inner Q/dO tile size Br
    uint8_t kv_in_reg;      // 4: {0:SMEM_KV, 1:REG_KV} (in FUSED_1K keeps smK + optional REG_V)
    uint8_t qdo_stage;      // 5: {0:1buf_QDO, 1:2x_QDO, 2:regPF_QDO}
    uint8_t swz_B;          // 6: {0..4} XOR swizzle bits on SMEM (4 => 16-row 0-conflict!)
    uint8_t exp_mode;       // 7: {0:ptx_ex2_ftz, 1:exp2f}
    uint8_t vec_load;       // 8: {0:64b, 1:128b}
    uint8_t mma_order;      // 9: {0:row_major, 1:snake}
    uint8_t cta_sched;      // 10: {0:lin, 1:revC, 2:bhS2, 3:bhS4, 4:rbhS4}
    uint8_t gemm_dbuf;      // 11: {0..3} bit0=G1/G2 dbuf, bit1=G3/G4 dbuf
    uint8_t shfl_prepack;   // 12: {0:per_k4_shfl, 1:prepack_all4}
    uint8_t dq_warps_idx;   // 13: SPLIT_2K: {0:4,1:6,2:8} dQ warps | FUSED_1K: {0:lin,1:stagger,2:stagger2}
    uint8_t dq_bc_idx;      // 14: SPLIT_2K: {0:32,1:64,2:128} dQ Bc | FUSED_1K: {0:direct_atom,1:dbuf_g5}
    uint8_t dq_kv_stage;    // 15: SPLIT_2K: {0:simKV,1:simPF,2:2xKV} dQ KV stage | FUSED_1K: unused
    uint8_t unroll_mode;    // 16: {0:uF, 1:u4, 2:u2, 3:u1} (when KV in SMEM)
    uint8_t maxrreg_idx;    // 17: {0:auto, 1:128, 2:144, 3:160, 4:168, 5:192, 6:224, 7:255}

    __host__ __device__ bool is_fused()     const { return (bwd_arch & 1) == 1; }
    __host__ __device__ int  num_warps()    const { return hd_bwd_warps(warps_idx); }
    __host__ __device__ int  wm_t()         const { return (wm_t_idx & 1) + 1; }
    __host__ __device__ int  Bc()           const { return num_warps() * wm_t() * 16; }
    __host__ __device__ int  Br()           const { return 16 << (br_idx % 3); } // 16, 32, 64
    __host__ __device__ int  threads()      const { return num_warps() * 32; }
    __host__ __device__ int  wn_t()         const { return Br() / 16; }
    __host__ __device__ int  dq_warps()     const { return hd_bwd_dq_warps(dq_warps_idx); }
    __host__ __device__ int  dq_Br()        const { return dq_warps() * 16; }
    __host__ __device__ int  dq_Bc()        const { return 32 << (dq_bc_idx % 3); } // 32, 64, 128
    __host__ __device__ int  dq_threads()   const { return dq_warps() * 32; }
    __host__ __device__ int  max_regs()     const { return hd_bwd_maxrreg(maxrreg_idx); }

    __host__ __device__ int smem_bytes_k1(int D) const {
        int bc = Bc(), br = Br(), d4 = D / 4;
        int kv_slabs = is_fused() ? (kv_in_reg ? 1 : 2) : (kv_in_reg ? 0 : 2); // FUSED_1K always needs smK!
        int qdo_mult = ((qdo_stage % 3) == 1) ? 4 : 2; // 2x_QDO => 2*smQ + 2*smDO; else 1*smQ + 1*smDO
        int ld_bytes = (((qdo_stage % 3) == 1) ? 2 : 1) * br * 8; // smL + smD (4B each)
        return kv_slabs * bc * d4 * 8 + qdo_mult * br * d4 * 8 + ld_bytes;
    }

    __host__ __device__ int smem_bytes_k2(int D) const {
        if (is_fused()) return 0;
        int br = dq_Br(), bc = dq_Bc(), d4 = D / 4;
        int kv_mult = ((dq_kv_stage % 3) == 2) ? 4 : 2; // 2xKV => 4 slabs, simKV/simPF => 2 slabs
        // Q and dO always in SMEM for dQ kernel (2 slabs of br*D*2) -> keeps regs low for high occupancy!
        return 2 * br * d4 * 8 + kv_mult * bc * d4 * 8;
    }

    __host__ __device__ int est_regs_k1(int D) const {
        int d16 = D / 16, wt = wm_t(), wn = wn_t();
        int dkdv_regs = wt * d16 * 16; // dK + dV accumulators!
        int kv_regs   = kv_in_reg ? (wt * (D / 4) * (is_fused() ? 2 : 4)) : 10;
        // Sequentialized lifetimes: ST and dPT NEVER overlap; p01..p67 dies right after dS_T!
        int s_regs    = wt * wn * 8 + (is_fused() ? (d16 * 8) : 0);
        int p_regs    = wt * wn * 4;
        int pf_regs   = ((qdo_stage % 3) == 2) ? (10 + (Br() * (D / 4) * 2) / threads() * 2) : 10;
        int db_regs   = ((gemm_dbuf & 1) ? (wn * 2) : 0) + ((gemm_dbuf & 2) ? (d16 * 2) : 0);
        return dkdv_regs + kv_regs + s_regs + p_regs + pf_regs + db_regs + 20;
    }

    __host__ __device__ int est_regs_k2(int D) const {
        if (is_fused()) return 0;
        int d16 = D / 16, wn = dq_Bc() / 16;
        int dq_regs = d16 * 8;
        int s_regs  = wn * 8; // S and dP sequentialized -> reuse same registers!
        int pf_regs = ((dq_kv_stage % 3) == 1) ? (10 + (dq_Bc() * (D / 4) * 2) / dq_threads() * 2) : 10;
        return dq_regs + s_regs + pf_regs + 28;
    }
};

inline std::string sdpa_bwd_genome_summary(const SdpaBwdVoltaGenome &g, int D) {
    char buf[320];
    const char *qst[3]  = {"1bQD", "2xQD", "pfQD"};
    const char *csch[5] = {"lin", "revC", "bhS2", "bhS4", "rbhS4"};
    const char *urm[4]  = {"uF", "u4", "u2", "u1"};
    const char *dqst[3] = {"simKV", "simPF", "2xKV"};
    if (g.is_fused()) {
        std::snprintf(buf, sizeof(buf),
            "FUSED1K Bc=%d Br=%d w=%d(wm=%d) KV=%s QD=%s swz=%d exp=%s vec=%d db=%d shf=%d csch=%s stg=%d ord=%d ur=%s mr=%d sm=%dB",
            g.Bc(), g.Br(), g.num_warps(), g.wm_t(),
            g.kv_in_reg ? "KsmVr" : "SMEM", qst[g.qdo_stage % 3], (int)g.swz_B,
            (g.exp_mode & 1) ? "exp2f" : "ptxEx2", g.vec_load ? 128 : 64,
            (int)(g.gemm_dbuf & 3), (int)(g.shfl_prepack & 1), csch[g.cta_sched % 5],
            (int)(g.dq_warps_idx % 3), (int)(g.mma_order & 1), urm[g.unroll_mode & 3],
            g.max_regs(), g.smem_bytes_k1(D));
    } else {
        std::snprintf(buf, sizeof(buf),
            "SPLIT2K Bc=%d Br=%d w=%d(wm=%d) KV=%s QD=%s | dQ(w=%d Bc=%d %s) swz=%d exp=%s vec=%d db=%d shf=%d csch=%s ord=%d ur=%s mr=%d sm=%d/%dB",
            g.Bc(), g.Br(), g.num_warps(), g.wm_t(),
            g.kv_in_reg ? "REG" : "SMEM", qst[g.qdo_stage % 3],
            g.dq_warps(), g.dq_Bc(), dqst[g.dq_kv_stage % 3],
            (int)g.swz_B, (g.exp_mode & 1) ? "exp2f" : "ptxEx2", g.vec_load ? 128 : 64,
            (int)(g.gemm_dbuf & 3), (int)(g.shfl_prepack & 1), csch[g.cta_sched % 5],
            (int)(g.mma_order & 1), urm[g.unroll_mode & 3], g.max_regs(),
            g.smem_bytes_k1(D), g.smem_bytes_k2(D));
    }
    return std::string(buf);
}

// ============================================================================
// Common Volta HMMA.884 PTX Primitives Preamble (shared by K1, K2, and Delta)
// ============================================================================
inline void emit_bwd_ptx_preamble(std::ostringstream &os) {
    os << "// Auto-generated by CuBean Volta sm_70 Tensor-Core FlashAttention-2 Backward Emitter\n"
       << "typedef unsigned int       u32;\n"
       << "typedef unsigned short     u16;\n"
       << "typedef unsigned long long u64;\n\n"
       << "__device__ __forceinline__ void mma_rc(float d[8], const u32 a[2], const u32 b[2]) {\n"
       << "  asm volatile(\n"
       << "    \"mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 \"\n"
       << "    \"{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\\n\"\n"
       << "    : \"+f\"(d[0]),\"+f\"(d[1]),\"+f\"(d[2]),\"+f\"(d[3]),\"+f\"(d[4]),\"+f\"(d[5]),\"+f\"(d[6]),\"+f\"(d[7])\n"
       << "    : \"r\"(a[0]),\"r\"(a[1]),\"r\"(b[0]),\"r\"(b[1])\n"
       << "  );\n"
       << "}\n\n"
       << "__device__ __forceinline__ void mma_rr(float d[8], const u32 a[2], const u32 b[2]) {\n"
       << "  asm volatile(\n"
       << "    \"mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 \"\n"
       << "    \"{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\\n\"\n"
       << "    : \"+f\"(d[0]),\"+f\"(d[1]),\"+f\"(d[2]),\"+f\"(d[3]),\"+f\"(d[4]),\"+f\"(d[5]),\"+f\"(d[6]),\"+f\"(d[7])\n"
       << "    : \"r\"(a[0]),\"r\"(a[1]),\"r\"(b[0]),\"r\"(b[1])\n"
       << "  );\n"
       << "}\n\n"
       << "__device__ __forceinline__ float fast_ex2_ptx(float x) {\n"
       << "  float y;\n"
       << "  asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x));\n"
       << "  return y;\n"
       << "}\n\n"
       << "__device__ __forceinline__ u32 pack_f2_to_h2(float a, float b) {\n"
       << "  u16 ha, hb;\n"
       << "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(ha) : \"f\"(a));\n"
       << "  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(hb) : \"f\"(b));\n"
       << "  return (u32)ha | ((u32)hb << 16);\n"
       << "}\n\n"
       << "__device__ __forceinline__ float h16_to_f32(u16 h) {\n"
       << "  float f;\n"
       << "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h));\n"
       << "  return f;\n"
       << "}\n\n"
       << "__device__ __forceinline__ u32 scale_h2_u32(u32 h2, float s) {\n"
       << "  float a = h16_to_f32((u16)(h2 & 0xFFFFu));\n"
       << "  float b = h16_to_f32((u16)(h2 >> 16));\n"
       << "  return pack_f2_to_h2(a * s, b * s);\n"
       << "}\n\n"
       << "__device__ __forceinline__ uint2 load_u16x4_safe(const u16* base, int r, int d4_idx, int R_lim, int D_lim) {\n"
       << "  if (r >= R_lim) return make_uint2(0u, 0u);\n"
       << "  return *reinterpret_cast<const uint2*>(base + (u64)r * D_lim + d4_idx * 4);\n"
       << "}\n\n";
}

// ============================================================================
// Emit Kernel 1: KV-Outer Backward (dK, dV, and optionally fused atomic dQ!)
// ============================================================================
inline std::string emit_sdpa_bwd_k1_kernel(
    const SdpaBwdVoltaGenome &g,
    int D,
    int causal,
    const std::string &kernel_name
) {
    int warps = g.num_warps();
    int thr   = warps * 32;
    int wt    = g.wm_t();
    int bc    = g.Bc();
    int br    = g.Br();
    int wn_t  = br / 16;
    int d4    = D / 4;
    int d16   = D / 16;
    int max_swz_bits = (d4 >= 16) ? 4 : 3;
    int swz_mask = (g.swz_B > 0) ? ((1 << std::min<int>(g.swz_B, max_swz_bits)) - 1) : 0;
    bool fused = g.is_fused();
    bool k_in_reg = (!fused) && (g.kv_in_reg == 1); // FUSED_1K always keeps smK for GEMM 5!
    bool v_in_reg = (g.kv_in_reg == 1);
    int qst = g.qdo_stage % 3; // 0:1buf, 1:2x, 2:regPF(1buf)
    int exp_m = g.exp_mode & 1;
    int db12 = g.gemm_dbuf & 1;
    int db34 = (g.gemm_dbuf >> 1) & 1;
    int ur_m = (k_in_reg || v_in_reg) ? 0 : (g.unroll_mode & 3);
    const char *g12_unroll = (ur_m == 0) ? "#pragma unroll"
                           : ((ur_m == 1) ? "#pragma unroll 4"
                           : ((ur_m == 2) ? "#pragma unroll 2" : "#pragma unroll 1"));
    int stagger = fused ? (g.dq_warps_idx % 3) : 0;

    std::ostringstream os;
    emit_bwd_ptx_preamble(os);

    // Also include fast Delta = rowsum(dO * O) kernel inside the same module? No, host runs Delta once.
    os << "extern \"C\" __global__ void "
       << (g.max_regs() > 0 ? std::string("") : ("__launch_bounds__(" + std::to_string(thr) + ", 1)"))
       << "\n" << kernel_name << "(\n"
       << "    const u16*   __restrict__ Q,\n"
       << "    const u16*   __restrict__ K,\n"
       << "    const u16*   __restrict__ V,\n"
       << "    const u16*   __restrict__ dO,\n"
       << "    const float* __restrict__ L_log2,\n"
       << "    const float* __restrict__ Delta,\n"
       << "    float*       __restrict__ dQ,\n"
       << "    float*       __restrict__ dK,\n"
       << "    float*       __restrict__ dV,\n"
       << "    int BH, int N, float scale)\n"
       << "{\n"
       << "  constexpr int BC = " << bc << ", BR = " << br << ", D = " << D << ";\n"
       << "  constexpr int D4 = " << d4 << ", D16 = " << d16 << ";\n"
       << "  constexpr int WM_T = " << wt << ", WN_T = " << wn_t << ", THR = " << thr << ";\n"
       << "  constexpr int SWZ_MASK = " << swz_mask << ", CAUSAL = " << causal << ";\n"
       << "  constexpr int FUSED = " << (fused ? 1 : 0) << ", QST = " << qst << ";\n"
       << "  constexpr int EXP_MODE = " << exp_m << ", USE_LDG128 = " << (int)(g.vec_load & 1) << ";\n"
       << "  constexpr int CTA_SCHED = " << (int)(g.cta_sched % 5) << ", STAGGER = " << stagger << ";\n"
       << "  constexpr float LOG2E = 1.4426950408889634f;\n"
       << "  const float s_log2 = scale * LOG2E;\n\n"
       << "  int kv_grid = (int)gridDim.x, bh_grid = (int)gridDim.y;\n"
       << "  int kv_blk = (int)blockIdx.x, bh = (int)blockIdx.y;\n"
       << "  if (CTA_SCHED == 1) {\n"
       << "    if (CAUSAL) kv_blk = kv_grid - 1 - kv_blk;\n"
       << "  } else if (CTA_SCHED >= 2) {\n"
       << "    constexpr int G = (CTA_SCHED == 2) ? 2 : 4;\n"
       << "    int lin = bh * kv_grid + kv_blk;\n"
       << "    int gsz = kv_grid * G, gid = lin / gsz, bh0 = gid * G;\n"
       << "    int gw = (bh_grid - bh0 < G) ? (bh_grid - bh0) : G;\n"
       << "    int in = lin - gid * gsz;\n"
       << "    kv_blk = in / gw; bh = bh0 + (in % gw);\n"
       << "    if (CTA_SCHED == 4 && CAUSAL) kv_blk = kv_grid - 1 - kv_blk;\n"
       << "  }\n"
       << "  int k_tile = kv_blk * BC;\n"
       << "  if (bh >= BH || k_tile >= N) return;\n\n"
       << "  const u16*   Qh  = Q  + (u64)bh * N * D;\n"
       << "  const u16*   Kh  = K  + (u64)bh * N * D;\n"
       << "  const u16*   Vh  = V  + (u64)bh * N * D;\n"
       << "  const u16*   dOh = dO + (u64)bh * N * D;\n"
       << "  const float* Lh  = L_log2 + (u64)bh * N;\n"
       << "  const float* Dh  = Delta  + (u64)bh * N;\n"
       << "  float*       dQh = dQ + (u64)bh * N * D;\n"
       << "  float*       dKh = dK + (u64)bh * N * D;\n"
       << "  float*       dVh = dV + (u64)bh * N * D;\n\n"
       << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
       << "  int qp_m = (lane >> 2) & 1, qp_n = (lane >> 3) & 1, hi = (lane >> 4) & 1, sub = lane & 3;\n"
       << "  int ar     = 8 * qp_m + 4 * hi + sub;\n"
       << "  int bc_row = 8 * qp_n + 4 * hi + sub;\n"
       << "  int v_n4   = (8 * qp_n + 4 * hi) >> 2;\n"
       << "  int out_r0 = 8 * qp_m + 4 * hi + (lane & 1);\n"
       << "  int out_r1 = out_r0 + 2;\n"
       << "  int out_c0 = 8 * qp_n + (lane & 2);\n"
       << "  int out_c2 = out_c0 + 4;\n\n"
       << "  extern __shared__ char smem_raw[];\n"
       << "  u64 sm_off = 0;\n";

    // SMEM layout
    if (!k_in_reg) {
        os << "  auto smK = reinterpret_cast<uint2 (*)[D4]>(smem_raw + sm_off); sm_off += (u64)BC * D4 * 8;\n";
    }
    if (!v_in_reg) {
        os << "  auto smV = reinterpret_cast<uint2 (*)[D4]>(smem_raw + sm_off); sm_off += (u64)BC * D4 * 8;\n";
    }
    int nqbuf = (qst == 1) ? 2 : 1;
    os << "  auto smQ  = reinterpret_cast<uint2 (*)[BR][D4]>(smem_raw + sm_off); sm_off += (u64)" << nqbuf << " * BR * D4 * 8;\n"
       << "  auto smDO = reinterpret_cast<uint2 (*)[BR][D4]>(smem_raw + sm_off); sm_off += (u64)" << nqbuf << " * BR * D4 * 8;\n"
       << "  auto smL  = reinterpret_cast<float (*)[BR]>(smem_raw + sm_off);      sm_off += (u64)" << nqbuf << " * BR * 4;\n"
       << "  auto smD  = reinterpret_cast<float (*)[BR]>(smem_raw + sm_off);      sm_off += (u64)" << nqbuf << " * BR * 4;\n\n";

    // Load persistent K and V slabs (note: K is stored unscaled in smK so GEMM 5 dS@K is unscaled;
    // we scale S_T by s_log2 in FP32 right after GEMM 1 — zero extra registers and keeps K exact for GEMM 5!)
    if (k_in_reg) {
        os << "  u32 fK_reg[WM_T][D4][2];\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "    int kr = k_tile + wid * (WM_T * 16) + tm * 16 + ar;\n"
           << "    #pragma unroll\n"
           << "    for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "      uint2 v = load_u16x4_safe(Kh, kr, d4, N, D);\n"
           << "      fK_reg[tm][d4][0] = v.x; fK_reg[tm][d4][1] = v.y;\n"
           << "    }\n"
           << "  }\n";
    } else {
        os << "  for (int idx = tid; idx < BC * D4; idx += THR) {\n"
           << "    int r = idx / D4, d4 = idx - r * D4;\n"
           << "    smK[r][d4 ^ (r & SWZ_MASK)] = load_u16x4_safe(Kh, k_tile + r, d4, N, D);\n"
           << "  }\n";
    }
    if (v_in_reg) {
        os << "  u32 fV_reg[WM_T][D4][2];\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "    int kr = k_tile + wid * (WM_T * 16) + tm * 16 + ar;\n"
           << "    #pragma unroll\n"
           << "    for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "      uint2 v = load_u16x4_safe(Vh, kr, d4, N, D);\n"
           << "      fV_reg[tm][d4][0] = v.x; fV_reg[tm][d4][1] = v.y;\n"
           << "    }\n"
           << "  }\n";
    } else {
        os << "  for (int idx = tid; idx < BC * D4; idx += THR) {\n"
           << "    int r = idx / D4, d4 = idx - r * D4;\n"
           << "    smV[r][d4 ^ (r & SWZ_MASK)] = load_u16x4_safe(Vh, k_tile + r, d4, N, D);\n"
           << "  }\n";
    }
    if (!k_in_reg || !v_in_reg) os << "  __syncthreads();\n\n";

    // Accumulators dK, dV
    os << "  float dk_acc[WM_T][D16][8];\n"
       << "  float dv_acc[WM_T][D16][8];\n"
       << "  #pragma unroll\n"
       << "  for (int tm = 0; tm < WM_T; ++tm)\n"
       << "    #pragma unroll\n"
       << "    for (int dn = 0; dn < D16; ++dn)\n"
       << "      #pragma unroll\n"
       << "      for (int e = 0; e < 8; ++e) { dk_acc[tm][dn][e] = 0.0f; dv_acc[tm][dn][e] = 0.0f; }\n\n";

    // Q / dO / L / Delta loader lambdas
    os << "  auto load_qdo_slab = [&](uint2 (*dst)[D4], const u16* src, int q0) {\n"
       << "    bool full_q = (q0 + BR <= N);\n"
       << "    if (USE_LDG128 && full_q) {\n"
       << "      constexpr int D8 = D4 / 2;\n"
       << "      for (int idx = tid; idx < BR * D8; idx += THR) {\n"
       << "        int r = idx / D8, d8 = idx - r * D8, sw = r & SWZ_MASK;\n"
       << "        uint4 v = *reinterpret_cast<const uint4*>(src + (u64)(q0 + r) * D + d8 * 8);\n"
       << "        dst[r][(2 * d8) ^ sw]     = make_uint2(v.x, v.y);\n"
       << "        dst[r][(2 * d8 + 1) ^ sw] = make_uint2(v.z, v.w);\n"
       << "      }\n"
       << "    } else {\n"
       << "      for (int idx = tid; idx < BR * D4; idx += THR) {\n"
       << "        int r = idx / D4, d4 = idx - r * D4, sw = r & SWZ_MASK;\n"
       << "        dst[r][d4 ^ sw] = load_u16x4_safe(src, q0 + r, d4, N, D);\n"
       << "      }\n"
       << "    }\n"
       << "  };\n"
       << "  auto load_ld = [&](float* dstL, float* dstD, int q0) {\n"
       << "    for (int r = tid; r < BR; r += THR) {\n"
       << "      int gr = q0 + r;\n"
       << "      dstL[r] = (gr < N) ? Lh[gr] : 0.0f;\n"
       << "      dstD[r] = (gr < N) ? Dh[gr] : 0.0f;\n"
       << "    }\n"
       << "  };\n\n";

    if (qst == 2) {
        int elems = (g.vec_load & 1) ? (br * (d4 / 2)) : (br * d4);
        int iters = (elems + thr - 1) / thr;
        if (g.vec_load & 1) {
            os << "  constexpr int PF_ELEMS = BR * (D4 / 2), PF_ITERS = " << iters << ";\n"
               << "  uint4 rQ_pf[PF_ITERS], rDO_pf[PF_ITERS];\n"
               << "  auto pf_load = [&](uint4* rbuf, const u16* src, int q0) {\n"
               << "    bool full_q = (q0 + BR <= N);\n"
               << "    constexpr int D8 = D4 / 2;\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D8, d8 = idx - r * D8;\n"
               << "        if (full_q) rbuf[i] = *reinterpret_cast<const uint4*>(src + (u64)(q0 + r) * D + d8 * 8);\n"
               << "        else {\n"
               << "          uint2 lo = load_u16x4_safe(src, q0 + r, 2 * d8, N, D);\n"
               << "          uint2 hi = load_u16x4_safe(src, q0 + r, 2 * d8 + 1, N, D);\n"
               << "          rbuf[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n"
               << "        }\n"
               << "      }\n"
               << "    }\n"
               << "  };\n"
               << "  auto pf_store = [&](uint2 (*dst)[D4], const uint4* rbuf) {\n"
               << "    constexpr int D8 = D4 / 2;\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D8, d8 = idx - r * D8, sw = r & SWZ_MASK;\n"
               << "        dst[r][(2 * d8) ^ sw]     = make_uint2(rbuf[i].x, rbuf[i].y);\n"
               << "        dst[r][(2 * d8 + 1) ^ sw] = make_uint2(rbuf[i].z, rbuf[i].w);\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n";
        } else {
            os << "  constexpr int PF_ELEMS = BR * D4, PF_ITERS = " << iters << ";\n"
               << "  uint2 rQ_pf[PF_ITERS], rDO_pf[PF_ITERS];\n"
               << "  auto pf_load = [&](uint2* rbuf, const u16* src, int q0) {\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D4, d4 = idx - r * D4;\n"
               << "        rbuf[i] = load_u16x4_safe(src, q0 + r, d4, N, D);\n"
               << "      }\n"
               << "    }\n"
               << "  };\n"
               << "  auto pf_store = [&](uint2 (*dst)[D4], const uint2* rbuf) {\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D4, d4 = idx - r * D4, sw = r & SWZ_MASK;\n"
               << "        dst[r][d4 ^ sw] = rbuf[i];\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n";
        }
    }

    // Q loop bounds + optional cyclic stagger (for FUSED_1K zero-contention atomicAdd on dQ!)
    os << "  int q_start = CAUSAL ? (k_tile / BR) : 0;\n"
       << "  int q_end   = (N + BR - 1) / BR;\n"
       << "  int n_steps = (q_end > q_start) ? (q_end - q_start) : 0;\n"
       << "  int warp_k0 = k_tile + wid * (WM_T * 16);\n"
       << "  auto step_to_q0 = [&](int st) -> int {\n"
       << "    if (STAGGER == 1 && n_steps > 1) {\n"
       << "      int off = (kv_blk * 3) % n_steps;\n"
       << "      return (q_start + ((st + off) % n_steps)) * BR;\n"
       << "    } else if (STAGGER == 2 && n_steps > 1) {\n"
       << "      int off = (kv_blk * 7 + bh * 5) % n_steps;\n"
       << "      return (q_start + ((st + off) % n_steps)) * BR;\n"
       << "    }\n"
       << "    return (q_start + st) * BR;\n"
       << "  };\n\n"
       << "  if ((QST == 1 || QST == 2) && n_steps > 0) {\n"
       << "    int q0_init = step_to_q0(0);\n"
       << "    load_qdo_slab(smQ[0], Qh, q0_init);\n"
       << "    load_qdo_slab(smDO[0], dOh, q0_init);\n"
       << "    load_ld(smL[0], smD[0], q0_init);\n"
       << "    __syncthreads();\n"
       << "  }\n\n"
       << "  for (int st = 0; st < n_steps; ++st) {\n"
       << "    int q0 = step_to_q0(st);\n"
       << "    int cb = (QST == 1) ? (st & 1) : 0;\n"
       << "    int nb = cb ^ 1;\n"
       << "    bool warp_active = !CAUSAL || (q0 + BR > warp_k0);\n"
       << "    if (QST == 0) {\n"
       << "      load_qdo_slab(smQ[0], Qh, q0); load_qdo_slab(smDO[0], dOh, q0); load_ld(smL[0], smD[0], q0);\n"
       << "      __syncthreads();\n"
       << "    }\n";
    if (qst == 2) {
        os << "    if (st + 1 < n_steps) pf_load(rQ_pf, Qh, step_to_q0(st + 1));\n";
    }

    // ---- PHASE A: GEMM 1 (S_T = K @ Q^T) -> Pack P_T -> GEMM 3 (dV += P_T @ dO) ----
    // Sequentializing Phase A (S_T -> P_T -> dV) BEFORE Phase B (dP_T -> dS_T -> dK) cuts peak
    // live registers in HALF (ST & dPT share the exact same registers; p01..p67 dies right after dS_T)!
    os << "\n    auto do_exp2 = [](float x) -> float {\n"
       << "      return (EXP_MODE == 0) ? fast_ex2_ptx(x) : exp2f(x);\n"
       << "    };\n"
       << "    bool need_mask = (q0 + BR > N) || (k_tile + BC > N) || (CAUSAL && (q0 < k_tile + BC));\n"
       << "    u32 p01[WM_T][WN_T], p23[WM_T][WN_T], p45[WM_T][WN_T], p67[WM_T][WN_T];\n"
       << "    if (warp_active) {\n"
       << "      {\n"
       << "        float ST[WM_T][WN_T][8];\n"
       << "        #pragma unroll\n"
       << "        for (int tm = 0; tm < WM_T; ++tm)\n"
       << "          #pragma unroll\n"
       << "          for (int tn = 0; tn < WN_T; ++tn)\n"
       << "            #pragma unroll\n"
       << "            for (int e = 0; e < 8; ++e) ST[tm][tn][e] = 0.0f;\n";

    // GEMM 1: S_T = K @ Q^T
    if (db12) {
        os << "        u32 fB[2][WN_T][2];\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "          int qr = tn * 16 + bc_row;\n"
           << "          uint2 vq = smQ[cb][qr][0 ^ (qr & SWZ_MASK)];\n"
           << "          fB[0][tn][0] = vq.x; fB[0][tn][1] = vq.y;\n"
           << "        }\n"
           << "        " << g12_unroll << "\n"
           << "        for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "          int fc = d4 & 1, fn = fc ^ 1;\n"
           << "          if (d4 + 1 < D4) {\n"
           << "            #pragma unroll\n"
           << "            for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "              int qr = tn * 16 + bc_row;\n"
           << "              uint2 vq = smQ[cb][qr][(d4 + 1) ^ (qr & SWZ_MASK)];\n"
           << "              fB[fn][tn][0] = vq.x; fB[fn][tn][1] = vq.y;\n"
           << "            }\n"
           << "          }\n";
    } else {
        os << "        " << g12_unroll << "\n"
           << "        for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "          u32 fB[WN_T][2];\n"
           << "          #pragma unroll\n"
           << "          for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "            int qr = tn * 16 + bc_row;\n"
           << "            uint2 vq = smQ[cb][qr][d4 ^ (qr & SWZ_MASK)];\n"
           << "            fB[tn][0] = vq.x; fB[tn][1] = vq.y;\n"
           << "          }\n";
    }
    if (!k_in_reg) {
        os << "          u32 fA[WM_T][2];\n"
           << "          #pragma unroll\n"
           << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "            int kr = wid * (WM_T * 16) + tm * 16 + ar;\n"
           << "            uint2 vk = smK[kr][d4 ^ (kr & SWZ_MASK)];\n"
           << "            fA[tm][0] = vk.x; fA[tm][1] = vk.y;\n"
           << "          }\n";
    }
    const char *ka_expr = k_in_reg ? "fK_reg[tm][d4]" : "fA[tm]";
    const char *fb12_expr = db12 ? "fB[fc][tn]" : "fB[tn]";
    os << "          #pragma unroll\n"
       << "          for (int tm = 0; tm < WM_T; ++tm)\n"
       << "            #pragma unroll\n"
       << "            for (int tn = 0; tn < WN_T; ++tn)\n"
       << "              mma_rc(ST[tm][tn], " << ka_expr << ", " << fb12_expr << ");\n"
       << "        }\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          int lc0 = tn * 16 + out_c0, lc2 = tn * 16 + out_c2;\n"
       << "          float l0 = smL[cb][lc0], l1 = smL[cb][lc0 + 1], l4 = smL[cb][lc2], l5 = smL[cb][lc2 + 1];\n"
       << "          int gq0 = q0 + lc0, gq1 = gq0 + 1, gq4 = q0 + lc2, gq5 = gq4 + 1;\n"
       << "          #pragma unroll\n"
       << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "            int gk0 = warp_k0 + tm * 16 + out_r0, gk1 = warp_k0 + tm * 16 + out_r1;\n"
       << "            float pv[8];\n"
       << "            if (!need_mask) {\n"
       << "              pv[0] = do_exp2(ST[tm][tn][0] * s_log2 - l0); pv[1] = do_exp2(ST[tm][tn][1] * s_log2 - l1);\n"
       << "              pv[2] = do_exp2(ST[tm][tn][2] * s_log2 - l0); pv[3] = do_exp2(ST[tm][tn][3] * s_log2 - l1);\n"
       << "              pv[4] = do_exp2(ST[tm][tn][4] * s_log2 - l4); pv[5] = do_exp2(ST[tm][tn][5] * s_log2 - l5);\n"
       << "              pv[6] = do_exp2(ST[tm][tn][6] * s_log2 - l4); pv[7] = do_exp2(ST[tm][tn][7] * s_log2 - l5);\n"
       << "            } else {\n"
       << "              auto m_ok = [&](int gk, int gq) -> bool { return (gk < N) && (gq < N) && (!CAUSAL || (gk <= gq)); };\n"
       << "              pv[0] = m_ok(gk0, gq0) ? do_exp2(ST[tm][tn][0] * s_log2 - l0) : 0.0f;\n"
       << "              pv[1] = m_ok(gk0, gq1) ? do_exp2(ST[tm][tn][1] * s_log2 - l1) : 0.0f;\n"
       << "              pv[2] = m_ok(gk1, gq0) ? do_exp2(ST[tm][tn][2] * s_log2 - l0) : 0.0f;\n"
       << "              pv[3] = m_ok(gk1, gq1) ? do_exp2(ST[tm][tn][3] * s_log2 - l1) : 0.0f;\n"
       << "              pv[4] = m_ok(gk0, gq4) ? do_exp2(ST[tm][tn][4] * s_log2 - l4) : 0.0f;\n"
       << "              pv[5] = m_ok(gk0, gq5) ? do_exp2(ST[tm][tn][5] * s_log2 - l5) : 0.0f;\n"
       << "              pv[6] = m_ok(gk1, gq4) ? do_exp2(ST[tm][tn][6] * s_log2 - l4) : 0.0f;\n"
       << "              pv[7] = m_ok(gk1, gq5) ? do_exp2(ST[tm][tn][7] * s_log2 - l5) : 0.0f;\n"
       << "            }\n"
       << "            p01[tm][tn] = pack_f2_to_h2(pv[0], pv[1]); p23[tm][tn] = pack_f2_to_h2(pv[2], pv[3]);\n"
       << "            p45[tm][tn] = pack_f2_to_h2(pv[4], pv[5]); p67[tm][tn] = pack_f2_to_h2(pv[6], pv[7]);\n"
       << "          }\n"
       << "        }\n"
       << "      }\n"; // ST dies here!

    auto emit_gemm34 = [&](const char *acc_name, const char *sm_name,
                           const char *h01, const char *h23, const char *h45, const char *h67) {
        os << "      {\n"
           << "        int base_l = lane & 0x15, is_r1 = (lane >> 1) & 1;\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn) {\n";
        if (g.shfl_prepack & 1) {
            os << "          u32 fA_all[4][WM_T][2];\n"
               << "          #pragma unroll\n"
               << "          for (int k4 = 0; k4 < 4; ++k4) {\n"
               << "            int src0 = base_l | ((k4 >> 1) << 3), src1 = src0 | 2;\n"
               << "            #pragma unroll\n"
               << "            for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "              u32 vr0 = ((k4 & 1) == 0) ? " << h01 << "[tm][tn] : " << h45 << "[tm][tn];\n"
               << "              u32 vr1 = ((k4 & 1) == 0) ? " << h23 << "[tm][tn] : " << h67 << "[tm][tn];\n"
               << "              u32 a0 = __shfl_sync(0xFFFFFFFFu, vr0, src0), b0 = __shfl_sync(0xFFFFFFFFu, vr1, src0);\n"
               << "              u32 a1 = __shfl_sync(0xFFFFFFFFu, vr0, src1), b1 = __shfl_sync(0xFFFFFFFFu, vr1, src1);\n"
               << "              fA_all[k4][tm][0] = is_r1 ? b0 : a0; fA_all[k4][tm][1] = is_r1 ? b1 : a1;\n"
               << "            }\n"
               << "          }\n";
        }
        if (db34) {
            os << "          u32 fB[2][D16][2];\n"
               << "          {\n"
               << "            int qr = tn * 16 + sub, sw = qr & SWZ_MASK;\n"
               << "            #pragma unroll\n"
               << "            for (int dn = 0; dn < D16; ++dn) {\n"
               << "              uint2 vv = " << sm_name << "[cb][qr][(dn * 4 + v_n4) ^ sw];\n"
               << "              fB[0][dn][0] = vv.x; fB[0][dn][1] = vv.y;\n"
               << "            }\n"
               << "          }\n"
               << "          #pragma unroll\n"
               << "          for (int k4 = 0; k4 < 4; ++k4) {\n"
               << "            int fc = k4 & 1, fn = fc ^ 1;\n"
               << "            if (k4 + 1 < 4) {\n"
               << "              int qr = tn * 16 + (k4 + 1) * 4 + sub, sw = qr & SWZ_MASK;\n"
               << "              #pragma unroll\n"
               << "              for (int dn = 0; dn < D16; ++dn) {\n"
               << "                uint2 vv = " << sm_name << "[cb][qr][(dn * 4 + v_n4) ^ sw];\n"
               << "                fB[fn][dn][0] = vv.x; fB[fn][dn][1] = vv.y;\n"
               << "              }\n"
               << "            }\n";
        } else {
            os << "          #pragma unroll\n"
               << "          for (int k4 = 0; k4 < 4; ++k4) {\n"
               << "            int qr = tn * 16 + k4 * 4 + sub, sw = qr & SWZ_MASK;\n"
               << "            u32 fB[D16][2];\n"
               << "            #pragma unroll\n"
               << "            for (int dn = 0; dn < D16; ++dn) {\n"
               << "              uint2 vv = " << sm_name << "[cb][qr][(dn * 4 + v_n4) ^ sw];\n"
               << "              fB[dn][0] = vv.x; fB[dn][1] = vv.y;\n"
               << "            }\n";
        }
        const char *fa_e = (g.shfl_prepack & 1) ? "fA_all[k4][tm]" : "fA[tm]";
        if (!(g.shfl_prepack & 1)) {
            os << "            u32 fA[WM_T][2];\n"
               << "            int src0 = base_l | ((k4 >> 1) << 3), src1 = src0 | 2;\n"
               << "            #pragma unroll\n"
               << "            for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "              u32 vr0 = ((k4 & 1) == 0) ? " << h01 << "[tm][tn] : " << h45 << "[tm][tn];\n"
               << "              u32 vr1 = ((k4 & 1) == 0) ? " << h23 << "[tm][tn] : " << h67 << "[tm][tn];\n"
               << "              u32 a0 = __shfl_sync(0xFFFFFFFFu, vr0, src0), b0 = __shfl_sync(0xFFFFFFFFu, vr1, src0);\n"
               << "              u32 a1 = __shfl_sync(0xFFFFFFFFu, vr0, src1), b1 = __shfl_sync(0xFFFFFFFFu, vr1, src1);\n"
               << "              fA[tm][0] = is_r1 ? b0 : a0; fA[tm][1] = is_r1 ? b1 : a1;\n"
               << "            }\n";
        }
        const char *fb_e = db34 ? "fB[fc][dn]" : "fB[dn]";
        if (g.mma_order & 1) {
            os << "            #pragma unroll\n"
               << "            for (int tm = 0; tm < WM_T; ++tm) {\n"
               << "              if ((tm & 1) == 0) {\n"
               << "                #pragma unroll\n"
               << "                for (int dn = 0; dn < D16; ++dn) mma_rr(" << acc_name << "[tm][dn], " << fa_e << ", " << fb_e << ");\n"
               << "              } else {\n"
               << "                #pragma unroll\n"
               << "                for (int dn = D16 - 1; dn >= 0; --dn) mma_rr(" << acc_name << "[tm][dn], " << fa_e << ", " << fb_e << ");\n"
               << "              }\n"
               << "            }\n";
        } else {
            os << "            #pragma unroll\n"
               << "            for (int tm = 0; tm < WM_T; ++tm)\n"
               << "              #pragma unroll\n"
               << "              for (int dn = 0; dn < D16; ++dn)\n"
               << "                mma_rr(" << acc_name << "[tm][dn], " << fa_e << ", " << fb_e << ");\n";
        }
        os << "          }\n"
           << "        }\n"
           << "      }\n";
    };

    // GEMM 3 right after P_T is ready!
    emit_gemm34("dv_acc", "smDO", "p01", "p23", "p45", "p67");
    os << "    }\n\n";

    if (qst == 1) {
        os << "    if (st + 1 < n_steps) { int qn = step_to_q0(st + 1); load_qdo_slab(smQ[nb], Qh, qn); load_ld(smL[nb], smD[nb], qn); }\n";
    } else if (qst == 2) {
        os << "    if (st + 1 < n_steps) pf_load(rDO_pf, dOh, step_to_q0(st + 1));\n";
    }

    // ---- PHASE B: GEMM 2 (dP_T = V @ dO^T) -> Overwrite p01..p67 IN-PLACE with dS_T -> GEMM 4 (dK += dS_T @ Q) ----
    os << "\n    if (warp_active) {\n"
       << "      {\n"
       << "        float dPT[WM_T][WN_T][8];\n"
       << "        #pragma unroll\n"
       << "        for (int tm = 0; tm < WM_T; ++tm)\n"
       << "          #pragma unroll\n"
       << "          for (int tn = 0; tn < WN_T; ++tn)\n"
       << "            #pragma unroll\n"
       << "            for (int e = 0; e < 8; ++e) dPT[tm][tn][e] = 0.0f;\n";

    if (db12) {
        os << "        u32 fB[2][WN_T][2];\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "          int qr = tn * 16 + bc_row;\n"
           << "          uint2 vdo = smDO[cb][qr][0 ^ (qr & SWZ_MASK)];\n"
           << "          fB[0][tn][0] = vdo.x; fB[0][tn][1] = vdo.y;\n"
           << "        }\n"
           << "        " << g12_unroll << "\n"
           << "        for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "          int fc = d4 & 1, fn = fc ^ 1;\n"
           << "          if (d4 + 1 < D4) {\n"
           << "            #pragma unroll\n"
           << "            for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "              int qr = tn * 16 + bc_row;\n"
           << "              uint2 vdo = smDO[cb][qr][(d4 + 1) ^ (qr & SWZ_MASK)];\n"
           << "              fB[fn][tn][0] = vdo.x; fB[fn][tn][1] = vdo.y;\n"
           << "            }\n"
           << "          }\n";
    } else {
        os << "        " << g12_unroll << "\n"
           << "        for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "          u32 fB[WN_T][2];\n"
           << "          #pragma unroll\n"
           << "          for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "            int qr = tn * 16 + bc_row;\n"
           << "            uint2 vdo = smDO[cb][qr][d4 ^ (qr & SWZ_MASK)];\n"
           << "            fB[tn][0] = vdo.x; fB[tn][1] = vdo.y;\n"
           << "          }\n";
    }
    if (!v_in_reg) {
        os << "          u32 fA[WM_T][2];\n"
           << "          #pragma unroll\n"
           << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "            int kr = wid * (WM_T * 16) + tm * 16 + ar;\n"
           << "            uint2 vv = smV[kr][d4 ^ (kr & SWZ_MASK)];\n"
           << "            fA[tm][0] = vv.x; fA[tm][1] = vv.y;\n"
           << "          }\n";
    }
    const char *va_expr = v_in_reg ? "fV_reg[tm][d4]" : "fA[tm]";
    os << "          #pragma unroll\n"
       << "          for (int tm = 0; tm < WM_T; ++tm)\n"
       << "            #pragma unroll\n"
       << "            for (int tn = 0; tn < WN_T; ++tn)\n"
       << "              mma_rc(dPT[tm][tn], " << va_expr << ", " << fb12_expr << ");\n"
       << "        }\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          int lc0 = tn * 16 + out_c0, lc2 = tn * 16 + out_c2;\n"
       << "          float d0 = smD[cb][lc0], d1 = smD[cb][lc0 + 1], d4v = smD[cb][lc2], d5 = smD[cb][lc2 + 1];\n"
       << "          #pragma unroll\n"
       << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "            // Overwrite p01..p67 IN-PLACE with dS_T (zero extra register array!)\n"
       << "            float sv0 = h16_to_f32((u16)(p01[tm][tn] & 0xFFFFu)) * (dPT[tm][tn][0] - d0);\n"
       << "            float sv1 = h16_to_f32((u16)(p01[tm][tn] >> 16))     * (dPT[tm][tn][1] - d1);\n"
       << "            float sv2 = h16_to_f32((u16)(p23[tm][tn] & 0xFFFFu)) * (dPT[tm][tn][2] - d0);\n"
       << "            float sv3 = h16_to_f32((u16)(p23[tm][tn] >> 16))     * (dPT[tm][tn][3] - d1);\n"
       << "            float sv4 = h16_to_f32((u16)(p45[tm][tn] & 0xFFFFu)) * (dPT[tm][tn][4] - d4v);\n"
       << "            float sv5 = h16_to_f32((u16)(p45[tm][tn] >> 16))     * (dPT[tm][tn][5] - d5);\n"
       << "            float sv6 = h16_to_f32((u16)(p67[tm][tn] & 0xFFFFu)) * (dPT[tm][tn][6] - d4v);\n"
       << "            float sv7 = h16_to_f32((u16)(p67[tm][tn] >> 16))     * (dPT[tm][tn][7] - d5);\n"
       << "            p01[tm][tn] = pack_f2_to_h2(sv0, sv1); p23[tm][tn] = pack_f2_to_h2(sv2, sv3);\n"
       << "            p45[tm][tn] = pack_f2_to_h2(sv4, sv5); p67[tm][tn] = pack_f2_to_h2(sv6, sv7);\n"
       << "          }\n"
       << "        }\n"
       << "      }\n"; // dPT dies here!

    emit_gemm34("dk_acc", "smQ", "p01", "p23", "p45", "p67");

    // ---- Optional FUSED_1K GEMM 5: dQ += (scale * dS) @ K using p01..p67 (now holding dS_T!) ----
    if (fused) {
        os << "      {\n"
           << "        int qpN_a = (ar >> 3) & 1, cBit1 = ar & 2, isC2 = (ar >> 2) & 1, isOddC = ar & 1;\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "          float dq_t[D16][8];\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D16; ++dn)\n"
           << "            #pragma unroll\n"
           << "            for (int e = 0; e < 8; ++e) dq_t[dn][e] = 0.0f;\n"
           << "          #pragma unroll\n"
           << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "            #pragma unroll\n"
           << "            for (int k4 = 0; k4 < 4; ++k4) {\n"
           << "              int qpM = (k4 >> 1) & 1, hiK = k4 & 1;\n"
           << "              int srcE = (hiK << 4) | (qpN_a << 3) | (qpM << 2) | cBit1;\n"
           << "              int srcO = srcE | 1;\n"
           << "              u32 e01 = __shfl_sync(0xFFFFFFFFu, p01[tm][tn], srcE);\n"
           << "              u32 e45 = __shfl_sync(0xFFFFFFFFu, p45[tm][tn], srcE);\n"
           << "              u32 e23 = __shfl_sync(0xFFFFFFFFu, p23[tm][tn], srcE);\n"
           << "              u32 e67 = __shfl_sync(0xFFFFFFFFu, p67[tm][tn], srcE);\n"
           << "              u32 o01 = __shfl_sync(0xFFFFFFFFu, p01[tm][tn], srcO);\n"
           << "              u32 o45 = __shfl_sync(0xFFFFFFFFu, p45[tm][tn], srcO);\n"
           << "              u32 o23 = __shfl_sync(0xFFFFFFFFu, p23[tm][tn], srcO);\n"
           << "              u32 o67 = __shfl_sync(0xFFFFFFFFu, p67[tm][tn], srcO);\n"
           << "              u32 er0 = isC2 ? e45 : e01, er1 = isC2 ? e67 : e23;\n"
           << "              u32 or0 = isC2 ? o45 : o01, or1 = isC2 ? o67 : o23;\n"
           << "              u32 h0 = isOddC ? (er0 >> 16) : (er0 & 0xFFFFu);\n"
           << "              u32 h1 = isOddC ? (or0 >> 16) : (or0 & 0xFFFFu);\n"
           << "              u32 h2 = isOddC ? (er1 >> 16) : (er1 & 0xFFFFu);\n"
           << "              u32 h3 = isOddC ? (or1 >> 16) : (or1 & 0xFFFFu);\n"
           << "              u32 fDS[2] = { h0 | (h1 << 16), h2 | (h3 << 16) };\n"
           << "              int kr = wid * (WM_T * 16) + tm * 16 + k4 * 4 + sub, ksw = kr & SWZ_MASK;\n"
           << "              #pragma unroll\n"
           << "              for (int dn = 0; dn < D16; ++dn) {\n"
           << "                uint2 vk = smK[kr][(dn * 4 + v_n4) ^ ksw];\n"
           << "                u32 fK[2] = {vk.x, vk.y};\n"
           << "                mma_rr(dq_t[dn], fDS, fK);\n"
           << "              }\n"
           << "            }\n"
           << "          }\n"
           << "          int gr0 = q0 + tn * 16 + out_r0, gr1 = q0 + tn * 16 + out_r1;\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D16; ++dn) {\n"
           << "            int c0 = dn * 16 + out_c0, c2 = dn * 16 + out_c2;\n"
           << "            if (gr0 < N) {\n"
           << "              atomicAdd(dQh + (u64)gr0 * D + c0,     dq_t[dn][0] * scale);\n"
           << "              atomicAdd(dQh + (u64)gr0 * D + c0 + 1, dq_t[dn][1] * scale);\n"
           << "              atomicAdd(dQh + (u64)gr0 * D + c2,     dq_t[dn][4] * scale);\n"
           << "              atomicAdd(dQh + (u64)gr0 * D + c2 + 1, dq_t[dn][5] * scale);\n"
           << "            }\n"
           << "            if (gr1 < N) {\n"
           << "              atomicAdd(dQh + (u64)gr1 * D + c0,     dq_t[dn][2] * scale);\n"
           << "              atomicAdd(dQh + (u64)gr1 * D + c0 + 1, dq_t[dn][3] * scale);\n"
           << "              atomicAdd(dQh + (u64)gr1 * D + c2,     dq_t[dn][6] * scale);\n"
           << "              atomicAdd(dQh + (u64)gr1 * D + c2 + 1, dq_t[dn][7] * scale);\n"
           << "            }\n"
           << "          }\n"
           << "        }\n"
           << "      }\n";
    }

    os << "    }\n\n"; // end if (warp_active)

    // End-of-step pipeline sync
    if (qst == 1) {
        os << "    if (st + 1 < n_steps) { load_qdo_slab(smDO[nb], dOh, step_to_q0(st + 1)); __syncthreads(); }\n";
    } else if (qst == 2) {
        os << "    if (st + 1 < n_steps) { __syncthreads(); pf_store(smQ[0], rQ_pf); pf_store(smDO[0], rDO_pf); load_ld(smL[0], smD[0], step_to_q0(st + 1)); __syncthreads(); }\n";
    } else {
        os << "    __syncthreads();\n";
    }
    os << "  }\n\n";

    // Epilogue: store dK (multiplied by scale once!) and dV
    os << "  #pragma unroll\n"
       << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "    int gk0 = warp_k0 + tm * 16 + out_r0;\n"
       << "    int gk1 = warp_k0 + tm * 16 + out_r1;\n"
       << "    #pragma unroll\n"
       << "    for (int dn = 0; dn < D16; ++dn) {\n"
       << "      int c0 = dn * 16 + out_c0, c2 = dn * 16 + out_c2;\n"
       << "      if (gk0 < N) {\n"
       << "        *reinterpret_cast<float2*>(dKh + (u64)gk0 * D + c0) = make_float2(dk_acc[tm][dn][0]*scale, dk_acc[tm][dn][1]*scale);\n"
       << "        *reinterpret_cast<float2*>(dKh + (u64)gk0 * D + c2) = make_float2(dk_acc[tm][dn][4]*scale, dk_acc[tm][dn][5]*scale);\n"
       << "        *reinterpret_cast<float2*>(dVh + (u64)gk0 * D + c0) = make_float2(dv_acc[tm][dn][0], dv_acc[tm][dn][1]);\n"
       << "        *reinterpret_cast<float2*>(dVh + (u64)gk0 * D + c2) = make_float2(dv_acc[tm][dn][4], dv_acc[tm][dn][5]);\n"
       << "      }\n"
       << "      if (gk1 < N) {\n"
       << "        *reinterpret_cast<float2*>(dKh + (u64)gk1 * D + c0) = make_float2(dk_acc[tm][dn][2]*scale, dk_acc[tm][dn][3]*scale);\n"
       << "        *reinterpret_cast<float2*>(dKh + (u64)gk1 * D + c2) = make_float2(dk_acc[tm][dn][6]*scale, dk_acc[tm][dn][7]*scale);\n"
       << "        *reinterpret_cast<float2*>(dVh + (u64)gk1 * D + c0) = make_float2(dv_acc[tm][dn][2], dv_acc[tm][dn][3]);\n"
       << "        *reinterpret_cast<float2*>(dVh + (u64)gk1 * D + c2) = make_float2(dv_acc[tm][dn][6], dv_acc[tm][dn][7]);\n"
       << "      }\n"
       << "    }\n"
       << "  }\n"
       << "}\n";

    return os.str();
}

// ============================================================================
// Emit Kernel 2 (SPLIT_2K only): Zero-Atomic Q-Outer dQ Kernel (3 GEMMs!)
// ============================================================================
inline std::string emit_sdpa_bwd_k2_dq_kernel(
    const SdpaBwdVoltaGenome &g,
    int D,
    int causal,
    const std::string &kernel_name
) {
    int warps = g.dq_warps();
    int thr   = warps * 32;
    int br    = g.dq_Br();
    int bc    = g.dq_Bc();
    int wn_t  = bc / 16;
    int d4    = D / 4;
    int d16   = D / 16;
    int max_swz_bits = (d4 >= 16) ? 4 : 3;
    int swz_mask = (g.swz_B > 0) ? ((1 << std::min<int>(g.swz_B, max_swz_bits)) - 1) : 0;
    int kvst = g.dq_kv_stage % 3; // 0:simKV, 1:simPF, 2:2xKV
    int exp_m = g.exp_mode & 1;
    int db3  = (g.gemm_dbuf >> 1) & 1;
    int ur_m = g.unroll_mode & 3;
    const char *g12_unroll = (ur_m == 0) ? "#pragma unroll"
                           : ((ur_m == 1) ? "#pragma unroll 4"
                           : ((ur_m == 2) ? "#pragma unroll 2" : "#pragma unroll 1"));

    std::ostringstream os;
    emit_bwd_ptx_preamble(os);

    os << "extern \"C\" __global__ void __launch_bounds__(" << thr << ", 1)\n"
       << kernel_name << "(\n"
       << "    const u16*   __restrict__ Q,\n"
       << "    const u16*   __restrict__ K,\n"
       << "    const u16*   __restrict__ V,\n"
       << "    const u16*   __restrict__ dO,\n"
       << "    const float* __restrict__ L_log2,\n"
       << "    const float* __restrict__ Delta,\n"
       << "    float*       __restrict__ dQ,\n"
       << "    int BH, int N, float scale)\n"
       << "{\n"
       << "  constexpr int BR = " << br << ", BC = " << bc << ", D = " << D << ";\n"
       << "  constexpr int D4 = " << d4 << ", D16 = " << d16 << ", WN_T = " << wn_t << ", THR = " << thr << ";\n"
       << "  constexpr int SWZ_MASK = " << swz_mask << ", CAUSAL = " << causal << ";\n"
       << "  constexpr int KVST = " << kvst << ", EXP_MODE = " << exp_m << ";\n"
       << "  constexpr int USE_LDG128 = " << (int)(g.vec_load & 1) << ", CTA_SCHED = " << (int)(g.cta_sched % 5) << ";\n"
       << "  constexpr float LOG2E = 1.4426950408889634f;\n"
       << "  const float s_log2 = scale * LOG2E;\n\n"
       << "  int q_grid = (int)gridDim.x, bh_grid = (int)gridDim.y;\n"
       << "  int q_blk = (int)blockIdx.x, bh = (int)blockIdx.y;\n"
       << "  if (CTA_SCHED == 1) {\n"
       << "    if (CAUSAL) q_blk = q_grid - 1 - q_blk;\n"
       << "  } else if (CTA_SCHED >= 2) {\n"
       << "    constexpr int G = (CTA_SCHED == 2) ? 2 : 4;\n"
       << "    int lin = bh * q_grid + q_blk;\n"
       << "    int gsz = q_grid * G, gid = lin / gsz, bh0 = gid * G;\n"
       << "    int gw = (bh_grid - bh0 < G) ? (bh_grid - bh0) : G;\n"
       << "    int in = lin - gid * gsz;\n"
       << "    q_blk = in / gw; bh = bh0 + (in % gw);\n"
       << "    if (CTA_SCHED == 4 && CAUSAL) q_blk = q_grid - 1 - q_blk;\n"
       << "  }\n"
       << "  int q_tile = q_blk * BR;\n"
       << "  if (bh >= BH || q_tile >= N) return;\n\n"
       << "  const u16*   Qh  = Q  + (u64)bh * N * D;\n"
       << "  const u16*   Kh  = K  + (u64)bh * N * D;\n"
       << "  const u16*   Vh  = V  + (u64)bh * N * D;\n"
       << "  const u16*   dOh = dO + (u64)bh * N * D;\n"
       << "  const float* Lh  = L_log2 + (u64)bh * N;\n"
       << "  const float* Dh  = Delta  + (u64)bh * N;\n"
       << "  float*       dQh = dQ + (u64)bh * N * D;\n\n"
       << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
       << "  int qp_m = (lane >> 2) & 1, qp_n = (lane >> 3) & 1, hi = (lane >> 4) & 1, sub = lane & 3;\n"
       << "  int ar     = 8 * qp_m + 4 * hi + sub;\n"
       << "  int bc_row = 8 * qp_n + 4 * hi + sub;\n"
       << "  int v_n4   = (8 * qp_n + 4 * hi) >> 2;\n"
       << "  int out_r0 = 8 * qp_m + 4 * hi + (lane & 1);\n"
       << "  int out_r1 = out_r0 + 2;\n"
       << "  int out_c0 = 8 * qp_n + (lane & 2);\n"
       << "  int out_c2 = out_c0 + 4;\n\n"
       << "  extern __shared__ char smem_raw[];\n"
       << "  u64 sm_off = 0;\n"
       << "  auto smQ  = reinterpret_cast<uint2 (*)[D4]>(smem_raw + sm_off); sm_off += (u64)BR * D4 * 8;\n"
       << "  auto smDO = reinterpret_cast<uint2 (*)[D4]>(smem_raw + sm_off); sm_off += (u64)BR * D4 * 8;\n";
    int nkvb = (kvst == 2) ? 2 : 1;
    os << "  auto smK  = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off); sm_off += (u64)" << nkvb << " * BC * D4 * 8;\n"
       << "  auto smV  = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off); sm_off += (u64)" << nkvb << " * BC * D4 * 8;\n\n"
       << "  for (int idx = tid; idx < BR * D4; idx += THR) {\n"
       << "    int r = idx / D4, d4 = idx - r * D4, sw = r & SWZ_MASK;\n"
       << "    smQ[r][d4 ^ sw]  = load_u16x4_safe(Qh,  q_tile + r, d4, N, D);\n"
       << "    smDO[r][d4 ^ sw] = load_u16x4_safe(dOh, q_tile + r, d4, N, D);\n"
       << "  }\n"
       << "  __syncthreads();\n\n"
       << "  int warp_q0 = q_tile + wid * 16, warp_q1 = warp_q0 + 16;\n"
       << "  int gr0 = warp_q0 + out_r0, gr1 = warp_q0 + out_r1;\n"
       << "  float l_r0 = (gr0 < N) ? Lh[gr0] : 0.0f, l_r1 = (gr1 < N) ? Lh[gr1] : 0.0f;\n"
       << "  float d_r0 = (gr0 < N) ? Dh[gr0] : 0.0f, d_r1 = (gr1 < N) ? Dh[gr1] : 0.0f;\n"
       << "  float dq_acc[D16][8];\n"
       << "  #pragma unroll\n"
       << "  for (int dn = 0; dn < D16; ++dn)\n"
       << "    #pragma unroll\n"
       << "    for (int e = 0; e < 8; ++e) dq_acc[dn][e] = 0.0f;\n\n"
       << "  auto load_kv_slab = [&](uint2 (*dst)[D4], const u16* src, int k0) {\n"
       << "    bool full_kv = (k0 + BC <= N);\n"
       << "    if (USE_LDG128 && full_kv) {\n"
       << "      constexpr int D8 = D4 / 2;\n"
       << "      for (int idx = tid; idx < BC * D8; idx += THR) {\n"
       << "        int r = idx / D8, d8 = idx - r * D8, sw = r & SWZ_MASK;\n"
       << "        uint4 v = *reinterpret_cast<const uint4*>(src + (u64)(k0 + r) * D + d8 * 8);\n"
       << "        dst[r][(2 * d8) ^ sw]     = make_uint2(v.x, v.y);\n"
       << "        dst[r][(2 * d8 + 1) ^ sw] = make_uint2(v.z, v.w);\n"
       << "      }\n"
       << "    } else {\n"
       << "      for (int idx = tid; idx < BC * D4; idx += THR) {\n"
       << "        int r = idx / D4, d4 = idx - r * D4, sw = r & SWZ_MASK;\n"
       << "        dst[r][d4 ^ sw] = load_u16x4_safe(src, k0 + r, d4, N, D);\n"
       << "      }\n"
       << "    }\n"
       << "  };\n\n";

    if (kvst == 1) {
        int elems = (g.vec_load & 1) ? (bc * (d4 / 2)) : (bc * d4);
        int iters = (elems + thr - 1) / thr;
        if (g.vec_load & 1) {
            os << "  constexpr int PF_ELEMS = BC * (D4 / 2), PF_ITERS = " << iters << ";\n"
               << "  uint4 rK_pf[PF_ITERS], rV_pf[PF_ITERS];\n"
               << "  auto pf_load = [&](uint4* rbuf, const u16* src, int k0) {\n"
               << "    bool full_kv = (k0 + BC <= N);\n"
               << "    constexpr int D8 = D4 / 2;\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D8, d8 = idx - r * D8;\n"
               << "        if (full_kv) rbuf[i] = *reinterpret_cast<const uint4*>(src + (u64)(k0 + r) * D + d8 * 8);\n"
               << "        else {\n"
               << "          uint2 lo = load_u16x4_safe(src, k0 + r, 2 * d8, N, D);\n"
               << "          uint2 hi = load_u16x4_safe(src, k0 + r, 2 * d8 + 1, N, D);\n"
               << "          rbuf[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n"
               << "        }\n"
               << "      }\n"
               << "    }\n"
               << "  };\n"
               << "  auto pf_store = [&](uint2 (*dst)[D4], const uint4* rbuf) {\n"
               << "    constexpr int D8 = D4 / 2;\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D8, d8 = idx - r * D8, sw = r & SWZ_MASK;\n"
               << "        dst[r][(2 * d8) ^ sw]     = make_uint2(rbuf[i].x, rbuf[i].y);\n"
               << "        dst[r][(2 * d8 + 1) ^ sw] = make_uint2(rbuf[i].z, rbuf[i].w);\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n";
        } else {
            os << "  constexpr int PF_ELEMS = BC * D4, PF_ITERS = " << iters << ";\n"
               << "  uint2 rK_pf[PF_ITERS], rV_pf[PF_ITERS];\n"
               << "  auto pf_load = [&](uint2* rbuf, const u16* src, int k0) {\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D4, d4 = idx - r * D4;\n"
               << "        rbuf[i] = load_u16x4_safe(src, k0 + r, d4, N, D);\n"
               << "      }\n"
               << "    }\n"
               << "  };\n"
               << "  auto pf_store = [&](uint2 (*dst)[D4], const uint2* rbuf) {\n"
               << "    #pragma unroll\n"
               << "    for (int i = 0; i < PF_ITERS; ++i) {\n"
               << "      int idx = tid + i * THR;\n"
               << "      if (idx < PF_ELEMS) {\n"
               << "        int r = idx / D4, d4 = idx - r * D4, sw = r & SWZ_MASK;\n"
               << "        dst[r][d4 ^ sw] = rbuf[i];\n"
               << "      }\n"
               << "    }\n"
               << "  };\n\n";
        }
    }

    os << "  int max_k = CAUSAL ? ((q_tile + BR < N) ? (q_tile + BR) : N) : N;\n"
       << "  int n_kv = (max_k + BC - 1) / BC;\n"
       << "  if ((KVST == 1 || KVST == 2) && n_kv > 0) {\n"
       << "    load_kv_slab(smK[0], Kh, 0); load_kv_slab(smV[0], Vh, 0); __syncthreads();\n"
       << "  }\n\n"
       << "  for (int k_st = 0; k_st < n_kv; ++k_st) {\n"
       << "    int k0 = k_st * BC;\n"
       << "    int cb = (KVST == 2) ? (k_st & 1) : 0, nb = cb ^ 1;\n"
       << "    bool warp_active = !CAUSAL || (k0 < warp_q1);\n"
       << "    if (KVST == 0) { load_kv_slab(smK[0], Kh, k0); load_kv_slab(smV[0], Vh, k0); __syncthreads(); }\n";
    if (kvst == 1) os << "    if (k_st + 1 < n_kv) pf_load(rK_pf, Kh, (k_st + 1) * BC);\n";

    os << "    u32 h01[WN_T], h23[WN_T], h45[WN_T], h67[WN_T];\n"
       << "    if (warp_active) {\n"
       << "      auto do_exp2 = [](float x) -> float { return (EXP_MODE == 0) ? fast_ex2_ptx(x) : exp2f(x); };\n"
       << "      bool need_mask = (k0 + BC > N) || (CAUSAL && (k0 + BC > warp_q0));\n"
       << "      int qr = wid * 16 + ar, qsw = qr & SWZ_MASK;\n"
       << "      {\n"
       << "        float S[WN_T][8];\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn)\n"
       << "          #pragma unroll\n"
       << "          for (int e = 0; e < 8; ++e) S[tn][e] = 0.0f;\n"
       << "        " << g12_unroll << "\n"
       << "        for (int d4 = 0; d4 < D4; ++d4) {\n"
       << "          uint2 vq = smQ[qr][d4 ^ qsw]; u32 fQ[2] = {vq.x, vq.y};\n"
       << "          #pragma unroll\n"
       << "          for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "            int kr = tn * 16 + bc_row, ksw = kr & SWZ_MASK;\n"
       << "            uint2 vk = smK[cb][kr][d4 ^ ksw]; u32 fK[2] = {vk.x, vk.y};\n"
       << "            mma_rc(S[tn], fQ, fK);\n"
       << "          }\n"
       << "        }\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          int c0 = k0 + tn * 16 + out_c0, c2 = k0 + tn * 16 + out_c2;\n"
       << "          float pv[8];\n"
       << "          if (!need_mask) {\n"
       << "            pv[0] = do_exp2(S[tn][0]*s_log2 - l_r0); pv[1] = do_exp2(S[tn][1]*s_log2 - l_r0);\n"
       << "            pv[2] = do_exp2(S[tn][2]*s_log2 - l_r1); pv[3] = do_exp2(S[tn][3]*s_log2 - l_r1);\n"
       << "            pv[4] = do_exp2(S[tn][4]*s_log2 - l_r0); pv[5] = do_exp2(S[tn][5]*s_log2 - l_r0);\n"
       << "            pv[6] = do_exp2(S[tn][6]*s_log2 - l_r1); pv[7] = do_exp2(S[tn][7]*s_log2 - l_r1);\n"
       << "          } else {\n"
       << "            auto m_ok = [&](int gr, int gc) -> bool { return (gr < N) && (gc < N) && (!CAUSAL || (gc <= gr)); };\n"
       << "            pv[0] = m_ok(gr0, c0)     ? do_exp2(S[tn][0]*s_log2 - l_r0) : 0.0f;\n"
       << "            pv[1] = m_ok(gr0, c0 + 1) ? do_exp2(S[tn][1]*s_log2 - l_r0) : 0.0f;\n"
       << "            pv[2] = m_ok(gr1, c0)     ? do_exp2(S[tn][2]*s_log2 - l_r1) : 0.0f;\n"
       << "            pv[3] = m_ok(gr1, c0 + 1) ? do_exp2(S[tn][3]*s_log2 - l_r1) : 0.0f;\n"
       << "            pv[4] = m_ok(gr0, c2)     ? do_exp2(S[tn][4]*s_log2 - l_r0) : 0.0f;\n"
       << "            pv[5] = m_ok(gr0, c2 + 1) ? do_exp2(S[tn][5]*s_log2 - l_r0) : 0.0f;\n"
       << "            pv[6] = m_ok(gr1, c2)     ? do_exp2(S[tn][6]*s_log2 - l_r1) : 0.0f;\n"
       << "            pv[7] = m_ok(gr1, c2 + 1) ? do_exp2(S[tn][7]*s_log2 - l_r1) : 0.0f;\n"
       << "          }\n"
       << "          h01[tn] = pack_f2_to_h2(pv[0], pv[1]); h23[tn] = pack_f2_to_h2(pv[2], pv[3]);\n"
       << "          h45[tn] = pack_f2_to_h2(pv[4], pv[5]); h67[tn] = pack_f2_to_h2(pv[6], pv[7]);\n"
       << "        }\n"
       << "      }\n" // S dies here!
       << "      {\n"
       << "        float dP[WN_T][8];\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn)\n"
       << "          #pragma unroll\n"
       << "          for (int e = 0; e < 8; ++e) dP[tn][e] = 0.0f;\n"
       << "        " << g12_unroll << "\n"
       << "        for (int d4 = 0; d4 < D4; ++d4) {\n"
       << "          uint2 vdo = smDO[qr][d4 ^ qsw]; u32 fDO[2] = {vdo.x, vdo.y};\n"
       << "          #pragma unroll\n"
       << "          for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "            int kr = tn * 16 + bc_row, ksw = kr & SWZ_MASK;\n"
       << "            uint2 vv = smV[cb][kr][d4 ^ ksw]; u32 fV[2] = {vv.x, vv.y};\n"
       << "            mma_rc(dP[tn], fDO, fV);\n"
       << "          }\n"
       << "        }\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          float sv0 = h16_to_f32((u16)(h01[tn] & 0xFFFFu)) * (dP[tn][0] - d_r0);\n"
       << "          float sv1 = h16_to_f32((u16)(h01[tn] >> 16))     * (dP[tn][1] - d_r0);\n"
       << "          float sv2 = h16_to_f32((u16)(h23[tn] & 0xFFFFu)) * (dP[tn][2] - d_r1);\n"
       << "          float sv3 = h16_to_f32((u16)(h23[tn] >> 16))     * (dP[tn][3] - d_r1);\n"
       << "          float sv4 = h16_to_f32((u16)(h45[tn] & 0xFFFFu)) * (dP[tn][4] - d_r0);\n"
       << "          float sv5 = h16_to_f32((u16)(h45[tn] >> 16))     * (dP[tn][5] - d_r0);\n"
       << "          float sv6 = h16_to_f32((u16)(h67[tn] & 0xFFFFu)) * (dP[tn][6] - d_r1);\n"
       << "          float sv7 = h16_to_f32((u16)(h67[tn] >> 16))     * (dP[tn][7] - d_r1);\n"
       << "          h01[tn] = pack_f2_to_h2(sv0, sv1); h23[tn] = pack_f2_to_h2(sv2, sv3);\n"
       << "          h45[tn] = pack_f2_to_h2(sv4, sv5); h67[tn] = pack_f2_to_h2(sv6, sv7);\n"
       << "        }\n"
       << "      }\n" // dP dies here!
       << "    }\n";

    if (kvst == 2) os << "    if (k_st + 1 < n_kv) load_kv_slab(smK[nb], Kh, (k_st + 1) * BC);\n";
    else if (kvst == 1) os << "    if (k_st + 1 < n_kv) pf_load(rV_pf, Vh, (k_st + 1) * BC);\n";

    os << "    if (warp_active) {\n"
       << "      int base_l = lane & 0x15, is_r1 = (lane >> 1) & 1;\n"
       << "      #pragma unroll\n"
       << "      for (int tn = 0; tn < WN_T; ++tn) {\n";
    if (db3) {
        os << "        u32 fK[2][D16][2];\n"
           << "        {\n"
           << "          int kr = tn * 16 + sub, ksw = kr & SWZ_MASK;\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D16; ++dn) {\n"
           << "            uint2 vk = smK[cb][kr][(dn * 4 + v_n4) ^ ksw];\n"
           << "            fK[0][dn][0] = vk.x; fK[0][dn][1] = vk.y;\n"
           << "          }\n"
           << "        }\n"
           << "        #pragma unroll\n"
           << "        for (int k4 = 0; k4 < 4; ++k4) {\n"
           << "          int fc = k4 & 1, fn = fc ^ 1;\n"
           << "          if (k4 + 1 < 4) {\n"
           << "            int kr = tn * 16 + (k4 + 1) * 4 + sub, ksw = kr & SWZ_MASK;\n"
           << "            #pragma unroll\n"
           << "            for (int dn = 0; dn < D16; ++dn) {\n"
           << "              uint2 vk = smK[cb][kr][(dn * 4 + v_n4) ^ ksw];\n"
           << "              fK[fn][dn][0] = vk.x; fK[fn][dn][1] = vk.y;\n"
           << "            }\n"
           << "          }\n";
    } else {
        os << "        #pragma unroll\n"
           << "        for (int k4 = 0; k4 < 4; ++k4) {\n"
           << "          int kr = tn * 16 + k4 * 4 + sub, ksw = kr & SWZ_MASK;\n"
           << "          u32 fK[D16][2];\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D16; ++dn) {\n"
           << "            uint2 vk = smK[cb][kr][(dn * 4 + v_n4) ^ ksw];\n"
           << "            fK[dn][0] = vk.x; fK[dn][1] = vk.y;\n"
           << "          }\n";
    }
    const char *fk_e = db3 ? "fK[fc][dn]" : "fK[dn]";
    os << "          int src0 = base_l | ((k4 >> 1) << 3), src1 = src0 | 2;\n"
       << "          u32 vr0 = ((k4 & 1) == 0) ? h01[tn] : h45[tn];\n"
       << "          u32 vr1 = ((k4 & 1) == 0) ? h23[tn] : h67[tn];\n"
       << "          u32 a0 = __shfl_sync(0xFFFFFFFFu, vr0, src0), b0 = __shfl_sync(0xFFFFFFFFu, vr1, src0);\n"
       << "          u32 a1 = __shfl_sync(0xFFFFFFFFu, vr0, src1), b1 = __shfl_sync(0xFFFFFFFFu, vr1, src1);\n"
       << "          u32 fDS[2] = { is_r1 ? b0 : a0, is_r1 ? b1 : a1 };\n"
       << "          #pragma unroll\n"
       << "          for (int dn = 0; dn < D16; ++dn) mma_rr(dq_acc[dn], fDS, " << fk_e << ");\n"
       << "        }\n"
       << "      }\n"
       << "    }\n";

    if (kvst == 2) os << "    if (k_st + 1 < n_kv) { load_kv_slab(smV[nb], Vh, (k_st + 1) * BC); __syncthreads(); }\n";
    else if (kvst == 1) os << "    if (k_st + 1 < n_kv) { __syncthreads(); pf_store(smK[0], rK_pf); pf_store(smV[0], rV_pf); __syncthreads(); }\n";
    else os << "    __syncthreads();\n";

    os << "  }\n\n"
       << "  #pragma unroll\n"
       << "  for (int dn = 0; dn < D16; ++dn) {\n"
       << "    int c0 = dn * 16 + out_c0, c2 = dn * 16 + out_c2;\n"
       << "    if (gr0 < N) {\n"
       << "      *reinterpret_cast<float2*>(dQh + (u64)gr0 * D + c0) = make_float2(dq_acc[dn][0]*scale, dq_acc[dn][1]*scale);\n"
       << "      *reinterpret_cast<float2*>(dQh + (u64)gr0 * D + c2) = make_float2(dq_acc[dn][4]*scale, dq_acc[dn][5]*scale);\n"
       << "    }\n"
       << "    if (gr1 < N) {\n"
       << "      *reinterpret_cast<float2*>(dQh + (u64)gr1 * D + c0) = make_float2(dq_acc[dn][2]*scale, dq_acc[dn][3]*scale);\n"
       << "      *reinterpret_cast<float2*>(dQh + (u64)gr1 * D + c2) = make_float2(dq_acc[dn][6]*scale, dq_acc[dn][7]*scale);\n"
       << "    }\n"
       << "  }\n"
       << "}\n";

    return os.str();
}

} // namespace cubean
