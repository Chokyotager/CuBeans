#pragma once
// CuBean — Volta sm_70 Tensor-Core FlashAttention-2 / SDPA DSL V2 (18 Evolvable Coordinates)
//
// Rich Volta microarchitectural search space for multi-hour PT-DHMC evolution:
//   1. Tile geometry: warps {2,4,8}, wm_t {1,2}, Bc {16,32,64,128}
//   2. Q placement: REG vs SMEM
//   3. KV pipeline: 1bufKV, simKV, 2xKV, and regPrefetch_KV (true Volta register-staged LDG overlap!)
//   4. P staging: 100% in-register __shfl_sync (0 B SMEM!) vs warp-private smP
//   5. 16-row 0-bank-conflict XOR swizzle (r & SWZ_MASK, swz_B in 0..4)
//   6. Fast softmax exp: 1-cycle PTX `ex2.approx.ftz.f32`, prescaled `exp2f`, or IEEE `expf`
//   7. Lazy O rescaling: skip 32-64 FP32 muls when alpha == 1.0f (~85% of KV tiles!)
//   8. Double-buffered LDS.64 fragments in BOTH GEMM 1 (fB) and GEMM 2 (fV)
//   9. P-shuffle / HMMA interleaving order + snake vs row-major HMMA order
//  10. L2 head-grouped & reverse-diagonal causal CTA scheduling (cta_sched 0..4)
//  11. Direct ptxas register budgeting via CU_JIT_MAX_REGISTERS + __launch_bounds__ minBlocks

#include "arch_profile.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <algorithm>

namespace cubean {

__host__ __device__ __forceinline__ int hd_maxrreg_val(int idx) {
    switch (idx) {
        case 1: return 96;  case 2: return 112; case 3: return 128; case 4: return 144;
        case 5: return 160; case 6: return 168; case 7: return 192; case 8: return 224;
        default: return 0; // auto
    }
}

__host__ __device__ __forceinline__ int hd_warps_val(int idx) {
    switch (idx & 3) {
        case 0: return 2;
        case 1: return 4;
        case 2: return 6; // Volta sweet spot: 6w x 2 CTAs/SM = 12w/SM @ <=168 regs!
        default: return 8;
    }
}

struct SdpaVoltaGenome {
    uint8_t warps_idx;       // 0: {0:2, 1:4, 2:6, 3:8} warps per CTA
    uint8_t wm_t_idx;        // 1: {0:1, 1:2} 16-row Q tiles per warp -> Br = warps * wm_t * 16
    uint8_t bc_idx;          // 2: {0:16, 1:32, 2:64, 3:128} KV tile size Bc
    uint8_t q_in_reg;        // 3: {0:SMEM_Q, 1:REG_Q}
    uint8_t kv_stage_mode;   // 4: {0:1bufKV, 1:simKV, 2:2xKV, 3:regPF_2buf, 4:simPF_1buf}
    uint8_t p_staging;       // 5: {0:REG_SHFL_ZERO_SMEM, 1:SMEM_P}
    uint8_t swz_B;           // 6: {0..4} XOR swizzle bits on smK/smV (4 => 16-row 0-conflict!)
    uint8_t exp_mode;        // 7: {0:ptx_ex2_ftz, 1:exp2f_prescaled, 2:ieee_expf}
    uint8_t vec_load;        // 8: {0:64b_uint2, 1:128b_uint4}
    uint8_t mma_order;       // 9: {0:row_major, 1:snake}
    uint8_t causal_fast;     // 10: {0:uniform_mask, 1:unbranched_interior}
    uint8_t cta_sched;       // 11: {0:linear, 1:rev_causal, 2:bh_swz2, 3:bh_swz4, 4:rev_bh_swz4}
    uint8_t lazy_rescale;    // 12: {0:always, 1:skip_if_alpha_eq_1}
    uint8_t gemm1_dbuf;      // 13: {0:single_fB, 1:double_buf_fB}
    uint8_t gemm2_dbuf;      // 14: {0:single_fV, 1:double_buf_fV}
    uint8_t shfl_interleave; // 15: {0:per_k4_shfl, 1:prepack_all4_k4}
    uint8_t max_ctas_hint;   // 16: {0:1, 1:2, 2:3} __launch_bounds__ minBlocks (when maxrreg=0)
    uint8_t maxrreg_idx;     // 17: {0:auto, 1:96, 2:112, 3:128, 4:144, 5:160, 6:168, 7:192, 8:224}
    uint8_t unroll_mode;     // 18: {0:full, 1:u4, 2:u2, 3:u1} GEMM1 d4 unroll (reg vs ILP!)
    uint8_t pack_mode;       // 19: {0:shift_or, 1:ptx_prmt} FP32->FP16x2 pack

    __host__ __device__ int num_warps() const { return hd_warps_val(warps_idx); }
    __host__ __device__ int wm_t()      const { return (wm_t_idx & 1) + 1; }         // 1, 2
    __host__ __device__ int Bc()        const { return 16 << (bc_idx & 3); }         // 16, 32, 64, 128
    __host__ __device__ int Br()        const { return num_warps() * wm_t() * 16; }
    __host__ __device__ int threads()   const { return num_warps() * 32; }
    __host__ __device__ int wn_t()      const { return Bc() / 16; }
    __host__ __device__ int min_ctas()  const { return (max_ctas_hint % 3) + 1; }
    __host__ __device__ int max_regs()  const { return hd_maxrreg_val(maxrreg_idx % 9); }

    __host__ __device__ int smem_bytes(int D) const {
        int br = Br(), bc = Bc(), d4 = D / 4;
        int kv = kv_stage_mode % 5;
        int q_bytes  = (q_in_reg == 0) ? (br * d4 * 8) : 0;
        int kv_mult  = (kv == 0) ? 1 : ((kv == 1 || kv == 4) ? 2 : 4);
        int kv_bytes = kv_mult * bc * d4 * 8;
        int p_bytes  = (p_staging == 1) ? (num_warps() * wm_t() * 16 * (bc / 4) * 8) : 0;
        return q_bytes + kv_bytes + p_bytes;
    }

    __host__ __device__ int est_regs(int D) const {
        int d16 = D / 16; // 4 for D=64, 8 for D=128
        int wt = wm_t();
        int kv = kv_stage_mode % 5;
        int q_regs  = q_in_reg ? (wt * (D / 4) * 2) : (wt * 4);
        int o_regs  = wt * d16 * 8;
        int s_regs  = wt * wn_t() * 8;
        int kv_regs = (kv >= 3) ? (16 + (Bc() * (D / 4) * 2) / threads() * 2)
                    : ((kv == 2) ? 28 : 14);
        int p_regs  = (p_staging == 0) ? (shfl_interleave ? (wt * 8 + 16) : 20) : 14;
        int db_regs = (gemm1_dbuf ? (wn_t() * 2) : 0) + (gemm2_dbuf ? (d16 * 2) : 0);
        int ur_save = (q_in_reg == 0 && (unroll_mode & 3) >= 2) ? -12 : ((q_in_reg == 0 && (unroll_mode & 3) == 1) ? -6 : 0);
        return q_regs + o_regs + s_regs + kv_regs + p_regs + db_regs + ur_save + 20;
    }
};

inline std::string sdpa_genome_summary(const SdpaVoltaGenome &g, int D) {
    char buf[288];
    const char *kvm[5]  = {"1bufKV", "simKV", "2xKV", "regPF", "simPF"};
    const char *expm[3] = {"ptxEx2", "exp2f", "expf"};
    const char *csch[5] = {"lin", "revC", "bhS2", "bhS4", "rbhS4"};
    const char *urm[4]  = {"uF", "u4", "u2", "u1"};
    std::snprintf(buf, sizeof(buf),
        "Br=%d Bc=%d w=%d(wm=%d) Q=%s KV=%s P=%s swz=%d exp=%s vec=%d lazy=%d db=%d%d shf=%d csch=%s ord=%d ur=%s pk=%d lb=%d mr=%d smem=%dB",
        g.Br(), g.Bc(), g.num_warps(), g.wm_t(),
        g.q_in_reg ? "REG" : "SMEM",
        kvm[g.kv_stage_mode % 5],
        g.p_staging ? "SMEM" : "SHFL",
        (int)g.swz_B, expm[g.exp_mode % 3],
        g.vec_load ? 128 : 64, (int)(g.lazy_rescale & 1),
        (int)(g.gemm1_dbuf & 1), (int)(g.gemm2_dbuf & 1),
        (int)(g.shfl_interleave & 1), csch[g.cta_sched % 5],
        (int)(g.mma_order & 1), urm[g.unroll_mode & 3], (int)(g.pack_mode & 1),
        g.min_ctas(), g.max_regs(), g.smem_bytes(D));
    return std::string(buf);
}

inline std::string emit_sdpa_volta_hmma_kernel(
    const SdpaVoltaGenome &g,
    int D,
    int causal,
    const std::string &kernel_name
) {
    int warps = g.num_warps();
    int thr   = warps * 32;
    int wt    = g.wm_t();
    int br    = g.Br();
    int bc    = g.Bc();
    int wn_t  = bc / 16;
    int d4    = D / 4;   // 16 (D=64) or 32 (D=128)
    int d16   = D / 16;  // 4  (D=64) or 8  (D=128)
    int bc4   = bc / 4;
    int max_swz_bits = (d4 >= 16) ? 4 : 3;
    int swz_mask = (g.swz_B > 0) ? ((1 << std::min<int>(g.swz_B, max_swz_bits)) - 1) : 0;
    int min_ctas = g.min_ctas();
    if (g.smem_bytes(D) * min_ctas > 98304) min_ctas = 1;
    if (thr * min_ctas > 2048) min_ctas = 1;
    int kv_mode = g.kv_stage_mode % 5; // 0:1buf, 1:simKV, 2:2xKV, 3:regPF(2buf), 4:simPF(1buf)
    int exp_mode = g.exp_mode % 3;     // 0:ptx ex2.approx.ftz, 1:exp2f, 2:expf
    int use_log2 = (exp_mode <= 1) ? 1 : 0;
    int ur_mode  = (g.q_in_reg == 1) ? 0 : (g.unroll_mode & 3); // Q=REG requires full d4 unroll to avoid lmem array indexing!
    int pk_mode  = g.pack_mode & 1;
    const char *g1_unroll = (ur_mode == 0) ? "#pragma unroll"
                          : ((ur_mode == 1) ? "#pragma unroll 4"
                          : ((ur_mode == 2) ? "#pragma unroll 2" : "#pragma unroll 1"));

    std::ostringstream os;
    os << "// Auto-generated by CuBean Volta sm_70 Tensor-Core FlashAttention-2 V2 Emitter\n"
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
       << (pk_mode == 1
           ? "  u32 out; asm(\"{\\n\\t.reg .b16 ha, hb;\\n\\tcvt.rn.f16.f32 ha, %1;\\n\\tcvt.rn.f16.f32 hb, %2;\\n\\tmov.b32 %0, {ha, hb};\\n\\t}\" : \"=r\"(out) : \"f\"(a), \"f\"(b)); return out;\n"
           : "  u16 ha, hb;\n  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(ha) : \"f\"(a));\n  asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(hb) : \"f\"(b));\n  return (u32)ha | ((u32)hb << 16);\n")
       << "}\n\n"
       << "__device__ __forceinline__ u32 scale_h2_u32(u32 h2, float s) {\n"
       << "  float a, b;\n"
       << "  u16 lo = (u16)(h2 & 0xFFFFu), hi = (u16)(h2 >> 16);\n"
       << "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(a) : \"h\"(lo));\n"
       << "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(b) : \"h\"(hi));\n"
       << "  return pack_f2_to_h2(a * s, b * s);\n"
       << "}\n\n"
       << "__device__ __forceinline__ uint2 load_u16x4_safe(const u16* base, int r, int d4_idx, int R_lim, int D_lim) {\n"
       << "  if (r >= R_lim) return make_uint2(0u, 0u);\n"
       << "  return *reinterpret_cast<const uint2*>(base + (u64)r * D_lim + d4_idx * 4);\n"
       << "}\n\n"
       << "extern \"C\" __global__ void "
       << (g.max_regs() > 0 ? std::string("")
                            : ("__launch_bounds__(" + std::to_string(thr) + ", " + std::to_string(min_ctas) + ")"))
       << "\n"
       << kernel_name << "(\n"
       << "    const u16* __restrict__ Q,\n"
       << "    const u16* __restrict__ K,\n"
       << "    const u16* __restrict__ V,\n"
       << "    float*     __restrict__ O,\n"
       << "    int BH, int N, float scale)\n"
       << "{\n"
       << "  constexpr int BR = " << br << ", BC = " << bc << ", D = " << D << ";\n"
       << "  constexpr int D4 = " << d4 << ", D16 = " << d16 << ", BC4 = " << bc4 << ";\n"
       << "  constexpr int WM_T = " << wt << ", WN_T = " << wn_t << ", THR = " << thr << ";\n"
       << "  constexpr int SWZ_MASK = " << swz_mask << ";\n"
       << "  constexpr int CAUSAL = " << causal << ";\n"
       << "  constexpr int KV_MODE = " << kv_mode << ";\n"
       << "  constexpr int EXP_MODE = " << exp_mode << ";\n"
       << "  constexpr int USE_LOG2 = " << use_log2 << ";\n"
       << "  constexpr int USE_LDG128 = " << (int)(g.vec_load & 1) << ";\n"
       << "  constexpr int CAUSAL_FAST = " << (int)(g.causal_fast & 1) << ";\n"
       << "  constexpr int CTA_SCHED = " << (int)(g.cta_sched % 5) << ";\n"
       << "  constexpr int LAZY_RESCALE = " << (int)(g.lazy_rescale & 1) << ";\n"
       << "  constexpr float LOG2E = 1.4426950408889634f;\n\n"
       << "  // Evolvable 2D CTA scheduling (L2 head-grouping + reverse-diagonal causal load balance!)\n"
       << "  int q_grid = (int)gridDim.x, bh_grid = (int)gridDim.y;\n"
       << "  int q_blk = (int)blockIdx.x, bh = (int)blockIdx.y;\n"
       << "  if (CTA_SCHED == 1) {\n"
       << "    if (CAUSAL) q_blk = q_grid - 1 - q_blk;\n"
       << "  } else if (CTA_SCHED == 2 || CTA_SCHED == 3 || CTA_SCHED == 4) {\n"
       << "    constexpr int G = (CTA_SCHED == 2) ? 2 : 4;\n"
       << "    int lin = bh * q_grid + q_blk;\n"
       << "    int gsz = q_grid * G;\n"
       << "    int gid = lin / gsz;\n"
       << "    int bh0 = gid * G;\n"
       << "    int gw  = (bh_grid - bh0 < G) ? (bh_grid - bh0) : G;\n"
       << "    int in  = lin - gid * gsz;\n"
       << "    q_blk = in / gw;\n"
       << "    bh    = bh0 + (in % gw);\n"
       << "    if (CTA_SCHED == 4 && CAUSAL) q_blk = q_grid - 1 - q_blk;\n"
       << "  }\n"
       << "  int q_tile = q_blk * BR;\n"
       << "  if (bh >= BH || q_tile >= N) return;\n\n"
       << "  const u16* Qh = Q + (u64)bh * N * D;\n"
       << "  const u16* Kh = K + (u64)bh * N * D;\n"
       << "  const u16* Vh = V + (u64)bh * N * D;\n"
       << "  float*     Oh = O + (u64)bh * N * D;\n\n"
       << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
       << "  int qp_m = (lane >> 2) & 1, qp_n = (lane >> 3) & 1, hi = (lane >> 4) & 1, sub = lane & 3;\n"
       << "  int ar = 8 * qp_m + 4 * hi + sub;\n"
       << "  int bc_row = 8 * qp_n + 4 * hi + sub;\n"
       << "  int v_n4 = (8 * qp_n + 4 * hi) >> 2;\n"
       << "  int out_r0 = 8 * qp_m + 4 * hi + (lane & 1);\n"
       << "  int out_r1 = out_r0 + 2;\n"
       << "  int out_c0 = 8 * qp_n + (lane & 2);\n"
       << "  int out_c2 = out_c0 + 4;\n\n"
       << "  extern __shared__ char smem_raw[];\n"
       << "  u64 sm_off = 0;\n";

    if (g.q_in_reg == 0) {
        os << "  auto smQ = reinterpret_cast<uint2 (*)[D4]>(smem_raw + sm_off); sm_off += (u64)BR * D4 * 8;\n";
    }
    if (kv_mode == 0) {
        os << "  auto smK = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off);\n"
           << "  auto smV = smK; sm_off += (u64)BC * D4 * 8;\n";
    } else if (kv_mode == 1 || kv_mode == 4) {
        os << "  auto smK = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off); sm_off += (u64)BC * D4 * 8;\n"
           << "  auto smV = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off); sm_off += (u64)BC * D4 * 8;\n";
    } else {
        os << "  auto smK = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off); sm_off += (u64)2 * BC * D4 * 8;\n"
           << "  auto smV = reinterpret_cast<uint2 (*)[BC][D4]>(smem_raw + sm_off); sm_off += (u64)2 * BC * D4 * 8;\n";
    }
    if (g.p_staging == 1) {
        os << "  auto smP_all = reinterpret_cast<uint2 (*)[WM_T * 16][BC4]>(smem_raw + sm_off);\n"
           << "  auto smP = smP_all[wid];\n";
    }

    os << "\n  const float q_scale = USE_LOG2 ? (scale * LOG2E) : scale;\n";
    if (g.q_in_reg == 1) {
        os << "  u32 fQ[WM_T][D4][2];\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "    int gr = q_tile + wid * (WM_T * 16) + tm * 16 + ar;\n"
           << "    " << g1_unroll << "\n"
           << "    for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "      uint2 v = load_u16x4_safe(Qh, gr, d4, N, D);\n"
           << "      fQ[tm][d4][0] = scale_h2_u32(v.x, q_scale);\n"
           << "      fQ[tm][d4][1] = scale_h2_u32(v.y, q_scale);\n"
           << "    }\n"
           << "  }\n";
    } else {
        os << "  for (int idx = tid; idx < BR * D4; idx += THR) {\n"
           << "    int r = idx / D4, d4 = idx - r * D4;\n"
           << "    uint2 v = load_u16x4_safe(Qh, q_tile + r, d4, N, D);\n"
           << "    v.x = scale_h2_u32(v.x, q_scale); v.y = scale_h2_u32(v.y, q_scale);\n"
           << "    smQ[r][d4 ^ (r & SWZ_MASK)] = v;\n"
           << "  }\n"
           << "  __syncthreads();\n";
    }

    os << "\n  float o_acc[WM_T][D16][8];\n"
       << "  float m_r0[WM_T], m_r1[WM_T], l_r0[WM_T], l_r1[WM_T];\n"
       << "  #pragma unroll\n"
       << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "    m_r0[tm] = -1e30f; m_r1[tm] = -1e30f;\n"
       << "    l_r0[tm] = 0.0f;   l_r1[tm] = 0.0f;\n"
       << "    #pragma unroll\n"
       << "    for (int dn = 0; dn < D16; ++dn)\n"
       << "      #pragma unroll\n"
       << "      for (int e = 0; e < 8; ++e) o_acc[tm][dn][e] = 0.0f;\n"
       << "  }\n\n";

    // G2S loader + optional register-staged prefetch helpers (for KV_MODE == 3!)
    os << "  auto load_kv_slab = [&](uint2 (*dst)[D4], const u16* src, int k0) {\n"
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

    if (kv_mode == 3 || kv_mode == 4) {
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
       << "  int warp_q0 = q_tile + wid * (WM_T * 16);\n"
       << "  int warp_q1 = warp_q0 + WM_T * 16;\n"
       << "  int n_kv = (max_k + BC - 1) / BC;\n"
       << "  if ((KV_MODE >= 2) && n_kv > 0) {\n"
       << "    load_kv_slab(smK[0], Kh, 0);\n"
       << "    load_kv_slab(smV[0], Vh, 0);\n"
       << "    __syncthreads();\n"
       << "  }\n\n"
       << "  for (int k_st = 0; k_st < n_kv; ++k_st) {\n"
       << "    int k0 = k_st * BC;\n"
       << "    int cb = (KV_MODE == 2 || KV_MODE == 3) ? (k_st & 1) : 0;\n"
       << "    int nb = cb ^ 1;\n"
       << "    bool warp_active = !CAUSAL || (k0 < warp_q1);\n"
       << "    if (KV_MODE == 0) {\n"
       << "      load_kv_slab(smK[0], Kh, k0); __syncthreads();\n"
       << "    } else if (KV_MODE == 1) {\n"
       << "      load_kv_slab(smK[0], Kh, k0); load_kv_slab(smV[0], Vh, k0); __syncthreads();\n"
       << "    }\n";
    if (kv_mode == 3 || kv_mode == 4) {
        os << "    if (k_st + 1 < n_kv) pf_load(rK_pf, Kh, (k_st + 1) * BC);\n";
    }

    // ---- GEMM 1: S = Q @ K^T ----
    os << "\n    float S[WM_T][WN_T][8];\n"
       << "    if (warp_active) {\n"
       << "    #pragma unroll\n"
       << "    for (int tm = 0; tm < WM_T; ++tm)\n"
       << "      #pragma unroll\n"
       << "      for (int tn = 0; tn < WN_T; ++tn)\n"
       << "        #pragma unroll\n"
       << "        for (int e = 0; e < 8; ++e) S[tm][tn][e] = 0.0f;\n\n";

    if (g.gemm1_dbuf) {
        os << "    u32 fB[2][WN_T][2];\n"
           << "    #pragma unroll\n"
           << "    for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "      int kr = tn * 16 + bc_row;\n"
           << "      uint2 vk = smK[cb][kr][0 ^ (kr & SWZ_MASK)];\n"
           << "      fB[0][tn][0] = vk.x; fB[0][tn][1] = vk.y;\n"
           << "    }\n"
           << "    " << g1_unroll << "\n"
           << "    for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "      int fc = d4 & 1, fn = fc ^ 1;\n"
           << "      if (d4 + 1 < D4) {\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "          int kr = tn * 16 + bc_row;\n"
           << "          uint2 vk = smK[cb][kr][(d4 + 1) ^ (kr & SWZ_MASK)];\n"
           << "          fB[fn][tn][0] = vk.x; fB[fn][tn][1] = vk.y;\n"
           << "        }\n"
           << "      }\n";
    } else {
        os << "    " << g1_unroll << "\n"
           << "    for (int d4 = 0; d4 < D4; ++d4) {\n"
           << "      u32 fB[WN_T][2];\n"
           << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "        int kr = tn * 16 + bc_row;\n"
           << "        uint2 vk = smK[cb][kr][d4 ^ (kr & SWZ_MASK)];\n"
           << "        fB[tn][0] = vk.x; fB[tn][1] = vk.y;\n"
           << "      }\n";
    }

    if (g.q_in_reg == 0) {
        os << "      u32 fA[WM_T][2];\n"
           << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "        int qr = wid * (WM_T * 16) + tm * 16 + ar;\n"
           << "        uint2 vq = smQ[qr][d4 ^ (qr & SWZ_MASK)];\n"
           << "        fA[tm][0] = vq.x; fA[tm][1] = vq.y;\n"
           << "      }\n";
    }

    const char *qa_expr = g.q_in_reg ? "fQ[tm][d4]" : "fA[tm]";
    const char *fb_expr = g.gemm1_dbuf ? "fB[fc][tn]" : "fB[tn]";
    if (g.mma_order == 1) {
        os << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "        if ((tm & 1) == 0) {\n"
           << "          #pragma unroll\n"
           << "          for (int tn = 0; tn < WN_T; ++tn) mma_rc(S[tm][tn], " << qa_expr << ", " << fb_expr << ");\n"
           << "        } else {\n"
           << "          #pragma unroll\n"
           << "          for (int tn = WN_T - 1; tn >= 0; --tn) mma_rc(S[tm][tn], " << qa_expr << ", " << fb_expr << ");\n"
           << "        }\n"
           << "      }\n";
    } else {
        os << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm)\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN_T; ++tn)\n"
           << "          mma_rc(S[tm][tn], " << qa_expr << ", " << fb_expr << ");\n";
    }
    os << "    }\n    }\n\n";

    if (kv_mode == 2) {
        os << "    if (k_st + 1 < n_kv) load_kv_slab(smK[nb], Kh, (k_st + 1) * BC);\n";
    } else if (kv_mode == 3) {
        os << "    if (k_st + 1 < n_kv) { pf_store(smK[nb], rK_pf); pf_load(rV_pf, Vh, (k_st + 1) * BC); }\n";
    } else if (kv_mode == 4) {
        os << "    if (k_st + 1 < n_kv) pf_load(rV_pf, Vh, (k_st + 1) * BC);\n";
    } else if (kv_mode == 0) {
        os << "    __syncthreads(); load_kv_slab(smV[0], Vh, k0);\n";
    }

    // ---- 2-Shuffle In-Register Online Softmax + PTX ex2.approx.ftz + Lazy O Rescaling ----
    os << "\n    auto do_exp = [](float x) -> float {\n"
       << "      if (EXP_MODE == 0) return fast_ex2_ptx(x);\n"
       << "      if (EXP_MODE == 1) return exp2f(x);\n"
       << "      return expf(x);\n"
       << "    };\n"
       << "    bool need_mask = (k0 + BC > N) || (CAUSAL && (!CAUSAL_FAST || (k0 + BC > warp_q0)));\n"
       << "    u32 h01[WM_T][WN_T], h23[WM_T][WN_T], h45[WM_T][WN_T], h67[WM_T][WN_T];\n"
       << "    if (warp_active) {\n"
       << "    #pragma unroll\n"
       << "    for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "      int gr0 = q_tile + wid * (WM_T * 16) + tm * 16 + out_r0;\n"
       << "      int gr1 = q_tile + wid * (WM_T * 16) + tm * 16 + out_r1;\n"
       << "      float rmax0 = -1e30f, rmax1 = -1e30f;\n"
       << "      if (need_mask) {\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          int c0 = k0 + tn * 16 + out_c0, c2 = k0 + tn * 16 + out_c2;\n"
       << "          int lim0 = CAUSAL ? ((gr0 + 1 < N) ? (gr0 + 1) : N) : N;\n"
       << "          int lim1 = CAUSAL ? ((gr1 + 1 < N) ? (gr1 + 1) : N) : N;\n"
       << "          if (c0     >= lim0) S[tm][tn][0] = -1e30f;\n"
       << "          if (c0 + 1 >= lim0) S[tm][tn][1] = -1e30f;\n"
       << "          if (c0     >= lim1) S[tm][tn][2] = -1e30f;\n"
       << "          if (c0 + 1 >= lim1) S[tm][tn][3] = -1e30f;\n"
       << "          if (c2     >= lim0) S[tm][tn][4] = -1e30f;\n"
       << "          if (c2 + 1 >= lim0) S[tm][tn][5] = -1e30f;\n"
       << "          if (c2     >= lim1) S[tm][tn][6] = -1e30f;\n"
       << "          if (c2 + 1 >= lim1) S[tm][tn][7] = -1e30f;\n"
       << "        }\n"
       << "      }\n"
       << "      #pragma unroll\n"
       << "      for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "        rmax0 = fmaxf(rmax0, fmaxf(fmaxf(S[tm][tn][0], S[tm][tn][1]), fmaxf(S[tm][tn][4], S[tm][tn][5])));\n"
       << "        rmax1 = fmaxf(rmax1, fmaxf(fmaxf(S[tm][tn][2], S[tm][tn][3]), fmaxf(S[tm][tn][6], S[tm][tn][7])));\n"
       << "      }\n"
       << "      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));\n"
       << "      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 8));\n"
       << "      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));\n"
       << "      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 8));\n\n"
       << "      float m_new0 = fmaxf(m_r0[tm], rmax0);\n"
       << "      float m_new1 = fmaxf(m_r1[tm], rmax1);\n"
       << "      float alpha0 = (m_r0[tm] > -1e20f) ? do_exp(m_r0[tm] - m_new0) : 0.0f;\n"
       << "      float alpha1 = (m_r1[tm] > -1e20f) ? do_exp(m_r1[tm] - m_new1) : 0.0f;\n"
       << "      if (!LAZY_RESCALE || __any_sync(0xFFFFFFFFu, (m_new0 > m_r0[tm]) || (m_new1 > m_r1[tm]))) {\n"
       << "        #pragma unroll\n"
       << "        for (int dn = 0; dn < D16; ++dn) {\n"
       << "          o_acc[tm][dn][0] *= alpha0; o_acc[tm][dn][1] *= alpha0;\n"
       << "          o_acc[tm][dn][4] *= alpha0; o_acc[tm][dn][5] *= alpha0;\n"
       << "          o_acc[tm][dn][2] *= alpha1; o_acc[tm][dn][3] *= alpha1;\n"
       << "          o_acc[tm][dn][6] *= alpha1; o_acc[tm][dn][7] *= alpha1;\n"
       << "        }\n"
       << "      }\n\n"
       << "      float rsum0 = 0.0f, rsum1 = 0.0f;\n"
       << "      if (!need_mask) {\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          float p0 = do_exp(S[tm][tn][0] - m_new0), p1 = do_exp(S[tm][tn][1] - m_new0);\n"
       << "          float p2 = do_exp(S[tm][tn][2] - m_new1), p3 = do_exp(S[tm][tn][3] - m_new1);\n"
       << "          float p4 = do_exp(S[tm][tn][4] - m_new0), p5 = do_exp(S[tm][tn][5] - m_new0);\n"
       << "          float p6 = do_exp(S[tm][tn][6] - m_new1), p7 = do_exp(S[tm][tn][7] - m_new1);\n"
       << "          rsum0 += (p0 + p1) + (p4 + p5); rsum1 += (p2 + p3) + (p6 + p7);\n"
       << "          h01[tm][tn] = pack_f2_to_h2(p0, p1); h23[tm][tn] = pack_f2_to_h2(p2, p3);\n"
       << "          h45[tm][tn] = pack_f2_to_h2(p4, p5); h67[tm][tn] = pack_f2_to_h2(p6, p7);\n"
       << "        }\n"
       << "      } else {\n"
       << "        #pragma unroll\n"
       << "        for (int tn = 0; tn < WN_T; ++tn) {\n"
       << "          float p0 = (S[tm][tn][0] > -1e20f) ? do_exp(S[tm][tn][0] - m_new0) : 0.0f;\n"
       << "          float p1 = (S[tm][tn][1] > -1e20f) ? do_exp(S[tm][tn][1] - m_new0) : 0.0f;\n"
       << "          float p2 = (S[tm][tn][2] > -1e20f) ? do_exp(S[tm][tn][2] - m_new1) : 0.0f;\n"
       << "          float p3 = (S[tm][tn][3] > -1e20f) ? do_exp(S[tm][tn][3] - m_new1) : 0.0f;\n"
       << "          float p4 = (S[tm][tn][4] > -1e20f) ? do_exp(S[tm][tn][4] - m_new0) : 0.0f;\n"
       << "          float p5 = (S[tm][tn][5] > -1e20f) ? do_exp(S[tm][tn][5] - m_new0) : 0.0f;\n"
       << "          float p6 = (S[tm][tn][6] > -1e20f) ? do_exp(S[tm][tn][6] - m_new1) : 0.0f;\n"
       << "          float p7 = (S[tm][tn][7] > -1e20f) ? do_exp(S[tm][tn][7] - m_new1) : 0.0f;\n"
       << "          rsum0 += (p0 + p1) + (p4 + p5); rsum1 += (p2 + p3) + (p6 + p7);\n"
       << "          h01[tm][tn] = pack_f2_to_h2(p0, p1); h23[tm][tn] = pack_f2_to_h2(p2, p3);\n"
       << "          h45[tm][tn] = pack_f2_to_h2(p4, p5); h67[tm][tn] = pack_f2_to_h2(p6, p7);\n"
       << "        }\n"
       << "      }\n"
       << "      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);\n"
       << "      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 8);\n"
       << "      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);\n"
       << "      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 8);\n"
       << "      l_r0[tm] = l_r0[tm] * alpha0 + rsum0;\n"
       << "      l_r1[tm] = l_r1[tm] * alpha1 + rsum1;\n"
       << "      m_r0[tm] = m_new0; m_r1[tm] = m_new1;\n"
       << "    }\n"
       << "    }\n\n"
       << "    if (KV_MODE == 0) __syncthreads();\n\n"
       << "    if (warp_active) {\n";

    if (g.p_staging == 1) {
        os << "    #pragma unroll\n"
           << "    for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "      int pr0 = tm * 16 + out_r0, pr1 = tm * 16 + out_r1;\n"
           << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN_T; ++tn) {\n"
           << "        u32* row0 = reinterpret_cast<u32*>(smP[pr0]);\n"
           << "        u32* row1 = reinterpret_cast<u32*>(smP[pr1]);\n"
           << "        int c0h = (tn * 16 + out_c0) >> 1, c2h = (tn * 16 + out_c2) >> 1;\n"
           << "        row0[c0h] = h01[tm][tn]; row0[c2h] = h45[tm][tn];\n"
           << "        row1[c0h] = h23[tm][tn]; row1[c2h] = h67[tm][tn];\n"
           << "      }\n"
           << "    }\n"
           << "    __syncwarp(0xFFFFFFFFu);\n\n";
    }

    // ---- GEMM 2: O += P @ V via Volta HMMA.884 row.row (with optional fV double-buffering & pre-shfl!) ----
    os << "    int base_l = lane & 0x15, is_r1 = (lane >> 1) & 1;\n"
       << "    #pragma unroll\n"
       << "    for (int tn = 0; tn < WN_T; ++tn) {\n";

    if (g.p_staging == 0 && g.shfl_interleave == 1) {
        os << "      u32 fP_all[4][WM_T][2];\n"
           << "      #pragma unroll\n"
           << "      for (int k4 = 0; k4 < 4; ++k4) {\n"
           << "        int src0 = base_l | ((k4 >> 1) << 3), src1 = src0 | 2;\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          u32 vr0 = ((k4 & 1) == 0) ? h01[tm][tn] : h45[tm][tn];\n"
           << "          u32 vr1 = ((k4 & 1) == 0) ? h23[tm][tn] : h67[tm][tn];\n"
           << "          u32 a0 = __shfl_sync(0xFFFFFFFFu, vr0, src0), b0 = __shfl_sync(0xFFFFFFFFu, vr1, src0);\n"
           << "          u32 a1 = __shfl_sync(0xFFFFFFFFu, vr0, src1), b1 = __shfl_sync(0xFFFFFFFFu, vr1, src1);\n"
           << "          fP_all[k4][tm][0] = is_r1 ? b0 : a0; fP_all[k4][tm][1] = is_r1 ? b1 : a1;\n"
           << "        }\n"
           << "      }\n";
    }

    if (g.gemm2_dbuf) {
        os << "      u32 fV[2][D16][2];\n"
           << "      {\n"
           << "        int kv_row = tn * 16 + sub, vsw = kv_row & SWZ_MASK;\n"
           << "        #pragma unroll\n"
           << "        for (int dn = 0; dn < D16; ++dn) {\n"
           << "          uint2 vv = smV[cb][kv_row][(dn * 4 + v_n4) ^ vsw];\n"
           << "          fV[0][dn][0] = vv.x; fV[0][dn][1] = vv.y;\n"
           << "        }\n"
           << "      }\n"
           << "      #pragma unroll\n"
           << "      for (int k4 = 0; k4 < 4; ++k4) {\n"
           << "        int fc = k4 & 1, fn = fc ^ 1;\n"
           << "        if (k4 + 1 < 4) {\n"
           << "          int kv_row = tn * 16 + (k4 + 1) * 4 + sub, vsw = kv_row & SWZ_MASK;\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D16; ++dn) {\n"
           << "            uint2 vv = smV[cb][kv_row][(dn * 4 + v_n4) ^ vsw];\n"
           << "            fV[fn][dn][0] = vv.x; fV[fn][dn][1] = vv.y;\n"
           << "          }\n"
           << "        }\n";
    } else {
        os << "      #pragma unroll\n"
           << "      for (int k4 = 0; k4 < 4; ++k4) {\n"
           << "        int kv_row = tn * 16 + k4 * 4 + sub, vsw = kv_row & SWZ_MASK;\n"
           << "        u32 fV[D16][2];\n"
           << "        #pragma unroll\n"
           << "        for (int dn = 0; dn < D16; ++dn) {\n"
           << "          uint2 vv = smV[cb][kv_row][(dn * 4 + v_n4) ^ vsw];\n"
           << "          fV[dn][0] = vv.x; fV[dn][1] = vv.y;\n"
           << "        }\n";
    }

    const char *fp_expr = "fP[tm]";
    if (g.p_staging == 0 && g.shfl_interleave == 1) {
        fp_expr = "fP_all[k4][tm]";
    } else if (g.p_staging == 0) {
        os << "        u32 fP[WM_T][2];\n"
           << "        int src0 = base_l | ((k4 >> 1) << 3), src1 = src0 | 2;\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          u32 vr0 = ((k4 & 1) == 0) ? h01[tm][tn] : h45[tm][tn];\n"
           << "          u32 vr1 = ((k4 & 1) == 0) ? h23[tm][tn] : h67[tm][tn];\n"
           << "          u32 a0 = __shfl_sync(0xFFFFFFFFu, vr0, src0), b0 = __shfl_sync(0xFFFFFFFFu, vr1, src0);\n"
           << "          u32 a1 = __shfl_sync(0xFFFFFFFFu, vr0, src1), b1 = __shfl_sync(0xFFFFFFFFu, vr1, src1);\n"
           << "          fP[tm][0] = is_r1 ? b0 : a0; fP[tm][1] = is_r1 ? b1 : a1;\n"
           << "        }\n";
    } else {
        os << "        u32 fP[WM_T][2];\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          uint2 vp = smP[tm * 16 + ar][tn * 4 + k4];\n"
           << "          fP[tm][0] = vp.x; fP[tm][1] = vp.y;\n"
           << "        }\n";
    }

    const char *fv_expr = g.gemm2_dbuf ? "fV[fc][dn]" : "fV[dn]";
    if (g.mma_order == 1) {
        os << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          if ((tm & 1) == 0) {\n"
           << "            #pragma unroll\n"
           << "            for (int dn = 0; dn < D16; ++dn) mma_rr(o_acc[tm][dn], " << fp_expr << ", " << fv_expr << ");\n"
           << "          } else {\n"
           << "            #pragma unroll\n"
           << "            for (int dn = D16 - 1; dn >= 0; --dn) mma_rr(o_acc[tm][dn], " << fp_expr << ", " << fv_expr << ");\n"
           << "          }\n"
           << "        }\n";
    } else {
        os << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm)\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D16; ++dn)\n"
           << "            mma_rr(o_acc[tm][dn], " << fp_expr << ", " << fv_expr << ");\n";
    }
    os << "      }\n"
       << "    }\n"
       << "    }\n\n";

    if (kv_mode == 2) {
        os << "    if (k_st + 1 < n_kv) { load_kv_slab(smV[nb], Vh, (k_st + 1) * BC); __syncthreads(); }\n";
    } else if (kv_mode == 3) {
        os << "    if (k_st + 1 < n_kv) { pf_store(smV[nb], rV_pf); __syncthreads(); }\n";
    } else if (kv_mode == 4) {
        os << "    if (k_st + 1 < n_kv) { __syncthreads(); pf_store(smK[0], rK_pf); pf_store(smV[0], rV_pf); __syncthreads(); }\n";
    } else {
        os << "    __syncthreads();\n";
    }
    os << "  }\n\n"
       << "  #pragma unroll\n"
       << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "    int gr0 = q_tile + wid * (WM_T * 16) + tm * 16 + out_r0;\n"
       << "    int gr1 = q_tile + wid * (WM_T * 16) + tm * 16 + out_r1;\n"
       << "    float inv_l0 = (l_r0[tm] > 0.0f) ? (1.0f / l_r0[tm]) : 0.0f;\n"
       << "    float inv_l1 = (l_r1[tm] > 0.0f) ? (1.0f / l_r1[tm]) : 0.0f;\n"
       << "    #pragma unroll\n"
       << "    for (int dn = 0; dn < D16; ++dn) {\n"
       << "      int c0 = dn * 16 + out_c0, c2 = dn * 16 + out_c2;\n"
       << "      if (gr0 < N) {\n"
       << "        *reinterpret_cast<float2*>(Oh + (u64)gr0 * D + c0) = make_float2(o_acc[tm][dn][0]*inv_l0, o_acc[tm][dn][1]*inv_l0);\n"
       << "        *reinterpret_cast<float2*>(Oh + (u64)gr0 * D + c2) = make_float2(o_acc[tm][dn][4]*inv_l0, o_acc[tm][dn][5]*inv_l0);\n"
       << "      }\n"
       << "      if (gr1 < N) {\n"
       << "        *reinterpret_cast<float2*>(Oh + (u64)gr1 * D + c0) = make_float2(o_acc[tm][dn][2]*inv_l1, o_acc[tm][dn][3]*inv_l1);\n"
       << "        *reinterpret_cast<float2*>(Oh + (u64)gr1 * D + c2) = make_float2(o_acc[tm][dn][6]*inv_l1, o_acc[tm][dn][7]*inv_l1);\n"
       << "      }\n"
       << "    }\n"
       << "  }\n"
       << "}\n";

    return os.str();
}

} // namespace cubean
