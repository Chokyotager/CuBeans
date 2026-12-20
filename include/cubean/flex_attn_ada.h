#pragma once
// CuBean × Bean — Generalized Ampere/Ada (sm_80/sm_86/sm_89) Tensor-Core FlexAttention Emitter
//
// Generalized 23-coordinate native MMA FlashAttention / FlexAttention DSL:
//   - Dtypes: FP16 (`mma.m16n8k16.f32.f16.f16.f32`) AND BF16 (`mma.m16n8k16.f32.bf16.bf16.f32`)
//   - GQA / MQA: arbitrary Hq, Hkv (gqa_ratio = Hq / Hkv) with GQA-aligned L2 CTA scheduling
//   - Cross-Attention: arbitrary runtime (Nq, Nkv)
//   - Built-in FlexAttention score_mod + mask_mod + Automatic Block-Sparse KV Skipping:
//       * FLEX_FULL:           Dense bidirectional attention
//       * FLEX_CAUSAL:         Causal mask (kv <= q) with unbranched interior fast-path
//       * FLEX_SLIDING_WINDOW: Mistral/Qwen sliding-window causal (kv <= q && q - kv < W),
//                              automatic block-sparse [win_start_tile .. end_tile)
//       * FLEX_SOFTCAP_SW:     Gemma-2/Grok logit soft-cap (cap * tanh(s / cap)) + sliding-window
//                              causal, with evolvable PTX `tanh.approx.f32` / `tanhf` / `ex2` tanh
//                              and algebraic `cap * log2e` fusion!
//       * FLEX_ALIBI_CAUSAL:   ALiBi per-head linear relative bias + causal, with query-offset
//                              cancellation so bias depends only on kv!
//       * FLEX_SINK_SW:        StreamingLLM attention sinks + sliding window
//                              (kv <= q && (kv < S || q - kv < W)) with TWO-SEGMENT block-sparse
//                              KV loop skipping the dead middle with zero cp.async pipeline flush!
//       * FLEX_CUSTOM_BEAN:    Arbitrary `.bean`-compiled inline `bean_score_mod` / `bean_mask_mod`!

#include "arch_profile.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <sstream>
#include <string>
#include <algorithm>

namespace cubean {

__host__ __device__ __forceinline__ int ada_maxrreg_val(int idx) {
    switch (idx) {
        case 1: return 64;   case 2: return 80;   case 3: return 96;   case 4: return 112;
        case 5: return 128;  case 6: return 144;  case 7: return 160;  case 8: return 168;
        case 9: return 192;  case 10: return 224;
        default: return 0; // auto
    }
}

__host__ __device__ __forceinline__ int ada_warps_val(int idx) {
    switch (idx & 3) {
        case 0: return 2;
        case 1: return 4;
        case 2: return 6;
        default: return 8;
    }
}

enum FlexMode : int {
    FLEX_FULL           = 0,
    FLEX_CAUSAL         = 1,
    FLEX_SLIDING_WINDOW = 2,
    FLEX_SOFTCAP_SW     = 3,
    FLEX_ALIBI_CAUSAL   = 4,
    FLEX_SINK_SW        = 5,
    FLEX_CUSTOM_BEAN    = 6,
};

enum FlexDtype : int {
    FLEX_FP16 = 0,
    FLEX_BF16 = 1,
};

struct FlexWorkload {
    FlexMode  mode     = FLEX_CAUSAL;
    FlexDtype dtype    = FLEX_BF16;
    int       B        = 1;
    int       Hq       = 16;
    int       Hkv      = 4;
    int       Nq       = 4096;
    int       Nkv      = 4096;
    int       D        = 128;
    int       window   = 1024;  // <= 0 means infinite window (full causal)
    int       sinks    = 64;    // number of sink tokens (FLEX_SINK_SW)
    float     softcap  = 50.0f; // logit soft-cap value (FLEX_SOFTCAP_SW)

    // Optional inline CUDA device code for FLEX_CUSTOM_BEAN:
    //   Must define:
    //     __device__ __forceinline__ float bean_score_mod(float s_scaled, int b, int hq, int q, int kv);
    //     __device__ __forceinline__ bool  bean_mask_mod(int b, int hq, int q, int kv);
    std::string custom_device_code;
    bool        custom_is_causal = true;

    int BHq()  const { return B * Hq; }
    int BHkv() const { return B * Hkv; }
    int gqa_ratio() const { return (Hkv > 0 && Hq >= Hkv) ? (Hq / Hkv) : 1; }
    bool is_causal_like() const {
        if (mode == FLEX_FULL) return false;
        if (mode == FLEX_CUSTOM_BEAN) return custom_is_causal;
        return true;
    }
    bool uses_window() const {
        return (mode == FLEX_SLIDING_WINDOW || mode == FLEX_SOFTCAP_SW || mode == FLEX_SINK_SW) && (window > 0);
    }
    bool uses_tanh() const { return mode == FLEX_SOFTCAP_SW; }

    // Exact active (q, kv) pairs per query head for honest FLOPs accounting!
    double active_pairs_per_head() const {
        double tot = 0.0;
        for (int q = 0; q < Nq; ++q) {
            if (mode == FLEX_FULL || (mode == FLEX_CUSTOM_BEAN && !custom_is_causal)) {
                tot += (double)Nkv;
            } else if (mode == FLEX_CAUSAL || mode == FLEX_ALIBI_CAUSAL ||
                       (mode == FLEX_CUSTOM_BEAN && custom_is_causal) ||
                       ((mode == FLEX_SLIDING_WINDOW || mode == FLEX_SOFTCAP_SW) && window <= 0)) {
                int lim = (q + 1 < Nkv) ? (q + 1) : Nkv;
                tot += (double)lim;
            } else if (mode == FLEX_SLIDING_WINDOW || mode == FLEX_SOFTCAP_SW) {
                int hi = (q + 1 < Nkv) ? (q + 1) : Nkv;
                int lo = (q - window + 1 > 0) ? (q - window + 1) : 0;
                if (hi > lo) tot += (double)(hi - lo);
            } else if (mode == FLEX_SINK_SW) {
                int hi = (q + 1 < Nkv) ? (q + 1) : Nkv;
                int win_lo = (q - window + 1 > 0) ? (q - window + 1) : 0;
                int sink_hi = (sinks < hi) ? sinks : hi;
                if (win_lo <= sink_hi) {
                    tot += (double)hi;
                } else {
                    int win_cnt = (hi > win_lo) ? (hi - win_lo) : 0;
                    tot += (double)(sink_hi + win_cnt);
                }
            }
        }
        return tot;
    }

    double exact_flops() const {
        return 4.0 * (double)BHq() * active_pairs_per_head() * (double)D;
    }

    // Average active fraction relative to full Nq * Nkv (for Tier-0 analytical model)
    double active_fraction() const {
        double denom = (double)Nq * (double)Nkv;
        return (denom > 0.0) ? (active_pairs_per_head() / denom) : 1.0;
    }
};

inline const char *flex_mode_name(FlexMode m) {
    switch (m) {
        case FLEX_FULL:           return "full";
        case FLEX_CAUSAL:         return "causal";
        case FLEX_SLIDING_WINDOW: return "sw";
        case FLEX_SOFTCAP_SW:     return "softcap_sw";
        case FLEX_ALIBI_CAUSAL:   return "alibi";
        case FLEX_SINK_SW:        return "sink_sw";
        case FLEX_CUSTOM_BEAN:    return "custom_bean";
        default:                  return "unknown";
    }
}

inline FlexMode parse_flex_mode(const std::string &s) {
    if (s == "full")       return FLEX_FULL;
    if (s == "causal")     return FLEX_CAUSAL;
    if (s == "sw" || s == "sliding_window") return FLEX_SLIDING_WINDOW;
    if (s == "softcap_sw" || s == "softcap" || s == "gemma2") return FLEX_SOFTCAP_SW;
    if (s == "alibi" || s == "alibi_causal") return FLEX_ALIBI_CAUSAL;
    if (s == "sink_sw" || s == "sinks" || s == "streaming") return FLEX_SINK_SW;
    if (s == "custom_bean" || s == "custom") return FLEX_CUSTOM_BEAN;
    return FLEX_CAUSAL;
}

inline const char *flex_dtype_name(FlexDtype d) {
    return (d == FLEX_BF16) ? "bf16" : "fp16";
}

// ============================================================================
// 23-Coordinate Generalized FlexAttention Ada/Ampere Genome
// ============================================================================
struct FlexAdaGenome {
    uint8_t warps_idx;     // 0:  {0:2, 1:4, 2:6, 3:8} warps per CTA
    uint8_t wm_t_idx;      // 1:  {0:1, 1:2} 16-row Q tiles per warp -> Br = warps * wm_t * 16
    uint8_t bc_idx;        // 2:  {0:16, 1:32, 2:64, 3:128} KV tile size Bc
    uint8_t q_in_reg;      // 3:  {0:SMEM_Q, 1:REG_Q}
    uint8_t kv_stage_mode; // 4:  {0:1buf, 1:simKV, 2:inter3, 3:dbuf4, 4:deep4}
    uint8_t swz_B;         // 5:  {0..3} XOR swizzle bits on uint4 SMEM slabs
    uint8_t cp_cache;      // 6:  {0:cp.async.cg (L2), 1:cp.async.ca (L1+L2)}
    uint8_t exp_mode;      // 7:  {0:ptx_ex2_ftz, 1:exp2f, 2:expf}
    uint8_t scale_mode;    // 8:  {0:fma_unscaled_Q, 1:prescaled_Q}
    uint8_t mma_order;     // 9:  {0:stream_tn_out, 1:snake_stream, 2:bulk_prefetch}
    uint8_t causal_fast;   // 10: {0:uniform_mask, 1:unbranched_interior}
    uint8_t cta_sched;     // 11: {0:lin, 1:revC, 2:bhS2, 3:bhS4, 4:rbhS4, 5:rbhS2, 6:gqaG, 7:revGqaG}
    uint8_t lazy_rescale;  // 12: {0:always, 1:warp_any, 2:per_row}
    uint8_t gemm1_dbuf;    // 13: {0:single_slot_kv, 1:double_slot_kv}
    uint8_t gemm2_dbuf;    // 14: {0:single_slot_vv, 1:double_slot_vv}
    uint8_t p_pack_sched;  // 15: {0:pack_all_before_g2, 1:pack_on_fly_in_g2}
    uint8_t ldm_k_width;   // 16: {0:ldm_x4_paired, 1:ldm_x2_single}
    uint8_t epilogue_mode; // 17: {0:direct_f16x2, 1:smem_stg128}
    uint8_t max_ctas_hint; // 18: {0:1, 1:2, 2:3} __launch_bounds__ minBlocks (when maxrreg=0)
    uint8_t maxrreg_idx;   // 19: {0:auto, 1:64, 2:80, 3:96, 4:112, 5:128, 6:144, 7:160, 8:168, 9:192, 10:224}
    uint8_t unroll_g1;     // 20: {0:full, 1:u4, 2:u2, 3:u1}
    uint8_t unroll_g2;     // 21: {0:u1, 1:u2, 2:u4} outer KV loop unroll
    uint8_t tanh_mode;     // 22: {0:ptx_tanh_approx, 1:tanhf, 2:fast_ex2_tanh} (active for FLEX_SOFTCAP_SW)

    __host__ __device__ int num_warps() const { return ada_warps_val(warps_idx); }
    __host__ __device__ int wm_t()      const { return (wm_t_idx & 1) + 1; }
    __host__ __device__ int Bc()        const { return 16 << (bc_idx & 3); }
    __host__ __device__ int Br()        const { return num_warps() * wm_t() * 16; }
    __host__ __device__ int threads()   const { return num_warps() * 32; }
    __host__ __device__ int wn8()       const { return Bc() / 8; }
    __host__ __device__ int wn16()      const { return Bc() / 16; }
    __host__ __device__ int min_ctas()  const { return (max_ctas_hint % 3) + 1; }
    __host__ __device__ int max_regs()  const { return ada_maxrreg_val(maxrreg_idx % 11); }

    __host__ __device__ int kv_slabs() const {
        int kv = kv_stage_mode % 5;
        if (kv == 0) return 1;
        if (kv == 1) return 2;
        if (kv == 2) return 3;
        return 4;
    }

    __host__ __device__ int smem_bytes(int D) const {
        int br = Br(), bc = Bc();
        int q_bytes  = (q_in_reg == 0) ? (br * D * 2) : 0;
        int kv_bytes = kv_slabs() * bc * D * 2;
        int main_bytes = q_bytes + kv_bytes;
        int epi_bytes = (epilogue_mode & 1) ? (br * D * 2) : 0;
        return (main_bytes > epi_bytes) ? main_bytes : epi_bytes;
    }

    __host__ __device__ int est_regs(int D) const {
        int d16 = D / 16;
        int d8  = D / 8;
        int wt  = wm_t();
        int q_regs  = q_in_reg ? (wt * d16 * 4) : (wt * 4);
        int o_regs  = wt * d8 * 4;
        int s_regs  = wt * wn8() * 4;
        int frag_regs = ((gemm1_dbuf & 1) ? 8 : 4) + ((gemm2_dbuf & 1) ? 8 : 4);
        return q_regs + o_regs + s_regs + frag_regs + 24;
    }
};

inline std::string flex_ada_summary(const FlexAdaGenome &g, int D) {
    char buf[360];
    const char *kvm[5]  = {"1buf", "simKV", "inter3", "dbuf4", "deep4"};
    const char *expm[3] = {"ptxEx2", "exp2f", "expf"};
    const char *ordm[3] = {"stm", "snk", "blk"};
    const char *csch[8] = {"lin", "revC", "bhS2", "bhS4", "rbhS4", "rbhS2", "gqaG", "rgqaG"};
    const char *urm[4]  = {"uF", "u4", "u2", "u1"};
    const char *u2m[3]  = {"u1", "u2", "u4"};
    const char *thm[3]  = {"ptxTh", "tanhf", "ex2Th"};
    std::snprintf(buf, sizeof(buf),
        "Br=%d Bc=%d w=%d(wm=%d) Q=%s KV=%s swz=%d cp=%s exp=%s th=%s sc=%s ord=%s cf=%d csch=%s lz=%d db=%d%d pp=%d ldm=%d epi=%d ur=%s/%s lb=%d mr=%d smem=%dB",
        g.Br(), g.Bc(), g.num_warps(), g.wm_t(),
        g.q_in_reg ? "REG" : "SMEM",
        kvm[g.kv_stage_mode % 5],
        (int)(g.swz_B & 3),
        (g.cp_cache & 1) ? "ca" : "cg",
        expm[g.exp_mode % 3],
        thm[g.tanh_mode % 3],
        (g.scale_mode & 1) ? "preQ" : "fmaS",
        ordm[g.mma_order % 3],
        (int)(g.causal_fast & 1),
        csch[g.cta_sched & 7],
        (int)(g.lazy_rescale % 3),
        (int)(g.gemm1_dbuf & 1), (int)(g.gemm2_dbuf & 1),
        (int)(g.p_pack_sched & 1),
        (g.ldm_k_width & 1) ? 2 : 4,
        (int)(g.epilogue_mode & 1),
        urm[g.unroll_g1 & 3], u2m[g.unroll_g2 % 3],
        g.min_ctas(), g.max_regs(), g.smem_bytes(D));
    return std::string(buf);
}

// ============================================================================
// Single-Source-of-Truth Generalized FlexAttention Ada/Ampere MMA Emitter
//
// Kernel ABI (100% uniform across all FlexModes, FP16/BF16, GQA, Cross-Attn):
//   void kernel(const u16* Q, const u16* K, const u16* V, u16* O,
//               int B, int Hq, int Hkv, int Nq, int Nkv,
//               float scale, int window, int sinks, float softcap)
// ============================================================================
inline std::string emit_flex_attn_ada_kernel(
    const FlexAdaGenome &g,
    const FlexWorkload &wl,
    const std::string &kernel_name,
    int max_smem_per_sm = 102400,
    int max_threads_per_sm = 1536
) {
    int D     = wl.D;
    int warps = g.num_warps();
    int thr   = warps * 32;
    int wt    = g.wm_t();
    int br    = g.Br();
    int bc    = g.Bc();
    int wn8   = bc / 8;
    int wn16  = bc / 16;
    int d8    = D / 8;
    int d16   = D / 16;
    int swz_bits = std::min<int>(g.swz_B & 3, 3);
    int swz_mask = (swz_bits > 0) ? ((1 << swz_bits) - 1) : 0;
    int kv_mode  = g.kv_stage_mode % 5;
    int exp_mode = g.exp_mode % 3;
    int use_log2 = (exp_mode <= 1) ? 1 : 0;
    int th_mode  = g.tanh_mode % 3;
    int cp_ca    = g.cp_cache & 1;
    int ord      = g.mma_order % 3;
    int lz_mode  = g.lazy_rescale % 3;
    int p_on_fly = g.p_pack_sched & 1;
    int ldm_x2   = g.ldm_k_width & 1;
    int epi_smem = g.epilogue_mode & 1;
    bool is_bf16 = (wl.dtype == FLEX_BF16);
    int mode     = (int)wl.mode;

    // Prescaling Q in-place is exact for linear score modes in FP16; disabled for
    // nonlinear/biased score_mods (softcap, alibi, custom) and for BF16 (7-bit mantissa).
    bool allow_prescale = (!is_bf16) &&
                          (wl.mode == FLEX_FULL || wl.mode == FLEX_CAUSAL ||
                           wl.mode == FLEX_SLIDING_WINDOW || wl.mode == FLEX_SINK_SW);
    int sc_mode = allow_prescale ? (g.scale_mode & 1) : 0;

    int min_ctas = g.min_ctas();
    int smem_req = g.smem_bytes(D);
    if (smem_req * min_ctas > max_smem_per_sm) min_ctas = 1;
    if (thr * min_ctas > max_threads_per_sm) min_ctas = 1;

    int ur1 = (g.q_in_reg == 1) ? 0 : (g.unroll_g1 & 3);
    if (g.gemm1_dbuf && ur1 == 3) ur1 = 2;
    const char *g1_unroll = (ur1 == 0) ? "#pragma unroll"
                          : ((ur1 == 1) ? "#pragma unroll 4"
                          : ((ur1 == 2) ? "#pragma unroll 2" : "#pragma unroll 1"));
    int ur2 = g.unroll_g2 % 3;
    const char *kv_unroll = (ur2 == 0) ? "#pragma unroll 1"
                          : ((ur2 == 1) ? "#pragma unroll 2" : "#pragma unroll 4");

    int cp_elems = bc * d8;
    int cp_iters = (cp_elems + thr - 1) / thr;

    std::ostringstream os;
    os << "// Auto-generated by CuBean x Bean Generalized Ada/Ampere Tensor-Core FlexAttention Emitter\n"
       << "// Mode: " << flex_mode_name(wl.mode) << " | Dtype: " << flex_dtype_name(wl.dtype)
       << " | D=" << D << "\n"
       << "typedef unsigned int       u32;\n"
       << "typedef unsigned short     u16;\n"
       << "typedef unsigned long long u64;\n\n"
       << "__device__ __forceinline__ u32 smem_u32_ptr(const void* p) {\n"
       << "  u32 addr;\n"
       << "  asm volatile(\"{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\" : \"=r\"(addr) : \"l\"(p));\n"
       << "  return addr;\n"
       << "}\n\n"
       << "__device__ __forceinline__ void cp_async_16_u32(u32 dst, const void* gmem_src) {\n"
       << (cp_ca
           ? "  asm volatile(\"cp.async.ca.shared.global [%0], [%1], 16;\\n\" :: \"r\"(dst), \"l\"(gmem_src));\n"
           : "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" :: \"r\"(dst), \"l\"(gmem_src));\n")
       << "}\n\n"
       << "__device__ __forceinline__ void cp_async_16_pred_u32(u32 dst, const void* gmem_src, bool pred) {\n"
       << "  int src_bytes = pred ? 16 : 0;\n"
       << (cp_ca
           ? "  asm volatile(\"cp.async.ca.shared.global [%0], [%1], 16, %2;\\n\" :: \"r\"(dst), \"l\"(gmem_src), \"r\"(src_bytes));\n"
           : "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\\n\" :: \"r\"(dst), \"l\"(gmem_src), \"r\"(src_bytes));\n")
       << "}\n\n"
       << "__device__ __forceinline__ void cp_async_commit() { asm volatile(\"cp.async.commit_group;\\n\"); }\n"
       << "template <int N> __device__ __forceinline__ void cp_async_wait() {\n"
       << "  asm volatile(\"cp.async.wait_group %0;\\n\" :: \"n\"(N));\n"
       << "}\n\n"
       << "__device__ __forceinline__ void ldmatrix_x4_u32(u32 d[4], u32 addr) {\n"
       << "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\\n\"\n"
       << "               : \"=r\"(d[0]), \"=r\"(d[1]), \"=r\"(d[2]), \"=r\"(d[3]) : \"r\"(addr));\n"
       << "}\n\n"
       << "__device__ __forceinline__ void ldmatrix_x2_u32(u32 d[2], u32 addr) {\n"
       << "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\\n\"\n"
       << "               : \"=r\"(d[0]), \"=r\"(d[1]) : \"r\"(addr));\n"
       << "}\n\n"
       << "__device__ __forceinline__ void ldmatrix_x4_trans_u32(u32 d[4], u32 addr) {\n"
       << "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\\n\"\n"
       << "               : \"=r\"(d[0]), \"=r\"(d[1]), \"=r\"(d[2]), \"=r\"(d[3]) : \"r\"(addr));\n"
       << "}\n\n";

    // Dtype-specific native Tensor-Core MMA & 2-way pack/scale intrinsics
    if (is_bf16) {
        os << "__device__ __forceinline__ void mma_m16n8k16_f32(float d[4], const u32 a[4], u32 b0, u32 b1) {\n"
           << "  asm volatile(\n"
           << "    \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
           << "    \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\\n\"\n"
           << "    : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3])\n"
           << "    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1)\n"
           << "  );\n"
           << "}\n\n"
           << "__device__ __forceinline__ u32 pack_f2_to_16x2(float lo, float hi) {\n"
           << "  u32 out;\n"
           << "  asm(\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(out) : \"f\"(hi), \"f\"(lo));\n"
           << "  return out;\n"
           << "}\n\n"
           << "__device__ __forceinline__ u32 scale_16x2_u32(u32 x2, float s) {\n"
           << "  float a = __uint_as_float((x2 & 0xFFFFu) << 16);\n"
           << "  float b = __uint_as_float(x2 & 0xFFFF0000u);\n"
           << "  return pack_f2_to_16x2(a * s, b * s);\n"
           << "}\n\n";
    } else {
        os << "__device__ __forceinline__ void mma_m16n8k16_f32(float d[4], const u32 a[4], u32 b0, u32 b1) {\n"
           << "  asm volatile(\n"
           << "    \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
           << "    \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\\n\"\n"
           << "    : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3])\n"
           << "    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1)\n"
           << "  );\n"
           << "}\n\n"
           << "__device__ __forceinline__ u32 pack_f2_to_16x2(float lo, float hi) {\n"
           << "  u32 out;\n"
           << "  asm(\"cvt.rn.f16x2.f32 %0, %1, %2;\" : \"=r\"(out) : \"f\"(hi), \"f\"(lo));\n"
           << "  return out;\n"
           << "}\n\n"
           << "__device__ __forceinline__ u32 scale_16x2_u32(u32 x2, float s) {\n"
           << "  float a, b;\n"
           << "  u16 lo = (u16)(x2 & 0xFFFFu), hi = (u16)(x2 >> 16);\n"
           << "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(a) : \"h\"(lo));\n"
           << "  asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(b) : \"h\"(hi));\n"
           << "  return pack_f2_to_16x2(a * s, b * s);\n"
           << "}\n\n";
    }

    os << "__device__ __forceinline__ float fast_ex2_ptx(float x) {\n"
       << "  float y;\n"
       << "  asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x));\n"
       << "  return y;\n"
       << "}\n\n"
       << "__device__ __forceinline__ float fast_tanh_ptx(float x) {\n"
       << "  float y;\n"
       << "  asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x));\n"
       << "  return y;\n"
       << "}\n\n"
       << "__device__ __forceinline__ float fast_tanh_ex2(float x) {\n"
       << "  float ax = fabsf(x);\n"
       << "  float e = fast_ex2_ptx(-2.8853900817779268f * ax);\n"
       << "  float r = (1.0f - e) / (1.0f + e);\n"
       << "  return (x < 0.0f) ? -r : r;\n"
       << "}\n\n"
       << "__device__ __forceinline__ float compute_alibi_slope(int hq, int Hq) {\n"
       << "  int p2 = 1;\n"
       << "  while ((p2 << 1) <= Hq) p2 <<= 1;\n"
       << "  if (hq < p2) {\n"
       << "    return exp2f(-8.0f * (float)(hq + 1) / (float)p2);\n"
       << "  } else {\n"
       << "    return exp2f(-4.0f * (float)(2 * (hq - p2) + 1) / (float)p2);\n"
       << "  }\n"
       << "}\n\n";

    if (wl.mode == FLEX_CUSTOM_BEAN) {
        if (!wl.custom_device_code.empty()) {
            os << "// Custom .bean-compiled score_mod / mask_mod:\n"
               << wl.custom_device_code << "\n\n";
        } else {
            os << "__device__ __forceinline__ float bean_score_mod(float s_scaled, int b, int hq, int q, int kv) { return s_scaled; }\n"
               << "__device__ __forceinline__ bool bean_mask_mod(int b, int hq, int q, int kv) { return kv <= q; }\n\n";
        }
    }

    os << "extern \"C\" __global__ void "
       << (g.max_regs() > 0 ? std::string("")
                            : ("__launch_bounds__(" + std::to_string(thr) + ", " + std::to_string(min_ctas) + ")"))
       << "\n"
       << kernel_name << "(\n"
       << "    const u16* __restrict__ Q,\n"
       << "    const u16* __restrict__ K,\n"
       << "    const u16* __restrict__ V,\n"
       << "    u16*       __restrict__ O,\n"
       << "    int B, int Hq, int Hkv, int Nq, int Nkv,\n"
       << "    float scale, int window, int sinks, float softcap)\n"
       << "{\n"
       << "  constexpr int BR = " << br << ", BC = " << bc << ", D = " << D << ";\n"
       << "  constexpr int D8 = " << d8 << ", D16 = " << d16 << ";\n"
       << "  constexpr int WN8 = " << wn8 << ", WN16 = " << wn16 << ";\n"
       << "  constexpr int WM_T = " << wt << ", THR = " << thr << ";\n"
       << "  constexpr int SWZ_MASK = " << swz_mask << ";\n"
       << "  constexpr int FLEX_MODE = " << mode << ";\n"
       << "  constexpr int IS_CAUSAL = " << (wl.is_causal_like() ? 1 : 0) << ";\n"
       << "  constexpr int KV_MODE = " << kv_mode << ";\n"
       << "  constexpr int EXP_MODE = " << exp_mode << ";\n"
       << "  constexpr int TANH_MODE = " << th_mode << ";\n"
       << "  constexpr int USE_LOG2 = " << use_log2 << ";\n"
       << "  constexpr int PRESCALE_Q = " << sc_mode << ";\n"
       << "  constexpr int CAUSAL_FAST = " << (int)(g.causal_fast & 1) << ";\n"
       << "  constexpr int CTA_SCHED = " << (int)(g.cta_sched & 7) << ";\n"
       << "  constexpr int LAZY_RESCALE = " << lz_mode << ";\n"
       << "  constexpr int SLAB_BYTES = BC * D8 * 16;\n"
       << "  constexpr int ROW_BYTES  = D8 * 16;\n"
       << "  constexpr int CP_ELEMS   = " << cp_elems << ", CP_ITERS = " << cp_iters << ";\n"
       << "  constexpr float LOG2E = 1.4426950408889634f;\n"
       << "  (void)window; (void)sinks; (void)softcap;\n\n"
       << "  // Evolvable GQA-aware 2D CTA scheduling\n"
       << "  int BHq = B * Hq;\n"
       << "  int gqa_ratio = (Hkv > 0 && Hq >= Hkv) ? (Hq / Hkv) : 1;\n"
       << "  int q_grid = (int)gridDim.x, bh_grid = (int)gridDim.y;\n"
       << "  int q_blk = (int)blockIdx.x, bh_q = (int)blockIdx.y;\n"
       << "  if (CTA_SCHED == 1) {\n"
       << "    if (IS_CAUSAL) q_blk = q_grid - 1 - q_blk;\n"
       << "  } else if (CTA_SCHED >= 2) {\n"
       << "    int G = (CTA_SCHED == 2 || CTA_SCHED == 5) ? 2\n"
       << "          : ((CTA_SCHED == 3 || CTA_SCHED == 4) ? 4\n"
       << "          : ((gqa_ratio > 1) ? gqa_ratio : 8));\n"
       << "    int lin = bh_q * q_grid + q_blk;\n"
       << "    int gsz = q_grid * G;\n"
       << "    int gid = lin / gsz;\n"
       << "    int bh0 = gid * G;\n"
       << "    int gw  = (bh_grid - bh0 < G) ? (bh_grid - bh0) : G;\n"
       << "    int in  = lin - gid * gsz;\n"
       << "    q_blk = in / gw;\n"
       << "    bh_q  = bh0 + (in % gw);\n"
       << "    if ((CTA_SCHED == 4 || CTA_SCHED == 5 || CTA_SCHED == 7) && IS_CAUSAL) q_blk = q_grid - 1 - q_blk;\n"
       << "  }\n"
       << "  int q_tile = q_blk * BR;\n"
       << "  if (bh_q >= BHq || q_tile >= Nq) return;\n\n"
       << "  int b_idx  = bh_q / Hq;\n"
       << "  int hq_idx = bh_q - b_idx * Hq;\n"
       << "  int bh_kv  = bh_q / gqa_ratio;\n"
       << "  (void)b_idx; (void)hq_idx;\n"
       << "  const u16* Qh = Q + (u64)bh_q  * Nq  * D;\n"
       << "  const u16* Kh = K + (u64)bh_kv * Nkv * D;\n"
       << "  const u16* Vh = V + (u64)bh_kv * Nkv * D;\n"
       << "  u16*       Oh = O + (u64)bh_q  * Nq  * D;\n\n"
       << "  int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;\n"
       << "  int grp = lane >> 2, sub = lane & 3;\n\n"
       << "  extern __shared__ char smem_raw[];\n"
       << "  u32 sm_base = smem_u32_ptr(smem_raw);\n"
       << "  u32 sm_off = 0;\n";

    if (g.q_in_reg == 0) {
        os << "  u32 smQ_u32 = sm_base + sm_off; sm_off += (u32)(BR * ROW_BYTES);\n";
    }
    if (kv_mode == 0) {
        os << "  u32 smK_u32 = sm_base + sm_off;\n"
           << "  u32 smV_u32 = smK_u32; sm_off += (u32)SLAB_BYTES;\n";
    } else if (kv_mode == 1) {
        os << "  u32 smK_u32 = sm_base + sm_off; sm_off += (u32)SLAB_BYTES;\n"
           << "  u32 smV_u32 = sm_base + sm_off; sm_off += (u32)SLAB_BYTES;\n";
    } else if (kv_mode == 2) {
        os << "  u32 smK_u32 = sm_base + sm_off; sm_off += (u32)(2 * SLAB_BYTES);\n"
           << "  u32 smV_u32 = sm_base + sm_off; sm_off += (u32)SLAB_BYTES;\n";
    } else {
        os << "  u32 smK_u32 = sm_base + sm_off; sm_off += (u32)(2 * SLAB_BYTES);\n"
           << "  u32 smV_u32 = sm_base + sm_off; sm_off += (u32)(2 * SLAB_BYTES);\n";
    }

    os << "\n  const float s_mult = USE_LOG2 ? (scale * LOG2E) : scale;\n";
    if (wl.mode == FLEX_SOFTCAP_SW) {
        os << "  const float inv_cap_scale = scale / softcap;\n"
           << "  const float cap_mult = USE_LOG2 ? (softcap * LOG2E) : softcap;\n";
    } else if (wl.mode == FLEX_ALIBI_CAUSAL) {
        os << "  const float alibi_slope = compute_alibi_slope(hq_idx, Hq);\n"
           << "  const float alibi_slope_s = USE_LOG2 ? (alibi_slope * LOG2E) : alibi_slope;\n";
    }

    // ---- Load Q (REG or SMEM) ----
    if (g.q_in_reg == 1) {
        os << "  u32 fQ[WM_T][D16][4];\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "    int qr0 = q_tile + wid * (WM_T * 16) + tm * 16 + grp;\n"
           << "    int qr1 = qr0 + 8;\n"
           << "    const u32* qrow0 = reinterpret_cast<const u32*>(Qh + (u64)qr0 * D);\n"
           << "    const u32* qrow1 = reinterpret_cast<const u32*>(Qh + (u64)qr1 * D);\n"
           << "    #pragma unroll\n"
           << "    for (int d16 = 0; d16 < D16; ++d16) {\n"
           << "      int c0 = d16 * 8 + sub, c1 = c0 + 4;\n"
           << "      u32 v0 = (qr0 < Nq) ? qrow0[c0] : 0u;\n"
           << "      u32 v1 = (qr1 < Nq) ? qrow1[c0] : 0u;\n"
           << "      u32 v2 = (qr0 < Nq) ? qrow0[c1] : 0u;\n"
           << "      u32 v3 = (qr1 < Nq) ? qrow1[c1] : 0u;\n"
           << "      if (PRESCALE_Q) {\n"
           << "        v0 = scale_16x2_u32(v0, s_mult); v1 = scale_16x2_u32(v1, s_mult);\n"
           << "        v2 = scale_16x2_u32(v2, s_mult); v3 = scale_16x2_u32(v3, s_mult);\n"
           << "      }\n"
           << "      fQ[tm][d16][0] = v0; fQ[tm][d16][1] = v1; fQ[tm][d16][2] = v2; fQ[tm][d16][3] = v3;\n"
           << "    }\n"
           << "  }\n";
    } else {
        if (sc_mode == 0) {
            os << "  for (int idx = tid; idx < BR * D8; idx += THR) {\n"
               << "    int r = idx / D8, d8 = idx & (D8 - 1);\n"
               << "    u32 dst = smQ_u32 + (u32)(r * ROW_BYTES + ((d8 ^ (r & SWZ_MASK)) << 4));\n"
               << "    cp_async_16_pred_u32(dst, Qh + (u64)(q_tile + r) * D + d8 * 8, (q_tile + r) < Nq);\n"
               << "  }\n"
               << "  cp_async_commit(); cp_async_wait<0>(); __syncthreads();\n";
        } else {
            os << "  auto smQ = reinterpret_cast<uint4 (*)[D8]>(smem_raw);\n"
               << "  for (int idx = tid; idx < BR * D8; idx += THR) {\n"
               << "    int r = idx / D8, d8 = idx & (D8 - 1);\n"
               << "    uint4 v = make_uint4(0u, 0u, 0u, 0u);\n"
               << "    if (q_tile + r < Nq) {\n"
               << "      v = *reinterpret_cast<const uint4*>(Qh + (u64)(q_tile + r) * D + d8 * 8);\n"
               << "      v.x = scale_16x2_u32(v.x, s_mult); v.y = scale_16x2_u32(v.y, s_mult);\n"
               << "      v.z = scale_16x2_u32(v.z, s_mult); v.w = scale_16x2_u32(v.w, s_mult);\n"
               << "    }\n"
               << "    smQ[r][d8 ^ (r & SWZ_MASK)] = v;\n"
               << "  }\n"
               << "  __syncthreads();\n";
        }
    }

    // ---- Precompute loop-invariant lane offsets for ldmatrix ----
    os << "\n  const int ldm_sw = lane & SWZ_MASK;\n"
       << "  const int k_row_lane_b = (((lane >> 4) & 1) * 8 + (lane & 7)) * ROW_BYTES;\n"
       << "  const int k_row_x2_b   = (lane & 7) * ROW_BYTES;\n"
       << "  const int k_col_bit    = (lane >> 3) & 1;\n"
       << "  const int v_row_lane_b = (lane & 15) * ROW_BYTES;\n"
       << "  const int v_col_bit    = (lane >> 4) & 1;\n";
    if (g.q_in_reg == 0) {
        os << "  const int q_row_base_b = (wid * (WM_T * 16) + (lane & 15)) * ROW_BYTES;\n"
           << "  const int q_col_bit    = (lane >> 4) & 1;\n";
    }

    // ---- Initialize O accumulators & online-softmax running state ----
    os << "\n  float o_acc[WM_T][D8][4];\n"
       << "  float m_r0[WM_T], m_r1[WM_T], l_r0[WM_T], l_r1[WM_T];\n"
       << "  #pragma unroll\n"
       << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "    m_r0[tm] = -1e30f; m_r1[tm] = -1e30f;\n"
       << "    l_r0[tm] = 0.0f;   l_r1[tm] = 0.0f;\n"
       << "    #pragma unroll\n"
       << "    for (int dn = 0; dn < D8; ++dn)\n"
       << "      #pragma unroll\n"
       << "      for (int e = 0; e < 4; ++e) o_acc[tm][dn][e] = 0.0f;\n"
       << "  }\n\n";

    // ---- Unrolled, interior-unpredicated 16B cp.async KV slab loader ----
    os << "  auto cp_load_kv = [&](u32 dst_base, const u16* src, int k0) {\n"
       << "    const u16* sbase = src + (u64)k0 * D;\n"
       << "    if (k0 + BC <= Nkv) {\n"
       << "      #pragma unroll\n"
       << "      for (int i = 0; i < CP_ITERS; ++i) {\n"
       << "        int idx = tid + i * THR;\n"
       << "        if (idx < CP_ELEMS) {\n"
       << "          int r = idx / D8, d8 = idx & (D8 - 1);\n"
       << "          u32 dst = dst_base + (u32)(r * ROW_BYTES + ((d8 ^ (r & SWZ_MASK)) << 4));\n"
       << "          cp_async_16_u32(dst, sbase + (u64)r * D + d8 * 8);\n"
       << "        }\n"
       << "      }\n"
       << "    } else {\n"
       << "      #pragma unroll\n"
       << "      for (int i = 0; i < CP_ITERS; ++i) {\n"
       << "        int idx = tid + i * THR;\n"
       << "        if (idx < CP_ELEMS) {\n"
       << "          int r = idx / D8, d8 = idx & (D8 - 1);\n"
       << "          u32 dst = dst_base + (u32)(r * ROW_BYTES + ((d8 ^ (r & SWZ_MASK)) << 4));\n"
       << "          cp_async_16_pred_u32(dst, sbase + (u64)r * D + d8 * 8, (k0 + r) < Nkv);\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << "  };\n\n";

    // ---- Automatic Block-Sparse KV Tile Range Computation (1 or 2 Segments!) ----
    os << "  int max_k = IS_CAUSAL ? ((q_tile + BR < Nkv) ? (q_tile + BR) : Nkv) : Nkv;\n"
       << "  int end_tile = (max_k + BC - 1) / BC;\n"
       << "  int seg0_start = 0, seg0_len = end_tile, seg1_start = end_tile, n_kv = end_tile;\n";

    if (wl.mode == FLEX_SLIDING_WINDOW || wl.mode == FLEX_SOFTCAP_SW) {
        os << "  if (window > 0) {\n"
           << "    int win_lo = q_tile - window + 1;\n"
           << "    if (win_lo < 0) win_lo = 0;\n"
           << "    seg0_start = win_lo / BC;\n"
           << "    seg0_len   = (end_tile > seg0_start) ? (end_tile - seg0_start) : 0;\n"
           << "    n_kv       = seg0_len;\n"
           << "  }\n";
    } else if (wl.mode == FLEX_SINK_SW) {
        os << "  if (window > 0) {\n"
           << "    int win_lo = q_tile - window + 1;\n"
           << "    if (win_lo < 0) win_lo = 0;\n"
           << "    int win_start_tile = win_lo / BC;\n"
           << "    int sink_tok = (sinks < max_k) ? sinks : max_k;\n"
           << "    int sink_end_tile = (sink_tok + BC - 1) / BC;\n"
           << "    if (win_start_tile > sink_end_tile) {\n"
           << "      seg0_start = 0;\n"
           << "      seg0_len   = sink_end_tile;\n"
           << "      seg1_start = win_start_tile;\n"
           << "      n_kv       = seg0_len + ((end_tile > seg1_start) ? (end_tile - seg1_start) : 0);\n"
           << "    }\n"
           << "  }\n";
    }

    os << "  auto kv_k0_of = [&](int st) -> int {\n"
       << "    int tile = (st < seg0_len) ? (seg0_start + st) : (seg1_start + (st - seg0_len));\n"
       << "    return tile * BC;\n"
       << "  };\n"
       << "  int warp_q0 = q_tile + wid * (WM_T * 16);\n"
       << "  int warp_q1 = warp_q0 + WM_T * 16;\n\n";

    // ---- Pipeline Prologue (uses kv_k0_of(0)!) ----
    if (kv_mode == 2) {
        os << "  if (n_kv > 0) {\n"
           << "    cp_load_kv(smK_u32, Kh, kv_k0_of(0)); cp_async_commit();\n"
           << "    cp_async_wait<0>(); __syncthreads();\n"
           << "  }\n";
    } else if (kv_mode == 3) {
        os << "  if (n_kv > 0) {\n"
           << "    int k0_init = kv_k0_of(0);\n"
           << "    cp_load_kv(smK_u32, Kh, k0_init); cp_load_kv(smV_u32, Vh, k0_init); cp_async_commit();\n"
           << "    cp_async_wait<0>(); __syncthreads();\n"
           << "  }\n";
    } else if (kv_mode == 4) {
        os << "  if (n_kv > 0) {\n"
           << "    int k0_init = kv_k0_of(0);\n"
           << "    cp_load_kv(smK_u32, Kh, k0_init); cp_async_commit();\n"
           << "    cp_load_kv(smV_u32, Vh, k0_init); cp_async_commit();\n"
           << "    cp_async_wait<1>(); __syncthreads();\n"
           << "  }\n";
    }

    // ---- Main Block-Sparse KV Loop ----
    os << "\n  " << kv_unroll << "\n"
       << "  for (int k_st = 0; k_st < n_kv; ++k_st) {\n"
       << "    int k0 = kv_k0_of(k_st);\n"
       << "    u32 k_cb_u32 = smK_u32 + (u32)(((KV_MODE >= 2) ? (k_st & 1) : 0) * SLAB_BYTES);\n"
       << "    u32 k_nb_u32 = smK_u32 + (u32)(((KV_MODE >= 2) ? ((k_st & 1) ^ 1) : 0) * SLAB_BYTES);\n"
       << "    u32 v_cb_u32 = smV_u32 + (u32)(((KV_MODE >= 3) ? (k_st & 1) : 0) * SLAB_BYTES);\n"
       << "    u32 v_nb_u32 = smV_u32 + (u32)(((KV_MODE >= 3) ? ((k_st & 1) ^ 1) : 0) * SLAB_BYTES);\n"
       << "    (void)k_nb_u32; (void)v_nb_u32;\n";

    // Warp-level tile skip check
    if (wl.mode == FLEX_SLIDING_WINDOW || wl.mode == FLEX_SOFTCAP_SW) {
        os << "    bool warp_active = (k0 < warp_q1) && (window <= 0 || (k0 + BC > warp_q0 - window + 1));\n\n";
    } else if (wl.mode == FLEX_SINK_SW) {
        os << "    bool warp_active = (k0 < warp_q1) && (window <= 0 || (k0 < sinks) || (k0 + BC > warp_q0 - window + 1));\n\n";
    } else {
        os << "    bool warp_active = !IS_CAUSAL || (k0 < warp_q1);\n\n";
    }

    if (kv_mode == 0) {
        os << "    cp_load_kv(smK_u32, Kh, k0); cp_async_commit(); cp_async_wait<0>(); __syncthreads();\n";
    } else if (kv_mode == 1) {
        os << "    cp_load_kv(smK_u32, Kh, k0); cp_load_kv(smV_u32, Vh, k0); cp_async_commit(); cp_async_wait<0>(); __syncthreads();\n";
    } else if (kv_mode == 2) {
        os << "    cp_load_kv(smV_u32, Vh, k0); cp_async_commit();\n";
    } else if (kv_mode == 3) {
        os << "    if (k_st + 1 < n_kv) {\n"
           << "      int k0_nxt = kv_k0_of(k_st + 1);\n"
           << "      cp_load_kv(k_nb_u32, Kh, k0_nxt);\n"
           << "      cp_load_kv(v_nb_u32, Vh, k0_nxt);\n"
           << "      cp_async_commit();\n"
           << "    }\n";
    }

    // ---- GEMM 1: S[WM_T][WN8][4] = Q @ K^T ----
    os << "\n    float S[WM_T][WN8][4];\n"
       << "    if (warp_active) {\n"
       << "    #pragma unroll\n"
       << "    for (int tm = 0; tm < WM_T; ++tm)\n"
       << "      #pragma unroll\n"
       << "      for (int tn = 0; tn < WN8; ++tn)\n"
       << "        #pragma unroll\n"
       << "        for (int e = 0; e < 4; ++e) S[tm][tn][e] = 0.0f;\n\n";

    const char *qa_expr = g.q_in_reg ? "fQ[tm][d16]" : "fA[tm]";

    os << "    " << g1_unroll << "\n"
       << "    for (int d16 = 0; d16 < D16; ++d16) {\n";

    if (g.q_in_reg == 0) {
        os << "      u32 fA[WM_T][4];\n"
           << "      u32 q_col_b = (u32)(((d16 * 2 + q_col_bit) ^ ldm_sw) << 4);\n"
           << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "        ldmatrix_x4_u32(fA[tm], smQ_u32 + (u32)(q_row_base_b + tm * 16 * ROW_BYTES) + q_col_b);\n"
           << "      }\n";
    }

    os << "      u32 k_col_b = (u32)(((d16 * 2 + k_col_bit) ^ ldm_sw) << 4);\n";

    if (ord == 2) {
        os << "      u32 fB[WN8][2];\n";
        if (ldm_x2 == 0) {
            os << "      #pragma unroll\n"
               << "      for (int tn16 = 0; tn16 < WN16; ++tn16) {\n"
               << "        u32 kv4[4];\n"
               << "        ldmatrix_x4_u32(kv4, k_cb_u32 + (u32)(tn16 * 16 * ROW_BYTES + k_row_lane_b) + k_col_b);\n"
               << "        fB[2 * tn16 + 0][0] = kv4[0]; fB[2 * tn16 + 0][1] = kv4[1];\n"
               << "        fB[2 * tn16 + 1][0] = kv4[2]; fB[2 * tn16 + 1][1] = kv4[3];\n"
               << "      }\n";
        } else {
            os << "      #pragma unroll\n"
               << "      for (int tn = 0; tn < WN8; ++tn) {\n"
               << "        ldmatrix_x2_u32(fB[tn], k_cb_u32 + (u32)(tn * 8 * ROW_BYTES + k_row_x2_b) + k_col_b);\n"
               << "      }\n";
        }
        os << "      #pragma unroll\n"
           << "      for (int tm = 0; tm < WM_T; ++tm)\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN8; ++tn)\n"
           << "          mma_m16n8k16_f32(S[tm][tn], " << qa_expr << ", fB[tn][0], fB[tn][1]);\n";
    } else if (g.gemm1_dbuf && ldm_x2 == 0) {
        os << "      u32 kv[2][4];\n"
           << "      ldmatrix_x4_u32(kv[0], k_cb_u32 + (u32)k_row_lane_b + k_col_b);\n"
           << "      #pragma unroll\n"
           << "      for (int tn16 = 0; tn16 < WN16; ++tn16) {\n"
           << "        int fc = tn16 & 1, fn = fc ^ 1;\n"
           << "        if (tn16 + 1 < WN16) {\n"
           << "          ldmatrix_x4_u32(kv[fn], k_cb_u32 + (u32)((tn16 + 1) * 16 * ROW_BYTES + k_row_lane_b) + k_col_b);\n"
           << "        }\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          mma_m16n8k16_f32(S[tm][2 * tn16 + 0], " << qa_expr << ", kv[fc][0], kv[fc][1]);\n"
           << "          mma_m16n8k16_f32(S[tm][2 * tn16 + 1], " << qa_expr << ", kv[fc][2], kv[fc][3]);\n"
           << "        }\n"
           << "      }\n";
    } else if (ldm_x2 == 0) {
        os << "      #pragma unroll\n"
           << "      for (int tn16 = 0; tn16 < WN16; ++tn16) {\n"
           << "        int t_idx = " << (ord == 1 ? "((d16 & 1) ? (WN16 - 1 - tn16) : tn16)" : "tn16") << ";\n"
           << "        u32 kv4[4];\n"
           << "        ldmatrix_x4_u32(kv4, k_cb_u32 + (u32)(t_idx * 16 * ROW_BYTES + k_row_lane_b) + k_col_b);\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          mma_m16n8k16_f32(S[tm][2 * t_idx + 0], " << qa_expr << ", kv4[0], kv4[1]);\n"
           << "          mma_m16n8k16_f32(S[tm][2 * t_idx + 1], " << qa_expr << ", kv4[2], kv4[3]);\n"
           << "        }\n"
           << "      }\n";
    } else {
        os << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN8; ++tn) {\n"
           << "        u32 kv2[2];\n"
           << "        ldmatrix_x2_u32(kv2, k_cb_u32 + (u32)(tn * 8 * ROW_BYTES + k_row_x2_b) + k_col_b);\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm)\n"
           << "          mma_m16n8k16_f32(S[tm][tn], " << qa_expr << ", kv2[0], kv2[1]);\n"
           << "      }\n";
    }
    os << "    }\n    }\n\n";

    // ---- FlexAttention score_mod + mask_mod + 2-Shuffle In-Register Online Softmax ----
    os << "    auto do_exp = [](float x) -> float {\n"
       << "      if (EXP_MODE == 0) return fast_ex2_ptx(x);\n"
       << "      if (EXP_MODE == 1) return exp2f(x);\n"
       << "      return expf(x);\n"
       << "    };\n";
    if (wl.mode == FLEX_SOFTCAP_SW) {
        os << "    auto do_tanh = [](float x) -> float {\n"
           << "      if (TANH_MODE == 0) return fast_tanh_ptx(x);\n"
           << "      if (TANH_MODE == 1) return tanhf(x);\n"
           << "      return fast_tanh_ex2(x);\n"
           << "    };\n";
    }

    // Mode-specific unbranched interior fast-path predicate `need_mask`
    if (wl.mode == FLEX_FULL) {
        os << "    bool need_mask = (k0 + BC > Nkv);\n";
    } else if (wl.mode == FLEX_CAUSAL || wl.mode == FLEX_ALIBI_CAUSAL) {
        os << "    bool need_mask = (k0 + BC > Nkv) || (!CAUSAL_FAST || (k0 + BC > warp_q0 + 1));\n";
    } else if (wl.mode == FLEX_SLIDING_WINDOW || wl.mode == FLEX_SOFTCAP_SW) {
        os << "    bool need_mask = (k0 + BC > Nkv) || !CAUSAL_FAST || (k0 + BC > warp_q0 + 1) ||\n"
           << "                     (window > 0 && ((warp_q1 - 1) - k0 >= window));\n";
    } else if (wl.mode == FLEX_SINK_SW) {
        os << "    bool need_mask = (k0 + BC > Nkv) || !CAUSAL_FAST || (k0 + BC > warp_q0 + 1) ||\n"
           << "                     (window > 0 && (k0 + BC > sinks) && ((warp_q1 - 1) - k0 >= window));\n";
    } else {
        os << "    bool need_mask = true;\n";
    }

    // Determine whether S[tm][tn][e] is ALREADY in post-scale/log2 domain (`S_PRE_SCALED`)
    //   - FLEX_ALIBI_CAUSAL & FLEX_CUSTOM_BEAN: S is transformed to final log2/nat domain before rmax!
    //   - FLEX_SOFTCAP_SW: S holds tanh(Q*K^T * scale / softcap), and `eff_mult = cap_mult`!
    //   - Linear modes: if PRESCALE_Q, S is already in log2/nat domain; else `eff_mult = s_mult`!
    bool s_already_scaled = (sc_mode == 1) || (wl.mode == FLEX_ALIBI_CAUSAL) || (wl.mode == FLEX_CUSTOM_BEAN);
    const char *eff_mult_expr = (wl.mode == FLEX_SOFTCAP_SW) ? "cap_mult" : "s_mult";

    os << "    if (warp_active) {\n"
       << "    #pragma unroll\n"
       << "    for (int tm = 0; tm < WM_T; ++tm) {\n"
       << "      int gr0 = q_tile + wid * (WM_T * 16) + tm * 16 + grp;\n"
       << "      int gr1 = gr0 + 8;\n"
       << "      float rmax0 = -1e30f, rmax1 = -1e30f;\n";

    // Apply score_mod in-register on S[tm][tn][0..3]
    if (wl.mode == FLEX_SOFTCAP_SW) {
        os << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN8; ++tn) {\n"
           << "        S[tm][tn][0] = do_tanh(S[tm][tn][0] * inv_cap_scale);\n"
           << "        S[tm][tn][1] = do_tanh(S[tm][tn][1] * inv_cap_scale);\n"
           << "        S[tm][tn][2] = do_tanh(S[tm][tn][2] * inv_cap_scale);\n"
           << "        S[tm][tn][3] = do_tanh(S[tm][tn][3] * inv_cap_scale);\n"
           << "      }\n";
    } else if (wl.mode == FLEX_ALIBI_CAUSAL) {
        // Query-invariant ALiBi fusion: -slope*(q - kv) + slope*(q - q_tile) = +slope*(kv - q_tile)!
        os << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN8; ++tn) {\n"
           << "        int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "        float b0 = alibi_slope_s * (float)(c0 - q_tile);\n"
           << "        float b1 = b0 + alibi_slope_s;\n"
           << "        S[tm][tn][0] = fmaf(S[tm][tn][0], s_mult, b0);\n"
           << "        S[tm][tn][1] = fmaf(S[tm][tn][1], s_mult, b1);\n"
           << "        S[tm][tn][2] = fmaf(S[tm][tn][2], s_mult, b0);\n"
           << "        S[tm][tn][3] = fmaf(S[tm][tn][3], s_mult, b1);\n"
           << "      }\n";
    } else if (wl.mode == FLEX_CUSTOM_BEAN) {
        os << "      #pragma unroll\n"
           << "      for (int tn = 0; tn < WN8; ++tn) {\n"
           << "        int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "        float l2 = USE_LOG2 ? LOG2E : 1.0f;\n"
           << "        S[tm][tn][0] = bean_score_mod(S[tm][tn][0] * scale, b_idx, hq_idx, gr0, c0)     * l2;\n"
           << "        S[tm][tn][1] = bean_score_mod(S[tm][tn][1] * scale, b_idx, hq_idx, gr0, c0 + 1) * l2;\n"
           << "        S[tm][tn][2] = bean_score_mod(S[tm][tn][2] * scale, b_idx, hq_idx, gr1, c0)     * l2;\n"
           << "        S[tm][tn][3] = bean_score_mod(S[tm][tn][3] * scale, b_idx, hq_idx, gr1, c0 + 1) * l2;\n"
           << "      }\n";
    }

    // Apply mask_mod (only when `need_mask` is true!)
    os << "      if (need_mask) {\n";
    if (wl.mode == FLEX_FULL) {
        os << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN8; ++tn) {\n"
           << "          int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "          if (c0     >= Nkv) { S[tm][tn][0] = -1e30f; S[tm][tn][2] = -1e30f; }\n"
           << "          if (c0 + 1 >= Nkv) { S[tm][tn][1] = -1e30f; S[tm][tn][3] = -1e30f; }\n"
           << "        }\n";
    } else if (wl.mode == FLEX_CAUSAL || wl.mode == FLEX_ALIBI_CAUSAL) {
        os << "        int lim0 = (gr0 + 1 < Nkv) ? (gr0 + 1) : Nkv;\n"
           << "        int lim1 = (gr1 + 1 < Nkv) ? (gr1 + 1) : Nkv;\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN8; ++tn) {\n"
           << "          int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "          if (c0     >= lim0) S[tm][tn][0] = -1e30f;\n"
           << "          if (c0 + 1 >= lim0) S[tm][tn][1] = -1e30f;\n"
           << "          if (c0     >= lim1) S[tm][tn][2] = -1e30f;\n"
           << "          if (c0 + 1 >= lim1) S[tm][tn][3] = -1e30f;\n"
           << "        }\n";
    } else if (wl.mode == FLEX_SLIDING_WINDOW || wl.mode == FLEX_SOFTCAP_SW) {
        os << "        int hi0 = (gr0 + 1 < Nkv) ? (gr0 + 1) : Nkv;\n"
           << "        int hi1 = (gr1 + 1 < Nkv) ? (gr1 + 1) : Nkv;\n"
           << "        int lo0 = (window > 0 && gr0 - window + 1 > 0) ? (gr0 - window + 1) : 0;\n"
           << "        int lo1 = (window > 0 && gr1 - window + 1 > 0) ? (gr1 - window + 1) : 0;\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN8; ++tn) {\n"
           << "          int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "          if (c0     >= hi0 || c0     < lo0) S[tm][tn][0] = -1e30f;\n"
           << "          if (c0 + 1 >= hi0 || c0 + 1 < lo0) S[tm][tn][1] = -1e30f;\n"
           << "          if (c0     >= hi1 || c0     < lo1) S[tm][tn][2] = -1e30f;\n"
           << "          if (c0 + 1 >= hi1 || c0 + 1 < lo1) S[tm][tn][3] = -1e30f;\n"
           << "        }\n";
    } else if (wl.mode == FLEX_SINK_SW) {
        os << "        int hi0 = (gr0 + 1 < Nkv) ? (gr0 + 1) : Nkv;\n"
           << "        int hi1 = (gr1 + 1 < Nkv) ? (gr1 + 1) : Nkv;\n"
           << "        int lo0 = (window > 0 && gr0 - window + 1 > 0) ? (gr0 - window + 1) : 0;\n"
           << "        int lo1 = (window > 0 && gr1 - window + 1 > 0) ? (gr1 - window + 1) : 0;\n"
           << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN8; ++tn) {\n"
           << "          int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "          if (c0     >= hi0 || (c0     >= sinks && c0     < lo0)) S[tm][tn][0] = -1e30f;\n"
           << "          if (c0 + 1 >= hi0 || (c0 + 1 >= sinks && c0 + 1 < lo0)) S[tm][tn][1] = -1e30f;\n"
           << "          if (c0     >= hi1 || (c0     >= sinks && c0     < lo1)) S[tm][tn][2] = -1e30f;\n"
           << "          if (c0 + 1 >= hi1 || (c0 + 1 >= sinks && c0 + 1 < lo1)) S[tm][tn][3] = -1e30f;\n"
           << "        }\n";
    } else { // FLEX_CUSTOM_BEAN
        os << "        #pragma unroll\n"
           << "        for (int tn = 0; tn < WN8; ++tn) {\n"
           << "          int c0 = k0 + tn * 8 + 2 * sub;\n"
           << "          if (c0     >= Nkv || !bean_mask_mod(b_idx, hq_idx, gr0, c0))     S[tm][tn][0] = -1e30f;\n"
           << "          if (c0 + 1 >= Nkv || !bean_mask_mod(b_idx, hq_idx, gr0, c0 + 1)) S[tm][tn][1] = -1e30f;\n"
           << "          if (c0     >= Nkv || !bean_mask_mod(b_idx, hq_idx, gr1, c0))     S[tm][tn][2] = -1e30f;\n"
           << "          if (c0 + 1 >= Nkv || !bean_mask_mod(b_idx, hq_idx, gr1, c0 + 1)) S[tm][tn][3] = -1e30f;\n"
           << "        }\n";
    }
    os << "      }\n";

    // Row max reduction (2-shuffle)
    os << "      #pragma unroll\n"
       << "      for (int tn = 0; tn < WN8; ++tn) {\n"
       << "        rmax0 = fmaxf(rmax0, fmaxf(S[tm][tn][0], S[tm][tn][1]));\n"
       << "        rmax1 = fmaxf(rmax1, fmaxf(S[tm][tn][2], S[tm][tn][3]));\n"
       << "      }\n"
       << "      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));\n"
       << "      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));\n"
       << "      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));\n"
       << "      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));\n\n"
       << "      float m_new0 = fmaxf(m_r0[tm], rmax0);\n"
       << "      float m_new1 = fmaxf(m_r1[tm], rmax1);\n";

    if (s_already_scaled) {
        os << "      float alpha0 = (m_r0[tm] > -1e20f) ? do_exp(m_r0[tm] - m_new0) : 0.0f;\n"
           << "      float alpha1 = (m_r1[tm] > -1e20f) ? do_exp(m_r1[tm] - m_new1) : 0.0f;\n";
    } else {
        os << "      float alpha0 = (m_r0[tm] > -1e20f) ? do_exp((m_r0[tm] - m_new0) * " << eff_mult_expr << ") : 0.0f;\n"
           << "      float alpha1 = (m_r1[tm] > -1e20f) ? do_exp((m_r1[tm] - m_new1) * " << eff_mult_expr << ") : 0.0f;\n";
    }

    if (lz_mode == 2) {
        os << "      if (k_st > 0) {\n"
           << "        if (m_new0 > m_r0[tm]) {\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D8; ++dn) { o_acc[tm][dn][0] *= alpha0; o_acc[tm][dn][1] *= alpha0; }\n"
           << "        }\n"
           << "        if (m_new1 > m_r1[tm]) {\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D8; ++dn) { o_acc[tm][dn][2] *= alpha1; o_acc[tm][dn][3] *= alpha1; }\n"
           << "        }\n"
           << "      }\n";
    } else {
        os << "      if (k_st > 0 && (LAZY_RESCALE == 0 || __any_sync(0xFFFFFFFFu, (m_new0 > m_r0[tm]) || (m_new1 > m_r1[tm])))) {\n"
           << "        #pragma unroll\n"
           << "        for (int dn = 0; dn < D8; ++dn) {\n"
           << "          o_acc[tm][dn][0] *= alpha0; o_acc[tm][dn][1] *= alpha0;\n"
           << "          o_acc[tm][dn][2] *= alpha1; o_acc[tm][dn][3] *= alpha1;\n"
           << "        }\n"
           << "      }\n";
    }

    if (s_already_scaled) {
        os << "\n      float neg_m0 = -m_new0;\n"
           << "      float neg_m1 = -m_new1;\n";
    } else {
        os << "\n      float neg_m0 = -m_new0 * " << eff_mult_expr << ";\n"
           << "      float neg_m1 = -m_new1 * " << eff_mult_expr << ";\n";
    }

    auto emit_exp_expr = [&](const char *slot, const char *neg_m) -> std::string {
        if (s_already_scaled) {
            return std::string("do_exp(") + slot + " + " + neg_m + ")";
        } else {
            return std::string("do_exp(fmaf(") + slot + ", " + eff_mult_expr + ", " + neg_m + "))";
        }
    };

    os << "      float rsum0 = 0.0f, rsum1 = 0.0f;\n"
       << "      if (!need_mask) {\n"
       << "        #pragma unroll\n"
       << "        for (int k16 = 0; k16 < WN16; ++k16) {\n"
       << "          int t0 = 2 * k16, t1 = t0 + 1;\n"
       << "          float p00 = " << emit_exp_expr("S[tm][t0][0]", "neg_m0") << ";\n"
       << "          float p01 = " << emit_exp_expr("S[tm][t0][1]", "neg_m0") << ";\n"
       << "          float p02 = " << emit_exp_expr("S[tm][t0][2]", "neg_m1") << ";\n"
       << "          float p03 = " << emit_exp_expr("S[tm][t0][3]", "neg_m1") << ";\n"
       << "          float p10 = " << emit_exp_expr("S[tm][t1][0]", "neg_m0") << ";\n"
       << "          float p11 = " << emit_exp_expr("S[tm][t1][1]", "neg_m0") << ";\n"
       << "          float p12 = " << emit_exp_expr("S[tm][t1][2]", "neg_m1") << ";\n"
       << "          float p13 = " << emit_exp_expr("S[tm][t1][3]", "neg_m1") << ";\n"
       << "          rsum0 += (p00 + p01) + (p10 + p11); rsum1 += (p02 + p03) + (p12 + p13);\n"
       << (p_on_fly == 0
           ? "          S[tm][t0][0] = __uint_as_float(pack_f2_to_16x2(p00, p01));\n"
             "          S[tm][t0][1] = __uint_as_float(pack_f2_to_16x2(p02, p03));\n"
             "          S[tm][t0][2] = __uint_as_float(pack_f2_to_16x2(p10, p11));\n"
             "          S[tm][t0][3] = __uint_as_float(pack_f2_to_16x2(p12, p13));\n"
           : "          S[tm][t0][0] = p00; S[tm][t0][1] = p01; S[tm][t0][2] = p02; S[tm][t0][3] = p03;\n"
             "          S[tm][t1][0] = p10; S[tm][t1][1] = p11; S[tm][t1][2] = p12; S[tm][t1][3] = p13;\n")
       << "        }\n"
       << "      } else {\n"
       << "        #pragma unroll\n"
       << "        for (int k16 = 0; k16 < WN16; ++k16) {\n"
       << "          int t0 = 2 * k16, t1 = t0 + 1;\n"
       << "          float p00 = (S[tm][t0][0] > -1e20f) ? " << emit_exp_expr("S[tm][t0][0]", "neg_m0") << " : 0.0f;\n"
       << "          float p01 = (S[tm][t0][1] > -1e20f) ? " << emit_exp_expr("S[tm][t0][1]", "neg_m0") << " : 0.0f;\n"
       << "          float p02 = (S[tm][t0][2] > -1e20f) ? " << emit_exp_expr("S[tm][t0][2]", "neg_m1") << " : 0.0f;\n"
       << "          float p03 = (S[tm][t0][3] > -1e20f) ? " << emit_exp_expr("S[tm][t0][3]", "neg_m1") << " : 0.0f;\n"
       << "          float p10 = (S[tm][t1][0] > -1e20f) ? " << emit_exp_expr("S[tm][t1][0]", "neg_m0") << " : 0.0f;\n"
       << "          float p11 = (S[tm][t1][1] > -1e20f) ? " << emit_exp_expr("S[tm][t1][1]", "neg_m0") << " : 0.0f;\n"
       << "          float p12 = (S[tm][t1][2] > -1e20f) ? " << emit_exp_expr("S[tm][t1][2]", "neg_m1") << " : 0.0f;\n"
       << "          float p13 = (S[tm][t1][3] > -1e20f) ? " << emit_exp_expr("S[tm][t1][3]", "neg_m1") << " : 0.0f;\n"
       << "          rsum0 += (p00 + p01) + (p10 + p11); rsum1 += (p02 + p03) + (p12 + p13);\n"
       << (p_on_fly == 0
           ? "          S[tm][t0][0] = __uint_as_float(pack_f2_to_16x2(p00, p01));\n"
             "          S[tm][t0][1] = __uint_as_float(pack_f2_to_16x2(p02, p03));\n"
             "          S[tm][t0][2] = __uint_as_float(pack_f2_to_16x2(p10, p11));\n"
             "          S[tm][t0][3] = __uint_as_float(pack_f2_to_16x2(p12, p13));\n"
           : "          S[tm][t0][0] = p00; S[tm][t0][1] = p01; S[tm][t0][2] = p02; S[tm][t0][3] = p03;\n"
             "          S[tm][t1][0] = p10; S[tm][t1][1] = p11; S[tm][t1][2] = p12; S[tm][t1][3] = p13;\n")
       << "        }\n"
       << "      }\n"
       << "      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);\n"
       << "      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);\n"
       << "      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);\n"
       << "      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);\n"
       << "      l_r0[tm] = l_r0[tm] * alpha0 + rsum0;\n"
       << "      l_r1[tm] = l_r1[tm] * alpha1 + rsum1;\n"
       << "      m_r0[tm] = m_new0; m_r1[tm] = m_new1;\n"
       << "    }\n"
       << "    }\n\n";

    // ---- Mid-loop async sync / prefetch between GEMM 1 and GEMM 2 ----
    if (kv_mode == 0) {
        os << "    __syncthreads();\n"
           << "    cp_load_kv(smV_u32, Vh, k0); cp_async_commit(); cp_async_wait<0>(); __syncthreads();\n";
    } else if (kv_mode == 2) {
        os << "    cp_async_wait<0>(); __syncthreads();\n"
           << "    if (k_st + 1 < n_kv) { cp_load_kv(k_nb_u32, Kh, kv_k0_of(k_st + 1)); cp_async_commit(); }\n";
    } else if (kv_mode == 4) {
        os << "    if (k_st + 1 < n_kv) {\n"
           << "      cp_load_kv(k_nb_u32, Kh, kv_k0_of(k_st + 1)); cp_async_commit();\n"
           << "      cp_async_wait<1>();\n"
           << "    } else {\n"
           << "      cp_async_wait<0>();\n"
           << "    }\n"
           << "    __syncthreads();\n";
    }

    // ---- GEMM 2: O[WM_T][D8][4] += P @ V ----
    os << "\n    if (warp_active) {\n"
       << "      #pragma unroll\n"
       << "      for (int k16 = 0; k16 < WN16; ++k16) {\n"
       << "        u32 v_row_u32 = v_cb_u32 + (u32)(k16 * 16 * ROW_BYTES + v_row_lane_b);\n";

    const char *fp_expr = "fPk[tm]";
    if (p_on_fly == 0) {
        os << "        u32 fPk[WM_T][4];\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          int t0 = 2 * k16;\n"
           << "          fPk[tm][0] = __float_as_uint(S[tm][t0][0]);\n"
           << "          fPk[tm][1] = __float_as_uint(S[tm][t0][1]);\n"
           << "          fPk[tm][2] = __float_as_uint(S[tm][t0][2]);\n"
           << "          fPk[tm][3] = __float_as_uint(S[tm][t0][3]);\n"
           << "        }\n";
    } else {
        os << "        u32 fPk[WM_T][4];\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "          int t0 = 2 * k16, t1 = t0 + 1;\n"
           << "          fPk[tm][0] = pack_f2_to_16x2(S[tm][t0][0], S[tm][t0][1]);\n"
           << "          fPk[tm][1] = pack_f2_to_16x2(S[tm][t0][2], S[tm][t0][3]);\n"
           << "          fPk[tm][2] = pack_f2_to_16x2(S[tm][t1][0], S[tm][t1][1]);\n"
           << "          fPk[tm][3] = pack_f2_to_16x2(S[tm][t1][2], S[tm][t1][3]);\n"
           << "        }\n";
    }

    if (ord == 2) {
        os << "        u32 fV[D8][2];\n"
           << "        #pragma unroll\n"
           << "        for (int d16 = 0; d16 < D16; ++d16) {\n"
           << "          u32 vv4[4];\n"
           << "          ldmatrix_x4_trans_u32(vv4, v_row_u32 + (u32)(((d16 * 2 + v_col_bit) ^ ldm_sw) << 4));\n"
           << "          fV[2 * d16 + 0][0] = vv4[0]; fV[2 * d16 + 0][1] = vv4[1];\n"
           << "          fV[2 * d16 + 1][0] = vv4[2]; fV[2 * d16 + 1][1] = vv4[3];\n"
           << "        }\n"
           << "        #pragma unroll\n"
           << "        for (int tm = 0; tm < WM_T; ++tm)\n"
           << "          #pragma unroll\n"
           << "          for (int dn = 0; dn < D8; ++dn)\n"
           << "            mma_m16n8k16_f32(o_acc[tm][dn], " << fp_expr << ", fV[dn][0], fV[dn][1]);\n";
    } else if (g.gemm2_dbuf) {
        os << "        u32 vv[2][4];\n"
           << "        ldmatrix_x4_trans_u32(vv[0], v_row_u32 + (u32)((v_col_bit ^ ldm_sw) << 4));\n"
           << "        #pragma unroll\n"
           << "        for (int d16 = 0; d16 < D16; ++d16) {\n"
           << "          int fc = d16 & 1, fn = fc ^ 1;\n"
           << "          if (d16 + 1 < D16) {\n"
           << "            ldmatrix_x4_trans_u32(vv[fn], v_row_u32 + (u32)((((d16 + 1) * 2 + v_col_bit) ^ ldm_sw) << 4));\n"
           << "          }\n"
           << "          #pragma unroll\n"
           << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "            mma_m16n8k16_f32(o_acc[tm][2 * d16 + 0], " << fp_expr << ", vv[fc][0], vv[fc][1]);\n"
           << "            mma_m16n8k16_f32(o_acc[tm][2 * d16 + 1], " << fp_expr << ", vv[fc][2], vv[fc][3]);\n"
           << "          }\n"
           << "        }\n";
    } else {
        os << "        #pragma unroll\n"
           << "        for (int d16 = 0; d16 < D16; ++d16) {\n"
           << "          int di = " << (ord == 1 ? "((k16 & 1) ? (D16 - 1 - d16) : d16)" : "d16") << ";\n"
           << "          u32 vv4[4];\n"
           << "          ldmatrix_x4_trans_u32(vv4, v_row_u32 + (u32)(((di * 2 + v_col_bit) ^ ldm_sw) << 4));\n"
           << "          #pragma unroll\n"
           << "          for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "            mma_m16n8k16_f32(o_acc[tm][2 * di + 0], " << fp_expr << ", vv4[0], vv4[1]);\n"
           << "            mma_m16n8k16_f32(o_acc[tm][2 * di + 1], " << fp_expr << ", vv4[2], vv4[3]);\n"
           << "          }\n"
           << "        }\n";
    }
    os << "      }\n"
       << "    }\n\n";

    // ---- End-of-loop sync / prefetch ----
    if (kv_mode == 0 || kv_mode == 1) {
        os << "    __syncthreads();\n";
    } else if (kv_mode == 2 || kv_mode == 3) {
        os << "    if (k_st + 1 < n_kv) cp_async_wait<0>();\n"
           << "    __syncthreads();\n";
    } else if (kv_mode == 4) {
        os << "    if (k_st + 1 < n_kv) {\n"
           << "      cp_load_kv(v_nb_u32, Vh, kv_k0_of(k_st + 1)); cp_async_commit();\n"
           << "      cp_async_wait<1>(); __syncthreads();\n"
           << "    }\n";
    }

    os << "  }\n\n";

    // ---- Write-Only FP16/BF16 Epilogue ----
    if (epi_smem == 0) {
        os << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "    int gr0 = q_tile + wid * (WM_T * 16) + tm * 16 + grp;\n"
           << "    int gr1 = gr0 + 8;\n"
           << "    float inv_l0 = (l_r0[tm] > 0.0f) ? (1.0f / l_r0[tm]) : 0.0f;\n"
           << "    float inv_l1 = (l_r1[tm] > 0.0f) ? (1.0f / l_r1[tm]) : 0.0f;\n"
           << "    #pragma unroll\n"
           << "    for (int dn = 0; dn < D8; ++dn) {\n"
           << "      int c0 = dn * 8 + 2 * sub;\n"
           << "      if (gr0 < Nq) {\n"
           << "        *reinterpret_cast<u32*>(Oh + (u64)gr0 * D + c0) = pack_f2_to_16x2(o_acc[tm][dn][0] * inv_l0, o_acc[tm][dn][1] * inv_l0);\n"
           << "      }\n"
           << "      if (gr1 < Nq) {\n"
           << "        *reinterpret_cast<u32*>(Oh + (u64)gr1 * D + c0) = pack_f2_to_16x2(o_acc[tm][dn][2] * inv_l1, o_acc[tm][dn][3] * inv_l1);\n"
           << "      }\n"
           << "    }\n"
           << "  }\n";
    } else {
        os << "  __syncthreads();\n"
           << "  auto smO = reinterpret_cast<u32 (*)[D / 2]>(smem_raw);\n"
           << "  #pragma unroll\n"
           << "  for (int tm = 0; tm < WM_T; ++tm) {\n"
           << "    int lr0 = wid * (WM_T * 16) + tm * 16 + grp;\n"
           << "    int lr1 = lr0 + 8;\n"
           << "    float inv_l0 = (l_r0[tm] > 0.0f) ? (1.0f / l_r0[tm]) : 0.0f;\n"
           << "    float inv_l1 = (l_r1[tm] > 0.0f) ? (1.0f / l_r1[tm]) : 0.0f;\n"
           << "    #pragma unroll\n"
           << "    for (int dn = 0; dn < D8; ++dn) {\n"
           << "      int c2 = dn * 4 + sub;\n"
           << "      smO[lr0][c2] = pack_f2_to_16x2(o_acc[tm][dn][0] * inv_l0, o_acc[tm][dn][1] * inv_l0);\n"
           << "      smO[lr1][c2] = pack_f2_to_16x2(o_acc[tm][dn][2] * inv_l1, o_acc[tm][dn][3] * inv_l1);\n"
           << "    }\n"
           << "  }\n"
           << "  __syncthreads();\n"
           << "  auto smO4 = reinterpret_cast<const uint4 (*)[D8]>(smem_raw);\n"
           << "  for (int idx = tid; idx < BR * D8; idx += THR) {\n"
           << "    int r = idx / D8, d8 = idx & (D8 - 1);\n"
           << "    if (q_tile + r < Nq) {\n"
           << "      *reinterpret_cast<uint4*>(Oh + (u64)(q_tile + r) * D + d8 * 8) = smO4[r][d8];\n"
           << "    }\n"
           << "  }\n";
    }
    os << "}\n";

    return os.str();
}

} // namespace cubean
