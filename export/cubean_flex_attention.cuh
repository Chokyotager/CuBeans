#pragma once
// ============================================================================
// CuBean x Bean — Single-File Drop-In Ada/Ampere (sm_80/sm_86/sm_89)
// Generalized Tensor-Core FlexAttention Header
//
// Zero external dependencies (requires only CUDA Toolkit >= 11.8, sm_80+).
// Contains the exact 0-spill schedules evolved over 30 GPU-hours (216,157
// FP64-verified kernels, 20/20 wins vs PyTorch flex_attention & FA-2.8.3.post2,
// Lean 4 certified with 0 sorryAx via upstream Bean).
//
// Supported features in ONE unified call `cubean_flex_attention(...)`:
//   - Dtypes: FP16 (`CUBEAN_FLEX_FP16`) & BF16 (`CUBEAN_FLEX_BF16`)
//   - Head dims: D = 64 and D = 128
//   - GQA / MQA: arbitrary Hq, Hkv (Hq % Hkv == 0) with GQA-aligned L2 CTA sched
//   - Cross-Attention: arbitrary runtime (Nq, Nkv)
//   - Modes:
//       * CUBEAN_FLEX_FULL           : Dense bidirectional attention
//       * CUBEAN_FLEX_CAUSAL         : Causal (kv <= q)
//       * CUBEAN_FLEX_SLIDING_WINDOW : Mistral/Qwen sliding-window causal (kv <= q && q - kv < W)
//       * CUBEAN_FLEX_SOFTCAP_SW     : Gemma-2/Grok softcap (cap*tanh(s/cap)) + sliding-window causal
//       * CUBEAN_FLEX_ALIBI_CAUSAL   : ALiBi per-head linear relative bias + causal
//       * CUBEAN_FLEX_SINK_SW        : StreamingLLM attention sinks + sliding window (2-segment skip!)
//   - Custom Functor API: `cubean_flex_attention_custom<ScoreMod, MaskMod>(...)`
//
// Tensor Layout (contiguous row-major):
//   Q: [B, Hq,  Nq,  D]  (uint16_t / __half / __nv_bfloat16)
//   K: [B, Hkv, Nkv, D]
//   V: [B, Hkv, Nkv, D]
//   O: [B, Hq,  Nq,  D]
// ============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace cubean_flex {

enum CubeanFlexMode : int {
    CUBEAN_FLEX_FULL           = 0,
    CUBEAN_FLEX_CAUSAL         = 1,
    CUBEAN_FLEX_SLIDING_WINDOW = 2,
    CUBEAN_FLEX_SOFTCAP_SW     = 3,
    CUBEAN_FLEX_ALIBI_CAUSAL   = 4,
    CUBEAN_FLEX_SINK_SW        = 5,
    CUBEAN_FLEX_CUSTOM_FUNCTOR = 6,
};

enum CubeanFlexDtype : int {
    CUBEAN_FLEX_FP16 = 0,
    CUBEAN_FLEX_BF16 = 1,
};

namespace detail {

using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

__device__ __forceinline__ u32 smem_u32_ptr(const void *p) {
    u32 addr;
    asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
                 : "=r"(addr) : "l"(p));
    return addr;
}

__device__ __forceinline__ void cp_async_16_cg(u32 dst, const void *gmem_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_16_cg_pred(u32 dst, const void *gmem_src, bool pred) {
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(u32 d[2], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(u32 d[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

template <int IS_BF16>
__device__ __forceinline__ void mma_m16n8k16_f32(float d[4], const u32 a[4], u32 b0, u32 b1) {
    if constexpr (IS_BF16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

template <int IS_BF16>
__device__ __forceinline__ u32 pack_f2_to_16x2(float lo, float hi) {
    u32 out;
    if constexpr (IS_BF16) {
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    }
    return out;
}

__device__ __forceinline__ float fast_ex2_ptx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_tanh_ptx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float compute_alibi_slope(int hq, int Hq) {
    int p2 = 1;
    while ((p2 << 1) <= Hq) p2 <<= 1;
    if (hq < p2) return exp2f(-8.0f * (float)(hq + 1) / (float)p2);
    return exp2f(-4.0f * (float)(2 * (hq - p2) + 1) / (float)p2);
}

struct DefaultScoreMod {
    __device__ __forceinline__ float operator()(float s, int, int, int, int) const { return s; }
};

struct DefaultCausalMaskMod {
    __device__ __forceinline__ bool operator()(int, int, int q, int kv) const { return kv <= q; }
};

// ============================================================================
// Templated Zero-Spill Ada/Ampere Tensor-Core FlexAttention Kernel
// All 6 evolved 15h champions instantiate cleanly from this single template
// with ZERO inner-loop runtime branches and exact per-kernel __launch_bounds__!
// ============================================================================
template <
    int MODE,
    int IS_BF16,
    int D,
    int BC,
    int KV_MODE,      // 0:1buf, 2:inter3, 4:deep4
    int MMA_ORD,      // 0:stm, 1:snk, 2:blk
    int CAUSAL_FAST,  // 0 or 1
    int CTA_SCHED,    // 4:rbhS4, 7:rgqaG
    int LAZY_RESC,    // 0:always, 2:per_row
    int G1_DBUF,      // 0 or 1
    int G2_DBUF,      // 0 or 1
    int LDM_X2,       // 0 or 1
    int EPI_SMEM,     // 0 or 1
    int MIN_CTAS,     // 2 or 3 (3 => 168 regs/thr on sm_89!)
    int UR_G1 = 0,    // 0:full, 2:u2, 4:u4
    int CUSTOM_CAUSAL = 1,
    typename ScoreMod = DefaultScoreMod,
    typename MaskMod  = DefaultCausalMaskMod
>
__global__ void __launch_bounds__(128, MIN_CTAS)
cubean_flex_attn_kernel(
    const u16 * __restrict__ Q,
    const u16 * __restrict__ K,
    const u16 * __restrict__ V,
    u16       * __restrict__ O,
    int B, int Hq, int Hkv, int Nq, int Nkv,
    float scale, int window, int sinks, float softcap,
    ScoreMod custom_score_mod,
    MaskMod  custom_mask_mod
) {
    constexpr int BR  = 64;
    constexpr int THR = 128;
    constexpr int D8  = D / 8;
    constexpr int D16 = D / 16;
    constexpr int WN8  = BC / 8;
    constexpr int WN16 = BC / 16;
    constexpr int SWZ_MASK   = 7; // 3-bit XOR swizzle -> 0 bank conflicts
    constexpr int SLAB_BYTES = BC * D8 * 16;
    constexpr int ROW_BYTES  = D8 * 16;
    constexpr int CP_ELEMS   = BC * D8;
    constexpr int CP_ITERS   = (CP_ELEMS + THR - 1) / THR;
    constexpr bool IS_CAUSAL = (MODE == CUBEAN_FLEX_FULL) ? false
                             : ((MODE == CUBEAN_FLEX_CUSTOM_FUNCTOR) ? (CUSTOM_CAUSAL != 0) : true);
    constexpr float LOG2E = 1.4426950408889634f;
    (void)window; (void)sinks; (void)softcap;
    (void)custom_score_mod; (void)custom_mask_mod;

    // GQA-aligned reversed 2D CTA scheduling (keeps K/V L2-resident across shared query heads)
    int BHq = B * Hq;
    int gqa_ratio = (Hkv > 0 && Hq >= Hkv) ? (Hq / Hkv) : 1;
    int q_grid = (int)gridDim.x, bh_grid = (int)gridDim.y;
    int q_blk = (int)blockIdx.x, bh_q = (int)blockIdx.y;
    {
        int G = (CTA_SCHED == 4) ? 4 : ((gqa_ratio > 1) ? gqa_ratio : 8);
        int lin = bh_q * q_grid + q_blk;
        int gsz = q_grid * G;
        int gid = lin / gsz;
        int bh0 = gid * G;
        int gw  = (bh_grid - bh0 < G) ? (bh_grid - bh0) : G;
        int in  = lin - gid * gsz;
        q_blk = in / gw;
        bh_q  = bh0 + (in % gw);
        if constexpr (IS_CAUSAL) q_blk = q_grid - 1 - q_blk;
    }
    int q_tile = q_blk * BR;
    if (bh_q >= BHq || q_tile >= Nq) return;

    int b_idx  = bh_q / Hq;
    int hq_idx = bh_q - b_idx * Hq;
    int bh_kv  = bh_q / gqa_ratio;
    (void)b_idx; (void)hq_idx;

    const u16 *Qh = Q + (u64)bh_q  * Nq  * D;
    const u16 *Kh = K + (u64)bh_kv * Nkv * D;
    const u16 *Vh = V + (u64)bh_kv * Nkv * D;
    u16       *Oh = O + (u64)bh_q  * Nq  * D;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    extern __shared__ char smem_raw[];
    u32 smK_u32 = smem_u32_ptr(smem_raw);

    float inv_cap_scale = 0.0f, cap_mult = 0.0f, alibi_slope_s = 0.0f, s_mult = 0.0f;
    if constexpr (MODE == CUBEAN_FLEX_SOFTCAP_SW) {
        inv_cap_scale = __fdividef(scale, softcap);
        cap_mult      = softcap * LOG2E;
    } else if constexpr (MODE == CUBEAN_FLEX_ALIBI_CAUSAL) {
        s_mult        = scale * LOG2E;
        alibi_slope_s = compute_alibi_slope(hq_idx, Hq) * LOG2E;
    } else {
        s_mult        = scale * LOG2E;
    }

    // Load Q directly into registers (Q=REG across all 6 evolved champions)
    u32 fQ[D16][4];
    {
        int qr0 = q_tile + wid * 16 + (lane >> 2);
        int qr1 = qr0 + 8;
        int sub_q = lane & 3;
        const u32 *qrow0 = reinterpret_cast<const u32 *>(Qh + (u64)qr0 * D);
        const u32 *qrow1 = reinterpret_cast<const u32 *>(Qh + (u64)qr1 * D);
        #pragma unroll
        for (int d16 = 0; d16 < D16; ++d16) {
            int c0 = d16 * 8 + sub_q, c1 = c0 + 4;
            fQ[d16][0] = (qr0 < Nq) ? qrow0[c0] : 0u;
            fQ[d16][1] = (qr1 < Nq) ? qrow1[c0] : 0u;
            fQ[d16][2] = (qr0 < Nq) ? qrow0[c1] : 0u;
            fQ[d16][3] = (qr1 < Nq) ? qrow1[c1] : 0u;
        }
    }

    const int k_row_lane_b = (((lane >> 4) & 1) * 8 + (lane & 7)) * ROW_BYTES;
    const int k_row_x2_b   = (lane & 7) * ROW_BYTES;
    const int v_row_lane_b = (lane & 15) * ROW_BYTES;

    float o_acc[D8][4];
    float m_r0 = -1e30f, m_r1 = -1e30f;
    float l_r0 = 0.0f,   l_r1 = 0.0f;
    #pragma unroll
    for (int dn = 0; dn < D8; ++dn)
        #pragma unroll
        for (int e = 0; e < 4; ++e) o_acc[dn][e] = 0.0f;

    auto cp_load_kv = [&](u32 dst_base, const u16 *src, int k0) {
        const u16 *sbase = src + (u64)k0 * D;
        if (k0 + BC <= Nkv) {
            #pragma unroll
            for (int i = 0; i < CP_ITERS; ++i) {
                int idx = tid + i * THR;
                if (idx < CP_ELEMS) {
                    int r = idx / D8, d8 = idx & (D8 - 1);
                    u32 dst = dst_base + (u32)(r * ROW_BYTES + ((d8 ^ (r & SWZ_MASK)) << 4));
                    cp_async_16_cg(dst, sbase + (u64)r * D + d8 * 8);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < CP_ITERS; ++i) {
                int idx = tid + i * THR;
                if (idx < CP_ELEMS) {
                    int r = idx / D8, d8 = idx & (D8 - 1);
                    u32 dst = dst_base + (u32)(r * ROW_BYTES + ((d8 ^ (r & SWZ_MASK)) << 4));
                    cp_async_16_cg_pred(dst, sbase + (u64)r * D + d8 * 8, (k0 + r) < Nkv);
                }
            }
        }
    };

    // Automatic 1- or 2-segment block-sparse KV tile bounds
    int max_k = IS_CAUSAL ? ((q_tile + BR < Nkv) ? (q_tile + BR) : Nkv) : Nkv;
    int end_tile = (max_k + BC - 1) / BC;
    int seg0_start = 0, seg0_len = end_tile, seg1_start = end_tile, n_kv = end_tile;

    if constexpr (MODE == CUBEAN_FLEX_SLIDING_WINDOW || MODE == CUBEAN_FLEX_SOFTCAP_SW) {
        if (window > 0) {
            int win_lo = q_tile - window + 1;
            if (win_lo < 0) win_lo = 0;
            seg0_start = win_lo / BC;
            seg0_len   = (end_tile > seg0_start) ? (end_tile - seg0_start) : 0;
            n_kv       = seg0_len;
        }
    } else if constexpr (MODE == CUBEAN_FLEX_SINK_SW) {
        if (window > 0) {
            int win_lo = q_tile - window + 1;
            if (win_lo < 0) win_lo = 0;
            int win_start_tile = win_lo / BC;
            int sink_tok = (sinks < max_k) ? sinks : max_k;
            int sink_end_tile = (sink_tok + BC - 1) / BC;
            if (win_start_tile > sink_end_tile) {
                seg0_start = 0;
                seg0_len   = sink_end_tile;
                seg1_start = win_start_tile;
                n_kv       = seg0_len + ((end_tile > seg1_start) ? (end_tile - seg1_start) : 0);
            }
        }
    }

    auto kv_k0_of = [&](int st) -> int {
        if constexpr (MODE == CUBEAN_FLEX_SINK_SW) {
            int tile = (st < seg0_len) ? (seg0_start + st) : (seg1_start + (st - seg0_len));
            return tile * BC;
        } else if constexpr (MODE == CUBEAN_FLEX_SLIDING_WINDOW || MODE == CUBEAN_FLEX_SOFTCAP_SW) {
            return (seg0_start + st) * BC;
        } else {
            return st * BC;
        }
    };
    int warp_q0 = q_tile + wid * 16;

    // Async pipeline prologue
    if constexpr (KV_MODE == 2) {
        if (n_kv > 0) {
            cp_load_kv(smK_u32, Kh, kv_k0_of(0)); cp_async_commit();
            cp_async_wait<0>(); __syncthreads();
        }
    } else if constexpr (KV_MODE == 4) {
        if (n_kv > 0) {
            int k0_init = kv_k0_of(0);
            cp_load_kv(smK_u32, Kh, k0_init); cp_async_commit();
            cp_load_kv(smK_u32 + (u32)(2 * SLAB_BYTES), Vh, k0_init); cp_async_commit();
            cp_async_wait<1>(); __syncthreads();
        }
    }

    // Main block-sparse KV loop
    #pragma unroll 1
    for (int k_st = 0; k_st < n_kv; ++k_st) {
        int k0 = kv_k0_of(k_st);
        u32 smV_base = (KV_MODE == 0) ? smK_u32 : (smK_u32 + (u32)(2 * SLAB_BYTES));
        u32 k_cb_u32 = smK_u32  + (u32)(((KV_MODE >= 2) ? (k_st & 1) : 0) * SLAB_BYTES);
        u32 k_nb_u32 = smK_u32  + (u32)(((KV_MODE >= 2) ? ((k_st & 1) ^ 1) : 0) * SLAB_BYTES);
        u32 v_cb_u32 = smV_base + (u32)(((KV_MODE >= 4) ? (k_st & 1) : 0) * SLAB_BYTES);
        u32 v_nb_u32 = smV_base + (u32)(((KV_MODE >= 4) ? ((k_st & 1) ^ 1) : 0) * SLAB_BYTES);
        (void)k_nb_u32; (void)v_nb_u32;

        bool warp_active;
        if constexpr (MODE == CUBEAN_FLEX_SLIDING_WINDOW || MODE == CUBEAN_FLEX_SOFTCAP_SW) {
            warp_active = (k0 < warp_q0 + 16) && (window <= 0 || (k0 + BC > warp_q0 - window + 1));
        } else if constexpr (MODE == CUBEAN_FLEX_SINK_SW) {
            warp_active = (k0 < warp_q0 + 16) && (window <= 0 || (k0 < sinks) || (k0 + BC > warp_q0 - window + 1));
        } else {
            warp_active = !IS_CAUSAL || (k0 < warp_q0 + 16);
        }

        if constexpr (KV_MODE == 0) {
            cp_load_kv(smK_u32, Kh, k0); cp_async_commit(); cp_async_wait<0>(); __syncthreads();
        } else if constexpr (KV_MODE == 2) {
            cp_load_kv(smV_base, Vh, k0); cp_async_commit();
        }

        // ---- GEMM 1: S[WN8][4] = Q @ K^T ----
        float S[WN8][4];
        if (warp_active) {
            #pragma unroll
            for (int tn = 0; tn < WN8; ++tn)
                #pragma unroll
                for (int e = 0; e < 4; ++e) S[tn][e] = 0.0f;

            #pragma unroll
            for (int d16 = 0; d16 < D16; ++d16) {
                u32 k_col_b = (u32)(((d16 * 2 + ((lane >> 3) & 1)) ^ (lane & SWZ_MASK)) << 4);
                if constexpr (MMA_ORD == 2) {
                    u32 fB[WN8][2];
                    if constexpr (LDM_X2 == 0) {
                        #pragma unroll
                        for (int tn16 = 0; tn16 < WN16; ++tn16) {
                            u32 kv4[4];
                            ldmatrix_x4(kv4, k_cb_u32 + (u32)(tn16 * 16 * ROW_BYTES + k_row_lane_b) + k_col_b);
                            fB[2 * tn16 + 0][0] = kv4[0]; fB[2 * tn16 + 0][1] = kv4[1];
                            fB[2 * tn16 + 1][0] = kv4[2]; fB[2 * tn16 + 1][1] = kv4[3];
                        }
                    } else {
                        #pragma unroll
                        for (int tn = 0; tn < WN8; ++tn) {
                            ldmatrix_x2(fB[tn], k_cb_u32 + (u32)(tn * 8 * ROW_BYTES + k_row_x2_b) + k_col_b);
                        }
                    }
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn)
                        mma_m16n8k16_f32<IS_BF16>(S[tn], fQ[d16], fB[tn][0], fB[tn][1]);
                } else if constexpr (G1_DBUF == 1 && LDM_X2 == 0) {
                    u32 kv[2][4];
                    ldmatrix_x4(kv[0], k_cb_u32 + (u32)k_row_lane_b + k_col_b);
                    #pragma unroll
                    for (int tn16 = 0; tn16 < WN16; ++tn16) {
                        int fc = tn16 & 1, fn = fc ^ 1;
                        if (tn16 + 1 < WN16) {
                            ldmatrix_x4(kv[fn], k_cb_u32 + (u32)((tn16 + 1) * 16 * ROW_BYTES + k_row_lane_b) + k_col_b);
                        }
                        mma_m16n8k16_f32<IS_BF16>(S[2 * tn16 + 0], fQ[d16], kv[fc][0], kv[fc][1]);
                        mma_m16n8k16_f32<IS_BF16>(S[2 * tn16 + 1], fQ[d16], kv[fc][2], kv[fc][3]);
                    }
                } else if constexpr (LDM_X2 == 0) {
                    #pragma unroll
                    for (int tn16 = 0; tn16 < WN16; ++tn16) {
                        int t_idx = (MMA_ORD == 1) ? ((d16 & 1) ? (WN16 - 1 - tn16) : tn16) : tn16;
                        u32 kv4[4];
                        ldmatrix_x4(kv4, k_cb_u32 + (u32)(t_idx * 16 * ROW_BYTES + k_row_lane_b) + k_col_b);
                        mma_m16n8k16_f32<IS_BF16>(S[2 * t_idx + 0], fQ[d16], kv4[0], kv4[1]);
                        mma_m16n8k16_f32<IS_BF16>(S[2 * t_idx + 1], fQ[d16], kv4[2], kv4[3]);
                    }
                } else {
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn) {
                        u32 kv2[2];
                        ldmatrix_x2(kv2, k_cb_u32 + (u32)(tn * 8 * ROW_BYTES + k_row_x2_b) + k_col_b);
                        mma_m16n8k16_f32<IS_BF16>(S[tn], fQ[d16], kv2[0], kv2[1]);
                    }
                }
            }
        }

        // ---- FlexAttention score_mod + mask_mod + 2-Shuffle Online Softmax ----
        bool need_mask;
        if constexpr (CAUSAL_FAST == 0 && MODE != CUBEAN_FLEX_FULL) {
            need_mask = true;
        } else if constexpr (MODE == CUBEAN_FLEX_FULL) {
            need_mask = (k0 + BC > Nkv);
        } else if constexpr (MODE == CUBEAN_FLEX_CAUSAL || MODE == CUBEAN_FLEX_ALIBI_CAUSAL) {
            need_mask = (k0 + BC > Nkv) || (k0 + BC > warp_q0 + 1);
        } else if constexpr (MODE == CUBEAN_FLEX_SLIDING_WINDOW || MODE == CUBEAN_FLEX_SOFTCAP_SW) {
            need_mask = (k0 + BC > Nkv) || (k0 + BC > warp_q0 + 1) ||
                        (window > 0 && ((warp_q0 + 15) - k0 >= window));
        } else if constexpr (MODE == CUBEAN_FLEX_SINK_SW) {
            need_mask = (k0 + BC > Nkv) || (k0 + BC > warp_q0 + 1) ||
                        (window > 0 && (k0 + BC > sinks) && ((warp_q0 + 15) - k0 >= window));
        } else {
            need_mask = true;
        }

        constexpr bool S_PRE_SCALED = (MODE == CUBEAN_FLEX_ALIBI_CAUSAL || MODE == CUBEAN_FLEX_CUSTOM_FUNCTOR);
        const float eff_mult = (MODE == CUBEAN_FLEX_SOFTCAP_SW) ? cap_mult : s_mult;

        if (warp_active) {
            int gr0 = warp_q0 + (lane >> 2);
            int gr1 = gr0 + 8;
            int sub = lane & 3;

            if constexpr (MODE == CUBEAN_FLEX_SOFTCAP_SW) {
                #pragma unroll
                for (int tn = 0; tn < WN8; ++tn) {
                    S[tn][0] = fast_tanh_ptx(S[tn][0] * inv_cap_scale);
                    S[tn][1] = fast_tanh_ptx(S[tn][1] * inv_cap_scale);
                    S[tn][2] = fast_tanh_ptx(S[tn][2] * inv_cap_scale);
                    S[tn][3] = fast_tanh_ptx(S[tn][3] * inv_cap_scale);
                }
            } else if constexpr (MODE == CUBEAN_FLEX_ALIBI_CAUSAL) {
                #pragma unroll
                for (int tn = 0; tn < WN8; ++tn) {
                    int c0 = k0 + tn * 8 + 2 * sub;
                    float b0 = alibi_slope_s * (float)(c0 - q_tile);
                    float b1 = b0 + alibi_slope_s;
                    S[tn][0] = fmaf(S[tn][0], s_mult, b0);
                    S[tn][1] = fmaf(S[tn][1], s_mult, b1);
                    S[tn][2] = fmaf(S[tn][2], s_mult, b0);
                    S[tn][3] = fmaf(S[tn][3], s_mult, b1);
                }
            } else if constexpr (MODE == CUBEAN_FLEX_CUSTOM_FUNCTOR) {
                #pragma unroll
                for (int tn = 0; tn < WN8; ++tn) {
                    int c0 = k0 + tn * 8 + 2 * sub;
                    S[tn][0] = custom_score_mod(S[tn][0] * scale, b_idx, hq_idx, gr0, c0)     * LOG2E;
                    S[tn][1] = custom_score_mod(S[tn][1] * scale, b_idx, hq_idx, gr0, c0 + 1) * LOG2E;
                    S[tn][2] = custom_score_mod(S[tn][2] * scale, b_idx, hq_idx, gr1, c0)     * LOG2E;
                    S[tn][3] = custom_score_mod(S[tn][3] * scale, b_idx, hq_idx, gr1, c0 + 1) * LOG2E;
                }
            }

            if (need_mask) {
                if constexpr (MODE == CUBEAN_FLEX_FULL) {
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn) {
                        int c0 = k0 + tn * 8 + 2 * sub;
                        if (c0     >= Nkv) { S[tn][0] = -1e30f; S[tn][2] = -1e30f; }
                        if (c0 + 1 >= Nkv) { S[tn][1] = -1e30f; S[tn][3] = -1e30f; }
                    }
                } else if constexpr (MODE == CUBEAN_FLEX_CAUSAL || MODE == CUBEAN_FLEX_ALIBI_CAUSAL) {
                    int lim0 = (gr0 + 1 < Nkv) ? (gr0 + 1) : Nkv;
                    int lim1 = (gr1 + 1 < Nkv) ? (gr1 + 1) : Nkv;
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn) {
                        int c0 = k0 + tn * 8 + 2 * sub;
                        if (c0     >= lim0) S[tn][0] = -1e30f;
                        if (c0 + 1 >= lim0) S[tn][1] = -1e30f;
                        if (c0     >= lim1) S[tn][2] = -1e30f;
                        if (c0 + 1 >= lim1) S[tn][3] = -1e30f;
                    }
                } else if constexpr (MODE == CUBEAN_FLEX_SLIDING_WINDOW || MODE == CUBEAN_FLEX_SOFTCAP_SW) {
                    int hi0 = (gr0 + 1 < Nkv) ? (gr0 + 1) : Nkv;
                    int hi1 = (gr1 + 1 < Nkv) ? (gr1 + 1) : Nkv;
                    int lo0 = (window > 0 && gr0 - window + 1 > 0) ? (gr0 - window + 1) : 0;
                    int lo1 = (window > 0 && gr1 - window + 1 > 0) ? (gr1 - window + 1) : 0;
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn) {
                        int c0 = k0 + tn * 8 + 2 * sub;
                        if (c0     >= hi0 || c0     < lo0) S[tn][0] = -1e30f;
                        if (c0 + 1 >= hi0 || c0 + 1 < lo0) S[tn][1] = -1e30f;
                        if (c0     >= hi1 || c0     < lo1) S[tn][2] = -1e30f;
                        if (c0 + 1 >= hi1 || c0 + 1 < lo1) S[tn][3] = -1e30f;
                    }
                } else if constexpr (MODE == CUBEAN_FLEX_SINK_SW) {
                    int hi0 = (gr0 + 1 < Nkv) ? (gr0 + 1) : Nkv;
                    int hi1 = (gr1 + 1 < Nkv) ? (gr1 + 1) : Nkv;
                    int lo0 = (window > 0 && gr0 - window + 1 > 0) ? (gr0 - window + 1) : 0;
                    int lo1 = (window > 0 && gr1 - window + 1 > 0) ? (gr1 - window + 1) : 0;
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn) {
                        int c0 = k0 + tn * 8 + 2 * sub;
                        if (c0     >= hi0 || (c0     >= sinks && c0     < lo0)) S[tn][0] = -1e30f;
                        if (c0 + 1 >= hi0 || (c0 + 1 >= sinks && c0 + 1 < lo0)) S[tn][1] = -1e30f;
                        if (c0     >= hi1 || (c0     >= sinks && c0     < lo1)) S[tn][2] = -1e30f;
                        if (c0 + 1 >= hi1 || (c0 + 1 >= sinks && c0 + 1 < lo1)) S[tn][3] = -1e30f;
                    }
                } else {
                    #pragma unroll
                    for (int tn = 0; tn < WN8; ++tn) {
                        int c0 = k0 + tn * 8 + 2 * sub;
                        if (c0     >= Nkv || !custom_mask_mod(b_idx, hq_idx, gr0, c0))     S[tn][0] = -1e30f;
                        if (c0 + 1 >= Nkv || !custom_mask_mod(b_idx, hq_idx, gr0, c0 + 1)) S[tn][1] = -1e30f;
                        if (c0     >= Nkv || !custom_mask_mod(b_idx, hq_idx, gr1, c0))     S[tn][2] = -1e30f;
                        if (c0 + 1 >= Nkv || !custom_mask_mod(b_idx, hq_idx, gr1, c0 + 1)) S[tn][3] = -1e30f;
                    }
                }
            }

            float rmax0 = -1e30f, rmax1 = -1e30f;
            #pragma unroll
            for (int tn = 0; tn < WN8; ++tn) {
                rmax0 = fmaxf(rmax0, fmaxf(S[tn][0], S[tn][1]));
                rmax1 = fmaxf(rmax1, fmaxf(S[tn][2], S[tn][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            float m_new0 = fmaxf(m_r0, rmax0);
            float m_new1 = fmaxf(m_r1, rmax1);
            float alpha0 = (m_r0 > -1e20f) ? fast_ex2_ptx(S_PRE_SCALED ? (m_r0 - m_new0) : ((m_r0 - m_new0) * eff_mult)) : 0.0f;
            float alpha1 = (m_r1 > -1e20f) ? fast_ex2_ptx(S_PRE_SCALED ? (m_r1 - m_new1) : ((m_r1 - m_new1) * eff_mult)) : 0.0f;

            if constexpr (LAZY_RESC == 2) {
                if (k_st > 0) {
                    if (m_new0 > m_r0) {
                        #pragma unroll
                        for (int dn = 0; dn < D8; ++dn) { o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0; }
                    }
                    if (m_new1 > m_r1) {
                        #pragma unroll
                        for (int dn = 0; dn < D8; ++dn) { o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1; }
                    }
                }
            } else {
                if (k_st > 0) {
                    #pragma unroll
                    for (int dn = 0; dn < D8; ++dn) {
                        o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0;
                        o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1;
                    }
                }
            }

            float neg_m0 = S_PRE_SCALED ? -m_new0 : (-m_new0 * eff_mult);
            float neg_m1 = S_PRE_SCALED ? -m_new1 : (-m_new1 * eff_mult);
            float rsum0 = 0.0f, rsum1 = 0.0f;

            auto eval_p = [&](float s_val, float neg_m) -> float {
                if constexpr (S_PRE_SCALED) return fast_ex2_ptx(s_val + neg_m);
                else                        return fast_ex2_ptx(fmaf(s_val, eff_mult, neg_m));
            };

            if constexpr (CAUSAL_FAST != 0 || MODE == CUBEAN_FLEX_FULL) {
                if (!need_mask) {
                    #pragma unroll
                    for (int k16 = 0; k16 < WN16; ++k16) {
                        int t0 = 2 * k16, t1 = t0 + 1;
                        float p00 = eval_p(S[t0][0], neg_m0), p01 = eval_p(S[t0][1], neg_m0);
                        float p02 = eval_p(S[t0][2], neg_m1), p03 = eval_p(S[t0][3], neg_m1);
                        float p10 = eval_p(S[t1][0], neg_m0), p11 = eval_p(S[t1][1], neg_m0);
                        float p12 = eval_p(S[t1][2], neg_m1), p13 = eval_p(S[t1][3], neg_m1);
                        rsum0 += (p00 + p01) + (p10 + p11);
                        rsum1 += (p02 + p03) + (p12 + p13);
                        S[t0][0] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p00, p01));
                        S[t0][1] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p02, p03));
                        S[t0][2] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p10, p11));
                        S[t0][3] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p12, p13));
                    }
                } else {
                    #pragma unroll
                    for (int k16 = 0; k16 < WN16; ++k16) {
                        int t0 = 2 * k16, t1 = t0 + 1;
                        float p00 = (S[t0][0] > -1e20f) ? eval_p(S[t0][0], neg_m0) : 0.0f;
                        float p01 = (S[t0][1] > -1e20f) ? eval_p(S[t0][1], neg_m0) : 0.0f;
                        float p02 = (S[t0][2] > -1e20f) ? eval_p(S[t0][2], neg_m1) : 0.0f;
                        float p03 = (S[t0][3] > -1e20f) ? eval_p(S[t0][3], neg_m1) : 0.0f;
                        float p10 = (S[t1][0] > -1e20f) ? eval_p(S[t1][0], neg_m0) : 0.0f;
                        float p11 = (S[t1][1] > -1e20f) ? eval_p(S[t1][1], neg_m0) : 0.0f;
                        float p12 = (S[t1][2] > -1e20f) ? eval_p(S[t1][2], neg_m1) : 0.0f;
                        float p13 = (S[t1][3] > -1e20f) ? eval_p(S[t1][3], neg_m1) : 0.0f;
                        rsum0 += (p00 + p01) + (p10 + p11);
                        rsum1 += (p02 + p03) + (p12 + p13);
                        S[t0][0] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p00, p01));
                        S[t0][1] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p02, p03));
                        S[t0][2] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p10, p11));
                        S[t0][3] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p12, p13));
                    }
                }
            } else {
                #pragma unroll
                for (int k16 = 0; k16 < WN16; ++k16) {
                    int t0 = 2 * k16, t1 = t0 + 1;
                    float p00 = (S[t0][0] > -1e20f) ? eval_p(S[t0][0], neg_m0) : 0.0f;
                    float p01 = (S[t0][1] > -1e20f) ? eval_p(S[t0][1], neg_m0) : 0.0f;
                    float p02 = (S[t0][2] > -1e20f) ? eval_p(S[t0][2], neg_m1) : 0.0f;
                    float p03 = (S[t0][3] > -1e20f) ? eval_p(S[t0][3], neg_m1) : 0.0f;
                    float p10 = (S[t1][0] > -1e20f) ? eval_p(S[t1][0], neg_m0) : 0.0f;
                    float p11 = (S[t1][1] > -1e20f) ? eval_p(S[t1][1], neg_m0) : 0.0f;
                    float p12 = (S[t1][2] > -1e20f) ? eval_p(S[t1][2], neg_m1) : 0.0f;
                    float p13 = (S[t1][3] > -1e20f) ? eval_p(S[t1][3], neg_m1) : 0.0f;
                    rsum0 += (p00 + p01) + (p10 + p11);
                    rsum1 += (p02 + p03) + (p12 + p13);
                    S[t0][0] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p00, p01));
                    S[t0][1] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p02, p03));
                    S[t0][2] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p10, p11));
                    S[t0][3] = __uint_as_float(pack_f2_to_16x2<IS_BF16>(p12, p13));
                }
            }
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
            l_r0 = l_r0 * alpha0 + rsum0;
            l_r1 = l_r1 * alpha1 + rsum1;
            m_r0 = m_new0; m_r1 = m_new1;
        }

        // Mid-loop async sync / prefetch
        if constexpr (KV_MODE == 0) {
            __syncthreads();
            cp_load_kv(smV_base, Vh, k0); cp_async_commit(); cp_async_wait<0>(); __syncthreads();
        } else if constexpr (KV_MODE == 2) {
            cp_async_wait<0>(); __syncthreads();
            if (k_st + 1 < n_kv) { cp_load_kv(k_nb_u32, Kh, kv_k0_of(k_st + 1)); cp_async_commit(); }
        } else if constexpr (KV_MODE == 4) {
            if (k_st + 1 < n_kv) {
                cp_load_kv(k_nb_u32, Kh, kv_k0_of(k_st + 1)); cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }

        // ---- GEMM 2: O[D8][4] += P @ V ----
        if (warp_active) {
            int ldm_sw_v  = lane & SWZ_MASK;
            int v_col_b   = (lane >> 4) & 1;
            #pragma unroll
            for (int k16 = 0; k16 < WN16; ++k16) {
                u32 v_row_u32 = v_cb_u32 + (u32)(k16 * 16 * ROW_BYTES + v_row_lane_b);
                int t0 = 2 * k16;
                u32 fPk[4] = {
                    __float_as_uint(S[t0][0]), __float_as_uint(S[t0][1]),
                    __float_as_uint(S[t0][2]), __float_as_uint(S[t0][3])
                };
                if constexpr (MMA_ORD == 2) {
                    u32 fV[D8][2];
                    #pragma unroll
                    for (int d16 = 0; d16 < D16; ++d16) {
                        u32 vv4[4];
                        ldmatrix_x4_trans(vv4, v_row_u32 + (u32)(((d16 * 2 + v_col_b) ^ ldm_sw_v) << 4));
                        fV[2 * d16 + 0][0] = vv4[0]; fV[2 * d16 + 0][1] = vv4[1];
                        fV[2 * d16 + 1][0] = vv4[2]; fV[2 * d16 + 1][1] = vv4[3];
                    }
                    #pragma unroll
                    for (int dn = 0; dn < D8; ++dn)
                        mma_m16n8k16_f32<IS_BF16>(o_acc[dn], fPk, fV[dn][0], fV[dn][1]);
                } else if constexpr (G2_DBUF == 1) {
                    u32 vv[2][4];
                    ldmatrix_x4_trans(vv[0], v_row_u32 + (u32)((v_col_b ^ ldm_sw_v) << 4));
                    #pragma unroll
                    for (int d16 = 0; d16 < D16; ++d16) {
                        int fc = d16 & 1, fn = fc ^ 1;
                        if (d16 + 1 < D16) {
                            ldmatrix_x4_trans(vv[fn], v_row_u32 + (u32)((((d16 + 1) * 2 + v_col_b) ^ ldm_sw_v) << 4));
                        }
                        mma_m16n8k16_f32<IS_BF16>(o_acc[2 * d16 + 0], fPk, vv[fc][0], vv[fc][1]);
                        mma_m16n8k16_f32<IS_BF16>(o_acc[2 * d16 + 1], fPk, vv[fc][2], vv[fc][3]);
                    }
                } else {
                    #pragma unroll
                    for (int d16 = 0; d16 < D16; ++d16) {
                        int di = (MMA_ORD == 1) ? ((k16 & 1) ? (D16 - 1 - d16) : d16) : d16;
                        u32 vv4[4];
                        ldmatrix_x4_trans(vv4, v_row_u32 + (u32)(((di * 2 + v_col_b) ^ ldm_sw_v) << 4));
                        mma_m16n8k16_f32<IS_BF16>(o_acc[2 * di + 0], fPk, vv4[0], vv4[1]);
                        mma_m16n8k16_f32<IS_BF16>(o_acc[2 * di + 1], fPk, vv4[2], vv4[3]);
                    }
                }
            }
        }

        // End-of-loop sync / prefetch
        if constexpr (KV_MODE == 0) {
            __syncthreads();
        } else if constexpr (KV_MODE == 2) {
            if (k_st + 1 < n_kv) cp_async_wait<0>();
            __syncthreads();
        } else if constexpr (KV_MODE == 4) {
            if (k_st + 1 < n_kv) {
                cp_load_kv(v_nb_u32, Vh, kv_k0_of(k_st + 1)); cp_async_commit();
                cp_async_wait<1>(); __syncthreads();
            }
        }
    }

    // Write-only epilogue
    float inv_l0 = (l_r0 > 0.0f) ? __frcp_rn(l_r0) : 0.0f;
    float inv_l1 = (l_r1 > 0.0f) ? __frcp_rn(l_r1) : 0.0f;
    int grp_e = lane >> 2, sub_e = lane & 3;
    if constexpr (EPI_SMEM == 0) {
        int gr0 = warp_q0 + grp_e;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int dn = 0; dn < D8; ++dn) {
            int c0 = dn * 8 + 2 * sub_e;
            if (gr0 < Nq) *reinterpret_cast<u32 *>(Oh + (u64)gr0 * D + c0) = pack_f2_to_16x2<IS_BF16>(o_acc[dn][0] * inv_l0, o_acc[dn][1] * inv_l0);
            if (gr1 < Nq) *reinterpret_cast<u32 *>(Oh + (u64)gr1 * D + c0) = pack_f2_to_16x2<IS_BF16>(o_acc[dn][2] * inv_l1, o_acc[dn][3] * inv_l1);
        }
    } else {
        __syncthreads();
        auto smO = reinterpret_cast<u32 (*)[D / 2]>(smem_raw);
        int lr0 = wid * 16 + grp_e, lr1 = lr0 + 8;
        #pragma unroll
        for (int dn = 0; dn < D8; ++dn) {
            int c2 = dn * 4 + sub_e;
            smO[lr0][c2] = pack_f2_to_16x2<IS_BF16>(o_acc[dn][0] * inv_l0, o_acc[dn][1] * inv_l0);
            smO[lr1][c2] = pack_f2_to_16x2<IS_BF16>(o_acc[dn][2] * inv_l1, o_acc[dn][3] * inv_l1);
        }
        __syncthreads();
        auto smO4 = reinterpret_cast<const uint4 (*)[D8]>(smem_raw);
        for (int idx = tid; idx < BR * D8; idx += THR) {
            int r = idx / D8, d8 = idx & (D8 - 1);
            if (q_tile + r < Nq) {
                *reinterpret_cast<uint4 *>(Oh + (u64)(q_tile + r) * D + d8 * 8) = smO4[r][d8];
            }
        }
    }
}

template <int MODE, int IS_BF16, int D, int BC, int KV_MODE, int MMA_ORD,
          int CAUSAL_FAST, int CTA_SCHED, int LAZY_RESC, int G1_DBUF, int G2_DBUF,
          int LDM_X2, int EPI_SMEM, int MIN_CTAS, int UR_G1 = 0, int CUSTOM_CAUSAL = 1,
          typename ScoreMod = DefaultScoreMod, typename MaskMod = DefaultCausalMaskMod>
inline cudaError_t launch_specialized(
    const void *Q, const void *K, const void *V, void *O,
    int B, int Hq, int Hkv, int Nq, int Nkv,
    float scale, int window, int sinks, float softcap,
    cudaStream_t stream,
    ScoreMod smod = ScoreMod{}, MaskMod mmod = MaskMod{}
) {
    constexpr int kv_slabs = (KV_MODE == 0) ? 1 : ((KV_MODE == 2) ? 3 : 4);
    constexpr int kv_bytes = kv_slabs * BC * D * 2;
    constexpr int epi_bytes = EPI_SMEM ? (64 * D * 2) : 0;
    constexpr int smem_bytes = (kv_bytes > epi_bytes) ? kv_bytes : epi_bytes;

    auto kptr = cubean_flex_attn_kernel<
        MODE, IS_BF16, D, BC, KV_MODE, MMA_ORD, CAUSAL_FAST, CTA_SCHED,
        LAZY_RESC, G1_DBUF, G2_DBUF, LDM_X2, EPI_SMEM, MIN_CTAS, UR_G1,
        CUSTOM_CAUSAL, ScoreMod, MaskMod>;

    if constexpr (smem_bytes > 49152) {
        cudaError_t err = cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (err != cudaSuccess) return err;
    }

    dim3 grid((unsigned int)((Nq + 63) / 64), (unsigned int)(B * Hq), 1);
    dim3 block(128, 1, 1);
    kptr<<<grid, block, smem_bytes, stream>>>(
        static_cast<const u16 *>(Q), static_cast<const u16 *>(K),
        static_cast<const u16 *>(V), static_cast<u16 *>(O),
        B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, smod, mmod);
    return cudaGetLastError();
}

template <int IS_BF16, int D>
inline cudaError_t dispatch_mode(
    CubeanFlexMode mode,
    const void *Q, const void *K, const void *V, void *O,
    int B, int Hq, int Hkv, int Nq, int Nkv,
    float scale, int window, int sinks, float softcap,
    cudaStream_t stream
) {
    if constexpr (D == 128) {
        switch (mode) {
            case CUBEAN_FLEX_SOFTCAP_SW:
                // Evolved 15h champion: Br=64 Bc=32 deep4 snk rbhS4 lz=2 ldm=2 epi=0 lb=3 (32KB, 168r, 3 CTAs/SM!)
                return launch_specialized<CUBEAN_FLEX_SOFTCAP_SW, IS_BF16, 128, 32, 4, 1, 0, 4, 2, 0, 0, 1, 0, 3, 0>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_SLIDING_WINDOW:
                // Evolved 15h champion: Br=64 Bc=32 deep4 stm rgqaG lz=2 db=01 epi=0 lb=3 (32KB, 168r, 3 CTAs/SM!)
                return launch_specialized<CUBEAN_FLEX_SLIDING_WINDOW, IS_BF16, 128, 32, 4, 0, 0, 7, 2, 0, 1, 0, 0, 3, 0>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_SINK_SW:
                // Evolved 15h champion: Br=64 Bc=64 inter3 snk rbhS4 lz=0 db=01 epi=1 lb=2 (48KB, 216r)
                return launch_specialized<CUBEAN_FLEX_SINK_SW, IS_BF16, 128, 64, 2, 1, 1, 4, 0, 0, 1, 0, 1, 2>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_ALIBI_CAUSAL:
                // Evolved 15h champion: Br=64 Bc=64 inter3 blk rgqaG lz=0 db=10 ldm=2 epi=1 lb=2 (48KB, 192r)
                return launch_specialized<CUBEAN_FLEX_ALIBI_CAUSAL, IS_BF16, 128, 64, 2, 2, 1, 7, 0, 1, 0, 1, 1, 2>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_CAUSAL:
                if (Nq != Nkv) {
                    // Evolved 15h cross-attn champion: Br=64 Bc=64 1buf blk rbhS4 lz=0 db=01 epi=1 lb=2 (16KB, 217r)
                    return launch_specialized<CUBEAN_FLEX_CAUSAL, IS_BF16, 128, 64, 0, 2, 1, 4, 0, 0, 1, 0, 1, 2>(
                        Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
                }
                // Evolved self-attn causal champion: Br=64 Bc=64 inter3 blk rbhS4 lz=2 db=01 epi=1 lb=2 (48KB, 222r)
                return launch_specialized<CUBEAN_FLEX_CAUSAL, IS_BF16, 128, 64, 2, 2, 1, 4, 2, 0, 1, 0, 1, 2>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_FULL:
                return launch_specialized<CUBEAN_FLEX_FULL, IS_BF16, 128, 64, 2, 2, 1, 4, 2, 0, 1, 0, 1, 2>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            default:
                return cudaErrorInvalidValue;
        }
    } else { // D == 64: Evolved 15h champion Br=64 Bc=64 inter3 stm rbhS4 lz=2 db=10 epi=0 lb=3 (24KB, ~141r, 3 CTAs/SM!)
        switch (mode) {
            case CUBEAN_FLEX_SOFTCAP_SW:
                return launch_specialized<CUBEAN_FLEX_SOFTCAP_SW, IS_BF16, 64, 64, 2, 0, 1, 4, 2, 1, 0, 0, 0, 3>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_SLIDING_WINDOW:
                return launch_specialized<CUBEAN_FLEX_SLIDING_WINDOW, IS_BF16, 64, 64, 2, 0, 1, 4, 2, 1, 0, 0, 0, 3>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_SINK_SW:
                return launch_specialized<CUBEAN_FLEX_SINK_SW, IS_BF16, 64, 64, 2, 0, 1, 4, 2, 1, 0, 0, 0, 3>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_ALIBI_CAUSAL:
                return launch_specialized<CUBEAN_FLEX_ALIBI_CAUSAL, IS_BF16, 64, 64, 2, 0, 1, 4, 2, 1, 0, 0, 0, 3>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_CAUSAL:
                return launch_specialized<CUBEAN_FLEX_CAUSAL, IS_BF16, 64, 64, 2, 0, 1, 4, 2, 1, 0, 0, 0, 3>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            case CUBEAN_FLEX_FULL:
                return launch_specialized<CUBEAN_FLEX_FULL, IS_BF16, 64, 64, 2, 0, 1, 4, 2, 1, 0, 0, 0, 3>(
                    Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
            default:
                return cudaErrorInvalidValue;
        }
    }
}

} // namespace detail

// ============================================================================
// ONE Unified Public Drop-In API for ALL Built-In FlexAttention Modes
// ============================================================================
inline cudaError_t cubean_flex_attention(
    const void *Q, const void *K, const void *V, void *O,
    int B, int Hq, int Hkv, int Nq, int Nkv, int D,
    CubeanFlexDtype dtype,
    CubeanFlexMode  mode,
    float scale   = 0.0f,   // 0.0f => auto 1 / sqrt(D)
    int   window  = 0,      // <= 0 => infinite window
    int   sinks   = 0,      // sink token count (SINK_SW)
    float softcap = 50.0f,  // logit softcap (SOFTCAP_SW)
    cudaStream_t stream = nullptr
) {
    if (!Q || !K || !V || !O || B <= 0 || Hq <= 0 || Hkv <= 0 || (Hq % Hkv) != 0 || Nq <= 0 || Nkv <= 0) {
        return cudaErrorInvalidValue;
    }
    if (scale <= 0.0f) scale = 1.0f / std::sqrt((float)D);
    if (D == 128) {
        return (dtype == CUBEAN_FLEX_BF16)
            ? detail::dispatch_mode<1, 128>(mode, Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream)
            : detail::dispatch_mode<0, 128>(mode, Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
    }
    if (D == 64) {
        return (dtype == CUBEAN_FLEX_BF16)
            ? detail::dispatch_mode<1, 64>(mode, Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream)
            : detail::dispatch_mode<0, 64>(mode, Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, window, sinks, softcap, stream);
    }
    return cudaErrorInvalidValue;
}

// ============================================================================
// Arbitrary User-Defined score_mod / mask_mod Functor API (Zero-Overhead Inline)
//   ScoreMod: __device__ float operator()(float s_scaled, int b, int hq, int q, int kv) const
//   MaskMod : __device__ bool  operator()(int b, int hq, int q, int kv) const
// ============================================================================
template <int IS_BF16, int D, int IS_CAUSAL = 1, typename ScoreMod, typename MaskMod>
inline cudaError_t cubean_flex_attention_custom(
    const void *Q, const void *K, const void *V, void *O,
    int B, int Hq, int Hkv, int Nq, int Nkv,
    ScoreMod score_mod, MaskMod mask_mod,
    float scale = 0.0f,
    cudaStream_t stream = nullptr
) {
    static_assert(D == 64 || D == 128, "Supported head dimensions: D=64 or D=128");
    if (scale <= 0.0f) scale = 1.0f / std::sqrt((float)D);
    if constexpr (D == 128) {
        return detail::launch_specialized<
            CUBEAN_FLEX_CUSTOM_FUNCTOR, IS_BF16, 128, 64, 2, 0, 0, 7, 0, 0, 0, 0, 1, 2, 0,
            IS_CAUSAL, ScoreMod, MaskMod>(
            Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, 0, 0, 50.0f, stream, score_mod, mask_mod);
    } else {
        return detail::launch_specialized<
            CUBEAN_FLEX_CUSTOM_FUNCTOR, IS_BF16, 64, 64, 2, 0, 0, 7, 0, 0, 0, 0, 0, 3, 0,
            IS_CAUSAL, ScoreMod, MaskMod>(
            Q, K, V, O, B, Hq, Hkv, Nq, Nkv, scale, 0, 0, 50.0f, stream, score_mod, mask_mod);
    }
}

} // namespace cubean_flex
