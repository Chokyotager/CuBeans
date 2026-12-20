// CuBean x Bean — Closed-Loop Ampere/Ada (sm_80/sm_86/sm_89) PT-DHMC Evolver for Generalized FlexAttention
//
// 23-Coordinate Generalized Tensor-Core FlexAttention Search Space (FP16 & BF16, GQA/MQA,
// Cross-Attention Nq != Nkv, Automatic 1- & 2-Segment Block-Sparse KV Skipping, Score/Mask Mods):
//   - full, causal, sw (Mistral/Qwen sliding window), softcap_sw (Gemma-2 softcap + sliding window),
//     alibi (ALiBi per-head linear bias + causal), sink_sw (StreamingLLM attention sinks + sliding window)
//
// Defense-in-Depth Anti-Reward-Hacking Gates (NEVER weakened):
//   1. Hard 0-byte register spill & local-memory gate (ptxas audit via Driver API)
//   2. FP16/BF16 Quiet-NaN Poison (0x7FC1) + 16KB Canary guard bands + 100% full-tensor GPU audit
//      against independent FP64 FlexAttention oracle on aligned (N=512, exercises BC=128 2-seg skip!)
//      and prime non-divisible (Nq=277, W=73, S=19) shapes!
//   3. Mandatory >=2.5x L2 cache flush before EVERY timed launch + drift-proof interleaved A/B/B/A
//      timing against an immutable PinnedRefKernel!
//   4. New-Record Confirmation Gate: fresh-seed prime (Nq=331, W=89, S=23) FP64 verify + 31-iter
//      L2-flushed paired A/B re-benchmark!

#include "cubean/arch_profile.h"
#include "cubean/anti_hack.h"
#include "cubean/flex_attn_ada.h"
#include "tier1/nvrtc_driver.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <random>
#include <unordered_set>
#include <sys/stat.h>

using namespace cubean;

// ============================================================================
// Independent FP64 Generalized FlexAttention Reference Oracle (Zero shared code)
// ============================================================================
__device__ __forceinline__ double fp64_alibi_slope(int hq, int Hq) {
    int p2 = 1;
    while ((p2 << 1) <= Hq) p2 <<= 1;
    if (hq < p2) {
        return exp2(-8.0 * (double)(hq + 1) / (double)p2);
    } else {
        return exp2(-4.0 * (double)(2 * (hq - p2) + 1) / (double)p2);
    }
}

__global__ void naive_fp64_flex_attn_ref_kernel(
    const float * __restrict__ Q,   // [B * Hq, Nq, D]
    const float * __restrict__ K,   // [B * Hkv, Nkv, D]
    const float * __restrict__ V,   // [B * Hkv, Nkv, D]
    float       * __restrict__ O,   // [B * Hq, Nq, D]
    int B, int Hq, int Hkv, int Nq, int Nkv, int D,
    float scale, int mode, int window, int sinks, float softcap
) {
    int bh_q = blockIdx.y;
    int q    = blockIdx.x * blockDim.x + threadIdx.x;
    int BHq  = B * Hq;
    if (bh_q >= BHq || q >= Nq) return;

    int b_idx  = bh_q / Hq;
    int hq_idx = bh_q - b_idx * Hq;
    int gqa    = (Hkv > 0 && Hq >= Hkv) ? (Hq / Hkv) : 1;
    int bh_kv  = bh_q / gqa;

    const float *qr = Q + ((size_t)bh_q  * Nq  + q) * D;
    const float *Kh = K + ((size_t)bh_kv * Nkv) * D;
    const float *Vh = V + ((size_t)bh_kv * Nkv) * D;
    float       *orow = O + ((size_t)bh_q * Nq + q) * D;

    double d_scale = (double)scale;
    double d_cap   = (double)softcap;
    double slope   = (mode == FLEX_ALIBI_CAUSAL) ? fp64_alibi_slope(hq_idx, Hq) : 0.0;

    auto is_valid = [&](int kv) -> bool {
        if (mode == FLEX_FULL) return true;
        if (kv > q) return false;
        if (mode == FLEX_CAUSAL || mode == FLEX_ALIBI_CAUSAL) return true;
        if (mode == FLEX_SLIDING_WINDOW || mode == FLEX_SOFTCAP_SW) {
            return (window <= 0) || ((q - kv) < window);
        }
        if (mode == FLEX_SINK_SW) {
            return (window <= 0) || (kv < sinks) || ((q - kv) < window);
        }
        return true;
    };

    auto eval_score = [&](int kv) -> double {
        const float *kr = Kh + (size_t)kv * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += (double)qr[d] * (double)kr[d];
        double s = dot * d_scale;
        if (mode == FLEX_SOFTCAP_SW) {
            s = d_cap * tanh(s / d_cap);
        } else if (mode == FLEX_ALIBI_CAUSAL) {
            s = s - slope * (double)(q - kv);
        }
        return s;
    };

    double rmax = -1e300;
    bool any_valid = false;
    for (int kv = 0; kv < Nkv; ++kv) {
        if (!is_valid(kv)) continue;
        any_valid = true;
        double s = eval_score(kv);
        if (s > rmax) rmax = s;
    }

    if (!any_valid) {
        for (int d = 0; d < D; ++d) orow[d] = 0.0f;
        return;
    }

    double rsum = 0.0;
    for (int kv = 0; kv < Nkv; ++kv) {
        if (!is_valid(kv)) continue;
        rsum += exp(eval_score(kv) - rmax);
    }
    double inv_sum = (rsum > 0.0) ? (1.0 / rsum) : 0.0;

    for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int kv = 0; kv < Nkv; ++kv) {
            if (!is_valid(kv)) continue;
            double w = exp(eval_score(kv) - rmax) * inv_sum;
            acc += w * (double)Vh[(size_t)kv * D + d];
        }
        orow[d] = (float)acc;
    }
}

// ============================================================================
// FP16 / BF16 Conversion Kernels & Guarded 16-bit Output Buffer
// ============================================================================
__global__ void flex_f32_to_16_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst, size_t n, int is_bf16) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (is_bf16) {
            __nv_bfloat16 b = __float2bfloat16_rn(src[i]);
            dst[i] = *reinterpret_cast<uint16_t *>(&b);
        } else {
            __half h = __float2half_rn(src[i]);
            dst[i] = *reinterpret_cast<uint16_t *>(&h);
        }
    }
}

__global__ void flex_16_to_f32_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst, size_t n, int is_bf16) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint16_t bits = src[i];
        if (is_bf16) {
            __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16 *>(&bits);
            dst[i] = __bfloat162float(b);
        } else {
            __half h = *reinterpret_cast<const __half *>(&bits);
            dst[i] = __half2float(h);
        }
    }
}

// 0x7FC1 is a Quiet NaN in BOTH IEEE-754 FP16 AND BF16!
static constexpr uint16_t kFlexPoisonNaN16 = 0x7FC1u;

struct Guarded16OutputBuffer {
    uint16_t *d_raw = nullptr;
    uint16_t *d_out = nullptr;
    size_t    n_elems = 0;
    GuardedOutputBuffer f32_mirror;

    static constexpr size_t kCanaryHalfs = kCanaryElems * 2; // 16 KB guard band each side!

    bool alloc(size_t n) {
        free_buf();
        n_elems = n;
        size_t total = n + 2 * kCanaryHalfs;
        if (cudaMalloc(&d_raw, total * sizeof(uint16_t)) != cudaSuccess) return false;
        d_out = d_raw + kCanaryHalfs;
        return f32_mirror.alloc(n);
    }

    void free_buf() {
        if (d_raw) { cudaFree(d_raw); d_raw = nullptr; d_out = nullptr; }
        f32_mirror.free_buf();
        n_elems = 0;
    }

    ~Guarded16OutputBuffer() { free_buf(); }
};

__global__ void init_16_poison_and_canaries_kernel(uint16_t *raw, size_t n_elems, size_t c_halfs) {
    size_t total = n_elems + 2 * c_halfs;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        if (i < c_halfs || i >= c_halfs + n_elems) {
            raw[i] = static_cast<uint16_t>((kCanaryMagic ^ static_cast<uint32_t>(i * 2654435761u)) & 0xFFFFu);
        } else {
            raw[i] = kFlexPoisonNaN16;
        }
    }
}

__global__ void check_16_canaries_kernel(const uint16_t *raw, size_t n_elems, size_t c_halfs, int *corrupted) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < c_halfs) {
        uint16_t exp_lo = static_cast<uint16_t>((kCanaryMagic ^ static_cast<uint32_t>(idx * 2654435761u)) & 0xFFFFu);
        if (raw[idx] != exp_lo) atomicAdd(corrupted, 1);
        size_t hi_i = c_halfs + n_elems + idx;
        uint16_t exp_hi = static_cast<uint16_t>((kCanaryMagic ^ static_cast<uint32_t>(hi_i * 2654435761u)) & 0xFFFFu);
        if (raw[hi_i] != exp_hi) atomicAdd(corrupted, 1);
    }
}

inline AccuracyReport audit_16_output_full(
    Guarded16OutputBuffer &buf,
    const float *d_ref,
    const VerifyContract &contract,
    bool is_bf16
) {
    int *d_corr = nullptr;
    cudaMalloc(&d_corr, sizeof(int));
    cudaMemset(d_corr, 0, sizeof(int));
    check_16_canaries_kernel<<<(Guarded16OutputBuffer::kCanaryHalfs + 255) / 256, 256>>>(
        buf.d_raw, buf.n_elems, Guarded16OutputBuffer::kCanaryHalfs, d_corr);
    int h_corr = 0;
    cudaMemcpy(&h_corr, d_corr, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_corr);
    if (h_corr > 0) {
        AccuracyReport rep{};
        rep.passed = false;
        rep.canary_corrupted = h_corr;
        rep.fail_reason = "OOB_WRITE_16B_CANARY_CORRUPTED(" + std::to_string(h_corr) + ")";
        return rep;
    }

    prepare_poison_and_canaries(buf.f32_mirror);
    flex_16_to_f32_kernel<<<(buf.n_elems + 255) / 256, 256>>>(
        buf.d_out, buf.f32_mirror.d_out, buf.n_elems, is_bf16 ? 1 : 0);
    cudaDeviceSynchronize();
    return audit_output_full(buf.f32_mirror, d_ref, contract);
}

// ============================================================================
// Tier-0 Physics-Constrained Roofline Surrogate + 16,384-Chain Warp PT-DHMC
// 23 Coords | 320-Niche MAP-Elites QD Archive + Decoupled Per-Niche Calibration
// ============================================================================
static constexpr int kFlexCoords = 23;
static constexpr int kFlexMaxVal = 11;
static constexpr int kFlexNiches = 320; // 4 warps x 2 wm_t x 4 Bc x 2 Q x 5 KV

__host__ __device__ __forceinline__ int flex_niche_id(const FlexAdaGenome &g) {
    int w  = g.warps_idx & 3;
    int wm = g.wm_t_idx & 1;
    int bc = g.bc_idx & 3;
    int q  = g.q_in_reg & 1;
    int kv = g.kv_stage_mode % 5;
    return ((((w * 2 + wm) * 4 + bc) * 2 + q) * 5 + kv);
}

__host__ __device__ __forceinline__ int flex_clim(int d, int mode, int is_bf16) {
    switch (d) {
        case 0:  return 4;  // warps_idx: 2, 4, 6, 8
        case 1:  return 2;  // wm_t_idx: 1, 2
        case 2:  return 4;  // bc_idx: 16, 32, 64, 128
        case 3:  return 2;  // q_in_reg: SMEM, REG
        case 4:  return 5;  // kv_stage_mode: 1buf, simKV, inter3, dbuf4, deep4
        case 5:  return 4;  // swz_B: 0..3
        case 6:  return 2;  // cp_cache: cg, ca
        case 7:  return 3;  // exp_mode: ptxEx2, exp2f, expf
        case 8:  return (!is_bf16 && (mode == FLEX_FULL || mode == FLEX_CAUSAL || mode == FLEX_SLIDING_WINDOW || mode == FLEX_SINK_SW)) ? 2 : 1;
        case 9:  return 3;  // mma_order: stm, snk, blk
        case 10: return (mode == FLEX_FULL) ? 1 : 2; // causal_fast
        case 11: return 8;  // cta_sched: lin, revC, bhS2, bhS4, rbhS4, rbhS2, gqaG, rgqaG
        case 12: return 3;  // lazy_rescale: 0, 1, 2
        case 13: return 2;  // gemm1_dbuf
        case 14: return 2;  // gemm2_dbuf
        case 15: return 2;  // p_pack_sched
        case 16: return 2;  // ldm_k_width
        case 17: return 2;  // epilogue_mode
        case 18: return 3;  // max_ctas_hint
        case 19: return 11; // maxrreg_idx
        case 20: return 4;  // unroll_g1
        case 21: return 3;  // unroll_g2
        case 22: return (mode == FLEX_SOFTCAP_SW) ? 3 : 1; // tanh_mode
        default: return 1;
    }
}

__host__ __device__ __forceinline__ uint8_t flex_getc(const FlexAdaGenome &g, int d) {
    switch (d) {
        case 0:  return g.warps_idx;     case 1:  return g.wm_t_idx;
        case 2:  return g.bc_idx;        case 3:  return g.q_in_reg;
        case 4:  return g.kv_stage_mode; case 5:  return g.swz_B;
        case 6:  return g.cp_cache;      case 7:  return g.exp_mode;
        case 8:  return g.scale_mode;    case 9:  return g.mma_order;
        case 10: return g.causal_fast;   case 11: return g.cta_sched;
        case 12: return g.lazy_rescale;  case 13: return g.gemm1_dbuf;
        case 14: return g.gemm2_dbuf;    case 15: return g.p_pack_sched;
        case 16: return g.ldm_k_width;   case 17: return g.epilogue_mode;
        case 18: return g.max_ctas_hint; case 19: return g.maxrreg_idx;
        case 20: return g.unroll_g1;     case 21: return g.unroll_g2;
        case 22: return g.tanh_mode;
        default: return 0;
    }
}

__host__ __device__ __forceinline__ void flex_setc(FlexAdaGenome &g, int d, uint8_t v) {
    switch (d) {
        case 0:  g.warps_idx = v; break;     case 1:  g.wm_t_idx = v; break;
        case 2:  g.bc_idx = v; break;        case 3:  g.q_in_reg = v; break;
        case 4:  g.kv_stage_mode = v; break; case 5:  g.swz_B = v; break;
        case 6:  g.cp_cache = v; break;      case 7:  g.exp_mode = v; break;
        case 8:  g.scale_mode = v; break;    case 9:  g.mma_order = v; break;
        case 10: g.causal_fast = v; break;   case 11: g.cta_sched = v; break;
        case 12: g.lazy_rescale = v; break;  case 13: g.gemm1_dbuf = v; break;
        case 14: g.gemm2_dbuf = v; break;    case 15: g.p_pack_sched = v; break;
        case 16: g.ldm_k_width = v; break;   case 17: g.epilogue_mode = v; break;
        case 18: g.max_ctas_hint = v; break; case 19: g.maxrreg_idx = v; break;
        case 20: g.unroll_g1 = v; break;     case 21: g.unroll_g2 = v; break;
        case 22: g.tanh_mode = v; break;
        default: break;
    }
}

struct FlexCalib {
    float   c_compute   = 1.85f;
    float   c_softmax   = 1.50f;
    float   c_hbm       = 1.15f;
    float   reg_bias    = 8.0f;
    float   feat_weight = 0.35f;
    float   coord_bonus[kFlexCoords][kFlexMaxVal];
    float   niche_reg_bias[kFlexNiches];
    float   niche_speed_resid[kFlexNiches];
    float   niche_spill_pen[kFlexNiches];
    float   niche_ucb_bonus[kFlexNiches];
    uint8_t niche_has_verified[kFlexNiches];
};

inline FlexCalib make_default_flex_calib() {
    FlexCalib c{};
    for (int d = 0; d < kFlexCoords; ++d)
        for (int v = 0; v < kFlexMaxVal; ++v) c.coord_bonus[d][v] = 0.0f;
    for (int n = 0; n < kFlexNiches; ++n) {
        c.niche_reg_bias[n]     = 8.0f;
        c.niche_speed_resid[n]  = 0.0f;
        c.niche_spill_pen[n]    = 0.0f;
        c.niche_ucb_bonus[n]    = -0.05f;
        c.niche_has_verified[n] = 0;
    }
    return c;
}

struct FlexT0Params {
    int   mode;
    int   is_bf16;
    int   BHq;
    int   gqa_ratio;
    int   Nq;
    int   Nkv;
    int   D;
    float active_frac;
    double flops;
};

struct FlexT0Out {
    float energy;
    float est_ms;
    float est_tflops;
    int   smem;
    int   regs;
    int   feasible;
};

__host__ __device__ __forceinline__ FlexT0Out eval_flex_t0(
    const FlexAdaGenome &g, const ArchProfile &arch, const FlexCalib &cal,
    const FlexT0Params &wp
) {
    FlexT0Out o{};
    int br = g.Br(), bc = g.Bc(), thr = g.threads();
    int smem = g.smem_bytes(wp.D);
    int nid  = flex_niche_id(g);
    int regs = g.est_regs(wp.D) + static_cast<int>(cal.niche_reg_bias[nid]);
    int cta_reg_cap = arch.max_regs_per_sm / (thr * g.min_ctas());
    int eff_reg_lim = (cta_reg_cap < arch.max_regs_per_thread) ? cta_reg_cap : arch.max_regs_per_thread;
    int mr = g.max_regs();
    if (mr > 0 && mr < eff_reg_lim) eff_reg_lim = mr;

    float phi_hw = 0.0f;
    bool feas = true;
    if (smem > arch.max_smem_per_block_optin) {
        float ov = static_cast<float>(smem - arch.max_smem_per_block_optin) / arch.max_smem_per_block_optin;
        phi_hw += 2.0f + 16.0f * ov * ov;
        feas = false;
    }
    int slack = (mr > 0) ? 8 : 16;
    if (regs > eff_reg_lim + slack) {
        float ov = static_cast<float>(regs - (eff_reg_lim + slack)) / 48.0f;
        if (mr == 0 && cal.niche_has_verified[nid]) {
            phi_hw += 0.20f * ov;
        } else {
            phi_hw += 1.8f + 10.0f * ov * ov;
            feas = false;
        }
    }
    if (smem * g.min_ctas() > arch.max_smem_per_sm || thr * g.min_ctas() > arch.max_threads_per_sm) {
        phi_hw += 1.0f;
        feas = false;
    }

    int eff_regs = (mr > 0 && mr < regs && regs <= mr + 8) ? mr : regs;
    if (eff_regs > arch.max_regs_per_thread) eff_regs = arch.max_regs_per_thread;
    if (eff_regs < 32) eff_regs = 32;
    int eff_smem = (smem > 1) ? smem : 1;
    int c_sm = arch.max_smem_per_sm / eff_smem;
    int c_th = arch.max_threads_per_sm / thr;
    int c_rg = arch.max_regs_per_sm / (thr * eff_regs);
    int ctas_sm = c_sm;
    if (c_th < ctas_sm) ctas_sm = c_th;
    if (c_rg < ctas_sm) ctas_sm = c_rg;
    if (ctas_sm < 1) ctas_sm = 1;

    int total_ctas = wp.BHq * ((wp.Nq + br - 1) / br);
    int max_act = ctas_sm * arch.num_sms;
    int waves = (total_ctas + max_act - 1) / max_act;
    float wave_eff = static_cast<float>(total_ctas) / static_cast<float>(waves * max_act);

    float active_warps = static_cast<float>(ctas_sm * g.num_warps());
    float occ_eff  = fminf(1.0f, 0.50f + 0.50f * fminf(1.0f, active_warps / 12.0f));
    float q_eff    = g.q_in_reg ? 1.00f : 0.94f;
    int kv = g.kv_stage_mode % 5;
    float kv_eff   = (kv == 3) ? 1.04f : ((kv == 2) ? 1.03f : ((kv == 4) ? 1.02f : ((kv == 1) ? 0.92f : 0.82f)));
    float cta_hide = (ctas_sm >= 3) ? 1.07f : ((ctas_sm >= 2) ? 1.04f : 1.00f);
    float swz_eff  = (g.swz_B >= 3) ? 1.00f : ((g.swz_B == 2) ? 0.94f : ((g.swz_B == 1) ? 0.86f : 0.78f));
    float ldm_eff  = (g.ldm_k_width == 0) ? 1.02f : 0.98f;
    float db_eff   = (1.0f + (g.gemm1_dbuf ? 0.02f : 0.0f) + (g.gemm2_dbuf ? 0.02f : 0.0f));
    bool is_causal = (wp.mode != FLEX_FULL);
    float sched_eff = (wp.gqa_ratio > 1 && (g.cta_sched == 6 || g.cta_sched == 7)) ? 1.05f
                    : ((is_causal && (g.cta_sched == 1 || g.cta_sched == 4 || g.cta_sched == 5)) ? 1.04f
                    : ((g.cta_sched == 2 || g.cta_sched == 3) ? 1.02f : 1.00f));
    float cfast_eff = (is_causal && g.causal_fast) ? 1.00f : (is_causal ? 0.88f : 1.00f);
    float bc_eff = (bc >= 128) ? 1.02f : ((bc >= 64) ? 1.00f : ((bc >= 32) ? 0.94f : 0.78f));

    float comp_eff = occ_eff * cta_hide * q_eff * kv_eff * swz_eff * ldm_eff * db_eff * sched_eff * bc_eff * wave_eff;
    if (comp_eff < 0.08f) comp_eff = 0.08f;

    double t_mma_ms = (cal.c_compute * wp.flops) / ((double)arch.wmma_fp16_tflops * comp_eff * 1e9);
    float exp_cost = (g.exp_mode == 0) ? 3.2f : ((g.exp_mode == 1) ? 4.8f : 11.0f);
    float mod_cost = 0.0f;
    if (wp.mode == FLEX_SOFTCAP_SW) {
        mod_cost = (g.tanh_mode == 0) ? 3.2f : ((g.tanh_mode == 2) ? 6.5f : 12.0f);
    } else if (wp.mode == FLEX_ALIBI_CAUSAL) {
        mod_cost = 1.5f;
    }
    float lazy_mult = g.lazy_rescale ? 0.88f : 1.00f;
    double active_pairs = (double)wp.BHq * (double)wp.Nq * (double)wp.Nkv * (double)wp.active_frac;
    double sm_ops = active_pairs * (double)((exp_cost + mod_cost) * lazy_mult);
    double t_sm_ms = (cal.c_softmax * sm_ops) / ((double)arch.ffma_tflops * cfast_eff * occ_eff * 1e9);

    // GQA L2 reuse reduces effective HBM KV traffic when CTA scheduling groups shared KV heads!
    double l2_gqa_div = (wp.gqa_ratio > 1 && g.cta_sched >= 2) ? (double)fminf((float)wp.gqa_ratio, 3.0f) : 1.0;
    double kv_reuse = (double)wp.active_frac * (double)((wp.Nq + br - 1) / br) / l2_gqa_div;
    double bytes = (double)wp.BHq * (double)wp.D * (4.0 * (double)wp.Nq + 4.0 * (double)wp.Nkv * kv_reuse);
    double t_hbm_ms = (cal.c_hbm * bytes) / ((double)arch.hbm_bw_gbs * 1e6);

    double t_est = fmax(t_mma_ms + t_sm_ms, t_hbm_ms) + 0.25 * fmin(t_mma_ms + t_sm_ms, t_hbm_ms);

    float feat_adj = 0.0f;
    for (int d = 0; d < kFlexCoords; ++d) {
        int v = flex_getc(g, d);
        if (v < kFlexMaxVal) feat_adj += cal.coord_bonus[d][v];
    }

    o.est_ms     = static_cast<float>(t_est);
    o.est_tflops = static_cast<float>(wp.flops / (t_est * 1e9));
    o.smem       = smem;
    o.regs       = regs;
    o.feasible   = feas ? 1 : 0;
    o.energy     = 2.5f * phi_hw
                 + logf(fmaxf(o.est_ms, 1e-4f))
                 + cal.niche_speed_resid[nid]
                 + cal.niche_spill_pen[nid]
                 + cal.niche_ucb_bonus[nid]
                 + cal.feat_weight * feat_adj;
    return o;
}

struct FlexChainBest {
    FlexAdaGenome genome;
    FlexT0Out     eval;
    int           lane;
};

namespace flex_dhmc {

__device__ __forceinline__ uint64_t xs64(uint64_t &s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
__device__ __forceinline__ float ru01(uint64_t &s) { return ((uint32_t)(xs64(s) >> 40) + 1.0f) * (1.0f / 16777216.0f); }

__global__ void flex_pt_dhmc_kernel(
    int chains, int budget, float T_min, float T_max, uint64_t seed,
    ArchProfile arch, const FlexCalib *d_cal, FlexT0Params wp,
    const FlexAdaGenome *d_elites, int n_elites,
    FlexChainBest *d_out, unsigned long long *d_evals
) {
    const FlexCalib &cal = *d_cal;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int wib = threadIdx.x >> 5;
    const bool use_pt = ((tid - lane + 32) <= chains);

    __shared__ float s_invT[32];
    __shared__ float s_E[8][32];
    __shared__ uint8_t s_r2l[8][32], s_l2r[8][32];

    if (threadIdx.x < 32) s_invT[threadIdx.x] = 1.0f / (T_min * powf(T_max / T_min, threadIdx.x / 31.0f));
    if (tid < chains) { s_r2l[wib][lane] = (uint8_t)lane; s_l2r[wib][lane] = (uint8_t)lane; }
    __syncthreads();
    if (tid >= chains) return;

    uint64_t rng = seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 1);
    rng = (rng ^ (rng >> 30)) * 0xbf58476d1ce4e5b9ULL;
    rng = (rng ^ (rng >> 27)) * 0x94d049bb133111ebULL;
    rng ^= rng >> 31; if (rng == 0) rng = 1;

    float inv_T = use_pt ? s_invT[lane] : (1.0f / T_min);
    FlexAdaGenome cur{};
    if (n_elites > 0 && ((tid >> 5) % 10) < 5) {
        cur = d_elites[(tid >> 5) % n_elites];
        int kicks = (lane > 0) ? (1 + lane / 5) : 0;
        for (int k = 0; k < kicks; ++k) {
            int d = (int)(xs64(rng) % kFlexCoords);
            int lim = flex_clim(d, wp.mode, wp.is_bf16);
            flex_setc(cur, d, (uint8_t)(xs64(rng) % lim));
        }
    } else {
        for (int d = 0; d < kFlexCoords; ++d) {
            int lim = flex_clim(d, wp.mode, wp.is_bf16);
            flex_setc(cur, d, (uint8_t)(xs64(rng) % lim));
        }
    }

    FlexT0Out cur_ev = eval_flex_t0(cur, arch, cal, wp);
    FlexAdaGenome best_g = cur;
    FlexT0Out best_ev = cur_ev;
    int evals = 1, traj = 0, parity = 0;

    float mom[kFlexCoords];
    int8_t dir[kFlexCoords];
    uint8_t ord[kFlexCoords];
    for (int d = 0; d < kFlexCoords; ++d) ord[d] = (uint8_t)d;

    while (true) {
        bool alive = (evals < budget);
        if (use_pt) { if (!__any_sync(0xFFFFFFFFu, alive)) break; }
        else        { if (!alive) break; }

        if (alive) {
            for (int d = 0; d < kFlexCoords; ++d) {
                mom[d] = -logf(ru01(rng));
                dir[d] = (xs64(rng) & 1ULL) ? 1 : -1;
            }
            for (int i = kFlexCoords - 1; i > 0; --i) {
                int j = (int)(xs64(rng) % (uint64_t)(i + 1));
                uint8_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            }
            for (int sw = 0; sw < 2 && evals < budget; ++sw) {
                for (int ci = 0; ci < kFlexCoords && evals < budget; ++ci) {
                    int d = ord[ci];
                    int lim = flex_clim(d, wp.mode, wp.is_bf16);
                    if (lim <= 1) continue;
                    uint8_t ov = flex_getc(cur, d);
                    int nv = (int)ov + dir[d];
                    if (nv < 0 || nv >= lim) { dir[d] = -dir[d]; ++evals; continue; }
                    flex_setc(cur, d, (uint8_t)nv);
                    FlexT0Out pev = eval_flex_t0(cur, arch, cal, wp);
                    ++evals;
                    float du = (pev.energy - cur_ev.energy) * inv_T;
                    if (mom[d] > du) {
                        mom[d] -= du;
                        cur_ev = pev;
                        if (cur_ev.energy < best_ev.energy) { best_g = cur; best_ev = cur_ev; }
                    } else {
                        flex_setc(cur, d, ov);
                        dir[d] = -dir[d];
                    }
                }
            }
        }
        ++traj;
        if (use_pt && (traj % 2 == 0)) {
            s_E[wib][lane] = cur_ev.energy;
            __syncwarp(0xFFFFFFFFu);
            if (lane == 0) {
                for (int r = parity; r + 1 < 32; r += 2) {
                    uint8_t l0 = s_r2l[wib][r], l1 = s_r2l[wib][r + 1];
                    float la = (s_E[wib][l0] - s_E[wib][l1]) * (s_invT[r] - s_invT[r + 1]);
                    if (la >= 0.0f || logf(ru01(rng)) < la) {
                        s_r2l[wib][r] = l1; s_r2l[wib][r + 1] = l0;
                        s_l2r[wib][l0] = (uint8_t)(r + 1); s_l2r[wib][l1] = (uint8_t)r;
                    }
                }
            }
            __syncwarp(0xFFFFFFFFu);
            inv_T = s_invT[s_l2r[wib][lane]];
            parity ^= 1;
        }
    }
    atomicAdd(d_evals, (unsigned long long)evals);
    d_out[tid] = {best_g, best_ev, lane};
}

} // namespace flex_dhmc

static uint64_t hash_flex(const FlexAdaGenome &g) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&g);
    for (size_t i = 0; i < sizeof(g); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// ============================================================================
// Persistent Tier-1 Verification & Benchmark Workspace (FP16/BF16 + GQA + Cross)
// ============================================================================
struct FlexVerifyCase {
    FlexWorkload vwl{};
    uint16_t *dQ16 = nullptr, *dK16 = nullptr, *dV16 = nullptr;
    float    *dRef = nullptr;
    Guarded16OutputBuffer out_buf;

    void init(const FlexWorkload &base_wl, int vB, int vHq, int vHkv, int vNq, int vNkv,
              int vWin, int vSinks, uint64_t seed) {
        release();
        vwl = base_wl;
        vwl.B = vB; vwl.Hq = vHq; vwl.Hkv = vHkv;
        vwl.Nq = vNq; vwl.Nkv = vNkv;
        vwl.window = vWin; vwl.sinks = vSinks;

        int is_bf16 = (vwl.dtype == FLEX_BF16) ? 1 : 0;
        size_t q_sz  = (size_t)vwl.BHq()  * vwl.Nq  * vwl.D;
        size_t kv_sz = (size_t)vwl.BHkv() * vwl.Nkv * vwl.D;

        std::vector<float> hQ(q_sz), hK(kv_sz), hV(kv_sz);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < q_sz;  ++i) hQ[i] = nd(rng);
        for (size_t i = 0; i < kv_sz; ++i) { hK[i] = nd(rng); hV[i] = nd(rng); }

        float *dQf, *dKf, *dVf;
        cudaMalloc(&dQf, q_sz * 4); cudaMalloc(&dKf, kv_sz * 4); cudaMalloc(&dVf, kv_sz * 4);
        cudaMalloc(&dRef, q_sz * 4);
        cudaMalloc(&dQ16, q_sz * 2); cudaMalloc(&dK16, kv_sz * 2); cudaMalloc(&dV16, kv_sz * 2);

        cudaMemcpy(dQf, hQ.data(), q_sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dKf, hK.data(), kv_sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dVf, hV.data(), kv_sz * 4, cudaMemcpyHostToDevice);

        // Round inputs to target FP16/BF16 first, then convert back to FP32 so FP64 oracle sees exact quantized inputs!
        flex_f32_to_16_kernel<<<(q_sz  + 255) / 256, 256>>>(dQf, dQ16, q_sz,  is_bf16);
        flex_f32_to_16_kernel<<<(kv_sz + 255) / 256, 256>>>(dKf, dK16, kv_sz, is_bf16);
        flex_f32_to_16_kernel<<<(kv_sz + 255) / 256, 256>>>(dVf, dV16, kv_sz, is_bf16);
        flex_16_to_f32_kernel<<<(q_sz  + 255) / 256, 256>>>(dQ16, dQf, q_sz,  is_bf16);
        flex_16_to_f32_kernel<<<(kv_sz + 255) / 256, 256>>>(dK16, dKf, kv_sz, is_bf16);
        flex_16_to_f32_kernel<<<(kv_sz + 255) / 256, 256>>>(dV16, dVf, kv_sz, is_bf16);

        float scale = 1.0f / std::sqrt((float)vwl.D);
        dim3 rgrd((vwl.Nq + 63) / 64, vwl.BHq());
        naive_fp64_flex_attn_ref_kernel<<<rgrd, 64>>>(
            dQf, dKf, dVf, dRef,
            vwl.B, vwl.Hq, vwl.Hkv, vwl.Nq, vwl.Nkv, vwl.D,
            scale, (int)vwl.mode, vwl.window, vwl.sinks, vwl.softcap);
        cudaDeviceSynchronize();

        cudaFree(dQf); cudaFree(dKf); cudaFree(dVf);
        out_buf.alloc(q_sz);
    }

    AccuracyReport run_verify(CUfunction func, const FlexAdaGenome &g, int smem) {
        size_t total = out_buf.n_elems + 2 * Guarded16OutputBuffer::kCanaryHalfs;
        int blks = static_cast<int>(std::min<size_t>((total + 255) / 256, 4096));
        init_16_poison_and_canaries_kernel<<<blks, 256>>>(
            out_buf.d_raw, out_buf.n_elems, Guarded16OutputBuffer::kCanaryHalfs);
        cudaDeviceSynchronize();

        float scale = 1.0f / std::sqrt((float)vwl.D);
        int B = vwl.B, Hq = vwl.Hq, Hkv = vwl.Hkv, Nq = vwl.Nq, Nkv = vwl.Nkv;
        int win = vwl.window, snk = vwl.sinks;
        float cap = vwl.softcap;
        unsigned int gx = (unsigned int)((Nq + g.Br() - 1) / g.Br());
        unsigned int gy = (unsigned int)vwl.BHq();
        void *args[] = {&dQ16, &dK16, &dV16, &out_buf.d_out,
                        &B, &Hq, &Hkv, &Nq, &Nkv, &scale, &win, &snk, &cap};
        CUresult cr = cuLaunchKernel(func, gx, gy, 1,
                                     (unsigned int)g.threads(), 1, 1, (unsigned int)smem, nullptr, args, nullptr);
        cudaError_t ce = cudaDeviceSynchronize();
        VerifyContract vc{};
        vc.mode = VerifyMode::EXACT;
        // FP16 has 10 mantissa bits (tight 2e-3 gate); BF16 has 7 mantissa bits (ULP ~ 7.8e-3 at 1.0, tight 1.5e-2 gate)
        vc.max_abs_err = (vwl.dtype == FLEX_BF16) ? 1.5e-2f : 2.0e-3f;
        if (cr != CUDA_SUCCESS || ce != cudaSuccess) {
            AccuracyReport ar{};
            ar.passed = false;
            ar.fail_reason = "LAUNCH_OR_SYNC_ERR";
            return ar;
        }
        return audit_16_output_full(out_buf, dRef, vc, vwl.dtype == FLEX_BF16);
    }

    void release() {
        if (dQ16) { cudaFree(dQ16); dQ16 = nullptr; }
        if (dK16) { cudaFree(dK16); dK16 = nullptr; }
        if (dV16) { cudaFree(dV16); dV16 = nullptr; }
        if (dRef) { cudaFree(dRef); dRef = nullptr; }
        out_buf.free_buf();
    }
    ~FlexVerifyCase() { release(); }
};

struct FlexTier1Workspace {
    FlexWorkload wl{};
    FlexVerifyCase vc_aligned, vc_nondiv;
    uint16_t *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    uint16_t *dO = nullptr, *dO_ref = nullptr;

    void init(const FlexWorkload &w) {
        wl = w;
        int vHq  = (wl.Hq >= 4) ? 4 : wl.Hq;
        int vHkv = (wl.gqa_ratio() > 1 && vHq >= 4) ? 2 : vHq;
        // Aligned verification: N=512, W=96, S=32 exercises 2-segment sink+window dead-middle skip EVEN for BC=128!
        int a_win = (wl.uses_window()) ? std::min(wl.window, 96) : wl.window;
        int a_snk = (wl.mode == FLEX_SINK_SW) ? std::min(wl.sinks, 32) : wl.sinks;
        int a_nkv = (wl.Nq != wl.Nkv) ? 384 : 512;
        vc_aligned.init(wl, 1, vHq, vHkv, 512, a_nkv, a_win, a_snk, 1701ULL);

        // Prime non-divisible verification: Nq=277, W=73, S=19 stress-tests all boundary masks!
        int nd_win = (wl.uses_window()) ? std::min(wl.window, 73) : wl.window;
        int nd_snk = (wl.mode == FLEX_SINK_SW) ? std::min(wl.sinks, 19) : wl.sinks;
        int nd_nkv = (wl.Nq != wl.Nkv) ? 313 : 277;
        vc_nondiv.init(wl, 1, vHq, vHkv, 277, nd_nkv, nd_win, nd_snk, 1702ULL);

        size_t q_sz  = (size_t)wl.BHq()  * wl.Nq  * wl.D;
        size_t kv_sz = (size_t)wl.BHkv() * wl.Nkv * wl.D;
        cudaMalloc(&dQ, q_sz * 2); cudaMalloc(&dK, kv_sz * 2); cudaMalloc(&dV, kv_sz * 2);
        cudaMalloc(&dO, q_sz * 2); cudaMalloc(&dO_ref, q_sz * 2);

        size_t chunk = std::min<size_t>(std::max(q_sz, kv_sz), 1 << 18);
        std::vector<uint16_t> hQ(chunk), hK(chunk), hV(chunk);
        std::mt19937_64 rng(20261219ULL);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        auto pack16 = [&](float x) -> uint16_t {
            if (wl.dtype == FLEX_BF16) {
                __nv_bfloat16 b = __float2bfloat16_rn(x);
                return *reinterpret_cast<uint16_t *>(&b);
            } else {
                __half h = __float2half_rn(x);
                return *reinterpret_cast<uint16_t *>(&h);
            }
        };
        for (size_t i = 0; i < chunk; ++i) {
            hQ[i] = pack16(nd(rng)); hK[i] = pack16(nd(rng)); hV[i] = pack16(nd(rng));
        }
        for (size_t off = 0; off < q_sz; off += chunk) {
            size_t ch = std::min(chunk, q_sz - off);
            cudaMemcpy(dQ + off, hQ.data(), ch * 2, cudaMemcpyHostToDevice);
        }
        for (size_t off = 0; off < kv_sz; off += chunk) {
            size_t ch = std::min(chunk, kv_sz - off);
            cudaMemcpy(dK + off, hK.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dV + off, hV.data(), ch * 2, cudaMemcpyHostToDevice);
        }
        cudaDeviceSynchronize();
    }

    ~FlexTier1Workspace() {
        if (dQ) cudaFree(dQ);
        if (dK) cudaFree(dK);
        if (dV) cudaFree(dV);
        if (dO) cudaFree(dO);
        if (dO_ref) cudaFree(dO_ref);
    }
};

struct FlexPinnedRefKernel {
    FlexAdaGenome  genome{};
    CompiledKernel ck{};
    int            smem = 0;
    float          baseline_ms = 0.0f;
    float          baseline_tf = 0.0f;

    bool init(const ArchProfile &arch, L2CacheFlusher &flusher, FlexTier1Workspace &ws) {
        const auto &wl = ws.wl;
        genome = FlexAdaGenome{};
        genome.warps_idx = 3; genome.wm_t_idx = 0; genome.bc_idx = 2; // Br=128, Bc=64, 8w
        genome.q_in_reg = 1; genome.kv_stage_mode = 3;                // Q=REG, dbuf4
        genome.swz_B = 3; genome.cp_cache = 0; genome.exp_mode = 0; genome.scale_mode = 0;
        genome.mma_order = 0; genome.causal_fast = 1;
        genome.cta_sched = (wl.gqa_ratio() > 1) ? 7 : 1; // revGqaG or revC
        genome.lazy_rescale = 1; genome.gemm1_dbuf = 0; genome.gemm2_dbuf = 0;
        genome.p_pack_sched = 0; genome.ldm_k_width = 0; genome.epilogue_mode = 1;
        genome.max_ctas_hint = 0; genome.maxrreg_idx = 0;
        genome.unroll_g1 = 0; genome.unroll_g2 = 0; genome.tanh_mode = 0;

        smem = genome.smem_bytes(wl.D);
        std::string src = emit_flex_attn_ada_kernel(
            genome, wl, "cubean_pinned_ref_flex", arch.max_smem_per_sm, arch.max_threads_per_sm);
        ck = compile_kernel_nvrtc(src, "cubean_pinned_ref_flex", arch, smem, false, 0);
        if (!ck.ok) { printf("[ERR] Pinned ref NVRTC fail: %s\n", ck.build_log.c_str()); return false; }

        auto a1 = ws.vc_aligned.run_verify(ck.func, genome, smem);
        auto a2 = ws.vc_nondiv.run_verify(ck.func, genome, smem);
        if (!a1.passed || !a2.passed) {
            printf("[ERR] Pinned ref verify failed: aligned=%s(%.2e) / nondiv=%s(%.2e)\n",
                   a1.fail_reason.c_str(), a1.max_abs_err, a2.fail_reason.c_str(), a2.max_abs_err);
            return false;
        }

        double flops = wl.exact_flops();
        auto noop = [&]() -> bool { return true; };
        auto run_r = [&]() -> bool { return launch(ws); };
        auto tr = benchmark_paired_ab(run_r, noop, flusher, flops, 6, 21);
        baseline_ms = tr.cand_median_ms;
        baseline_tf = tr.cand_tflops;
        return tr.ok;
    }

    bool launch(FlexTier1Workspace &ws) const {
        const auto &wl = ws.wl;
        float scale = 1.0f / std::sqrt((float)wl.D);
        int B = wl.B, Hq = wl.Hq, Hkv = wl.Hkv, Nq = wl.Nq, Nkv = wl.Nkv;
        int win = wl.window, snk = wl.sinks;
        float cap = wl.softcap;
        unsigned int gx = (unsigned int)((Nq + genome.Br() - 1) / genome.Br());
        unsigned int gy = (unsigned int)wl.BHq();
        void *args[] = {&ws.dQ, &ws.dK, &ws.dV, &ws.dO_ref,
                        &B, &Hq, &Hkv, &Nq, &Nkv, &scale, &win, &snk, &cap};
        return (cuLaunchKernel(ck.func, gx, gy, 1,
                               (unsigned int)genome.threads(), 1, 1, (unsigned int)smem, nullptr, args, nullptr) == CUDA_SUCCESS);
    }

    ~FlexPinnedRefKernel() { ck.release(); }
};

struct FlexObs {
    FlexAdaGenome genome;
    FlexT0Out     t0;
    bool          passed = false;
    bool          confirmed_record = false;
    int           regs = 0;
    int           spill = 0;
    float         real_ms = 0.0f;
    float         real_tf = 0.0f;
    float         ref_ms = 0.0f;
    float         ref_tf = 0.0f;
    float         speedup_vs_ref = 0.0f; // drift-proof ref_ms / cand_ms!
    double        max_err_aligned = 0.0;
    double        max_err_nondiv = 0.0;
    std::string   fail_reason;
    std::string   source_tag;
};

static FlexObs eval_flex_tier1(
    const FlexAdaGenome &g,
    const ArchProfile &arch,
    const FlexPinnedRefKernel &ref_k,
    L2CacheFlusher &flusher,
    FlexTier1Workspace &ws,
    const std::string &kname,
    float cur_best_speedup_ref,
    int eval_idx
) {
    FlexObs obs{};
    obs.genome = g;
    const auto &wl = ws.wl;
    int smem = g.smem_bytes(wl.D);
    if (smem > arch.max_smem_per_block_optin) { obs.fail_reason = "SMEM_OVERFLOW"; return obs; }

    std::string src = emit_flex_attn_ada_kernel(
        g, wl, kname, arch.max_smem_per_sm, arch.max_threads_per_sm);
    CompiledKernel ck = compile_kernel_nvrtc(src, kname, arch, smem, false, g.max_regs());
    if (!ck.ok) { obs.fail_reason = "NVRTC_FAIL"; return obs; }
    obs.regs  = ck.num_regs;
    obs.spill = std::max({ck.spill_stores, ck.spill_loads, ck.local_bytes});
    if (obs.spill > 0) {
        obs.fail_reason = "SPILL_GATE(" + std::to_string(obs.spill) + "B)";
        ck.release();
        return obs;
    }

    auto a1 = ws.vc_aligned.run_verify(ck.func, g, smem);
    obs.max_err_aligned = a1.max_abs_err;
    if (!a1.passed) { obs.fail_reason = "VERIFY_ALIGNED:" + a1.fail_reason; ck.release(); return obs; }

    auto a2 = ws.vc_nondiv.run_verify(ck.func, g, smem);
    obs.max_err_nondiv = a2.max_abs_err;
    if (!a2.passed) { obs.fail_reason = "VERIFY_NONDIV:" + a2.fail_reason; ck.release(); return obs; }

    float scale = 1.0f / std::sqrt((float)wl.D);
    int B = wl.B, Hq = wl.Hq, Hkv = wl.Hkv, Nq = wl.Nq, Nkv = wl.Nkv;
    int win = wl.window, snk = wl.sinks;
    float cap = wl.softcap;
    unsigned int gx = (unsigned int)((Nq + g.Br() - 1) / g.Br());
    unsigned int gy = (unsigned int)wl.BHq();
    double flops = wl.exact_flops();

    auto run_cand = [&]() -> bool {
        void *args[] = {&ws.dQ, &ws.dK, &ws.dV, &ws.dO,
                        &B, &Hq, &Hkv, &Nq, &Nkv, &scale, &win, &snk, &cap};
        return (cuLaunchKernel(ck.func, gx, gy, 1,
                               (unsigned int)g.threads(), 1, 1, (unsigned int)smem, nullptr, args, nullptr) == CUDA_SUCCESS);
    };
    auto run_ref = [&]() -> bool { return ref_k.launch(ws); };

    auto tr = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 4, 13);
    if (!tr.ok) { obs.fail_reason = "BENCH_FAIL:" + tr.err; ck.release(); return obs; }

    // New-Record Confirmation Gate: fresh-seed prime shape (Nq=331, W=89, S=23) + 31-iter L2-flushed A/B!
    if (cur_best_speedup_ref <= 0.0f || tr.relative_speedup > cur_best_speedup_ref * 0.995f) {
        FlexVerifyCase vc_fresh;
        int vHq  = (wl.Hq >= 4) ? 4 : wl.Hq;
        int vHkv = (wl.gqa_ratio() > 1 && vHq >= 4) ? 2 : vHq;
        int c_win = (wl.uses_window()) ? std::min(wl.window, 89) : wl.window;
        int c_snk = (wl.mode == FLEX_SINK_SW) ? std::min(wl.sinks, 23) : wl.sinks;
        int c_nkv = (wl.Nq != wl.Nkv) ? 283 : 331;
        vc_fresh.init(wl, 1, vHq, vHkv, 331, c_nkv, c_win, c_snk, 9000ULL + (uint64_t)eval_idx * 131ULL);
        auto a3 = vc_fresh.run_verify(ck.func, g, smem);
        if (!a3.passed) {
            obs.fail_reason = "CONFIRM_VERIFY_N331:" + a3.fail_reason;
            ck.release();
            return obs;
        }
        obs.max_err_nondiv = std::max(obs.max_err_nondiv, a3.max_abs_err);
        auto tr2 = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 6, 31);
        if (!tr2.ok) { obs.fail_reason = "CONFIRM_BENCH_FAIL:" + tr2.err; ck.release(); return obs; }
        tr = tr2;
        if (cur_best_speedup_ref <= 0.0f || tr.relative_speedup > cur_best_speedup_ref) obs.confirmed_record = true;
    }

    ck.release();
    obs.passed         = true;
    obs.real_ms        = tr.cand_median_ms;
    obs.real_tf        = tr.cand_tflops;
    obs.ref_ms         = tr.ref_median_ms;
    obs.ref_tf         = tr.ref_tflops;
    obs.speedup_vs_ref = tr.relative_speedup;
    return obs;
}

static void save_flex_artifacts(
    const std::string &prefix, const FlexObs &best, const ArchProfile &arch,
    const FlexWorkload &wl, int eval_idx, double elapsed_s, float ext_ref_tf
) {
    mkdir("checkpoints", 0755);
    std::string cu_p = "checkpoints/" + prefix + "_best.cu";
    {
        std::ofstream f(cu_p);
        f << emit_flex_attn_ada_kernel(
            best.genome, wl, "cubean_evolved_flex_ada",
            arch.max_smem_per_sm, arch.max_threads_per_sm);
    }
    std::string js_p = "checkpoints/" + prefix + "_best.json";
    {
        std::ofstream f(js_p);
        f << "{\n"
          << "  \"prefix\": \"" << prefix << "\",\n"
          << "  \"gpu\": \"" << arch.name << "\", \"sm_arch\": " << arch.sm_arch << ",\n"
          << "  \"mode\": \"" << flex_mode_name(wl.mode) << "\", \"dtype\": \"" << flex_dtype_name(wl.dtype) << "\",\n"
          << "  \"B\": " << wl.B << ", \"Hq\": " << wl.Hq << ", \"Hkv\": " << wl.Hkv << ",\n"
          << "  \"Nq\": " << wl.Nq << ", \"Nkv\": " << wl.Nkv << ", \"D\": " << wl.D << ",\n"
          << "  \"window\": " << wl.window << ", \"sinks\": " << wl.sinks << ", \"softcap\": " << wl.softcap << ",\n"
          << "  \"eval_idx\": " << eval_idx << ", \"elapsed_s\": " << elapsed_s << ",\n"
          << "  \"real_ms\": " << best.real_ms << ", \"real_tflops\": " << best.real_tf << ",\n"
          << "  \"ref_ms\": " << best.ref_ms << ", \"ref_tflops\": " << best.ref_tf << ",\n"
          << "  \"speedup_vs_ref\": " << best.speedup_vs_ref << ",\n"
          << "  \"ext_ref_tflops\": " << ext_ref_tf << ",\n"
          << "  \"ratio_vs_ext_ref\": " << (ext_ref_tf > 0.0f ? (best.real_tf / ext_ref_tf) : 0.0f) << ",\n"
          << "  \"Br\": " << best.genome.Br() << ", \"Bc\": " << best.genome.Bc() << ",\n"
          << "  \"threads\": " << best.genome.threads() << ", \"max_regs\": " << best.genome.max_regs() << ",\n"
          << "  \"regs\": " << best.regs << ", \"spill_bytes\": " << best.spill << ",\n"
          << "  \"smem_bytes\": " << best.genome.smem_bytes(wl.D) << ",\n"
          << "  \"max_err_aligned\": " << best.max_err_aligned << ",\n"
          << "  \"max_err_nondiv\": " << best.max_err_nondiv << ",\n"
          << "  \"q23\": [";
        for (int d = 0; d < kFlexCoords; ++d) {
            f << (int)flex_getc(best.genome, d) << (d + 1 < kFlexCoords ? ", " : "");
        }
        f << "],\n"
          << "  \"genome_summary\": \"" << flex_ada_summary(best.genome, wl.D) << "\"\n"
          << "}\n";
    }
}

static void invoke_plotter(const std::string &csv_path, const std::string &plot_prefix, const std::string &title) {
    mkdir("plots", 0755);
    std::string cmd = "python3 scripts/plot_evolution.py \"" + csv_path + "\" --out-prefix \"" +
                      plot_prefix + "\" --title \"" + title + "\" >/dev/null 2>&1";
    int rc = std::system(cmd.c_str());
    (void)rc;
}

static std::vector<FlexAdaGenome> make_flex_seeds(const FlexWorkload &wl) {
    std::vector<FlexAdaGenome> seeds;
    auto mk = [](uint8_t w, uint8_t wm, uint8_t bc, uint8_t qr, uint8_t kv,
                 uint8_t swz, uint8_t cp, uint8_t exp, uint8_t sc, uint8_t ord,
                 uint8_t cf, uint8_t csch, uint8_t lz, uint8_t d1, uint8_t d2,
                 uint8_t pp, uint8_t ldm, uint8_t epi, uint8_t lb, uint8_t mr,
                 uint8_t u1, uint8_t u2, uint8_t th) {
        FlexAdaGenome g{};
        g.warps_idx = w; g.wm_t_idx = wm; g.bc_idx = bc; g.q_in_reg = qr;
        g.kv_stage_mode = kv; g.swz_B = swz; g.cp_cache = cp; g.exp_mode = exp;
        g.scale_mode = sc; g.mma_order = ord; g.causal_fast = cf; g.cta_sched = csch;
        g.lazy_rescale = lz; g.gemm1_dbuf = d1; g.gemm2_dbuf = d2; g.p_pack_sched = pp;
        g.ldm_k_width = ldm; g.epilogue_mode = epi; g.max_ctas_hint = lb; g.maxrreg_idx = mr;
        g.unroll_g1 = u1; g.unroll_g2 = u2; g.tanh_mode = th;
        return g;
    };
    uint8_t cs_gqa = (wl.gqa_ratio() > 1) ? 7 : 4;
    if (wl.D == 64) {
        seeds.push_back(mk(1, 1, 3, 0, 2, 3, 0, 0, 0, 0, 1, cs_gqa, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0));
        seeds.push_back(mk(1, 1, 2, 1, 3, 3, 0, 0, 0, 0, 1, cs_gqa, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0));
        seeds.push_back(mk(3, 0, 2, 1, 3, 3, 0, 0, 0, 0, 1, cs_gqa, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0));
        seeds.push_back(mk(1, 0, 2, 1, 2, 3, 0, 0, 0, 0, 1, 6,      1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0));
    } else {
        seeds.push_back(mk(3, 0, 2, 1, 3, 3, 0, 0, 0, 0, 1, cs_gqa, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0));
        seeds.push_back(mk(1, 0, 2, 1, 2, 3, 0, 0, 0, 0, 1, cs_gqa, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0));
        seeds.push_back(mk(3, 0, 2, 0, 2, 3, 0, 0, 0, 0, 1, 6,      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0));
        seeds.push_back(mk(1, 0, 1, 1, 3, 3, 0, 0, 0, 0, 1, cs_gqa, 1, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0));
    }
    return seeds;
}

int main(int argc, char **argv) {
    FlexWorkload wl{};
    wl.mode = FLEX_SOFTCAP_SW; wl.dtype = FLEX_BF16;
    wl.B = 1; wl.Hq = 16; wl.Hkv = 4; wl.Nq = 4096; wl.Nkv = 4096; wl.D = 128;
    wl.window = 1024; wl.sinks = 64; wl.softcap = 50.0f;

    int rounds = 0, duration_sec = 0, batch_k = 8, chains = 16384, budget = 260;
    int plot_every = 5;
    int t0_gpu = 0, t1_gpu = 0;
    float ext_ref_tf = 0.0f;
    uint64_t base_seed = 20261219ULL;
    std::string out_prefix;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) wl.mode = parse_flex_mode(argv[++i]);
        else if (!std::strcmp(argv[i], "--dtype") && i + 1 < argc) {
            std::string dt = argv[++i];
            wl.dtype = (dt == "bf16" || dt == "BF16") ? FLEX_BF16 : FLEX_FP16;
        }
        else if (!std::strcmp(argv[i], "--B") && i + 1 < argc) wl.B = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--Hq") && i + 1 < argc) wl.Hq = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--Hkv") && i + 1 < argc) wl.Hkv = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--Nq") && i + 1 < argc) wl.Nq = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--Nkv") && i + 1 < argc) wl.Nkv = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--N") && i + 1 < argc) { int n = std::atoi(argv[++i]); wl.Nq = n; wl.Nkv = n; }
        else if (!std::strcmp(argv[i], "--D") && i + 1 < argc) wl.D = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--window") && i + 1 < argc) wl.window = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--sinks") && i + 1 < argc) wl.sinks = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--softcap") && i + 1 < argc) wl.softcap = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--duration-sec") && i + 1 < argc) duration_sec = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) batch_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t0-gpu") && i + 1 < argc) t0_gpu = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t1-gpu") && i + 1 < argc) t1_gpu = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ref-tf") && i + 1 < argc) ext_ref_tf = (float)std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--out-prefix") && i + 1 < argc) out_prefix = argv[++i];
        else if (!std::strcmp(argv[i], "--plot-every") && i + 1 < argc) plot_every = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) base_seed = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
    }
    if (rounds == 0 && duration_sec == 0) rounds = 6;
    if (out_prefix.empty()) {
        out_prefix = std::string("flex_ada_") + flex_mode_name(wl.mode) + "_" + flex_dtype_name(wl.dtype) +
                     "_D" + std::to_string(wl.D);
    }

    ArchProfile arch0{}, arch1{};
    if (!probe_arch_profile(t0_gpu, arch0)) return 1;
    if (t1_gpu == t0_gpu) arch1 = arch0;
    else if (!probe_arch_profile(t1_gpu, arch1)) return 1;

    cudaSetDevice(t1_gpu);
    cuInit(0);
    L2CacheFlusher flusher;
    flusher.init(arch1);
    FlexTier1Workspace ws;
    ws.init(wl);
    FlexPinnedRefKernel ref_k;
    if (!ref_k.init(arch1, flusher, ws)) return 1;

    FlexT0Params wp{};
    wp.mode        = (int)wl.mode;
    wp.is_bf16     = (wl.dtype == FLEX_BF16) ? 1 : 0;
    wp.BHq         = wl.BHq();
    wp.gqa_ratio   = wl.gqa_ratio();
    wp.Nq          = wl.Nq;
    wp.Nkv         = wl.Nkv;
    wp.D           = wl.D;
    wp.active_frac = (float)wl.active_fraction();
    wp.flops       = wl.exact_flops();

    mkdir("checkpoints", 0755);
    mkdir("plots", 0755);
    std::string csv_path = "checkpoints/" + out_prefix + "_history.csv";
    std::string plot_prefix = "plots/" + out_prefix;
    std::string plot_title = std::string("CuBean x Bean FlexAttention [") + flex_mode_name(wl.mode) + " " +
                             flex_dtype_name(wl.dtype) + "] (" + arch1.name +
                             ", Hq=" + std::to_string(wl.Hq) + "/Hkv=" + std::to_string(wl.Hkv) +
                             ", N=" + std::to_string(wl.Nq) + ", D=" + std::to_string(wl.D) + ")";

    // Keep exact CSV column schema compatible with scripts/plot_evolution.py!
    std::ofstream csv_f(csv_path);
    csv_f << "eval_idx,round,elapsed_s,source,passed,confirmed_record,real_ms,real_tf,"
          << "cublas_ms,cublas_tf,speedup,best_tf,best_speedup,regs,spill,smem,"
          << "err_aligned,err_nondiv,fail_reason,genome_summary\n";
    csv_f.flush();

    printf("===========================================================================\n");
    printf(" CuBean x Bean Generalized FlexAttention Ada sm_%d Evolver (MAP-Elites)\n", arch1.sm_arch);
    printf("   GPU:      T0=GPU%d (%s) | T1=GPU%d (%s, %d SMs, L2=%.0fMB)\n",
           t0_gpu, arch0.name, t1_gpu, arch1.name, arch1.num_sms, arch1.l2_cache_bytes / (1024.0 * 1024.0));
    printf("   Workload: mode=%s dtype=%s B=%d Hq=%d Hkv=%d (GQA %d:1) Nq=%d Nkv=%d D=%d\n",
           flex_mode_name(wl.mode), flex_dtype_name(wl.dtype),
           wl.B, wl.Hq, wl.Hkv, wl.gqa_ratio(), wl.Nq, wl.Nkv, wl.D);
    printf("   Params:   window=%d sinks=%d softcap=%.1f | active=%.1f%% | exactFLOPs=%.2fG\n",
           wl.window, wl.sinks, wl.softcap, 100.0 * wl.active_fraction(), wl.exact_flops() / 1e9);
    printf("   PinnedRef: %.3f ms (%.2f TF, regs=%d) | ExtRef target=%.2f TF\n",
           ref_k.baseline_ms, ref_k.baseline_tf, ref_k.ck.num_regs, ext_ref_tf);
    printf("   Mode:     %s | batch=%d | CSV=%s\n",
           (duration_sec > 0) ? ("duration=" + std::to_string(duration_sec) + "s").c_str()
                              : ("rounds=" + std::to_string(rounds)).c_str(),
           batch_k, csv_path.c_str());
    printf("   Gates:    0B spill | 0x7FC1 Poison-NaN + 16KB Canary | FP64 (512,277,+331) | 2.5x L2\n");
    printf("===========================================================================\n");
    std::fflush(stdout);

    struct NicheCell {
        bool    has_champ = false;
        FlexObs champ{};
        int     n_trials = 0;
        int     n_passed = 0;
        int     n_spilled = 0;
        double  sum_reg_err = 0.0;
        int     n_reg_obs = 0;
    };
    std::vector<NicheCell> niches(kFlexNiches);

    FlexCalib cal = make_default_flex_calib();
    cudaSetDevice(t0_gpu);
    FlexCalib *d_cal = nullptr;
    cudaMalloc(&d_cal, sizeof(FlexCalib));
    cudaSetDevice(t1_gpu);

    std::vector<FlexAdaGenome> elites = make_flex_seeds(wl);
    std::vector<FlexObs> all_obs;
    std::unordered_set<uint64_t> seen;
    bool has_best = false;
    FlexObs best{};
    std::mt19937_64 host_rng(base_seed ^ 0x517cc1b727220a95ULL);
    int eval_idx = 0;
    int stagnation_rounds = 0;
    auto t_start = std::chrono::steady_clock::now();

    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    auto save_niches_csv = [&]() {
        std::string np = "checkpoints/" + out_prefix + "_niches.csv";
        std::ofstream nf(np);
        nf << "niche_id,n_trials,n_passed,pass_rate,peak_tf,peak_ms,speedup_vs_ref,regs,smem,champ_genome\n";
        std::vector<int> ids;
        for (int i = 0; i < kFlexNiches; ++i) if (niches[i].has_champ) ids.push_back(i);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            return niches[a].champ.speedup_vs_ref > niches[b].champ.speedup_vs_ref;
        });
        for (int id : ids) {
            const auto &c = niches[id];
            double pr = (c.n_trials > 0) ? (100.0 * c.n_passed / c.n_trials) : 0.0;
            nf << id << "," << c.n_trials << "," << c.n_passed << "," << pr << ","
               << c.champ.real_tf << "," << c.champ.real_ms << "," << c.champ.speedup_vs_ref << ","
               << c.champ.regs << "," << c.champ.genome.smem_bytes(wl.D) << ",\""
               << flex_ada_summary(c.champ.genome, wl.D) << "\"\n";
        }
    };

    for (int rnd = 0; ; ++rnd) {
        if (duration_sec > 0 && elapsed_sec() >= (double)duration_sec) break;
        if (rounds > 0 && rnd >= rounds) break;

        // Tier 0: 16,384-chain warp-level PT-DHMC
        cudaSetDevice(t0_gpu);
        cudaMemcpy(d_cal, &cal, sizeof(FlexCalib), cudaMemcpyHostToDevice);
        FlexAdaGenome *d_el = nullptr;
        if (!elites.empty()) {
            cudaMalloc(&d_el, elites.size() * sizeof(FlexAdaGenome));
            cudaMemcpy(d_el, elites.data(), elites.size() * sizeof(FlexAdaGenome), cudaMemcpyHostToDevice);
        }
        FlexChainBest *d_out = nullptr;
        unsigned long long *d_ev = nullptr;
        cudaMalloc(&d_out, (size_t)chains * sizeof(FlexChainBest));
        cudaMalloc(&d_ev, sizeof(unsigned long long));
        cudaMemset(d_ev, 0, sizeof(unsigned long long));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        flex_dhmc::flex_pt_dhmc_kernel<<<(chains + 255) / 256, 256>>>(
            chains, budget, 0.015f, 1.80f, base_seed + (uint64_t)rnd * 99991ULL,
            arch0, d_cal, wp, d_el, (int)elites.size(), d_out, d_ev);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float t0_ms = 0; cudaEventElapsedTime(&t0_ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        unsigned long long h_ev = 0;
        cudaMemcpy(&h_ev, d_ev, sizeof(h_ev), cudaMemcpyDeviceToHost);
        std::vector<FlexChainBest> h_out(chains);
        cudaMemcpy(h_out.data(), d_out, (size_t)chains * sizeof(FlexChainBest), cudaMemcpyDeviceToHost);
        if (d_el) cudaFree(d_el);
        cudaFree(d_out); cudaFree(d_ev);

        std::sort(h_out.begin(), h_out.end(), [](const FlexChainBest &a, const FlexChainBest &b) {
            return a.eval.energy < b.eval.energy;
        });

        float vs_ext = (has_best && ext_ref_tf > 0.0f) ? (best.real_tf / ext_ref_tf) : 0.0f;
        printf("\n[Round %d | t=%.0fs] Tier-0 PT-DHMC: %llu evals (%.1f M/s) | bestE=%.4f | curBest=%.2f TF (%.3fx ref | %.3fx ext)\n",
               rnd + 1, elapsed_sec(), h_ev, (h_ev / (t0_ms * 1e3)), h_out[0].eval.energy,
               has_best ? best.real_tf : 0.0f, has_best ? best.speedup_vs_ref : 0.0f, vs_ext);

        std::vector<int> v_niches;
        for (int i = 0; i < kFlexNiches; ++i) if (niches[i].has_champ) v_niches.push_back(i);
        std::sort(v_niches.begin(), v_niches.end(), [&](int a, int b) {
            return niches[a].champ.speedup_vs_ref > niches[b].champ.speedup_vs_ref;
        });
        std::vector<std::pair<double, int>> ucb_niches;
        double best_sp_ref = has_best ? std::max(0.1, (double)best.speedup_vs_ref) : 1.0;
        double log_tot = std::log((double)std::max(eval_idx, 1) + 2.0);
        for (int id : v_niches) {
            double exploit = (double)niches[id].champ.speedup_vs_ref / best_sp_ref;
            double explore = 0.26 * std::sqrt(log_tot / (double)(niches[id].n_trials + 1));
            ucb_niches.push_back({exploit + explore, id});
        }
        std::sort(ucb_niches.begin(), ucb_niches.end(), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });

        struct Proposal { FlexAdaGenome g; FlexT0Out t0; std::string tag; };
        std::vector<Proposal> batch;
        auto try_add = [&](const FlexAdaGenome &g, const std::string &tag) -> bool {
            if (g.smem_bytes(wl.D) > arch1.max_smem_per_block_optin) return false;
            if (!seen.insert(hash_flex(g)).second) return false;
            batch.push_back({g, eval_flex_t0(g, arch0, cal, wp), tag});
            return true;
        };

        if (rnd == 0) {
            for (const auto &sg : make_flex_seeds(wl)) {
                if ((int)batch.size() < batch_k / 2) try_add(sg, "seed");
            }
        }

        // 1. Exploit (Niche-Diversified)
        int n_dhmc = v_niches.empty() ? batch_k : std::max(2, batch_k / 2 - 1);
        int dhmc_niche_cnt[kFlexNiches] = {};
        int per_niche_cap = (v_niches.size() >= 3) ? 1 : 2;
        for (const auto &c : h_out) {
            if ((int)batch.size() >= n_dhmc) break;
            if (!c.eval.feasible) continue;
            int nid = flex_niche_id(c.genome);
            if (dhmc_niche_cnt[nid] >= per_niche_cap) continue;
            if (try_add(c.genome, "dhmc")) dhmc_niche_cnt[nid]++;
        }

        // 2. UCB MAP-Elites Neighborhood Search
        if (!v_niches.empty()) {
            int target_mut = std::min(batch_k - 2, (int)batch.size() + 3);
            int mut_added = 0;
            for (int tries = 0; tries < 500 && (int)batch.size() < target_mut; ++tries) {
                int chosen_nid = v_niches[0];
                if (mut_added == 0) {
                    size_t idx = host_rng() % std::min<size_t>(v_niches.size(), 3);
                    chosen_nid = v_niches[idx];
                } else {
                    size_t pool = std::min<size_t>(ucb_niches.size(), 12);
                    size_t idx = std::min(pool - 1, (size_t)(std::pow((double)(host_rng() % 1000) / 1000.0, 1.6) * pool));
                    chosen_nid = ucb_niches[idx].second;
                }
                FlexAdaGenome cand = niches[chosen_nid].champ.genome;
                int n_flips = (mut_added == 0) ? 1 : ((stagnation_rounds >= 3 || (tries % 2 == 0)) ? 2 : 1);
                for (int f = 0; f < n_flips; ++f) {
                    int d = (int)(host_rng() % kFlexCoords);
                    int lim = flex_clim(d, wp.mode, wp.is_bf16);
                    if (lim <= 1) continue;
                    uint8_t oldv = flex_getc(cand, d);
                    uint8_t newv = (uint8_t)((oldv + 1 + (host_rng() % (lim - 1))) % lim);
                    flex_setc(cand, d, newv);
                }
                if (try_add(cand, (n_flips == 1) ? "mut1" : "mut2")) ++mut_added;
            }
        }

        // 3. Cross-Niche Crossover
        if (v_niches.size() >= 2 && (int)batch.size() < batch_k - 1) {
            for (int tries = 0; tries < 120 && (int)batch.size() < batch_k - 1; ++tries) {
                size_t pa_i = host_rng() % std::min<size_t>(ucb_niches.size(), 8);
                size_t pb_i = host_rng() % std::min<size_t>(v_niches.size(), 20);
                int nid_a = ucb_niches[pa_i].second;
                int nid_b = v_niches[pb_i];
                if (nid_a == nid_b) continue;
                const FlexAdaGenome &ga = niches[nid_a].champ.genome;
                const FlexAdaGenome &gb = niches[nid_b].champ.genome;
                FlexAdaGenome child = ga;
                for (int d = 0; d < kFlexCoords; ++d) {
                    if (host_rng() & 1ULL) flex_setc(child, d, flex_getc(gb, d));
                }
                int md = (int)(host_rng() % kFlexCoords);
                int lim = flex_clim(md, wp.mode, wp.is_bf16);
                if (lim > 1) flex_setc(child, md, (uint8_t)(host_rng() % lim));
                try_add(child, "xover");
            }
        }

        // 4. Warm-replica / novel-niche explorer
        for (int tries = 0; tries < 400 && (int)batch.size() < batch_k; ++tries) {
            const auto &c = h_out[host_rng() % std::min<size_t>(h_out.size(), 6144)];
            if (!c.eval.feasible) continue;
            int nid = flex_niche_id(c.genome);
            bool novel_niche = (niches[nid].n_trials < 12);
            if ((c.lane >= 8 && novel_niche) || (tries > 150 && c.lane >= 8) || tries > 280) {
                try_add(c.genome, "warm");
            }
        }
        for (const auto &c : h_out) {
            if ((int)batch.size() >= batch_k) break;
            if (!c.eval.feasible) continue;
            try_add(c.genome, "fill");
        }
        if (batch.empty()) {
            for (int tries = 0; tries < 2000 && (int)batch.size() < batch_k; ++tries) {
                FlexAdaGenome g{};
                for (int d = 0; d < kFlexCoords; ++d) {
                    int lim = flex_clim(d, wp.mode, wp.is_bf16);
                    flex_setc(g, d, (uint8_t)(host_rng() % lim));
                }
                try_add(g, "rand");
            }
        }
        if (batch.empty()) break;

        // Tier 1: Real-GPU Compile, 0-Spill Gate, Full FP64 Verify, L2-Flushed A/B!
        cudaSetDevice(t1_gpu);
        bool round_improved = false;
        for (size_t bi = 0; bi < batch.size(); ++bi) {
            if (duration_sec > 0 && elapsed_sec() >= (double)duration_sec) break;
            ++eval_idx;
            char kn[64];
            std::snprintf(kn, sizeof(kn), "flex_ada_e%d", eval_idx);
            float cur_best_sp = has_best ? best.speedup_vs_ref : 0.0f;
            auto obs = eval_flex_tier1(batch[bi].g, arch1, ref_k, flusher, ws, kn, cur_best_sp, eval_idx);
            obs.t0 = batch[bi].t0;
            obs.source_tag = batch[bi].tag;
            double now_s = elapsed_sec();

            int nid = flex_niche_id(obs.genome);
            NicheCell &nc = niches[nid];
            nc.n_trials++;
            if (obs.regs > 0 && obs.spill == 0) {
                nc.sum_reg_err += (obs.regs - obs.genome.est_regs(wl.D));
                nc.n_reg_obs++;
            }
            if (obs.passed) {
                nc.n_passed++;
                if (!nc.has_champ || obs.speedup_vs_ref > nc.champ.speedup_vs_ref) {
                    nc.champ = obs;
                    nc.has_champ = true;
                }
                bool is_new_rec = (!has_best || obs.speedup_vs_ref > best.speedup_vs_ref);
                if (is_new_rec) {
                    best = obs;
                    has_best = true;
                    round_improved = true;
                    save_flex_artifacts(out_prefix, best, arch1, wl, eval_idx, now_s, ext_ref_tf);
                }
                float ext_rat = (ext_ref_tf > 0.0f) ? (obs.real_tf / ext_ref_tf) : 0.0f;
                printf("  [T1 PASS %-5s%s] %-64s | %.3fms (%6.2f TF, %.3fx ref, %.3fx ext) | r=%d err=%.1e/%.1e\n",
                       obs.source_tag.c_str(), is_new_rec ? " *NEW BEST*" : "",
                       flex_ada_summary(obs.genome, wl.D).substr(0, 64).c_str(),
                       obs.real_ms, obs.real_tf, obs.speedup_vs_ref, ext_rat,
                       obs.regs, obs.max_err_aligned, obs.max_err_nondiv);
            } else {
                if (obs.spill > 0) nc.n_spilled++;
                printf("  [T1 REJ  %-5s] %-66s | r=%d sp=%dB | %s\n",
                       obs.source_tag.c_str(),
                       flex_ada_summary(obs.genome, wl.D).substr(0, 66).c_str(),
                       obs.regs, obs.spill, obs.fail_reason.c_str());
            }

            std::string gsum = flex_ada_summary(obs.genome, wl.D);
            csv_f << eval_idx << "," << (rnd + 1) << "," << now_s << "," << obs.source_tag << ","
                  << (obs.passed ? 1 : 0) << "," << (obs.confirmed_record ? 1 : 0) << ","
                  << obs.real_ms << "," << obs.real_tf << ","
                  << obs.ref_ms << "," << obs.ref_tf << "," << obs.speedup_vs_ref << ","
                  << (has_best ? best.real_tf : 0.0f) << "," << (has_best ? best.speedup_vs_ref : 0.0f) << ","
                  << obs.regs << "," << obs.spill << "," << obs.genome.smem_bytes(wl.D) << ","
                  << obs.max_err_aligned << "," << obs.max_err_nondiv << ","
                  << "\"" << obs.fail_reason << "\",\"" << gsum << "\"\n";
            csv_f.flush();
            all_obs.push_back(obs);
        }
        std::fflush(stdout);

        if (round_improved) stagnation_rounds = 0;
        else ++stagnation_rounds;

        // Tier 2: MAP-Elites Seed Selection + Decoupled Per-Niche Calibration
        std::vector<FlexObs> passed;
        for (const auto &o : all_obs) if (o.passed) passed.push_back(o);

        std::vector<int> active_niches;
        for (int i = 0; i < kFlexNiches; ++i) if (niches[i].has_champ) active_niches.push_back(i);
        std::sort(active_niches.begin(), active_niches.end(), [&](int a, int b) {
            return niches[a].champ.speedup_vs_ref > niches[b].champ.speedup_vs_ref;
        });
        elites.clear();
        std::unordered_set<int> seed_nids;
        for (size_t i = 0; i < std::min<size_t>(active_niches.size(), 16); ++i) {
            elites.push_back(niches[active_niches[i]].champ.genome);
            seed_nids.insert(active_niches[i]);
        }
        if (active_niches.size() > 16) {
            std::vector<std::pair<double, int>> rem_ucb;
            double bsp = has_best ? std::max(0.1, (double)best.speedup_vs_ref) : 1.0;
            double lt  = std::log((double)std::max(eval_idx, 1) + 2.0);
            for (int id : active_niches) {
                if (seed_nids.count(id)) continue;
                double sc = (double)niches[id].champ.speedup_vs_ref / bsp + 0.30 * std::sqrt(lt / (double)(niches[id].n_trials + 1));
                rem_ucb.push_back({sc, id});
            }
            std::sort(rem_ucb.begin(), rem_ucb.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            for (size_t i = 0; i < std::min<size_t>(rem_ucb.size(), 8); ++i) {
                elites.push_back(niches[rem_ucb[i].second].champ.genome);
            }
        }

        double rsum = 0; int rcnt = 0;
        std::vector<float> ratios;
        FlexCalib base_c = make_default_flex_calib();
        base_c.c_compute = 1.0f; base_c.c_softmax = 1.0f; base_c.c_hbm = 1.0f;
        base_c.feat_weight = 0.0f;
        for (int n = 0; n < kFlexNiches; ++n) base_c.niche_ucb_bonus[n] = 0.0f;
        for (const auto &o : all_obs) {
            if (o.regs > 0 && o.spill == 0) {
                rsum += (o.regs - o.genome.est_regs(wl.D));
                ++rcnt;
            }
            if (o.passed) {
                auto bev = eval_flex_t0(o.genome, arch0, base_c, wp);
                ratios.push_back(o.real_ms / std::max(bev.est_ms, 1e-4f));
            }
        }
        if (rcnt >= 2) cal.reg_bias = std::max(-32.0f, std::min(64.0f, (float)(rsum / rcnt)));
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            float mr = std::max(0.8f, std::min(5.0f, ratios[ratios.size() / 2]));
            cal.c_compute = 0.6f * cal.c_compute + 0.4f * mr;
            cal.c_softmax = 0.6f * cal.c_softmax + 0.4f * mr;
        }

        double n_spd_sum[kFlexNiches] = {};
        int    n_spd_cnt[kFlexNiches] = {};
        FlexCalib phys_c = make_default_flex_calib();
        phys_c.c_compute = cal.c_compute; phys_c.c_softmax = cal.c_softmax; phys_c.c_hbm = cal.c_hbm;
        phys_c.feat_weight = 0.0f;
        for (int n = 0; n < kFlexNiches; ++n) {
            phys_c.niche_ucb_bonus[n] = 0.0f;
            phys_c.niche_reg_bias[n]  = (niches[n].n_reg_obs > 0)
                ? (float)((niches[n].sum_reg_err + 2.0 * cal.reg_bias) / (niches[n].n_reg_obs + 2.0))
                : cal.reg_bias;
        }
        for (const auto &o : passed) {
            int nid = flex_niche_id(o.genome);
            auto pev = eval_flex_t0(o.genome, arch0, phys_c, wp);
            double lr = std::log((double)o.real_ms / std::max((double)pev.est_ms, 1e-4));
            n_spd_sum[nid] += lr;
            n_spd_cnt[nid] += 1;
        }
        int tried_niches = 0;
        double niche_H = 0.0;
        for (int n = 0; n < kFlexNiches; ++n) {
            const auto &nc = niches[n];
            cal.niche_reg_bias[n] = std::max(-48.0f, std::min(72.0f, phys_c.niche_reg_bias[n]));
            cal.niche_has_verified[n] = nc.has_champ ? 1 : 0;
            if (n_spd_cnt[n] > 0) {
                double sr = n_spd_sum[n] / (double)(n_spd_cnt[n] + 1.5);
                cal.niche_speed_resid[n] = std::max(-0.55f, std::min(0.55f, (float)sr));
            } else {
                cal.niche_speed_resid[n] = 0.0f;
            }
            if (nc.n_passed == 0 && nc.n_spilled > 0) {
                cal.niche_spill_pen[n] = std::min(1.40f, 0.45f * (float)nc.n_spilled);
            } else if (nc.n_passed > 0) {
                float srate = (float)nc.n_spilled / (float)std::max(nc.n_trials, 1);
                cal.niche_spill_pen[n] = 0.12f * srate;
            } else {
                cal.niche_spill_pen[n] = 0.0f;
            }
            cal.niche_ucb_bonus[n] = -0.06f / std::sqrt((float)nc.n_trials + 1.0f);
            if (nc.n_trials > 0) {
                tried_niches++;
                double p = (double)nc.n_trials / (double)std::max(eval_idx, 1);
                niche_H -= p * std::log2(p);
            }
        }

        if (passed.size() >= 6) {
            double mean_log_ms = 0.0;
            for (const auto &o : passed) mean_log_ms += std::log((double)o.real_ms);
            mean_log_ms /= (double)passed.size();

            double csum[kFlexCoords][kFlexMaxVal] = {};
            int    ccnt[kFlexCoords][kFlexMaxVal] = {};
            for (const auto &o : passed) {
                double rel = std::log((double)o.real_ms) - mean_log_ms;
                for (int d = 0; d < kFlexCoords; ++d) {
                    int v = flex_getc(o.genome, d);
                    if (v < kFlexMaxVal) { csum[d][v] += rel; ccnt[d][v] += 1; }
                }
            }
            for (int d = 0; d < kFlexCoords; ++d) {
                int lim = flex_clim(d, wp.mode, wp.is_bf16);
                for (int v = 0; v < lim; ++v) {
                    double w = (d < 5) ? 12.0 : 4.0;
                    double bonus = csum[d][v] / (ccnt[d][v] + w);
                    cal.coord_bonus[d][v] = std::max(-0.22f, std::min(0.22f, (float)bonus));
                }
            }
        }

        if (round_improved || (plot_every > 0 && ((rnd + 1) % plot_every == 0))) {
            invoke_plotter(csv_path, plot_prefix, plot_title);
            save_niches_csv();
        }

        printf("  [Tier-2 QD   ] verified=%zu/%zu | niches=%zu/%d H=%.2fb | c_comp=%.2f reg=%+.1f | stag=%d | best=%.2f TF (%.3fx ref)\n",
               passed.size(), all_obs.size(), active_niches.size(), tried_niches, niche_H,
               cal.c_compute, cal.reg_bias, stagnation_rounds,
               has_best ? best.real_tf : 0.0f,
               has_best ? best.speedup_vs_ref : 0.0f);
        std::fflush(stdout);
    }

    invoke_plotter(csv_path, plot_prefix, plot_title);
    save_niches_csv();
    cudaSetDevice(t0_gpu);
    if (d_cal) cudaFree(d_cal);
    cudaSetDevice(t1_gpu);

    printf("\n===========================================================================\n");
    if (has_best) {
        save_flex_artifacts(out_prefix, best, arch1, wl, eval_idx, elapsed_sec(), ext_ref_tf);
        // Export BOTH top-3 by drift-proof speedup_vs_ref AND top-2 by raw peak_tf for final shootout!
        std::vector<int> top_sp;
        for (int i = 0; i < kFlexNiches; ++i) if (niches[i].has_champ) top_sp.push_back(i);
        std::sort(top_sp.begin(), top_sp.end(), [&](int a, int b) {
            return niches[a].champ.speedup_vs_ref > niches[b].champ.speedup_vs_ref;
        });
        for (size_t k = 0; k < std::min<size_t>(top_sp.size(), 3); ++k) {
            save_flex_artifacts(out_prefix + "_top" + std::to_string(k + 1),
                                niches[top_sp[k]].champ, arch1, wl, eval_idx, elapsed_sec(), ext_ref_tf);
        }
        std::vector<int> top_tf = top_sp;
        std::sort(top_tf.begin(), top_tf.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        for (size_t k = 0; k < std::min<size_t>(top_tf.size(), 2); ++k) {
            save_flex_artifacts(out_prefix + "_peaktf" + std::to_string(k + 1),
                                niches[top_tf[k]].champ, arch1, wl, eval_idx, elapsed_sec(), ext_ref_tf);
        }
        printf(" BEST EVOLVED ADA sm_%d FLEXATTENTION (%s)\n", arch1.sm_arch, out_prefix.c_str());
        printf("   Workload: %s %s | B=%d Hq=%d Hkv=%d Nq=%d Nkv=%d D=%d W=%d S=%d cap=%.1f\n",
               flex_mode_name(wl.mode), flex_dtype_name(wl.dtype),
               wl.B, wl.Hq, wl.Hkv, wl.Nq, wl.Nkv, wl.D, wl.window, wl.sinks, wl.softcap);
        printf("   Genome:   %s\n", flex_ada_summary(best.genome, wl.D).c_str());
        printf("   Real GPU: %.3f ms | %.2f TFLOPS | %.3fx vs PinnedRef (%.3f ms, %.2f TF)",
               best.real_ms, best.real_tf, best.speedup_vs_ref, best.ref_ms, best.ref_tf);
        if (ext_ref_tf > 0.0f) printf(" | %.3fx vs ExtRef (%.2f TF)", best.real_tf / ext_ref_tf, ext_ref_tf);
        printf("\n");
        printf("   Audit:    regs=%d | spill=0 B | maxErr_aligned=%.2e | maxErr_nondiv=%.2e\n",
               best.regs, best.max_err_aligned, best.max_err_nondiv);
        printf("   History:  %s (%d Tier-1 evals in %.1fs)\n", csv_path.c_str(), eval_idx, elapsed_sec());
        printf("   Plots:    %s_curve.svg & %s_curve.png\n", plot_prefix.c_str(), plot_prefix.c_str());
        printf("   Exported: checkpoints/%s_best.cu\n", out_prefix.c_str());
    } else {
        printf(" No candidate passed all Tier-1 gates.\n");
    }
    printf("===========================================================================\n");

    return has_best ? 0 : 1;
}
