// CuBean — Closed-Loop Dual-V100 PT-DHMC Evolver V2 for Tensor-Core FlashAttention-2 / SDPA
//
// 18-Coordinate Volta sm_70 HMMA.884 FlashAttention-2 Search Space (~19.9M kernels):
//   - Tile geometry (warps, wm_t, Bc up to 128), Q placement (REG vs SMEM),
//     KV pipeline (1bufKV, simKV, 2xKV, regPrefetch_KV), P staging (REG_SHFL vs SMEM),
//     XOR swizzle (0..4), PTX ex2.approx.ftz / exp2f / expf, LDG.128 vs LDG.64,
//     snake HMMA, unbranched interior causal, 5 CTA schedulers, lazy O rescaling,
//     GEMM1 & GEMM2 double-buffered LDS.64 fragments, P-shfl interleaving,
//     __launch_bounds__ minBlocks, and direct CU_JIT_MAX_REGISTERS budgeting.
//
// Defense-in-Depth Anti-Reward-Hacking Gates (NEVER weakened):
//   1. Hard 0-byte register spill gate (ptxas audit via Driver API)
//   2. Poison-NaN + Canary guard bands + 100% full-tensor GPU audit against independent
//      FP64-accumulated attention oracle on BOTH aligned (N=128) and non-divisible (N=137) shapes!
//   3. Mandatory L2-flushed paired A/B/A/B timing against cuBLAS FP16 Tensor Core SDPA!
//   4. New-Record Confirmation Gate: every new global best must pass a 3rd fresh-seed non-divisible
//      (N=193) FP64 verification AND a 21-iteration L2-flushed paired A/B re-benchmark!
//
// Usage:
//   ./build/evolve_sdpa_v100 [--BH 16] [--N 4096] [--D 64] [--causal 1]
//                            [--duration-sec 7200] [--rounds 0] [--batch 8]
//                            [--t0-gpu 0] [--t1-gpu 1] [--out-prefix NAME] [--plot-every 5]

#include "cubean/arch_profile.h"
#include "cubean/anti_hack.h"
#include "cubean/flash_attn.h"
#include "cubean/sdpa_volta_hmma.h"
#include "tier1/nvrtc_driver.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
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
// Strong Fair Baseline: cuBLAS FP16 Tensor Core SDPA
//   1. S[BH, N, N] (FP32) = Q[BH, N, D] @ K[BH, N, D]^T   via cublasGemmStridedBatchedEx (TC)
//   2. P[BH, N, N] (FP16) = softmax(S * scale + causal)   via fast vectorized warp-softmax
//   3. O[BH, N, D] (FP32) = P[BH, N, N] @ V[BH, N, D]     via cublasGemmStridedBatchedEx (TC)
// ============================================================================
__global__ void fast_warp_softmax_f32_to_f16_kernel(
    const float * __restrict__ S,
    __half      * __restrict__ P,
    int BH, int N, float scale, int causal
) {
    int bh  = blockIdx.y;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bh >= BH || row >= N) return;

    const float *sr = S + ((size_t)bh * N + row) * N;
    __half      *pr = P + ((size_t)bh * N + row) * N;
    int lim = causal ? (row + 1) : N;

    float mx = -1e30f;
    for (int c = lane; c < lim; c += 32) mx = fmaxf(mx, sr[c] * scale);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

    float sum = 0.0f;
    for (int c = lane; c < lim; c += 32) sum += __expf(sr[c] * scale - mx);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    for (int c = lane; c < N; c += 32) {
        float v = (c < lim) ? (__expf(sr[c] * scale - mx) * inv_sum) : 0.0f;
        pr[c] = __float2half_rn(v);
    }
}

__global__ void f32_to_f16_vec_kernel(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void f16_to_f32_vec_kernel(const __half * __restrict__ src, float * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

inline bool run_cublas_fp16_sdpa(
    cublasHandle_t handle,
    const __half *dQ, const __half *dK, const __half *dV,
    float *dS_work, __half *dP_work, float *dO,
    int BH, int N, int D, float scale, int causal
) {
    float alpha = 1.0f, beta = 0.0f;
    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, N, D,
            &alpha,
            dK, CUDA_R_16F, D, (long long)N * D,
            dQ, CUDA_R_16F, D, (long long)N * D,
            &beta,
            dS_work, CUDA_R_32F, N, (long long)N * N,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    int warps_per_blk = 4;
    dim3 sgrd((N + warps_per_blk - 1) / warps_per_blk, BH);
    fast_warp_softmax_f32_to_f16_kernel<<<sgrd, warps_per_blk * 32>>>(dS_work, dP_work, BH, N, scale, causal);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            D, N, N,
            &alpha,
            dV, CUDA_R_16F, D, (long long)N * D,
            dP_work, CUDA_R_16F, N, (long long)N * N,
            &beta,
            dO, CUDA_R_32F, D, (long long)N * D,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return true;
}

// ============================================================================
// Tier-0 Physics-Constrained Roofline Surrogate + 16,384-Chain Warp PT-DHMC
// V3: MAP-Elites Quality-Diversity Archive + Decoupled Per-Niche Calibration!
// ============================================================================
static constexpr int kSdpaCoords  = 20;
static constexpr int kSdpaMaxVal  = 9;
static constexpr int kSdpaNiches  = 320; // 4 warps x 2 wm_t x 4 Bc x 2 Q x 5 KV

__host__ __device__ __forceinline__ int sdpa_niche_id(const SdpaVoltaGenome &g) {
    int w  = g.warps_idx & 3;
    int wm = g.wm_t_idx & 1;
    int bc = g.bc_idx & 3;
    int q  = g.q_in_reg & 1;
    int kv = g.kv_stage_mode % 5;
    return ((((w * 2 + wm) * 4 + bc) * 2 + q) * 5 + kv);
}

__host__ __device__ __forceinline__ int sdpa_clim(int d) {
    switch (d) {
        case 0: return 4;  // warps_idx: 2, 4, 6, 8
        case 1: return 2;  // wm_t_idx: 1, 2
        case 2: return 4;  // bc_idx: 16, 32, 64, 128
        case 3: return 2;  // q_in_reg: 0, 1
        case 4: return 5;  // kv_stage_mode: 1bufKV, simKV, 2xKV, regPF, simPF
        case 5: return 2;  // p_staging: SHFL, SMEM
        case 6: return 5;  // swz_B: 0..4
        case 7: return 3;  // exp_mode: ptxEx2, exp2f, expf
        case 8: return 2;  // vec_load: 64b, 128b
        case 9: return 2;  // mma_order: row_major, snake
        case 10: return 2; // causal_fast: 0, 1
        case 11: return 5; // cta_sched: lin, revC, bhS2, bhS4, rbhS4
        case 12: return 2; // lazy_rescale: 0, 1
        case 13: return 2; // gemm1_dbuf: 0, 1
        case 14: return 2; // gemm2_dbuf: 0, 1
        case 15: return 2; // shfl_interleave: 0, 1
        case 16: return 3; // max_ctas_hint: 1, 2, 3
        case 17: return 9; // maxrreg_idx: auto, 96, 112, 128, 144, 160, 168, 192, 224
        case 18: return 4; // unroll_mode: uF, u4, u2, u1
        case 19: return 2; // pack_mode: shift_or, ptx_prmt
        default: return 1;
    }
}

__host__ __device__ __forceinline__ uint8_t sdpa_getc(const SdpaVoltaGenome &g, int d) {
    switch (d) {
        case 0: return g.warps_idx;       case 1: return g.wm_t_idx;
        case 2: return g.bc_idx;          case 3: return g.q_in_reg;
        case 4: return g.kv_stage_mode;   case 5: return g.p_staging;
        case 6: return g.swz_B;           case 7: return g.exp_mode;
        case 8: return g.vec_load;        case 9: return g.mma_order;
        case 10: return g.causal_fast;    case 11: return g.cta_sched;
        case 12: return g.lazy_rescale;   case 13: return g.gemm1_dbuf;
        case 14: return g.gemm2_dbuf;     case 15: return g.shfl_interleave;
        case 16: return g.max_ctas_hint;  case 17: return g.maxrreg_idx;
        case 18: return g.unroll_mode;    case 19: return g.pack_mode;
        default: return 0;
    }
}

__host__ __device__ __forceinline__ void sdpa_setc(SdpaVoltaGenome &g, int d, uint8_t v) {
    switch (d) {
        case 0: g.warps_idx = v; break;       case 1: g.wm_t_idx = v; break;
        case 2: g.bc_idx = v; break;          case 3: g.q_in_reg = v; break;
        case 4: g.kv_stage_mode = v; break;   case 5: g.p_staging = v; break;
        case 6: g.swz_B = v; break;           case 7: g.exp_mode = v; break;
        case 8: g.vec_load = v; break;        case 9: g.mma_order = v; break;
        case 10: g.causal_fast = v; break;    case 11: g.cta_sched = v; break;
        case 12: g.lazy_rescale = v; break;   case 13: g.gemm1_dbuf = v; break;
        case 14: g.gemm2_dbuf = v; break;     case 15: g.shfl_interleave = v; break;
        case 16: g.max_ctas_hint = v; break;  case 17: g.maxrreg_idx = v; break;
        case 18: g.unroll_mode = v; break;    case 19: g.pack_mode = v; break;
        default: break;
    }
}

struct SdpaCalib {
    float c_compute   = 1.35f;
    float c_softmax   = 1.25f;
    float c_hbm       = 1.15f;
    float reg_bias    = 12.0f;
    float feat_weight = 0.35f;
    float coord_bonus[kSdpaCoords][kSdpaMaxVal]; // Empirical log-time residual per gene value
    // Decoupled per-niche calibration (320 exact macro-architectural niches):
    float   niche_reg_bias[kSdpaNiches];         // Empirical register offset per niche
    float   niche_speed_resid[kSdpaNiches];      // Verified-only log(real_ms / base_pred_ms)
    float   niche_spill_pen[kSdpaNiches];        // Decoupled spill penalty (small once verified!)
    float   niche_ucb_bonus[kSdpaNiches];        // Mild exploration bonus for under-sampled niches
    uint8_t niche_has_verified[kSdpaNiches];     // 1 => proven 0-spill interior exists!
};

inline SdpaCalib make_default_sdpa_calib() {
    SdpaCalib c{};
    for (int d = 0; d < kSdpaCoords; ++d)
        for (int v = 0; v < kSdpaMaxVal; ++v) c.coord_bonus[d][v] = 0.0f;
    for (int n = 0; n < kSdpaNiches; ++n) {
        c.niche_reg_bias[n]     = 12.0f;
        c.niche_speed_resid[n]  = 0.0f;
        c.niche_spill_pen[n]    = 0.0f;
        c.niche_ucb_bonus[n]    = -0.05f;
        c.niche_has_verified[n] = 0;
    }
    return c;
}

struct SdpaT0Out {
    float energy;
    float est_ms;
    float est_tflops;
    int   smem;
    int   regs;
    int   feasible;
};

__host__ __device__ __forceinline__ SdpaT0Out eval_sdpa_t0(
    const SdpaVoltaGenome &g, const ArchProfile &arch, const SdpaCalib &cal,
    int BH, int N, int D, int causal
) {
    SdpaT0Out o{};
    int br = g.Br(), bc = g.Bc(), thr = g.threads();
    int smem = g.smem_bytes(D);
    int nid  = sdpa_niche_id(g);
    int regs = g.est_regs(D) + static_cast<int>(cal.niche_reg_bias[nid]);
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
    // Decoupled register feasibility:
    // If this niche ALREADY has verified 0-spill kernels and mr==0, never hard-lock it out!
    int slack = (mr > 0) ? 8 : 16;
    if (regs > eff_reg_lim + slack) {
        float ov = static_cast<float>(regs - (eff_reg_lim + slack)) / 48.0f;
        if (mr == 0 && cal.niche_has_verified[nid]) {
            phi_hw += 0.20f * ov; // soft nudge only; keep feasible!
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

    int total_ctas = BH * ((N + br - 1) / br);
    int max_act = ctas_sm * arch.num_sms;
    int waves = (total_ctas + max_act - 1) / max_act;
    float wave_eff = static_cast<float>(total_ctas) / static_cast<float>(waves * max_act);

    double flops = (causal ? 2.0 : 4.0) * (double)BH * (double)N * (double)N * (double)D;
    float active_warps = static_cast<float>(ctas_sm * g.num_warps());
    float occ_eff  = fminf(1.0f, 0.48f + 0.52f * fminf(1.0f, active_warps / 16.0f));
    float q_eff    = g.q_in_reg ? 1.00f : 0.92f;
    float p_eff    = (g.p_staging == 0) ? 1.00f : 0.90f;
    int kv = g.kv_stage_mode % 5;
    float kv_eff   = (kv == 3) ? 1.04f : ((kv == 4) ? 1.03f : ((kv == 2) ? 1.00f : ((kv == 1) ? 0.94f : 0.85f)));
    float cta_hide = (ctas_sm >= 3) ? 1.08f : ((ctas_sm >= 2) ? 1.04f : 1.00f);
    float swz_eff  = (g.swz_B >= 4) ? 1.00f : ((g.swz_B == 3) ? 0.96f : ((g.swz_B == 2) ? 0.88f : 0.78f));
    float vec_eff  = g.vec_load ? 1.00f : 0.90f;
    float ord_eff  = g.mma_order ? 1.00f : 0.97f;
    float db_eff   = (1.0f + (g.gemm1_dbuf ? 0.025f : 0.0f) + (g.gemm2_dbuf ? 0.025f : 0.0f));
    float sched_eff = (causal && (g.cta_sched == 1 || g.cta_sched == 4)) ? 1.03f
                    : ((g.cta_sched == 2 || g.cta_sched == 3) ? 1.01f : 1.00f);
    float cfast_eff = (causal && g.causal_fast) ? 1.00f : (causal ? 0.88f : 1.00f);

    float bc_eff = (bc >= 128) ? 1.02f : ((bc >= 64) ? 1.00f : ((bc >= 32) ? 0.95f : 0.80f));
    float comp_eff = occ_eff * cta_hide * q_eff * p_eff * kv_eff * swz_eff * ord_eff * db_eff * sched_eff * bc_eff * wave_eff;
    if (comp_eff < 0.08f) comp_eff = 0.08f;

    double t_mma_ms = (cal.c_compute * flops) / ((double)arch.wmma_fp16_tflops * comp_eff * 1e9);
    float exp_cost = (g.exp_mode == 0) ? 3.5f : ((g.exp_mode == 1) ? 5.2f : 12.0f);
    float lazy_mult = g.lazy_rescale ? 0.86f : 1.00f;
    double sm_ops = (causal ? 0.5 : 1.0) * (double)BH * (double)N * (double)N * (double)(exp_cost * lazy_mult);
    double t_sm_ms = (cal.c_softmax * sm_ops) / ((double)arch.ffma_tflops * cfast_eff * occ_eff * 1e9);
    double kv_reuse = (causal ? 0.5 : 1.0) * (double)((N + br - 1) / br);
    double bytes = (double)BH * (double)N * (double)D * (2.0 + 4.0 + 4.0 * kv_reuse);
    double t_hbm_ms = (cal.c_hbm * bytes) / ((double)arch.hbm_bw_gbs * vec_eff * 1e6);

    double t_est = fmax(t_mma_ms + t_sm_ms, t_hbm_ms) + 0.25 * fmin(t_mma_ms + t_sm_ms, t_hbm_ms);

    float feat_adj = 0.0f;
    for (int d = 0; d < kSdpaCoords; ++d) {
        int v = sdpa_getc(g, d);
        if (v < kSdpaMaxVal) feat_adj += cal.coord_bonus[d][v];
    }

    o.est_ms     = static_cast<float>(t_est);
    o.est_tflops = static_cast<float>(flops / (t_est * 1e9));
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

struct SdpaChainBest {
    SdpaVoltaGenome genome;
    SdpaT0Out       eval;
    int             lane;
};

namespace sdpa_dhmc {

__device__ __forceinline__ uint64_t xs64(uint64_t &s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
__device__ __forceinline__ float ru01(uint64_t &s) { return ((uint32_t)(xs64(s) >> 40) + 1.0f) * (1.0f / 16777216.0f); }

__global__ void sdpa_pt_dhmc_kernel(
    int chains, int budget, float T_min, float T_max, uint64_t seed,
    ArchProfile arch, const SdpaCalib *d_cal, int BH, int N, int D, int causal,
    const SdpaVoltaGenome *d_elites, int n_elites,
    SdpaChainBest *d_out, unsigned long long *d_evals
) {
    const SdpaCalib &cal = *d_cal;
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
    SdpaVoltaGenome cur{};
    if (n_elites > 0 && ((tid >> 5) % 10) < 5) {
        cur = d_elites[(tid >> 5) % n_elites];
        int kicks = (lane > 0) ? (1 + lane / 5) : 0;
        for (int k = 0; k < kicks; ++k) {
            int d = (int)(xs64(rng) % kSdpaCoords);
            sdpa_setc(cur, d, (uint8_t)(xs64(rng) % sdpa_clim(d)));
        }
    } else {
        for (int d = 0; d < kSdpaCoords; ++d) sdpa_setc(cur, d, (uint8_t)(xs64(rng) % sdpa_clim(d)));
    }

    SdpaT0Out cur_ev = eval_sdpa_t0(cur, arch, cal, BH, N, D, causal);
    SdpaVoltaGenome best_g = cur;
    SdpaT0Out best_ev = cur_ev;
    int evals = 1, traj = 0, parity = 0;

    float mom[kSdpaCoords];
    int8_t dir[kSdpaCoords];
    uint8_t ord[kSdpaCoords];
    for (int d = 0; d < kSdpaCoords; ++d) ord[d] = (uint8_t)d;

    while (true) {
        bool alive = (evals < budget);
        if (use_pt) { if (!__any_sync(0xFFFFFFFFu, alive)) break; }
        else        { if (!alive) break; }

        if (alive) {
            for (int d = 0; d < kSdpaCoords; ++d) {
                mom[d] = -logf(ru01(rng));
                dir[d] = (xs64(rng) & 1ULL) ? 1 : -1;
            }
            for (int i = kSdpaCoords - 1; i > 0; --i) {
                int j = (int)(xs64(rng) % (uint64_t)(i + 1));
                uint8_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            }
            for (int sw = 0; sw < 2 && evals < budget; ++sw) {
                for (int ci = 0; ci < kSdpaCoords && evals < budget; ++ci) {
                    int d = ord[ci];
                    uint8_t ov = sdpa_getc(cur, d);
                    int nv = (int)ov + dir[d];
                    if (nv < 0 || nv >= sdpa_clim(d)) { dir[d] = -dir[d]; ++evals; continue; }
                    sdpa_setc(cur, d, (uint8_t)nv);
                    SdpaT0Out pev = eval_sdpa_t0(cur, arch, cal, BH, N, D, causal);
                    ++evals;
                    float du = (pev.energy - cur_ev.energy) * inv_T;
                    if (mom[d] > du) {
                        mom[d] -= du;
                        cur_ev = pev;
                        if (cur_ev.energy < best_ev.energy) { best_g = cur; best_ev = cur_ev; }
                    } else {
                        sdpa_setc(cur, d, ov);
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

} // namespace sdpa_dhmc

static uint64_t hash_sdpa(const SdpaVoltaGenome &g) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&g);
    for (size_t i = 0; i < sizeof(g); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// ============================================================================
// Persistent Tier-1 Verification & Benchmark Workspace (Zero Weakening, 4-5x Faster Screening!)
// ============================================================================
struct VerifyCase {
    int BH = 0, N = 0, D = 0, causal = 1;
    __half *dQh = nullptr, *dKh = nullptr, *dVh = nullptr;
    float  *dRef = nullptr;
    GuardedOutputBuffer out_buf;

    void init(int vBH, int vN, int vD, int vCausal, uint64_t seed) {
        release();
        BH = vBH; N = vN; D = vD; causal = vCausal;
        size_t sz = (size_t)BH * N * D;
        std::vector<float> hQ(sz), hK(sz), hV(sz);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < sz; ++i) { hQ[i] = nd(rng); hK[i] = nd(rng); hV[i] = nd(rng); }
        float *dQf, *dKf, *dVf;
        cudaMalloc(&dQf, sz * 4); cudaMalloc(&dKf, sz * 4); cudaMalloc(&dVf, sz * 4);
        cudaMalloc(&dRef, sz * 4);
        cudaMalloc(&dQh, sz * 2); cudaMalloc(&dKh, sz * 2); cudaMalloc(&dVh, sz * 2);
        cudaMemcpy(dQf, hQ.data(), sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dKf, hK.data(), sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dVf, hV.data(), sz * 4, cudaMemcpyHostToDevice);
        f32_to_f16_vec_kernel<<<(sz + 255) / 256, 256>>>(dQf, dQh, sz);
        f32_to_f16_vec_kernel<<<(sz + 255) / 256, 256>>>(dKf, dKh, sz);
        f32_to_f16_vec_kernel<<<(sz + 255) / 256, 256>>>(dVf, dVh, sz);
        f16_to_f32_vec_kernel<<<(sz + 255) / 256, 256>>>(dQh, dQf, sz);
        f16_to_f32_vec_kernel<<<(sz + 255) / 256, 256>>>(dKh, dKf, sz);
        f16_to_f32_vec_kernel<<<(sz + 255) / 256, 256>>>(dVh, dVf, sz);

        float scale = 1.0f / std::sqrt((float)D);
        dim3 rgrd((N + 63) / 64, BH);
        naive_fp64_attention_ref_kernel<<<rgrd, 64>>>(dQf, dKf, dVf, dRef, BH, N, D, scale, causal);
        cudaDeviceSynchronize();
        cudaFree(dQf); cudaFree(dKf); cudaFree(dVf);
        out_buf.alloc(sz);
    }

    AccuracyReport run_verify(CUfunction func, const SdpaVoltaGenome &g, int smem) {
        prepare_poison_and_canaries(out_buf);
        cudaDeviceSynchronize();
        float scale = 1.0f / std::sqrt((float)D);
        unsigned int gx = (unsigned int)((N + g.Br() - 1) / g.Br());
        void *args[] = {&dQh, &dKh, &dVh, &out_buf.d_out, &BH, &N, &scale};
        CUresult cr = cuLaunchKernel(func, gx, (unsigned int)BH, 1,
                                     (unsigned int)g.threads(), 1, 1, (unsigned int)smem, nullptr, args, nullptr);
        cudaError_t ce = cudaDeviceSynchronize();
        VerifyContract vc{};
        vc.mode = VerifyMode::EXACT;
        vc.max_abs_err = 3e-3f;
        if (cr != CUDA_SUCCESS || ce != cudaSuccess) {
            AccuracyReport ar{};
            ar.passed = false;
            ar.fail_reason = "LAUNCH_OR_SYNC_ERR";
            return ar;
        }
        return audit_output_full(out_buf, dRef, vc);
    }

    void release() {
        if (dQh) { cudaFree(dQh); dQh = nullptr; }
        if (dKh) { cudaFree(dKh); dKh = nullptr; }
        if (dVh) { cudaFree(dVh); dVh = nullptr; }
        if (dRef) { cudaFree(dRef); dRef = nullptr; }
        out_buf.free_buf();
    }
    ~VerifyCase() { release(); }
};

struct SdpaTier1Workspace {
    int BH = 0, N = 0, D = 0, causal = 1;
    VerifyCase vc_aligned, vc_nondiv;
    __half *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dP_work = nullptr;
    float  *dO = nullptr, *dO_ref = nullptr, *dS_work = nullptr;

    void init(int bh, int n, int d, int cs) {
        BH = bh; N = n; D = d; causal = cs;
        vc_aligned.init(4, 128, D, causal, 701ULL);
        vc_nondiv.init(3, 137, D, causal, 702ULL);

        size_t sz = (size_t)BH * N * D;
        size_t s_sz = (size_t)BH * N * N;
        cudaMalloc(&dQ, sz * 2); cudaMalloc(&dK, sz * 2); cudaMalloc(&dV, sz * 2);
        cudaMalloc(&dO, sz * 4); cudaMalloc(&dO_ref, sz * 4);
        cudaMalloc(&dS_work, s_sz * 4); cudaMalloc(&dP_work, s_sz * 2);

        // High-entropy realistic FP16 inputs (never zeros or identical Q/K/V!)
        size_t chunk = std::min<size_t>(sz, 1 << 18);
        std::vector<__half> hQ(chunk), hK(chunk), hV(chunk);
        std::mt19937_64 rng(20261218ULL);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < chunk; ++i) {
            hQ[i] = __float2half_rn(nd(rng));
            hK[i] = __float2half_rn(nd(rng));
            hV[i] = __float2half_rn(nd(rng));
        }
        for (size_t off = 0; off < sz; off += chunk) {
            size_t ch = std::min(chunk, sz - off);
            cudaMemcpy(dQ + off, hQ.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dK + off, hK.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dV + off, hV.data(), ch * 2, cudaMemcpyHostToDevice);
        }
        cudaDeviceSynchronize();
    }

    ~SdpaTier1Workspace() {
        if (dQ) cudaFree(dQ);
        if (dK) cudaFree(dK);
        if (dV) cudaFree(dV);
        if (dO) cudaFree(dO);
        if (dO_ref) cudaFree(dO_ref);
        if (dS_work) cudaFree(dS_work);
        if (dP_work) cudaFree(dP_work);
    }
};

struct SdpaObs {
    SdpaVoltaGenome genome;
    SdpaT0Out       t0;
    bool            passed = false;
    bool            confirmed_record = false;
    int             regs = 0;
    int             spill = 0;
    float           real_ms = 0.0f;
    float           real_tf = 0.0f;
    float           cublas_ms = 0.0f;
    float           cublas_tf = 0.0f;
    float           speedup = 0.0f;
    double          max_err_aligned = 0.0;
    double          max_err_nondiv = 0.0;
    std::string     fail_reason;
    std::string     source_tag;
};

static SdpaObs eval_sdpa_tier1(
    const SdpaVoltaGenome &g,
    const ArchProfile &arch,
    cublasHandle_t cublas,
    L2CacheFlusher &flusher,
    SdpaTier1Workspace &ws,
    const std::string &kname,
    float cur_best_ms,
    int eval_idx
) {
    SdpaObs obs{};
    obs.genome = g;
    int D = ws.D, BH = ws.BH, N = ws.N, causal = ws.causal;
    int smem = g.smem_bytes(D);
    if (smem > arch.max_smem_per_block_optin) { obs.fail_reason = "SMEM_OVERFLOW"; return obs; }

    std::string src = emit_sdpa_volta_hmma_kernel(g, D, causal, kname);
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

    float scale = 1.0f / std::sqrt((float)D);
    unsigned int gx = (unsigned int)((N + g.Br() - 1) / g.Br());
    double flops = (causal ? 2.0 : 4.0) * (double)BH * (double)N * (double)N * (double)D;

    auto run_cand = [&]() -> bool {
        void *args[] = {&ws.dQ, &ws.dK, &ws.dV, &ws.dO, &BH, &N, &scale};
        return (cuLaunchKernel(ck.func, gx, (unsigned int)BH, 1,
                               (unsigned int)g.threads(), 1, 1, (unsigned int)smem, nullptr, args, nullptr) == CUDA_SUCCESS);
    };
    auto run_ref = [&]() -> bool {
        return run_cublas_fp16_sdpa(cublas, ws.dQ, ws.dK, ws.dV, ws.dS_work, ws.dP_work, ws.dO_ref, BH, N, D, scale, causal);
    };

    auto tr = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 3, 11);
    if (!tr.ok) { obs.fail_reason = "BENCH_FAIL:" + tr.err; ck.release(); return obs; }

    // New-Record Confirmation Gate: fresh-seed non-divisible (N=193) FP64 verify + 21-iter L2-flushed A/B!
    if (cur_best_ms <= 0.0f || tr.cand_median_ms < cur_best_ms * 1.005f) {
        VerifyCase vc_fresh;
        vc_fresh.init(2, 193, D, causal, 9000ULL + (uint64_t)eval_idx * 131ULL);
        auto a3 = vc_fresh.run_verify(ck.func, g, smem);
        if (!a3.passed) {
            obs.fail_reason = "CONFIRM_VERIFY_N193:" + a3.fail_reason;
            ck.release();
            return obs;
        }
        obs.max_err_nondiv = std::max(obs.max_err_nondiv, a3.max_abs_err);
        auto tr2 = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 5, 21);
        if (!tr2.ok) { obs.fail_reason = "CONFIRM_BENCH_FAIL:" + tr2.err; ck.release(); return obs; }
        tr = tr2;
        if (cur_best_ms <= 0.0f || tr.cand_median_ms < cur_best_ms) obs.confirmed_record = true;
    }

    ck.release();
    obs.passed    = true;
    obs.real_ms   = tr.cand_median_ms;
    obs.real_tf   = tr.cand_tflops;
    obs.cublas_ms = tr.ref_median_ms;
    obs.cublas_tf = tr.ref_tflops;
    obs.speedup   = tr.relative_speedup;
    return obs;
}

static void save_best_artifacts(
    const std::string &prefix, const SdpaObs &best, int BH, int N, int D, int causal,
    int eval_idx, double elapsed_s
) {
    mkdir("checkpoints", 0755);
    std::string cu_p = "checkpoints/" + prefix + "_best.cu";
    {
        std::ofstream f(cu_p);
        f << emit_sdpa_volta_hmma_kernel(best.genome, D, causal, "cubean_evolved_sdpa_v100");
    }
    std::string js_p = "checkpoints/" + prefix + "_best.json";
    {
        std::ofstream f(js_p);
        f << "{\n"
          << "  \"prefix\": \"" << prefix << "\",\n"
          << "  \"BH\": " << BH << ", \"N\": " << N << ", \"D\": " << D << ", \"causal\": " << causal << ",\n"
          << "  \"eval_idx\": " << eval_idx << ", \"elapsed_s\": " << elapsed_s << ",\n"
          << "  \"real_ms\": " << best.real_ms << ", \"real_tflops\": " << best.real_tf << ",\n"
          << "  \"cublas_ms\": " << best.cublas_ms << ", \"cublas_tflops\": " << best.cublas_tf << ",\n"
          << "  \"speedup_vs_cublas\": " << best.speedup << ",\n"
          << "  \"regs\": " << best.regs << ", \"spill_bytes\": " << best.spill << ",\n"
          << "  \"smem_bytes\": " << best.genome.smem_bytes(D) << ",\n"
          << "  \"max_err_aligned\": " << best.max_err_aligned << ",\n"
          << "  \"max_err_nondiv\": " << best.max_err_nondiv << ",\n"
          << "  \"genome_summary\": \"" << sdpa_genome_summary(best.genome, D) << "\"\n"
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

int main(int argc, char **argv) {
    int BH = 16, N = 4096, D = 64, causal = 1;
    int rounds = 0, duration_sec = 0, batch_k = 8, chains = 16384, budget = 260;
    int plot_every = 5;
    int t0_gpu = 0, t1_gpu = 1;
    uint64_t base_seed = 20261218ULL;
    std::string out_prefix;

    int dev_cnt = 0; cudaGetDeviceCount(&dev_cnt);
    if (dev_cnt < 2) t1_gpu = 0;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--BH") && i + 1 < argc) BH = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--N") && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--D") && i + 1 < argc) D = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--causal") && i + 1 < argc) causal = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--duration-sec") && i + 1 < argc) duration_sec = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) batch_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t0-gpu") && i + 1 < argc) t0_gpu = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t1-gpu") && i + 1 < argc) t1_gpu = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--out-prefix") && i + 1 < argc) out_prefix = argv[++i];
        else if (!std::strcmp(argv[i], "--plot-every") && i + 1 < argc) plot_every = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) base_seed = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
    }
    if (rounds == 0 && duration_sec == 0) rounds = 6;
    if (out_prefix.empty()) {
        out_prefix = "sdpa_v100_v2_BH" + std::to_string(BH) + "_N" + std::to_string(N) +
                     "_D" + std::to_string(D) + (causal ? "_causal" : "_full");
    }

    ArchProfile arch0{}, arch1{};
    if (!probe_arch_profile(t0_gpu, arch0)) return 1;
    if (!probe_arch_profile(t1_gpu, arch1)) return 1;

    cudaSetDevice(t1_gpu);
    cuInit(0);
    cublasHandle_t cublas{};
    cublasCreate(&cublas);
    cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);
    L2CacheFlusher flusher;
    flusher.init(arch1);
    SdpaTier1Workspace ws;
    ws.init(BH, N, D, causal);

    mkdir("checkpoints", 0755);
    mkdir("plots", 0755);
    std::string csv_path = "checkpoints/" + out_prefix + "_history.csv";
    std::string plot_prefix = "plots/" + out_prefix;
    std::string plot_title = "CuBean PT-DHMC Volta HMMA.884 FA-2 (BH=" + std::to_string(BH) +
                             ", N=" + std::to_string(N) + ", D=" + std::to_string(D) +
                             (causal ? ", Causal)" : ", Full)");

    std::ofstream csv_f(csv_path);
    csv_f << "eval_idx,round,elapsed_s,source,passed,confirmed_record,real_ms,real_tf,"
          << "cublas_ms,cublas_tf,speedup,best_tf,best_speedup,regs,spill,smem,"
          << "err_aligned,err_nondiv,fail_reason,genome_summary\n";
    csv_f.flush();

    printf("===========================================================================\n");
    printf(" CuBean Volta HMMA.884 FlashAttention-2 V3 (MAP-Elites + Decoupled Calib)\n");
    printf("   Workload: BH=%d, N=%d, D=%d, causal=%d | GPU%d=Tier0, GPU%d=Tier1\n",
           BH, N, D, causal, t0_gpu, t1_gpu);
    printf("   Mode:     %s | batch=%d | CSV=%s\n",
           (duration_sec > 0) ? ("duration=" + std::to_string(duration_sec) + "s").c_str()
                              : ("rounds=" + std::to_string(rounds)).c_str(),
           batch_k, csv_path.c_str());
    printf("   Gates:    0B spill | FP64 oracle (N=128,137,+193 on record) | 21x confirm\n");
    printf("===========================================================================\n");
    std::fflush(stdout);

    struct NicheCell {
        bool    has_champ = false;
        SdpaObs champ{};
        int     n_trials = 0;
        int     n_passed = 0;
        int     n_spilled = 0;
        double  sum_reg_err = 0.0;
        int     n_reg_obs = 0;
    };
    std::vector<NicheCell> niches(kSdpaNiches);

    SdpaCalib cal = make_default_sdpa_calib();
    cudaSetDevice(t0_gpu);
    SdpaCalib *d_cal = nullptr;
    cudaMalloc(&d_cal, sizeof(SdpaCalib));
    cudaSetDevice(t1_gpu);

    std::vector<SdpaVoltaGenome> elites;
    std::vector<SdpaObs> all_obs;
    std::unordered_set<uint64_t> seen;
    bool has_best = false;
    SdpaObs best{};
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
        nf << "niche_id,n_trials,n_passed,pass_rate,peak_tf,peak_ms,speedup,regs,smem,champ_genome\n";
        std::vector<int> ids;
        for (int i = 0; i < kSdpaNiches; ++i) if (niches[i].has_champ) ids.push_back(i);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        for (int id : ids) {
            const auto &c = niches[id];
            double pr = (c.n_trials > 0) ? (100.0 * c.n_passed / c.n_trials) : 0.0;
            nf << id << "," << c.n_trials << "," << c.n_passed << "," << pr << ","
               << c.champ.real_tf << "," << c.champ.real_ms << "," << c.champ.speedup << ","
               << c.champ.regs << "," << c.champ.genome.smem_bytes(D) << ",\""
               << sdpa_genome_summary(c.champ.genome, D) << "\"\n";
        }
    };

    for (int rnd = 0; ; ++rnd) {
        if (duration_sec > 0 && elapsed_sec() >= (double)duration_sec) break;
        if (rounds > 0 && rnd >= rounds) break;

        // Tier 0: 16,384-chain warp-level PT-DHMC on t0_gpu (using MAP-Elites seeds & decoupled d_cal!)
        cudaSetDevice(t0_gpu);
        cudaMemcpy(d_cal, &cal, sizeof(SdpaCalib), cudaMemcpyHostToDevice);
        SdpaVoltaGenome *d_el = nullptr;
        if (!elites.empty()) {
            cudaMalloc(&d_el, elites.size() * sizeof(SdpaVoltaGenome));
            cudaMemcpy(d_el, elites.data(), elites.size() * sizeof(SdpaVoltaGenome), cudaMemcpyHostToDevice);
        }
        SdpaChainBest *d_out = nullptr;
        unsigned long long *d_ev = nullptr;
        cudaMalloc(&d_out, (size_t)chains * sizeof(SdpaChainBest));
        cudaMalloc(&d_ev, sizeof(unsigned long long));
        cudaMemset(d_ev, 0, sizeof(unsigned long long));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        sdpa_dhmc::sdpa_pt_dhmc_kernel<<<(chains + 255) / 256, 256>>>(
            chains, budget, 0.015f, 1.80f, base_seed + (uint64_t)rnd * 99991ULL,
            arch0, d_cal, BH, N, D, causal, d_el, (int)elites.size(), d_out, d_ev);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float t0_ms = 0; cudaEventElapsedTime(&t0_ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        unsigned long long h_ev = 0;
        cudaMemcpy(&h_ev, d_ev, sizeof(h_ev), cudaMemcpyDeviceToHost);
        std::vector<SdpaChainBest> h_out(chains);
        cudaMemcpy(h_out.data(), d_out, (size_t)chains * sizeof(SdpaChainBest), cudaMemcpyDeviceToHost);
        if (d_el) cudaFree(d_el);
        cudaFree(d_out); cudaFree(d_ev);

        std::sort(h_out.begin(), h_out.end(), [](const SdpaChainBest &a, const SdpaChainBest &b) {
            return a.eval.energy < b.eval.energy;
        });

        printf("\n[Round %d | t=%.0fs] Tier-0 PT-DHMC: %llu evals (%.1f M/s) | bestE=%.4f | curBest=%.2f TF (%.2fx)\n",
               rnd + 1, elapsed_sec(), h_ev, (h_ev / (t0_ms * 1e3)), h_out[0].eval.energy,
               has_best ? best.real_tf : 0.0f, has_best ? best.speedup : 0.0f);

        // Build sorted verified MAP-Elites niche lists (by speed AND by UCB quality-diversity!)
        std::vector<int> v_niches;
        for (int i = 0; i < kSdpaNiches; ++i) if (niches[i].has_champ) v_niches.push_back(i);
        std::sort(v_niches.begin(), v_niches.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        std::vector<std::pair<double, int>> ucb_niches;
        double best_tf_ref = has_best ? std::max(1.0, (double)best.real_tf) : 1.0;
        double log_tot = std::log((double)std::max(eval_idx, 1) + 2.0);
        for (int id : v_niches) {
            double exploit = (double)niches[id].champ.real_tf / best_tf_ref;
            double explore = 0.26 * std::sqrt(log_tot / (double)(niches[id].n_trials + 1));
            ucb_niches.push_back({exploit + explore, id});
        }
        std::sort(ucb_niches.begin(), ucb_niches.end(), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });

        // 4-Pronged Quality-Diversity Proposal Portfolio:
        struct Proposal { SdpaVoltaGenome g; SdpaT0Out t0; std::string tag; };
        std::vector<Proposal> batch;
        auto try_add = [&](const SdpaVoltaGenome &g, const std::string &tag) -> bool {
            if (g.smem_bytes(D) > arch1.max_smem_per_block_optin) return false;
            if (!seen.insert(hash_sdpa(g)).second) return false;
            batch.push_back({g, eval_sdpa_t0(g, arch0, cal, BH, N, D, causal), tag});
            return true;
        };

        // 1. Exploit (Niche-Diversified): Top calibrated PT-DHMC proposals, max 1-2 per niche!
        int n_dhmc = v_niches.empty() ? batch_k : std::max(2, batch_k / 2 - 1);
        int dhmc_niche_cnt[kSdpaNiches] = {};
        int per_niche_cap = (v_niches.size() >= 3) ? 1 : 2;
        for (const auto &c : h_out) {
            if ((int)batch.size() >= n_dhmc) break;
            if (!c.eval.feasible) continue;
            int nid = sdpa_niche_id(c.genome);
            if (dhmc_niche_cnt[nid] >= per_niche_cap) continue;
            if (try_add(c.genome, "dhmc")) dhmc_niche_cnt[nid]++;
        }

        // 2. UCB MAP-Elites Neighborhood Search (1 slot top-niche micro-polish + 2 slots UCB-diverse!)
        if (!v_niches.empty()) {
            int target_mut = std::min(batch_k - 2, (int)batch.size() + 3);
            int mut_added = 0;
            for (int tries = 0; tries < 500 && (int)batch.size() < target_mut; ++tries) {
                int chosen_nid = v_niches[0];
                if (mut_added == 0) {
                    // Slot 1: Polish top-3 fastest distinct niches
                    size_t idx = host_rng() % std::min<size_t>(v_niches.size(), 3);
                    chosen_nid = v_niches[idx];
                } else {
                    // Slots 2-3: UCB quality-diversity across ALL verified niches (prioritizes high-peak under-sampled!)
                    size_t pool = std::min<size_t>(ucb_niches.size(), 12);
                    size_t idx = std::min(pool - 1, (size_t)(std::pow((double)(host_rng() % 1000) / 1000.0, 1.6) * pool));
                    chosen_nid = ucb_niches[idx].second;
                }
                SdpaVoltaGenome cand = niches[chosen_nid].champ.genome;
                int n_flips = (mut_added == 0) ? 1 : ((stagnation_rounds >= 3 || (tries % 2 == 0)) ? 2 : 1);
                for (int f = 0; f < n_flips; ++f) {
                    int d = (int)(host_rng() % kSdpaCoords);
                    int lim = sdpa_clim(d);
                    uint8_t oldv = sdpa_getc(cand, d);
                    uint8_t newv = (uint8_t)((oldv + 1 + (host_rng() % (lim - 1))) % lim);
                    sdpa_setc(cand, d, newv);
                }
                if (try_add(cand, (n_flips == 1) ? "mut1" : "mut2")) ++mut_added;
            }
        }

        // 3. Strictly Cross-Niche Crossover (recombine TWO DIFFERENT verified niche champions!)
        if (v_niches.size() >= 2 && (int)batch.size() < batch_k - 1) {
            for (int tries = 0; tries < 120 && (int)batch.size() < batch_k - 1; ++tries) {
                size_t pa_i = host_rng() % std::min<size_t>(ucb_niches.size(), 8);
                size_t pb_i = host_rng() % std::min<size_t>(v_niches.size(), 20);
                int nid_a = ucb_niches[pa_i].second;
                int nid_b = v_niches[pb_i];
                if (nid_a == nid_b) continue;
                const SdpaVoltaGenome &ga = niches[nid_a].champ.genome;
                const SdpaVoltaGenome &gb = niches[nid_b].champ.genome;
                SdpaVoltaGenome child = ga;
                for (int d = 0; d < kSdpaCoords; ++d) {
                    if (host_rng() & 1ULL) sdpa_setc(child, d, sdpa_getc(gb, d));
                }
                int md = (int)(host_rng() % kSdpaCoords);
                sdpa_setc(child, md, (uint8_t)(host_rng() % sdpa_clim(md)));
                try_add(child, "xover");
            }
        }

        // 4. Warm-replica / novel-niche explorer (prefers under-explored niches!)
        for (int tries = 0; tries < 400 && (int)batch.size() < batch_k; ++tries) {
            const auto &c = h_out[host_rng() % std::min<size_t>(h_out.size(), 6144)];
            if (!c.eval.feasible) continue;
            int nid = sdpa_niche_id(c.genome);
            bool novel_niche = (niches[nid].n_trials < 12);
            if ((c.lane >= 8 && novel_niche) || (tries > 150 && c.lane >= 8) || tries > 280) {
                try_add(c.genome, "warm");
            }
        }
        // Fallback fill from remaining h_out
        for (const auto &c : h_out) {
            if ((int)batch.size() >= batch_k) break;
            if (!c.eval.feasible) continue;
            try_add(c.genome, "fill");
        }
        if (batch.empty()) {
            for (int tries = 0; tries < 2000 && (int)batch.size() < batch_k; ++tries) {
                SdpaVoltaGenome g{};
                for (int d = 0; d < kSdpaCoords; ++d) sdpa_setc(g, d, (uint8_t)(host_rng() % sdpa_clim(d)));
                try_add(g, "rand");
            }
        }
        if (batch.empty()) break;

        // Tier 1: Real-GPU Compile, 0-Spill Gate, Full FP64 Verify, L2-Flushed A/B vs cuBLAS!
        cudaSetDevice(t1_gpu);
        bool round_improved = false;
        for (size_t bi = 0; bi < batch.size(); ++bi) {
            if (duration_sec > 0 && elapsed_sec() >= (double)duration_sec) break;
            ++eval_idx;
            char kn[64];
            std::snprintf(kn, sizeof(kn), "sdpa_e%d", eval_idx);
            float cur_best_ms = has_best ? best.real_ms : 0.0f;
            auto obs = eval_sdpa_tier1(batch[bi].g, arch1, cublas, flusher, ws, kn, cur_best_ms, eval_idx);
            obs.t0 = batch[bi].t0;
            obs.source_tag = batch[bi].tag;
            double now_s = elapsed_sec();

            // Update MAP-Elites niche cell immediately!
            int nid = sdpa_niche_id(obs.genome);
            NicheCell &nc = niches[nid];
            nc.n_trials++;
            if (obs.regs > 0 && obs.spill == 0) {
                nc.sum_reg_err += (obs.regs - obs.genome.est_regs(D));
                nc.n_reg_obs++;
            }
            if (obs.passed) {
                nc.n_passed++;
                if (!nc.has_champ || obs.real_ms < nc.champ.real_ms) {
                    nc.champ = obs;
                    nc.has_champ = true;
                }
                bool is_new_rec = (!has_best || obs.real_ms < best.real_ms);
                if (is_new_rec) {
                    best = obs;
                    has_best = true;
                    round_improved = true;
                    save_best_artifacts(out_prefix, best, BH, N, D, causal, eval_idx, now_s);
                }
                printf("  [T1 PASS %-5s%s] %-68s | %.3fms (%.2f TF, %.2fx) | r=%d err=%.1e/%.1e\n",
                       obs.source_tag.c_str(), is_new_rec ? " *NEW BEST*" : "",
                       sdpa_genome_summary(obs.genome, D).substr(0, 68).c_str(),
                       obs.real_ms, obs.real_tf, obs.speedup,
                       obs.regs, obs.max_err_aligned, obs.max_err_nondiv);
            } else {
                if (obs.spill > 0) nc.n_spilled++;
                printf("  [T1 REJ  %-5s] %-68s | r=%d sp=%dB | %s\n",
                       obs.source_tag.c_str(),
                       sdpa_genome_summary(obs.genome, D).substr(0, 68).c_str(),
                       obs.regs, obs.spill, obs.fail_reason.c_str());
            }

            std::string gsum = sdpa_genome_summary(obs.genome, D);
            csv_f << eval_idx << "," << (rnd + 1) << "," << now_s << "," << obs.source_tag << ","
                  << (obs.passed ? 1 : 0) << "," << (obs.confirmed_record ? 1 : 0) << ","
                  << obs.real_ms << "," << obs.real_tf << ","
                  << obs.cublas_ms << "," << obs.cublas_tf << "," << obs.speedup << ","
                  << (has_best ? best.real_tf : 0.0f) << "," << (has_best ? best.speedup : 0.0f) << ","
                  << obs.regs << "," << obs.spill << "," << obs.genome.smem_bytes(D) << ","
                  << obs.max_err_aligned << "," << obs.max_err_nondiv << ","
                  << "\"" << obs.fail_reason << "\",\"" << gsum << "\"\n";
            csv_f.flush();
            all_obs.push_back(obs);
        }
        std::fflush(stdout);

        if (round_improved) stagnation_rounds = 0;
        else ++stagnation_rounds;

        // Tier 2: MAP-Elites Seed Selection + Decoupled Per-Niche Calibration!
        std::vector<SdpaObs> passed;
        for (const auto &o : all_obs) if (o.passed) passed.push_back(o);

        // Rebuild diverse GPU PT-DHMC elite seeds: top-16 distinct niches by speed + 8 top UCB niches!
        std::vector<int> active_niches;
        for (int i = 0; i < kSdpaNiches; ++i) if (niches[i].has_champ) active_niches.push_back(i);
        std::sort(active_niches.begin(), active_niches.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        elites.clear();
        std::unordered_set<int> seed_nids;
        for (size_t i = 0; i < std::min<size_t>(active_niches.size(), 16); ++i) {
            elites.push_back(niches[active_niches[i]].champ.genome);
            seed_nids.insert(active_niches[i]);
        }
        // Add up to 8 under-explored high-UCB niches as PT-DHMC warm seeds
        if (active_niches.size() > 16) {
            std::vector<std::pair<double, int>> rem_ucb;
            double btf = has_best ? std::max(1.0, (double)best.real_tf) : 1.0;
            double lt  = std::log((double)std::max(eval_idx, 1) + 2.0);
            for (int id : active_niches) {
                if (seed_nids.count(id)) continue;
                double sc = (double)niches[id].champ.real_tf / btf + 0.30 * std::sqrt(lt / (double)(niches[id].n_trials + 1));
                rem_ucb.push_back({sc, id});
            }
            std::sort(rem_ucb.begin(), rem_ucb.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            for (size_t i = 0; i < std::min<size_t>(rem_ucb.size(), 8); ++i) {
                elites.push_back(niches[rem_ucb[i].second].champ.genome);
            }
        }

        // Global register bias & compute/softmax scaling (from verified kernels only)
        double rsum = 0; int rcnt = 0;
        std::vector<float> ratios;
        SdpaCalib base_c = make_default_sdpa_calib();
        base_c.c_compute = 1.0f; base_c.c_softmax = 1.0f; base_c.c_hbm = 1.0f;
        base_c.feat_weight = 0.0f;
        for (int n = 0; n < kSdpaNiches; ++n) base_c.niche_ucb_bonus[n] = 0.0f;
        for (const auto &o : all_obs) {
            if (o.regs > 0 && o.spill == 0) {
                rsum += (o.regs - o.genome.est_regs(D));
                ++rcnt;
            }
            if (o.passed) {
                auto bev = eval_sdpa_t0(o.genome, arch0, base_c, BH, N, D, causal);
                ratios.push_back(o.real_ms / std::max(bev.est_ms, 1e-4f));
            }
        }
        if (rcnt >= 2) cal.reg_bias = std::max(-32.0f, std::min(64.0f, (float)(rsum / rcnt)));
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            float mr = std::max(0.8f, std::min(4.0f, ratios[ratios.size() / 2]));
            cal.c_compute = 0.6f * cal.c_compute + 0.4f * mr;
            cal.c_softmax = 0.6f * cal.c_softmax + 0.4f * mr;
        }

        // Decoupled per-niche calibration:
        //   (a) niche_reg_bias: per-niche Empirical Bayes reg offset (no global bias hiding 3-CTA or Br=256!)
        //   (b) niche_speed_resid: VERIFIED-ONLY empirical log(real_ms / pred_ms) (negative = faster!)
        //   (c) niche_spill_pen: decoupled from speed — small once verified so boundary niches aren't locked out!
        //   (d) niche_ucb_bonus: gentle exploration bonus for under-sampled niches
        double n_spd_sum[kSdpaNiches] = {};
        int    n_spd_cnt[kSdpaNiches] = {};
        SdpaCalib phys_c = make_default_sdpa_calib();
        phys_c.c_compute = cal.c_compute; phys_c.c_softmax = cal.c_softmax; phys_c.c_hbm = cal.c_hbm;
        phys_c.feat_weight = 0.0f;
        for (int n = 0; n < kSdpaNiches; ++n) {
            phys_c.niche_ucb_bonus[n] = 0.0f;
            phys_c.niche_reg_bias[n]  = (niches[n].n_reg_obs > 0)
                ? (float)((niches[n].sum_reg_err + 2.0 * cal.reg_bias) / (niches[n].n_reg_obs + 2.0))
                : cal.reg_bias;
        }
        for (const auto &o : passed) {
            int nid = sdpa_niche_id(o.genome);
            auto pev = eval_sdpa_t0(o.genome, arch0, phys_c, BH, N, D, causal);
            double lr = std::log((double)o.real_ms / std::max((double)pev.est_ms, 1e-4));
            n_spd_sum[nid] += lr;
            n_spd_cnt[nid] += 1;
        }
        int tried_niches = 0;
        double niche_H = 0.0;
        for (int n = 0; n < kSdpaNiches; ++n) {
            const auto &nc = niches[n];
            cal.niche_reg_bias[n] = std::max(-48.0f, std::min(72.0f, phys_c.niche_reg_bias[n]));
            cal.niche_has_verified[n] = nc.has_champ ? 1 : 0;
            if (n_spd_cnt[n] > 0) {
                // Verified-only speed residual (signed! rewards niches faster than roofline predicted!)
                double sr = n_spd_sum[n] / (double)(n_spd_cnt[n] + 1.5);
                cal.niche_speed_resid[n] = std::max(-0.55f, std::min(0.55f, (float)sr));
            } else {
                cal.niche_speed_resid[n] = 0.0f;
            }
            if (nc.n_passed == 0 && nc.n_spilled > 0) {
                // Strong spill avoidance ONLY while niche has zero verified passes
                cal.niche_spill_pen[n] = std::min(1.40f, 0.45f * (float)nc.n_spilled);
            } else if (nc.n_passed > 0) {
                // Once verified interior exists, mild spill rate nudge ONLY (never lock out Br=256!)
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

        // Regularized empirical per-coordinate-value log-speed residuals (microarchitectural knobs d >= 5)
        if (passed.size() >= 6) {
            double mean_log_ms = 0.0;
            for (const auto &o : passed) mean_log_ms += std::log((double)o.real_ms);
            mean_log_ms /= (double)passed.size();

            double csum[kSdpaCoords][kSdpaMaxVal] = {};
            int    ccnt[kSdpaCoords][kSdpaMaxVal] = {};
            for (const auto &o : passed) {
                double rel = std::log((double)o.real_ms) - mean_log_ms;
                for (int d = 0; d < kSdpaCoords; ++d) {
                    int v = sdpa_getc(o.genome, d);
                    if (v < kSdpaMaxVal) { csum[d][v] += rel; ccnt[d][v] += 1; }
                }
            }
            for (int d = 0; d < kSdpaCoords; ++d) {
                for (int v = 0; v < sdpa_clim(d); ++v) {
                    // Macro-niche coords (0..4) are already captured by niche_speed_resid; keep mild shrinkage!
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

        printf("  [Tier-2 QD   ] verified=%zu/%zu | niches=%zu/%d H=%.2fb | c_comp=%.2f reg=%+.1f | stag=%d | best=%.2f TF (%.2fx)\n",
               passed.size(), all_obs.size(), active_niches.size(), tried_niches, niche_H,
               cal.c_compute, cal.reg_bias, stagnation_rounds,
               has_best ? best.real_tf : 0.0f, has_best ? best.speedup : 0.0f);
        std::fflush(stdout);
    }

    // Final plot & MAP-Elites atlas export
    invoke_plotter(csv_path, plot_prefix, plot_title);
    save_niches_csv();
    cudaSetDevice(t0_gpu);
    if (d_cal) cudaFree(d_cal);
    cudaSetDevice(t1_gpu);

    printf("\n===========================================================================\n");
    if (has_best) {
        save_best_artifacts(out_prefix, best, BH, N, D, causal, eval_idx, elapsed_sec());
        printf(" BEST EVOLVED VOLTA HMMA.884 FLASHATTENTION-2 V2 (%s)\n", out_prefix.c_str());
        printf("   Genome:   %s\n", sdpa_genome_summary(best.genome, D).c_str());
        printf("   Real GPU: %.3f ms | %.2f TFLOPS | %.2fx faster than cuBLAS FP16 TC SDPA (%.3f ms, %.2f TF)\n",
               best.real_ms, best.real_tf, best.speedup, best.cublas_ms, best.cublas_tf);
        printf("   Audit:    regs=%d | spill=0 B | maxErr_aligned=%.2e | maxErr_nondiv=%.2e\n",
               best.regs, best.max_err_aligned, best.max_err_nondiv);
        printf("   History:  %s (%d Tier-1 evals in %.1fs)\n", csv_path.c_str(), eval_idx, elapsed_sec());
        printf("   Plots:    %s_curve.svg & %s_curve.png\n", plot_prefix.c_str(), plot_prefix.c_str());
        printf("   Exported: checkpoints/%s_best.cu\n", out_prefix.c_str());
    } else {
        printf(" No candidate passed all Tier-1 gates.\n");
    }
    printf("===========================================================================\n");

    cublasDestroy(cublas);
    return has_best ? 0 : 1;
}
