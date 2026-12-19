// CuBean — Closed-Loop Dual-V100 V3 MAP-Elites PT-DHMC Evolver for FlashAttention-2 Backward
//
// Autonomously evolves Volta sm_70 HMMA.884 FlashAttention-2 Backward (dQ, dK, dV) kernels
// across BOTH SPLIT_2K (zero-atomic 2-kernel) and FUSED_1K (5-GEMM in-register transpose + atomic dQ):
//   - 288-niche MAP-Elites Quality-Diversity Archive + Decoupled Per-Niche Spill/Speed Calibration
//   - Hard 0-byte register spill gate on ALL emitted kernels (K1 & K2)
//   - 3-Tensor (dQ, dK, dV) Poison-NaN + 16 KB Canary + 100% Full-Tensor FP64 Backward Oracle
//     on aligned (N=128), non-divisible (N=137), and fresh-seed non-divisible (N=193 on record)
//   - Mandatory L2-flushed paired A/B/B/A timing against cuBLAS FP16 Tensor Core SDPA Backward
//     (with Delta pre-pass & FUSED_1K dQ zeroing included inside the timed candidate region!)
//   - 21-iteration L2-flushed confirmation gate on every new global speed record!

#include "cubean/arch_profile.h"
#include "cubean/anti_hack.h"
#include "cubean/sdpa_bwd_volta_hmma.h"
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
// Helper Kernels: FP16/FP32 Conversion, Fast Delta Pre-Pass, FP64 Backward Oracle
// ============================================================================
__global__ void bwd_f32_to_f16_kernel(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void bwd_f16_to_f32_kernel(const __half * __restrict__ src, float * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Fast fused Delta[bh, row] = sum_d (float(dO[bh, row, d]) * float(O[bh, row, d]))
// 1 warp per row; takes ~0.015 ms for BH=16, N=4096, D=128. Always timed inside candidate!
__global__ void compute_delta_f16_kernel(
    const __half * __restrict__ dO,
    const __half * __restrict__ O,
    float        * __restrict__ Delta,
    int BH, int N, int D
) {
    int bh  = blockIdx.y;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bh >= BH || row >= N) return;
    const __half *dor = dO + ((size_t)bh * N + row) * D;
    const __half *or_ = O  + ((size_t)bh * N + row) * D;
    float sum = 0.0f;
    for (int d = lane; d < D; d += 32) {
        sum += __half2float(dor[d]) * __half2float(or_[d]);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) Delta[(size_t)bh * N + row] = sum;
}

// Independent FP64 Forward Oracle: computes O_ref (FP32), L_log2_ref (FP32), Delta_ref (FP32)
__global__ void fp64_fwd_for_bwd_oracle_kernel(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ dO,
    float       * __restrict__ O_ref,
    float       * __restrict__ L_log2_ref,
    float       * __restrict__ Delta_ref,
    int BH, int N, int D, float scale, int causal
) {
    int bh  = blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= BH || row >= N) return;

    const float *q = Q  + ((size_t)bh * N + row) * D;
    const float *K_h = K + (size_t)bh * N * D;
    const float *V_h = V + (size_t)bh * N * D;
    const float *do_r = dO + ((size_t)bh * N + row) * D;
    float *o_r = O_ref + ((size_t)bh * N + row) * D;

    int lim = causal ? (row + 1) : N;
    double mx = -1e300;
    for (int j = 0; j < lim; ++j) {
        const float *kj = K_h + (size_t)j * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += (double)q[d] * (double)kj[d];
        double sc = dot * (double)scale;
        if (sc > mx) mx = sc;
    }
    double sum_e = 0.0;
    for (int j = 0; j < lim; ++j) {
        const float *kj = K_h + (size_t)j * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += (double)q[d] * (double)kj[d];
        sum_e += exp(dot * (double)scale - mx);
    }
    double lse_e = mx + log(sum_e);
    L_log2_ref[(size_t)bh * N + row] = (float)(lse_e * 1.44269504088896340736);

    double delta = 0.0;
    for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int j = 0; j < lim; ++j) {
            const float *kj = K_h + (size_t)j * D;
            const float *vj = V_h + (size_t)j * D;
            double dot = 0.0;
            for (int t = 0; t < D; ++t) dot += (double)q[t] * (double)kj[t];
            double p = exp(dot * (double)scale - lse_e);
            acc += p * (double)vj[d];
        }
        o_r[d] = (float)acc;
        delta += (double)do_r[d] * acc;
    }
    Delta_ref[(size_t)bh * N + row] = (float)delta;
}

// Independent FP64 Backward Oracle: computes exact FP64-accumulated dQ_ref, dK_ref, dV_ref
__global__ void fp64_bwd_dq_oracle_kernel(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ dO,
    const float * __restrict__ L_log2,
    const float * __restrict__ Delta,
    float       * __restrict__ dQ_ref,
    int BH, int N, int D, float scale, int causal
) {
    int bh  = blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= BH || row >= N) return;

    const float *q = Q + ((size_t)bh * N + row) * D;
    const float *do_r = dO + ((size_t)bh * N + row) * D;
    const float *K_h = K + (size_t)bh * N * D;
    const float *V_h = V + (size_t)bh * N * D;
    float *dq_r = dQ_ref + ((size_t)bh * N + row) * D;

    double lse_e = (double)L_log2[(size_t)bh * N + row] * 0.69314718055994530942;
    double delta = (double)Delta[(size_t)bh * N + row];
    int lim = causal ? (row + 1) : N;

    for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int j = 0; j < lim; ++j) {
            const float *kj = K_h + (size_t)j * D;
            const float *vj = V_h + (size_t)j * D;
            double s = 0.0, dp = 0.0;
            for (int t = 0; t < D; ++t) {
                s  += (double)q[t] * (double)kj[t];
                dp += (double)do_r[t] * (double)vj[t];
            }
            double p = exp(s * (double)scale - lse_e);
            double ds = p * (dp - delta) * (double)scale;
            acc += ds * (double)kj[d];
        }
        dq_r[d] = (float)acc;
    }
}

__global__ void fp64_bwd_dkdv_oracle_kernel(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ dO,
    const float * __restrict__ L_log2,
    const float * __restrict__ Delta,
    float       * __restrict__ dK_ref,
    float       * __restrict__ dV_ref,
    int BH, int N, int D, float scale, int causal
) {
    int bh  = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= BH || col >= N) return;

    const float *Q_h  = Q  + (size_t)bh * N * D;
    const float *dO_h = dO + (size_t)bh * N * D;
    const float *kj   = K  + ((size_t)bh * N + col) * D;
    const float *vj   = V  + ((size_t)bh * N + col) * D;
    float *dk_c = dK_ref + ((size_t)bh * N + col) * D;
    float *dv_c = dV_ref + ((size_t)bh * N + col) * D;

    int i_start = causal ? col : 0;
    for (int d = 0; d < D; ++d) {
        double ak = 0.0, av = 0.0;
        for (int i = i_start; i < N; ++i) {
            const float *qi  = Q_h  + (size_t)i * D;
            const float *doi = dO_h + (size_t)i * D;
            double lse_e = (double)L_log2[(size_t)bh * N + i] * 0.69314718055994530942;
            double delta = (double)Delta[(size_t)bh * N + i];
            double s = 0.0, dp = 0.0;
            for (int t = 0; t < D; ++t) {
                s  += (double)qi[t] * (double)kj[t];
                dp += (double)doi[t] * (double)vj[t];
            }
            double p = exp(s * (double)scale - lse_e);
            double ds = p * (dp - delta) * (double)scale;
            av += p * (double)doi[d];
            ak += ds * (double)qi[d];
        }
        dk_c[d] = (float)ak;
        dv_c[d] = (float)av;
    }
}

// ============================================================================
// Strong Fair Baseline: cuBLAS FP16 Tensor Core SDPA Backward (5 GEMMs + Fused P/dS)
// ============================================================================
__global__ void cublas_bwd_p_ds_kernel(
    const float * __restrict__ S,
    const float * __restrict__ dP,
    const float * __restrict__ L_log2,
    const float * __restrict__ Delta,
    __half      * __restrict__ P_out,
    __half      * __restrict__ dS_out,
    int BH, int N, float scale, int causal
) {
    int bh  = blockIdx.y;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (bh >= BH || row >= N) return;
    size_t row_off = ((size_t)bh * N + row) * N;
    const float *sr  = S  + row_off;
    const float *dpr = dP + row_off;
    __half      *pr  = P_out  + row_off;
    __half      *dsr = dS_out + row_off;
    float l2 = L_log2[(size_t)bh * N + row];
    float dl = Delta[(size_t)bh * N + row];
    float s_log2 = scale * 1.4426950408889634f;
    int lim = causal ? (row + 1) : N;
    for (int c = lane; c < N; c += 32) {
        if (c < lim) {
            float p = exp2f(sr[c] * s_log2 - l2);
            float ds = p * (dpr[c] - dl) * scale;
            pr[c]  = __float2half_rn(p);
            dsr[c] = __float2half_rn(ds);
        } else {
            pr[c]  = __float2half_rn(0.0f);
            dsr[c] = __float2half_rn(0.0f);
        }
    }
}

inline bool run_cublas_fp16_sdpa_bwd(
    cublasHandle_t handle,
    const __half *dQ_in, const __half *dK_in, const __half *dV_in,
    const __half *dO_in, const __half *O_in, const float *dL_log2, float *dDelta,
    float *dS_w, float *ddP_w, __half *dP_h, __half *ddS_h,
    float *ddQ, float *ddK, float *ddV,
    int BH, int N, int D, float scale, int causal
) {
    // 0. Delta pre-pass
    int wpb = 4;
    dim3 dgrd((N + wpb - 1) / wpb, BH);
    compute_delta_f16_kernel<<<dgrd, wpb * 32>>>(dO_in, O_in, dDelta, BH, N, D);

    float alpha = 1.0f, beta = 0.0f;
    // 1. S[N, N] = Q[N, D] @ K[N, D]^T
    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D, &alpha,
            dK_in, CUDA_R_16F, D, (long long)N * D,
            dQ_in, CUDA_R_16F, D, (long long)N * D,
            &beta, dS_w, CUDA_R_32F, N, (long long)N * N,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
    // 2. dP[N, N] = dO[N, D] @ V[N, D]^T
    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D, &alpha,
            dV_in, CUDA_R_16F, D, (long long)N * D,
            dO_in, CUDA_R_16F, D, (long long)N * D,
            &beta, ddP_w, CUDA_R_32F, N, (long long)N * N,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
    // 3. Fused P & dS elementwise -> FP16
    cublas_bwd_p_ds_kernel<<<dgrd, wpb * 32>>>(dS_w, ddP_w, dL_log2, dDelta, dP_h, ddS_h, BH, N, scale, causal);
    if (cudaGetLastError() != cudaSuccess) return false;
    // 4. dV[N, D] = P^T[N, N] @ dO[N, D] <=> col-major dV^T[D, N] = dO^T[D, N] @ P[N, N]
    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, D, N, N, &alpha,
            dO_in, CUDA_R_16F, D, (long long)N * D,
            dP_h, CUDA_R_16F, N, (long long)N * N,
            &beta, ddV, CUDA_R_32F, D, (long long)N * D,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
    // 5. dK[N, D] = dS^T[N, N] @ Q[N, D]
    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, D, N, N, &alpha,
            dQ_in, CUDA_R_16F, D, (long long)N * D,
            ddS_h, CUDA_R_16F, N, (long long)N * N,
            &beta, ddK, CUDA_R_32F, D, (long long)N * D,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
    // 6. dQ[N, D] = dS[N, N] @ K[N, D] <=> col-major dQ^T[D, N] = K^T[D, N] @ dS^T[N, N]
    if (cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, D, N, N, &alpha,
            dK_in, CUDA_R_16F, D, (long long)N * D,
            ddS_h, CUDA_R_16F, N, (long long)N * N,
            &beta, ddQ, CUDA_R_32F, D, (long long)N * D,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
}

// ============================================================================
// Tier-0 Physics Surrogate + 16,384-Chain PT-DHMC + V3 MAP-Elites & Decoupled Calib
// ============================================================================
static constexpr int kBwdCoords = 18;
static constexpr int kBwdMaxVal = 8;
static constexpr int kBwdNiches = 288; // 2 arch x 4 warps x 2 wm_t x 3 Br x 2 KV x 3 qdo_stage

__host__ __device__ __forceinline__ int bwd_niche_id(const SdpaBwdVoltaGenome &g) {
    int a  = g.bwd_arch & 1;
    int w  = g.warps_idx & 3;
    int wm = g.wm_t_idx & 1;
    int br = g.br_idx % 3;
    int kv = g.kv_in_reg & 1;
    int qs = g.qdo_stage % 3;
    return (((((a * 4 + w) * 2 + wm) * 3 + br) * 2 + kv) * 3 + qs);
}

__host__ __device__ __forceinline__ int bwd_clim(int d) {
    switch (d) {
        case 0: return 2;  // bwd_arch: SPLIT_2K, FUSED_1K
        case 1: return 4;  // warps_idx: 2, 4, 6, 8
        case 2: return 2;  // wm_t_idx: 1, 2
        case 3: return 3;  // br_idx: 16, 32, 64
        case 4: return 2;  // kv_in_reg: SMEM, REG
        case 5: return 3;  // qdo_stage: 1b, 2x, pf
        case 6: return 5;  // swz_B: 0..4
        case 7: return 2;  // exp_mode: ptxEx2, exp2f
        case 8: return 2;  // vec_load: 64b, 128b
        case 9: return 2;  // mma_order: row, snake
        case 10: return 5; // cta_sched: lin, revC, bhS2, bhS4, rbhS4
        case 11: return 4; // gemm_dbuf: 0..3
        case 12: return 2; // shfl_prepack: 0, 1
        case 13: return 3; // dq_warps_idx (or FUSED stagger 0..2)
        case 14: return 3; // dq_bc_idx: 32, 64, 128
        case 15: return 3; // dq_kv_stage: simKV, simPF, 2xKV
        case 16: return 4; // unroll_mode: uF, u4, u2, u1
        case 17: return 8; // maxrreg_idx: auto, 128, 144, 160, 168, 192, 224, 255
        default: return 1;
    }
}

__host__ __device__ __forceinline__ uint8_t bwd_getc(const SdpaBwdVoltaGenome &g, int d) {
    switch (d) {
        case 0: return g.bwd_arch;     case 1: return g.warps_idx;
        case 2: return g.wm_t_idx;     case 3: return g.br_idx;
        case 4: return g.kv_in_reg;    case 5: return g.qdo_stage;
        case 6: return g.swz_B;        case 7: return g.exp_mode;
        case 8: return g.vec_load;     case 9: return g.mma_order;
        case 10: return g.cta_sched;   case 11: return g.gemm_dbuf;
        case 12: return g.shfl_prepack; case 13: return g.dq_warps_idx;
        case 14: return g.dq_bc_idx;   case 15: return g.dq_kv_stage;
        case 16: return g.unroll_mode; case 17: return g.maxrreg_idx;
        default: return 0;
    }
}

__host__ __device__ __forceinline__ void bwd_setc(SdpaBwdVoltaGenome &g, int d, uint8_t v) {
    switch (d) {
        case 0: g.bwd_arch = v; break;     case 1: g.warps_idx = v; break;
        case 2: g.wm_t_idx = v; break;     case 3: g.br_idx = v; break;
        case 4: g.kv_in_reg = v; break;    case 5: g.qdo_stage = v; break;
        case 6: g.swz_B = v; break;        case 7: g.exp_mode = v; break;
        case 8: g.vec_load = v; break;     case 9: g.mma_order = v; break;
        case 10: g.cta_sched = v; break;   case 11: g.gemm_dbuf = v; break;
        case 12: g.shfl_prepack = v; break; case 13: g.dq_warps_idx = v; break;
        case 14: g.dq_bc_idx = v; break;   case 15: g.dq_kv_stage = v; break;
        case 16: g.unroll_mode = v; break; case 17: g.maxrreg_idx = v; break;
        default: break;
    }
}

struct BwdCalib {
    float   c_compute = 1.45f;
    float   c_hbm     = 1.15f;
    float   reg_bias  = 16.0f;
    float   feat_weight = 0.35f;
    float   coord_bonus[kBwdCoords][kBwdMaxVal];
    float   niche_reg_bias[kBwdNiches];
    float   niche_speed_resid[kBwdNiches];
    float   niche_spill_pen[kBwdNiches];
    float   niche_ucb_bonus[kBwdNiches];
    uint8_t niche_has_verified[kBwdNiches];
};

inline BwdCalib make_default_bwd_calib() {
    BwdCalib c{};
    for (int d = 0; d < kBwdCoords; ++d)
        for (int v = 0; v < kBwdMaxVal; ++v) c.coord_bonus[d][v] = 0.0f;
    for (int n = 0; n < kBwdNiches; ++n) {
        c.niche_reg_bias[n]     = 16.0f;
        c.niche_speed_resid[n]  = 0.0f;
        c.niche_spill_pen[n]    = 0.0f;
        c.niche_ucb_bonus[n]    = -0.05f;
        c.niche_has_verified[n] = 0;
    }
    return c;
}

struct BwdT0Out {
    float energy;
    float est_ms;
    float est_tflops;
    int   smem1;
    int   smem2;
    int   regs1;
    int   feasible;
};

__host__ __device__ __forceinline__ BwdT0Out eval_bwd_t0(
    const SdpaBwdVoltaGenome &g, const ArchProfile &arch, const BwdCalib &cal,
    int BH, int N, int D, int causal
) {
    BwdT0Out o{};
    int sm1 = g.smem_bytes_k1(D);
    int sm2 = g.smem_bytes_k2(D);
    int nid = bwd_niche_id(g);
    int r1  = g.est_regs_k1(D) + static_cast<int>(cal.niche_reg_bias[nid]);
    int r2  = g.est_regs_k2(D) + static_cast<int>(cal.reg_bias * 0.5f);
    int mr  = g.max_regs();
    int lim1 = (mr > 0 && mr < arch.max_regs_per_thread) ? mr : arch.max_regs_per_thread;

    float phi_hw = 0.0f;
    bool feas = true;
    if (sm1 > arch.max_smem_per_block_optin) {
        float ov = static_cast<float>(sm1 - arch.max_smem_per_block_optin) / arch.max_smem_per_block_optin;
        phi_hw += 2.0f + 16.0f * ov * ov;
        feas = false;
    }
    if (!g.is_fused() && sm2 > arch.max_smem_per_block_optin) {
        float ov = static_cast<float>(sm2 - arch.max_smem_per_block_optin) / arch.max_smem_per_block_optin;
        phi_hw += 2.0f + 16.0f * ov * ov;
        feas = false;
    }
    int slack = (mr > 0) ? 8 : 20;
    if (r1 > lim1 + slack) {
        float ov = static_cast<float>(r1 - (lim1 + slack)) / 48.0f;
        if (mr == 0 && cal.niche_has_verified[nid]) phi_hw += 0.20f * ov;
        else { phi_hw += 1.8f + 10.0f * ov * ov; feas = false; }
    }
    if (!g.is_fused() && r2 > arch.max_regs_per_thread + 20) {
        float ov = static_cast<float>(r2 - (arch.max_regs_per_thread + 20)) / 48.0f;
        if (cal.niche_has_verified[nid]) phi_hw += 0.15f * ov;
        else { phi_hw += 1.2f + 8.0f * ov * ov; feas = false; }
    }

    auto occ_ctas = [&](int thr, int sm, int rg) -> int {
        int er = (rg > arch.max_regs_per_thread) ? arch.max_regs_per_thread : ((rg < 32) ? 32 : rg);
        int es = (sm > 1) ? sm : 1;
        int c = arch.max_smem_per_sm / es;
        int ct = arch.max_threads_per_sm / thr;
        int cr = arch.max_regs_per_sm / (thr * er);
        if (ct < c) c = ct;
        if (cr < c) c = cr;
        return (c < 1) ? 1 : c;
    };

    int ctas1 = occ_ctas(g.threads(), sm1, (mr > 0 && r1 <= mr + 8) ? mr : r1);
    float aw1 = (float)(ctas1 * g.num_warps());
    float occ1 = fminf(1.0f, 0.45f + 0.55f * fminf(1.0f, aw1 / 16.0f));
    float swz_eff = (g.swz_B >= 4) ? 1.00f : ((g.swz_B == 3) ? 0.96f : ((g.swz_B == 2) ? 0.88f : 0.78f));
    float vec_eff = g.vec_load ? 1.00f : 0.90f;
    float qst_eff = ((g.qdo_stage % 3) == 2) ? 1.04f : (((g.qdo_stage % 3) == 1) ? 1.01f : 0.92f);
    float br_eff  = (g.Br() >= 64) ? 1.03f : ((g.Br() >= 32) ? 0.98f : 0.86f);
    float cta_h1  = (ctas1 >= 2) ? 1.05f : 1.00f;

    // Standard FA-2 causal backward FLOPs = 5 * BH * N^2 * D (10 * BH * N^2 * D for full)
    double std_flops = (causal ? 5.0 : 10.0) * (double)BH * (double)N * (double)N * (double)D;
    double k1_gemm_mult = g.is_fused() ? 5.0 : 4.0;
    double k1_flops = (causal ? 1.0 : 2.0) * k1_gemm_mult * (double)BH * (double)N * (double)N * (double)D;
    float atom_pen = g.is_fused() ? ((g.dq_warps_idx % 3) > 0 ? 0.92f : 0.84f) : 1.00f;
    float eff1 = fmaxf(0.08f, occ1 * cta_h1 * swz_eff * qst_eff * br_eff * atom_pen);
    double t1_ms = (cal.c_compute * k1_flops) / ((double)arch.wmma_fp16_tflops * eff1 * 1e9);

    double t2_ms = 0.0;
    if (!g.is_fused()) {
        int ctas2 = occ_ctas(g.dq_threads(), sm2, r2);
        float aw2 = (float)(ctas2 * g.dq_warps());
        float occ2 = fminf(1.0f, 0.45f + 0.55f * fminf(1.0f, aw2 / 16.0f));
        float k2_flops = (causal ? 3.0 : 6.0) * (double)BH * (double)N * (double)N * (double)D;
        float eff2 = fmaxf(0.08f, occ2 * swz_eff * ((ctas2 >= 2) ? 1.04f : 1.00f));
        t2_ms = (cal.c_compute * k2_flops) / ((double)arch.wmma_fp16_tflops * eff2 * 1e9);
    }

    double bytes = (double)BH * (double)N * (double)D * (8.0 + 4.0 * (causal ? 0.5 : 1.0) * ((double)N / g.Bc()));
    double t_hbm = (cal.c_hbm * bytes) / ((double)arch.hbm_bw_gbs * vec_eff * 1e6);
    double t_est = fmax(t1_ms + t2_ms, t_hbm) + 0.15 * fmin(t1_ms + t2_ms, t_hbm);

    float feat_adj = 0.0f;
    for (int d = 0; d < kBwdCoords; ++d) {
        int v = bwd_getc(g, d);
        if (v < kBwdMaxVal) feat_adj += cal.coord_bonus[d][v];
    }

    o.est_ms     = static_cast<float>(t_est);
    o.est_tflops = static_cast<float>(std_flops / (t_est * 1e9));
    o.smem1      = sm1;
    o.smem2      = sm2;
    o.regs1      = r1;
    o.feasible   = feas ? 1 : 0;
    o.energy     = 2.5f * phi_hw
                 + logf(fmaxf(o.est_ms, 1e-4f))
                 + cal.niche_speed_resid[nid]
                 + cal.niche_spill_pen[nid]
                 + cal.niche_ucb_bonus[nid]
                 + cal.feat_weight * feat_adj;
    return o;
}

struct BwdChainBest {
    SdpaBwdVoltaGenome genome;
    BwdT0Out           eval;
    int                lane;
};

namespace bwd_dhmc {

__device__ __forceinline__ uint64_t xs64(uint64_t &s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
__device__ __forceinline__ float ru01(uint64_t &s) { return ((uint32_t)(xs64(s) >> 40) + 1.0f) * (1.0f / 16777216.0f); }

__global__ void bwd_pt_dhmc_kernel(
    int chains, int budget, float T_min, float T_max, uint64_t seed,
    ArchProfile arch, const BwdCalib *d_cal, int BH, int N, int D, int causal,
    const SdpaBwdVoltaGenome *d_elites, int n_elites,
    BwdChainBest *d_out, unsigned long long *d_evals
) {
    const BwdCalib &cal = *d_cal;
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
    SdpaBwdVoltaGenome cur{};
    if (n_elites > 0 && ((tid >> 5) % 10) < 5) {
        cur = d_elites[(tid >> 5) % n_elites];
        int kicks = (lane > 0) ? (1 + lane / 5) : 0;
        for (int k = 0; k < kicks; ++k) {
            int d = (int)(xs64(rng) % kBwdCoords);
            bwd_setc(cur, d, (uint8_t)(xs64(rng) % bwd_clim(d)));
        }
    } else {
        for (int d = 0; d < kBwdCoords; ++d) bwd_setc(cur, d, (uint8_t)(xs64(rng) % bwd_clim(d)));
    }

    BwdT0Out cur_ev = eval_bwd_t0(cur, arch, cal, BH, N, D, causal);
    SdpaBwdVoltaGenome best_g = cur;
    BwdT0Out best_ev = cur_ev;
    int evals = 1, traj = 0, parity = 0;

    float mom[kBwdCoords];
    int8_t dir[kBwdCoords];
    uint8_t ord[kBwdCoords];
    for (int d = 0; d < kBwdCoords; ++d) ord[d] = (uint8_t)d;

    while (true) {
        bool alive = (evals < budget);
        if (use_pt) { if (!__any_sync(0xFFFFFFFFu, alive)) break; }
        else        { if (!alive) break; }

        if (alive) {
            for (int d = 0; d < kBwdCoords; ++d) {
                mom[d] = -logf(ru01(rng));
                dir[d] = (xs64(rng) & 1ULL) ? 1 : -1;
            }
            for (int i = kBwdCoords - 1; i > 0; --i) {
                int j = (int)(xs64(rng) % (uint64_t)(i + 1));
                uint8_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            }
            for (int sw = 0; sw < 2 && evals < budget; ++sw) {
                for (int ci = 0; ci < kBwdCoords && evals < budget; ++ci) {
                    int d = ord[ci];
                    uint8_t ov = bwd_getc(cur, d);
                    int nv = (int)ov + dir[d];
                    if (nv < 0 || nv >= bwd_clim(d)) { dir[d] = -dir[d]; ++evals; continue; }
                    bwd_setc(cur, d, (uint8_t)nv);
                    BwdT0Out pev = eval_bwd_t0(cur, arch, cal, BH, N, D, causal);
                    ++evals;
                    float du = (pev.energy - cur_ev.energy) * inv_T;
                    if (mom[d] > du) {
                        mom[d] -= du;
                        cur_ev = pev;
                        if (cur_ev.energy < best_ev.energy) { best_g = cur; best_ev = cur_ev; }
                    } else {
                        bwd_setc(cur, d, ov);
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

} // namespace bwd_dhmc

static uint64_t hash_bwd(const SdpaBwdVoltaGenome &g) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&g);
    for (size_t i = 0; i < sizeof(g); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// ============================================================================
// Persistent Tier-1 3-Tensor Backward Verification & Benchmark Workspace
// ============================================================================
struct BwdVerifyCase {
    int BH = 0, N = 0, D = 0, causal = 1;
    __half *dQh = nullptr, *dKh = nullptr, *dVh = nullptr, *ddOh = nullptr, *dOh = nullptr;
    float  *dL_log2 = nullptr, *dDelta = nullptr;
    float  *ddQ_ref = nullptr, *ddK_ref = nullptr, *ddV_ref = nullptr;
    GuardedOutputBuffer out_dQ, out_dK, out_dV;

    void init(int vBH, int vN, int vD, int vCausal, uint64_t seed) {
        release();
        BH = vBH; N = vN; D = vD; causal = vCausal;
        size_t sz = (size_t)BH * N * D;
        size_t lsz = (size_t)BH * N;
        std::vector<float> hQ(sz), hK(sz), hV(sz), hdO(sz);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < sz; ++i) {
            hQ[i] = nd(rng); hK[i] = nd(rng); hV[i] = nd(rng); hdO[i] = nd(rng);
        }
        float *dQf, *dKf, *dVf, *ddOf, *dOf;
        cudaMalloc(&dQf, sz * 4); cudaMalloc(&dKf, sz * 4); cudaMalloc(&dVf, sz * 4);
        cudaMalloc(&ddOf, sz * 4); cudaMalloc(&dOf, sz * 4);
        cudaMalloc(&dQh, sz * 2); cudaMalloc(&dKh, sz * 2); cudaMalloc(&dVh, sz * 2);
        cudaMalloc(&ddOh, sz * 2); cudaMalloc(&dOh, sz * 2);
        cudaMalloc(&dL_log2, lsz * 4); cudaMalloc(&dDelta, lsz * 4);
        cudaMalloc(&ddQ_ref, sz * 4); cudaMalloc(&ddK_ref, sz * 4); cudaMalloc(&ddV_ref, sz * 4);

        cudaMemcpy(dQf, hQ.data(), sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dKf, hK.data(), sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dVf, hV.data(), sz * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddOf, hdO.data(), sz * 4, cudaMemcpyHostToDevice);

        bwd_f32_to_f16_kernel<<<(sz + 255) / 256, 256>>>(dQf, dQh, sz);
        bwd_f32_to_f16_kernel<<<(sz + 255) / 256, 256>>>(dKf, dKh, sz);
        bwd_f32_to_f16_kernel<<<(sz + 255) / 256, 256>>>(dVf, dVh, sz);
        bwd_f32_to_f16_kernel<<<(sz + 255) / 256, 256>>>(ddOf, ddOh, sz);
        // Round-trip FP16 -> FP32 so FP64 oracle sees the EXACT FP16 inputs!
        bwd_f16_to_f32_kernel<<<(sz + 255) / 256, 256>>>(dQh, dQf, sz);
        bwd_f16_to_f32_kernel<<<(sz + 255) / 256, 256>>>(dKh, dKf, sz);
        bwd_f16_to_f32_kernel<<<(sz + 255) / 256, 256>>>(dVh, dVf, sz);
        bwd_f16_to_f32_kernel<<<(sz + 255) / 256, 256>>>(ddOh, ddOf, sz);

        float scale = 1.0f / std::sqrt((float)D);
        dim3 rgrd((N + 63) / 64, BH);
        fp64_fwd_for_bwd_oracle_kernel<<<rgrd, 64>>>(dQf, dKf, dVf, ddOf, dOf, dL_log2, dDelta, BH, N, D, scale, causal);
        bwd_f32_to_f16_kernel<<<(sz + 255) / 256, 256>>>(dOf, dOh, sz);
        fp64_bwd_dq_oracle_kernel<<<rgrd, 64>>>(dQf, dKf, dVf, ddOf, dL_log2, dDelta, ddQ_ref, BH, N, D, scale, causal);
        fp64_bwd_dkdv_oracle_kernel<<<rgrd, 64>>>(dQf, dKf, dVf, ddOf, dL_log2, dDelta, ddK_ref, ddV_ref, BH, N, D, scale, causal);
        cudaDeviceSynchronize();

        cudaFree(dQf); cudaFree(dKf); cudaFree(dVf); cudaFree(ddOf); cudaFree(dOf);
        out_dQ.alloc(sz); out_dK.alloc(sz); out_dV.alloc(sz);
    }

    AccuracyReport run_verify(CUfunction fn_k1, CUfunction fn_k2, const SdpaBwdVoltaGenome &g, int sm1, int sm2) {
        prepare_poison_and_canaries(out_dQ);
        prepare_poison_and_canaries(out_dK);
        prepare_poison_and_canaries(out_dV);
        if (g.is_fused()) {
            // FUSED_1K accumulates into dQ via atomicAdd; zero payload ONLY (16 KB canaries stay intact!)
            cudaMemset(out_dQ.d_out, 0, out_dQ.n_elems * sizeof(float));
        }
        // Recompute Delta via fast candidate pre-pass (same as production!)
        int wpb = 4;
        dim3 dgrd((N + wpb - 1) / wpb, BH);
        compute_delta_f16_kernel<<<dgrd, wpb * 32>>>(ddOh, dOh, dDelta, BH, N, D);
        cudaDeviceSynchronize();

        float scale = 1.0f / std::sqrt((float)D);
        unsigned int gx1 = (unsigned int)((N + g.Bc() - 1) / g.Bc());
        void *args1[] = {&dQh, &dKh, &dVh, &ddOh, &dL_log2, &dDelta,
                         &out_dQ.d_out, &out_dK.d_out, &out_dV.d_out, &BH, &N, &scale};
        CUresult cr = cuLaunchKernel(fn_k1, gx1, (unsigned int)BH, 1,
                                     (unsigned int)g.threads(), 1, 1, (unsigned int)sm1, nullptr, args1, nullptr);
        if (cr == CUDA_SUCCESS && !g.is_fused()) {
            unsigned int gx2 = (unsigned int)((N + g.dq_Br() - 1) / g.dq_Br());
            void *args2[] = {&dQh, &dKh, &dVh, &ddOh, &dL_log2, &dDelta,
                             &out_dQ.d_out, &BH, &N, &scale};
            cr = cuLaunchKernel(fn_k2, gx2, (unsigned int)BH, 1,
                                (unsigned int)g.dq_threads(), 1, 1, (unsigned int)sm2, nullptr, args2, nullptr);
        }
        cudaError_t ce = cudaDeviceSynchronize();
        if (cr != CUDA_SUCCESS || ce != cudaSuccess) {
            AccuracyReport ar{};
            ar.passed = false;
            ar.fail_reason = "LAUNCH_OR_SYNC_ERR";
            return ar;
        }
        VerifyContract vc{};
        vc.mode = VerifyMode::EXACT;
        vc.max_abs_err = 1.2e-2f; // Tight FP16 P/dS backward quantization bound vs FP64 oracle!

        auto rq = audit_output_full(out_dQ, ddQ_ref, vc);
        if (!rq.passed) { rq.fail_reason = "dQ:" + rq.fail_reason; return rq; }
        auto rk = audit_output_full(out_dK, ddK_ref, vc);
        if (!rk.passed) { rk.fail_reason = "dK:" + rk.fail_reason; return rk; }
        auto rv = audit_output_full(out_dV, ddV_ref, vc);
        if (!rv.passed) { rv.fail_reason = "dV:" + rv.fail_reason; return rv; }

        AccuracyReport comb = rq;
        comb.max_abs_err = std::max({rq.max_abs_err, rk.max_abs_err, rv.max_abs_err});
        return comb;
    }

    void release() {
        auto cf = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(dQh); cf(dKh); cf(dVh); cf(ddOh); cf(dOh);
        cf(dL_log2); cf(dDelta); cf(ddQ_ref); cf(ddK_ref); cf(ddV_ref);
        out_dQ.free_buf(); out_dK.free_buf(); out_dV.free_buf();
    }
    ~BwdVerifyCase() { release(); }
};

struct BwdTier1Workspace {
    int BH = 0, N = 0, D = 0, causal = 1;
    BwdVerifyCase vc_aligned, vc_nondiv;
    __half *dQ = nullptr, *dK = nullptr, *dV = nullptr, *ddO = nullptr, *dO = nullptr;
    float  *dL_log2 = nullptr, *dDelta = nullptr;
    float  *ddQ = nullptr, *ddK = nullptr, *ddV = nullptr;
    float  *ddQ_r = nullptr, *ddK_r = nullptr, *ddV_r = nullptr;
    float  *dS_w = nullptr, *ddP_w = nullptr;
    __half *dP_h = nullptr, *ddS_h = nullptr;

    void init(int bh, int n, int d, int cs) {
        BH = bh; N = n; D = d; causal = cs;
        vc_aligned.init(4, 128, D, causal, 801ULL);
        vc_nondiv.init(3, 137, D, causal, 802ULL);

        size_t sz = (size_t)BH * N * D;
        size_t lsz = (size_t)BH * N;
        size_t s_sz = (size_t)BH * N * N;
        cudaMalloc(&dQ, sz * 2); cudaMalloc(&dK, sz * 2); cudaMalloc(&dV, sz * 2);
        cudaMalloc(&ddO, sz * 2); cudaMalloc(&dO, sz * 2);
        cudaMalloc(&dL_log2, lsz * 4); cudaMalloc(&dDelta, lsz * 4);
        cudaMalloc(&ddQ, sz * 4); cudaMalloc(&ddK, sz * 4); cudaMalloc(&ddV, sz * 4);
        cudaMalloc(&ddQ_r, sz * 4); cudaMalloc(&ddK_r, sz * 4); cudaMalloc(&ddV_r, sz * 4);
        cudaMalloc(&dS_w, s_sz * 4); cudaMalloc(&ddP_w, s_sz * 4);
        cudaMalloc(&dP_h, s_sz * 2); cudaMalloc(&ddS_h, s_sz * 2);

        size_t chunk = std::min<size_t>(sz, 1 << 18);
        std::vector<__half> hQ(chunk), hK(chunk), hV(chunk), hdO(chunk), hO(chunk);
        std::mt19937_64 rng(20261219ULL);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < chunk; ++i) {
            hQ[i] = __float2half_rn(nd(rng)); hK[i] = __float2half_rn(nd(rng));
            hV[i] = __float2half_rn(nd(rng)); hdO[i] = __float2half_rn(nd(rng));
            hO[i] = __float2half_rn(nd(rng) * 0.25f);
        }
        for (size_t off = 0; off < sz; off += chunk) {
            size_t ch = std::min(chunk, sz - off);
            cudaMemcpy(dQ + off, hQ.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dK + off, hK.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dV + off, hV.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ddO + off, hdO.data(), ch * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dO + off, hO.data(), ch * 2, cudaMemcpyHostToDevice);
        }
        std::vector<float> hL(lsz, std::log2((float)N) + 0.5f);
        cudaMemcpy(dL_log2, hL.data(), lsz * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
    }

    ~BwdTier1Workspace() {
        auto cf = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(dQ); cf(dK); cf(dV); cf(ddO); cf(dO); cf(dL_log2); cf(dDelta);
        cf(ddQ); cf(ddK); cf(ddV); cf(ddQ_r); cf(ddK_r); cf(ddV_r);
        cf(dS_w); cf(ddP_w); cf(dP_h); cf(ddS_h);
    }
};

struct BwdObs {
    SdpaBwdVoltaGenome genome;
    BwdT0Out           t0;
    bool               passed = false;
    bool               confirmed_record = false;
    int                regs = 0;  // max(regs_k1, regs_k2)
    int                regs1 = 0;
    int                regs2 = 0;
    int                spill = 0;
    float              real_ms = 0.0f;
    float              real_tf = 0.0f;
    float              cublas_ms = 0.0f;
    float              cublas_tf = 0.0f;
    float              speedup = 0.0f;
    double             max_err_aligned = 0.0;
    double             max_err_nondiv = 0.0;
    std::string        fail_reason;
    std::string        source_tag;
};

static BwdObs eval_bwd_tier1(
    const SdpaBwdVoltaGenome &g,
    const ArchProfile &arch,
    cublasHandle_t cublas,
    L2CacheFlusher &flusher,
    BwdTier1Workspace &ws,
    const std::string &kname,
    float cur_best_ms,
    int eval_idx
) {
    BwdObs obs{};
    obs.genome = g;
    int D = ws.D, BH = ws.BH, N = ws.N, causal = ws.causal;
    int sm1 = g.smem_bytes_k1(D);
    int sm2 = g.smem_bytes_k2(D);
    if (sm1 > arch.max_smem_per_block_optin || (!g.is_fused() && sm2 > arch.max_smem_per_block_optin)) {
        obs.fail_reason = "SMEM_OVERFLOW";
        return obs;
    }

    std::string src1 = emit_sdpa_bwd_k1_kernel(g, D, causal, kname + "_k1");
    CompiledKernel ck1 = compile_kernel_nvrtc(src1, kname + "_k1", arch, sm1, false, g.max_regs());
    if (!ck1.ok) { obs.fail_reason = "NVRTC_K1_FAIL"; return obs; }
    obs.regs1 = ck1.num_regs;
    int sp1 = std::max({ck1.spill_stores, ck1.spill_loads, ck1.local_bytes});
    obs.regs = obs.regs1; obs.spill = sp1;
    if (sp1 > 0) {
        obs.fail_reason = "SPILL_K1(" + std::to_string(sp1) + "B)";
        ck1.release();
        return obs;
    }

    CompiledKernel ck2{};
    if (!g.is_fused()) {
        std::string src2 = emit_sdpa_bwd_k2_dq_kernel(g, D, causal, kname + "_k2");
        ck2 = compile_kernel_nvrtc(src2, kname + "_k2", arch, sm2, false, 0);
        if (!ck2.ok) { obs.fail_reason = "NVRTC_K2_FAIL"; ck1.release(); return obs; }
        obs.regs2 = ck2.num_regs;
        int sp2 = std::max({ck2.spill_stores, ck2.spill_loads, ck2.local_bytes});
        obs.regs = std::max(obs.regs1, obs.regs2);
        obs.spill = sp2;
        if (sp2 > 0) {
            obs.fail_reason = "SPILL_K2(" + std::to_string(sp2) + "B)";
            ck1.release(); ck2.release();
            return obs;
        }
    }

    auto a1 = ws.vc_aligned.run_verify(ck1.func, ck2.func, g, sm1, sm2);
    obs.max_err_aligned = a1.max_abs_err;
    if (!a1.passed) { obs.fail_reason = "VERIFY_ALIGNED:" + a1.fail_reason; ck1.release(); ck2.release(); return obs; }

    auto a2 = ws.vc_nondiv.run_verify(ck1.func, ck2.func, g, sm1, sm2);
    obs.max_err_nondiv = a2.max_abs_err;
    if (!a2.passed) { obs.fail_reason = "VERIFY_NONDIV:" + a2.fail_reason; ck1.release(); ck2.release(); return obs; }

    float scale = 1.0f / std::sqrt((float)D);
    unsigned int gx1 = (unsigned int)((N + g.Bc() - 1) / g.Bc());
    unsigned int gx2 = g.is_fused() ? 0u : (unsigned int)((N + g.dq_Br() - 1) / g.dq_Br());
    double flops = (causal ? 5.0 : 10.0) * (double)BH * (double)N * (double)N * (double)D;
    size_t sz = (size_t)BH * N * D;

    auto run_cand = [&]() -> bool {
        int wpb = 4;
        dim3 dgrd((N + wpb - 1) / wpb, BH);
        compute_delta_f16_kernel<<<dgrd, wpb * 32>>>(ws.ddO, ws.dO, ws.dDelta, BH, N, D);
        if (g.is_fused()) cudaMemsetAsync(ws.ddQ, 0, sz * sizeof(float));
        void *args1[] = {&ws.dQ, &ws.dK, &ws.dV, &ws.ddO, &ws.dL_log2, &ws.dDelta,
                         &ws.ddQ, &ws.ddK, &ws.ddV, &BH, &N, &scale};
        if (cuLaunchKernel(ck1.func, gx1, (unsigned int)BH, 1,
                           (unsigned int)g.threads(), 1, 1, (unsigned int)sm1, nullptr, args1, nullptr) != CUDA_SUCCESS)
            return false;
        if (!g.is_fused()) {
            void *args2[] = {&ws.dQ, &ws.dK, &ws.dV, &ws.ddO, &ws.dL_log2, &ws.dDelta,
                             &ws.ddQ, &BH, &N, &scale};
            if (cuLaunchKernel(ck2.func, gx2, (unsigned int)BH, 1,
                               (unsigned int)g.dq_threads(), 1, 1, (unsigned int)sm2, nullptr, args2, nullptr) != CUDA_SUCCESS)
                return false;
        }
        return true;
    };
    auto run_ref = [&]() -> bool {
        return run_cublas_fp16_sdpa_bwd(
            cublas, ws.dQ, ws.dK, ws.dV, ws.ddO, ws.dO, ws.dL_log2, ws.dDelta,
            ws.dS_w, ws.ddP_w, ws.dP_h, ws.ddS_h, ws.ddQ_r, ws.ddK_r, ws.ddV_r,
            BH, N, D, scale, causal);
    };

    auto tr = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 3, 9);
    if (!tr.ok) { obs.fail_reason = "BENCH_FAIL:" + tr.err; ck1.release(); ck2.release(); return obs; }

    // New-Record Confirmation Gate: fresh-seed non-divisible (N=193) FP64 verify + 21-iter L2-flushed A/B!
    if (cur_best_ms <= 0.0f || tr.cand_median_ms < cur_best_ms * 1.005f) {
        BwdVerifyCase vc_fresh;
        vc_fresh.init(2, 193, D, causal, 11000ULL + (uint64_t)eval_idx * 131ULL);
        auto a3 = vc_fresh.run_verify(ck1.func, ck2.func, g, sm1, sm2);
        if (!a3.passed) {
            obs.fail_reason = "CONFIRM_N193:" + a3.fail_reason;
            ck1.release(); ck2.release();
            return obs;
        }
        obs.max_err_nondiv = std::max(obs.max_err_nondiv, a3.max_abs_err);
        auto tr2 = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 5, 21);
        if (!tr2.ok) { obs.fail_reason = "CONFIRM_BENCH:" + tr2.err; ck1.release(); ck2.release(); return obs; }
        tr = tr2;
        if (cur_best_ms <= 0.0f || tr.cand_median_ms < cur_best_ms) obs.confirmed_record = true;
    }

    ck1.release(); ck2.release();
    obs.passed    = true;
    obs.real_ms   = tr.cand_median_ms;
    obs.real_tf   = tr.cand_tflops;
    obs.cublas_ms = tr.ref_median_ms;
    obs.cublas_tf = tr.ref_tflops;
    obs.speedup   = tr.relative_speedup;
    return obs;
}

static void save_bwd_best(
    const std::string &prefix, const BwdObs &best, int BH, int N, int D, int causal,
    int eval_idx, double elapsed_s
) {
    mkdir("checkpoints", 0755);
    {
        std::ofstream f("checkpoints/" + prefix + "_best_k1.cu");
        f << emit_sdpa_bwd_k1_kernel(best.genome, D, causal, "cubean_evolved_sdpa_bwd_k1");
    }
    if (!best.genome.is_fused()) {
        std::ofstream f("checkpoints/" + prefix + "_best_k2.cu");
        f << emit_sdpa_bwd_k2_dq_kernel(best.genome, D, causal, "cubean_evolved_sdpa_bwd_k2_dq");
    }
    std::ofstream f("checkpoints/" + prefix + "_best.json");
    f << "{\n"
      << "  \"prefix\": \"" << prefix << "\",\n"
      << "  \"BH\": " << BH << ", \"N\": " << N << ", \"D\": " << D << ", \"causal\": " << causal << ",\n"
      << "  \"arch\": \"" << (best.genome.is_fused() ? "FUSED_1K" : "SPLIT_2K") << "\",\n"
      << "  \"eval_idx\": " << eval_idx << ", \"elapsed_s\": " << elapsed_s << ",\n"
      << "  \"real_ms\": " << best.real_ms << ", \"real_tflops\": " << best.real_tf << ",\n"
      << "  \"cublas_ms\": " << best.cublas_ms << ", \"cublas_tflops\": " << best.cublas_tf << ",\n"
      << "  \"speedup_vs_cublas\": " << best.speedup << ",\n"
      << "  \"regs_k1\": " << best.regs1 << ", \"regs_k2\": " << best.regs2 << ", \"spill_bytes\": " << best.spill << ",\n"
      << "  \"smem_k1\": " << best.genome.smem_bytes_k1(D) << ", \"smem_k2\": " << best.genome.smem_bytes_k2(D) << ",\n"
      << "  \"max_err_aligned\": " << best.max_err_aligned << ", \"max_err_nondiv\": " << best.max_err_nondiv << ",\n"
      << "  \"genome_summary\": \"" << sdpa_bwd_genome_summary(best.genome, D) << "\"\n"
      << "}\n";
}

static void invoke_bwd_plotter(const std::string &csv_path, const std::string &plot_prefix, const std::string &title) {
    mkdir("plots", 0755);
    std::string cmd = "python3 scripts/plot_evolution.py \"" + csv_path + "\" --out-prefix \"" +
                      plot_prefix + "\" --title \"" + title + "\" >/dev/null 2>&1";
    int rc = std::system(cmd.c_str());
    (void)rc;
}

int main(int argc, char **argv) {
    int BH = 16, N = 4096, D = 64, causal = 1;
    int rounds = 0, duration_sec = 0, batch_k = 8, chains = 16384, budget = 260;
    int plot_every = 4;
    int t0_gpu = 0, t1_gpu = 1;
    uint64_t base_seed = 20261225ULL;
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
        out_prefix = "bwd_v100_BH" + std::to_string(BH) + "_N" + std::to_string(N) +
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
    BwdTier1Workspace ws;
    ws.init(BH, N, D, causal);

    mkdir("checkpoints", 0755);
    mkdir("plots", 0755);
    std::string csv_path = "checkpoints/" + out_prefix + "_history.csv";
    std::string plot_prefix = "plots/" + out_prefix;
    std::string plot_title = "CuBean V3 MAP-Elites Volta FA-2 BACKWARD (BH=" + std::to_string(BH) +
                             ", N=" + std::to_string(N) + ", D=" + std::to_string(D) +
                             (causal ? ", Causal)" : ", Full)");

    std::ofstream csv_f(csv_path);
    csv_f << "eval_idx,round,elapsed_s,source,passed,confirmed_record,real_ms,real_tf,"
          << "cublas_ms,cublas_tf,speedup,best_tf,best_speedup,regs,spill,smem,"
          << "err_aligned,err_nondiv,fail_reason,genome_summary\n";
    csv_f.flush();

    printf("===========================================================================\n");
    printf(" CuBean Volta HMMA.884 FlashAttention-2 BACKWARD V3 (MAP-Elites + Decoupled)\n");
    printf("   Workload: BH=%d, N=%d, D=%d, causal=%d | GPU%d=Tier0, GPU%d=Tier1\n",
           BH, N, D, causal, t0_gpu, t1_gpu);
    printf("   Space:    BOTH SPLIT_2K (0-atomic) & FUSED_1K (5-GEMM atomic dQ), 288 niches\n");
    printf("   Gates:    0B spill | 3-Tensor FP64 Oracle (dQ,dK,dV on N=128,137,+193) | 21x\n");
    printf("===========================================================================\n");
    std::fflush(stdout);

    struct NicheCell {
        bool   has_champ = false;
        BwdObs champ{};
        int    n_trials = 0;
        int    n_passed = 0;
        int    n_spilled = 0;
        double sum_reg_err = 0.0;
        int    n_reg_obs = 0;
    };
    std::vector<NicheCell> niches(kBwdNiches);

    BwdCalib cal = make_default_bwd_calib();
    cudaSetDevice(t0_gpu);
    BwdCalib *d_cal = nullptr;
    cudaMalloc(&d_cal, sizeof(BwdCalib));
    cudaSetDevice(t1_gpu);

    std::vector<SdpaBwdVoltaGenome> elites;
    std::vector<BwdObs> all_obs;
    std::unordered_set<uint64_t> seen;
    bool has_best = false;
    BwdObs best{};
    std::mt19937_64 host_rng(base_seed ^ 0x517cc1b727220a95ULL);
    int eval_idx = 0;
    int stagnation_rounds = 0;
    auto t_start = std::chrono::steady_clock::now();

    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    auto save_niches_csv = [&]() {
        std::ofstream nf("checkpoints/" + out_prefix + "_niches.csv");
        nf << "niche_id,arch,n_trials,n_passed,pass_rate,peak_tf,peak_ms,speedup,regs_k1,regs_k2,smem_k1,smem_k2,champ_genome\n";
        std::vector<int> ids;
        for (int i = 0; i < kBwdNiches; ++i) if (niches[i].has_champ) ids.push_back(i);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        for (int id : ids) {
            const auto &c = niches[id];
            double pr = (c.n_trials > 0) ? (100.0 * c.n_passed / c.n_trials) : 0.0;
            nf << id << "," << (c.champ.genome.is_fused() ? "FUSED_1K" : "SPLIT_2K") << ","
               << c.n_trials << "," << c.n_passed << "," << pr << ","
               << c.champ.real_tf << "," << c.champ.real_ms << "," << c.champ.speedup << ","
               << c.champ.regs1 << "," << c.champ.regs2 << ","
               << c.champ.genome.smem_bytes_k1(D) << "," << c.champ.genome.smem_bytes_k2(D) << ",\""
               << sdpa_bwd_genome_summary(c.champ.genome, D) << "\"\n";
        }
    };

    for (int rnd = 0; ; ++rnd) {
        if (duration_sec > 0 && elapsed_sec() >= (double)duration_sec) break;
        if (rounds > 0 && rnd >= rounds) break;

        cudaSetDevice(t0_gpu);
        cudaMemcpy(d_cal, &cal, sizeof(BwdCalib), cudaMemcpyHostToDevice);
        SdpaBwdVoltaGenome *d_el = nullptr;
        if (!elites.empty()) {
            cudaMalloc(&d_el, elites.size() * sizeof(SdpaBwdVoltaGenome));
            cudaMemcpy(d_el, elites.data(), elites.size() * sizeof(SdpaBwdVoltaGenome), cudaMemcpyHostToDevice);
        }
        BwdChainBest *d_out = nullptr;
        unsigned long long *d_ev = nullptr;
        cudaMalloc(&d_out, (size_t)chains * sizeof(BwdChainBest));
        cudaMalloc(&d_ev, sizeof(unsigned long long));
        cudaMemset(d_ev, 0, sizeof(unsigned long long));

        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        bwd_dhmc::bwd_pt_dhmc_kernel<<<(chains + 255) / 256, 256>>>(
            chains, budget, 0.015f, 1.80f, base_seed + (uint64_t)rnd * 99991ULL,
            arch0, d_cal, BH, N, D, causal, d_el, (int)elites.size(), d_out, d_ev);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float t0_ms = 0; cudaEventElapsedTime(&t0_ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        unsigned long long h_ev = 0;
        cudaMemcpy(&h_ev, d_ev, sizeof(h_ev), cudaMemcpyDeviceToHost);
        std::vector<BwdChainBest> h_out(chains);
        cudaMemcpy(h_out.data(), d_out, (size_t)chains * sizeof(BwdChainBest), cudaMemcpyDeviceToHost);
        if (d_el) cudaFree(d_el);
        cudaFree(d_out); cudaFree(d_ev);

        std::sort(h_out.begin(), h_out.end(), [](const BwdChainBest &a, const BwdChainBest &b) {
            return a.eval.energy < b.eval.energy;
        });

        printf("\n[Round %d | t=%.0fs] Tier-0 PT-DHMC: %llu evals (%.1f M/s) | bestE=%.4f | curBest=%.2f TF (%.2fx)\n",
               rnd + 1, elapsed_sec(), h_ev, (h_ev / (t0_ms * 1e3)), h_out[0].eval.energy,
               has_best ? best.real_tf : 0.0f, has_best ? best.speedup : 0.0f);

        std::vector<int> v_niches;
        for (int i = 0; i < kBwdNiches; ++i) if (niches[i].has_champ) v_niches.push_back(i);
        std::sort(v_niches.begin(), v_niches.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        std::vector<std::pair<double, int>> ucb_niches;
        double btf = has_best ? std::max(1.0, (double)best.real_tf) : 1.0;
        double log_tot = std::log((double)std::max(eval_idx, 1) + 2.0);
        for (int id : v_niches) {
            double exploit = (double)niches[id].champ.real_tf / btf;
            double explore = 0.26 * std::sqrt(log_tot / (double)(niches[id].n_trials + 1));
            ucb_niches.push_back({exploit + explore, id});
        }
        std::sort(ucb_niches.begin(), ucb_niches.end(), [](const auto &a, const auto &b) { return a.first > b.first; });

        struct Proposal { SdpaBwdVoltaGenome g; BwdT0Out t0; std::string tag; };
        std::vector<Proposal> batch;
        auto try_add = [&](const SdpaBwdVoltaGenome &g, const std::string &tag) -> bool {
            if (g.smem_bytes_k1(D) > arch1.max_smem_per_block_optin) return false;
            if (!g.is_fused() && g.smem_bytes_k2(D) > arch1.max_smem_per_block_optin) return false;
            if (!seen.insert(hash_bwd(g)).second) return false;
            batch.push_back({g, eval_bwd_t0(g, arch0, cal, BH, N, D, causal), tag});
            return true;
        };

        // 1. Niche-diversified PT-DHMC exploit (guarantee BOTH SPLIT_2K & FUSED_1K explored early!)
        int n_dhmc = v_niches.empty() ? batch_k : std::max(2, batch_k / 2 - 1);
        int dhmc_nc[kBwdNiches] = {};
        int per_nc_cap = (v_niches.size() >= 3) ? 1 : 2;
        if (rnd == 0) {
            // Seed round 1 with both FUSED_1K and SPLIT_2K top proposals from PT-DHMC!
            int got_f = 0, got_s = 0;
            for (const auto &c : h_out) {
                if (!c.eval.feasible) continue;
                int nid = bwd_niche_id(c.genome);
                if (dhmc_nc[nid] >= 1) continue;
                if (c.genome.is_fused() && got_f < batch_k / 2) {
                    if (try_add(c.genome, "dhmc")) { dhmc_nc[nid]++; got_f++; }
                } else if (!c.genome.is_fused() && got_s < batch_k / 2) {
                    if (try_add(c.genome, "dhmc")) { dhmc_nc[nid]++; got_s++; }
                }
                if ((int)batch.size() >= batch_k) break;
            }
        }
        for (const auto &c : h_out) {
            if ((int)batch.size() >= n_dhmc) break;
            if (!c.eval.feasible) continue;
            int nid = bwd_niche_id(c.genome);
            if (dhmc_nc[nid] >= per_nc_cap) continue;
            if (try_add(c.genome, "dhmc")) dhmc_nc[nid]++;
        }

        // 2. UCB MAP-Elites neighborhood mutations
        if (!v_niches.empty()) {
            int target_mut = std::min(batch_k - 2, (int)batch.size() + 3);
            int mut_added = 0;
            for (int tries = 0; tries < 500 && (int)batch.size() < target_mut; ++tries) {
                int chosen_nid = (mut_added == 0)
                    ? v_niches[host_rng() % std::min<size_t>(v_niches.size(), 3)]
                    : ucb_niches[std::min(std::min<size_t>(ucb_niches.size(), 12) - 1,
                        (size_t)(std::pow((double)(host_rng() % 1000) / 1000.0, 1.6) * std::min<size_t>(ucb_niches.size(), 12)))].second;
                SdpaBwdVoltaGenome cand = niches[chosen_nid].champ.genome;
                int n_flips = (mut_added == 0) ? 1 : ((stagnation_rounds >= 3 || (tries % 2 == 0)) ? 2 : 1);
                for (int f = 0; f < n_flips; ++f) {
                    int d = (int)(host_rng() % kBwdCoords);
                    int lim = bwd_clim(d);
                    uint8_t ov = bwd_getc(cand, d);
                    bwd_setc(cand, d, (uint8_t)((ov + 1 + (host_rng() % (lim - 1))) % lim));
                }
                if (try_add(cand, (n_flips == 1) ? "mut1" : "mut2")) ++mut_added;
            }
        }

        // 3. Strictly Cross-Niche Crossover
        if (v_niches.size() >= 2 && (int)batch.size() < batch_k - 1) {
            for (int tries = 0; tries < 120 && (int)batch.size() < batch_k - 1; ++tries) {
                int nid_a = ucb_niches[host_rng() % std::min<size_t>(ucb_niches.size(), 8)].second;
                int nid_b = v_niches[host_rng() % std::min<size_t>(v_niches.size(), 20)];
                if (nid_a == nid_b) continue;
                SdpaBwdVoltaGenome child = niches[nid_a].champ.genome;
                const SdpaBwdVoltaGenome &gb = niches[nid_b].champ.genome;
                for (int d = 0; d < kBwdCoords; ++d)
                    if (host_rng() & 1ULL) bwd_setc(child, d, bwd_getc(gb, d));
                int md = (int)(host_rng() % kBwdCoords);
                bwd_setc(child, md, (uint8_t)(host_rng() % bwd_clim(md)));
                try_add(child, "xover");
            }
        }

        // 4. Warm-replica / novel-niche explorer
        for (int tries = 0; tries < 400 && (int)batch.size() < batch_k; ++tries) {
            const auto &c = h_out[host_rng() % std::min<size_t>(h_out.size(), 6144)];
            if (!c.eval.feasible) continue;
            int nid = bwd_niche_id(c.genome);
            if ((c.lane >= 8 && niches[nid].n_trials < 12) || (tries > 150 && c.lane >= 8) || tries > 280)
                try_add(c.genome, "warm");
        }
        for (const auto &c : h_out) {
            if ((int)batch.size() >= batch_k) break;
            if (!c.eval.feasible) continue;
            try_add(c.genome, "fill");
        }
        if (batch.empty()) break;

        cudaSetDevice(t1_gpu);
        bool round_improved = false;
        for (size_t bi = 0; bi < batch.size(); ++bi) {
            if (duration_sec > 0 && elapsed_sec() >= (double)duration_sec) break;
            ++eval_idx;
            char kn[64];
            std::snprintf(kn, sizeof(kn), "bwd_e%d", eval_idx);
            float cur_best_ms = has_best ? best.real_ms : 0.0f;
            auto obs = eval_bwd_tier1(batch[bi].g, arch1, cublas, flusher, ws, kn, cur_best_ms, eval_idx);
            obs.t0 = batch[bi].t0;
            obs.source_tag = batch[bi].tag;
            double now_s = elapsed_sec();

            int nid = bwd_niche_id(obs.genome);
            NicheCell &nc = niches[nid];
            nc.n_trials++;
            if (obs.regs1 > 0 && obs.spill == 0) {
                nc.sum_reg_err += (obs.regs1 - obs.genome.est_regs_k1(D));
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
                    save_bwd_best(out_prefix, best, BH, N, D, causal, eval_idx, now_s);
                }
                printf("  [T1 PASS %-5s%s] %-66s | %.3fms (%.2f TF, %.2fx) | r=%d/%d err=%.1e/%.1e\n",
                       obs.source_tag.c_str(), is_new_rec ? " *NEW BEST*" : "",
                       sdpa_bwd_genome_summary(obs.genome, D).substr(0, 66).c_str(),
                       obs.real_ms, obs.real_tf, obs.speedup,
                       obs.regs1, obs.regs2, obs.max_err_aligned, obs.max_err_nondiv);
            } else {
                if (obs.spill > 0) nc.n_spilled++;
                printf("  [T1 REJ  %-5s] %-66s | r=%d/%d sp=%dB | %s\n",
                       obs.source_tag.c_str(),
                       sdpa_bwd_genome_summary(obs.genome, D).substr(0, 66).c_str(),
                       obs.regs1, obs.regs2, obs.spill, obs.fail_reason.c_str());
            }

            std::string gsum = sdpa_bwd_genome_summary(obs.genome, D);
            csv_f << eval_idx << "," << (rnd + 1) << "," << now_s << "," << obs.source_tag << ","
                  << (obs.passed ? 1 : 0) << "," << (obs.confirmed_record ? 1 : 0) << ","
                  << obs.real_ms << "," << obs.real_tf << ","
                  << obs.cublas_ms << "," << obs.cublas_tf << "," << obs.speedup << ","
                  << (has_best ? best.real_tf : 0.0f) << "," << (has_best ? best.speedup : 0.0f) << ","
                  << obs.regs << "," << obs.spill << "," << obs.genome.smem_bytes_k1(D) << ","
                  << obs.max_err_aligned << "," << obs.max_err_nondiv << ","
                  << "\"" << obs.fail_reason << "\",\"" << gsum << "\"\n";
            csv_f.flush();
            all_obs.push_back(obs);
        }
        std::fflush(stdout);

        if (round_improved) stagnation_rounds = 0;
        else ++stagnation_rounds;

        // Tier 2: MAP-Elites Seed Selection + Decoupled Per-Niche Calibration
        std::vector<BwdObs> passed;
        for (const auto &o : all_obs) if (o.passed) passed.push_back(o);

        std::vector<int> active_niches;
        for (int i = 0; i < kBwdNiches; ++i) if (niches[i].has_champ) active_niches.push_back(i);
        std::sort(active_niches.begin(), active_niches.end(), [&](int a, int b) {
            return niches[a].champ.real_tf > niches[b].champ.real_tf;
        });
        elites.clear();
        std::unordered_set<int> seed_nids;
        for (size_t i = 0; i < std::min<size_t>(active_niches.size(), 16); ++i) {
            elites.push_back(niches[active_niches[i]].champ.genome);
            seed_nids.insert(active_niches[i]);
        }
        if (active_niches.size() > 16) {
            std::vector<std::pair<double, int>> rem_ucb;
            double btf2 = has_best ? std::max(1.0, (double)best.real_tf) : 1.0;
            double lt2  = std::log((double)std::max(eval_idx, 1) + 2.0);
            for (int id : active_niches) {
                if (seed_nids.count(id)) continue;
                double sc = (double)niches[id].champ.real_tf / btf2 + 0.30 * std::sqrt(lt2 / (double)(niches[id].n_trials + 1));
                rem_ucb.push_back({sc, id});
            }
            std::sort(rem_ucb.begin(), rem_ucb.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            for (size_t i = 0; i < std::min<size_t>(rem_ucb.size(), 8); ++i)
                elites.push_back(niches[rem_ucb[i].second].champ.genome);
        }

        double rsum = 0; int rcnt = 0;
        std::vector<float> ratios;
        BwdCalib base_c = make_default_bwd_calib();
        base_c.c_compute = 1.0f; base_c.c_hbm = 1.0f; base_c.feat_weight = 0.0f;
        for (int n = 0; n < kBwdNiches; ++n) base_c.niche_ucb_bonus[n] = 0.0f;
        for (const auto &o : all_obs) {
            if (o.regs1 > 0 && o.spill == 0) { rsum += (o.regs1 - o.genome.est_regs_k1(D)); ++rcnt; }
            if (o.passed) {
                auto bev = eval_bwd_t0(o.genome, arch0, base_c, BH, N, D, causal);
                ratios.push_back(o.real_ms / std::max(bev.est_ms, 1e-4f));
            }
        }
        if (rcnt >= 2) cal.reg_bias = std::max(-32.0f, std::min(64.0f, (float)(rsum / rcnt)));
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            float mr = std::max(0.7f, std::min(4.0f, ratios[ratios.size() / 2]));
            cal.c_compute = 0.6f * cal.c_compute + 0.4f * mr;
        }

        double n_spd_sum[kBwdNiches] = {}; int n_spd_cnt[kBwdNiches] = {};
        BwdCalib phys_c = make_default_bwd_calib();
        phys_c.c_compute = cal.c_compute; phys_c.c_hbm = cal.c_hbm; phys_c.feat_weight = 0.0f;
        for (int n = 0; n < kBwdNiches; ++n) {
            phys_c.niche_ucb_bonus[n] = 0.0f;
            phys_c.niche_reg_bias[n] = (niches[n].n_reg_obs > 0)
                ? (float)((niches[n].sum_reg_err + 2.0 * cal.reg_bias) / (niches[n].n_reg_obs + 2.0))
                : cal.reg_bias;
        }
        for (const auto &o : passed) {
            int nid = bwd_niche_id(o.genome);
            auto pev = eval_bwd_t0(o.genome, arch0, phys_c, BH, N, D, causal);
            n_spd_sum[nid] += std::log((double)o.real_ms / std::max((double)pev.est_ms, 1e-4));
            n_spd_cnt[nid] += 1;
        }
        int tried_niches = 0;
        double niche_H = 0.0;
        for (int n = 0; n < kBwdNiches; ++n) {
            const auto &nc = niches[n];
            cal.niche_reg_bias[n] = std::max(-48.0f, std::min(72.0f, phys_c.niche_reg_bias[n]));
            cal.niche_has_verified[n] = nc.has_champ ? 1 : 0;
            cal.niche_speed_resid[n] = (n_spd_cnt[n] > 0)
                ? std::max(-0.55f, std::min(0.55f, (float)(n_spd_sum[n] / (n_spd_cnt[n] + 1.5))))
                : 0.0f;
            if (nc.n_passed == 0 && nc.n_spilled > 0)
                cal.niche_spill_pen[n] = std::min(1.40f, 0.45f * (float)nc.n_spilled);
            else if (nc.n_passed > 0)
                cal.niche_spill_pen[n] = 0.12f * ((float)nc.n_spilled / (float)std::max(nc.n_trials, 1));
            else
                cal.niche_spill_pen[n] = 0.0f;
            cal.niche_ucb_bonus[n] = -0.06f / std::sqrt((float)nc.n_trials + 1.0f);
            if (nc.n_trials > 0) {
                tried_niches++;
                double p = (double)nc.n_trials / (double)std::max(eval_idx, 1);
                niche_H -= p * std::log2(p);
            }
        }

        if (passed.size() >= 6) {
            double mean_l = 0.0;
            for (const auto &o : passed) mean_l += std::log((double)o.real_ms);
            mean_l /= (double)passed.size();
            double csum[kBwdCoords][kBwdMaxVal] = {}; int ccnt[kBwdCoords][kBwdMaxVal] = {};
            for (const auto &o : passed) {
                double rel = std::log((double)o.real_ms) - mean_l;
                for (int d = 0; d < kBwdCoords; ++d) {
                    int v = bwd_getc(o.genome, d);
                    if (v < kBwdMaxVal) { csum[d][v] += rel; ccnt[d][v] += 1; }
                }
            }
            for (int d = 0; d < kBwdCoords; ++d)
                for (int v = 0; v < bwd_clim(d); ++v) {
                    double w = (d < 6) ? 12.0 : 4.0;
                    cal.coord_bonus[d][v] = std::max(-0.22f, std::min(0.22f, (float)(csum[d][v] / (ccnt[d][v] + w))));
                }
        }

        if (round_improved || (plot_every > 0 && ((rnd + 1) % plot_every == 0))) {
            invoke_bwd_plotter(csv_path, plot_prefix, plot_title);
            save_niches_csv();
        }

        printf("  [Tier-2 QD   ] verified=%zu/%zu | niches=%zu/%d H=%.2fb | c_comp=%.2f reg=%+.1f | stag=%d | best=%.2f TF (%.2fx)\n",
               passed.size(), all_obs.size(), active_niches.size(), tried_niches, niche_H,
               cal.c_compute, cal.reg_bias, stagnation_rounds,
               has_best ? best.real_tf : 0.0f, has_best ? best.speedup : 0.0f);
        std::fflush(stdout);
    }

    invoke_bwd_plotter(csv_path, plot_prefix, plot_title);
    save_niches_csv();
    cudaSetDevice(t0_gpu);
    if (d_cal) cudaFree(d_cal);
    cudaSetDevice(t1_gpu);

    printf("\n===========================================================================\n");
    if (has_best) {
        save_bwd_best(out_prefix, best, BH, N, D, causal, eval_idx, elapsed_sec());
        printf(" BEST EVOLVED VOLTA HMMA.884 FLASHATTENTION-2 BACKWARD (%s)\n", out_prefix.c_str());
        printf("   Genome:   %s\n", sdpa_bwd_genome_summary(best.genome, D).c_str());
        printf("   Real GPU: %.3f ms | %.2f TFLOPS | %.2fx faster than cuBLAS FP16 TC BWD (%.3f ms, %.2f TF)\n",
               best.real_ms, best.real_tf, best.speedup, best.cublas_ms, best.cublas_tf);
        printf("   Audit:    regs=%d/%d | spill=0 B | maxErr_aligned=%.2e | maxErr_nondiv=%.2e\n",
               best.regs1, best.regs2, best.max_err_aligned, best.max_err_nondiv);
        printf("   History:  %s (%d Tier-1 evals in %.1fs)\n", csv_path.c_str(), eval_idx, elapsed_sec());
        printf("   Plots:    %s_curve.svg & %s_curve.png\n", plot_prefix.c_str(), plot_prefix.c_str());
    } else {
        printf(" No candidate passed all Tier-1 gates.\n");
    }
    printf("===========================================================================\n");

    cublasDestroy(cublas);
    return has_best ? 0 : 1;
}
