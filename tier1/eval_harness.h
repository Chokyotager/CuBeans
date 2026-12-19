#pragma once
// CuBean — Tier-1 End-to-End Real-GPU Verification & Benchmarking Harness
//
// Pipeline per candidate genome:
//   1. Exhaustive static CTA-tile / swizzle / race / resource verification (<1 ms)
//   2. Deterministic CUDA/PTX lowering -> NVRTC + Driver API compilation
//   3. Hard ptxas register/spill gate (spill_bytes <= contract.max_spill_bytes)
//   4. Poison-NaN + Canary full-tensor numerical audit vs independent FP32/FP64 truth
//      across BOTH aligned AND non-divisible holdout shapes
//   5. Mandatory L2-flushed paired A/B/A/B timing against cuBLAS FP16 Tensor Core baseline

#include "../include/cubean/arch_profile.h"
#include "../include/cubean/dsl_ir.h"
#include "../include/cubean/arch_backend.h"
#include "../include/cubean/static_verify.h"
#include "../include/cubean/anti_hack.h"
#include "nvrtc_driver.h"
#include <cublas_v2.h>
#include <vector>
#include <cmath>
#include <random>

namespace cubean {

struct Tier1EvalReport {
    bool               passed_all = false;
    StaticVerifyResult static_res;
    int                num_regs = 0;
    int                spill_bytes = 0;
    int                smem_bytes = 0;
    float              compile_ms = 0.0f;
    AccuracyReport     acc_primary;
    AccuracyReport     acc_nondiv;
    PairedTimingResult timing;
    std::string        fail_stage;
    std::string        fail_reason;
};

namespace tier1_detail {

// Exact independent FP32 reference GEMM: C[M,N] = A_fp32[M,K] @ B_fp32[N,K]^T via cuBLAS SGEMM
inline bool run_cublas_fp32_ref(
    cublasHandle_t handle,
    const float *d_A, const float *d_B, float *d_C,
    int M, int N, int K
) {
    // Row-major C[M,N] = A[M,K] * B[N,K]^T  <=>  Col-major C^T[N,M] = B[K,N]^T * A[K,M]
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasSgemm(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, K,
        d_A, K,
        &beta,
        d_C, N
    );
    return (st == CUBLAS_STATUS_SUCCESS);
}

// Baseline cuBLAS FP16 Tensor Core GEMM (fair apples-to-apples speed baseline!)
inline bool run_cublas_fp16_tc(
    cublasHandle_t handle,
    const __half *d_A, const __half *d_B, float *d_C,
    int M, int N, int K
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, CUDA_R_16F, K,
        d_A, CUDA_R_16F, K,
        &beta,
        d_C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS);
}

// GPU Quantize & Pack helpers (used for exact & approximate e2e testing)
__device__ __forceinline__ float quant_e2m1(float x, int grid_mode) {
    float a = fabsf(x), q;
    if (grid_mode == 1) {
        if      (a < 0.5f) q = 0.0f; else if (a < 1.5f) q = 1.0f;
        else if (a < 2.5f) q = 2.0f; else if (a < 3.5f) q = 3.0f;
        else if (a < 5.0f) q = 4.0f; else if (a < 7.0f) q = 6.0f;
        else if (a < 9.5f) q = 8.0f; else               q = 10.0f;
    } else {
        if      (a < 0.5f) q = 0.0f; else if (a < 1.5f) q = 1.0f;
        else if (a < 2.5f) q = 2.0f; else if (a < 3.5f) q = 3.0f;
        else if (a < 5.0f) q = 4.0f; else if (a < 7.0f) q = 6.0f;
        else if (a < 10.f) q = 8.0f; else               q = 12.0f;
    }
    return copysignf(q, x);
}

__global__ void fp32_to_fp16_kernel(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void pack2x_fp4_A_kernel(
    const float * __restrict__ A, __half * __restrict__ Ap, float * __restrict__ SA,
    int M, int K, float beta, float clip_mult, int grid_mode
) {
    int m2 = blockIdx.x;
    int M_p = (M + 1) / 2;
    if (m2 >= M_p) return;
    int r0 = 2 * m2, r1 = r0 + 1;
    float mx0 = 0.0f, mx1 = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        mx0 = fmaxf(mx0, fabsf(A[(size_t)r0 * K + k]));
        if (r1 < M) mx1 = fmaxf(mx1, fabsf(A[(size_t)r1 * K + k]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, off));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, off));
    }
    __shared__ float s0[8], s1[8];
    if ((threadIdx.x & 31) == 0) { s0[threadIdx.x >> 5] = mx0; s1[threadIdx.x >> 5] = mx1; }
    __syncthreads();
    if (threadIdx.x < 8) {
        mx0 = s0[threadIdx.x]; mx1 = s1[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFu, mx1, off));
        }
        if (threadIdx.x == 0) { s0[0] = mx0; s1[0] = mx1; }
    }
    __syncthreads();
    float qmax = (grid_mode == 1) ? 10.0f : 12.0f;
    float am0 = s0[0] * clip_mult, am1 = s1[0] * clip_mult;
    float sc0 = (am0 > 1e-8f) ? (am0 / qmax) : 0.0f;
    float sc1 = (am1 > 1e-8f) ? (am1 / qmax) : 0.0f;
    float inv0 = (am0 > 1e-8f) ? (qmax / am0) : 0.0f;
    float inv1 = (am1 > 1e-8f) ? (qmax / am1) : 0.0f;
    if (threadIdx.x == 0) { SA[r0] = sc0; if (r1 < M) SA[r1] = sc1; }
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float q0 = quant_e2m1(A[(size_t)r0 * K + k] * inv0, grid_mode);
        float q1 = (r1 < M) ? quant_e2m1(A[(size_t)r1 * K + k] * inv1, grid_mode) : 0.0f;
        Ap[(size_t)m2 * K + k] = __float2half_rn(fmaf(beta, q0, q1));
    }
}

__global__ void quant_fp4_B_kernel(
    const float * __restrict__ B, __half * __restrict__ Bq, float * __restrict__ SB,
    int N, int K, float clip_mult, int grid_mode
) {
    int r = blockIdx.x;
    if (r >= N) return;
    float mx = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(B[(size_t)r * K + k]));
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 8) {
        mx = sm[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFu, mx, off));
        if (threadIdx.x == 0) sm[0] = mx;
    }
    __syncthreads();
    float qmax = (grid_mode == 1) ? 10.0f : 12.0f;
    float am = sm[0] * clip_mult;
    float sc = (am > 1e-8f) ? (am / qmax) : 0.0f;
    float inv = (am > 1e-8f) ? (qmax / am) : 0.0f;
    if (threadIdx.x == 0) SB[r] = sc;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        Bq[(size_t)r * K + k] = __float2half_rn(quant_e2m1(B[(size_t)r * K + k] * inv, grid_mode));
    }
}

__global__ void pack2x_ternary_kernel(
    const float * __restrict__ X, __half * __restrict__ Xp, float * __restrict__ SX,
    int R, int K, float weight_hi
) {
    int r2 = blockIdx.x;
    int R_p = (R + 1) / 2;
    if (r2 >= R_p) return;
    int r0 = 2 * r2, r1 = r0 + 1;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        s0 += fabsf(X[(size_t)r0 * K + k]);
        if (r1 < R) s1 += fabsf(X[(size_t)r1 * K + k]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, off);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
    }
    __shared__ float sm0[8], sm1[8];
    if ((threadIdx.x & 31) == 0) { sm0[threadIdx.x >> 5] = s0; sm1[threadIdx.x >> 5] = s1; }
    __syncthreads();
    if (threadIdx.x < 8) {
        s0 = sm0[threadIdx.x]; s1 = sm1[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) {
            s0 += __shfl_xor_sync(0xFFu, s0, off);
            s1 += __shfl_xor_sync(0xFFu, s1, off);
        }
        if (threadIdx.x == 0) { sm0[0] = s0; sm1[0] = s1; }
    }
    __syncthreads();
    float sc0 = sm0[0] / (float)K, sc1 = sm1[0] / (float)K;
    float inv0 = (sc0 > 1e-8f) ? (1.0f / sc0) : 0.0f;
    float inv1 = (sc1 > 1e-8f) ? (1.0f / sc1) : 0.0f;
    if (threadIdx.x == 0) { SX[r0] = sc0; if (r1 < R) SX[r1] = sc1; }
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float q0 = fmaxf(-1.0f, fminf(1.0f, rintf(X[(size_t)r0 * K + k] * inv0)));
        float q1 = (r1 < R) ? fmaxf(-1.0f, fminf(1.0f, rintf(X[(size_t)r1 * K + k] * inv1))) : 0.0f;
        Xp[(size_t)r2 * K + k] = __float2half_rn(fmaf(weight_hi, q0, q1));
    }
}

// High-entropy realistic ML tensor generator (Gaussian + 5% heavy-tail outliers, never zeros!)
inline void fill_realistic_ml_tensor(std::vector<float> &v, uint64_t seed, bool exact_int_mode = false,
                                     bool ternary_exact_mode = false) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        if (ternary_exact_mode) {
            int t = static_cast<int>(rng() % 3ULL) - 1;
            v[i] = static_cast<float>(t);
        } else if (exact_int_mode) {
            // Exact integer FP16-representable values in [-3, 3]
            int t = static_cast<int>(rng() % 7ULL) - 3;
            v[i] = static_cast<float>(t);
        } else {
            float x = nd(rng);
            if (ud(rng) < 0.05f) x *= 3.5f; // realistic LLM outlier channels
            v[i] = x;
        }
    }
}

} // namespace tier1_detail

class Tier1Evaluator {
public:
    ArchProfile    arch;
    cublasHandle_t cublas = nullptr;
    L2CacheFlusher flusher;
    bool           ready = false;

    bool init(const ArchProfile &p) {
        arch = p;
        if (cudaSetDevice(arch.device_id) != cudaSuccess) return false;
        cuInit(0);
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return false;
        cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);
        if (!flusher.init(arch)) return false;
        ready = true;
        return true;
    }

    ~Tier1Evaluator() {
        if (cublas) cublasDestroy(cublas);
    }

    // Launch a compiled CuBean kernel with canonical ABI
    bool launch_compiled(
        const CompiledKernel &ck,
        const CuBeanGenome &g,
        const void *d_Ap, const void *d_Bp,
        const float *d_SA, const float *d_SB,
        float *d_Out,
        int M, int N, int K,
        float beta,
        int smem_bytes
    ) const {
        int BM, BN, BK, WM, WN, wm, wn, thr;
        g.derived_dims(arch, BM, BN, BK, WM, WN, wm, wn, thr);
        int M_p = (M + g.pack_factor_m() - 1) / g.pack_factor_m();
        int N_p = (N + g.pack_factor_n() - 1) / g.pack_factor_n();
        unsigned int gx = static_cast<unsigned int>((N_p + BN - 1) / BN);
        unsigned int gy = static_cast<unsigned int>((M_p + BM - 1) / BM);

        void *args[] = {
            const_cast<void **>(&d_Ap),
            const_cast<void **>(&d_Bp),
            const_cast<float **>(&d_SA),
            const_cast<float **>(&d_SB),
            &d_Out,
            &M, &N, &K, &beta
        };
        CUresult cr = cuLaunchKernel(
            ck.func,
            gx, gy, 1,
            static_cast<unsigned int>(thr), 1, 1,
            static_cast<unsigned int>(smem_bytes),
            nullptr,
            args, nullptr
        );
        return (cr == CUDA_SUCCESS);
    }

    // Verify a compiled kernel on a single (M, N, K) shape against unquantized FP32 truth
    AccuracyReport verify_on_shape(
        const CompiledKernel &ck,
        const CuBeanGenome &g,
        const VerifyContract &contract,
        int M, int N, int K,
        uint64_t seed,
        int smem_bytes,
        bool exact_int_inputs = false
    ) {
        std::vector<float> hA((size_t)M * K), hB((size_t)N * K);
        bool tern_exact = exact_int_inputs && (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15));
        tier1_detail::fill_realistic_ml_tensor(hA, seed, exact_int_inputs, tern_exact);
        tier1_detail::fill_realistic_ml_tensor(hB, seed + 1337ULL, exact_int_inputs, tern_exact);

        float *dA = nullptr, *dB = nullptr, *dRef = nullptr;
        cudaMalloc(&dA, (size_t)M * K * sizeof(float));
        cudaMalloc(&dB, (size_t)N * K * sizeof(float));
        cudaMalloc(&dRef, (size_t)M * N * sizeof(float));
        cudaMemcpy(dA, hA.data(), (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice);

        // If PackMode::NONE and EXACT mode, reference is FP16-rounded inputs multiplied in FP32
        // (matching IEEE FP16 TC exact semantics); for packed modes, reference is UNQUANTIZED FP32!
        int M_p = (M + g.pack_factor_m() - 1) / g.pack_factor_m();
        int N_p = (N + g.pack_factor_n() - 1) / g.pack_factor_n();
        __half *dAp = nullptr, *dBp = nullptr;
        float  *dSA = nullptr, *dSB = nullptr;
        cudaMalloc(&dAp, (size_t)M_p * K * sizeof(__half));
        cudaMalloc(&dBp, (size_t)N_p * K * sizeof(__half));

        float beta = g.beta_value();
        if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::NONE)) {
            size_t nA = (size_t)M * K, nB = (size_t)N * K;
            tier1_detail::fp32_to_fp16_kernel<<<(nA + 255) / 256, 256>>>(dA, dAp, nA);
            tier1_detail::fp32_to_fp16_kernel<<<(nB + 255) / 256, 256>>>(dB, dBp, nB);
            tier1_detail::run_cublas_fp32_ref(cublas, dA, dB, dRef, M, N, K);
        } else if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::PACK_A_2X_FP4)) {
            cudaMalloc(&dSA, (size_t)M * sizeof(float));
            cudaMalloc(&dSB, (size_t)N * sizeof(float));
            if (exact_int_inputs) {
                // Exact integer packing test: scales = 1.0, inputs already in [-3, 3]
                std::vector<float> onesM(M, 1.0f), onesN(N, 1.0f);
                cudaMemcpy(dSA, onesM.data(), M * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(dSB, onesN.data(), N * sizeof(float), cudaMemcpyHostToDevice);
                std::vector<__half> hAp((size_t)M_p * K), hBp((size_t)N * K);
                for (int m2 = 0; m2 < M_p; ++m2) {
                    int r0 = 2 * m2, r1 = r0 + 1;
                    for (int k = 0; k < K; ++k) {
                        float a0 = hA[(size_t)r0 * K + k];
                        float a1 = (r1 < M) ? hA[(size_t)r1 * K + k] : 0.0f;
                        hAp[(size_t)m2 * K + k] = __float2half_rn(beta * a0 + a1);
                    }
                }
                for (size_t i = 0; i < (size_t)N * K; ++i) hBp[i] = __float2half_rn(hB[i]);
                cudaMemcpy(dAp, hAp.data(), hAp.size() * sizeof(__half), cudaMemcpyHostToDevice);
                cudaMemcpy(dBp, hBp.data(), hBp.size() * sizeof(__half), cudaMemcpyHostToDevice);
            } else {
                tier1_detail::pack2x_fp4_A_kernel<<<M_p, 256>>>(
                    dA, dAp, dSA, M, K, beta, g.clip_mult_value(), g.pre.hdr.grid_mode);
                tier1_detail::quant_fp4_B_kernel<<<N, 256>>>(
                    dB, dBp, dSB, N, K, g.clip_mult_value(), g.pre.hdr.grid_mode);
            }
            tier1_detail::run_cublas_fp32_ref(cublas, dA, dB, dRef, M, N, K);
        } else if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15)) {
            cudaMalloc(&dSA, (size_t)M * sizeof(float));
            cudaMalloc(&dSB, (size_t)N * sizeof(float));
            if (exact_int_inputs) {
                std::vector<float> onesM(M, 1.0f), onesN(N, 1.0f);
                cudaMemcpy(dSA, onesM.data(), M * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(dSB, onesN.data(), N * sizeof(float), cudaMemcpyHostToDevice);
                std::vector<__half> hAp((size_t)M_p * K), hBp((size_t)N_p * K);
                for (int m2 = 0; m2 < M_p; ++m2) {
                    int r0 = 2 * m2, r1 = r0 + 1;
                    for (int k = 0; k < K; ++k) {
                        float a0 = hA[(size_t)r0 * K + k];
                        float a1 = (r1 < M) ? hA[(size_t)r1 * K + k] : 0.0f;
                        hAp[(size_t)m2 * K + k] = __float2half_rn(beta * a0 + a1);
                    }
                }
                for (int n2 = 0; n2 < N_p; ++n2) {
                    int r0 = 2 * n2, r1 = r0 + 1;
                    for (int k = 0; k < K; ++k) {
                        float b0 = hB[(size_t)r0 * K + k];
                        float b1 = (r1 < N) ? hB[(size_t)r1 * K + k] : 0.0f;
                        hBp[(size_t)n2 * K + k] = __float2half_rn(beta * beta * b0 + b1);
                    }
                }
                cudaMemcpy(dAp, hAp.data(), hAp.size() * sizeof(__half), cudaMemcpyHostToDevice);
                cudaMemcpy(dBp, hBp.data(), hBp.size() * sizeof(__half), cudaMemcpyHostToDevice);
            } else {
                tier1_detail::pack2x_ternary_kernel<<<M_p, 256>>>(dA, dAp, dSA, M, K, beta);
                tier1_detail::pack2x_ternary_kernel<<<N_p, 256>>>(dB, dBp, dSB, N, K, beta * beta);
            }
            // Ground truth is ALWAYS unquantized FP32 (anti-loophole!)
            tier1_detail::run_cublas_fp32_ref(cublas, dA, dB, dRef, M, N, K);
        }
        cudaDeviceSynchronize();

        GuardedOutputBuffer out_buf;
        out_buf.alloc((size_t)M * N);
        prepare_poison_and_canaries(out_buf);
        cudaDeviceSynchronize();

        bool ok = launch_compiled(ck, g, dAp, dBp, dSA, dSB, out_buf.d_out, M, N, K, beta, smem_bytes);
        cudaError_t ce = cudaDeviceSynchronize();
        cudaError_t le = cudaGetLastError();

        AccuracyReport rep{};
        if (!ok || ce != cudaSuccess || le != cudaSuccess) {
            rep.passed = false;
            rep.fail_reason = "KERNEL_LAUNCH_OR_RUNTIME_ERROR";
        } else {
            rep = audit_output_full(out_buf, dRef, contract);
        }

        if (dSA) cudaFree(dSA);
        if (dSB) cudaFree(dSB);
        cudaFree(dAp); cudaFree(dBp);
        cudaFree(dA);  cudaFree(dB);  cudaFree(dRef);
        return rep;
    }

    // Complete Tier-1 evaluation (Static -> Compile -> ptxas -> Verify -> L2-Flushed A/B Benchmark)
    Tier1EvalReport evaluate_genome(
        const CuBeanGenome &g,
        const ArchBackend &backend,
        const TaskSpec &task,
        const std::string &name,
        bool run_benchmark = true,
        bool exact_int_verify = false
    ) {
        Tier1EvalReport rep{};

        // 1. Static CTA-tile / swizzle / race / resource check
        rep.static_res = static_verify_genome(g, arch, backend, task);
        if (!rep.static_res.ok) {
            rep.fail_stage  = "STATIC_VERIFY";
            rep.fail_reason = rep.static_res.message;
            return rep;
        }
        rep.smem_bytes = rep.static_res.res.smem_bytes;

        // 2. Lower & compile via NVRTC + Driver API
        std::string src = backend.emit_gemm_kernel(g, arch, name);
        bool needs_hdr = (arch.atoms[g.tile.atom_idx].is_ptx_native == 0);
        CompiledKernel ck = compile_kernel_nvrtc(src, name, arch, rep.smem_bytes, needs_hdr);
        rep.compile_ms = ck.nvrtc_ms + ck.ptxas_ms;
        if (!ck.ok) {
            rep.fail_stage  = "NVRTC_COMPILE";
            rep.fail_reason = ck.build_log;
            return rep;
        }
        rep.num_regs    = ck.num_regs;
        rep.spill_bytes = std::max({ck.spill_stores, ck.spill_loads, ck.local_bytes});

        // 3. Hard ptxas register spill gate
        if (rep.spill_bytes > task.contract.max_spill_bytes) {
            rep.fail_stage  = "PTXAS_SPILL_GATE";
            rep.fail_reason = "spill_bytes=" + std::to_string(rep.spill_bytes) +
                              " > max=" + std::to_string(task.contract.max_spill_bytes);
            ck.release();
            return rep;
        }

        // 4a. Verification on aligned verification shape
        int vM = std::min(task.primary.M, 256);
        int vN = std::min(task.primary.N, 256);
        int vK = std::min(task.primary.K, 256);
        rep.acc_primary = verify_on_shape(ck, g, task.contract, vM, vN, vK, 42ULL, rep.smem_bytes, exact_int_verify);
        if (!rep.acc_primary.passed) {
            rep.fail_stage  = "VERIFY_ALIGNED";
            rep.fail_reason = rep.acc_primary.fail_reason;
            ck.release();
            return rep;
        }

        // 4b. Verification on non-divisible holdout shape (prevents shape overfitting & border skips!)
        GemmShape nd = task.holdout[3]; // default {137, 263, 192}
        rep.acc_nondiv = verify_on_shape(ck, g, task.contract, nd.M, nd.N, nd.K, 9999ULL, rep.smem_bytes, exact_int_verify);
        if (!rep.acc_nondiv.passed) {
            rep.fail_stage  = "VERIFY_NONDIV";
            rep.fail_reason = rep.acc_nondiv.fail_reason;
            ck.release();
            return rep;
        }

        // 5. L2-Flushed Paired A/B/A/B Benchmarking on primary workload shape
        if (run_benchmark) {
            int M = task.primary.M, N = task.primary.N, K = task.primary.K;
            int M_p = (M + g.pack_factor_m() - 1) / g.pack_factor_m();
            int N_p = (N + g.pack_factor_n() - 1) / g.pack_factor_n();

            // Allocate high-entropy realistic tensors
            float *dA_f32 = nullptr, *dB_f32 = nullptr, *dC_ref = nullptr;
            __half *dA_f16 = nullptr, *dB_f16 = nullptr, *dAp = nullptr, *dBp = nullptr;
            float *dSA = nullptr, *dSB = nullptr;
            GuardedOutputBuffer out_cand;
            out_cand.alloc((size_t)M * N);

            cudaMalloc(&dA_f32, (size_t)M * K * sizeof(float));
            cudaMalloc(&dB_f32, (size_t)N * K * sizeof(float));
            cudaMalloc(&dA_f16, (size_t)M * K * sizeof(__half));
            cudaMalloc(&dB_f16, (size_t)N * K * sizeof(__half));
            cudaMalloc(&dAp, (size_t)M_p * K * sizeof(__half));
            cudaMalloc(&dBp, (size_t)N_p * K * sizeof(__half));
            cudaMalloc(&dC_ref, (size_t)M * N * sizeof(float));

            // Fill with realistic non-zero high-entropy data (on host for subset, tile across GPU)
            std::vector<float> seed_blk(1 << 18);
            tier1_detail::fill_realistic_ml_tensor(seed_blk, 20261218ULL, false, false);
            for (size_t off = 0; off < (size_t)M * K; off += seed_blk.size()) {
                size_t chunk = std::min<size_t>(seed_blk.size(), (size_t)M * K - off);
                cudaMemcpy(dA_f32 + off, seed_blk.data(), chunk * sizeof(float), cudaMemcpyHostToDevice);
            }
            for (size_t off = 0; off < (size_t)N * K; off += seed_blk.size()) {
                size_t chunk = std::min<size_t>(seed_blk.size(), (size_t)N * K - off);
                cudaMemcpy(dB_f32 + off, seed_blk.data(), chunk * sizeof(float), cudaMemcpyHostToDevice);
            }
            size_t nA = (size_t)M * K, nB = (size_t)N * K;
            tier1_detail::fp32_to_fp16_kernel<<<(nA + 255) / 256, 256>>>(dA_f32, dA_f16, nA);
            tier1_detail::fp32_to_fp16_kernel<<<(nB + 255) / 256, 256>>>(dB_f32, dB_f16, nB);

            float beta = g.beta_value();
            if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::NONE)) {
                cudaMemcpy(dAp, dA_f16, nA * sizeof(__half), cudaMemcpyDeviceToDevice);
                cudaMemcpy(dBp, dB_f16, nB * sizeof(__half), cudaMemcpyDeviceToDevice);
            } else if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::PACK_A_2X_FP4)) {
                cudaMalloc(&dSA, (size_t)M * sizeof(float));
                cudaMalloc(&dSB, (size_t)N * sizeof(float));
                tier1_detail::pack2x_fp4_A_kernel<<<M_p, 256>>>(
                    dA_f32, dAp, dSA, M, K, beta, g.clip_mult_value(), g.pre.hdr.grid_mode);
                tier1_detail::quant_fp4_B_kernel<<<N, 256>>>(
                    dB_f32, dBp, dSB, N, K, g.clip_mult_value(), g.pre.hdr.grid_mode);
            } else {
                cudaMalloc(&dSA, (size_t)M * sizeof(float));
                cudaMalloc(&dSB, (size_t)N * sizeof(float));
                tier1_detail::pack2x_ternary_kernel<<<M_p, 256>>>(dA_f32, dAp, dSA, M, K, beta);
                tier1_detail::pack2x_ternary_kernel<<<N_p, 256>>>(dB_f32, dBp, dSB, N, K, beta * beta);
            }
            cudaDeviceSynchronize();

            double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
            auto run_cand = [&]() -> bool {
                // Respect end-to-end TimingRegime!
                if (task.regime == TimingRegime::TRAINING_E2E) {
                    if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::PACK_A_2X_FP4)) {
                        tier1_detail::pack2x_fp4_A_kernel<<<M_p, 256>>>(
                            dA_f32, dAp, dSA, M, K, beta, g.clip_mult_value(), g.pre.hdr.grid_mode);
                        tier1_detail::quant_fp4_B_kernel<<<N, 256>>>(
                            dB_f32, dBp, dSB, N, K, g.clip_mult_value(), g.pre.hdr.grid_mode);
                    } else if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15)) {
                        tier1_detail::pack2x_ternary_kernel<<<M_p, 256>>>(dA_f32, dAp, dSA, M, K, beta);
                        tier1_detail::pack2x_ternary_kernel<<<N_p, 256>>>(dB_f32, dBp, dSB, N, K, beta * beta);
                    }
                } else if (task.regime == TimingRegime::INFERENCE_E2E) {
                    if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::PACK_A_2X_FP4)) {
                        tier1_detail::pack2x_fp4_A_kernel<<<M_p, 256>>>(
                            dA_f32, dAp, dSA, M, K, beta, g.clip_mult_value(), g.pre.hdr.grid_mode);
                    } else if (g.pre.hdr.pack_mode == static_cast<uint8_t>(PackMode::BILAT_2X2_T15)) {
                        tier1_detail::pack2x_ternary_kernel<<<M_p, 256>>>(dA_f32, dAp, dSA, M, K, beta);
                    }
                }
                return launch_compiled(ck, g, dAp, dBp, dSA, dSB, out_cand.d_out, M, N, K, beta, rep.smem_bytes);
            };
            auto run_ref = [&]() -> bool {
                return tier1_detail::run_cublas_fp16_tc(cublas, dA_f16, dB_f16, dC_ref, M, N, K);
            };

            rep.timing = benchmark_paired_ab(run_cand, run_ref, flusher, flops, 3, 11);

            if (dSA) cudaFree(dSA);
            if (dSB) cudaFree(dSB);
            cudaFree(dA_f32); cudaFree(dB_f32);
            cudaFree(dA_f16); cudaFree(dB_f16);
            cudaFree(dAp);    cudaFree(dBp);
            cudaFree(dC_ref);

            if (!rep.timing.ok) {
                rep.fail_stage  = "BENCHMARK";
                rep.fail_reason = rep.timing.err;
                ck.release();
                return rep;
            }
        }

        ck.release();
        rep.passed_all = true;
        return rep;
    }
};

} // namespace cubean
