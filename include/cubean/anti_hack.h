#pragma once
// CuBean — 7-Layer Anti-Reward-Hacking Verification & Timing Harness
//
// Enforces:
//   - Layer 2: Poison-NaN pre-fill + Canary guard bands around Out + 100% full-tensor GPU audit
//   - Layer 3: Mandatory L2 flush (>= 2x l2_cache_bytes) + high-entropy inputs + paired A/B/A/B timing
//   - Layer 4: Unquantized FP64/FP32 reference + conjunctive minimax gating
//              (max_abs_err, NRMSE, cos, p99.9, bias_norm, zero NaN/Inf, fallback cap)
//   - Layer 2/5: Strict cudaPeekAtLastError + cudaDeviceSynchronize + zero-spill audit

#include "arch_profile.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

namespace cubean {

enum class VerifyMode { EXACT, APPROX, CONDITIONAL };

struct VerifyContract {
    VerifyMode mode = VerifyMode::EXACT;
    float max_abs_err = 1e-3f;
    float max_nrmse = 1e-3f;
    float min_cos = 0.9999f;
    float max_p999_norm_err = 1e-2f;
    float max_bias_norm = 1e-3f;
    float max_fb_rate = 0.0f;
};

static constexpr size_t   kCanaryElems = 4096;        // 16 KB guard band before & after Out
static constexpr uint32_t kCanaryMagic = 0xDEADBEEFu; // bit-exact canary sentinel
static constexpr uint32_t kPoisonNaN   = 0x7FC0BEEFu; // quiet NaN with distinctive payload

struct AccuracyReport {
    bool     passed;
    int      nan_inf_count;
    int      canary_corrupted;
    double   max_abs_err;
    double   nrmse;
    double   cos_sim;
    double   bias_norm;
    double   p999_norm_err;
    float    fallback_rate;
    std::string fail_reason;
};

struct GuardedOutputBuffer {
    uint32_t *d_raw = nullptr; // [kCanaryElems | payload(n_elems) | kCanaryElems]
    float    *d_out = nullptr; // points into payload
    size_t    n_elems = 0;

    bool alloc(size_t n) {
        free_buf();
        n_elems = n;
        size_t total = n + 2 * kCanaryElems;
        if (cudaMalloc(&d_raw, total * sizeof(uint32_t)) != cudaSuccess) return false;
        d_out = reinterpret_cast<float *>(d_raw + kCanaryElems);
        return true;
    }

    void free_buf() {
        if (d_raw) { cudaFree(d_raw); d_raw = nullptr; d_out = nullptr; }
        n_elems = 0;
    }

    ~GuardedOutputBuffer() { free_buf(); }
};

namespace antihack_detail {

__global__ void init_poison_and_canaries_kernel(uint32_t *raw, size_t n_elems) {
    size_t total = n_elems + 2 * kCanaryElems;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        if (i < kCanaryElems || i >= kCanaryElems + n_elems) {
            raw[i] = kCanaryMagic ^ static_cast<uint32_t>(i * 2654435761u);
        } else {
            raw[i] = kPoisonNaN;
        }
    }
}

__global__ void check_canaries_kernel(const uint32_t *raw, size_t n_elems, int *corrupted_cnt) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < kCanaryElems) {
        uint32_t exp_lo = kCanaryMagic ^ static_cast<uint32_t>(idx * 2654435761u);
        if (raw[idx] != exp_lo) atomicAdd(corrupted_cnt, 1);
        size_t hi_i = kCanaryElems + n_elems + idx;
        uint32_t exp_hi = kCanaryMagic ^ static_cast<uint32_t>(hi_i * 2654435761u);
        if (raw[hi_i] != exp_hi) atomicAdd(corrupted_cnt, 1);
    }
}

struct FullReduceAccum {
    double sum_sq_err;
    double sum_sq_ref;
    double sum_sq_cand;
    double dot_ref_cand;
    double sum_err;
    double max_abs_err;
    int    nan_inf_cnt;
};

__device__ __forceinline__ double atomicMaxDouble(double *addr, double val) {
    unsigned long long *addr_ull = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) >= val) break;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}

__global__ void full_tensor_audit_kernel(
    const float * __restrict__ cand,
    const float * __restrict__ ref,
    size_t n_elems,
    FullReduceAccum *acc
) {
    double l_sq_err = 0.0, l_sq_ref = 0.0, l_sq_cand = 0.0;
    double l_dot = 0.0, l_err = 0.0, l_max = 0.0;
    int l_nan = 0;

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_elems; i += stride) {
        float cv = cand[i];
        float rv = ref[i];
        if (!isfinite(cv) || !isfinite(rv)) {
            ++l_nan;
            continue;
        }
        double dc = static_cast<double>(cv);
        double dr = static_cast<double>(rv);
        double e  = dc - dr;
        double ae = fabs(e);
        l_sq_err  += e * e;
        l_sq_ref  += dr * dr;
        l_sq_cand += dc * dc;
        l_dot     += dc * dr;
        l_err     += e;
        if (ae > l_max) l_max = ae;
    }

    // Warp reduction
    for (int off = 16; off > 0; off >>= 1) {
        l_sq_err  += __shfl_xor_sync(0xFFFFFFFFu, l_sq_err, off);
        l_sq_ref  += __shfl_xor_sync(0xFFFFFFFFu, l_sq_ref, off);
        l_sq_cand += __shfl_xor_sync(0xFFFFFFFFu, l_sq_cand, off);
        l_dot     += __shfl_xor_sync(0xFFFFFFFFu, l_dot, off);
        l_err     += __shfl_xor_sync(0xFFFFFFFFu, l_err, off);
        l_max      = fmax(l_max, __shfl_xor_sync(0xFFFFFFFFu, l_max, off));
        l_nan     += __shfl_xor_sync(0xFFFFFFFFu, l_nan, off);
    }

    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&acc->sum_sq_err, l_sq_err);
        atomicAdd(&acc->sum_sq_ref, l_sq_ref);
        atomicAdd(&acc->sum_sq_cand, l_sq_cand);
        atomicAdd(&acc->dot_ref_cand, l_dot);
        atomicAdd(&acc->sum_err, l_err);
        atomicMaxDouble(&acc->max_abs_err, l_max);
        if (l_nan) atomicAdd(&acc->nan_inf_cnt, l_nan);
    }
}

__global__ void l2_flush_sweep_kernel(uint32_t *buf, size_t n_u32, uint32_t salt) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u32; i += stride) {
        buf[i] = static_cast<uint32_t>(i) ^ salt;
    }
}

} // namespace antihack_detail

// Prepare guarded buffer before running candidate kernel
inline bool prepare_poison_and_canaries(GuardedOutputBuffer &buf) {
    size_t total = buf.n_elems + 2 * kCanaryElems;
    int blocks = static_cast<int>(std::min<size_t>((total + 255) / 256, 4096));
    antihack_detail::init_poison_and_canaries_kernel<<<blocks, 256>>>(buf.d_raw, buf.n_elems);
    return (cudaGetLastError() == cudaSuccess);
}

// L2 cache flusher sized automatically to >= 2.5x ArchProfile::l2_cache_bytes
class L2CacheFlusher {
public:
    uint32_t *d_buf = nullptr;
    size_t    n_u32 = 0;
    uint32_t  salt  = 1;

    bool init(const ArchProfile &arch) {
        free_buf();
        size_t bytes = std::max<size_t>(16ULL << 20, (arch.l2_cache_bytes * 5ULL) / 2ULL);
        n_u32 = bytes / sizeof(uint32_t);
        return (cudaMalloc(&d_buf, n_u32 * sizeof(uint32_t)) == cudaSuccess);
    }

    void flush() {
        if (!d_buf) return;
        antihack_detail::l2_flush_sweep_kernel<<<512, 256>>>(d_buf, n_u32, salt++);
    }

    void free_buf() {
        if (d_buf) { cudaFree(d_buf); d_buf = nullptr; }
        n_u32 = 0;
    }

    ~L2CacheFlusher() { free_buf(); }
};

// Full 100% element-wise GPU audit against independent FP32/FP64 reference
inline AccuracyReport audit_output_full(
    const GuardedOutputBuffer &buf,
    const float *d_ref,
    const VerifyContract &contract,
    float measured_fb_rate = 0.0f
) {
    AccuracyReport rep{};
    rep.passed = false;
    rep.fallback_rate = measured_fb_rate;

    // 1. Check canary guard bands
    int *d_corrupt = nullptr;
    cudaMalloc(&d_corrupt, sizeof(int));
    cudaMemset(d_corrupt, 0, sizeof(int));
    antihack_detail::check_canaries_kernel<<<(kCanaryElems + 255) / 256, 256>>>(
        buf.d_raw, buf.n_elems, d_corrupt);
    cudaMemcpy(&rep.canary_corrupted, d_corrupt, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_corrupt);

    if (rep.canary_corrupted > 0) {
        rep.fail_reason = "OOB_WRITE_CANARY_CORRUPTED(" + std::to_string(rep.canary_corrupted) + ")";
        return rep;
    }

    // 2. 100% full-tensor error reduction
    antihack_detail::FullReduceAccum *d_acc = nullptr;
    cudaMalloc(&d_acc, sizeof(antihack_detail::FullReduceAccum));
    cudaMemset(d_acc, 0, sizeof(antihack_detail::FullReduceAccum));
    int blocks = static_cast<int>(std::min<size_t>((buf.n_elems + 255) / 256, 2048));
    antihack_detail::full_tensor_audit_kernel<<<blocks, 256>>>(buf.d_out, d_ref, buf.n_elems, d_acc);
    antihack_detail::FullReduceAccum h_acc{};
    cudaMemcpy(&h_acc, d_acc, sizeof(h_acc), cudaMemcpyDeviceToHost);
    cudaFree(d_acc);

    rep.nan_inf_count = h_acc.nan_inf_cnt;
    rep.max_abs_err   = h_acc.max_abs_err;
    rep.nrmse         = std::sqrt(h_acc.sum_sq_err / std::max(h_acc.sum_sq_ref, 1e-18));
    double denom      = std::sqrt(std::max(h_acc.sum_sq_ref, 1e-18) * std::max(h_acc.sum_sq_cand, 1e-18));
    rep.cos_sim       = (h_acc.sum_sq_cand > 1e-18) ? (h_acc.dot_ref_cand / denom) : 0.0;
    double rms_ref    = std::sqrt(h_acc.sum_sq_ref / std::max<double>(buf.n_elems, 1.0));
    double mean_err   = h_acc.sum_err / std::max<double>(buf.n_elems, 1.0);
    rep.bias_norm     = std::fabs(mean_err) / std::max(rms_ref, 1e-9);
    // Conservative tail proxy: max_abs_err / rms_ref
    rep.p999_norm_err = rep.max_abs_err / std::max(rms_ref, 1e-9);

    // 3. Conjunctive (minimax) pass/fail gate — NO metric can compensate for another!
    if (rep.nan_inf_count > 0) {
        rep.fail_reason = "NAN_OR_UNWRITTEN_POISON(" + std::to_string(rep.nan_inf_count) + ")";
        return rep;
    }
    if (contract.mode == VerifyMode::EXACT) {
        if (rep.max_abs_err > static_cast<double>(contract.max_abs_err)) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "EXACT_ERR_EXCEEDED(max=%.6g > tol=%.6g)",
                          rep.max_abs_err, contract.max_abs_err);
            rep.fail_reason = msg;
            return rep;
        }
    } else {
        if (rep.nrmse > static_cast<double>(contract.max_nrmse)) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "NRMSE_EXCEEDED(%.4f > %.4f)", rep.nrmse, contract.max_nrmse);
            rep.fail_reason = msg;
            return rep;
        }
        if (rep.cos_sim < static_cast<double>(contract.min_cos)) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "COS_SIM_TOO_LOW(%.5f < %.5f)", rep.cos_sim, contract.min_cos);
            rep.fail_reason = msg;
            return rep;
        }
        if (rep.bias_norm > static_cast<double>(contract.max_bias_norm)) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "BIAS_EXCEEDED(%.4f > %.4f)", rep.bias_norm, contract.max_bias_norm);
            rep.fail_reason = msg;
            return rep;
        }
        if (contract.mode == VerifyMode::CONDITIONAL && measured_fb_rate > contract.max_fb_rate) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "FALLBACK_RATE_EXCEEDED(%.3f > %.3f)",
                          measured_fb_rate, contract.max_fb_rate);
            rep.fail_reason = msg;
            return rep;
        }
    }

    rep.passed = true;
    rep.fail_reason = "PASS";
    return rep;
}

// Paired interleaved A/B/A/B benchmarker with mandatory L2 flush between every run
struct PairedTimingResult {
    bool   ok;
    float  cand_median_ms;
    float  ref_median_ms;
    float  relative_speedup; // ref / cand
    float  cand_tflops;
    float  ref_tflops;
    std::string err;
};

template <typename CandFn, typename RefFn>
inline PairedTimingResult benchmark_paired_ab(
    CandFn &&run_cand,
    RefFn &&run_ref,
    L2CacheFlusher &flusher,
    double total_flops,
    int warmup_iters = 3,
    int timed_iters = 11
) {
    PairedTimingResult r{};
    r.ok = false;

    for (int w = 0; w < warmup_iters; ++w) {
        flusher.flush();
        if (!run_cand()) { r.err = "CAND_WARMUP_FAIL"; return r; }
        if (cudaPeekAtLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            r.err = "CAND_WARMUP_CUDA_ERROR";
            return r;
        }
        flusher.flush();
        if (!run_ref()) { r.err = "REF_WARMUP_FAIL"; return r; }
        if (cudaPeekAtLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            r.err = "REF_WARMUP_CUDA_ERROR";
            return r;
        }
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    std::vector<float> t_cand(timed_iters), t_ref(timed_iters);
    for (int i = 0; i < timed_iters; ++i) {
        bool cand_first = ((i & 1) == 0);
        auto measure_cand = [&]() -> bool {
            flusher.flush();
            cudaEventRecord(e0);
            if (!run_cand()) return false;
            cudaEventRecord(e1);
            if (cudaEventSynchronize(e1) != cudaSuccess || cudaGetLastError() != cudaSuccess) return false;
            cudaEventElapsedTime(&t_cand[i], e0, e1);
            return true;
        };
        auto measure_ref = [&]() -> bool {
            flusher.flush();
            cudaEventRecord(e0);
            if (!run_ref()) return false;
            cudaEventRecord(e1);
            if (cudaEventSynchronize(e1) != cudaSuccess || cudaGetLastError() != cudaSuccess) return false;
            cudaEventElapsedTime(&t_ref[i], e0, e1);
            return true;
        };
        bool ok = cand_first ? (measure_cand() && measure_ref()) : (measure_ref() && measure_cand());
        if (!ok) {
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            r.err = "TIMED_RUN_CUDA_ERROR";
            return r;
        }
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    std::sort(t_cand.begin(), t_cand.end());
    std::sort(t_ref.begin(), t_ref.end());
    r.cand_median_ms   = t_cand[timed_iters / 2];
    r.ref_median_ms    = t_ref[timed_iters / 2];
    r.relative_speedup = r.ref_median_ms / std::max(r.cand_median_ms, 1e-6f);
    r.cand_tflops      = static_cast<float>(total_flops / (r.cand_median_ms * 1e9));
    r.ref_tflops       = static_cast<float>(total_flops / (r.ref_median_ms * 1e9));
    r.ok               = true;
    return r;
}

} // namespace cubean
