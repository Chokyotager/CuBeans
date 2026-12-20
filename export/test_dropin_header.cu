// Standalone Drop-In Test for `export/cubean_flex_attention.cuh`
// Compiles with ZERO CuBean headers or libraries:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=native --ptxas-options=-v export/test_dropin_header.cu -o build/test_dropin_header

#include "cubean_flex_attention.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace cubean_flex;

struct QuadDecayScoreMod {
    __device__ __forceinline__ float operator()(float s, int, int, int q, int kv) const {
        float dist = (float)(q - kv);
        return 30.0f * tanhf((s - 0.0005f * dist * dist) / 30.0f);
    }
};

struct CausalMaskMod {
    __device__ __forceinline__ bool operator()(int, int, int q, int kv) const {
        return kv <= q;
    }
};

static double host_alibi_slope(int hq, int Hq) {
    int p2 = 1;
    while ((p2 << 1) <= Hq) p2 <<= 1;
    if (hq < p2) return std::exp2(-8.0 * (double)(hq + 1) / (double)p2);
    return std::exp2(-4.0 * (double)(2 * (hq - p2) + 1) / (double)p2);
}

static uint16_t pack16(float x, bool is_bf16) {
    if (is_bf16) { __nv_bfloat16 b = __float2bfloat16_rn(x); return *reinterpret_cast<uint16_t *>(&b); }
    __half h = __float2half_rn(x); return *reinterpret_cast<uint16_t *>(&h);
}

static float unpack16(uint16_t u, bool is_bf16) {
    if (is_bf16) return __bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(&u));
    return __half2float(*reinterpret_cast<const __half *>(&u));
}

static bool test_case(
    const char *label, CubeanFlexMode mode, CubeanFlexDtype dtype,
    int B, int Hq, int Hkv, int Nq, int Nkv, int D, int window, int sinks, float softcap,
    bool custom = false
) {
    bool is_bf16 = (dtype == CUBEAN_FLEX_BF16);
    int BHq = B * Hq, BHkv = B * Hkv, gqa = Hq / Hkv;
    size_t q_sz = (size_t)BHq * Nq * D, kv_sz = (size_t)BHkv * Nkv * D;

    std::mt19937_64 rng(20261220ULL + (uint64_t)mode * 131 + (uint64_t)D + (uint64_t)Nq);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> hQ16(q_sz), hK16(kv_sz), hV16(kv_sz), hO16(q_sz, 0x7FC1u);
    std::vector<float> hQ(q_sz), hK(kv_sz), hV(kv_sz);
    for (size_t i = 0; i < q_sz;  ++i) { hQ16[i] = pack16(nd(rng), is_bf16); hQ[i] = unpack16(hQ16[i], is_bf16); }
    for (size_t i = 0; i < kv_sz; ++i) {
        hK16[i] = pack16(nd(rng), is_bf16); hK[i] = unpack16(hK16[i], is_bf16);
        hV16[i] = pack16(nd(rng), is_bf16); hV[i] = unpack16(hV16[i], is_bf16);
    }

    uint16_t *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, q_sz * 2); cudaMalloc(&dK, kv_sz * 2); cudaMalloc(&dV, kv_sz * 2); cudaMalloc(&dO, q_sz * 2);
    cudaMemcpy(dQ, hQ16.data(), q_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, hK16.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV16.data(), kv_sz * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dO, hO16.data(), q_sz * 2, cudaMemcpyHostToDevice);

    cudaError_t err;
    if (custom) {
        err = cubean_flex_attention_custom<0, 128, 1>(dQ, dK, dV, dO, B, Hq, Hkv, Nq, Nkv, QuadDecayScoreMod{}, CausalMaskMod{});
    } else {
        err = cubean_flex_attention(dQ, dK, dV, dO, B, Hq, Hkv, Nq, Nkv, D, dtype, mode, 0.0f, window, sinks, softcap);
    }
    cudaError_t se = cudaDeviceSynchronize();
    cudaMemcpy(hO16.data(), dO, q_sz * 2, cudaMemcpyDeviceToHost);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    if (err != cudaSuccess || se != cudaSuccess) {
        printf("[FAIL] %-28s CUDA err=%s / %s\n", label, cudaGetErrorString(err), cudaGetErrorString(se));
        return false;
    }

    // Independent host FP64 reference across ALL outputs
    double scale = 1.0 / std::sqrt((double)D);
    double max_err = 0.0;
    for (int bh_q = 0; bh_q < BHq; ++bh_q) {
        int hq = bh_q % Hq, bh_kv = bh_q / gqa;
        double slope = (mode == CUBEAN_FLEX_ALIBI_CAUSAL) ? host_alibi_slope(hq, Hq) : 0.0;
        for (int q = 0; q < Nq; ++q) {
            std::vector<double> sc(Nkv, -1e300);
            double rmax = -1e300;
            bool any = false;
            for (int kv = 0; kv < Nkv; ++kv) {
                bool ok = true;
                if (!custom) {
                    if (mode != CUBEAN_FLEX_FULL && kv > q) ok = false;
                    if ((mode == CUBEAN_FLEX_SLIDING_WINDOW || mode == CUBEAN_FLEX_SOFTCAP_SW) && window > 0 && (q - kv) >= window) ok = false;
                    if (mode == CUBEAN_FLEX_SINK_SW && window > 0 && kv >= sinks && (q - kv) >= window) ok = false;
                } else {
                    if (kv > q) ok = false;
                }
                if (!ok) continue;
                any = true;
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double)hQ[((size_t)bh_q * Nq + q) * D + d] * (double)hK[((size_t)bh_kv * Nkv + kv) * D + d];
                double s = dot * scale;
                if (custom) {
                    double dist = (double)(q - kv);
                    s = 30.0 * std::tanh((s - 0.0005 * dist * dist) / 30.0);
                } else if (mode == CUBEAN_FLEX_SOFTCAP_SW) {
                    s = (double)softcap * std::tanh(s / (double)softcap);
                } else if (mode == CUBEAN_FLEX_ALIBI_CAUSAL) {
                    s = s - slope * (double)(q - kv);
                }
                sc[kv] = s;
                if (s > rmax) rmax = s;
            }
            double rsum = 0.0;
            if (any) for (int kv = 0; kv < Nkv; ++kv) if (sc[kv] > -1e200) rsum += std::exp(sc[kv] - rmax);
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                if (any && rsum > 0.0) {
                    for (int kv = 0; kv < Nkv; ++kv) {
                        if (sc[kv] > -1e200)
                            acc += (std::exp(sc[kv] - rmax) / rsum) * (double)hV[((size_t)bh_kv * Nkv + kv) * D + d];
                    }
                }
                float got = unpack16(hO16[((size_t)bh_q * Nq + q) * D + d], is_bf16);
                if (!std::isfinite(got)) { printf("[FAIL] %-28s NaN/Inf!\n", label); return false; }
                max_err = std::max(max_err, std::fabs((double)got - acc));
            }
        }
    }
    double tol = is_bf16 ? 1.5e-2 : 2.0e-3;
    bool ok = (max_err <= tol);
    printf("[%s] %-32s | max_fp64_err=%.2e (tol=%.1e)\n", ok ? "PASS" : "FAIL", label, max_err, tol);
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= test_case("softcap_sw BF16 D=128 (N=277)",  CUBEAN_FLEX_SOFTCAP_SW,     CUBEAN_FLEX_BF16, 1, 4, 2, 277, 277, 128, 73, 0,  50.0f);
    all_ok &= test_case("softcap_sw BF16 D=64  (N=277)",  CUBEAN_FLEX_SOFTCAP_SW,     CUBEAN_FLEX_BF16, 1, 4, 2, 277, 277, 64,  73, 0,  50.0f);
    all_ok &= test_case("sink_sw    FP16 D=128 (N=277)",  CUBEAN_FLEX_SINK_SW,        CUBEAN_FLEX_FP16, 1, 4, 2, 277, 277, 128, 73, 19, 50.0f);
    all_ok &= test_case("alibi      BF16 D=128 (N=277)",  CUBEAN_FLEX_ALIBI_CAUSAL,   CUBEAN_FLEX_BF16, 1, 4, 2, 277, 277, 128, 0,  0,  50.0f);
    all_ok &= test_case("sw         FP16 D=128 (N=277)",  CUBEAN_FLEX_SLIDING_WINDOW, CUBEAN_FLEX_FP16, 1, 4, 2, 277, 277, 128, 73, 0,  50.0f);
    all_ok &= test_case("cross_caus BF16 D=128 (277x313)",CUBEAN_FLEX_CAUSAL,         CUBEAN_FLEX_BF16, 1, 4, 2, 277, 313, 128, 0,  0,  50.0f);
    all_ok &= test_case("causal     FP16 D=128 (N=277)",  CUBEAN_FLEX_CAUSAL,         CUBEAN_FLEX_FP16, 1, 4, 2, 277, 277, 128, 0,  0,  50.0f);
    all_ok &= test_case("full       BF16 D=64  (N=277)",  CUBEAN_FLEX_FULL,           CUBEAN_FLEX_BF16, 1, 4, 2, 277, 277, 64,  0,  0,  50.0f);
    all_ok &= test_case("custom_fn  FP16 D=128 (N=277)",  CUBEAN_FLEX_CUSTOM_FUNCTOR, CUBEAN_FLEX_FP16, 1, 4, 2, 277, 277, 128, 0,  0,  50.0f, true);
    printf("================================================================\n");
    printf(" Drop-in single-header test suite: %s\n", all_ok ? "ALL 9 PASSED!" : "FAILED");
    return all_ok ? 0 : 1;
}
