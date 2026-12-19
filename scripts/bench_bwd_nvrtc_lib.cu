#include "cubean/arch_profile.h"
#include "tier1/nvrtc_driver.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using namespace cubean;

__global__ void bench_compute_delta_f16(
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
    for (int d = lane; d < D; d += 32) sum += __half2float(dor[d]) * __half2float(or_[d]);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) Delta[(size_t)bh * N + row] = sum;
}

static std::string read_text(const char *path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static CompiledKernel g_bwd64_k1{}, g_bwd64_k2{};
static CompiledKernel g_bwd128_k1{}, g_bwd128_k2{};

static bool ensure_ck(CompiledKernel &ck, const char *path, const char *kname, int smem, int max_regs) {
    if (ck.ok) return true;
    cuInit(0);
    ArchProfile arch{};
    arch.sm_arch = 70;
    arch.max_smem_per_block_optin = 98304;
    ck = compile_kernel_nvrtc(read_text(path), kname, arch, smem, false, max_regs);
    if (!ck.ok) {
        std::fprintf(stderr, "NVRTC compile failed for %s: %s\n", path, ck.build_log.c_str());
        return false;
    }
    std::printf("[CuBean BWD NVRTC] %s -> regs=%d, spill_st=%dB, spill_ld=%dB, lmem=%dB, smem=%dB\n",
                path, ck.num_regs, ck.spill_stores, ck.spill_loads, ck.local_bytes, smem);
    std::fflush(stdout);
    return true;
}

// D=64 Winner: SPLIT2K Bc=128 Br=32 w=4(wm=2) sm=41216 mr=255 | dQ(w=4 Bc=64 simPF) sm=32768
extern "C" int launch_cubean_bwd_d64(
    void *Q, void *K, void *V, void *dO, void *O,
    void *L_log2, void *Delta, void *dQ, void *dK, void *dV,
    int BH, int N, float scale, void *stream_ptr
) {
    constexpr int BC1 = 128, THR1 = 128, SM1 = 41216;
    constexpr int BR2 = 64,  THR2 = 128, SM2 = 32768;
    if (!ensure_ck(g_bwd64_k1, "checkpoints/run2h_bwd_d64_causal_best_k1.cu", "cubean_evolved_sdpa_bwd_k1", SM1, 255)) return -1;
    if (!ensure_ck(g_bwd64_k2, "checkpoints/run2h_bwd_d64_causal_best_k2.cu", "cubean_evolved_sdpa_bwd_k2_dq", SM2, 0)) return -2;

    cudaStream_t cst = reinterpret_cast<cudaStream_t>(stream_ptr);
    CUstream cust    = reinterpret_cast<CUstream>(stream_ptr);
    int wpb = 4;
    dim3 dgrd((N + wpb - 1) / wpb, BH);
    bench_compute_delta_f16<<<dgrd, wpb * 32, 0, cst>>>(
        reinterpret_cast<const __half *>(dO), reinterpret_cast<const __half *>(O),
        reinterpret_cast<float *>(Delta), BH, N, 64);

    unsigned int gx1 = (unsigned int)((N + BC1 - 1) / BC1);
    void *args1[] = {&Q, &K, &V, &dO, &L_log2, &Delta, &dQ, &dK, &dV, &BH, &N, &scale};
    CUresult r1 = cuLaunchKernel(g_bwd64_k1.func, gx1, (unsigned int)BH, 1, THR1, 1, 1, SM1, cust, args1, nullptr);
    if (r1 != CUDA_SUCCESS) return (int)r1;

    unsigned int gx2 = (unsigned int)((N + BR2 - 1) / BR2);
    void *args2[] = {&Q, &K, &V, &dO, &L_log2, &Delta, &dQ, &BH, &N, &scale};
    CUresult r2 = cuLaunchKernel(g_bwd64_k2.func, gx2, (unsigned int)BH, 1, THR2, 1, 1, SM2, cust, args2, nullptr);
    return (int)r2;
}

// D=128 Winner: SPLIT2K Bc=128 Br=32 w=8(wm=1) sm=82176 mr=224 | dQ(w=8 Bc=64 simPF) sm=98304
extern "C" int launch_cubean_bwd_d128(
    void *Q, void *K, void *V, void *dO, void *O,
    void *L_log2, void *Delta, void *dQ, void *dK, void *dV,
    int BH, int N, float scale, void *stream_ptr
) {
    constexpr int BC1 = 128, THR1 = 256, SM1 = 82176;
    constexpr int BR2 = 128, THR2 = 256, SM2 = 98304;
    if (!ensure_ck(g_bwd128_k1, "checkpoints/run2h_bwd_d128_causal_best_k1.cu", "cubean_evolved_sdpa_bwd_k1", SM1, 224)) return -1;
    if (!ensure_ck(g_bwd128_k2, "checkpoints/run2h_bwd_d128_causal_best_k2.cu", "cubean_evolved_sdpa_bwd_k2_dq", SM2, 0)) return -2;

    cudaStream_t cst = reinterpret_cast<cudaStream_t>(stream_ptr);
    CUstream cust    = reinterpret_cast<CUstream>(stream_ptr);
    int wpb = 4;
    dim3 dgrd((N + wpb - 1) / wpb, BH);
    bench_compute_delta_f16<<<dgrd, wpb * 32, 0, cst>>>(
        reinterpret_cast<const __half *>(dO), reinterpret_cast<const __half *>(O),
        reinterpret_cast<float *>(Delta), BH, N, 128);

    unsigned int gx1 = (unsigned int)((N + BC1 - 1) / BC1);
    void *args1[] = {&Q, &K, &V, &dO, &L_log2, &Delta, &dQ, &dK, &dV, &BH, &N, &scale};
    CUresult r1 = cuLaunchKernel(g_bwd128_k1.func, gx1, (unsigned int)BH, 1, THR1, 1, 1, SM1, cust, args1, nullptr);
    if (r1 != CUDA_SUCCESS) return (int)r1;

    unsigned int gx2 = (unsigned int)((N + BR2 - 1) / BR2);
    void *args2[] = {&Q, &K, &V, &dO, &L_log2, &Delta, &dQ, &BH, &N, &scale};
    CUresult r2 = cuLaunchKernel(g_bwd128_k2.func, gx2, (unsigned int)BH, 1, THR2, 1, 1, SM2, cust, args2, nullptr);
    return (int)r2;
}
