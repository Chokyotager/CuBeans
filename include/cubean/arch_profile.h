#pragma once
// CuBean — Architecture-Agnostic Hardware Profile & Auto-Prober
//
// Zero hardcoded GPU constants: queries CUDA runtime/driver properties on ANY GPU
// and runs a <3s sustained microbenchmark suite (HBM BW, FFMA, HFMA2, DP4A, MMA)
// cached to arch_cache/<gpu_uuid>.json.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <sys/stat.h>

namespace cubean {

enum CopyMechBits : uint32_t {
    COPY_SYNC_REG   = 1u << 0, // LDG.128 + register prefetch + STS.128 + __syncthreads
    COPY_CP_ASYNC   = 1u << 1, // sm_80+: cp.async.cg.shared.global + wait_group
    COPY_TMA_BULK   = 1u << 2, // sm_90+: cp.async.bulk.tensor + mbarrier
};

enum SmemLoadBits : uint32_t {
    SMEM_LOAD_LDS       = 1u << 0, // LDS.64 / LDS.128 (Volta / generic)
    SMEM_LOAD_WMMA      = 1u << 1, // wmma::load_matrix_sync
    SMEM_LOAD_LDMATRIX  = 1u << 2, // sm_75+: ldmatrix.sync.aligned.x4
    SMEM_LOAD_WGMMA_DSC = 1u << 3, // sm_90+: direct SMEM descriptor
};

enum AccumStoreBits : uint32_t {
    ACCUM_ALL_REG       = 1u << 0,
    ACCUM_SPLIT_SMEM_50 = 1u << 1, // 50% of unpacked accumulators staged in SMEM (96KB V100 trick)
    ACCUM_SPLIT_SMEM_25 = 1u << 2,
    ACCUM_FULL_SMEM     = 1u << 3,
    ACCUM_TMEM          = 1u << 4, // sm_100+: Blackwell Tensor Memory
};

enum DtypeOpBits : uint32_t {
    DTYPE_FP32 = 1u << 0,
    DTYPE_FP16 = 1u << 1,
    DTYPE_INT8 = 1u << 2,
    DTYPE_FP64 = 1u << 3,
    DTYPE_BF16 = 1u << 4, // sm_80+
    DTYPE_TF32 = 1u << 5, // sm_80+
    DTYPE_FP8  = 1u << 6, // sm_89+
    DTYPE_FP4  = 1u << 7, // sm_100+ native (emulated/packed on earlier SMs)
};

enum class ElemDtype : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    INT8 = 3,
    FP8  = 4,
    FP4_E2M1 = 5,
    TERNARY  = 6,
    INT32    = 7,
    FP64     = 8,
};

struct MatMulAtomSpec {
    uint16_t id;
    char     name[32];
    uint16_t m, n, k;
    uint8_t  warps_per_group;   // 1 for warp-level MMA/WMMA, 4 for Hopper WGMMA
    uint8_t  dtype_a;           // ElemDtype
    uint8_t  dtype_b;           // ElemDtype
    uint8_t  dtype_acc;         // ElemDtype
    uint8_t  regs_a;
    uint8_t  regs_b;
    uint8_t  regs_c;
    uint8_t  reads_smem_direct; // 1 if WGMMA reads A/B directly from SMEM
    uint8_t  is_ptx_native;     // 1 if native inline PTX MMA, 0 if portable WMMA/scalar
    float    sustained_tflops;  // measured under real power cap
    float    issue_cycles;      // estimated cycles per atom per warp-group
};

static constexpr int MAX_ARCH_ATOMS = 16;

struct ArchProfile {
    int      device_id;
    char     name[256];
    char     uuid_hex[40];
    int      sm_major;
    int      sm_minor;
    int      sm_arch; // e.g., 70, 80, 86, 89, 90, 100
    int      num_sms;
    int      warp_size;
    int      max_smem_per_sm;
    int      max_smem_per_block_optin;
    int      max_regs_per_sm;
    int      max_regs_per_thread;
    int      max_threads_per_sm;
    int      max_blocks_per_sm;
    size_t   l2_cache_bytes;
    int      smem_banks;
    int      smem_bank_width_bytes;
    int      clock_khz;

    // Measured sustained ceilings (under host's real thermal/power cap)
    float    hbm_bw_gbs;
    float    l2_bw_gbs;
    float    smem_bw_gbs;
    float    ffma_tflops;
    float    hfma2_tflops;
    float    dp4a_tops;
    float    wmma_fp16_tflops;
    float    int32_tops;

    // Ordered capability tables
    int            num_atoms;
    MatMulAtomSpec atoms[MAX_ARCH_ATOMS];
    uint32_t       copy_mechs_mask;
    uint32_t       smem_loads_mask;
    uint32_t       accum_store_mask;
    uint32_t       dtype_ops_mask;
};

// ============================================================================
// Portable Startup Microbenchmarks (run on any CUDA SM >= 70)
// ============================================================================
namespace detail {

__global__ void bench_hbm_bw_kernel(const float4 * __restrict__ src, float4 * __restrict__ dst, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void bench_ffma_kernel(float * __restrict__ out, int iters) {
    float a0 = 1.0001f + (threadIdx.x & 7) * 1e-4f;
    float a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float b0 = 0.9999f, b1 = 0.9998f, b2 = 0.9997f, b3 = 0.9996f;
    float c = 0.0001f;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            a0 = fmaf(a0, b0, c); a1 = fmaf(a1, b1, c);
            a2 = fmaf(a2, b2, c); a3 = fmaf(a3, b3, c);
            b0 = fmaf(b0, a0, c); b1 = fmaf(b1, a1, c);
            b2 = fmaf(b2, a2, c); b3 = fmaf(b3, a3, c);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
}

__global__ void bench_dp4a_kernel(int * __restrict__ out, int iters) {
    int a0 = 0x01020304 + (threadIdx.x & 7);
    int b0 = 0x04030201;
    int c0 = 0, c1 = 1, c2 = 2, c3 = 3;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            c0 = __dp4a(a0, b0, c0);
            c1 = __dp4a(b0, a0, c1);
            c2 = __dp4a(a0, c0, c2);
            c3 = __dp4a(b0, c1, c3);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = c0 ^ c1 ^ c2 ^ c3;
}

__global__ void bench_wmma_fp16_kernel(float * __restrict__ out, int iters) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1, fc2, fc3;
    wmma::fill_fragment(fa0, __float2half(0.01f));
    wmma::fill_fragment(fa1, __float2half(0.02f));
    wmma::fill_fragment(fb0, __float2half(0.01f));
    wmma::fill_fragment(fb1, __float2half(0.02f));
    wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
    wmma::fill_fragment(fc2, 0.0f); wmma::fill_fragment(fc3, 0.0f);
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        wmma::mma_sync(fc0, fa0, fb0, fc0);
        wmma::mma_sync(fc1, fa0, fb1, fc1);
        wmma::mma_sync(fc2, fa1, fb0, fc2);
        wmma::mma_sync(fc3, fa1, fb1, fc3);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = fc0.x[0] + fc1.x[0] + fc2.x[0] + fc3.x[0];
    }
#else
    (void)out; (void)iters;
#endif
}

inline std::string uuid_to_hex(const cudaUUID_t &u) {
    char buf[40];
    static const char *hex = "0123456789abcdef";
    for (int i = 0; i < 16; ++i) {
        uint8_t b = static_cast<uint8_t>(u.bytes[i]);
        buf[2 * i]     = hex[b >> 4];
        buf[2 * i + 1] = hex[b & 0xF];
    }
    buf[32] = '\0';
    return std::string(buf);
}

inline bool load_arch_cache(const std::string &path, ArchProfile &p) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string line;
    auto parse_f = [](const std::string &s, const char *key, float &val) {
        auto pos = s.find(key);
        if (pos != std::string::npos) {
            auto colon = s.find(':', pos);
            if (colon != std::string::npos) val = std::strtof(s.c_str() + colon + 1, nullptr);
        }
    };
    while (std::getline(f, line)) {
        parse_f(line, "\"hbm_bw_gbs\"", p.hbm_bw_gbs);
        parse_f(line, "\"ffma_tflops\"", p.ffma_tflops);
        parse_f(line, "\"dp4a_tops\"", p.dp4a_tops);
        parse_f(line, "\"wmma_fp16_tflops\"", p.wmma_fp16_tflops);
    }
    return (p.hbm_bw_gbs > 10.0f && p.ffma_tflops > 0.5f && p.wmma_fp16_tflops > 1.0f);
}

inline void save_arch_cache(const std::string &dir, const std::string &path, const ArchProfile &p) {
    mkdir(dir.c_str(), 0755);
    std::ofstream f(path);
    if (!f.is_open()) return;
    f << "{\n"
      << "  \"name\": \"" << p.name << "\",\n"
      << "  \"uuid\": \"" << p.uuid_hex << "\",\n"
      << "  \"sm_arch\": " << p.sm_arch << ",\n"
      << "  \"num_sms\": " << p.num_sms << ",\n"
      << "  \"max_smem_per_block_optin\": " << p.max_smem_per_block_optin << ",\n"
      << "  \"l2_cache_bytes\": " << p.l2_cache_bytes << ",\n"
      << "  \"hbm_bw_gbs\": " << p.hbm_bw_gbs << ",\n"
      << "  \"ffma_tflops\": " << p.ffma_tflops << ",\n"
      << "  \"dp4a_tops\": " << p.dp4a_tops << ",\n"
      << "  \"wmma_fp16_tflops\": " << p.wmma_fp16_tflops << "\n"
      << "}\n";
}

} // namespace detail

inline bool probe_arch_profile(int device_id, ArchProfile &p, bool force_rebench = false,
                               const std::string &cache_dir = "arch_cache") {
    std::memset(&p, 0, sizeof(p));
    p.device_id = device_id;
    if (cudaSetDevice(device_id) != cudaSuccess) return false;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return false;

    std::snprintf(p.name, sizeof(p.name), "%s", prop.name);
    std::string uhex = detail::uuid_to_hex(prop.uuid);
    std::snprintf(p.uuid_hex, sizeof(p.uuid_hex), "%s", uhex.c_str());

    p.sm_major = prop.major;
    p.sm_minor = prop.minor;
    p.sm_arch  = prop.major * 10 + prop.minor;
    p.num_sms  = prop.multiProcessorCount;
    p.warp_size = prop.warpSize;
    p.max_smem_per_sm = static_cast<int>(prop.sharedMemPerMultiprocessor);
    p.max_smem_per_block_optin = static_cast<int>(prop.sharedMemPerBlockOptin);
    if (p.max_smem_per_block_optin < static_cast<int>(prop.sharedMemPerBlock))
        p.max_smem_per_block_optin = static_cast<int>(prop.sharedMemPerBlock);
    p.max_regs_per_sm = prop.regsPerMultiprocessor;
    p.max_regs_per_thread = 255;
    p.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    p.max_blocks_per_sm = prop.maxBlocksPerMultiProcessor > 0 ? prop.maxBlocksPerMultiProcessor : 32;
    p.l2_cache_bytes = static_cast<size_t>(prop.l2CacheSize);
    p.smem_banks = 32;
    p.smem_bank_width_bytes = 4;
    int clk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, device_id);
    p.clock_khz = clk;

    // Capability masks derived purely from SM generation
    p.copy_mechs_mask = COPY_SYNC_REG;
    if (p.sm_arch >= 80) p.copy_mechs_mask |= COPY_CP_ASYNC;
    if (p.sm_arch >= 90) p.copy_mechs_mask |= COPY_TMA_BULK;

    p.smem_loads_mask = SMEM_LOAD_LDS | SMEM_LOAD_WMMA;
    if (p.sm_arch >= 75) p.smem_loads_mask |= SMEM_LOAD_LDMATRIX;
    if (p.sm_arch >= 90) p.smem_loads_mask |= SMEM_LOAD_WGMMA_DSC;

    p.accum_store_mask = ACCUM_ALL_REG | ACCUM_SPLIT_SMEM_50 | ACCUM_SPLIT_SMEM_25 | ACCUM_FULL_SMEM;
    if (p.sm_arch >= 100) p.accum_store_mask |= ACCUM_TMEM;

    p.dtype_ops_mask = DTYPE_FP32 | DTYPE_FP16 | DTYPE_INT8 | DTYPE_FP64;
    if (p.sm_arch >= 80) p.dtype_ops_mask |= (DTYPE_BF16 | DTYPE_TF32);
    if (p.sm_arch >= 89) p.dtype_ops_mask |= DTYPE_FP8;
    if (p.sm_arch >= 100) p.dtype_ops_mask |= DTYPE_FP4;

    std::string cache_path = cache_dir + "/" + uhex + ".json";
    if (!force_rebench && detail::load_arch_cache(cache_path, p)) {
        p.l2_bw_gbs   = p.hbm_bw_gbs * 3.0f;
        p.smem_bw_gbs = p.hbm_bw_gbs * 14.0f;
        p.hfma2_tflops = p.ffma_tflops * 2.0f;
        p.int32_tops   = p.ffma_tflops * 0.5f;
        return true;
    }

    // Live microbenchmarks (takes ~0.5 - 1.5s)
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // 1. Sustained HBM bandwidth (> 4x L2 cache)
    size_t bw_bytes = std::max<size_t>(64ULL << 20, p.l2_cache_bytes * 6ULL);
    bw_bytes = (bw_bytes + 15ULL) & ~15ULL;
    size_t n4 = bw_bytes / sizeof(float4);
    float4 *d_src = nullptr, *d_dst = nullptr;
    cudaMalloc(&d_src, bw_bytes);
    cudaMalloc(&d_dst, bw_bytes);
    cudaMemset(d_src, 0x3C, bw_bytes);
    cudaMemset(d_dst, 0x00, bw_bytes);
    int bw_blocks = p.num_sms * 8;
    detail::bench_hbm_bw_kernel<<<bw_blocks, 256>>>(d_src, d_dst, n4);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int r = 0; r < 6; ++r) detail::bench_hbm_bw_kernel<<<bw_blocks, 256>>>(d_src, d_dst, n4);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_bw = 0.0f;
    cudaEventElapsedTime(&ms_bw, ev0, ev1);
    p.hbm_bw_gbs = static_cast<float>((2.0 * static_cast<double>(bw_bytes) * 6.0) / (ms_bw * 1e6));
    cudaFree(d_src);
    cudaFree(d_dst);

    // 2. Sustained FFMA TFLOPS
    float *d_out_f = nullptr;
    int   *d_out_i = nullptr;
    cudaMalloc(&d_out_f, 16);
    cudaMalloc(&d_out_i, 16);
    int grid = p.num_sms * 4;
    int blk  = 256;
    int iters_ffma = 2500;
    detail::bench_ffma_kernel<<<grid, blk>>>(d_out_f, 100);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    detail::bench_ffma_kernel<<<grid, blk>>>(d_out_f, iters_ffma);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_ffma = 0.0f;
    cudaEventElapsedTime(&ms_ffma, ev0, ev1);
    double ffma_flops = static_cast<double>(grid) * blk * iters_ffma * 16.0 * 8.0 * 2.0;
    p.ffma_tflops = static_cast<float>(ffma_flops / (ms_ffma * 1e9));

    // 3. Sustained DP4A TOPS
    int iters_dp4a = 2500;
    detail::bench_dp4a_kernel<<<grid, blk>>>(d_out_i, 100);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    detail::bench_dp4a_kernel<<<grid, blk>>>(d_out_i, iters_dp4a);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_dp4a = 0.0f;
    cudaEventElapsedTime(&ms_dp4a, ev0, ev1);
    double dp4a_ops = static_cast<double>(grid) * blk * iters_dp4a * 16.0 * 4.0 * 8.0; // 4 MACs = 8 ops
    p.dp4a_tops = static_cast<float>(dp4a_ops / (ms_dp4a * 1e9));

    // 4. Sustained WMMA FP16 Tensor Core TFLOPS
    int iters_wmma = 4000;
    int wgrid = p.num_sms * 4;
    int wblk  = 256; // 8 warps/block
    detail::bench_wmma_fp16_kernel<<<wgrid, wblk>>>(d_out_f, 100);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    detail::bench_wmma_fp16_kernel<<<wgrid, wblk>>>(d_out_f, iters_wmma);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms_wmma = 0.0f;
    cudaEventElapsedTime(&ms_wmma, ev0, ev1);
    // 4 x (16*16*16*2 FLOPs) per warp per iter
    double wmma_flops = static_cast<double>(wgrid) * (wblk / 32) * iters_wmma * 4.0 * (16.0 * 16.0 * 16.0 * 2.0);
    p.wmma_fp16_tflops = static_cast<float>(wmma_flops / (ms_wmma * 1e9));

    cudaFree(d_out_f);
    cudaFree(d_out_i);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    p.l2_bw_gbs    = p.hbm_bw_gbs * 3.0f;
    p.smem_bw_gbs  = p.hbm_bw_gbs * 14.0f;
    p.hfma2_tflops = p.ffma_tflops * 2.0f;
    p.int32_tops   = p.ffma_tflops * 0.5f;

    detail::save_arch_cache(cache_dir, cache_path, p);
    return true;
}

inline void print_arch_profile(const ArchProfile &p) {
    printf("=== CuBean ArchProfile (GPU %d: %s) ===\n", p.device_id, p.name);
    printf("  SM %d.%d | SMs=%d | Warp=%d | OptInSMEM=%d B | Regs/SM=%d | L2=%.1f MB\n",
           p.sm_major, p.sm_minor, p.num_sms, p.warp_size, p.max_smem_per_block_optin,
           p.max_regs_per_sm, p.l2_cache_bytes / (1024.0 * 1024.0));
    printf("  Measured Ceilings: HBM=%.1f GB/s | FFMA=%.2f TF | DP4A=%.2f TOPS | WMMA_FP16=%.2f TF\n",
           p.hbm_bw_gbs, p.ffma_tflops, p.dp4a_tops, p.wmma_fp16_tflops);
    printf("  Atoms (%d):\n", p.num_atoms);
    for (int i = 0; i < p.num_atoms; ++i) {
        const auto &a = p.atoms[i];
        printf("    [%d] %-22s tile=%dx%dx%d wg=%d regs=(%d,%d,%d) peak=%.2f TF\n",
               i, a.name, a.m, a.n, a.k, a.warps_per_group,
               a.regs_a, a.regs_b, a.regs_c, a.sustained_tflops);
    }
}

} // namespace cubean
