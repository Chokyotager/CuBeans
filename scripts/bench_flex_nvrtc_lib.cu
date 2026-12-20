// CuBean x Bean — Dynamic NVRTC Shared Library Launcher for Evolved Generalized FlexAttention Kernels
// Supports multi-GPU, FP16/BF16, GQA/MQA, Cross-Attention (Nq != Nkv), and all FlexAttention modes!

#include "cubean/arch_profile.h"
#include "tier1/nvrtc_driver.h"
#include <cuda.h>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>

using namespace cubean;

static std::string read_text(const char *path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct FlexCachedEntry {
    CompiledKernel ck{};
    int br = 128;
    int threads = 256;
    int smem = 0;
};

static std::unordered_map<std::string, FlexCachedEntry> g_flex_cache;

extern "C" int launch_cubean_flex_kernel(
    const char *cu_path,
    const char *kernel_name,
    int device_id,
    int br,
    int threads,
    int smem,
    int max_regs,
    void *Q,
    void *K,
    void *V,
    void *O,
    int B,
    int Hq,
    int Hkv,
    int Nq,
    int Nkv,
    float scale,
    int window,
    int sinks,
    float softcap,
    void *stream_ptr
) {
    std::string key = std::string(cu_path) + "|dev=" + std::to_string(device_id) +
                      "|mr=" + std::to_string(max_regs) + "|sm=" + std::to_string(smem);
    auto it = g_flex_cache.find(key);
    if (it == g_flex_cache.end()) {
        cuInit(0);
        cudaSetDevice(device_id);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return -2;
        ArchProfile arch{};
        arch.sm_arch = prop.major * 10 + prop.minor;
        arch.max_smem_per_block_optin = static_cast<int>(prop.sharedMemPerBlockOptin);
        std::string src = read_text(cu_path);
        if (src.empty()) {
            std::fprintf(stderr, "[CuBean Flex NVRTC] Empty or missing source: %s\n", cu_path);
            return -3;
        }
        FlexCachedEntry ent{};
        ent.br = br;
        ent.threads = threads;
        ent.smem = smem;
        ent.ck = compile_kernel_nvrtc(src, kernel_name, arch, smem, false, max_regs);
        if (!ent.ck.ok) {
            std::fprintf(stderr, "[CuBean Flex NVRTC] Compile failed for %s: %s\n", cu_path, ent.ck.build_log.c_str());
            return -1;
        }
        std::printf("[CuBean Flex NVRTC GPU%d] %s -> regs=%d, spill_st=%dB, spill_ld=%dB, lmem=%dB, smem=%dB\n",
                    device_id, cu_path, ent.ck.num_regs, ent.ck.spill_stores,
                    ent.ck.spill_loads, ent.ck.local_bytes, smem);
        std::fflush(stdout);
        it = g_flex_cache.emplace(key, std::move(ent)).first;
    }

    const FlexCachedEntry &e = it->second;
    unsigned int gx = static_cast<unsigned int>((Nq + e.br - 1) / e.br);
    unsigned int gy = static_cast<unsigned int>(B * Hq);
    void *args[] = {&Q, &K, &V, &O, &B, &Hq, &Hkv, &Nq, &Nkv, &scale, &window, &sinks, &softcap};
    CUstream st = reinterpret_cast<CUstream>(stream_ptr);
    return static_cast<int>(cuLaunchKernel(
        e.ck.func, gx, gy, 1,
        static_cast<unsigned int>(e.threads), 1, 1,
        static_cast<unsigned int>(e.smem), st, args, nullptr));
}
