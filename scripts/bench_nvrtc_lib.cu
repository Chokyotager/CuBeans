#include "cubean/arch_profile.h"
#include "tier1/nvrtc_driver.h"
#include <cuda.h>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using namespace cubean;

static std::string read_text(const char *path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static CompiledKernel g_ck64{}, g_ck128{};

static bool ensure_compiled(CompiledKernel &ck, const char *path, int smem, int max_regs) {
    if (ck.ok) return true;
    cuInit(0);
    ArchProfile arch{};
    arch.sm_arch = 70;
    arch.max_smem_per_block_optin = 98304;
    std::string src = read_text(path);
    ck = compile_kernel_nvrtc(src, "cubean_evolved_sdpa_v100", arch, smem, false, max_regs);
    if (!ck.ok) {
        std::fprintf(stderr, "NVRTC compile failed for %s: %s\n", path, ck.build_log.c_str());
        return false;
    }
    std::printf("[CuBean NVRTC] %s -> regs=%d, spill_st=%dB, spill_ld=%dB, lmem=%dB, smem=%dB\n",
                path, ck.num_regs, ck.spill_stores, ck.spill_loads, ck.local_bytes, smem);
    std::fflush(stdout);
    return true;
}

extern "C" int launch_cubean_d64(
    void *Q, void *K, void *V, void *O,
    int BH, int N, float scale, void *stream_ptr
) {
    constexpr int BR = 128, THR = 128, SMEM = 32768;
    if (!ensure_compiled(g_ck64, "checkpoints/run_qd_d64_causal_best.cu", SMEM, 0)) return -1;
    unsigned int gx = (unsigned int)((N + BR - 1) / BR);
    void *args[] = {&Q, &K, &V, &O, &BH, &N, &scale};
    CUstream st = reinterpret_cast<CUstream>(stream_ptr);
    return (int)cuLaunchKernel(g_ck64.func, gx, (unsigned int)BH, 1, THR, 1, 1, SMEM, st, args, nullptr);
}

extern "C" int launch_cubean_d128(
    void *Q, void *K, void *V, void *O,
    int BH, int N, float scale, void *stream_ptr
) {
    constexpr int BR = 256, THR = 256, SMEM = 98304;
    if (!ensure_compiled(g_ck128, "checkpoints/run2h_d128_causal_best.cu", SMEM, 0)) return -1;
    unsigned int gx = (unsigned int)((N + BR - 1) / BR);
    void *args[] = {&Q, &K, &V, &O, &BH, &N, &scale};
    CUstream st = reinterpret_cast<CUstream>(stream_ptr);
    return (int)cuLaunchKernel(g_ck128.func, gx, (unsigned int)BH, 1, THR, 1, 1, SMEM, st, args, nullptr);
}
