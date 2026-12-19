#pragma once
// CuBean — Tier-1 NVRTC + CUDA Driver API Compiler & ptxas Register/Spill Auditor
//
// Compiles emitted CUDA/PTX sources in-process (~10-50 ms per kernel, amortized
// further via batched multi-kernel modules), parses exact ptxas registers,
// spill_stores / spill_loads bytes, and static/dynamic SMEM usage, and enforces
// CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES opt-in automatically.

#include "../include/cubean/arch_profile.h"
#include <cuda.h>
#include <nvrtc.h>
#include <string>
#include <vector>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <regex>

namespace cubean {

struct CompiledKernel {
    bool        ok = false;
    CUmodule    module = nullptr;
    CUfunction  func = nullptr;
    std::string kernel_name;
    int         num_regs = 0;
    int         local_bytes = 0;
    int         spill_stores = 0;
    int         spill_loads = 0;
    int         static_smem_bytes = 0;
    float       nvrtc_ms = 0.0f;
    float       ptxas_ms = 0.0f;
    std::string build_log;
    std::string ptxas_log;

    void release() {
        if (module) {
            cuModuleUnload(module);
            module = nullptr;
            func = nullptr;
        }
    }
};

namespace nvrtc_detail {

inline void parse_ptxas_log(const std::string &log, CompiledKernel &ck) {
    // Example ptxas info lines:
    //   ptxas info : Used 126 registers, 384 bytes cmem[0]
    //   ptxas info : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
    auto find_int_before = [&](const char *token, int &dst) {
        size_t pos = log.find(token);
        if (pos == std::string::npos) return;
        size_t i = pos;
        while (i > 0 && (log[i - 1] == ' ' || log[i - 1] == '\t')) --i;
        size_t end = i;
        while (i > 0 && (log[i - 1] >= '0' && log[i - 1] <= '9')) --i;
        if (i < end) dst = std::atoi(log.substr(i, end - i).c_str());
    };
    find_int_before("registers", ck.num_regs);
    find_int_before("bytes spill stores", ck.spill_stores);
    find_int_before("bytes spill loads", ck.spill_loads);
    find_int_before("bytes lmem", ck.local_bytes);
    find_int_before("bytes smem", ck.static_smem_bytes);
}

} // namespace nvrtc_detail

inline CompiledKernel compile_kernel_nvrtc(
    const std::string &cuda_src,
    const std::string &kernel_name,
    const ArchProfile &arch,
    int dynamic_smem_bytes,
    bool needs_cuda_headers = false,
    int max_registers = 0
) {
    CompiledKernel ck{};
    ck.kernel_name = kernel_name;

    auto t0 = std::chrono::steady_clock::now();
    nvrtcProgram prog{};
    nvrtcResult res = nvrtcCreateProgram(&prog, cuda_src.c_str(), (kernel_name + ".cu").c_str(), 0, nullptr, nullptr);
    if (res != NVRTC_SUCCESS) {
        ck.build_log = std::string("nvrtcCreateProgram failed: ") + nvrtcGetErrorString(res);
        return ck;
    }

    char arch_opt[64];
    std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d", arch.sm_arch);
    std::vector<const char *> opts;
    opts.push_back(arch_opt);
    opts.push_back("--std=c++17");
    if (needs_cuda_headers) {
        opts.push_back("-I/usr/local/cuda/include");
    }

    res = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) {
        ck.build_log.resize(log_sz);
        nvrtcGetProgramLog(prog, &ck.build_log[0]);
    }
    if (res != NVRTC_SUCCESS) {
        nvrtcDestroyProgram(&prog);
        return ck;
    }

    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    auto t1 = std::chrono::steady_clock::now();
    ck.nvrtc_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    // Load PTX via CUDA Driver API with verbose ptxas info log for exact register & spill audit!
    static constexpr size_t kLogBuf = 16384;
    std::vector<char> info_buf(kLogBuf, 0);
    std::vector<char> err_buf(kLogBuf, 0);
    unsigned int verbose = 1;
    unsigned int info_sz = static_cast<unsigned int>(kLogBuf);
    unsigned int err_sz  = static_cast<unsigned int>(kLogBuf);

    CUjit_option jopts[6] = {
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_LOG_VERBOSE,
        CU_JIT_MAX_REGISTERS
    };
    void *jvals[6] = {
        info_buf.data(),
        reinterpret_cast<void *>(static_cast<uintptr_t>(info_sz)),
        err_buf.data(),
        reinterpret_cast<void *>(static_cast<uintptr_t>(err_sz)),
        reinterpret_cast<void *>(static_cast<uintptr_t>(verbose)),
        reinterpret_cast<void *>(static_cast<uintptr_t>(max_registers))
    };

    unsigned int n_jopts = (max_registers > 0) ? 6u : 5u;
    CUresult cr = cuModuleLoadDataEx(&ck.module, ptx.c_str(), n_jopts, jopts, jvals);
    auto t2 = std::chrono::steady_clock::now();
    ck.ptxas_ms = std::chrono::duration<float, std::milli>(t2 - t1).count();

    ck.ptxas_log = std::string(info_buf.data());
    if (cr != CUDA_SUCCESS) {
        const char *es = nullptr;
        cuGetErrorString(cr, &es);
        ck.build_log += std::string("\ncuModuleLoadDataEx failed: ") + (es ? es : "?") + "\n" + err_buf.data();
        return ck;
    }

    cr = cuModuleGetFunction(&ck.func, ck.module, kernel_name.c_str());
    if (cr != CUDA_SUCCESS) {
        ck.build_log += "\ncuModuleGetFunction failed for " + kernel_name;
        ck.release();
        return ck;
    }

    // Read exact hardware attributes + parse ptxas spill info
    nvrtc_detail::parse_ptxas_log(ck.ptxas_log, ck);
    int attr_regs = 0, attr_local = 0, attr_smem = 0;
    if (cuFuncGetAttribute(&attr_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, ck.func) == CUDA_SUCCESS && attr_regs > 0)
        ck.num_regs = attr_regs;
    if (cuFuncGetAttribute(&attr_local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, ck.func) == CUDA_SUCCESS)
        ck.local_bytes = attr_local;
    if (cuFuncGetAttribute(&attr_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, ck.func) == CUDA_SUCCESS)
        ck.static_smem_bytes = attr_smem;

    // Automatically opt-in extended dynamic shared memory (e.g. 96KB on Volta, 164KB on Ampere)
    if (dynamic_smem_bytes > 49152) {
        cr = cuFuncSetAttribute(ck.func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dynamic_smem_bytes);
        if (cr != CUDA_SUCCESS) {
            ck.build_log += "\ncuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES=" +
                            std::to_string(dynamic_smem_bytes) + ") failed";
            ck.release();
            return ck;
        }
    }

    ck.ok = true;
    return ck;
}

} // namespace cubean
