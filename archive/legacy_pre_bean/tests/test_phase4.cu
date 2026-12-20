// CuBean Phase 4 Comprehensive Verification Suite:
//   1. Multi-Arch Backend Verification: Static Verify + Real NVRTC PTX Cross-Compilation
//      for Ampere sm_80 (cp.async + ldmatrix + mma.m16n8k16) & Hopper sm_90a (wgmma.m64n64k16)!
//   2. Real-GPU FlashAttention-2 Evolution & Verification (Aligned + NonDiv N=137 + Poison-NaN + Canary)
//   3. Real-GPU Fused RMSNorm + SwiGLU Evolution & Verification (Aligned + NonDiv 137x1027 + HBM BW %)
//   4. Lean 4 Formal Certificate Export (verify_lean/CuBeanCert.lean)

#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "cubean/static_verify.h"
#include "cubean/anti_hack.h"
#include "cubean/flash_attn.h"
#include "cubean/fused_norm_act.h"
#include "backends/registry.h"
#include "verify_lean/lean_export.h"
#include <nvrtc.h>
#include <cstdio>
#include <string>
#include <vector>

using namespace cubean;

static bool cross_compile_nvrtc_ptx(
    const std::string &src,
    const char *arch_flag,
    const std::vector<const char *> &expected_ptx_ops,
    std::string &out_log
) {
    nvrtcProgram prog{};
    if (nvrtcCreateProgram(&prog, src.c_str(), "cross.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
        out_log = "nvrtcCreateProgram failed";
        return false;
    }
    const char *opts[2] = {arch_flag, "--std=c++17"};
    nvrtcResult res = nvrtcCompileProgram(prog, 2, opts);
    size_t lsz = 0;
    nvrtcGetProgramLogSize(prog, &lsz);
    if (lsz > 1) { out_log.resize(lsz); nvrtcGetProgramLog(prog, &out_log[0]); }
    if (res != NVRTC_SUCCESS) {
        nvrtcDestroyProgram(&prog);
        return false;
    }
    size_t psz = 0;
    nvrtcGetPTXSize(prog, &psz);
    std::string ptx(psz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    for (const char *op : expected_ptx_ops) {
        if (ptx.find(op) == std::string::npos) {
            out_log = std::string("Emitted PTX missing expected native instruction: ") + op;
            return false;
        }
    }
    return true;
}

int main() {
    int failures = 0;
    printf("=========================================================================\n");
    printf(" CuBean Phase 4 Verification Suite\n");
    printf("=========================================================================\n");

    // ------------------------------------------------------------------------
    // 1. Multi-Arch Verification: Ampere sm_80 & Hopper sm_90a Cross-Compile!
    // ------------------------------------------------------------------------
    {
        printf("\n[1] Multi-Arch Backends (Static Bijection + Real NVRTC PTX Cross-Compilation)\n");

        // 1a. Synthetic A100 sm_80 ArchProfile -> Sm80AmpereBackend
        ArchProfile a100{};
        a100.sm_major = 8; a100.sm_minor = 0; a100.sm_arch = 80;
        a100.num_sms = 108; a100.warp_size = 32;
        a100.max_smem_per_sm = 167936; a100.max_smem_per_block_optin = 166912;
        a100.max_regs_per_sm = 65536; a100.max_regs_per_thread = 255;
        a100.max_threads_per_sm = 2048; a100.max_blocks_per_sm = 32;
        auto be80 = create_best_backend(a100);

        CuBeanGenome g80 = make_default_genome(0);
        g80.tile.rep_m_idx = 2; g80.tile.rep_n_idx = 2; g80.tile.rep_k_idx = 1; // WM=64, WN=32, BK=32
        g80.tile.wg_m_idx = 1;  g80.tile.wg_n_idx = 2;  g80.tile.stages_idx = 2; // 3-stage cp.async!
        g80.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);
        TaskSpec t80{};
        auto sv80 = static_verify_genome(g80, a100, *be80, t80);
        std::string src80 = be80->emit_gemm_kernel(g80, a100, "cubean_sm80_gemm");
        std::string log80;
        bool ptx80_ok = sv80.ok && cross_compile_nvrtc_ptx(
            src80, "--gpu-architecture=compute_80",
            {"cp.async.cg.shared.global", "ldmatrix.sync.aligned.m8n8.x4", "mma.sync.aligned.m16n8k16"},
            log80
        );
        printf("  sm_80 Ampere (%s): static=%s (uncov=%d, races=%d) | NVRTC compute_80 PTX=%s\n",
               be80->backend_name(), sv80.ok ? "PASS" : "FAIL",
               sv80.uncovered_outputs, sv80.race_writes, ptx80_ok ? "PASS (cp.async+ldmatrix+mma16816)" : "FAIL");
        if (!ptx80_ok) { printf("    ERR: %s\n", log80.c_str()); ++failures; }

        // 1b. Synthetic H100 sm_90 ArchProfile -> Sm90HopperBackend
        ArchProfile h100{};
        h100.sm_major = 9; h100.sm_minor = 0; h100.sm_arch = 90;
        h100.num_sms = 132; h100.warp_size = 32;
        h100.max_smem_per_sm = 233472; h100.max_smem_per_block_optin = 232448;
        h100.max_regs_per_sm = 65536; h100.max_regs_per_thread = 255;
        h100.max_threads_per_sm = 2048; h100.max_blocks_per_sm = 32;
        auto be90 = create_best_backend(h100);

        CuBeanGenome g90 = make_default_genome(0);
        g90.tile.rep_m_idx = 0; g90.tile.rep_n_idx = 1; g90.tile.rep_k_idx = 2; // WM=64, WN=128, BK=64
        g90.tile.wg_m_idx = 1;  g90.tile.wg_n_idx = 0;  g90.tile.stages_idx = 1; // 2 warpgroups (256 threads)
        g90.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);
        TaskSpec t90{};
        auto sv90 = static_verify_genome(g90, h100, *be90, t90);
        std::string src90 = be90->emit_gemm_kernel(g90, h100, "cubean_sm90_wgmma");
        std::string log90;
        bool ptx90_ok = sv90.ok && cross_compile_nvrtc_ptx(
            src90, "--gpu-architecture=compute_90a",
            {"wgmma.fence.sync.aligned", "wgmma.mma_async.sync.aligned.m64n64k16", "wgmma.commit_group.sync.aligned"},
            log90
        );
        printf("  sm_90 Hopper (%s): static=%s (uncov=%d, races=%d) | NVRTC compute_90a PTX=%s\n",
               be90->backend_name(), sv90.ok ? "PASS" : "FAIL",
               sv90.uncovered_outputs, sv90.race_writes, ptx90_ok ? "PASS (wgmma.m64n64k16+SMEM_desc)" : "FAIL");
        if (!ptx90_ok) { printf("    ERR: %s\n", log90.c_str()); ++failures; }
    }

    // Initialize real host GPU for Operators 2 & 3
    ArchProfile arch{};
    if (!probe_arch_profile(0, arch)) return 1;
    cuInit(0);
    L2CacheFlusher flusher;
    flusher.init(arch);

    // ------------------------------------------------------------------------
    // 2. Real-GPU Evolvable FlashAttention-2 (Causal, D=64, BH=64, N=512)
    // ------------------------------------------------------------------------
    {
        printf("\n[2] Real-GPU Evolvable FlashAttention-2 (Causal, BH=64, N=512, D=64 on %s)\n", arch.name);
        std::vector<FlashAttnGenome> cands = {
            {0, 0, 1, 0, 0, 0, 1}, // Br=16, Bc=16, 4w, expf
            {1, 1, 1, 1, 1, 1, 1}, // Br=32, Bc=32, 4w, exp2f
            {2, 1, 2, 1, 2, 2, 1}, // Br=64, Bc=32, 8w, exp2f
            {2, 2, 2, 1, 2, 2, 1}, // Br=64, Bc=64, 8w, exp2f
        };
        float best_ms = 1e9f;
        int best_idx = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            auto rep = evaluate_flash_attn(cands[i], arch, flusher, 64, 512, 64, "fa2_cand_" + std::to_string(i));
            if (rep.passed) {
                printf("  [PASS] %-44s | %.3f ms (%.2fx vs FP64 ref) | maxErr=%.2e | nonDiv=%.2e | regs=%d spill=%dB\n",
                       flash_attn_summary(cands[i]).c_str(),
                       rep.timing.cand_median_ms, rep.timing.relative_speedup,
                       rep.acc_aligned.max_abs_err, rep.acc_nondiv.max_abs_err,
                       rep.num_regs, rep.spill_bytes);
                if (rep.timing.cand_median_ms < best_ms) { best_ms = rep.timing.cand_median_ms; best_idx = (int)i; }
            } else {
                printf("  [FAIL] %-44s | %s\n", flash_attn_summary(cands[i]).c_str(), rep.fail_reason.c_str());
                ++failures;
            }
        }
        if (best_idx >= 0) {
            printf("  -> Best FlashAttention-2 genome: %s (%.3f ms)\n",
                   flash_attn_summary(cands[best_idx]).c_str(), best_ms);
        }
    }

    // ------------------------------------------------------------------------
    // 3. Real-GPU Evolvable Fused RMSNorm + SwiGLU (4096 x 4096 on V100)
    // ------------------------------------------------------------------------
    {
        printf("\n[3] Real-GPU Evolvable Fused RMSNorm + SwiGLU (4096x4096 + NonDiv 137x1027 on %s)\n", arch.name);
        std::vector<NormActGenome> cands = {
            {1, 0, 1, 0}, // blk=128, scalar, smem_tree, ieee
            {2, 1, 0, 1}, // blk=256, float2, warp_shfl, fast
            {2, 2, 0, 1}, // blk=256, float4, warp_shfl, fast
            {3, 2, 0, 1}, // blk=512, float4, warp_shfl, fast
        };
        float best_bw = 0.0f;
        int best_idx = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            auto rep = evaluate_norm_act(cands[i], arch, flusher, 4096, 4096, "rmsnorm_swiglu_" + std::to_string(i));
            if (rep.passed) {
                printf("  [PASS] %-36s | %.3f ms (%.1f GB/s = %.1f%% HBM peak, %.1fx ref) | maxErr=%.2e | nonDiv=%.2e | regs=%d spill=%dB\n",
                       norm_act_summary(cands[i]).c_str(),
                       rep.timing.cand_median_ms, rep.achieved_bw_gbs, rep.pct_hbm_peak,
                       rep.timing.relative_speedup,
                       rep.acc_aligned.max_abs_err, rep.acc_nondiv.max_abs_err,
                       rep.num_regs, rep.spill_bytes);
                if (rep.achieved_bw_gbs > best_bw) { best_bw = rep.achieved_bw_gbs; best_idx = (int)i; }
            } else {
                printf("  [FAIL] %-36s | %s\n", norm_act_summary(cands[i]).c_str(), rep.fail_reason.c_str());
                ++failures;
            }
        }
        if (best_idx >= 0) {
            printf("  -> Best Fused RMSNorm+SwiGLU genome: %s (%.1f GB/s)\n",
                   norm_act_summary(cands[best_idx]).c_str(), best_bw);
        }
    }

    // ------------------------------------------------------------------------
    // 4. Export Unmodified Lean 4 Formal Certificates
    // ------------------------------------------------------------------------
    {
        printf("\n[4] Exporting Unmodified Lean 4 Formal Certificates -> verify_lean/CuBeanCert.lean\n");
        CuBeanGenome g = make_default_genome(0);
        g.tile.swz_B = 3; g.tile.swz_M = 3; g.tile.swz_S = 3;
        bool ok = export_lean4_certificates(g, "verify_lean");
        printf("  Export status: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    printf("\n=========================================================================\n");
    if (failures == 0) {
        printf("[PASS] ALL Phase 4 multi-arch, FlashAttention-2, RMSNorm+SwiGLU & Lean export tests passed!\n");
        return 0;
    } else {
        printf("[FAIL] %d Phase 4 test(s) failed!\n", failures);
        return 1;
    }
}
