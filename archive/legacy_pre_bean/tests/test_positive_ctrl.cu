// CuBean Phase 1 Test 2: Positive Control Suite (Real-GPU NVRTC/PTX Verification & Benchmarks)
//
// Proves that hand-encoded CuBean genomes compile via NVRTC + Driver API with 0-byte spills,
// pass 100% full-tensor Poison-NaN + Canary verification on BOTH aligned and non-divisible shapes,
// and achieve high real GPU throughput under L2-flushed paired A/B benchmarking vs cuBLAS FP16 TC:
//   1. Portable GenericWmmaBackend Dense FP16 GEMM (runs on ANY SM >= 70)
//   2. Specialized ArchBackend Dense FP16 GEMM (Volta PTX HMMA.884 on sm_70)
//   3. ReverseBean 2x Packed FP4 (K_DEC=32 exact int self-test + K_DEC=128 96KB SPLIT_SMEM_50 FFN bench)
//   4. ReverseBean 4x Bilateral Ternary (K_DEC=16 beta=33 exact self-test + K_DEC=64 beta=45 FFN bench)

#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "cubean/static_verify.h"
#include "cubean/anti_hack.h"
#include "backends/registry.h"
#include "tier1/eval_harness.h"
#include <cstdio>
#include <cstdlib>

using namespace cubean;

static void print_report(const char *label, const Tier1EvalReport &r, const CuBeanGenome &g, const ArchProfile &arch) {
    printf("\n--- [%s] ---\n", label);
    printf("  Genome:   %s\n", genome_summary(g, arch).c_str());
    if (!r.passed_all) {
        printf("  STATUS:   FAIL at stage=%s reason=%s\n", r.fail_stage.c_str(), r.fail_reason.c_str());
        return;
    }
    printf("  Compile:  %.1f ms | ptxas regs=%d | spill=%d B | smem=%d B\n",
           r.compile_ms, r.num_regs, r.spill_bytes, r.smem_bytes);
    printf("  Aligned:  max_abs=%.6g | NRMSE=%.5f | cos=%.6f | bias=%.5f | nan=%d | canary=%d\n",
           r.acc_primary.max_abs_err, r.acc_primary.nrmse, r.acc_primary.cos_sim,
           r.acc_primary.bias_norm, r.acc_primary.nan_inf_count, r.acc_primary.canary_corrupted);
    printf("  NonDiv:   max_abs=%.6g | NRMSE=%.5f | cos=%.6f | bias=%.5f | nan=%d | canary=%d\n",
           r.acc_nondiv.max_abs_err, r.acc_nondiv.nrmse, r.acc_nondiv.cos_sim,
           r.acc_nondiv.bias_norm, r.acc_nondiv.nan_inf_count, r.acc_nondiv.canary_corrupted);
    if (r.timing.ok) {
        printf("  PairedAB: cand=%.3f ms (%.2f eff-TF) vs cuBLAS=%.3f ms (%.2f TF) => %.3fx\n",
               r.timing.cand_median_ms, r.timing.cand_tflops,
               r.timing.ref_median_ms, r.timing.ref_tflops, r.timing.relative_speedup);
    }
    printf("  STATUS:   PASS\n");
}

int main() {
    ArchProfile prof{};
    if (!probe_arch_profile(0, prof)) {
        fprintf(stderr, "Failed to probe GPU 0\n");
        return 1;
    }

    int failures = 0;

    // ========================================================================
    // Control 1: Portable GenericWmmaBackend Dense FP16 (works on ANY SM >= 70)
    // ========================================================================
    {
        ArchProfile p_gen = prof;
        auto be_gen = create_backend_by_name("generic_wmma", p_gen);
        Tier1Evaluator ev;
        ev.init(p_gen);

        CuBeanGenome g = make_default_genome(0);
        // 128x128x32: atom=16x16x16, rep=(4,2,2)->WM=64,WN=32,BK=32, warps=(2,4)->BM=128,BN=128
        g.tile.rep_m_idx = 2; g.tile.rep_n_idx = 1; g.tile.rep_k_idx = 1;
        g.tile.wg_m_idx  = 1; g.tile.wg_n_idx  = 2;
        g.tile.stages_idx = 0; // 1 stage
        g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);

        TaskSpec task{};
        task.req_pack = PackMode::NONE;
        task.contract.mode = VerifyMode::EXACT;
        task.contract.max_abs_err = 0.0f; // EXACT integer inputs -> bit-exact 0.0 error!
        task.contract.max_spill_bytes = 0;
        task.primary = {2048, 2048, 2048};

        auto rep = ev.evaluate_genome(g, *be_gen, task, "ctrl1_generic_wmma_fp16", true, /*exact_int=*/true);
        print_report("Control 1: Portable GenericWmmaBackend FP16", rep, g, p_gen);
        if (!rep.passed_all) ++failures;
    }

    // ========================================================================
    // Controls 2–4: Specialized Best Backend (Sm70VoltaBackend on sm_70)
    // ========================================================================
    ArchProfile p_best = prof;
    auto be_best = create_best_backend(p_best);
    Tier1Evaluator ev;
    ev.init(p_best);

    // Control 2: Dense FP16 PTX HMMA.884 (128x128x32, 2x4 warps, 0 spills)
    {
        CuBeanGenome g = make_default_genome(0);
        g.tile.rep_m_idx = 2; // 4 -> WM=64
        g.tile.rep_n_idx = 1; // 2 -> WN=32
        g.tile.rep_k_idx = (p_best.atoms[0].k == 4) ? 3 : 1; // BK=32
        g.tile.wg_m_idx  = 1; // 2 warps -> BM=128
        g.tile.wg_n_idx  = 2; // 4 warps -> BN=128
        g.tile.stages_idx = 1; // double-buffered
        g.tile.cta_swizzle = 3; // swz8
        g.tile.swz_B = 3; g.tile.swz_M = 3; g.tile.swz_S = 3;
        g.sched.mma_order = 2; // snake_m
        g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);

        TaskSpec task{};
        task.req_pack = PackMode::NONE;
        task.contract.mode = VerifyMode::EXACT;
        task.contract.max_abs_err = 0.0f;
        task.contract.max_spill_bytes = 0;
        task.primary = {4096, 4096, 4096};

        auto rep = ev.evaluate_genome(g, *be_best, task, "ctrl2_best_dense_fp16", true, /*exact_int=*/true);
        print_report("Control 2: BestBackend Dense FP16 (4096^3)", rep, g, p_best);
        if (!rep.passed_all) ++failures;
    }

    // Control 3a & 3b: ReverseBean 2x Packed FP4 with 96KB SPLIT_SMEM_50 (if native PTX backend)
    if (std::string(be_best->backend_name()) == "sm70_volta") {
        // 3a: Exactness self-test (K_DEC=32, beta=512, exact integer inputs -> 0.000000 max_abs_err!)
        {
            CuBeanGenome g = make_default_genome(0);
            g.tile.rep_m_idx = 2; // WM=64
            g.tile.rep_n_idx = 1; // WN=32
            g.tile.rep_k_idx = 3; // BK=32
            g.tile.wg_m_idx  = 1; // 2 -> BM_P=128 (256 unpacked!)
            g.tile.wg_n_idx  = 2; // 4 -> BN_P=128
            g.tile.k_dec_idx = 1; // K_DEC=32
            g.tile.accum_placement = 1; // SPLIT_SMEM_50 (96 KB exact!)
            g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::PACK_A_2X_FP4);
            g.pre.hdr.grid_mode = 1;
            g.pre.hdr.beta_a_idx = 3; // 512

            TaskSpec task{};
            task.req_pack = PackMode::PACK_A_2X_FP4;
            task.contract.mode = VerifyMode::EXACT;
            task.contract.max_abs_err = 0.0f;
            task.contract.max_spill_bytes = 0;
            task.primary = {256, 256, 128};

            auto rep = ev.evaluate_genome(g, *be_best, task, "ctrl3a_2x_fp4_exact", false, /*exact_int=*/true);
            print_report("Control 3a: ReverseBean 2x FP4 96KB-SplitSMEM (EXACT 0.0)", rep, g, p_best);
            if (!rep.passed_all) ++failures;
        }

        // 3b: Real LLM FFN 4096x11008x4096 Benchmark (K_DEC=128, beta=640, grid=1, BOUNDED vs unquantized FP32!)
        {
            CuBeanGenome g = make_default_genome(0);
            g.tile.rep_m_idx = 2; g.tile.rep_n_idx = 1; g.tile.rep_k_idx = 3;
            g.tile.wg_m_idx  = 1; g.tile.wg_n_idx  = 2;
            g.tile.k_dec_idx = 3; // K_DEC=128
            g.tile.accum_placement = 1; // SPLIT_SMEM_50 (96 KB!)
            g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::PACK_A_2X_FP4);
            g.pre.hdr.grid_mode = 1; // tail-compressed {0..10}
            g.pre.hdr.beta_a_idx = 4; // 640
            g.pre.hdr.clip_idx   = 6; // 1.185

            TaskSpec task{};
            task.req_pack = PackMode::PACK_A_2X_FP4;
            task.regime   = TimingRegime::INFERENCE_E2E; // includes online encA pack timing!
            task.contract.mode = VerifyMode::BOUNDED;
            task.contract.max_nrmse = 0.35f;
            task.contract.min_cos   = 0.94f;
            task.contract.max_bias_norm = 0.08f;
            task.contract.max_spill_bytes = 0;
            task.primary = {4096, 11008, 4096};

            auto rep = ev.evaluate_genome(g, *be_best, task, "ctrl3b_2x_fp4_ffn", true, /*exact_int=*/false);
            print_report("Control 3b: ReverseBean 2x FP4 96KB-SplitSMEM (LLM FFN Inference E2E)", rep, g, p_best);
            if (!rep.passed_all) ++failures;
        }

        // Control 4a: ReverseBean 4x Bilateral Ternary EXACT self-test (K_DEC=16, BK=16, beta=33 -> 0.0!)
        {
            CuBeanGenome g = make_default_genome(0);
            g.tile.rep_m_idx = 1; // WM=32 (2 tiles)
            g.tile.rep_n_idx = 1; // WN=32 (2 tiles) -> 4 tiles/warp, 5 accum sets = 160 regs -> 0 spills!
            g.tile.rep_k_idx = 2; // BK=16
            g.tile.wg_m_idx  = 2; // 4 warps -> BM_P=128 (256 unpacked!)
            g.tile.wg_n_idx  = 1; // 2 warps -> BN_P=64  (128 unpacked!)
            g.tile.k_dec_idx = 0; // K_DEC=16
            g.tile.accum_placement = 0; // ALL_REG
            g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::BILAT_2X2_T15);
            g.pre.hdr.grid_mode = 2;
            g.pre.hdr.beta_a_idx = 3; // beta=33 (mathematically exact for K_DEC=16!)

            TaskSpec task{};
            task.req_pack = PackMode::BILAT_2X2_T15;
            task.contract.mode = VerifyMode::EXACT;
            task.contract.max_abs_err = 0.0f;
            task.contract.max_spill_bytes = 0;
            task.primary = {256, 256, 128};

            auto rep = ev.evaluate_genome(g, *be_best, task, "ctrl4a_4x_tern_exact", false, /*exact_int=*/true);
            print_report("Control 4a: ReverseBean 4x Bilateral Ternary K_DEC=16 beta=33 (EXACT 0.0)", rep, g, p_best);
            if (!rep.passed_all) ++failures;
        }

        // Control 4b: ReverseBean 4x Bilateral Ternary LLM FFN (K_DEC=64, BK=32, beta=45, Inference E2E!)
        {
            CuBeanGenome g = make_default_genome(0);
            g.tile.rep_m_idx = 1; g.tile.rep_n_idx = 1; g.tile.rep_k_idx = 3; // BK=32
            g.tile.wg_m_idx  = 2; g.tile.wg_n_idx  = 1; // 256x128 unpacked
            g.tile.k_dec_idx = 2; // K_DEC=64
            g.tile.accum_placement = 0; // ALL_REG
            g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::BILAT_2X2_T15);
            g.pre.hdr.grid_mode = 2;
            g.pre.hdr.beta_a_idx = 5; // beta=45

            TaskSpec task{};
            task.req_pack = PackMode::BILAT_2X2_T15;
            task.regime   = TimingRegime::INFERENCE_E2E; // includes online activation ternary packing!
            task.contract.mode = VerifyMode::BOUNDED;
            // W1.58 x A1.58 bilateral ternary vs unquantized Gaussian+3.5x-outlier FP32
            // has theoretical exact-ternary cosine ~0.80^2 = 0.64 and NRMSE ~0.82
            task.contract.max_nrmse = 0.85f;
            task.contract.min_cos   = 0.60f;
            task.contract.max_bias_norm = 0.08f;
            task.contract.max_spill_bytes = 0;
            task.primary = {4096, 11008, 4096};

            auto rep = ev.evaluate_genome(g, *be_best, task, "ctrl4b_4x_tern_ffn", true, /*exact_int=*/false);
            print_report("Control 4b: ReverseBean 4x Bilateral Ternary (LLM FFN Inference E2E)", rep, g, p_best);
            if (!rep.passed_all) ++failures;
        }
    }

    printf("\n============================================\n");
    if (failures == 0) {
        printf("[PASS] ALL positive controls passed with 0 spills & verified accuracy!\n");
        return 0;
    } else {
        printf("[FAIL] %d positive control(s) failed!\n", failures);
        return 1;
    }
}
