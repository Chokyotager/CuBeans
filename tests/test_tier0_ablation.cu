// CuBean Phase 2: Matched-Budget Tier-0 Search Algorithm Ablation
//
// Compares on identical evaluation budgets on GPU 0:
//   0. Random Search
//   1. Metropolis-Hastings (T = 0.08)
//   2. DHMC (2 sweeps/traj, Laplace momentum, boundary reflection, T = 0.08)
//   3. PT-DHMC (32-lane warp-level Parallel Tempering, T in [0.02, 1.50], pt_interval = 2)
//
// Tests BOTH Dense FP16 GEMM (pure schedule/tile/swizzle manifold) and
// ReverseBean 2x Packed FP4 (coupled tile + SPLIT_SMEM_50 + K_DEC + beta + clip + grid)!

#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "backends/registry.h"
#include "tier0/pt_dhmc_engine.cuh"
#include <cstdio>

using namespace cubean;

static void run_ablation_suite(
    const char *label,
    const ArchProfile &arch,
    const TaskSpec &task,
    const Tier0Dataset &ds,
    int chains,
    int budget_per_chain
) {
    printf("\n=== Matched-Budget Ablation: %s (chains=%d, budget/chain=%d) ===\n",
           label, chains, budget_per_chain);
    SurrogateCalib cal = make_default_calib();
    std::vector<CuBeanGenome> no_elites; // pure cold-start comparison!

    const char *names[4] = {"Random     ", "Metropolis ", "DHMC       ", "PT-DHMC    "};
    for (int a = 0; a < 4; ++a) {
        auto st = run_tier0_search(
            0, static_cast<SearchAlgo>(a), chains, budget_per_chain,
            /*steps_per_traj=*/2, /*T_min=*/0.02f, /*T_max=*/1.50f, /*pt_interval=*/2,
            /*seed=*/20261218ULL + static_cast<uint64_t>(a) * 999ULL,
            arch, task, cal, ds, no_elites, 5
        );
        printf("  %s | evals=%9llu (%6.2f M/s) | feas=%5d/%d | swap=%.2f | bestE=%.4f",
               names[a], st.total_evals, st.evals_per_sec / 1e6f,
               st.feasible_chains, chains, st.pt_swap_rate, st.best_energy);
        if (!st.top_unique.empty()) {
            const auto &b = st.top_unique[0];
            printf(" | best=%.1f TF (%.2fms, smem=%dB, reg=%d, acc=%d)",
                   b.eval.est_tflops, b.eval.est_ms, b.eval.est_smem, b.eval.est_regs,
                   (int)b.genome.tile.accum_placement);
        }
        printf("\n");
    }
}

int main() {
    ArchProfile arch{};
    if (!probe_arch_profile(0, arch)) return 1;
    auto be = create_best_backend(arch);
    Tier0Dataset ds;
    if (!ds.init_default()) return 1;

    // Task 1: Dense FP16 GEMM (4096^3) — pure GPU schedule/tile optimization (~100M+ evals/s!)
    {
        TaskSpec task{};
        task.req_pack = PackMode::NONE;
        task.contract.mode = VerifyMode::EXACT;
        task.primary = {4096, 4096, 4096};
        run_ablation_suite("Dense FP16 GEMM 4096^3", arch, task, ds, /*chains=*/32768, /*budget=*/400);
    }

    // Task 2: 2x Packed FP4 LLM FFN (4096x11008x4096) — joint schedule + 96KB split-SMEM + K_DEC + beta + clip!
    {
        TaskSpec task{};
        task.req_pack = PackMode::PACK_A_2X_FP4;
        task.regime   = TimingRegime::INFERENCE_E2E;
        task.contract.mode = VerifyMode::BOUNDED;
        task.contract.max_nrmse = 0.25f;
        task.contract.min_cos   = 0.96f;
        task.primary = {4096, 11008, 4096};
        run_ablation_suite("2x Packed FP4 FFN 4096x11008x4096", arch, task, ds, /*chains=*/4096, /*budget=*/160);
    }

    ds.free_buf();
    printf("\n[PASS] Tier-0 ablation completed!\n");
    return 0;
}
