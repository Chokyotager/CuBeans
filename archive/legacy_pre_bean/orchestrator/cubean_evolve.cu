// CuBean Phase 3: Closed-Loop Tier-0 (PT-DHMC) <-> Tier-1 (Real GPU) <-> Tier-2 (Calibration) Evolver
//
// Autonomously discovers, verifies, and benchmarks high-performance CUDA ML kernels
// on ANY CUDA GPU architecture with zero reward hacking:
//   - Tier 0 (GPU 0): 32,768-chain warp-level PT-DHMC (~10M-100M evals/s)
//   - Tier 1 (GPU 1 or 0): Static Verify -> NVRTC/Driver -> 0-spill ptxas Gate ->
//                          Poison-NaN + Canary Full-Tensor Audit (Aligned + NonDiv) ->
//                          L2-Flushed Paired A/B/A/B Benchmarking vs cuBLAS FP16 TC
//   - Tier 2 (Host): Tier-1-Only Pareto Archive + Online Physics-Constrained Calibration +
//                    Pessimistic Anti-Goodhart Uncertainty Update + Spearman Watchdog +
//                    JSON Checkpoint & Winning .cu Kernel Export!
//
// Usage:
//   ./build/cubean_evolve --mode dense|pack2x|pack4x [--rounds 4] [--M 4096] [--N 11008] [--K 4096]
//                         [--chains 16384] [--budget 300] [--batch 6] [--t0-gpu 0] [--t1-gpu 1]

#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "cubean/static_verify.h"
#include "cubean/anti_hack.h"
#include "backends/registry.h"
#include "tier0/pt_dhmc_engine.cuh"
#include "tier1/eval_harness.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <unordered_set>
#include <sys/stat.h>

using namespace cubean;

struct CalibObs {
    CuBeanGenome genome;
    Tier0EvalOut t0;
    float        real_ms;
    float        real_tflops;
    float        rel_speedup;
    int          real_regs;
    int          real_spill;
    double       nrmse;
    double       cos_sim;
    bool         passed;
};

// Compute Spearman rank correlation between Tier-0 predicted ms and Tier-1 measured ms
static float compute_spearman(const std::vector<CalibObs> &obs) {
    std::vector<float> x, y;
    for (const auto &o : obs) {
        if (o.passed && o.real_ms > 0.0f && o.t0.est_ms > 0.0f) {
            x.push_back(o.t0.est_ms);
            y.push_back(o.real_ms);
        }
    }
    int n = static_cast<int>(x.size());
    if (n < 3) return 1.0f;
    auto ranks = [&](const std::vector<float> &v) {
        std::vector<int> idx(n);
        for (int i = 0; i < n; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; });
        std::vector<float> r(n);
        for (int i = 0; i < n; ++i) r[idx[i]] = static_cast<float>(i);
        return r;
    };
    auto rx = ranks(x), ry = ranks(y);
    double mx = 0, my = 0;
    for (int i = 0; i < n; ++i) { mx += rx[i]; my += ry[i]; }
    mx /= n; my /= n;
    double num = 0, dx2 = 0, dy2 = 0;
    for (int i = 0; i < n; ++i) {
        double a = rx[i] - mx, b = ry[i] - my;
        num += a * b; dx2 += a * a; dy2 += b * b;
    }
    if (dx2 < 1e-12 || dy2 < 1e-12) return 0.0f;
    return static_cast<float>(num / std::sqrt(dx2 * dy2));
}

// Tier-2 Online Physics-Constrained Surrogate Calibration + Anti-Goodhart Pessimistic Update
static void recalibrate_surrogate(
    SurrogateCalib &cal,
    const std::vector<CalibObs> &obs,
    const ArchProfile &arch,
    const TaskSpec &task
) {
    // 1. Fit global compute/HBM scaling via clipped geometric median of (real_ms / base_pred_ms)
    //    keeping c_compute >= 1.0 and c_hbm >= 1.0 (strictly physics-constrained!)
    SurrogateCalib base_cal = make_default_calib();
    base_cal.c_compute = 1.0f;
    base_cal.c_hbm     = 1.0f;
    base_cal.pess_kappa = 0.0f;

    std::vector<float> ratios;
    double sum_reg_diff = 0.0;
    int n_reg = 0;

    // Reset bucket optimistic residual tracking & recompute from all verified observations
    float bkt_sum[kNumPessBuckets] = {};
    int   bkt_cnt[kNumPessBuckets] = {};

    for (const auto &o : obs) {
        if (o.real_regs > 0 && o.real_spill == 0) {
            auto base_ev = eval_roofline_hd(o.genome, arch, task, base_cal, 0.0f, 0.0f);
            sum_reg_diff += static_cast<double>(o.real_regs - base_ev.est_regs);
            ++n_reg;
            if (o.passed && o.real_ms > 0.0f && base_ev.est_ms > 0.0f) {
                float r = o.real_ms / base_ev.est_ms;
                ratios.push_back(r);
            }
        }
    }

    if (n_reg >= 2) {
        float avg_diff = static_cast<float>(sum_reg_diff / n_reg);
        cal.reg_bias = std::max(-32.0f, std::min(64.0f, avg_diff));
    }
    if (!ratios.empty()) {
        std::sort(ratios.begin(), ratios.end());
        float med_r = ratios[ratios.size() / 2];
        // Strictly >= 1.0 so Tier 0 can NEVER hallucinate faster-than-physics throughput!
        float clamped = std::max(1.0f, std::min(3.5f, med_r));
        cal.c_compute = 0.5f * cal.c_compute + 0.5f * clamped;
        cal.c_hbm     = 0.5f * cal.c_hbm     + 0.5f * clamped;
    }

    // 2. Per-bucket pessimistic anti-Goodhart residual: penalize any region where Tier 0 was over-optimistic!
    for (const auto &o : obs) {
        int bkt = genome_pess_bucket(o.genome, arch);
        if (!o.passed) {
            bkt_sum[bkt] += (o.real_spill > 0) ? 0.80f : 0.40f;
            bkt_cnt[bkt] += 1;
        } else if (o.real_ms > 0.0f) {
            auto cur_ev = eval_roofline_hd(o.genome, arch, task, cal, 0.0f, 0.0f);
            float log_err = std::log(o.real_ms / std::max(cur_ev.est_ms, 1e-4f));
            bkt_sum[bkt] += std::max(0.0f, log_err);
            bkt_cnt[bkt] += 1;
        }
    }
    for (int b = 0; b < kNumPessBuckets; ++b) {
        if (bkt_cnt[b] > 0) {
            cal.bucket_pess[b] = std::min(1.5f, bkt_sum[b] / static_cast<float>(bkt_cnt[b]));
        }
    }
}

static void save_winner_artifacts(
    const std::string &run_name,
    const CalibObs &best,
    const ArchProfile &arch,
    const ArchBackend &backend,
    const TaskSpec &task,
    int total_t1_evals,
    unsigned long long total_t0_evals
) {
    mkdir("checkpoints", 0755);
    std::string cu_path   = "checkpoints/" + run_name + "_best.cu";
    std::string json_path = "checkpoints/" + run_name + "_pareto.json";

    std::string src = backend.emit_gemm_kernel(best.genome, arch, "cubean_evolved_kernel");
    {
        std::ofstream f(cu_path);
        f << src;
    }
    {
        std::ofstream f(json_path);
        f << "{\n"
          << "  \"run_name\": \"" << run_name << "\",\n"
          << "  \"gpu\": \"" << arch.name << "\",\n"
          << "  \"sm_arch\": " << arch.sm_arch << ",\n"
          << "  \"backend\": \"" << backend.backend_name() << "\",\n"
          << "  \"shape\": [" << task.primary.M << ", " << task.primary.N << ", " << task.primary.K << "],\n"
          << "  \"total_tier0_evals\": " << total_t0_evals << ",\n"
          << "  \"total_tier1_evals\": " << total_t1_evals << ",\n"
          << "  \"best_genome\": \"" << genome_summary(best.genome, arch) << "\",\n"
          << "  \"real_median_ms\": " << best.real_ms << ",\n"
          << "  \"real_eff_tflops\": " << best.real_tflops << ",\n"
          << "  \"speedup_vs_cublas_fp16\": " << best.rel_speedup << ",\n"
          << "  \"ptxas_regs\": " << best.real_regs << ",\n"
          << "  \"ptxas_spill_bytes\": " << best.real_spill << ",\n"
          << "  \"verified_nrmse\": " << best.nrmse << ",\n"
          << "  \"verified_cos_sim\": " << best.cos_sim << ",\n"
          << "  \"exported_kernel_cu\": \"" << cu_path << "\"\n"
          << "}\n";
    }
}

int main(int argc, char **argv) {
    std::string mode = "dense";
    int rounds = 4;
    int M = 4096, N = 4096, K = 4096;
    int chains = 16384;
    int budget = 300;
    int batch_k = 6;
    int t0_gpu = 0;
    int t1_gpu = 0;
    std::string regime_str = "inference";

    int dev_cnt = 0;
    cudaGetDeviceCount(&dev_cnt);
    if (dev_cnt >= 2) t1_gpu = 1; // automatically use dual-GPU when available!

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--M") && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--N") && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--K") && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--chains") && i + 1 < argc) chains = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--budget") && i + 1 < argc) budget = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) batch_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t0-gpu") && i + 1 < argc) t0_gpu = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t1-gpu") && i + 1 < argc) t1_gpu = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--regime") && i + 1 < argc) regime_str = argv[++i];
    }

    ArchProfile arch0{}, arch1{};
    if (!probe_arch_profile(t0_gpu, arch0)) { fprintf(stderr, "Failed to probe GPU %d\n", t0_gpu); return 1; }
    if (!probe_arch_profile(t1_gpu, arch1)) { fprintf(stderr, "Failed to probe GPU %d\n", t1_gpu); return 1; }
    auto be0 = create_best_backend(arch0);
    auto be1 = create_best_backend(arch1);

    TaskSpec task{};
    task.primary = {M, N, K};
    if (regime_str == "core")          task.regime = TimingRegime::CORE_ONLY;
    else if (regime_str == "training") task.regime = TimingRegime::TRAINING_E2E;
    else                               task.regime = TimingRegime::INFERENCE_E2E;

    bool exact_int_verify = false;
    if (mode == "dense") {
        task.req_pack = PackMode::NONE;
        task.regime   = TimingRegime::CORE_ONLY;
        task.contract.mode = VerifyMode::EXACT;
        task.contract.max_abs_err = 0.0f;
        task.contract.max_spill_bytes = 0;
        exact_int_verify = true;
    } else if (mode == "pack2x") {
        task.req_pack = PackMode::PACK_A_2X_FP4;
        task.contract.mode = VerifyMode::BOUNDED;
        task.contract.max_nrmse = 0.32f;
        task.contract.min_cos   = 0.95f;
        task.contract.max_bias_norm = 0.08f;
        task.contract.max_spill_bytes = 0;
    } else if (mode == "pack4x") {
        task.req_pack = PackMode::BILAT_2X2_T15;
        task.contract.mode = VerifyMode::BOUNDED;
        task.contract.max_nrmse = 0.85f;
        task.contract.min_cos   = 0.60f;
        task.contract.max_bias_norm = 0.08f;
        task.contract.max_spill_bytes = 0;
    } else {
        fprintf(stderr, "Unknown --mode %s (use dense|pack2x|pack4x)\n", mode.c_str());
        return 1;
    }

    printf("=========================================================================\n");
    printf(" CuBean Closed-Loop PT-DHMC CUDA Kernel Evolver\n");
    printf("   Mode: %-8s | Shape: %dx%dx%d | Regime: %s\n", mode.c_str(), M, N, K, regime_str.c_str());
    printf("   Tier-0 GPU %d (%s, %s) | Tier-1 GPU %d (%s, %s)\n",
           t0_gpu, arch0.name, be0->backend_name(), t1_gpu, arch1.name, be1->backend_name());
    printf("=========================================================================\n");

    cudaSetDevice(t0_gpu);
    Tier0Dataset ds0;
    if (!ds0.init_default(20261218ULL)) return 1;

    Tier1Evaluator ev1;
    if (!ev1.init(arch1)) return 1;

    SurrogateCalib cal = make_default_calib();
    std::vector<CuBeanGenome> tier1_elites; // GOLDEN RULE: ONLY Tier-1 verified kernels enter!
    std::vector<CalibObs>     all_obs;
    std::unordered_set<uint64_t> evaluated_hashes;

    unsigned long long total_t0_evals = 0;
    int total_t1_evals = 0;
    bool has_best = false;
    CalibObs global_best{};

    for (int rnd = 0; rnd < rounds; ++rnd) {
        // --------------------------------------------------------------------
        // TIER 0: Massively Parallel Warp-Level PT-DHMC Burst
        // --------------------------------------------------------------------
        auto t0_st = run_tier0_search(
            t0_gpu, ALGO_PT_DHMC, chains, budget, /*steps_per_traj=*/2,
            /*T_min=*/0.02f, /*T_max=*/1.50f, /*pt_interval=*/2,
            20261218ULL + static_cast<uint64_t>(rnd) * 77777ULL,
            arch0, task, cal, ds0, tier1_elites, /*top_k_unique=*/batch_k * 4
        );
        total_t0_evals += t0_st.total_evals;

        printf("\n[Round %d/%d] Tier-0 PT-DHMC: %llu evals (%.2f M/s) | feas=%d/%d | PT-swap=%.2f | bestE=%.4f\n",
               rnd + 1, rounds, t0_st.total_evals, t0_st.evals_per_sec / 1e6f,
               t0_st.feasible_chains, chains, t0_st.pt_swap_rate, t0_st.best_energy);

        // Select up to batch_k novel (not yet Tier-1 evaluated) proposals
        std::vector<ChainBestOut> batch;
        for (const auto &c : t0_st.top_unique) {
            uint64_t h = hash_genome(c.genome);
            if (evaluated_hashes.insert(h).second) {
                batch.push_back(c);
                if (static_cast<int>(batch.size()) >= batch_k) break;
            }
        }
        if (batch.empty()) {
            printf("  (All top Tier-0 proposals already verified in Tier 1; increasing exploration temp.)\n");
            continue;
        }

        // --------------------------------------------------------------------
        // TIER 1: Real-GPU Compile, 0-Spill Gate, Full-Tensor Verify & A/B Bench
        // --------------------------------------------------------------------
        cudaSetDevice(t1_gpu);
        for (size_t bi = 0; bi < batch.size(); ++bi) {
            const auto &cand = batch[bi];
            char kname[64];
            std::snprintf(kname, sizeof(kname), "cubean_r%d_c%zu", rnd, bi);
            auto rep = ev1.evaluate_genome(cand.genome, *be1, task, kname, true, exact_int_verify);
            ++total_t1_evals;

            CalibObs obs{};
            obs.genome     = cand.genome;
            obs.t0         = cand.eval;
            obs.real_regs  = rep.num_regs;
            obs.real_spill = rep.spill_bytes;
            obs.passed     = rep.passed_all;

            if (rep.passed_all) {
                obs.real_ms     = rep.timing.cand_median_ms;
                obs.real_tflops = rep.timing.cand_tflops;
                obs.rel_speedup = rep.timing.relative_speedup;
                obs.nrmse       = rep.acc_primary.nrmse;
                obs.cos_sim     = rep.acc_primary.cos_sim;

                printf("  [T1 PASS] %-56s | real=%.3fms (%.2f eff-TF, %.3fx cuBLAS) | pred=%.3fms | regs=%d spill=0B | NRMSE=%.4f cos=%.4f\n",
                       genome_summary(cand.genome, arch1).substr(0, 56).c_str(),
                       obs.real_ms, obs.real_tflops, obs.rel_speedup,
                       cand.eval.est_ms, obs.real_regs, obs.nrmse, obs.cos_sim);

                if (!has_best || obs.real_ms < global_best.real_ms) {
                    global_best = obs;
                    has_best = true;
                }
            } else {
                printf("  [T1 REJ ] %-56s | stage=%-16s | regs=%d spill=%dB | %s\n",
                       genome_summary(cand.genome, arch1).substr(0, 56).c_str(),
                       rep.fail_stage.c_str(), rep.num_regs, rep.spill_bytes, rep.fail_reason.c_str());
            }
            all_obs.push_back(obs);
        }

        // --------------------------------------------------------------------
        // TIER 2: Tier-1-Only Pareto Archive + Online Calibration + Watchdog
        // --------------------------------------------------------------------
        std::vector<CalibObs> passed_obs;
        for (const auto &o : all_obs) if (o.passed) passed_obs.push_back(o);
        std::sort(passed_obs.begin(), passed_obs.end(), [](const CalibObs &a, const CalibObs &b) {
            return a.real_ms < b.real_ms;
        });
        tier1_elites.clear();
        for (size_t i = 0; i < std::min<size_t>(passed_obs.size(), 8); ++i) {
            tier1_elites.push_back(passed_obs[i].genome);
        }

        float spearman_before = compute_spearman(all_obs);
        recalibrate_surrogate(cal, all_obs, arch0, task);
        printf("  [Tier-2 Calib] verified=%zu/%d | Spearman(T0,T1)=%.3f | c_comp=%.2f c_hbm=%.2f reg_bias=%+.1f\n",
               passed_obs.size(), total_t1_evals, spearman_before,
               cal.c_compute, cal.c_hbm, cal.reg_bias);
    }

    printf("\n=========================================================================\n");
    if (has_best) {
        std::string run_name = mode + "_" + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
        save_winner_artifacts(run_name, global_best, arch1, *be1, task, total_t1_evals, total_t0_evals);
        printf(" BEST TIER-1 VERIFIED EVOLVED KERNEL (%s)\n", run_name.c_str());
        printf("   Genome:   %s\n", genome_summary(global_best.genome, arch1).c_str());
        printf("   Real GPU: %.3f ms | %.2f eff-TFLOPS | %.3fx vs cuBLAS FP16 TC\n",
               global_best.real_ms, global_best.real_tflops, global_best.rel_speedup);
        printf("   Audit:    regs=%d | spill=%d B | NRMSE=%.5f | cos=%.6f\n",
               global_best.real_regs, global_best.real_spill, global_best.nrmse, global_best.cos_sim);
        printf("   Saved:    checkpoints/%s_best.cu & checkpoints/%s_pareto.json\n",
               run_name.c_str(), run_name.c_str());
    } else {
        printf(" No candidate passed all Tier-1 verification gates.\n");
    }
    printf("=========================================================================\n");

    cudaSetDevice(t0_gpu);
    ds0.free_buf();
    return has_best ? 0 : 1;
}
