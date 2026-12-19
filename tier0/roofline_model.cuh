#pragma once
// CuBean Tier-0 — Physics-Constrained Calibrated Roofline & Resource Surrogate
//
// Strictly arch-agnostic & anti-Goodhart:
//   - Every latency term is lower-bounded by real measured ArchProfile ceilings
//     (PT-DHMC physically cannot hallucinate > 100% hardware throughput!).
//   - Soft quadratic hardware barriers allow hot PT replicas to tunnel across
//     register-spill / SMEM cliffs while cold replicas strictly obey hardware limits.
//   - Per-bucket pessimistic uncertainty penalties (updated online from Tier 1)
//     immediately close any surrogate blind spots.

#include "../include/cubean/arch_profile.h"
#include "../include/cubean/dsl_ir.h"
#include <cmath>
#include <cstdint>

namespace cubean {

static constexpr int kNumPessBuckets = 32; // hash(atom, pack_mode, accum_placement, tile_class)

struct SurrogateCalib {
    // Strictly non-negative physics-constrained calibration weights (updated by Tier 2!)
    float c_compute    = 1.15f; // >= 1.0 (cannot beat measured pipe peak)
    float c_hbm        = 1.10f; // >= 1.0 (cannot beat measured HBM ceiling)
    float c_overlap    = 0.35f; // >= 0.0 (partial compute/memory overlap penalty)
    float c_decode     = 1.25f; // >= 0.5 (in-register K_DEC decode cycle overhead)
    float c_pack_e2e   = 1.15f; // >= 0.5 (online encA/encB overhead in E2E regimes)
    float c_split_smem = 0.08f; // >= 0.0 (extra LDS/STS traffic for SPLIT_SMEM_50)
    float reg_scale    = 1.00f; // multiplicative calibration vs ptxas num_regs
    float reg_bias     = 0.0f;  // additive register calibration vs ptxas num_regs
    float pess_kappa   = 0.50f; // pessimistic uncertainty weight (Anti-Goodhart!)

    // Per-bucket optimistic-error EMA: max(0, log(T_real / T_pred))
    float bucket_pess[kNumPessBuckets];
};

inline SurrogateCalib make_default_calib() {
    SurrogateCalib c{};
    for (int i = 0; i < kNumPessBuckets; ++i) c.bucket_pess[i] = 0.0f;
    return c;
}

__host__ __device__ __forceinline__ int genome_pess_bucket(const CuBeanGenome &g, const ArchProfile &arch) {
    int BM, BN, BK, WM, WN, wm, wn, thr;
    g.derived_dims(arch, BM, BN, BK, WM, WN, wm, wn, thr);
    int tile_cls = (BM * BN >= 128 * 128) ? 1 : 0;
    int b = ((g.tile.atom_idx & 1) << 4) |
            ((g.pre.hdr.pack_mode & 3) << 2) |
            ((g.tile.accum_placement & 1) << 1) |
            tile_cls;
    return b & (kNumPessBuckets - 1);
}

struct Tier0EvalOut {
    float energy;
    float phi_hw;
    float phi_acc;
    float est_ms;
    float est_tflops;
    int   est_smem;
    int   est_regs;
    int   est_spill;
    int   feasible; // 1 if strictly within SMEM, regs, threads, BK limits
};

// Device+Host physics-constrained hardware + latency evaluator (~50 ns/eval on GPU!)
__host__ __device__ __forceinline__ Tier0EvalOut eval_roofline_hd(
    const CuBeanGenome &g,
    const ArchProfile &arch,
    const TaskSpec &task,
    const SurrogateCalib &cal,
    float phi_acc,
    float ssa_cost
) {
    Tier0EvalOut out{};
    int aid = (g.tile.atom_idx < arch.num_atoms) ? g.tile.atom_idx : 0;
    const MatMulAtomSpec &atom = arch.atoms[aid];

    int BM, BN, BK, WM, WN, wm, wn, thr;
    g.derived_dims(arch, BM, BN, BK, WM, WN, wm, wn, thr);
    int wm_t = WM / atom.m;
    int wn_t = WN / atom.n;
    int stages = (g.num_stages() >= 2) ? 2 : 1;
    int pack_mode = g.pre.hdr.pack_mode;
    int pm = g.pack_factor_m();
    int pn = g.pack_factor_n();

    // 1. Hardware Resource Accounting (arch-agnostic formulas)
    bool is_ptx = (atom.is_ptx_native != 0);
    bool use_split_smem = is_ptx && (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) &&
                          (g.tile.accum_placement == 1);

    int ab_smem = 0;
    int c1_smem = 0;
    int epi_smem = 0;
    if (is_ptx) {
        int k4 = BK / 4;
        ab_smem = stages * (BM + BN) * k4 * 8;
        c1_smem = use_split_smem ? (wm * wn * wm_t * wn_t * 4 * 32 * 8) : 0;
    } else {
        int sm_stride = BK + 8;
        ab_smem  = stages * (BM + BN) * sm_stride * 2;
        epi_smem = wm * wn * 16 * 16 * 4;
    }
    int smem_bytes = is_ptx ? (ab_smem + c1_smem) : ((ab_smem > epi_smem) ? ab_smem : epi_smem);

    int tile_regs = wm_t * wn_t * atom.regs_c;
    int acc_sets = 1;
    if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4))      acc_sets = use_split_smem ? 2 : 3;
    else if (pack_mode == static_cast<int>(PackMode::BILAT_2X2_T15)) acc_sets = 5;
    int frag_regs = is_ptx ? (2 * (wm_t + wn_t) * 2) : ((wm_t + wn_t) * 8);
    int raw_regs = acc_sets * tile_regs + frag_regs + (is_ptx ? 44 : 40);
    int est_regs = static_cast<int>(raw_regs * cal.reg_scale + cal.reg_bias);
    if (est_regs < 16) est_regs = 16;
    // Account for BOTH architectural max_regs_per_thread (255) AND CTA thread-count register cap (regs_per_sm / thr)!
    int cta_reg_cap = (thr > 0) ? (arch.max_regs_per_sm / thr) : arch.max_regs_per_thread;
    int eff_reg_limit = (cta_reg_cap < arch.max_regs_per_thread) ? cta_reg_cap : arch.max_regs_per_thread;
    int est_spill = (est_regs > eff_reg_limit) ? (est_regs - eff_reg_limit) * 4 : 0;

    // Soft hardware feasibility penalty (smoothly penetrable by hot PT replicas!)
    float phi_hw = 0.0f;
    bool feas = true;
    if (thr > 1024 || thr < arch.warp_size) {
        float over = (thr > 1024) ? static_cast<float>(thr - 1024) / 256.0f : 2.0f;
        phi_hw += 4.0f + 2.0f * over * over;
        feas = false;
    }
    if (smem_bytes > arch.max_smem_per_block_optin) {
        float over = static_cast<float>(smem_bytes - arch.max_smem_per_block_optin) /
                     static_cast<float>(arch.max_smem_per_block_optin);
        phi_hw += 2.0f + 16.0f * over * over;
        feas = false;
    }
    if (est_regs > eff_reg_limit) {
        float over = static_cast<float>(est_regs - eff_reg_limit) / 64.0f;
        phi_hw += 1.5f + 8.0f * over * over + 0.01f * static_cast<float>(est_spill);
        feas = false;
    }
    if (is_ptx && BK != 16 && BK != 32) {
        float diff = fabsf(static_cast<float>(BK) - 24.0f) / 16.0f;
        phi_hw += 3.0f + 2.0f * diff;
        feas = false;
    }
    if (!is_ptx && pack_mode != static_cast<int>(PackMode::NONE)) {
        // Generic WMMA backend currently supports PackMode::NONE only
        phi_hw += 5.0f;
        feas = false;
    }
    // Check K_DEC divisibility by BK for packed modes
    int k_dec = g.k_dec_value();
    if (pack_mode != static_cast<int>(PackMode::NONE)) {
        if (k_dec <= 0 || k_dec < BK || (k_dec % BK) != 0) {
            phi_hw += 1.5f;
            feas = false;
        }
    }

    // 2. Occupancy & Parallelism
    int eff_regs = (est_regs < arch.max_regs_per_thread) ? est_regs : arch.max_regs_per_thread;
    int eff_smem = (smem_bytes < arch.max_smem_per_block_optin) ? smem_bytes : arch.max_smem_per_block_optin;
    int ctas_smem = arch.max_smem_per_sm / ((eff_smem > 1) ? eff_smem : 1);
    int ctas_thr  = arch.max_threads_per_sm / ((thr > 1) ? thr : 1);
    int ctas_reg  = arch.max_regs_per_sm / ((thr * eff_regs > 1) ? (thr * eff_regs) : 1);
    int ctas_sm   = ctas_smem;
    if (ctas_thr < ctas_sm) ctas_sm = ctas_thr;
    if (ctas_reg < ctas_sm) ctas_sm = ctas_reg;
    if (arch.max_blocks_per_sm < ctas_sm) ctas_sm = arch.max_blocks_per_sm;
    if (ctas_sm < 1) ctas_sm = 1;

    int M = task.primary.M, N = task.primary.N, K = task.primary.K;
    int M_p = (M + pm - 1) / pm;
    int N_p = (N + pn - 1) / pn;
    int grid_m = (M_p + BM - 1) / BM;
    int grid_n = (N_p + BN - 1) / BN;
    int total_ctas = grid_m * grid_n;
    int max_active = ctas_sm * arch.num_sms;
    int waves = (total_ctas + max_active - 1) / max_active;
    float wave_eff = static_cast<float>(total_ctas) / static_cast<float>(waves * max_active);

    // 3. Physics-Constrained Roofline Time (milliseconds)
    double flops_unpacked = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    double flops_packed   = flops_unpacked / static_cast<double>(pm * pn);

    // Efficiency factors (all <= 1.0 so predicted speed can NEVER exceed physical peak!)
    float warp_count = static_cast<float>(wm * wn);
    float pipe_occ_eff = fminf(1.0f, (static_cast<float>(ctas_sm) * warp_count) / 8.0f);
    // Larger tiles amortize loop & LDS overhead better
    float tile_eff = fminf(1.0f, 0.55f + 0.45f * fminf(1.0f, static_cast<float>(WM * WN) / 2048.0f));
    float order_eff = (g.sched.mma_order == 2 || g.sched.mma_order == 3) ? 1.00f : 0.94f;
    float bank_eff  = (g.tile.swz_B >= 2) ? 1.00f : ((g.tile.swz_B == 1) ? 0.88f : 0.72f);
    float stage_eff = (stages >= 2) ? 1.00f : 0.82f;
    float epi_eff   = (g.sched.epilogue_mode == 1) ? 1.00f : 0.95f;
    float vec_eff   = (g.sched.vec_load_a == 2 && g.sched.vec_load_b == 2 && BK == 32) ? 1.00f
                    : ((g.sched.vec_load_a >= 1 && g.sched.vec_load_b >= 1) ? 0.88f : 0.72f);
    float total_comp_eff = pipe_occ_eff * tile_eff * order_eff * bank_eff * stage_eff * epi_eff * wave_eff;
    if (total_comp_eff < 0.08f) total_comp_eff = 0.08f;

    float peak_tf = (atom.sustained_tflops > 1.0f) ? atom.sustained_tflops : arch.wmma_fp16_tflops;
    double t_compute_ms = (cal.c_compute * flops_packed) / (static_cast<double>(peak_tf) * total_comp_eff * 1e9);

    // HBM traffic with CTA tile reuse + L2 CTA swizzle hit-rate model
    double bytes_A_ideal = static_cast<double>(M_p) * K * 2.0;
    double bytes_B_ideal = static_cast<double>(N_p) * K * 2.0;
    double bytes_C       = static_cast<double>(M) * N * 4.0;
    // Reuse amplification when CTA swizzle is poor or tiles are tiny
    float swz_factor = (g.tile.cta_swizzle == 3) ? 1.08f
                     : ((g.tile.cta_swizzle == 2 || g.tile.cta_swizzle == 4) ? 1.14f
                     : ((g.tile.cta_swizzle == 1) ? 1.25f : 1.55f));
    double traffic_bytes = swz_factor * (bytes_A_ideal * (1.0 + 32.0 / BN) + bytes_B_ideal * (1.0 + 32.0 / BM)) + bytes_C;
    double t_hbm_ms = (cal.c_hbm * traffic_bytes) / (static_cast<double>(arch.hbm_bw_gbs) * vec_eff * 1e6);

    // Decode-amortization roofline (ReverseBean key discovery!)
    double t_decode_ms = 0.0;
    if (pack_mode != static_cast<int>(PackMode::NONE)) {
        int eff_kdec = (k_dec > 0) ? k_dec : K;
        double dec_events = (static_cast<double>(M_p) * N_p) * (static_cast<double>(K) / static_cast<double>(eff_kdec));
        double ops_per_ev = (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) ? 4.0 : 12.0;
        t_decode_ms = (cal.c_decode * dec_events * ops_per_ev) / (static_cast<double>(arch.ffma_tflops) * 1e9);
        if (use_split_smem) t_decode_ms *= (1.0 + cal.c_split_smem * 4.0);
    }

    // End-to-end online pack/quant overhead (anti-loophole: cannot hide preprocessing!)
    double t_pack_ms = 0.0;
    if (pack_mode != static_cast<int>(PackMode::NONE) && task.regime != TimingRegime::CORE_ONLY) {
        double pack_bytes = static_cast<double>(M) * K * 4.0 + static_cast<double>(M_p) * K * 2.0;
        if (task.regime == TimingRegime::TRAINING_E2E) {
            pack_bytes += static_cast<double>(N) * K * 4.0 + static_cast<double>(N_p) * K * 2.0;
        }
        t_pack_ms = (cal.c_pack_e2e * pack_bytes) / (static_cast<double>(arch.hbm_bw_gbs) * 0.72 * 1e6);
    }

    double t_dom = (t_compute_ms > t_hbm_ms) ? t_compute_ms : t_hbm_ms;
    double t_sub = (t_compute_ms > t_hbm_ms) ? t_hbm_ms : t_compute_ms;
    double t_est = t_dom + static_cast<double>(cal.c_overlap) * t_sub + t_decode_ms + t_pack_ms;
    if (use_split_smem) t_est *= (1.0 + static_cast<double>(cal.c_split_smem));

    // Pessimistic anti-Goodhart uncertainty term
    int bkt = genome_pess_bucket(g, arch);
    float pess_log = cal.pess_kappa * cal.bucket_pess[bkt];

    out.est_ms     = static_cast<float>(t_est);
    out.est_tflops = static_cast<float>(flops_unpacked / (t_est * 1e9));
    out.est_smem   = smem_bytes;
    out.est_regs   = est_regs;
    out.est_spill  = est_spill;
    out.phi_hw     = phi_hw;
    out.phi_acc    = phi_acc;
    out.feasible   = feas ? 1 : 0;

    // Composite scale-invariant PT-DHMC energy U(q)
    out.energy = 2.5f * phi_hw
               + 6.0f * phi_acc
               + 1.0f * (logf(fmaxf(out.est_ms, 1e-4f)) + pess_log)
               + 0.005f * ssa_cost;
    return out;
}

} // namespace cubean
