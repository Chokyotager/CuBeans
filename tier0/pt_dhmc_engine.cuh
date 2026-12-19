#pragma once
// CuBean Tier-0 — 32,768-Chain Warp-Level Parallel-Tempered DHMC Engine
//
// Exact port & generalization of ReverseBean's CUDA PT-DHMC mechanics:
//   - Per-coordinate Laplace(0, 1) momentum (mom_mag ~ Exp(1), mom_dir in {-1, +1})
//   - Exact Hamiltonian conservation H(q, p) = U(q)/T + sum |p_d| with boundary reflection
//   - 2-sweep trajectories in randomized coordinate visit order (fixed per trajectory)
//   - Reversible coupled macro-moves crossing diagonal tile <-> accum_placement cliffs
//   - 32-lane warp-level Parallel Tempering (__syncwarp, odd-even swap parity)
//   - Stratified warp sub-populations (Pop0: Tier-1 elites, Pop1: templates, Pop2: random)
//   - Built-in matched-budget ablation selector (Random, Metropolis, DHMC, PT-DHMC)

#include "../include/cubean/arch_profile.h"
#include "../include/cubean/dsl_ir.h"
#include "roofline_model.cuh"
#include "ssa_interp.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <unordered_set>

namespace cubean {

enum SearchAlgo : int {
    ALGO_RANDOM     = 0,
    ALGO_METROPOLIS = 1,
    ALGO_DHMC       = 2,
    ALGO_PT_DHMC    = 3,
};

// 18 ordered discrete coordinates covering Stage 1 (TileMem), Stage 2 (Schedule), Stage 3 (PackHeader)
// All coordinates are ordered manifolds; pack_mode is pinned to TaskSpec::req_pack (anti-loophole!)
static constexpr int kNumCoreCoords = 18;

struct ChainBestOut {
    CuBeanGenome genome;
    Tier0EvalOut eval;
};

namespace t0_detail {

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

__device__ __forceinline__ float rand_u01(uint64_t &s) {
    return (static_cast<uint32_t>(xorshift64(s) >> 40) + 1.0f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int coord_limit(int d, const ArchProfile &arch, const TaskSpec &task) {
    switch (d) {
        case 0:  return (arch.num_atoms > 0) ? arch.num_atoms : 1; // atom_idx
        case 1:  return 4; // rep_m_idx (1,2,4,8)
        case 2:  return 4; // rep_n_idx (1,2,4,8)
        case 3:  return 4; // rep_k_idx (1,2,4,8)
        case 4:  return 4; // wg_m_idx  (1,2,4,8)
        case 5:  return 4; // wg_n_idx  (1,2,4,8)
        case 6:  return (task.req_pack == PackMode::NONE) ? 1 : 6; // k_dec_idx (16..512)
        case 7:  return 2; // stages_idx (1, 2)
        case 8:  return 5; // cta_swizzle (none, swz2, swz4, swz8, swz16)
        case 9:  return 4; // swz_B (0..3)
        case 10: return (task.req_pack == PackMode::PACK_A_2X_FP4) ? 2 : 1; // accum_placement (ALL_REG, SPLIT_SMEM_50)
        case 11: return 4; // mma_order (row, col, snake_m, snake_n)
        case 12: return 3; // vec_load_a (32b, 64b, 128b)
        case 13: return 3; // vec_load_b (32b, 64b, 128b)
        case 14: return 2; // epilogue_mode (scalar_safe, coalesced_f2)
        case 15: return (task.req_pack == PackMode::PACK_A_2X_FP4) ? 2 : 1; // grid_mode (std vs tail-comp)
        case 16: return (task.req_pack == PackMode::BILAT_2X2_T15) ? 6
                      : ((task.req_pack == PackMode::PACK_A_2X_FP4) ? 8 : 1); // beta_a_idx
        case 17: return (task.req_pack == PackMode::PACK_A_2X_FP4) ? 8 : 1; // clip_idx
        default: return 1;
    }
}

__device__ __forceinline__ uint8_t get_coord(const CuBeanGenome &g, int d) {
    switch (d) {
        case 0:  return g.tile.atom_idx;
        case 1:  return g.tile.rep_m_idx;
        case 2:  return g.tile.rep_n_idx;
        case 3:  return g.tile.rep_k_idx;
        case 4:  return g.tile.wg_m_idx;
        case 5:  return g.tile.wg_n_idx;
        case 6:  return g.tile.k_dec_idx;
        case 7:  return g.tile.stages_idx;
        case 8:  return g.tile.cta_swizzle;
        case 9:  return g.tile.swz_B;
        case 10: return g.tile.accum_placement;
        case 11: return g.sched.mma_order;
        case 12: return g.sched.vec_load_a;
        case 13: return g.sched.vec_load_b;
        case 14: return g.sched.epilogue_mode;
        case 15: return g.pre.hdr.grid_mode;
        case 16: return g.pre.hdr.beta_a_idx;
        case 17: return g.pre.hdr.clip_idx;
        default: return 0;
    }
}

__device__ __forceinline__ void set_coord(CuBeanGenome &g, int d, uint8_t v) {
    switch (d) {
        case 0:  g.tile.atom_idx = v; break;
        case 1:  g.tile.rep_m_idx = v; break;
        case 2:  g.tile.rep_n_idx = v; break;
        case 3:  g.tile.rep_k_idx = v; break;
        case 4:  g.tile.wg_m_idx = v; break;
        case 5:  g.tile.wg_n_idx = v; break;
        case 6:  g.tile.k_dec_idx = v; break;
        case 7:  g.tile.stages_idx = v; break;
        case 8:  g.tile.cta_swizzle = v; break;
        case 9:  g.tile.swz_B = v; g.tile.swz_M = (v > 2) ? v : 3; g.tile.swz_S = (v > 2) ? v : 3; break;
        case 10: g.tile.accum_placement = v; break;
        case 11: g.sched.mma_order = v; break;
        case 12: g.sched.vec_load_a = v; break;
        case 13: g.sched.vec_load_b = v; break;
        case 14: g.sched.epilogue_mode = v; break;
        case 15: g.pre.hdr.grid_mode = v; break;
        case 16: g.pre.hdr.beta_a_idx = v; break;
        case 17: g.pre.hdr.clip_idx = v; break;
        default: break;
    }
}

__device__ __forceinline__ void init_random_genome(
    CuBeanGenome &g, const ArchProfile &arch, const TaskSpec &task, uint64_t &rng
) {
    // Zero-init all fields (keeps post_final SSA cleanly NOP unless explicitly evolved)
    uint32_t *raw = reinterpret_cast<uint32_t *>(&g);
    for (size_t i = 0; i < sizeof(CuBeanGenome) / sizeof(uint32_t); ++i) raw[i] = 0u;
    g.pre.hdr.pack_mode = static_cast<uint8_t>(task.req_pack);
    g.tile.swz_M = 3; g.tile.swz_S = 3;
    for (int d = 0; d < kNumCoreCoords; ++d) {
        int lim = coord_limit(d, arch, task);
        uint8_t v = (lim > 1) ? static_cast<uint8_t>(xorshift64(rng) % static_cast<uint64_t>(lim)) : 0;
        set_coord(g, d, v);
    }
    if (task.req_pack == PackMode::NONE) g.tile.k_dec_idx = 6; // full K
    if (task.req_pack == PackMode::BILAT_2X2_T15) g.pre.hdr.grid_mode = 2;
}

__device__ __forceinline__ Tier0EvalOut eval_candidate_device(
    const CuBeanGenome &g,
    const ArchProfile &arch,
    const TaskSpec &task,
    const SurrogateCalib &cal,
    const float *d_A,
    const float *d_B,
    int n_blocks
) {
    float ssa_cost = 0.0f;
    float phi_acc = eval_tier0_accuracy(g, task, d_A, d_B, n_blocks, ssa_cost);
    return eval_roofline_hd(g, arch, task, cal, phi_acc, ssa_cost);
}

__global__ void pt_dhmc_kernel(
    int algo,
    int chains,
    int budget,
    int steps_per_traj,
    float T_min,
    float T_max,
    int pt_interval,
    uint64_t base_seed,
    ArchProfile arch,
    TaskSpec task,
    SurrogateCalib cal,
    const float *d_A,
    const float *d_B,
    int n_blocks,
    const CuBeanGenome *d_elites,
    int num_elites,
    ChainBestOut *d_out,
    unsigned long long *d_total_evals,
    unsigned long long *d_pt_swaps_acc,
    unsigned long long *d_pt_swaps_tot
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const bool full_warp = ((tid - lane + 32) <= chains);
    const bool use_pt = (algo == ALGO_PT_DHMC) && (pt_interval > 0) && (T_max > T_min) && full_warp;

    __shared__ float   s_invT_ladder[32];
    __shared__ float   s_warp_E[8][32];
    __shared__ uint8_t s_rank_to_lane[8][32];
    __shared__ uint8_t s_lane_to_rank[8][32];

    if (threadIdx.x < 32) {
        float frac = static_cast<float>(threadIdx.x) / 31.0f;
        float T_r = (T_max > T_min) ? (T_min * powf(T_max / T_min, frac)) : T_min;
        s_invT_ladder[threadIdx.x] = 1.0f / T_r;
    }
    if (tid < chains) {
        s_rank_to_lane[warp_in_blk][lane] = static_cast<uint8_t>(lane);
        s_lane_to_rank[warp_in_blk][lane] = static_cast<uint8_t>(lane);
    }
    __syncthreads();
    if (tid >= chains) return;

    uint64_t rng = base_seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1);
    rng = (rng ^ (rng >> 30)) * 0xbf58476d1ce4e5b9ULL;
    rng = (rng ^ (rng >> 27)) * 0x94d049bb133111ebULL;
    rng ^= rng >> 31;
    if (rng == 0) rng = 1;

    float inv_T = use_pt ? s_invT_ladder[lane] : (1.0f / T_min);

    // Stratified warp sub-populations (Pop0: elites, Pop1: lightly kicked elites/templates, Pop2: random)
    int warp_global = tid >> 5;
    int pop = warp_global % 10;
    CuBeanGenome cur{};
    if (num_elites > 0 && pop < 4) {
        cur = d_elites[warp_global % num_elites];
        // Hotter lanes start with a few random coordinate kicks for diversity
        int kicks = (lane > 0) ? (1 + (lane / 6)) : 0;
        for (int k = 0; k < kicks; ++k) {
            int d = static_cast<int>(xorshift64(rng) % kNumCoreCoords);
            int lim = coord_limit(d, arch, task);
            if (lim > 1) set_coord(cur, d, static_cast<uint8_t>(xorshift64(rng) % static_cast<uint64_t>(lim)));
        }
    } else {
        init_random_genome(cur, arch, task, rng);
    }
    cur.pre.hdr.pack_mode = static_cast<uint8_t>(task.req_pack);

    Tier0EvalOut cur_ev = eval_candidate_device(cur, arch, task, cal, d_A, d_B, n_blocks);
    CuBeanGenome best_g = cur;
    Tier0EvalOut best_ev = cur_ev;
    int evals = 1;

    float   mom_mag[kNumCoreCoords];
    int8_t  mom_dir[kNumCoreCoords];
    uint8_t coords[kNumCoreCoords];
    for (int d = 0; d < kNumCoreCoords; ++d) coords[d] = static_cast<uint8_t>(d);

    int traj = 0;
    int pt_parity = 0;
    unsigned long long local_sw_acc = 0, local_sw_tot = 0;

    while (true) {
        bool alive = (evals < budget);
        if (use_pt) { if (!__any_sync(0xFFFFFFFFu, alive)) break; }
        else        { if (!alive) break; }

        if (alive) {
            if (algo == ALGO_RANDOM) {
                for (int s = 0; s < steps_per_traj * kNumCoreCoords && evals < budget; ++s) {
                    CuBeanGenome prop{};
                    init_random_genome(prop, arch, task, rng);
                    Tier0EvalOut pev = eval_candidate_device(prop, arch, task, cal, d_A, d_B, n_blocks);
                    ++evals;
                    if (pev.energy < best_ev.energy) { best_g = prop; best_ev = pev; }
                }
            } else if (algo == ALGO_METROPOLIS) {
                for (int s = 0; s < steps_per_traj * kNumCoreCoords && evals < budget; ++s) {
                    int d = static_cast<int>(xorshift64(rng) % kNumCoreCoords);
                    int lim = coord_limit(d, arch, task);
                    if (lim <= 1) continue;
                    uint8_t old_v = get_coord(cur, d);
                    int dir = (xorshift64(rng) & 1ULL) ? 1 : -1;
                    int nv = static_cast<int>(old_v) + dir;
                    if (nv < 0 || nv >= lim) continue;
                    set_coord(cur, d, static_cast<uint8_t>(nv));
                    Tier0EvalOut pev = eval_candidate_device(cur, arch, task, cal, d_A, d_B, n_blocks);
                    ++evals;
                    float du = (pev.energy - cur_ev.energy) * inv_T;
                    if (du <= 0.0f || rand_u01(rng) < expf(-du)) {
                        cur_ev = pev;
                        if (cur_ev.energy < best_ev.energy) { best_g = cur; best_ev = cur_ev; }
                    } else {
                        set_coord(cur, d, old_v);
                    }
                }
            } else {
                // Exact Discontinuous Hamiltonian Monte Carlo (DHMC / PT-DHMC)
                for (int d = 0; d < kNumCoreCoords; ++d) {
                    mom_mag[d] = -logf(rand_u01(rng));
                    mom_dir[d] = (xorshift64(rng) & 1ULL) ? 1 : -1;
                }
                // Draw coordinate visit order ONCE per trajectory (fixed across sweeps)
                for (int i = kNumCoreCoords - 1; i > 0; --i) {
                    int j = static_cast<int>(xorshift64(rng) % static_cast<uint64_t>(i + 1));
                    uint8_t tmp = coords[i]; coords[i] = coords[j]; coords[j] = tmp;
                }

                for (int sw = 0; sw < steps_per_traj && evals < budget; ++sw) {
                    for (int ci = 0; ci < kNumCoreCoords && evals < budget; ++ci) {
                        int d = coords[ci];
                        int lim = coord_limit(d, arch, task);
                        if (lim <= 1) continue;

                        int dir = mom_dir[d];
                        uint8_t old_v = get_coord(cur, d);
                        int nv = static_cast<int>(old_v) + dir;
                        if (nv < 0 || nv >= lim) {
                            mom_dir[d] = static_cast<int8_t>(-dir);
                            ++evals;
                            continue;
                        }
                        set_coord(cur, d, static_cast<uint8_t>(nv));
                        Tier0EvalOut pev = eval_candidate_device(cur, arch, task, cal, d_A, d_B, n_blocks);
                        ++evals;

                        float delta_u = (pev.energy - cur_ev.energy) * inv_T;
                        if (mom_mag[d] > delta_u) {
                            mom_mag[d] -= delta_u;
                            cur_ev = pev;
                            if (cur_ev.energy < best_ev.energy) { best_g = cur; best_ev = cur_ev; }
                        } else {
                            set_coord(cur, d, old_v);
                            mom_dir[d] = static_cast<int8_t>(-dir);
                        }
                    }

                    // Reversible Coupled Macro-Move: cross diagonal (rep_m/wg_m <-> accum_placement) cliff!
                    if (task.req_pack == PackMode::PACK_A_2X_FP4 && evals < budget) {
                        CuBeanGenome prop = cur;
                        if (prop.tile.accum_placement == 0 && prop.tile.rep_m_idx < 3) {
                            prop.tile.accum_placement = 1;
                            prop.tile.rep_m_idx += 1;
                        } else if (prop.tile.accum_placement == 1 && prop.tile.rep_m_idx > 0) {
                            prop.tile.accum_placement = 0;
                            prop.tile.rep_m_idx -= 1;
                        }
                        Tier0EvalOut pev = eval_candidate_device(prop, arch, task, cal, d_A, d_B, n_blocks);
                        ++evals;
                        float du = (pev.energy - cur_ev.energy) * inv_T;
                        if (du <= 0.0f || rand_u01(rng) < expf(-du)) {
                            cur = prop;
                            cur_ev = pev;
                            if (cur_ev.energy < best_ev.energy) { best_g = cur; best_ev = cur_ev; }
                        }
                    }
                }
            }
        }

        ++traj;
        if (use_pt && (traj % pt_interval == 0)) {
            s_warp_E[warp_in_blk][lane] = cur_ev.energy;
            __syncwarp(0xFFFFFFFFu);
            if (lane == 0) {
                for (int r = pt_parity; r + 1 < 32; r += 2) {
                    uint8_t l0 = s_rank_to_lane[warp_in_blk][r];
                    uint8_t l1 = s_rank_to_lane[warp_in_blk][r + 1];
                    float log_alpha = (s_warp_E[warp_in_blk][l0] - s_warp_E[warp_in_blk][l1]) *
                                      (s_invT_ladder[r] - s_invT_ladder[r + 1]);
                    ++local_sw_tot;
                    if (log_alpha >= 0.0f || logf(rand_u01(rng)) < log_alpha) {
                        ++local_sw_acc;
                        s_rank_to_lane[warp_in_blk][r] = l1;
                        s_rank_to_lane[warp_in_blk][r + 1] = l0;
                        s_lane_to_rank[warp_in_blk][l0] = static_cast<uint8_t>(r + 1);
                        s_lane_to_rank[warp_in_blk][l1] = static_cast<uint8_t>(r);
                    }
                }
            }
            __syncwarp(0xFFFFFFFFu);
            inv_T = s_invT_ladder[s_lane_to_rank[warp_in_blk][lane]];
            pt_parity ^= 1;
        }
    }

    atomicAdd(d_total_evals, static_cast<unsigned long long>(evals));
    if (local_sw_tot > 0) {
        atomicAdd(d_pt_swaps_acc, local_sw_acc);
        atomicAdd(d_pt_swaps_tot, local_sw_tot);
    }
    d_out[tid].genome = best_g;
    d_out[tid].eval   = best_ev;
}

} // namespace t0_detail

// Fast deterministic genome hash for deduplicating Tier-0 proposals before Tier-1 compile
inline uint64_t hash_genome(const CuBeanGenome &g) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&g);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(CuBeanGenome); ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct Tier0RunStats {
    unsigned long long total_evals = 0;
    float              elapsed_ms = 0.0f;
    float              evals_per_sec = 0.0f;
    float              pt_swap_rate = 0.0f;
    float              best_energy = 1e9f;
    int                feasible_chains = 0;
    std::vector<ChainBestOut> top_unique; // deduplicated feasible elites sorted by energy
};

inline Tier0RunStats run_tier0_search(
    int device_id,
    SearchAlgo algo,
    int chains,
    int budget_per_chain,
    int steps_per_traj,
    float T_min,
    float T_max,
    int pt_interval,
    uint64_t seed,
    const ArchProfile &arch,
    const TaskSpec &task,
    const SurrogateCalib &cal,
    const Tier0Dataset &ds,
    const std::vector<CuBeanGenome> &elites,
    int top_k_unique = 16
) {
    cudaSetDevice(device_id);
    Tier0RunStats st{};

    CuBeanGenome *d_elites = nullptr;
    if (!elites.empty()) {
        cudaMalloc(&d_elites, elites.size() * sizeof(CuBeanGenome));
        cudaMemcpy(d_elites, elites.data(), elites.size() * sizeof(CuBeanGenome), cudaMemcpyHostToDevice);
    }

    ChainBestOut *d_out = nullptr;
    unsigned long long *d_evals = nullptr, *d_sw_acc = nullptr, *d_sw_tot = nullptr;
    cudaMalloc(&d_out, static_cast<size_t>(chains) * sizeof(ChainBestOut));
    cudaMalloc(&d_evals, sizeof(unsigned long long));
    cudaMalloc(&d_sw_acc, sizeof(unsigned long long));
    cudaMalloc(&d_sw_tot, sizeof(unsigned long long));
    cudaMemset(d_evals, 0, sizeof(unsigned long long));
    cudaMemset(d_sw_acc, 0, sizeof(unsigned long long));
    cudaMemset(d_sw_tot, 0, sizeof(unsigned long long));

    int blk = 256;
    int grd = (chains + blk - 1) / blk;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    t0_detail::pt_dhmc_kernel<<<grd, blk>>>(
        static_cast<int>(algo), chains, budget_per_chain, steps_per_traj,
        T_min, T_max, pt_interval, seed,
        arch, task, cal, ds.d_A, ds.d_B, ds.n_blocks,
        d_elites, static_cast<int>(elites.size()),
        d_out, d_evals, d_sw_acc, d_sw_tot
    );
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&st.elapsed_ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    unsigned long long h_sw_acc = 0, h_sw_tot = 0;
    cudaMemcpy(&st.total_evals, d_evals, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_sw_acc, d_sw_acc, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_sw_tot, d_sw_tot, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    st.evals_per_sec = static_cast<float>(static_cast<double>(st.total_evals) / (st.elapsed_ms * 1e-3));
    st.pt_swap_rate  = (h_sw_tot > 0) ? (static_cast<float>(h_sw_acc) / static_cast<float>(h_sw_tot)) : 0.0f;

    std::vector<ChainBestOut> all_out(chains);
    cudaMemcpy(all_out.data(), d_out, static_cast<size_t>(chains) * sizeof(ChainBestOut), cudaMemcpyDeviceToHost);

    if (d_elites) cudaFree(d_elites);
    cudaFree(d_out); cudaFree(d_evals); cudaFree(d_sw_acc); cudaFree(d_sw_tot);

    // Sort by energy & extract top_k_unique distinct feasible genomes
    std::sort(all_out.begin(), all_out.end(), [](const ChainBestOut &a, const ChainBestOut &b) {
        return a.eval.energy < b.eval.energy;
    });

    std::unordered_set<uint64_t> seen;
    for (const auto &c : all_out) {
        if (c.eval.feasible) ++st.feasible_chains;
        if (c.eval.energy < st.best_energy) st.best_energy = c.eval.energy;
        if (c.eval.feasible && static_cast<int>(st.top_unique.size()) < top_k_unique) {
            uint64_t h = hash_genome(c.genome);
            if (seen.insert(h).second) {
                st.top_unique.push_back(c);
            }
        }
    }
    return st;
}

} // namespace cubean
