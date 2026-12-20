#pragma once
// CuBean — Layer 6: Exhaustive Static CTA-Tile, Swizzle, Race & SSA Verifier (<1 ms)
//
// Proves BEFORE compilation that a genome has:
//   1. Legal atom/tile dimensions & thread count <= 1024
//   2. Strictly bijective SMEM XOR swizzle (zero address collisions)
//   3. Exact 1-to-1 CTA output tile coverage (zero skipped elements, zero write-write races)
//   4. Acyclic, in-bounds Stage 3/4 SSA micro-program DAGs
//   5. Hardware SMEM & register feasibility check (via ArchBackend::estimate_resources)

#include "arch_profile.h"
#include "dsl_ir.h"
#include "arch_backend.h"
#include <vector>
#include <string>
#include <sstream>

namespace cubean {

struct StaticVerifyResult {
    bool        ok;
    ResourceEst res;
    int         swizzle_collisions;
    int         uncovered_outputs;
    int         race_writes;
    int         ssa_errors;
    std::string message;
};

// Exhaustively verify Swizzle<B, M, S> is 1-to-1 over [0, n_slots)
inline int check_swizzle_bijective(int n_slots, int B, int M, int S) {
    if (n_slots <= 0) return 0;
    std::vector<uint8_t> seen(static_cast<size_t>(n_slots), 0);
    int collisions = 0;
    for (int i = 0; i < n_slots; ++i) {
        int dst = swizzle_apply(i, B, M, S);
        if (dst < 0 || dst >= n_slots) {
            ++collisions;
        } else {
            if (seen[dst]) ++collisions;
            seen[dst] = 1;
        }
    }
    return collisions;
}

// Check SSA DAG acyclicity and valid register bounds
inline int check_ssa_dag(const SsaInstr *prog, int len, int n_inputs) {
    int errs = 0;
    for (int i = 0; i < len; ++i) {
        int max_reg = n_inputs + i - 1;
        if (prog[i].op >= static_cast<uint8_t>(MicroOp::NUM_OPS)) ++errs;
        if (prog[i].r1 > max_reg) ++errs;
        if (prog[i].r2 > max_reg) ++errs;
        if (prog[i].r3 > max_reg) ++errs;
        if (prog[i].cidx >= NUM_CONST_POOL) ++errs;
    }
    return errs;
}

inline StaticVerifyResult static_verify_genome(
    const CuBeanGenome &g,
    const ArchProfile &arch,
    const ArchBackend &backend,
    const TaskSpec &task
) {
    StaticVerifyResult out{};
    out.ok = false;

    if (g.tile.atom_idx >= arch.num_atoms) {
        out.message = "atom_idx out of ArchProfile range";
        return out;
    }

    int BM, BN, BK, WM, WN, wm, wn, thr;
    g.derived_dims(arch, BM, BN, BK, WM, WN, wm, wn, thr);

    if (thr <= 0 || thr > 1024 || (thr % arch.warp_size) != 0) {
        out.message = "invalid threads_per_cta=" + std::to_string(thr);
        return out;
    }
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        out.message = "non-positive tile dimensions";
        return out;
    }

    // Check packing contract compatibility
    if (static_cast<PackMode>(g.pre.hdr.pack_mode) != task.req_pack) {
        out.message = "genome pack_mode does not match TaskSpec req_pack";
        return out;
    }

    // 1. Check SMEM swizzle bijectivity over a full power-of-two tile slab
    int slab_slots = 1;
    while (slab_slots < BM * BK) slab_slots <<= 1;
    if (slab_slots < (1 << (g.tile.swz_B + g.tile.swz_M + g.tile.swz_S))) {
        // Test over the natural swizzle period
        int period = 1 << std::min(16, (int)(g.tile.swz_B + g.tile.swz_M + g.tile.swz_S));
        out.swizzle_collisions = check_swizzle_bijective(period, g.tile.swz_B, g.tile.swz_M, g.tile.swz_S);
    } else {
        out.swizzle_collisions = check_swizzle_bijective(slab_slots, g.tile.swz_B, g.tile.swz_M, g.tile.swz_S);
    }
    if (out.swizzle_collisions > 0) {
        out.message = "SMEM swizzle is NOT bijective (collisions=" + std::to_string(out.swizzle_collisions) + ")";
        return out;
    }

    // 2. Exhaustive CTA-tile output coverage & write-write race check
    const MatMulAtomSpec &atom = arch.atoms[g.tile.atom_idx];
    int rep_m = kRepLadder[g.tile.rep_m_idx & 3];
    int rep_n = kRepLadder[g.tile.rep_n_idx & 3];
    int elems_per_lane = (atom.m * atom.n) / (arch.warp_size * atom.warps_per_group);
    if (elems_per_lane <= 0) {
        out.message = "invalid atom fragment element count";
        return out;
    }

    std::vector<uint8_t> write_cnt(static_cast<size_t>(BM) * BN, 0);
    for (int wy = 0; wy < wm; ++wy) {
        for (int wx = 0; wx < wn; ++wx) {
            for (int rm = 0; rm < rep_m; ++rm) {
                for (int rn = 0; rn < rep_n; ++rn) {
                    int base_r = wy * WM + rm * atom.m;
                    int base_c = wx * WN + rn * atom.n;
                    for (int lane = 0; lane < arch.warp_size * atom.warps_per_group; ++lane) {
                        for (int e = 0; e < elems_per_lane; ++e) {
                            FragCoord fc = backend.frag_C_coord(g.tile.atom_idx, lane, e);
                            int r = base_r + fc.row;
                            int c = base_c + fc.col;
                            if (r < 0 || r >= BM || c < 0 || c >= BN) {
                                ++out.race_writes;
                            } else {
                                if (write_cnt[r * BN + c] != 0) ++out.race_writes;
                                write_cnt[r * BN + c] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    for (uint8_t cnt : write_cnt) {
        if (cnt == 0) ++out.uncovered_outputs;
    }
    if (out.uncovered_outputs > 0 || out.race_writes > 0) {
        std::ostringstream os;
        os << "CTA output map failed: uncovered=" << out.uncovered_outputs
           << " races=" << out.race_writes;
        out.message = os.str();
        return out;
    }

    // 3. Check Stage 3 & Stage 4 SSA DAG invariants
    out.ssa_errors += check_ssa_dag(g.pre.encA, L_PRE_OPS, 2);
    out.ssa_errors += check_ssa_dag(g.pre.encB, L_PRE_OPS, 2);
    out.ssa_errors += check_ssa_dag(g.post.post_inner, L_INNER_OPS, 4);
    out.ssa_errors += check_ssa_dag(g.post.post_final, L_FINAL_OPS, 4);
    if (out.ssa_errors > 0) {
        out.message = "SSA DAG invariant violation count=" + std::to_string(out.ssa_errors);
        return out;
    }

    // 4. Hardware resource feasibility
    out.res = backend.estimate_resources(g, arch);
    if (!out.res.fits_hardware) {
        out.message = "resource check failed: " + out.res.reason;
        return out;
    }

    out.ok = true;
    out.message = "PASS";
    return out;
}

} // namespace cubean
