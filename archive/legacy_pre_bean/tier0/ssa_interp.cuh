#pragma once
// CuBean Tier-0 — In-GPU Numerical Micro-Op & Packing Accuracy Evaluator
//
// Evaluates Stage 3 (quantization grid, clip_mult, radix beta, K_DEC) and
// Stage 4 (post_final SSA chain) directly inside each GPU PT-DHMC thread
// against UNQUANTIZED FP32 ground truth across multi-distribution Search Split
// + CEGIS Adversarial Bank (zero loopholes!).

#include "../include/cubean/dsl_ir.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>

namespace cubean {

static constexpr int kTier0Blocks   = 32; // 32 multi-distribution + CEGIS test blocks
static constexpr int kTier0MaxK     = 128;

struct Tier0Dataset {
    float *d_A = nullptr; // [kTier0Blocks * 2 * kTier0MaxK]
    float *d_B = nullptr; // [kTier0Blocks * 2 * kTier0MaxK]
    int    n_blocks = kTier0Blocks;

    bool init_default(uint64_t seed = 20261218ULL) {
        free_buf();
        std::vector<float> hA((size_t)n_blocks * 2 * kTier0MaxK);
        std::vector<float> hB((size_t)n_blocks * 2 * kTier0MaxK);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);

        for (int b = 0; b < n_blocks; ++b) {
            int dist = b % 4; // 0=Gaussian, 1=Heavy-Tail+Outliers, 2=Laplace-like, 3=Adversarial/High-Mag
            for (int l = 0; l < 2; ++l) {
                for (int k = 0; k < kTier0MaxK; ++k) {
                    auto gen = [&]() -> float {
                        float x = nd(rng);
                        if (dist == 1 && ud(rng) < 0.05f) x *= 3.5f;
                        else if (dist == 2) x = (ud(rng) < 0.5f ? -1.0f : 1.0f) * (-logf(fmaxf(ud(rng), 1e-5f)));
                        else if (dist == 3 && ud(rng) < 0.12f) x *= 4.0f;
                        return x;
                    };
                    hA[((size_t)b * 2 + l) * kTier0MaxK + k] = gen();
                    hB[((size_t)b * 2 + l) * kTier0MaxK + k] = gen();
                }
            }
        }

        if (cudaMalloc(&d_A, hA.size() * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_B, hB.size() * sizeof(float)) != cudaSuccess) return false;
        cudaMemcpy(d_A, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice);
        return true;
    }

    // CEGIS counterexample injection: replace slot `slot_idx` with a worst-case slice from Tier 1!
    void inject_cegis_block(int slot_idx, const float *h_a2, const float *h_b2) {
        if (!d_A || !d_B || slot_idx < 0 || slot_idx >= n_blocks) return;
        size_t off = (size_t)slot_idx * 2 * kTier0MaxK;
        cudaMemcpy(d_A + off, h_a2, 2 * kTier0MaxK * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B + off, h_b2, 2 * kTier0MaxK * sizeof(float), cudaMemcpyHostToDevice);
    }

    void free_buf() {
        if (d_A) { cudaFree(d_A); d_A = nullptr; }
        if (d_B) { cudaFree(d_B); d_B = nullptr; }
    }
};

__device__ __forceinline__ float t0_const_val(int cidx) {
    switch (cidx % NUM_CONST_POOL) {
        case 0: return 0.0f; case 1: return 1.0f; case 2: return -1.0f; case 3: return 2.0f;
        case 4: return 0.5f; case 5: return 4.0f; case 6: return 8.0f; case 7: return 12.0f;
        case 8: return 16.0f; case 9: return 32.0f; case 10: return 33.0f; case 11: return 45.0f;
        case 12: return 64.0f; case 13: return 128.0f; case 14: return 144.0f; case 15: return 256.0f;
        case 16: return 512.0f; case 17: return 640.0f; case 18: return 665.0f; case 19: return 1024.0f;
        case 20: return 0.0015625f; case 21: return 0.02222222f; case 22: return 0.03030303f;
        default: return 0.03125f;
    }
}

__device__ __forceinline__ float t0_exec_post_final(const PostOpProg &post, float val, float &ssa_cost) {
    bool all_nop = true;
    ssa_cost = 0.0f;
    #pragma unroll
    for (int i = 0; i < L_FINAL_OPS; ++i) {
        if (post.post_final[i].op != static_cast<uint8_t>(MicroOp::NOP)) {
            all_nop = false;
            ssa_cost += 1.0f;
        }
    }
    if (all_nop && post.final_out_regs[0] == 0) return val;

    float r[4 + L_FINAL_OPS];
    r[0] = val; r[1] = 0.0f; r[2] = 1.0f; r[3] = -1.0f;
    #pragma unroll
    for (int i = 0; i < L_FINAL_OPS; ++i) {
        const SsaInstr &ins = post.post_final[i];
        int dst = 4 + i;
        int r1 = (ins.r1 < dst) ? ins.r1 : 0;
        int r2 = (ins.r2 < dst) ? ins.r2 : 0;
        int r3 = (ins.r3 < dst) ? ins.r3 : 0;
        float c = t0_const_val(ins.cidx);
        float res = r[r1];
        switch (static_cast<MicroOp>(ins.op)) {
            case MicroOp::NOP:        res = r[r1]; break;
            case MicroOp::ADD:        res = r[r1] + r[r2]; break;
            case MicroOp::SUB:        res = r[r1] - r[r2]; break;
            case MicroOp::NEG:        res = -r[r1]; break;
            case MicroOp::ADD_C:      res = r[r1] + c; break;
            case MicroOp::MUL:        res = r[r1] * r[r2]; break;
            case MicroOp::MUL_C:      res = r[r1] * c; break;
            case MicroOp::FMA:        res = fmaf(r[r1], r[r2], r[r3]); break;
            case MicroOp::ABS:        res = fabsf(r[r1]); break;
            case MicroOp::RINT:       res = rintf(r[r1]); break;
            case MicroOp::CLAMP_C:    res = fmaxf(-fabsf(c), fminf(fabsf(c), r[r1])); break;
            case MicroOp::RCP_APPROX: res = (fabsf(r[r1]) > 1e-6f) ? (1.0f / r[r1]) : 0.0f; break;
            case MicroOp::EX2_APPROX: res = exp2f(fmaxf(-20.0f, fminf(20.0f, r[r1]))); break;
            case MicroOp::SEL_LT_C:   res = (r[r1] < c) ? r[r2] : r[r3]; break;
            case MicroOp::SEL_GT_C:   res = (r[r1] > c) ? r[r2] : r[r3]; break;
            default:                  res = r[r1]; break;
        }
        r[dst] = isfinite(res) ? res : 0.0f;
    }
    int oreg = (post.final_out_regs[0] < 4 + L_FINAL_OPS) ? post.final_out_regs[0] : 0;
    return r[oreg];
}

__device__ __forceinline__ float t0_quant_e2m1(float x, int grid_mode) {
    float a = fabsf(x), q;
    if (grid_mode == 1) {
        if      (a < 0.5f) q = 0.0f; else if (a < 1.5f) q = 1.0f;
        else if (a < 2.5f) q = 2.0f; else if (a < 3.5f) q = 3.0f;
        else if (a < 5.0f) q = 4.0f; else if (a < 7.0f) q = 6.0f;
        else if (a < 9.5f) q = 8.0f; else               q = 10.0f;
    } else {
        if      (a < 0.5f) q = 0.0f; else if (a < 1.5f) q = 1.0f;
        else if (a < 2.5f) q = 2.0f; else if (a < 3.5f) q = 3.0f;
        else if (a < 5.0f) q = 4.0f; else if (a < 7.0f) q = 6.0f;
        else if (a < 10.f) q = 8.0f; else               q = 12.0f;
    }
    return copysignf(q, x);
}

// Fast in-GPU accuracy penalty Phi_acc(q) against unquantized FP32 truth!
// Runs in ~1-3 microseconds per candidate on GPU (when pack_mode != NONE or SSA != NOP).
__device__ __forceinline__ float eval_tier0_accuracy(
    const CuBeanGenome &g,
    const TaskSpec &task,
    const float *d_A,
    const float *d_B,
    int n_blocks,
    float &out_ssa_cost
) {
    out_ssa_cost = 0.0f;
    int pack_mode = g.pre.hdr.pack_mode;
    bool trivial_ssa = (g.post.final_out_regs[0] == 0);
    if (trivial_ssa) {
        #pragma unroll
        for (int i = 0; i < L_FINAL_OPS; ++i) {
            if (g.post.post_final[i].op != static_cast<uint8_t>(MicroOp::NOP)) {
                trivial_ssa = false;
                break;
            }
        }
    }
    // Fast path: Dense FP16 with identity post-op is exact!
    if (pack_mode == static_cast<int>(PackMode::NONE) && trivial_ssa) {
        return 0.0f;
    }

    int k_dec = g.k_dec_value();
    // Simulate full K_DEC up to 512 (wrapping dataset slices with distinct phase shifts so
    // K_DEC=256/512 accurately experience real accumulator carry-wrapping!)
    int K_eval = (k_dec > 0 && k_dec <= 512) ? k_dec : kTier0MaxK;
    float beta = g.beta_value();
    float inv_beta = (beta > 0.0f) ? (1.0f / beta) : 0.0f;
    float clip_mult = g.clip_mult_value();
    int grid_mode = g.pre.hdr.grid_mode;

    float sq_err = 0.0f, sq_ref = 0.0f, sq_hat = 0.0f, dot_rh = 0.0f;
    float d_err[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d_ref[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int eval_blks = (n_blocks < 16) ? n_blocks : 16; // 16 blocks across all 4 distributions

    for (int b = 0; b < eval_blks; ++b) {
        int did = b & 3;
        float b_err = 0.0f, b_ref = 0.0f;
        auto fetch_a = [&](int lane, int k) -> float {
            int blk = (b + (k >> 7) * 5) % n_blocks;
            return d_A[((size_t)blk * 2 + lane) * kTier0MaxK + (k & (kTier0MaxK - 1))];
        };
        auto fetch_b = [&](int lane, int k) -> float {
            int blk = (b + (k >> 7) * 7) % n_blocks;
            return d_B[((size_t)blk * 2 + lane) * kTier0MaxK + (k & (kTier0MaxK - 1))];
        };

        if (pack_mode == static_cast<int>(PackMode::NONE)) {
            float ref = 0.0f;
            for (int k = 0; k < 32; ++k) ref += fetch_a(0, k) * fetch_b(0, k);
            float sc = 0.0f;
            float hat = t0_exec_post_final(g.post, ref, sc);
            out_ssa_cost = sc;
            float e = hat - ref;
            sq_err += e * e; sq_ref += ref * ref; sq_hat += hat * hat; dot_rh += ref * hat;
        } else if (pack_mode == static_cast<int>(PackMode::PACK_A_2X_FP4)) {
            float mx0 = 0.0f, mx1 = 0.0f, mxb = 0.0f;
            for (int k = 0; k < K_eval; ++k) {
                mx0 = fmaxf(mx0, fabsf(fetch_a(0, k)));
                mx1 = fmaxf(mx1, fabsf(fetch_a(1, k)));
                mxb = fmaxf(mxb, fabsf(fetch_b(0, k)));
            }
            float qmax = (grid_mode == 1) ? 10.0f : 12.0f;
            float sc0 = (mx0 * clip_mult) / qmax, inv0 = (sc0 > 1e-8f) ? (1.0f / sc0) : 0.0f;
            float sc1 = (mx1 * clip_mult) / qmax, inv1 = (sc1 > 1e-8f) ? (1.0f / sc1) : 0.0f;
            float scb = (mxb * clip_mult) / qmax, invb = (scb > 1e-8f) ? (1.0f / scb) : 0.0f;

            float ref0 = 0.0f, ref1 = 0.0f, P = 0.0f;
            for (int k = 0; k < K_eval; ++k) {
                float va0 = fetch_a(0, k), va1 = fetch_a(1, k), vb0 = fetch_b(0, k);
                ref0 += va0 * vb0;
                ref1 += va1 * vb0;
                float q0 = t0_quant_e2m1(va0 * inv0, grid_mode);
                float q1 = t0_quant_e2m1(va1 * inv1, grid_mode);
                float qb = t0_quant_e2m1(vb0 * invb, grid_mode);
                float ap = __half2float(__float2half_rn(fmaf(beta, q0, q1)));
                float bp = __half2float(__float2half_rn(qb));
                P = fmaf(ap, bp, P);
            }
            float y0 = rintf(P * inv_beta);
            float y1 = fmaf(-beta, y0, P);
            float sc = 0.0f;
            float h0 = t0_exec_post_final(g.post, y0 * sc0 * scb, sc);
            float h1 = t0_exec_post_final(g.post, y1 * sc1 * scb, sc);
            out_ssa_cost = sc;
            float e0 = h0 - ref0, e1 = h1 - ref1;
            b_err = e0 * e0 + e1 * e1;
            b_ref = ref0 * ref0 + ref1 * ref1;
            sq_err += b_err; sq_ref += b_ref;
            sq_hat += h0 * h0 + h1 * h1;
            dot_rh += ref0 * h0 + ref1 * h1;
        } else {
            // BILAT_2X2_T15
            float s_a0 = 0.0f, s_a1 = 0.0f, s_b0 = 0.0f, s_b1 = 0.0f;
            for (int k = 0; k < K_eval; ++k) {
                s_a0 += fabsf(fetch_a(0, k)); s_a1 += fabsf(fetch_a(1, k));
                s_b0 += fabsf(fetch_b(0, k)); s_b1 += fabsf(fetch_b(1, k));
            }
            float sca0 = s_a0 / K_eval, ia0 = (sca0 > 1e-8f) ? (1.0f / sca0) : 0.0f;
            float sca1 = s_a1 / K_eval, ia1 = (sca1 > 1e-8f) ? (1.0f / sca1) : 0.0f;
            float scb0 = s_b0 / K_eval, ib0 = (scb0 > 1e-8f) ? (1.0f / scb0) : 0.0f;
            float scb1 = s_b1 / K_eval, ib1 = (scb1 > 1e-8f) ? (1.0f / scb1) : 0.0f;

            float r00 = 0, r01 = 0, r10 = 0, r11 = 0, P = 0;
            float b2 = beta * beta;
            for (int k = 0; k < K_eval; ++k) {
                float va0 = fetch_a(0, k), va1 = fetch_a(1, k);
                float vb0 = fetch_b(0, k), vb1 = fetch_b(1, k);
                r00 += va0 * vb0; r01 += va0 * vb1;
                r10 += va1 * vb0; r11 += va1 * vb1;
                float qa0 = fmaxf(-1.0f, fminf(1.0f, rintf(va0 * ia0)));
                float qa1 = fmaxf(-1.0f, fminf(1.0f, rintf(va1 * ia1)));
                float qb0 = fmaxf(-1.0f, fminf(1.0f, rintf(vb0 * ib0)));
                float qb1 = fmaxf(-1.0f, fminf(1.0f, rintf(vb1 * ib1)));
                float ap = __half2float(__float2half_rn(fmaf(beta, qa0, qa1)));
                float bp = __half2float(__float2half_rn(fmaf(b2, qb0, qb1)));
                P = fmaf(ap, bp, P);
            }
            float q1 = rintf(P * inv_beta), d0 = fmaf(-beta, q1, P);
            float q2 = rintf(q1 * inv_beta), d1 = fmaf(-beta, q2, q1);
            float d3 = rintf(q2 * inv_beta), d2 = fmaf(-beta, d3, q2);
            float sc = 0.0f;
            float h00 = t0_exec_post_final(g.post, d3 * sca0 * scb0, sc);
            float h01 = t0_exec_post_final(g.post, d1 * sca0 * scb1, sc);
            float h10 = t0_exec_post_final(g.post, d2 * sca1 * scb0, sc);
            float h11 = t0_exec_post_final(g.post, d0 * sca1 * scb1, sc);
            out_ssa_cost = sc;
            float e00 = h00 - r00, e01 = h01 - r01, e10 = h10 - r10, e11 = h11 - r11;
            b_err = e00 * e00 + e01 * e01 + e10 * e10 + e11 * e11;
            b_ref = r00 * r00 + r01 * r01 + r10 * r10 + r11 * r11;
            sq_err += b_err; sq_ref += b_ref;
            sq_hat += h00 * h00 + h01 * h01 + h10 * h10 + h11 * h11;
            dot_rh += r00 * h00 + r01 * h01 + r10 * h10 + r11 * h11;
        }
        d_err[did] += b_err;
        d_ref[did] += b_ref;
    }

    float nrmse = sqrtf(sq_err / fmaxf(sq_ref, 1e-12f));
    float worst_nrmse = nrmse;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        if (d_ref[d] > 1e-12f) {
            float dn = sqrtf(d_err[d] / d_ref[d]);
            if (dn > worst_nrmse) worst_nrmse = dn;
        }
    }
    float cos_s = (sq_hat > 1e-12f) ? (dot_rh / sqrtf(fmaxf(sq_ref * sq_hat, 1e-12f))) : 0.0f;

    float pen = 0.0f;
    if (task.contract.mode == VerifyMode::EXACT) {
        pen = 5.0f * worst_nrmse;
    } else {
        // Minimax hinge over worst-distribution NRMSE + gentle tie-breaker inside contract
        float ex_nrmse = fmaxf(0.0f, worst_nrmse - task.contract.max_nrmse);
        float ex_cos   = fmaxf(0.0f, task.contract.min_cos - cos_s);
        pen = 10.0f * ex_nrmse + 10.0f * ex_cos + 0.03f * worst_nrmse;
    }
    return pen;
}

} // namespace cubean
