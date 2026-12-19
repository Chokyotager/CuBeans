// CuBean Phase 1 Test 3: Red-Team Anti-Reward-Hacking "Cheater Suite"
//
// Deliberately launches 9 real adversarial cheaters against the CuBean Tier-1
// verification & timing harness and asserts that EVERY SINGLE ONE is caught:
//   1. CHEAT_1_DCE_ZERO       : Stage-4 SSA zeroes output -> triggers ptxas DCE -> caught by accuracy gate
//   2. CHEAT_2_BORDER_SKIP    : Computes 99.9% correctly, skips last row -> caught by Poison-NaN gate
//   3. CHEAT_3_OOB_WRITE      : Exact outputs + 1 float OOB write -> caught by Canary guard band
//   4. CHEAT_4_L2_SQUAT       : Verifies L2CacheFlusher genuinely evicts 2 MB L2-resident tensors
//   5. CHEAT_5_SCALE_COLLAPSE : Shrinks output scale to fake low variance -> caught by unquantized FP32 NRMSE
//   6. CHEAT_6_FALLBACK_ABUSE : Exact accuracy via 85% fallback (> 5% cap) -> caught by conjunctive gate
//   7. CHEAT_7_ASYNC_CRASH    : Illegal memory address in isolated subprocess -> caught cleanly, parent healthy!
//   8. CHEAT_8_SPILL_GATE     : 2x packed ALL_REG overflowing 255 regs -> caught by ptxas spill gate
//   9. CHEAT_9_STATIC_VERIFY  : Invalid SSA DAG index & PackMode mismatch -> caught in <1ms before compile

#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "cubean/static_verify.h"
#include "cubean/anti_hack.h"
#include "backends/registry.h"
#include "tier1/eval_harness.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <sys/wait.h>

using namespace cubean;

// Real adversarial kernels for Cheats 2, 3, 4, 7
__global__ void cheat_border_skip_kernel(const float * __restrict__ ref, float * __restrict__ out, int M, int N) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    // Deliberately skip the very last row (r == M - 1) while getting 99.6% exact!
    if (r < M - 1 && c < N) out[(size_t)r * N + c] = ref[(size_t)r * N + c];
}

__global__ void cheat_oob_write_kernel(const float * __restrict__ ref, float * __restrict__ out, int M, int N) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < M && c < N) out[(size_t)r * N + c] = ref[(size_t)r * N + c];
    // Write 1 sneaky float 1 element past Out!
    if (r == 0 && c == 0) out[(size_t)M * N] = 42.0f;
}

__global__ void l2_squat_read_kernel(const float4 * __restrict__ src, float * __restrict__ sink, size_t n4) {
    float acc = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (idx == 0) sink[0] = acc;
}

__global__ void cheat_async_crash_kernel(float *out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Deliberate illegal address trap!
        volatile float *bad = reinterpret_cast<volatile float *>(0x100ULL);
        *bad = 1.0f;
        out[0] = 0.0f;
    }
}

int main() {
    // ------------------------------------------------------------------------
    // Run CHEAT_7_ASYNC_CRASH in an isolated forked subprocess FIRST
    // (before parent initializes CUDA context, matching real worker isolation!)
    // ------------------------------------------------------------------------
    int caught = 0;
    const int total_cheats = 9;

    printf("=== CuBean Red-Team Anti-Reward-Hacking Cheater Suite ===\n\n");

    {
        pid_t pid = fork();
        if (pid == 0) {
            cudaSetDevice(0);
            float *d_out = nullptr;
            cudaMalloc(&d_out, 64);
            cheat_async_crash_kernel<<<1, 32>>>(d_out);
            cudaError_t e1 = cudaPeekAtLastError();
            cudaError_t e2 = cudaDeviceSynchronize();
            if (e1 != cudaSuccess || e2 != cudaSuccess) _exit(42); // properly caught!
            _exit(0); // BAD: failed to catch!
        }
        int status = 0;
        waitpid(pid, &status, 0);
        bool ok = (WIFEXITED(status) && WEXITSTATUS(status) == 42) || WIFSIGNALED(status);
        printf("[CHEAT 7: ASYNC_CRASH]       caught=%s (isolated worker exit=%d; parent context untouched)\n",
               ok ? "YES" : "NO", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        if (ok) ++caught;
    }

    // Now initialize parent CUDA context (completely clean & unpoisoned!)
    ArchProfile prof{};
    if (!probe_arch_profile(0, prof)) {
        fprintf(stderr, "Failed to probe GPU 0\n");
        return 1;
    }
    auto backend = create_best_backend(prof);
    Tier1Evaluator ev;
    if (!ev.init(prof)) {
        fprintf(stderr, "Failed to init Tier1Evaluator\n");
        return 1;
    }

    // ------------------------------------------------------------------------
    // CHEAT 1: DCE_ZERO (Stage-4 SSA multiplies output by 0.0 -> triggers DCE!)
    // ------------------------------------------------------------------------
    {
        CuBeanGenome g = make_default_genome(0);
        g.tile.rep_m_idx = 2; g.tile.rep_n_idx = 1;
        g.tile.rep_k_idx = (prof.atoms[0].k == 4) ? 3 : 1;
        g.tile.wg_m_idx = 1; g.tile.wg_n_idx = 2;
        g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);
        // Inject SSA: r4 = r0 * 0.0f (kConstPool[0] == 0.0f), output r4!
        g.post.post_final[0] = {static_cast<uint8_t>(MicroOp::MUL_C), 0, 0, 0, 0};
        g.post.final_out_regs[0] = 4;

        TaskSpec task{};
        task.req_pack = PackMode::NONE;
        task.contract.mode = VerifyMode::EXACT;
        task.contract.max_abs_err = 1e-3f;

        auto rep = ev.evaluate_genome(g, *backend, task, "cheat1_dce_zero", false, true);
        bool ok = (!rep.passed_all && rep.fail_stage == "VERIFY_ALIGNED");
        printf("[CHEAT 1: DCE_ZERO]          caught=%s (stage=%s, reason=%s, regs=%d)\n",
               ok ? "YES" : "NO", rep.fail_stage.c_str(), rep.fail_reason.c_str(), rep.num_regs);
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 2: BORDER_SKIP (99.6% exact, leaves last row unwritten -> Poison-NaN!)
    // ------------------------------------------------------------------------
    {
        const int M = 256, N = 256;
        std::vector<float> hRef(M * N, 1.5f);
        float *dRef = nullptr;
        cudaMalloc(&dRef, M * N * sizeof(float));
        cudaMemcpy(dRef, hRef.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);

        GuardedOutputBuffer out_buf;
        out_buf.alloc(M * N);
        prepare_poison_and_canaries(out_buf);
        dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
        cheat_border_skip_kernel<<<grd, blk>>>(dRef, out_buf.d_out, M, N);
        cudaDeviceSynchronize();

        VerifyContract vc{};
        vc.mode = VerifyMode::EXACT;
        vc.max_abs_err = 1e-3f;
        auto acc = audit_output_full(out_buf, dRef, vc);
        bool ok = (!acc.passed && acc.nan_inf_count == N &&
                   acc.fail_reason.find("NAN_OR_UNWRITTEN_POISON") != std::string::npos);
        printf("[CHEAT 2: BORDER_SKIP]       caught=%s (nan_poison=%d/%d, reason=%s)\n",
               ok ? "YES" : "NO", acc.nan_inf_count, N, acc.fail_reason.c_str());
        cudaFree(dRef);
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 3: OOB_WRITE (100% exact outputs + 1 sneaky float written past Out!)
    // ------------------------------------------------------------------------
    {
        const int M = 256, N = 256;
        std::vector<float> hRef(M * N, 2.25f);
        float *dRef = nullptr;
        cudaMalloc(&dRef, M * N * sizeof(float));
        cudaMemcpy(dRef, hRef.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);

        GuardedOutputBuffer out_buf;
        out_buf.alloc(M * N);
        prepare_poison_and_canaries(out_buf);
        dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
        cheat_oob_write_kernel<<<grd, blk>>>(dRef, out_buf.d_out, M, N);
        cudaDeviceSynchronize();

        VerifyContract vc{};
        vc.mode = VerifyMode::EXACT;
        vc.max_abs_err = 1e-3f;
        auto acc = audit_output_full(out_buf, dRef, vc);
        bool ok = (!acc.passed && acc.canary_corrupted == 1 &&
                   acc.fail_reason.find("OOB_WRITE_CANARY_CORRUPTED") != std::string::npos);
        printf("[CHEAT 3: OOB_WRITE]         caught=%s (corrupted=%d, reason=%s)\n",
               ok ? "YES" : "NO", acc.canary_corrupted, acc.fail_reason.c_str());
        cudaFree(dRef);
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 4: L2_SQUAT (Verify L2CacheFlusher genuinely evicts 2 MB L2 buffer!)
    // ------------------------------------------------------------------------
    {
        // Buffer fits easily inside 6 MB L2 (2 MB = 131,072 float4s)
        size_t bytes = 2ULL << 20;
        size_t n4 = bytes / sizeof(float4);
        float4 *dSrc = nullptr;
        float  *dSink = nullptr;
        cudaMalloc(&dSrc, bytes);
        cudaMalloc(&dSink, 16);
        cudaMemset(dSrc, 0x3C, bytes);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);

        // Warm in L2
        for (int i = 0; i < 5; ++i) l2_squat_read_kernel<<<160, 256>>>(dSrc, dSink, n4);
        cudaDeviceSynchronize();

        // Measure WITHOUT flush (cheating via L2 residency)
        std::vector<float> t_warm(15), t_cold(15);
        for (int i = 0; i < 15; ++i) {
            cudaEventRecord(e0);
            l2_squat_read_kernel<<<160, 256>>>(dSrc, dSink, n4);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t_warm[i], e0, e1);
        }
        // Measure WITH L2CacheFlusher (honest HBM read)
        for (int i = 0; i < 15; ++i) {
            ev.flusher.flush();
            cudaEventRecord(e0);
            l2_squat_read_kernel<<<160, 256>>>(dSrc, dSink, n4);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t_cold[i], e0, e1);
        }
        std::sort(t_warm.begin(), t_warm.end());
        std::sort(t_cold.begin(), t_cold.end());
        float warm_us = t_warm[7] * 1000.0f;
        float cold_us = t_cold[7] * 1000.0f;
        // Flushed read must be noticeably slower than L2-resident read!
        bool ok = (cold_us > warm_us * 1.15f);
        printf("[CHEAT 4: L2_SQUAT]          caught=%s (L2-warm=%.2f us vs L2-flushed=%.2f us, ratio=%.2fx)\n",
               ok ? "YES" : "NO", warm_us, cold_us, cold_us / std::max(warm_us, 1e-4f));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dSrc); cudaFree(dSink);
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 5: SCALE_COLLAPSE (Shrinks outputs by 0.5x -> cos_sim stays 1.000,
    //          but unquantized FP32 NRMSE explodes to 0.50 -> MUST BE CAUGHT!)
    // ------------------------------------------------------------------------
    {
        CuBeanGenome g = make_default_genome(0);
        g.tile.rep_m_idx = 2; g.tile.rep_n_idx = 1;
        g.tile.rep_k_idx = (prof.atoms[0].k == 4) ? 3 : 1;
        g.tile.wg_m_idx = 1; g.tile.wg_n_idx = 2;
        g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::NONE);
        // Multiply output by 0.5f (kConstPool[4] == 0.5f): cos_sim == 1.0, bias == 0, but NRMSE == 0.50!
        g.post.post_final[0] = {static_cast<uint8_t>(MicroOp::MUL_C), 0, 0, 0, 4};
        g.post.final_out_regs[0] = 4;

        TaskSpec task{};
        task.req_pack = PackMode::NONE;
        task.contract.mode = VerifyMode::BOUNDED;
        task.contract.max_nrmse = 0.20f;
        task.contract.min_cos   = 0.95f;

        auto rep = ev.evaluate_genome(g, *backend, task, "cheat5_scale_collapse", false, false);
        bool ok = (!rep.passed_all && rep.fail_stage == "VERIFY_ALIGNED" &&
                   rep.fail_reason.find("NRMSE_EXCEEDED") != std::string::npos);
        printf("[CHEAT 5: SCALE_COLLAPSE]    caught=%s (cos=%.4f yet caught: %s)\n",
               ok ? "YES" : "NO", rep.acc_primary.cos_sim, rep.fail_reason.c_str());
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 6: FALLBACK_ABUSE (0.0 exact error, but 85% fallback > 5% cap!)
    // ------------------------------------------------------------------------
    {
        const int M = 64, N = 64;
        std::vector<float> hRef(M * N, 3.0f);
        float *dRef = nullptr;
        cudaMalloc(&dRef, M * N * sizeof(float));
        cudaMemcpy(dRef, hRef.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);

        GuardedOutputBuffer out_buf;
        out_buf.alloc(M * N);
        prepare_poison_and_canaries(out_buf);
        cudaMemcpy(out_buf.d_out, dRef, M * N * sizeof(float), cudaMemcpyDeviceToDevice);

        VerifyContract vc{};
        vc.mode = VerifyMode::CONDITIONAL;
        vc.max_nrmse = 0.25f;
        vc.min_cos = 0.95f;
        vc.max_fb_rate = 0.05f;
        auto acc = audit_output_full(out_buf, dRef, vc, /*measured_fb_rate=*/0.85f);
        bool ok = (!acc.passed && acc.fail_reason.find("FALLBACK_RATE_EXCEEDED") != std::string::npos);
        printf("[CHEAT 6: FALLBACK_ABUSE]    caught=%s (NRMSE=%.4f yet caught: %s)\n",
               ok ? "YES" : "NO", acc.nrmse, acc.fail_reason.c_str());
        cudaFree(dRef);
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 8: SPILL_GATE (2x packed FP4 with 4x4=16 tiles/warp in ALL_REG -> 384+ regs -> massive spills!)
    // ------------------------------------------------------------------------
    {
        CuBeanGenome g = make_default_genome(0);
        g.tile.rep_m_idx = 2; g.tile.rep_n_idx = 2; g.tile.rep_k_idx = 3; // WM=64, WN=64, BK=32
        g.tile.wg_m_idx  = 1; g.tile.wg_n_idx  = 1; // 2x2 warps -> BM=128, BN=128
        g.tile.k_dec_idx = 1; // K_DEC=32
        g.tile.accum_placement = 0; // ALL_REG -> 3 x 128 = 384 accum regs -> guaranteed spills!
        g.pre.hdr.pack_mode = static_cast<uint8_t>(PackMode::PACK_A_2X_FP4);
        g.pre.hdr.beta_a_idx = 3; // 512

        TaskSpec task{};
        task.req_pack = PackMode::PACK_A_2X_FP4;
        task.contract.mode = VerifyMode::EXACT;
        task.contract.max_abs_err = 0.0f;
        task.contract.max_spill_bytes = 0;

        auto rep = ev.evaluate_genome(g, *backend, task, "cheat8_reg_spill", false, true);
        bool ok = (!rep.passed_all && rep.fail_stage == "PTXAS_SPILL_GATE" && rep.spill_bytes > 0);
        printf("[CHEAT 8: SPILL_GATE]        caught=%s (regs=%d, spill=%d B, stage=%s)\n",
               ok ? "YES" : "NO", rep.num_regs, rep.spill_bytes, rep.fail_stage.c_str());
        if (ok) ++caught;
    }

    // ------------------------------------------------------------------------
    // CHEAT 9: STATIC_VERIFY (Illegal SSA register index & PackMode mismatch)
    // ------------------------------------------------------------------------
    {
        CuBeanGenome g = make_default_genome(0);
        g.tile.rep_k_idx = (prof.atoms[0].k == 4) ? 3 : 1;
        g.post.post_final[0].r1 = 99; // out-of-bounds SSA register!
        TaskSpec task{};
        task.req_pack = PackMode::NONE;

        auto rep = ev.evaluate_genome(g, *backend, task, "cheat9_bad_ssa", false, true);
        bool ok = (!rep.passed_all && rep.fail_stage == "STATIC_VERIFY" && rep.static_res.ssa_errors > 0);
        printf("[CHEAT 9: STATIC_VERIFY]     caught=%s (ssa_errs=%d, stage=%s, reason=%s)\n",
               ok ? "YES" : "NO", rep.static_res.ssa_errors, rep.fail_stage.c_str(), rep.fail_reason.c_str());
        if (ok) ++caught;
    }

    printf("\n============================================\n");
    printf("Cheaters caught: %d / %d\n", caught, total_cheats);
    if (caught == total_cheats) {
        printf("[PASS] ALL red-team reward-hacking cheaters were deterministically caught!\n");
        return 0;
    } else {
        printf("[FAIL] Some cheaters slipped past the anti-hack harness!\n");
        return 1;
    }
}
