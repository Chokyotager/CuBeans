// CuBean Phase 1 Test 1: ArchProfile Auto-Prober & Backend Registry Self-Test
#include "cubean/arch_profile.h"
#include "cubean/dsl_ir.h"
#include "cubean/static_verify.h"
#include "backends/registry.h"
#include <cstdio>

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        fprintf(stderr, "No CUDA GPUs found!\n");
        return 1;
    }
    printf("Detected %d CUDA GPU(s).\n", dev_cnt);

    for (int d = 0; d < dev_cnt; ++d) {
        cubean::ArchProfile prof{};
        if (!cubean::probe_arch_profile(d, prof, /*force_rebench=*/(d == 0))) {
            fprintf(stderr, "Failed to probe GPU %d\n", d);
            return 1;
        }
        auto be = cubean::create_best_backend(prof);
        printf("Selected ArchBackend for GPU %d: %s\n", d, be->backend_name());
        cubean::print_arch_profile(prof);

        // Verify static verifier accepts default genome on this GPU
        cubean::CuBeanGenome g = cubean::make_default_genome(0);
        // Set BK = 32 (rep_k_idx=3 for atom k=4, or rep_k_idx=1 for atom k=16)
        g.tile.rep_k_idx = (prof.atoms[0].k == 4) ? 3 : 1;
        cubean::TaskSpec task{};
        auto sv = cubean::static_verify_genome(g, prof, *be, task);
        printf("  Default genome: %s\n", cubean::genome_summary(g, prof).c_str());
        printf("  Static verify:  ok=%d swz_col=%d uncov=%d races=%d smem=%dB est_regs=%d (%s)\n",
               sv.ok, sv.swizzle_collisions, sv.uncovered_outputs, sv.race_writes,
               sv.res.smem_bytes, sv.res.est_regs_per_thread, sv.message.c_str());
        if (!sv.ok) {
            fprintf(stderr, "FAIL: default genome did not pass static verification!\n");
            return 1;
        }
    }
    printf("\n[PASS] test_arch_probe completed cleanly across all GPUs!\n");
    return 0;
}
