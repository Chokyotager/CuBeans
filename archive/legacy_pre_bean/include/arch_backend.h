#pragma once
// CuBean — Architecture-Agnostic Backend Plugin Interface
//
// Each GPU architecture implements this thin interface (~10% of codebase),
// while the DSL IR, static verifier, PT-DHMC engine, and 7-layer anti-hack
// harness remain 100% architecture-agnostic.

#include "arch_profile.h"
#include "dsl_ir.h"
#include <memory>
#include <string>

namespace cubean {

struct FragCoord {
    int row;
    int col;
};

struct ResourceEst {
    int   smem_bytes;
    int   est_regs_per_thread;
    int   est_spill_bytes;
    int   threads_per_cta;
    int   ctas_per_sm;
    float occupancy;
    float est_bank_conflict_factor; // 1.0 = conflict-free
    bool  fits_hardware;
    std::string reason;
};

class ArchBackend {
public:
    virtual ~ArchBackend() = default;

    virtual const char *backend_name() const = 0;

    // Populate ArchProfile::atoms[] with native + portable atoms for this SM
    virtual void populate_atoms(ArchProfile &prof) const = 0;

    // Canonical fragment element mapping for static race/coverage verification
    virtual FragCoord frag_C_coord(int atom_id, int lane, int elem) const = 0;

    // Deterministic static resource estimator (used by Tier 0 & static verifier)
    virtual ResourceEst estimate_resources(const CuBeanGenome &g, const ArchProfile &p) const = 0;

    // Emit complete, self-contained CUDA kernel source for a single CuBeanGenome
    // (no heavy headers; compiles cleanly via NVRTC + Driver API!)
    virtual std::string emit_gemm_kernel(
        const CuBeanGenome &g,
        const ArchProfile &p,
        const std::string &kernel_name
    ) const = 0;
};

} // namespace cubean
