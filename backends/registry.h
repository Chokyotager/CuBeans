#pragma once
// CuBean — Architecture-Agnostic Backend Registry
//
// Selects the optimal specialized backend for any CUDA GPU SM:
//   - sm_70      -> Sm70VoltaBackend   (PTX mma.m8n8k4 + 96KB split-SMEM)
//   - sm_80..89  -> Sm80AmpereBackend  (PTX mma.m16n8k16 + cp.async + ldmatrix)
//   - sm_90+     -> Sm90HopperBackend  (PTX wgmma.m64n64k16 + SMEM descriptors)
//   - fallback   -> GenericWmmaBackend (portable nvcuda::wmma on any SM >= 70)

#include "generic_wmma.h"
#include "sm70_volta.h"
#include "sm80_ampere.h"
#include "sm90_hopper.h"
#include <memory>
#include <string>

namespace cubean {

inline std::unique_ptr<ArchBackend> create_best_backend(ArchProfile &prof) {
    std::unique_ptr<ArchBackend> be;
    if (prof.sm_arch >= 90) {
        be = std::make_unique<Sm90HopperBackend>();
    } else if (prof.sm_arch >= 80) {
        be = std::make_unique<Sm80AmpereBackend>();
    } else if (prof.sm_arch == 70) {
        be = std::make_unique<Sm70VoltaBackend>();
    } else {
        be = std::make_unique<GenericWmmaBackend>();
    }
    be->populate_atoms(prof);
    return be;
}

inline std::unique_ptr<ArchBackend> create_backend_by_name(const std::string &name, ArchProfile &prof) {
    std::unique_ptr<ArchBackend> be;
    if (name == "sm70_volta")       be = std::make_unique<Sm70VoltaBackend>();
    else if (name == "sm80_ampere") be = std::make_unique<Sm80AmpereBackend>();
    else if (name == "sm90_hopper") be = std::make_unique<Sm90HopperBackend>();
    else                            be = std::make_unique<GenericWmmaBackend>();
    be->populate_atoms(prof);
    return be;
}

} // namespace cubean
