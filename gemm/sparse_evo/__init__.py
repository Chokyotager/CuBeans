"""Bean v0.5.2 Sparse, Fused-View, & Native `.gbean v2` Evolutionary GEMM Stack (`gemm/sparse_evo/`)."""

from gemm.sparse_evo.gbean_evolve import (
    GBeanV2Candidate,
    GBeanV2EvoResult,
    V052_EXPAND_OPS,
    evolve_gbean_v2_sparse_gemm,
    make_v052_mutation_config,
    mutate_v052_gbean_genome,
    seed_gbean_v2_from_source,
)
from gemm.sparse_evo.templates import (
    build_bean_sp24_source,
    make_hoisted_affine_band_gemm,
    make_hoisted_block_mask_gemm,
    make_hoisted_row_energy_ballot_gemm,
    make_kmask_skip_gemm,
    make_subk_slice_gemm,
    synthesize_fused_multibranch_source,
    synthesize_fused_view_stage_source,
)

__all__ = [
    "GBeanV2Candidate",
    "GBeanV2EvoResult",
    "V052_EXPAND_OPS",
    "build_bean_sp24_source",
    "evolve_gbean_v2_sparse_gemm",
    "make_hoisted_affine_band_gemm",
    "make_hoisted_block_mask_gemm",
    "make_hoisted_row_energy_ballot_gemm",
    "make_kmask_skip_gemm",
    "make_subk_slice_gemm",
    "make_v052_mutation_config",
    "mutate_v052_gbean_genome",
    "seed_gbean_v2_from_source",
    "synthesize_fused_multibranch_source",
    "synthesize_fused_view_stage_source",
]
