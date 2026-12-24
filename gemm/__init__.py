"""CuBeans Generalized Multi-Regime Evolved GEMM (`gemm/`).

A shape-polymorphic, zero-handwritten-CUDA GEMM portfolio powered by Bean v0.5.2 that works at
**any and all** `(M, N, K)` shapes by pairing:
1. Pure-Bean Tensor-Core, fused Global->SMEM operand views (`f8e4m3`/`f8e5m2`/`i8`, `clamp`,
   linear K-folds, `1xBK` `block_scale`, `k_gather`), native 2:4 sparse MMA (`contract_sp24`),
   single-CTA fused multi-branch bulk+outlier kernels, and hoisted tile/sub-K skipping,
2. Native `.gbean v2` constant-pool & ISA evolution (`mutate_v2_genome_full`) + `.cbean`
   Lean 4 verified Operator Capsules with CuBeans host `prepare_hook`, and
3. An O(1) runtime shape router (`GeneralizedGEMM`), CUDA-Graph Pareto evaluation, and
   universal drop-in `CuBeansLinear`.
"""

from gemm.regimes import (
    GEMMRegime,
    GEMM_REGIMES,
    classify_shape,
    default_gemm_warm_starts,
    eval_router_tree,
    fit_router_tree,
)
from gemm.evolver import (
    evolve_gemm_portfolio,
    evolve_sparse_gbean_v2,
    fit_gemm_router,
    load_portfolio,
    save_portfolio,
)
from gemm.router import GeneralizedGEMM
from gemm.approx import (
    ApproxGEMMCandidate,
    ApproxGEMMResult,
    evolve_approx_gemm,
    evolve_gemm_bitter_lesson,
)
from gemm.gp_bean import (
    BeanBranchGene,
    BeanProgramGenome,
    BeanScheduleGene,
    BeanStageGene,
    GPBeanIndividual,
    GPBeanResult,
    bench_cuda_graph_us,
    evolve_bean_gp_gemm,
    materialize_genome_runner,
    synthesize_bean_stage_source,
    synthesize_fused_multibranch_source,
    synthesize_fused_view_stage_source,
)
from gemm.linear import (
    CuBeansLinear,
    ReplaceLinearsReport,
    replace_all_linears,
)
from gemm.capsule_v3 import (
    CBeanExportSummary,
    V3CapsuleExportSummary,
    W4_LUT_BEAN_SOURCES,
    build_gemm_capsule_v3,
    build_gemm_cbean,
    export_and_verify_capsule_v3,
    export_and_verify_cbean,
    make_cubeans_prepare_hook,
    pack_w4_lut_u32,
    prepare_gemm_capsule_state,
)
from gemm.bench import (
    CudaGraphParetoEntry,
    evaluate_pareto_cuda_graph,
)
from gemm.sparse_evo import (
    GBeanV2Candidate,
    GBeanV2EvoResult,
    V052_EXPAND_OPS,
    evolve_gbean_v2_sparse_gemm,
    make_hoisted_affine_band_gemm,
    make_hoisted_block_mask_gemm,
    make_hoisted_row_energy_ballot_gemm,
    make_kmask_skip_gemm,
    make_subk_slice_gemm,
    make_v052_mutation_config,
    mutate_v052_gbean_genome,
    seed_gbean_v2_from_source,
)
from gemm.accelerate_v3 import (
    V3AccelerateReport,
    accelerate_decoder_model_v3,
)
from gemm.bitter_lesson_v3 import (
    BitterModelEvolutionResult,
    BitterModelParetoPoint,
    EvolvedCoreKernel,
    apply_bitter_genome,
    evolve_model_bitter_lesson,
    evolve_unrestricted_core_kernel,
)
from gemm.sparse_evo import (
    BeanScheduleGene as SparseBeanScheduleGene,
    CompiledSparseGEMM,
    EvolvedSparseLinear,
    SparseBranchGene,
    SparseGEMMGenome,
    SparseTrainingContext,
    Stage1ParetoResult,
    compile_sparse_genome,
    run_stage1_pareto_evolution,
    run_stage2_training_validation,
)

__all__ = [
    "GEMMRegime",
    "GEMM_REGIMES",
    "classify_shape",
    "default_gemm_warm_starts",
    "eval_router_tree",
    "fit_router_tree",
    "evolve_gemm_portfolio",
    "evolve_sparse_gbean_v2",
    "fit_gemm_router",
    "load_portfolio",
    "save_portfolio",
    "GeneralizedGEMM",
    "ApproxGEMMCandidate",
    "ApproxGEMMResult",
    "evolve_approx_gemm",
    "evolve_gemm_bitter_lesson",
    "BeanBranchGene",
    "BeanProgramGenome",
    "BeanScheduleGene",
    "BeanStageGene",
    "GPBeanIndividual",
    "GPBeanResult",
    "bench_cuda_graph_us",
    "evolve_bean_gp_gemm",
    "materialize_genome_runner",
    "synthesize_bean_stage_source",
    "synthesize_fused_multibranch_source",
    "synthesize_fused_view_stage_source",
    "CuBeansLinear",
    "ReplaceLinearsReport",
    "replace_all_linears",
    "CBeanExportSummary",
    "V3CapsuleExportSummary",
    "W4_LUT_BEAN_SOURCES",
    "build_gemm_capsule_v3",
    "build_gemm_cbean",
    "export_and_verify_capsule_v3",
    "export_and_verify_cbean",
    "make_cubeans_prepare_hook",
    "pack_w4_lut_u32",
    "prepare_gemm_capsule_state",
    "CudaGraphParetoEntry",
    "evaluate_pareto_cuda_graph",
    "GBeanV2Candidate",
    "GBeanV2EvoResult",
    "V052_EXPAND_OPS",
    "evolve_gbean_v2_sparse_gemm",
    "make_hoisted_affine_band_gemm",
    "make_hoisted_block_mask_gemm",
    "make_hoisted_row_energy_ballot_gemm",
    "make_kmask_skip_gemm",
    "make_subk_slice_gemm",
    "make_v052_mutation_config",
    "mutate_v052_gbean_genome",
    "seed_gbean_v2_from_source",
    "V3AccelerateReport",
    "accelerate_decoder_model_v3",
    "BitterModelEvolutionResult",
    "BitterModelParetoPoint",
    "EvolvedCoreKernel",
    "apply_bitter_genome",
    "evolve_model_bitter_lesson",
    "evolve_unrestricted_core_kernel",
    "SparseBeanScheduleGene",
    "CompiledSparseGEMM",
    "EvolvedSparseLinear",
    "SparseBranchGene",
    "SparseGEMMGenome",
    "SparseTrainingContext",
    "Stage1ParetoResult",
    "compile_sparse_genome",
    "run_stage1_pareto_evolution",
    "run_stage2_training_validation",
]
