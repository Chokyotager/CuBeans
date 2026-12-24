"""CuBeans Generalized Multi-Regime Evolved GEMM (`gemm/`).

A shape-polymorphic, zero-handwritten-CUDA GEMM portfolio that works at **any and all**
`(M, N, K)` shapes by pairing:
1. Pure-Bean Tensor-Core & GEMV schedule evolution across canonical shape regimes
   (decode, small-batch, small-GEMM, wide-projection, deep-K, large-square, irregular),
2. Global warm-start + Parallel-Tempering Evolutionary Monte Carlo (`PT_EMC`), and
3. An O(1) runtime shape router (`GeneralizedGEMM`) that dispatches any `(M, N, K)`
   to the matching evolved champion kernel.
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
    evolve_bean_gp_gemm,
    materialize_genome_runner,
    synthesize_bean_stage_source,
)
from gemm.linear import (
    CuBeansLinear,
    ReplaceLinearsReport,
    replace_all_linears,
)
from gemm.capsule_v3 import (
    V3CapsuleExportSummary,
    W4_LUT_BEAN_SOURCES,
    build_gemm_capsule_v3,
    export_and_verify_capsule_v3,
    pack_w4_lut_u32,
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
    "evolve_bean_gp_gemm",
    "materialize_genome_runner",
    "synthesize_bean_stage_source",
    "CuBeansLinear",
    "ReplaceLinearsReport",
    "replace_all_linears",
    "V3CapsuleExportSummary",
    "W4_LUT_BEAN_SOURCES",
    "build_gemm_capsule_v3",
    "export_and_verify_capsule_v3",
    "pack_w4_lut_u32",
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
