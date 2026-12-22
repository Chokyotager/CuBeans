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
]
