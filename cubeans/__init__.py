"""CuBeans — Evolutionarily optimized, formally verified GPU ML kernel library powered by Bean.

Quick start:
    import cubeans

    # 1. Drop-in model acceleration
    model = cubeans.compile(model, mode="default", dtype="bf16")
    # or: model = torch.compile(model, backend=cubeans.backend)

    # 2. Drop-in layers & functional ops (torch.ops.cubeans.*)
    norm = cubeans.nn.RMSNorm(4096)
    out  = cubeans.ops.flash_attention(q, k, v, causal=True)

    # 3. Host autotuning, evolution & L2-flushed benchmarking
    cubeans.autotune("norm/rmsnorm_fwd", shapes={"R": 4096, "D": 4096})
    report = cubeans.benchmark(op="rmsnorm", baselines=["torch_eager", "torch_compile"])
"""

from __future__ import annotations

__version__ = "0.1.0a1"

from cubeans import library, runtime
from cubeans.library import KernelSpecInfo, list_kernels, resolve_spec
from cubeans.runtime import (
    get_default_cache,
    get_hardware_summary as hardware_info,
)

try:
    from cubeans.runtime.cuda_graph import CUDAGraphModule, capture_cuda_graph
    from cubeans import bench, evolve as _evolve_mod, integrations, mega, nn, ops, optim
    from cubeans.bench import BenchmarkReport, benchmark
    from cubeans.evolve import (
        AccuracySpec,
        AutotuneResult,
        BilevelSurrogateOptimizer,
        CandidateOutcome,
        CompiledUnbiasedGemmFB,
        CompiledUnbiasedSDPAFB,
        EvolutionConstraints,
        EvolutionSpace,
        EvolutionaryOptimizer,
        EvolvedLinear,
        EvolvedOp,
        EvolvedParetoPoint,
        EvolutionResult,
        MAPElitesOptimizer,
        MegaEvolutionResult,
        MegaParetoEntry,
        MemoryParetoEntry,
        MemoryPolicyResult,
        PTEMCSurrogateOptimizer,
        ParetoEntry,
        PolicyParetoEntry,
        PolicySearchResult,
        RandomSearchOptimizer,
        SurrogateMAPElitesOptimizer,
        UnbiasedGemmFBRecord,
        UnbiasedSDPAFBRecord,
        apply_memory_policy,
        apply_model_policy,
        autotune,
        build_sdpa_workloads,
        compile_cbean_dag,
        compile_lossy_model,
        compile_unbiased_gemm_fb,
        compile_unbiased_sdpa_fb,
        describe_evolution_boundaries,
        distill_sparse_recovery,
        evolve,
        evolve_cbean_dag,
        evolve_einsum,
        evolve_megakernel,
        evolve_memory_policy,
        evolve_model_policy,
        evolve_op,
        evolve_precision,
        evolve_sparsity,
        evolve_unbiased_gemm_fb,
        evolve_unbiased_sdpa_fb,
        load_cbean,
        materialize_sparse_model,
        resolve_optimizer,
    )
    from cubeans.integrations import (
        apply_to_model,
        backend,
        backend_eager,
        backend_min_memory,
        backend_min_memory_eager,
        compile,
    )
    from cubeans.ops import get_runtime_config as get_config, set_runtime_config as set_config
    _HAS_TORCH = True
except ModuleNotFoundError as _e:
    if _e.name != "torch":
        raise
    _HAS_TORCH = False


def cache_stats():
    """Return persistent disk cache statistics (`~/.cache/cubeans`)."""
    return get_default_cache().stats()


def clear_cache(*, clear_tuned: bool = False) -> None:
    """Clear compiled `.so` kernels (and optionally locally autotuned schedules)."""
    if _HAS_TORCH:
        from cubeans.ops.torch_ops import clear_fast_kernel_cache
        clear_fast_kernel_cache()
    get_default_cache().clear(clear_tuned=clear_tuned)


__all__ = [
    "AccuracySpec",
    "AutotuneResult",
    "BenchmarkReport",
    "BilevelSurrogateOptimizer",
    "CUDAGraphModule",
    "CandidateOutcome",
    "CompiledUnbiasedGemmFB",
    "CompiledUnbiasedSDPAFB",
    "EvolutionConstraints",
    "EvolutionSpace",
    "EvolutionaryOptimizer",
    "EvolvedLinear",
    "EvolvedOp",
    "EvolvedParetoPoint",
    "EvolutionResult",
    "KernelSpecInfo",
    "MAPElitesOptimizer",
    "MegaEvolutionResult",
    "MegaParetoEntry",
    "MemoryParetoEntry",
    "MemoryPolicyResult",
    "PTEMCSurrogateOptimizer",
    "ParetoEntry",
    "PolicyParetoEntry",
    "PolicySearchResult",
    "RandomSearchOptimizer",
    "SurrogateMAPElitesOptimizer",
    "UnbiasedGemmFBRecord",
    "UnbiasedSDPAFBRecord",
    "__version__",
    "apply_memory_policy",
    "apply_model_policy",
    "apply_to_model",
    "autotune",
    "backend",
    "backend_eager",
    "backend_min_memory",
    "backend_min_memory_eager",
    "bench",
    "benchmark",
    "build_sdpa_workloads",
    "cache_stats",
    "clear_cache",
    "compile",
    "compile_lossy_model",
    "compile_unbiased_gemm_fb",
    "compile_unbiased_sdpa_fb",
    "distill_sparse_recovery",
    "evolve",
    "evolve_einsum",
    "evolve_megakernel",
    "evolve_memory_policy",
    "evolve_model_policy",
    "evolve_op",
    "evolve_precision",
    "evolve_sparsity",
    "evolve_unbiased_gemm_fb",
    "evolve_unbiased_sdpa_fb",
    "get_config",
    "load_cbean",
    "hardware_info",
    "integrations",
    "library",
    "materialize_sparse_model",
    "list_kernels",
    "mega",
    "nn",
    "ops",
    "optim",
    "resolve_optimizer",
    "resolve_spec",
    "runtime",
    "set_config",
]
