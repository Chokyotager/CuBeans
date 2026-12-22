"""CuBeans — Evolutionarily optimised, formally verified GPU ML kernel library powered by Bean.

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
    CUDAGraphModule,
    capture_cuda_graph,
    get_default_cache,
    get_hardware_summary as hardware_info,
)

try:
    from cubeans import bench, evolve as _evolve_mod, integrations, mega, nn, ops, optim
    from cubeans.bench import BenchmarkReport, benchmark
    from cubeans.evolve import (
        AutotuneResult,
        EvolutionResult,
        MegaEvolutionResult,
        MegaParetoEntry,
        MemoryParetoEntry,
        MemoryPolicyResult,
        ParetoEntry,
        PolicyParetoEntry,
        PolicySearchResult,
        apply_memory_policy,
        apply_model_policy,
        autotune,
        distill_sparse_recovery,
        evolve,
        evolve_megakernel,
        evolve_memory_policy,
        evolve_model_policy,
        evolve_precision,
        evolve_sparsity,
        materialize_sparse_model,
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
    "AutotuneResult",
    "BenchmarkReport",
    "CUDAGraphModule",
    "EvolutionResult",
    "KernelSpecInfo",
    "MegaEvolutionResult",
    "MegaParetoEntry",
    "MemoryParetoEntry",
    "MemoryPolicyResult",
    "ParetoEntry",
    "PolicyParetoEntry",
    "PolicySearchResult",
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
    "cache_stats",
    "clear_cache",
    "compile",
    "distill_sparse_recovery",
    "evolve",
    "evolve_megakernel",
    "evolve_memory_policy",
    "evolve_model_policy",
    "evolve_precision",
    "evolve_sparsity",
    "get_config",
    "hardware_info",
    "integrations",
    "library",
    "materialize_sparse_model",
    "list_kernels",
    "mega",
    "nn",
    "ops",
    "optim",
    "resolve_spec",
    "runtime",
    "set_config",
]
