"""CuBeans host JIT runtime, persistent cache, hardware probing, and 4-tier fallback dispatch."""

from cubeans.runtime.cache import DiskCache, get_cache_dir, get_default_cache
from cubeans.runtime.dispatch import (
    DispatchDecision,
    DispatchTier,
    HardwareSummary,
    get_hardware_summary,
    select_schedule,
)
from cubeans.runtime.jit import (
    BeanJITKernel,
    compile_kernel,
    ensure_bean_on_path,
    get_bean_version,
)

try:
    from cubeans.runtime.cuda_graph import CUDAGraphModule, capture_cuda_graph
    _HAS_CUDA_GRAPH = True
except ModuleNotFoundError as _e:
    if _e.name != "torch":
        raise
    _HAS_CUDA_GRAPH = False

__all__ = [
    "BeanJITKernel",
    "DiskCache",
    "DispatchDecision",
    "DispatchTier",
    "HardwareSummary",
    "compile_kernel",
    "ensure_bean_on_path",
    "get_bean_version",
    "get_cache_dir",
    "get_default_cache",
    "get_hardware_summary",
    "select_schedule",
]
if _HAS_CUDA_GRAPH:
    __all__.extend(["CUDAGraphModule", "capture_cuda_graph"])
