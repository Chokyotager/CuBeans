"""CuBeans host JIT runtime, persistent cache, hardware probing, and 4-tier fallback dispatch."""

from cubeans.runtime.cache import DiskCache, get_cache_dir, get_default_cache
from cubeans.runtime.cuda_graph import CUDAGraphModule, capture_cuda_graph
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

__all__ = [
    "BeanJITKernel",
    "CUDAGraphModule",
    "DiskCache",
    "DispatchDecision",
    "DispatchTier",
    "HardwareSummary",
    "capture_cuda_graph",
    "compile_kernel",
    "ensure_bean_on_path",
    "get_bean_version",
    "get_cache_dir",
    "get_default_cache",
    "get_hardware_summary",
    "select_schedule",
]
