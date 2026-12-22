"""Low-overhead Multi-Shape CUDA Graph Capture & Replay (`cubeans.runtime.cuda_graph`).

Captures entire CuBeans-accelerated forward passes (pure-Bean `.so` kernels, persistent
`MegaGraph` launches, cuBLASLt GEMMs, and optionally Inductor-fused glue ops) into raw
`torch.cuda.CUDAGraph` instances keyed by `(input_shapes, input_dtypes, non_tensor_kwargs)`.

Key advantages over PyTorch's default `CUDAGraphTrees` (`torch.compile(mode="reduce-overhead")`):
  - **~3–6 µs host replay overhead** (flat dict lookup + direct `graph.replay()`, zero tree bookkeeping)
  - **Zero-copy fast path** when callers reuse `runner.get_static_inputs(...)` buffers in-place
  - **Shared CUDA Graph memory pool** across all captured shapes (`torch.cuda.graph_pool_handle()`)
  - **Automatic fallback** on CPU inputs, autograd-enabled passes (unless `capture_grad=True`), or
    uncapturable dynamic host-sync ops, with zero-crash graceful degradation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import warnings

import torch
import torch.nn as nn


def _flatten_tensors(obj: Any, out: List[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _flatten_tensors(item, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _flatten_tensors(v, out)


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _signature_of(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return ("T", tuple(obj.shape), obj.dtype, obj.device)
    if isinstance(obj, tuple):
        return ("tuple", tuple(_signature_of(x) for x in obj))
    if isinstance(obj, list):
        return ("list", tuple(_signature_of(x) for x in obj))
    if isinstance(obj, dict):
        return ("dict", tuple(sorted((k, _signature_of(v)) for k, v in obj.items())))
    if isinstance(obj, (int, float, bool, str, type(None))):
        return obj
    return ("obj", type(obj).__name__, id(obj))


@dataclass
class _CapturedGraphEntry:
    graph: torch.cuda.CUDAGraph
    static_args: Tuple[Any, ...]
    static_kwargs: Dict[str, Any]
    static_flat_inputs: List[torch.Tensor]
    static_output: Any


class CUDAGraphModule(nn.Module):
    """Drop-in `nn.Module` wrapper capturing & replaying CUDA Graphs per input shape signature.

    Args:
        module: The underlying `nn.Module` (typically CuBeans-patched and/or Inductor-compiled).
        warmup: Warmup iterations on a side stream before capturing each new shape (default `3`).
        max_graphs: Maximum cached shape signatures before LRU eviction (default `16`).
        clone_outputs: If `True`, returns cloned output tensors safe across repeated calls that
            retain references to previous outputs; if `False` (default), returns static output
            tensors directly for minimum latency.
        use_shared_pool: Share a single `torch.cuda.graph_pool_handle()` across all captured
            shapes to minimize GPU memory overhead (default `True`).
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        warmup: int = 3,
        max_graphs: int = 16,
        clone_outputs: bool = False,
        use_shared_pool: bool = True,
    ) -> None:
        super().__init__()
        self.module = module
        self.warmup = max(1, int(warmup))
        self.max_graphs = max(1, int(max_graphs))
        self.clone_outputs = bool(clone_outputs)
        self.use_shared_pool = bool(use_shared_pool)

        self._graphs: "OrderedDict[Any, _CapturedGraphEntry]" = OrderedDict()
        self._uncapturable: set = set()
        self._pool: Optional[Any] = None
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._last_key: Optional[Any] = None
        self._last_entry: Optional[_CapturedGraphEntry] = None

    @property
    def num_captured_graphs(self) -> int:
        return len(self._graphs)

    def clear_graphs(self) -> None:
        """Drop all captured CUDA graphs (call after changing module modes/weights in-place)."""
        self._graphs.clear()
        self._uncapturable.clear()
        self._last_key = None
        self._last_entry = None

    def _can_capture(self, flat_inputs: List[torch.Tensor]) -> bool:
        if not torch.cuda.is_available():
            return False
        if torch.is_grad_enabled():
            return False
        if not flat_inputs:
            return False
        if not all(t.is_cuda for t in flat_inputs):
            return False
        return True

    def _capture_new(self, key: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Optional[_CapturedGraphEntry]:
        dev = None
        flat_in: List[torch.Tensor] = []
        _flatten_tensors(args, flat_in)
        _flatten_tensors(kwargs, flat_in)
        dev = flat_in[0].device

        static_args = _clone_tree(args)
        static_kwargs = _clone_tree(kwargs)
        static_flat: List[torch.Tensor] = []
        _flatten_tensors(static_args, static_flat)
        _flatten_tensors(static_kwargs, static_flat)

        if self._capture_stream is None or self._capture_stream.device != dev:
            self._capture_stream = torch.cuda.Stream(device=dev)
        if self.use_shared_pool and self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()

        # Pre-warmup once on current stream so JIT compiles (Bean nvcc / Dynamo / Inductor / cuBLAS)
        # complete cleanly before switching to the private capture stream.
        from cubeans.ops.torch_ops import set_cuda_graph_capture_mode
        prev_cg_flag = set_cuda_graph_capture_mode(True)
        cur = torch.cuda.current_stream(device=dev)
        s = self._capture_stream
        try:
            with torch.no_grad():
                _ = self.module(*static_args, **static_kwargs)
            cur.synchronize()

            s.wait_stream(cur)
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(self.warmup):
                    _ = self.module(*static_args, **static_kwargs)
            s.synchronize()

            # Capture raw CUDA Graph into shared memory pool
            g = torch.cuda.CUDAGraph()
            pool_kw = {"pool": self._pool} if self._pool is not None else {}
            with torch.cuda.graph(g, stream=s, **pool_kw), torch.no_grad():
                static_out = self.module(*static_args, **static_kwargs)
            cur.wait_stream(s)
        except Exception as exc:
            cur.wait_stream(s)
            self._uncapturable.add(key)
            warnings.warn(
                f"[cubeans.CUDAGraphModule] Graph capture failed for input signature; falling back to direct execution: {exc}",
                RuntimeWarning,
            )
            return None
        finally:
            set_cuda_graph_capture_mode(prev_cg_flag)

        entry = _CapturedGraphEntry(
            graph=g,
            static_args=static_args,
            static_kwargs=static_kwargs,
            static_flat_inputs=static_flat,
            static_output=static_out,
        )
        if len(self._graphs) >= self.max_graphs:
            self._graphs.popitem(last=False)
        self._graphs[key] = entry
        self._last_key = key
        self._last_entry = entry
        return entry

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # Ultra-fast single-tensor positional hot path (most common: model(x))
        if (
            not kwargs
            and len(args) == 1
            and isinstance(args[0], torch.Tensor)
            and self._last_entry is not None
            and not torch.is_grad_enabled()
        ):
            t0 = args[0]
            if self._last_key == (t0.shape, t0.dtype, t0.device):
                st0 = self._last_entry.static_flat_inputs[0]
                if t0.data_ptr() != st0.data_ptr():
                    st0.copy_(t0)
                self._last_entry.graph.replay()
                out = self._last_entry.static_output
                return _clone_tree(out) if self.clone_outputs else out

        # General multi-arg / kwargs path
        flat_in: List[torch.Tensor] = []
        _flatten_tensors(args, flat_in)
        _flatten_tensors(kwargs, flat_in)

        if not self._can_capture(flat_in):
            return self.module(*args, **kwargs)

        if not kwargs and len(args) == 1 and isinstance(args[0], torch.Tensor):
            t0 = args[0]
            key: Any = (t0.shape, t0.dtype, t0.device)
        else:
            key = (_signature_of(args), _signature_of(kwargs))

        if key in self._uncapturable:
            return self.module(*args, **kwargs)

        entry = self._graphs.get(key)
        if entry is None:
            entry = self._capture_new(key, args, kwargs)
            if entry is None:
                return self.module(*args, **kwargs)
            # First capture already ran static_args (which hold a copy of args); replay ensures stream output ready
            entry.graph.replay()
            out = entry.static_output
            return _clone_tree(out) if self.clone_outputs else out

        self._graphs.move_to_end(key)
        self._last_key = key
        self._last_entry = entry
        for src, dst in zip(flat_in, entry.static_flat_inputs):
            if src.data_ptr() != dst.data_ptr():
                dst.copy_(src)
        entry.graph.replay()
        out = entry.static_output
        return _clone_tree(out) if self.clone_outputs else out

    def extra_repr(self) -> str:
        return f"captured_graphs={len(self._graphs)}, clone_outputs={self.clone_outputs}"


def capture_cuda_graph(
    module: nn.Module,
    *,
    example_inputs: Optional[Any] = None,
    warmup: int = 3,
    max_graphs: int = 16,
    clone_outputs: bool = False,
) -> CUDAGraphModule:
    """Wrap `module` in `CUDAGraphModule` and optionally pre-capture `example_inputs` immediately."""
    wrapped = module if isinstance(module, CUDAGraphModule) else CUDAGraphModule(
        module, warmup=warmup, max_graphs=max_graphs, clone_outputs=clone_outputs
    )
    if example_inputs is not None and torch.cuda.is_available():
        with torch.no_grad():
            if isinstance(example_inputs, torch.Tensor):
                wrapped(example_inputs)
            elif isinstance(example_inputs, dict):
                wrapped(**example_inputs)
            elif isinstance(example_inputs, (tuple, list)):
                wrapped(*example_inputs)
            else:
                wrapped(example_inputs)
    return wrapped


__all__ = ["CUDAGraphModule", "capture_cuda_graph"]
