"""Unified L2-Flushed Paired Benchmark & Independent PyTorch/Liger/FP64 Verification Harness.

Compiles ANY Bean-emitted CUDA kernel into an in-process `.so` via `nvcc -shared`,
launches zero-copy on PyTorch CUDA tensors (`data_ptr()` + active CUDA stream), and
evaluates:
  - Forward accuracy vs independent FP64 PyTorch reference (aligned, irregular, unseen shapes)
  - Backward gradient accuracy vs independent FP64 PyTorch autograd
  - Latency (median ms over 51 interleaved A/B/B/A iterations with >=2.5x L2 cache flush)
  - Effective throughput (GB/s memory bandwidth or TFLOPS)
  - Peak GPU memory delta (MB)
  - Compilation cost (ms)
against PyTorch eager, `torch.compile` (Inductor), and Liger Kernel 0.8.7.
"""

from __future__ import annotations
import ctypes as ct
import hashlib
import json
from pathlib import Path
import os
import statistics
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cubean import REPO_ROOT
from cubean.bean_engine import CompiledVariant, _eval_grid_expr, _find_atomic_outputs


NVCC_BIN = "/usr/local/cuda/bin/nvcc"


def _c_arg_decl(dtype: str, is_tensor: bool, is_const: bool) -> str:
    if not is_tensor:
        return "int" if dtype == "i32" else "float"
    if dtype == "i32":
        base = "int"
    elif dtype in ("f16", "bf16"):
        base = "unsigned short"
    elif dtype == "i8":
        base = "signed char"
    elif dtype in ("u8", "f8e4m3", "f8e5m2", "i4x2", "f4e2m1x2"):
        base = "unsigned char"
    else:
        base = "float"
    return f"const {base}*" if is_const else f"{base}*"


class BeanCudaLauncher:
    """Zero-copy in-process CUDA launcher for any Bean `CompiledVariant`."""

    def __init__(self, cv: CompiledVariant, *, arch: str = "sm_89", cache_dir: Optional[Path] = None):
        self.cv = cv
        self.tp = cv.tp
        self.prog = cv.tp.program
        self.km = cv.km
        self.atomic_outputs = set(_find_atomic_outputs(self.prog))
        self.nvcc_compile_ms = 0.0

        # Build extern "C" host launcher shim around the Bean __global__ kernel
        params_c: List[str] = []
        call_args: List[str] = []
        memset_lines: List[str] = []
        self._argtypes: List[Any] = []
        self._param_specs: List[Tuple[str, str, bool, bool]] = []  # (name, dtype, is_tensor, is_output)

        for p in self.prog.inputs:
            is_t = bool(p.shape)
            self._param_specs.append((p.name, p.dtype, is_t, False))
            if is_t:
                params_c.append(f"void* {p.name}")
                call_args.append(f"({_c_arg_decl(p.dtype, True, True)}){p.name}")
                self._argtypes.append(ct.c_void_p)
            else:
                cty = "int" if p.dtype == "i32" else "float"
                params_c.append(f"{cty} {p.name}")
                call_args.append(p.name)
                self._argtypes.append(ct.c_int if p.dtype == "i32" else ct.c_float)

        for p in self.prog.outputs:
            self._param_specs.append((p.name, p.dtype, True, True))
            params_c.append(f"void* {p.name}")
            call_args.append(f"({_c_arg_decl(p.dtype, True, False)}){p.name}")
            self._argtypes.append(ct.c_void_p)
            if p.name in self.atomic_outputs:
                # Zero atomic accumulation buffers asynchronously before kernel launch
                elem_bytes = 2 if p.dtype in ("f16", "bf16") else 4
                size_expr = " * ".join([f"(size_t)({d})" for d in p.shape]) + f" * {elem_bytes}ULL"
                memset_lines.append(f"  cudaMemsetAsync({p.name}, 0, {size_expr}, stream);")

        for d in self.tp.dims:
            params_c.append(f"int {d}")
            call_args.append(d)
            self._argtypes.append(ct.c_int)

        params_c.extend(["int gx", "int gy", "int gz", "void* stream_ptr"])
        self._argtypes.extend([ct.c_int, ct.c_int, ct.c_int, ct.c_void_p])

        bx, by, bz = self.km.launch.block_dims
        smem = int(self.km.launch.dynamic_smem_bytes)
        shim = f"""
#include <cuda_runtime.h>
extern "C" int cubean_launch_{self.km.name}(
    {", ".join(params_c)}
) {{
  cudaStream_t stream = (cudaStream_t)stream_ptr;
{chr(10).join(memset_lines)}
  dim3 grid((unsigned)gx, (unsigned)gy, (unsigned)gz);
  dim3 block({bx}, {by}, {bz});
  {self.km.name}<<<grid, block, {smem}, stream>>>({", ".join(call_args)});
  return (int)cudaGetLastError();
}}
"""
        full_src = cv.cuda_src + "\n" + shim
        h = hashlib.sha256((arch + "\n" + full_src).encode("utf-8")).hexdigest()[:16]
        cdir = cache_dir or (Path(tempfile.gettempdir()) / "cubean_so_cache")
        cdir.mkdir(parents=True, exist_ok=True)
        cu_path = cdir / f"{self.km.name}_{h}.cu"
        so_path = cdir / f"{self.km.name}_{h}.so"
        if not so_path.exists():
            tmp_cu = cdir / f"{self.km.name}_{h}_{os.getpid()}.cu"
            tmp_so = cdir / f"{self.km.name}_{h}_{os.getpid()}.so"
            tmp_cu.write_text(full_src, encoding="utf-8")
            t0 = time.perf_counter()
            r = subprocess.run(
                [NVCC_BIN, "-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC",
                 "-Wno-deprecated-gpu-targets", str(tmp_cu), "-o", str(tmp_so)],
                capture_output=True, text=True, timeout=120,
            )
            self.nvcc_compile_ms = (time.perf_counter() - t0) * 1000.0
            try:
                tmp_cu.unlink(missing_ok=True)
            except Exception:
                pass
            if r.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                raise RuntimeError(f"NVCC compile failed for {self.km.name}:\n{r.stderr}")
            os.replace(tmp_so, so_path)
        self._lib = ct.CDLL(str(so_path))
        self._fn = getattr(self._lib, f"cubean_launch_{self.km.name}")
        self._fn.argtypes = self._argtypes
        self._fn.restype = ct.c_int

    def launch(self, tensors_and_scalars: Dict[str, Any], dims: Dict[str, int], stream_ptr: int = 0) -> None:
        args: List[Any] = []
        for name, dtype, is_t, _is_out in self._param_specs:
            val = tensors_and_scalars[name]
            if is_t:
                args.append(ct.c_void_p(int(val.data_ptr())))
            elif dtype == "i32":
                args.append(int(val))
            else:
                args.append(float(val))
        for d in self.tp.dims:
            args.append(int(dims[d]))
        gx = _eval_grid_expr(self.km.launch.grid_expr[0], dims)
        gy = _eval_grid_expr(self.km.launch.grid_expr[1], dims)
        gz = _eval_grid_expr(self.km.launch.grid_expr[2], dims)
        args.extend([gx, gy, gz, ct.c_void_p(int(stream_ptr))])
        rc = self._fn(*args)
        if rc != 0:
            raise RuntimeError(f"CUDA kernel {self.km.name} launch error code {rc}")


def l2_flushed_paired_bench(
    candidates: Dict[str, Callable[[], Any]],
    *,
    iters: int = 51,
    warmup: int = 8,
    flush_mb: int = 256,
) -> Dict[str, Dict[str, float]]:
    """Interleaved A/B/B/A L2-flushed timing across named callables + peak memory delta."""
    import torch

    names = list(candidates.keys())
    flush_buf = torch.empty((flush_mb * 1024 * 1024) // 4, dtype=torch.int32, device="cuda")

    # Warmup & measure peak allocated memory delta per candidate
    peak_mb: Dict[str, float] = {}
    for nm in names:
        fn = candidates[nm]
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        peak_mb[nm] = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0))

    times: Dict[str, List[float]] = {nm: [] for nm in names}
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    for it in range(iters):
        order = names if (it % 2 == 0) else list(reversed(names))
        for nm in order:
            flush_buf.zero_()
            ev_start.record()
            candidates[nm]()
            ev_end.record()
            torch.cuda.synchronize()
            times[nm].append(ev_start.elapsed_time(ev_end))

    out: Dict[str, Dict[str, float]] = {}
    for nm in names:
        ts = sorted(times[nm])
        q1 = ts[len(ts) // 4]
        q3 = ts[(3 * len(ts)) // 4]
        out[nm] = {
            "median_ms": round(statistics.median(ts), 5),
            "iqr_ms": round(q3 - q1, 5),
            "min_ms": round(ts[0], 5),
            "peak_mem_mb": round(peak_mb[nm], 3),
        }
    return out


def tensor_error_metrics(actual: Any, ref_fp64: Any) -> Dict[str, float]:
    """Compute max_abs_err, rel_l2, and cosine similarity against FP64 reference."""
    import torch

    a = actual.detach().to(torch.float64).reshape(-1)
    r = ref_fp64.detach().to(torch.float64).reshape(-1)
    diff = (a - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    rel_l2 = float((torch.linalg.vector_norm(a - r) / (torch.linalg.vector_norm(r) + 1e-12)).item())
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), r.unsqueeze(0)).item()) if a.numel() else 1.0
    return {
        "max_abs_err": max_abs,
        "rel_l2": rel_l2,
        "cos_sim": cos,
    }
