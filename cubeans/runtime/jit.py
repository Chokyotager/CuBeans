"""Host-machine JIT compiler wrapping unmodified upstream Bean + persistent `.so` cache.

Every compiled CUDA kernel:
  1. Is lowered strictly from an immutable `.bean`/`.gbean` spec by upstream Bean.
  2. Enforces `0 B` register spill via `--ptxas-options=-v` audit before entering the disk cache.
  3. Optionally requires Lean 4 `strict_v1` formal verification (`verify_strict=True`).
  4. Launches zero-copy on PyTorch CUDA tensors (`data_ptr()`) on the active CUDA stream
     with automatic `> 48 KiB` dynamic SMEM opt-in. Legacy split-K allocation can synchronize.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cubeans.library import KernelSpecInfo, REPO_ROOT, resolve_spec
from cubeans.runtime.cache import DiskCache, get_default_cache
from cubeans.runtime.dispatch import (
    DispatchDecision,
    DispatchTier,
    HardwareSummary,
    find_nvcc,
    get_hardware_summary,
    select_schedule,
)


def _prefer_submodule_bean() -> bool:
    return os.environ.get("CUBEANS_USE_SUBMODULE_BEAN", "").strip().lower() in ("1", "true", "yes")


def ensure_bean_on_path() -> Optional[Path]:
    """Ensure Bean compiler modules are importable (prefers PyPI `bean-lang`, falls back to `external/Bean/src`)."""
    import importlib.util

    bean_src = REPO_ROOT / "external" / "Bean" / "src"
    if _prefer_submodule_bean():
        if bean_src.exists() and str(bean_src) not in sys.path:
            sys.path.insert(0, str(bean_src))
        return bean_src if bean_src.exists() else None
    if importlib.util.find_spec("bean_ast") is not None:
        return None
    if bean_src.exists() and str(bean_src) not in sys.path:
        sys.path.insert(0, str(bean_src))
    return bean_src if bean_src.exists() else None


_BEAN_VERSION_CACHE: Optional[str] = None


def get_bean_version() -> str:
    """Return installed `bean-lang` PyPI version (or submodule git hash) for cache isolation."""
    global _BEAN_VERSION_CACHE
    if _BEAN_VERSION_CACHE is not None:
        return _BEAN_VERSION_CACHE
    if not _prefer_submodule_bean():
        try:
            import importlib.metadata

            pkg_ver = importlib.metadata.version("bean-lang")
            if pkg_ver:
                _BEAN_VERSION_CACHE = f"bean_lang_{pkg_ver}"
                return _BEAN_VERSION_CACHE
        except Exception:
            pass
    bean_root = REPO_ROOT / "external" / "Bean"
    if bean_root.exists():
        try:
            r = subprocess.run(
                ["git", "-C", str(bean_root), "rev-parse", "--short=8", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                _BEAN_VERSION_CACHE = f"bean_{r.stdout.strip()}"
                return _BEAN_VERSION_CACHE
        except Exception:
            pass
    _BEAN_VERSION_CACHE = "bean_v04"
    return _BEAN_VERSION_CACHE


def _c_arg_decl(dtype: str, is_tensor: bool, is_const: bool) -> str:
    if not is_tensor:
        if dtype == "i32":
            return "int"
        if dtype == "u32":
            return "unsigned int"
        return "float"
    if dtype == "i32":
        base = "int"
    elif dtype == "u32":
        base = "unsigned int"
    elif dtype in ("f16", "bf16"):
        base = "unsigned short"
    elif dtype == "i8":
        base = "signed char"
    elif dtype in ("u8", "f8e4m3", "f8e5m2", "i4x2", "f4e2m1x2"):
        base = "unsigned char"
    else:
        base = "float"
    return f"const {base}*" if is_const else f"{base}*"


def _walk_stmts(stmts: Sequence[Any]):
    for st in stmts:
        yield st
        body = getattr(st, "body", None)
        if body:
            yield from _walk_stmts(body)


def _find_atomic_outputs(prog: Any) -> set[str]:
    return {
        getattr(st, "target", "")
        for st in _walk_stmts(prog.body)
        if getattr(st, "is_atomic", False) and getattr(st, "target", "")
    }


def _compile_grid_fn(expr: str, dim_names: Sequence[str]):
    """Compile a Bean LaunchMeta grid expression once into a zero-eval Python lambda."""
    s = expr.replace("/", "//")
    params = ", ".join(dim_names)
    code = f"lambda {params}: max(1, int({s}))" if params else f"lambda: max(1, int({s}))"
    return eval(code, {"__builtins__": {"max": max, "int": int}}, {})


@dataclass
class BeanJITKernel:
    """Loaded, zero-copy callable CUDA kernel compiled from a `.bean`/`.gbean` spec."""

    spec_id: str
    kernel_name: str
    arch: str
    dtype: str
    decision: DispatchDecision
    so_path: Path
    regs: int
    spill_bytes: int
    smem_bytes: int
    strict_v1_ok: Optional[bool]
    cache_hit: bool
    compile_ms: float
    grid_expr: Tuple[str, str, str]
    block_dims: Tuple[int, int, int]
    dim_names: List[str]
    param_specs: List[Tuple[str, str, bool, bool]]  # (name, dtype, is_tensor, is_output)
    _lib: Any
    _fn: Any
    _grid_fns: Tuple[Any, Any, Any] = (None, None, None)

    def __post_init__(self) -> None:
        self._grid_fns = (
            _compile_grid_fn(self.grid_expr[0], self.dim_names),
            _compile_grid_fn(self.grid_expr[1], self.dim_names),
            _compile_grid_fn(self.grid_expr[2], self.dim_names),
        )

    def launch(
        self,
        tensors_and_scalars: Dict[str, Any],
        dims: Dict[str, int],
        stream_ptr: Optional[int] = None,
    ) -> None:
        if stream_ptr is None:
            import torch
            stream_ptr = torch.cuda.current_stream().cuda_stream

        args: List[Any] = []
        for name, dtype, is_t, _is_out in self.param_specs:
            val = tensors_and_scalars[name]
            if is_t:
                args.append(val.data_ptr())
            elif dtype in ("i32", "u32"):
                args.append(int(val))
            else:
                args.append(float(val))
        dim_vals = [int(dims[d]) for d in self.dim_names]
        args.extend(dim_vals)
        gx = self._grid_fns[0](*dim_vals)
        gy = self._grid_fns[1](*dim_vals)
        gz = self._grid_fns[2](*dim_vals)
        args.extend((gx, gy, gz, stream_ptr))
        rc = self._fn(*args)
        if rc != 0:
            raise RuntimeError(f"CUDA kernel {self.kernel_name} ({self.spec_id}) launch failed with error {rc}")


_MEM_CACHE: dict[tuple, BeanJITKernel] = {}
_MEM_LOCK = threading.Lock()


def _find_kir_atomic_outputs(km: Any) -> set[str]:
    """Detect output tensors written via `KAtomicAddGmem` (e.g. `scatter_add` or atomic Split-K)."""
    found: set[str] = set()

    def _visit(stmts: Sequence[Any]) -> None:
        for st in stmts:
            if type(st).__name__ == "KAtomicAddGmem":
                tname = getattr(st, "tensor", "")
                if tname:
                    found.add(tname)
            for attr in ("body", "then_body", "else_body"):
                sub = getattr(st, attr, None)
                if sub:
                    _visit(sub)

    _visit(getattr(km, "stmts", ()))
    return found


def _build_launcher_shim(
    *,
    prog: Any,
    tp: Any,
    km: Any,
    atomic_outputs: set[str],
) -> Tuple[str, List[Any], List[Tuple[str, str, bool, bool]]]:
    params_c: List[str] = []
    call_args: List[str] = []
    memset_lines: List[str] = []
    argtypes: List[Any] = []
    param_specs: List[Tuple[str, str, bool, bool]] = []
    eff_atomic = set(atomic_outputs) | _find_kir_atomic_outputs(km)

    for p in prog.inputs:
        is_t = bool(p.shape)
        param_specs.append((p.name, p.dtype, is_t, False))
        if is_t:
            params_c.append(f"void* {p.name}")
            call_args.append(f"({_c_arg_decl(p.dtype, True, True)}){p.name}")
            argtypes.append(ct.c_void_p)
        else:
            cty = _c_arg_decl(p.dtype, False, True)
            params_c.append(f"{cty} {p.name}")
            call_args.append(p.name)
            argtypes.append(ct.c_int if p.dtype == "i32" else (ct.c_uint if p.dtype == "u32" else ct.c_float))

    for p in prog.outputs:
        param_specs.append((p.name, p.dtype, True, True))
        params_c.append(f"void* {p.name}")
        call_args.append(f"({_c_arg_decl(p.dtype, True, False)}){p.name}")
        argtypes.append(ct.c_void_p)
        if p.name in eff_atomic and getattr(km, "splitk_reduce_km", None) is None:
            elem_bytes = 2 if p.dtype in ("f16", "bf16") else (1 if p.dtype in ("i8", "u8", "f8e4m3", "f8e5m2") else 4)
            size_expr = " * ".join([f"(size_t)({d})" for d in p.shape]) + f" * {elem_bytes}ULL"
            memset_lines.append(
                f"  if (auto err = cudaMemsetAsync({p.name}, 0, {size_expr}, stream)) return (int)err;"
            )

    for d in tp.dims:
        params_c.append(f"int {d}")
        call_args.append(d)
        argtypes.append(ct.c_int)

    params_c.extend(["int gx", "int gy", "int gz", "void* stream_ptr"])
    argtypes.extend([ct.c_int, ct.c_int, ct.c_int, ct.c_void_p])

    bx, by, bz = km.launch.block_dims
    smem = int(km.launch.dynamic_smem_bytes)
    red_km = getattr(km, "splitk_reduce_km", None)
    smem_optin_block = ""
    if smem > 49152:
        symbol = f"{km.name}_partial" if red_km is not None else km.name
        smem_optin_block = f"""
  static thread_local int configured_device = -1;
  int current_device;
  cudaError_t device_err = cudaGetDevice(&current_device);
  if (device_err != cudaSuccess) return (int)device_err;
  if (configured_device != current_device) {{
    cudaError_t attr_err = cudaFuncSetAttribute({symbol}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
    if (attr_err != cudaSuccess) return (int)attr_err;
    configured_device = current_device;
  }}
"""
    if red_km is not None:
        from bean_emit import _grid_expr_to_cuda

        n_data_args = len(prog.inputs) + len(prog.outputs)
        part_args = call_args[:n_data_args] + ["__ws_buf"] + call_args[n_data_args:]
        red_args = call_args[:n_data_args] + ["(const float*)__ws_buf"] + call_args[n_data_args:]
        rgx, rgy, rgz = (_grid_expr_to_cuda(e) for e in red_km.launch.grid_expr)
        rbx, rby, rbz = red_km.launch.block_dims
        dim_call = ", ".join(tp.dims)
        shim = f"""
#include <cuda_runtime.h>
extern "C" int cubeans_launch_{km.name}(
    {", ".join(params_c)}
) {{
  cudaStream_t stream = (cudaStream_t)stream_ptr;
{smem_optin_block}  // Both passes own this allocation until the reduction finishes on this stream.
  float* __ws_buf = nullptr;
  size_t __ws_need = (size_t)bean_{km.name}_workspace_bytes({dim_call});
  cudaError_t alloc_err;
#if CUDART_VERSION >= 11020
  alloc_err = cudaMallocAsync((void**)&__ws_buf, __ws_need, stream);
  const bool pooled = alloc_err != cudaErrorNotSupported;
  if (!pooled) {{
    (void)cudaGetLastError();
    alloc_err = cudaMalloc((void**)&__ws_buf, __ws_need);
  }}
#else
  alloc_err = cudaMalloc((void**)&__ws_buf, __ws_need);
#endif
  if (alloc_err != cudaSuccess) return (int)alloc_err;
  dim3 grid((unsigned)gx, (unsigned)gy, (unsigned)gz);
  dim3 block({bx}, {by}, {bz});
  {km.name}_partial<<<grid, block, {smem}, stream>>>({", ".join(part_args)});
  cudaError_t launch_err = cudaGetLastError();
  if (launch_err == cudaSuccess) {{
    dim3 rgrid((unsigned)({rgx}), (unsigned)({rgy}), (unsigned)({rgz}));
    dim3 rblock({rbx}, {rby}, {rbz});
    {km.name}_reduce<<<rgrid, rblock, 0, stream>>>({", ".join(red_args)});
    launch_err = cudaGetLastError();
  }}
#if CUDART_VERSION >= 11020
  cudaError_t free_err = pooled ? cudaFreeAsync(__ws_buf, stream) : cudaFree(__ws_buf);
#else
  cudaError_t free_err = cudaFree(__ws_buf);
#endif
  return (int)(launch_err == cudaSuccess ? free_err : launch_err);
}}
"""
        return shim, argtypes, param_specs

    shim = f"""
#include <cuda_runtime.h>
extern "C" int cubeans_launch_{km.name}(
    {", ".join(params_c)}
) {{
  cudaStream_t stream = (cudaStream_t)stream_ptr;
{smem_optin_block}{chr(10).join(memset_lines)}
  dim3 grid((unsigned)gx, (unsigned)gy, (unsigned)gz);
  dim3 block({bx}, {by}, {bz});
  {km.name}<<<grid, block, {smem}, stream>>>({", ".join(call_args)});
  return (int)cudaGetLastError();
}}
"""
    return shim, argtypes, param_specs


def _argtypes_from_param_specs(
    param_specs: Sequence[Tuple[str, str, bool, bool]],
    dim_names: Sequence[str],
) -> List[Any]:
    argtypes: List[Any] = []
    for _name, dtype, is_t, _is_out in param_specs:
        if is_t:
            argtypes.append(ct.c_void_p)
        else:
            argtypes.append(ct.c_int if dtype == "i32" else (ct.c_uint if dtype == "u32" else ct.c_float))
    argtypes.extend([ct.c_int] * len(dim_names))
    argtypes.extend([ct.c_int, ct.c_int, ct.c_int, ct.c_void_p])
    return argtypes


def _load_prog(spec_info: KernelSpecInfo):
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_gbean import parse_gbean_source

    text = spec_info.read_source()
    if spec_info.abs_path.suffix == ".gbean":
        return parse_gbean_source(text).program
    return parse_bean_source(text)


def compile_kernel(
    spec_or_path: str | Path,
    *,
    dtype: str = "bf16",
    dtype_map: Optional[Dict[str, str]] = None,
    mode_consts: Optional[Dict[str, int]] = None,
    dims: Optional[Dict[str, int]] = None,
    regime: str = "default",
    schedule_overrides: Optional[Dict[str, Any]] = None,
    q_vec: Optional[List[int]] = None,
    verify_strict: bool = False,
    fp_contract: str = "auto",
    require_zero_spill: bool = True,
    optimize: bool = True,
    hw: Optional[HardwareSummary] = None,
    cache: Optional[DiskCache] = None,
) -> BeanJITKernel:
    """Host-JIT compile (or load from disk cache) a `.bean`/`.gbean` spec via upstream Bean."""
    spec_info = resolve_spec(spec_or_path)
    hw = hw or get_hardware_summary()
    cache = cache or get_default_cache()

    if hw.backend != "cuda" or not hw.has_nvcc:
        raise RuntimeError(f"Cannot JIT CUDA kernel {spec_info.spec_id}: backend={hw.backend}, nvcc={hw.nvcc_path}")

    if q_vec is not None:
        decision = DispatchDecision(
            tier=DispatchTier.HOST_MATCHED,
            arch=hw.arch,
            dtype=dtype,
            q_vec=list(q_vec),
            schedule_overrides=dict(schedule_overrides or {}),
            reason="Explicit q_vec",
            source="explicit",
        )
    else:
        decision = select_schedule(
            spec_info,
            dtype=dtype,
            hw=hw,
            dims=dims,
            regime=regime,
            cache=cache,
            schedule_overrides=schedule_overrides,
        )

    bean_ver = get_bean_version()
    sched_payload = {
        # Older launchers shared one mutable split-K workspace across streams.
        "launcher_version": 2,
        "q_vec": decision.q_vec,
        "overrides": decision.schedule_overrides,
        "dtype_map": dtype_map or {},
        "mode_consts": mode_consts or {},
        "optimize": bool(optimize),
        "fp_contract": fp_contract,
    }
    sched_hash = cache.hash_dict(sched_payload)
    mem_key = (cache.root.absolute(), bean_ver, hw.arch, spec_info.spec_hash, sched_hash, dtype, verify_strict)

    with _MEM_LOCK:
        hit = _MEM_CACHE.get(mem_key)
    # Native registration needs a real library path, including after a cache clear.
    if hit is not None and (not require_zero_spill or hit.spill_bytes == 0) and hit.so_path.is_file():
        return hit

    so_path, meta_path = cache.kernel_paths(
        bean_ver=bean_ver,
        arch=hw.arch,
        spec_hash=spec_info.spec_hash,
        sched_hash=sched_hash,
        dtype=dtype,
        strict_v1=verify_strict,
    )

    # Fast disk cache hit (<1 ms dlopen!)
    meta = cache.read_meta(meta_path)
    if (
        so_path.is_file()
        and isinstance(meta, dict)
        and type(meta.get("spill_bytes")) is int
        and (not require_zero_spill or meta["spill_bytes"] == 0)
        and (not verify_strict or meta.get("strict_v1_ok") is True)
    ):
        t0 = time.perf_counter()
        lib = ct.CDLL(str(so_path))
        kname = meta["kernel_name"]
        fn = getattr(lib, f"cubeans_launch_{kname}")
        param_specs = [tuple(x) for x in meta["param_specs"]]
        dim_names = list(meta["dim_names"])
        fn.argtypes = _argtypes_from_param_specs(param_specs, dim_names)
        fn.restype = ct.c_int
        kern = BeanJITKernel(
            spec_id=spec_info.spec_id,
            kernel_name=kname,
            arch=hw.arch,
            dtype=dtype,
            decision=decision,
            so_path=so_path,
            regs=int(meta["regs"]),
            spill_bytes=int(meta["spill_bytes"]),
            smem_bytes=int(meta["smem_bytes"]),
            strict_v1_ok=meta.get("strict_v1_ok"),
            cache_hit=True,
            compile_ms=(time.perf_counter() - t0) * 1000.0,
            grid_expr=tuple(meta["grid_expr"]),
            block_dims=tuple(meta["block_dims"]),
            dim_names=dim_names,
            param_specs=param_specs,
            _lib=lib,
            _fn=fn,
        )
        with _MEM_LOCK:
            _MEM_CACHE[mem_key] = kern
        return kern

    # Cache miss -> compile via upstream Bean + nvcc
    t0 = time.perf_counter()
    ensure_bean_on_path()
    from bean_bundle import specialize_program
    from bean_emit import emit_cuda
    from bean_lower import lower_typed_program
    from bean_opt import OptConfig, optimize_program
    from bean_sched import derive_schedule_schema
    from bean_typecheck import typecheck_program

    prog = _load_prog(spec_info)
    orig = prog
    eff_dtype = None if dtype in ("native", "auto", "") else dtype
    if eff_dtype is not None or dtype_map or mode_consts:
        eff_dmap = dict(dtype_map or {})
        if eff_dtype in ("f16", "bf16"):
            for ao in _find_atomic_outputs(prog):
                eff_dmap.setdefault(ao, "f32")
        sp = specialize_program(
            prog,
            uniform_float_dtype=eff_dtype,
            dtype_map=eff_dmap or None,
            mode_consts=mode_consts,
            optimize=bool(mode_consts),
        )
        orig = sp.specialized_program

    work = orig
    if optimize and not mode_consts:
        try:
            work = optimize_program(orig, OptConfig()).optimized_program
        except Exception:
            work = orig

    tp = typecheck_program(work)
    schema = derive_schedule_schema(tp, "cuda")

    # Build final schedule dict from q_vec and/or overrides (forward-compatible when Bean appends new knobs)
    default_q = list(schema.default_vector())
    sdict = schema.unpack(default_q)
    if decision.q_vec is not None and 0 < len(decision.q_vec) <= len(schema.knobs):
        padded = list(decision.q_vec) + default_q[len(decision.q_vec):]
        clamped_q = [int(x) % k.limit for x, k in zip(padded, schema.knobs)]
        sdict = schema.unpack(clamped_q)
    for k, v in decision.schedule_overrides.items():
        if k in sdict:
            sdict[k] = v
        else:
            for sk in sdict:
                if sk.endswith("." + k):
                    sdict[sk] = v
    final_q = schema.pack(sdict)
    final_sdict = schema.unpack(final_q)

    km = lower_typed_program(tp, "cuda", final_sdict, final_q, hw_info=hw.raw_hw_info)
    cuda_src = emit_cuda(km, km.name)

    strict_ok: Optional[bool] = None
    if verify_strict:
        from bean_verify_strict import verify_ml_strict
        hw_c = "cuda_ampere" if km.launch.dynamic_smem_bytes > 49152 else "auto"
        eff_fp = fp_contract
        if eff_fp == "auto" and any(str(v) == "fast" for k, v in final_sdict.items() if k.endswith(".math_mode")):
            eff_fp = "fast_math"
        sv = verify_ml_strict(
            work, km, cuda_src,
            kernel_name=km.name,
            orig_prog=orig if (optimize and not mode_consts) else None,
            fp_contract=eff_fp,
            hw_contract=hw_c,
            timeout_s=120,
        )
        strict_ok = bool(sv.ok)
        if not strict_ok:
            raise RuntimeError(f"Lean 4 strict_v1 verification failed for {spec_info.spec_id}: {sv.error}")

    atomic_outputs = _find_atomic_outputs(work)
    shim, argtypes, param_specs = _build_launcher_shim(prog=work, tp=tp, km=km, atomic_outputs=atomic_outputs)
    full_src = cuda_src + "\n" + shim

    nvcc_bin = hw.nvcc_path or find_nvcc()
    if not nvcc_bin:
        raise RuntimeError("nvcc not found on PATH or /usr/local/cuda/bin/nvcc")

    tid = threading.get_ident()
    tmp_cu = so_path.with_suffix(f".{os.getpid()}.{tid}.cu")
    tmp_so = so_path.with_suffix(f".{os.getpid()}.{tid}.so")
    tmp_cu.write_text(full_src, encoding="utf-8")
    try:
        r = subprocess.run(
            [
                nvcc_bin, "-O3", "-std=c++17", f"-arch={hw.arch}",
                "--ptxas-options=-v", "-shared", "-Xcompiler", "-fPIC",
                "-Wno-deprecated-gpu-targets", str(tmp_cu), "-o", str(tmp_so),
            ],
            capture_output=True, text=True, timeout=120,
        )
    finally:
        tmp_cu.unlink(missing_ok=True)

    if r.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"nvcc compile failed for {spec_info.spec_id} ({hw.arch}):\n{r.stderr}")

    # A split-K translation unit contains two entry points. A clean first
    # report must not mask a spilling partial or reduction kernel.
    regs = max(map(int, re.findall(r"Used\s+(\d+)\s+registers", r.stderr)), default=0)
    spills = re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", r.stderr)
    # Unknown usage cannot satisfy a later zero-spill request, even if a
    # caller explicitly permits this build and stores it in the cache.
    spill_bytes = max(map(int, spills), default=-1)
    if require_zero_spill and spill_bytes < 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"Missing ptxas spill report for {spec_info.spec_id} ({hw.arch}, {dtype})")

    if require_zero_spill and spill_bytes > 0:
        tmp_so.unlink(missing_ok=True)
        # If non-default schedule spilled, gracefully retry Tier 3 Bean portable default!
        if decision.tier != DispatchTier.BEAN_PORTABLE and q_vec is None and not schedule_overrides:
            return compile_kernel(
                spec_or_path,
                dtype=dtype,
                dtype_map=dtype_map,
                mode_consts=mode_consts,
                dims=dims,
                regime=regime,
                q_vec=list(schema.default_vector()),
                verify_strict=verify_strict,
                fp_contract=fp_contract,
                require_zero_spill=require_zero_spill,
                optimize=optimize,
                hw=hw,
                cache=cache,
            )
        raise RuntimeError(
            f"Zero-spill gate rejected {spec_info.spec_id} ({hw.arch}, {dtype}): "
            f"regs={regs}, spill={spill_bytes}B"
        )

    os.replace(tmp_so, so_path)
    meta_out = {
        "spec_id": spec_info.spec_id,
        "spec_hash": spec_info.spec_hash,
        "bean_ver": bean_ver,
        "arch": hw.arch,
        "dtype": dtype,
        "kernel_name": km.name,
        "regs": regs,
        "spill_bytes": spill_bytes,
        "smem_bytes": int(km.launch.dynamic_smem_bytes),
        "strict_v1_ok": strict_ok,
        "grid_expr": list(km.launch.grid_expr),
        "block_dims": list(km.launch.block_dims),
        "dim_names": list(tp.dims),
        "param_specs": [list(x) for x in param_specs],
        "tier": decision.tier.value,
        "q_vec": final_q,
    }
    cache.write_meta(meta_path, meta_out)

    lib = ct.CDLL(str(so_path))
    fn = getattr(lib, f"cubeans_launch_{km.name}")
    fn.argtypes = argtypes
    fn.restype = ct.c_int

    kern = BeanJITKernel(
        spec_id=spec_info.spec_id,
        kernel_name=km.name,
        arch=hw.arch,
        dtype=dtype,
        decision=decision,
        so_path=so_path,
        regs=regs,
        spill_bytes=spill_bytes,
        smem_bytes=int(km.launch.dynamic_smem_bytes),
        strict_v1_ok=strict_ok,
        cache_hit=False,
        compile_ms=(time.perf_counter() - t0) * 1000.0,
        grid_expr=tuple(km.launch.grid_expr),
        block_dims=tuple(km.launch.block_dims),
        dim_names=list(tp.dims),
        param_specs=param_specs,
        _lib=lib,
        _fn=fn,
    )
    with _MEM_LOCK:
        _MEM_CACHE[mem_key] = kern
    return kern
