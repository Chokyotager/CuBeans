"""Persistent In-Process GPU Evolution Worker Wrapper (`build/libcubean_evo_worker.so`).

Eliminates per-candidate subprocess overhead, CUDA context re-creation, disk I/O,
PCIe re-uploads, and 3x redundant NVRTC compiles while enforcing identical anti-hack gates
(0 B spill/lmem, 16 KB canaries, Poison-NaN, full-tensor FP64 oracle, 3x L2 flush).
"""

from __future__ import annotations
import ctypes as ct
import math
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cubean import REPO_ROOT
from cubean.bean_engine import (
    CompiledVariant,
    _bf16_bits_to_float,
    _eval_grid_expr,
    _f8e4m3_bits_to_float,
    _f8e5m2_bits_to_float,
    _find_atomic_outputs,
    _float_to_bf16_bits,
    _float_to_f16_bits,
    _float_to_f8e4m3_bits,
    _float_to_f8e5m2_bits,
    _pack_fast_bench_bytes,
    default_tol_for_tp,
    generate_inputs,
    interpret_bean_safe,
)

WORKER_SO_PATH = REPO_ROOT / "build" / "libcubean_evo_worker.so"

ARG_IN_F32       = 0
ARG_IN_F16       = 1
ARG_IN_BF16      = 2
ARG_IN_I32       = 3
ARG_SCALAR_F32   = 4
ARG_SCALAR_I32   = 5
ARG_OUT_F32      = 6
ARG_OUT_F16      = 7
ARG_OUT_BF16     = 8
ARG_OUT_F32_ATOM = 9
ARG_DIM          = 10
ARG_IN_U8        = 11
ARG_OUT_F8E4M3   = 12
ARG_OUT_F8E5M2   = 13
ARG_OUT_U8       = 14
ARG_OUT_I8       = 15


class EvoArgSpec(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int),
        ("count", ct.c_int64),
        ("host_ptr", ct.c_void_p),
        ("fval", ct.c_float),
        ("ival", ct.c_int),
    ]


MAX_BENCH_SHAPES = 8


class EvoResult(ct.Structure):
    _fields_ = [
        ("passed", ct.c_int),
        ("fail_stage", ct.c_int),
        ("regs", ct.c_int),
        ("spill_bytes", ct.c_int),
        ("max_err_aligned", ct.c_float),
        ("max_err_irregular", ct.c_float),
        ("cand_ms", ct.c_float),
        ("n_bench", ct.c_int),
        ("shape_ms", ct.c_float * MAX_BENCH_SHAPES),
        ("detail", ct.c_char * 128),
    ]


_LIB_SINGLETON: Optional[ct.CDLL] = None


def load_worker_lib() -> Optional[ct.CDLL]:
    global _LIB_SINGLETON
    if _LIB_SINGLETON is not None:
        return _LIB_SINGLETON
    if not WORKER_SO_PATH.exists():
        return None
    lib = ct.CDLL(str(WORKER_SO_PATH))
    lib.evo_ctx_create.argtypes = [ct.c_int]
    lib.evo_ctx_create.restype = ct.c_void_p
    lib.evo_ctx_arch_cc.argtypes = [ct.c_void_p]
    lib.evo_ctx_arch_cc.restype = ct.c_int
    lib.evo_ctx_destroy.argtypes = [ct.c_void_p]
    lib.evo_ctx_destroy.restype = None

    lib.evo_fixture_create.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(EvoArgSpec)]
    lib.evo_fixture_create.restype = ct.c_void_p
    lib.evo_fixture_destroy.argtypes = [ct.c_void_p]
    lib.evo_fixture_destroy.restype = None

    lib.evo_compile_batch_nvrtc.argtypes = [
        ct.c_int, ct.c_int, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p),
        ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.c_int,
    ]
    lib.evo_compile_batch_nvrtc.restype = ct.c_int
    lib.evo_free_batch_ptx.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    lib.evo_free_batch_ptx.restype = None

    lib.evo_eval_ptx.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_char_p, ct.c_int,
        ct.c_int, ct.c_int, ct.c_int,
        ct.c_void_p, ct.POINTER(ct.c_int),
        ct.c_void_p, ct.POINTER(ct.c_int),
        ct.c_void_p, ct.POINTER(ct.c_int),
        ct.c_float, ct.c_int, ct.POINTER(EvoResult),
    ]
    lib.evo_eval_ptx.restype = None

    lib.evo_eval_fat_cubin.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p),
        ct.POINTER(ct.c_int), ct.POINTER(ct.c_int),
        ct.c_void_p, ct.POINTER(ct.c_int),
        ct.c_void_p, ct.POINTER(ct.c_int),
        ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int),
        ct.c_float, ct.c_int, ct.c_int, ct.c_float, ct.POINTER(EvoResult),
    ]
    lib.evo_eval_fat_cubin.restype = None
    _LIB_SINGLETON = lib
    return lib


class PersistentGpuContext:
    """Persistent CUDA context + 3x L2 flush buffer bound to a specific GPU."""

    def __init__(self, gpu_id: int = 0):
        lib = load_worker_lib()
        if lib is None:
            raise RuntimeError(f"Missing {WORKER_SO_PATH}; run `make build/libcubean_evo_worker.so`.")
        self.lib = lib
        self.gpu_id = gpu_id
        self.handle = lib.evo_ctx_create(gpu_id)
        if not self.handle:
            raise RuntimeError(f"Failed to create persistent CUDA context on GPU {gpu_id}")
        self.arch_cc = int(lib.evo_ctx_arch_cc(self.handle))

    def close(self) -> None:
        if self.handle:
            self.lib.evo_ctx_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "PersistentGpuContext":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class HostFixtureData:
    """CPU-only pickleable prepared fixture bytes + FP64 oracle refs (safe across ProcessPoolExecutor!)."""

    def __init__(
        self,
        cv: CompiledVariant,
        dims: Dict[str, int],
        *,
        scalar_overrides: Optional[Dict[str, Any]] = None,
        tol: Optional[float] = None,
        seed: int = 101,
        skip_oracle: bool = False,
    ):
        self.dims = dict(dims)
        tp = cv.tp
        self.tol = default_tol_for_tp(tp) if tol is None else float(tol)
        # Pickleable entries: (kind, count, raw_bytes_or_none, fval, ival)
        self.entries: List[Tuple[int, int, Optional[bytes], float, int]] = []
        oracle_out: Optional[Dict[str, List[float]]] = None

        if not skip_oracle:
            inputs = generate_inputs(tp, dims, seed=seed)
            q_inputs: Dict[str, Any] = {}
            for p in tp.program.inputs:
                if not p.shape:
                    if scalar_overrides and p.name in scalar_overrides:
                        q_inputs[p.name] = scalar_overrides[p.name]
                    elif p.dtype == "i32":
                        q_inputs[p.name] = int(inputs[p.name])
                    else:
                        q_inputs[p.name] = float(inputs[p.name])
                else:
                    raw = inputs[p.name]
                    if p.dtype != "i32":
                        if p.name in ("Alpha", "alpha"):
                            raw = [0.1 + 0.89 / (1.0 + math.exp(-max(-10.0, min(10.0, float(v))))) for v in raw]
                        elif p.name in ("Beta", "beta"):
                            raw = [0.05 + 0.9 / (1.0 + math.exp(-max(-10.0, min(10.0, float(v))))) for v in raw]
                        elif p.name in ("U", "U_rand") and "gumbel" in tp.program.name.lower():
                            raw = [0.05 + 0.9 / (1.0 + math.exp(-max(-10.0, min(10.0, float(v))))) for v in raw]
                        elif p.name in ("Rstd", "rstd"):
                            raw = [abs(float(v)) + 0.25 for v in raw]
                        elif p.name == "LSE":
                            raw = [2.5 + 0.5 * math.tanh(float(v)) for v in raw]
                        elif p.name == "Targets" and "focal" in tp.program.name.lower():
                            raw = [1.0 if float(v) > 0.0 else 0.0 for v in raw]
                        elif (p.name == "V" and any(k in tp.program.name.lower() for k in ("adam", "rmsprop", "ademamix"))) or (
                            p.name == "S" and "adagrad" in tp.program.name.lower()
                        ):
                            raw = [abs(float(v)) + 0.05 for v in raw]
                    if p.dtype == "bf16":
                        q_inputs[p.name] = [_bf16_bits_to_float(_float_to_bf16_bits(v)) for v in raw]
                    elif p.dtype == "f16":
                        q_inputs[p.name] = [struct.unpack("<e", struct.pack("<e", float(v)))[0] for v in raw]
                    elif p.dtype == "f8e4m3":
                        q_inputs[p.name] = [_f8e4m3_bits_to_float(_float_to_f8e4m3_bits(v)) for v in raw]
                    elif p.dtype == "f8e5m2":
                        q_inputs[p.name] = [_f8e5m2_bits_to_float(_float_to_f8e5m2_bits(v)) for v in raw]
                    elif p.dtype == "i8":
                        q_inputs[p.name] = [max(-128, min(127, int(round(float(v) * 16.0)))) for v in raw]
                    elif p.dtype in ("u8", "i4x2", "f4e2m1x2"):
                        q_inputs[p.name] = [int(v) & 0xFF for v in raw]
                    elif p.dtype == "i32":
                        q_inputs[p.name] = [int(v) for v in raw]
                    else:
                        q_inputs[p.name] = [float(v) for v in raw]
            res_o = interpret_bean_safe(tp, q_inputs, dims)
            if not res_o.ok:
                raise RuntimeError(f"ORACLE_FAIL:{res_o.detail}")
            oracle_out = res_o.outputs

            for p in tp.program.inputs:
                if not p.shape:
                    if p.dtype == "i32":
                        self.entries.append((ARG_SCALAR_I32, 0, None, 0.0, int(q_inputs[p.name])))
                    else:
                        self.entries.append((ARG_SCALAR_F32, 0, None, float(q_inputs[p.name]), 0))
                else:
                    vals = q_inputs[p.name]
                    if p.dtype == "bf16":
                        b = struct.pack(f"<{len(vals)}H", *[_float_to_bf16_bits(v) for v in vals])
                        kind = ARG_IN_BF16
                    elif p.dtype == "f16":
                        b = struct.pack(f"<{len(vals)}H", *[_float_to_f16_bits(v) for v in vals])
                        kind = ARG_IN_F16
                    elif p.dtype == "f8e4m3":
                        b = bytes(_float_to_f8e4m3_bits(v) for v in vals)
                        kind = ARG_IN_U8
                    elif p.dtype == "f8e5m2":
                        b = bytes(_float_to_f8e5m2_bits(v) for v in vals)
                        kind = ARG_IN_U8
                    elif p.dtype == "i8":
                        b = struct.pack(f"<{len(vals)}b", *[max(-128, min(127, int(v))) for v in vals])
                        kind = ARG_IN_U8
                    elif p.dtype in ("u8", "i4x2", "f4e2m1x2"):
                        b = bytes(int(v) & 0xFF for v in vals)
                        kind = ARG_IN_U8
                    elif p.dtype == "i32":
                        b = struct.pack(f"<{len(vals)}i", *[int(v) for v in vals])
                        kind = ARG_IN_I32
                    else:
                        b = struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])
                        kind = ARG_IN_F32
                    self.entries.append((kind, len(vals), b, 0.0, 0))
        else:
            max_dim = max((int(v) for v in dims.values()), default=64)
            for idx_p, p in enumerate(tp.program.inputs):
                if not p.shape:
                    val = scalar_overrides[p.name] if (scalar_overrides and p.name in scalar_overrides) else (1 if p.dtype == "i32" else 1e-5)
                    if p.dtype == "i32":
                        self.entries.append((ARG_SCALAR_I32, 0, None, 0.0, int(val)))
                    else:
                        self.entries.append((ARG_SCALAR_F32, 0, None, float(val), 0))
                else:
                    n_el = 1
                    for dsym in p.shape:
                        n_el *= int(dsym) if dsym.isdigit() else int(dims[dsym])
                    b = _pack_fast_bench_bytes(p.dtype, n_el, seed + idx_p * 17, max_i32=min(max_dim, 128))
                    kind = {
                        "bf16": ARG_IN_BF16, "f16": ARG_IN_F16, "i32": ARG_IN_I32,
                        "f8e4m3": ARG_IN_U8, "f8e5m2": ARG_IN_U8, "i8": ARG_IN_U8,
                        "u8": ARG_IN_U8, "i4x2": ARG_IN_U8, "f4e2m1x2": ARG_IN_U8,
                    }.get(p.dtype, ARG_IN_F32)
                    self.entries.append((kind, n_el, b, 0.0, 0))

        atomic_set = set(_find_atomic_outputs(tp.program))
        for p in tp.program.outputs:
            n_el = 1
            for dsym in p.shape:
                n_el *= int(dsym) if dsym.isdigit() else int(dims[dsym])
            is_atomic = p.name in atomic_set
            kind = {
                "bf16": ARG_OUT_BF16,
                "f16": ARG_OUT_F16,
                "f8e4m3": ARG_OUT_F8E4M3,
                "f8e5m2": ARG_OUT_F8E5M2,
                "u8": ARG_OUT_U8,
                "i4x2": ARG_OUT_U8,
                "f4e2m1x2": ARG_OUT_U8,
                "i8": ARG_OUT_I8,
            }.get(p.dtype, ARG_OUT_F32_ATOM if is_atomic else ARG_OUT_F32)
            rb = struct.pack(f"<{len(oracle_out[p.name])}f", *[float(v) for v in oracle_out[p.name]]) if oracle_out is not None else None
            self.entries.append((kind, n_el, rb, 0.0, 0))

        for d in tp.dims:
            self.entries.append((ARG_DIM, 0, None, 0.0, int(dims[d])))

    def to_c_specs(self) -> Tuple[List[EvoArgSpec], List[bytes]]:
        specs: List[EvoArgSpec] = []
        keepalive: List[bytes] = []
        for kind, count, raw, fval, ival in self.entries:
            ptr = None
            if raw is not None:
                keepalive.append(raw)
                ptr = ct.cast(ct.c_char_p(raw), ct.c_void_p)
            specs.append(EvoArgSpec(kind, count, ptr, fval, ival))
        return specs, keepalive


class GpuFixture:
    """VRAM-resident input/output/oracle fixture reused across all candidates in a campaign."""

    def __init__(
        self,
        ctx: PersistentGpuContext,
        cv: Optional[CompiledVariant],
        dims: Optional[Dict[str, int]] = None,
        *,
        host_data: Optional[HostFixtureData] = None,
        scalar_overrides: Optional[Dict[str, Any]] = None,
        tol: Optional[float] = None,
        seed: int = 101,
        skip_oracle: bool = False,
    ):
        self.ctx = ctx
        hd = host_data if host_data is not None else HostFixtureData(
            cv, dims, scalar_overrides=scalar_overrides, tol=tol, seed=seed, skip_oracle=skip_oracle,
        )
        self.dims = dict(hd.dims)
        self.tol = hd.tol
        c_specs, _keep = hd.to_c_specs()
        arr = (EvoArgSpec * len(c_specs))(*c_specs)
        self.handle = ctx.lib.evo_fixture_create(ctx.handle, len(c_specs), arr)

    def close(self) -> None:
        if self.handle:
            self.ctx.lib.evo_fixture_destroy(self.handle)
            self.handle = None


def compile_batch_nvrtc_ptx(
    arch_cc: int,
    cuda_srcs: Sequence[str],
    names: Sequence[str],
    *,
    n_threads: Optional[int] = None,
) -> Tuple[ct.Array, List[int], List[bool]]:
    """Compile a batch of CUDA sources directly to native `sm_XX` CUBINs in parallel across CPU cores."""
    lib = load_worker_lib()
    assert lib is not None
    n = len(cuda_srcs)
    threads = n_threads if n_threads is not None else min(max(1, (os.cpu_count() or 8)), 24)
    c_srcs = (ct.c_char_p * n)(*[s.encode("utf-8") for s in cuda_srcs])
    c_names = (ct.c_char_p * n)(*[f"{nm}.cu".encode("utf-8") for nm in names])
    out_ptx = (ct.c_void_p * n)()
    out_sizes = (ct.c_int * n)()
    out_ok = (ct.c_int * n)()
    lib.evo_compile_batch_nvrtc(arch_cc, n, c_srcs, c_names, out_ptx, out_sizes, out_ok, threads)
    return out_ptx, [int(out_sizes[i]) for i in range(n)], [bool(out_ok[i]) for i in range(n)]


def free_batch_ptx(ptx_arr: ct.Array) -> None:
    lib = load_worker_lib()
    if lib is not None and len(ptx_arr) > 0:
        lib.evo_free_batch_ptx(len(ptx_arr), ptx_arr)


def eval_ptx_candidate(
    ctx: PersistentGpuContext,
    ptx_ptr: Any,
    cv: CompiledVariant,
    *,
    fix_aligned: Optional[GpuFixture],
    fix_irregular: Optional[GpuFixture],
    fix_bench: Optional[GpuFixture],
    tol: float,
    bench_iters: int,
) -> EvoResult:
    """Evaluate a single precompiled PTX on VRAM-resident fixtures (0-spill + Poison-NaN + Canary + 3x L2 timing)."""
    def _grid3(fix: Optional[GpuFixture]):
        if fix is None:
            return None
        g = [_eval_grid_expr(cv.km.launch.grid_expr[i], fix.dims) for i in range(3)]
        return (ct.c_int * 3)(g[0], g[1], g[2])

    g_al = _grid3(fix_aligned)
    g_ir = _grid3(fix_irregular)
    g_bn = _grid3(fix_bench)
    bx, by, bz = cv.km.launch.block_dims
    smem = int(cv.km.launch.dynamic_smem_bytes)
    res = EvoResult()
    ctx.lib.evo_eval_ptx(
        ctx.handle,
        ptx_ptr,
        cv.km.name.encode("utf-8"),
        smem,
        bx, by, bz,
        fix_aligned.handle if fix_aligned else None, g_al,
        fix_irregular.handle if fix_irregular else None, g_ir,
        fix_bench.handle if fix_bench else None, g_bn,
        ct.c_float(tol),
        int(bench_iters),
        ct.byref(res),
    )
    return res


def eval_fat_cubin_group(
    ctx: PersistentGpuContext,
    cubin_bytes: bytes,
    knames: Sequence[str],
    cvs: Sequence[CompiledVariant],
    *,
    fix_aligned: Optional[GpuFixture],
    fix_irregular: Optional[GpuFixture],
    fix_benches: Sequence[GpuFixture] = (),
    tol: float,
    screen_iters: int,
    confirm_iters: int,
    cur_best_ms: float,
) -> List[EvoResult]:
    """Evaluate `n` schedule kernels packed inside ONE fat CUBIN across `len(fix_benches)` diverse shapes (geomean!)."""
    n = len(cvs)
    nb = min(len(fix_benches), MAX_BENCH_SHAPES)
    c_knames = (ct.c_char_p * n)(*[kn.encode("utf-8") for kn in knames])
    smem_arr = (ct.c_int * n)(*[int(cv.km.launch.dynamic_smem_bytes) for cv in cvs])
    bdims_flat: List[int] = []
    for cv in cvs:
        bdims_flat.extend(int(x) for x in cv.km.launch.block_dims)
    bdims_arr = (ct.c_int * (3 * n))(*bdims_flat)

    def _grids(fix: Optional[GpuFixture]):
        if fix is None:
            return None
        flat: List[int] = []
        for cv in cvs:
            for ax in range(3):
                flat.append(_eval_grid_expr(cv.km.launch.grid_expr[ax], fix.dims))
        return (ct.c_int * (3 * n))(*flat)

    g_al = _grids(fix_aligned)
    g_ir = _grids(fix_irregular)

    if nb > 0:
        bn_handles = (ct.c_void_p * nb)(*[f.handle for f in fix_benches[:nb]])
        g_bn_flat: List[int] = []
        for fb in fix_benches[:nb]:
            for cv in cvs:
                for ax in range(3):
                    g_bn_flat.append(_eval_grid_expr(cv.km.launch.grid_expr[ax], fb.dims))
        g_bn = (ct.c_int * (nb * n * 3))(*g_bn_flat)
    else:
        bn_handles = None
        g_bn = None

    outs = (EvoResult * n)()
    ctx.lib.evo_eval_fat_cubin(
        ctx.handle,
        ct.cast(ct.c_char_p(cubin_bytes), ct.c_void_p),
        n,
        c_knames,
        smem_arr,
        bdims_arr,
        fix_aligned.handle if fix_aligned else None, g_al,
        fix_irregular.handle if fix_irregular else None, g_ir,
        nb, bn_handles, g_bn,
        ct.c_float(tol),
        int(screen_iters),
        int(confirm_iters),
        ct.c_float(cur_best_ms if cur_best_ms < 1e20 else 1e30),
        outs,
    )
    return [outs[i] for i in range(n)]
