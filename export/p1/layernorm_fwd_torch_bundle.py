"""Auto-generated Bean Multi-Schedule PyTorch Integration Bundle for `layernorm_fwd`."""

from __future__ import annotations
import ctypes as ct
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

_BUNDLE_DIR = Path(__file__).resolve().parent
_SO_FILE = _BUNDLE_DIR / '' if '' else None
_CUH_FILE = _BUNDLE_DIR / 'p1_layernorm_fwd.cuh' if 'p1_layernorm_fwd.cuh' else None
_INPUTS_META = json.loads('[{"name": "X", "dtype": "f32", "shape": ["R", "D"]}, {"name": "W", "dtype": "f32", "shape": ["D"]}, {"name": "B", "dtype": "f32", "shape": ["D"]}, {"name": "eps", "dtype": "f32", "shape": []}]')
_OUTPUTS_META = json.loads('[{"name": "Y", "dtype": "f32", "shape": ["R", "D"]}]')
_DIMS = json.loads('["R", "D"]')
_VARIANTS = json.loads('[\n  {\n    "index": 0,\n    "variant_id": "bf16_prefill_large",\n    "symbol": "bean_layernorm_fwd__bf16_prefill_large",\n    "target": "cuda",\n    "dtype": "bf16",\n    "mode_consts": {},\n    "schedule_q": [\n      2,\n      0,\n      0,\n      0,\n      0,\n      0,\n      0\n    ],\n    "schedule_dict": {\n      "p0.block_size": 256,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 1,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.unroll": 1,\n      "p1.unroll": 1\n    },\n    "rule": {\n      "dtype": "bf16",\n      "mode_eq": {},\n      "dim_bounds": {\n        "R": [\n          1024,\n          null\n        ],\n        "D": [\n          2048,\n          null\n        ]\n      },\n      "is_default": false\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      256,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": ""\n  },\n  {\n    "index": 1,\n    "variant_id": "bf16_geomean_default",\n    "symbol": "bean_layernorm_fwd__bf16_geomean_default",\n    "target": "cuda",\n    "dtype": "bf16",\n    "mode_consts": {},\n    "schedule_q": [\n      3,\n      0,\n      0,\n      1,\n      0,\n      1,\n      1\n    ],\n    "schedule_dict": {\n      "p0.block_size": 512,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 2,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.unroll": 2,\n      "p1.unroll": 2\n    },\n    "rule": {\n      "dtype": "bf16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      512,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": ""\n  },\n  {\n    "index": 2,\n    "variant_id": "f16_geomean_default",\n    "symbol": "bean_layernorm_fwd__f16_geomean_default",\n    "target": "cuda",\n    "dtype": "f16",\n    "mode_consts": {},\n    "schedule_q": [\n      3,\n      0,\n      0,\n      1,\n      0,\n      1,\n      1\n    ],\n    "schedule_dict": {\n      "p0.block_size": 512,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 2,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.unroll": 2,\n      "p1.unroll": 2\n    },\n    "rule": {\n      "dtype": "f16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      512,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": ""\n  },\n  {\n    "index": 3,\n    "variant_id": "f32_geomean_default",\n    "symbol": "bean_layernorm_fwd__f32_geomean_default",\n    "target": "cuda",\n    "dtype": "f32",\n    "mode_consts": {},\n    "schedule_q": [\n      2,\n      0,\n      0,\n      2,\n      1,\n      0,\n      2,\n      1,\n      2,\n      1\n    ],\n    "schedule_dict": {\n      "p0.block_size": 256,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.vec_width": 4,\n      "f0.unroll": 2,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.vec_width": 4,\n      "f1.unroll": 2,\n      "p1.vec_width": 4,\n      "p1.unroll": 2\n    },\n    "rule": {\n      "dtype": "f32",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      256,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": ""\n  }\n]')

_TORCH_TO_DTYPE = {
    torch.float32: ("f32", 0),
    torch.float16: ("f16", 1),
    torch.bfloat16: ("bf16", 2),
}
_DTYPE_TO_TORCH = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "i32": torch.int32,
}

# Auto-decompiled by Bean -> PyTorch Backend (standalone, zero Bean runtime deps)
# Program: layernorm_fwd


def _torch_fallback_layernorm_fwd(X: torch.Tensor, W: torch.Tensor, B: torch.Tensor, eps: float):
    """Bean kernel `layernorm_fwd(X: f32[R, D], W: f32[D], B: f32[D], eps: f32) -> (Y: f32[R, D])`."""
    R, D = X.shape
    _dev = X.device
    # tile_fold d in 0..D using Sum
    sum_x = (X.float()).sum(dim=1)
    mu = (sum_x / float(D))
    # tile_fold d in 0..D using Sum
    sum_var = torch.einsum("ak,ak->a", (X.float() - mu.unsqueeze(-1)), (X.float() - mu.unsqueeze(-1)))
    inv_std = torch.rsqrt(((sum_var / float(D)) + eps))
    Y = (((((X.float() - mu.unsqueeze(-1)) * inv_std.unsqueeze(-1)) * W.float().unsqueeze(0)) + B.float().unsqueeze(0))).to(torch.float32)
    return Y

_LIB = None
if _SO_FILE is not None and _SO_FILE.is_file():
    _LIB = ct.CDLL(str(_SO_FILE))
    _LIB.bean_dispatch_layernorm_fwd.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_layernorm_fwd.restype = ct.c_int


def _infer_dims_and_dtype(arg_map: Dict[str, Any]) -> Tuple[Dict[str, int], str, int, torch.device]:
    dims: Dict[str, int] = {}
    float_dt: Optional[str] = None
    float_code: Optional[int] = None
    dev: Optional[torch.device] = None
    for pm in _INPUTS_META:
        val = arg_map[pm["name"]]
        if not pm["shape"]:
            continue
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for {pm['name']!r}, got {type(val).__name__}")
        if dev is None:
            dev = val.device
        elif val.device != dev:
            raise ValueError(f"Device mismatch on {pm['name']!r}: {val.device} vs {dev}")
        if val.ndim != len(pm["shape"]):
            raise ValueError(f"Rank mismatch on {pm['name']!r}: expected {len(pm['shape'])}, got {val.ndim}")
        for axis_i, sym in enumerate(pm["shape"]):
            sz = int(val.shape[axis_i])
            if sym.isdigit():
                if sz != int(sym):
                    raise ValueError(f"Static dim mismatch on {pm['name']}[{axis_i}]: {sz} != {sym}")
            elif sym in dims:
                if dims[sym] != sz:
                    raise ValueError(f"Dim {sym!r} mismatch: {sz} != {dims[sym]}")
            else:
                dims[sym] = sz
        if pm["dtype"] == "i32":
            if val.dtype != torch.int32:
                raise TypeError(f"Expected torch.int32 for {pm['name']!r}, got {val.dtype}")
        else:
            if val.dtype not in _TORCH_TO_DTYPE:
                raise TypeError(f"Unsupported tensor dtype {val.dtype} on {pm['name']!r} (fail-closed)")
            dt_s, dt_c = _TORCH_TO_DTYPE[val.dtype]
            if float_dt is None:
                float_dt, float_code = dt_s, dt_c
            elif float_dt != dt_s:
                raise TypeError(f"Mixed float tensor dtypes in bundle call: {dt_s} vs {float_dt}")
    if float_dt is None or float_code is None or dev is None:
        raise ValueError("Bundle call requires at least one float tensor input")
    return dims, float_dt, float_code, dev


def select_variant(X, W, B, eps) -> Dict[str, Any]:
    """Return the manifest entry of the workload-dispatched variant (fail-closed if none match)."""
    arg_map = {'X': X, 'W': W, 'B': B, 'eps': eps}
    dims, float_dt, _, _ = _infer_dims_and_dtype(arg_map)
    for vm in _VARIANTS:
        rule = vm["rule"]
        if rule["dtype"] != float_dt:
            continue
        if any(int(arg_map[k]) != int(v) for k, v in rule["mode_eq"].items()):
            continue
        ok = True
        for d, (lo, hi) in rule["dim_bounds"].items():
            dv = dims[d]
            if (lo is not None and dv < lo) or (hi is not None and dv > hi):
                ok = False
                break
        if ok:
            return vm
    raise RuntimeError(f"No matching variant in bundle for dtype={float_dt!r}, dims={dims}")


def run_layernorm_fwd(X, W, B, eps, *, prefer_native: bool = True):
    """Execute `layernorm_fwd` using the verified multi-schedule bundle (zero-copy CPU `.so` or PyTorch)."""
    arg_map = {'X': X, 'W': W, 'B': B, 'eps': eps}
    dims, float_dt, float_code, dev = _infer_dims_and_dtype(arg_map)
    vm = select_variant(X, W, B, eps)

    use_native = (
        prefer_native
        and _LIB is not None
        and dev.type == "cpu"
        and not any(isinstance(arg_map[p["name"]], torch.Tensor) and arg_map[p["name"]].requires_grad for p in _INPUTS_META)
    )
    if use_native:
        keepalive = []
        ptrs: List[int] = []
        for pm in _INPUTS_META:
            val = arg_map[pm["name"]]
            if not pm["shape"]:
                cval = ct.c_int(int(val)) if pm["dtype"] == "i32" else ct.c_float(float(val))
                keepalive.append(cval)
                ptrs.append(ct.addressof(cval))
            else:
                t_c = val.contiguous()
                keepalive.append(t_c)
                ptrs.append(int(t_c.data_ptr()))
        outs: List[torch.Tensor] = []
        for pm in _OUTPUTS_META:
            shape = tuple(int(s) if s.isdigit() else dims[s] for s in pm["shape"])
            out_dt = torch.int32 if pm["dtype"] == "i32" else _DTYPE_TO_TORCH[float_dt]
            ot = torch.empty(shape, dtype=out_dt, device=dev)
            outs.append(ot)
            ptrs.append(int(ot.data_ptr()))
        for d in _DIMS:
            cd = ct.c_int(int(dims[d]))
            keepalive.append(cd)
            ptrs.append(ct.addressof(cd))
        arr = (ct.c_void_p * len(ptrs))(*[ct.c_void_p(p) for p in ptrs])
        rc = _LIB.bean_dispatch_layernorm_fwd(ct.c_int(float_code), arr)
        if rc != 0:
            raise RuntimeError(f"Native bundle dispatch failed (rc={rc}) for variant {vm['variant_id']!r}")
        return outs[0] if len(outs) == 1 else tuple(outs)

    # PyTorch / GPU / autograd path (casts outputs to matched float_dt)
    res = _torch_fallback_layernorm_fwd(X, W, B, eps)
    out_dt = _DTYPE_TO_TORCH[float_dt]
    if isinstance(res, tuple):
        return tuple(r.to(out_dt) if r.is_floating_point() else r for r in res)
    return res.to(out_dt) if res.is_floating_point() else res
