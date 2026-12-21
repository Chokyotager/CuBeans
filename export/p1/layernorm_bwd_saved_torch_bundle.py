"""Auto-generated Bean Multi-Schedule PyTorch Integration Bundle for `layernorm_bwd_saved`."""

from __future__ import annotations
import ctypes as ct
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

_BUNDLE_DIR = Path(__file__).resolve().parent
_SO_FILE = _BUNDLE_DIR / '' if '' else None
_CUH_FILE = _BUNDLE_DIR / 'p1_layernorm_bwd_saved.cuh' if 'p1_layernorm_bwd_saved.cuh' else None
_INPUTS_META = json.loads('[{"name": "X", "dtype": "f32", "shape": ["R", "D"]}, {"name": "W", "dtype": "f32", "shape": ["D"]}, {"name": "dY", "dtype": "f32", "shape": ["R", "D"]}, {"name": "Mean", "dtype": "f32", "shape": ["R"]}, {"name": "Rstd", "dtype": "f32", "shape": ["R"]}]')
_OUTPUTS_META = json.loads('[{"name": "dX", "dtype": "f32", "shape": ["R", "D"]}, {"name": "dW", "dtype": "f32", "shape": ["D"]}, {"name": "dB", "dtype": "f32", "shape": ["D"]}]')
_DIMS = json.loads('["R", "D"]')
_VARIANTS = json.loads('[\n  {\n    "index": 0,\n    "variant_id": "bf16_evolved",\n    "symbol": "bean_layernorm_bwd_saved__bf16_evolved",\n    "target": "cuda",\n    "dtype": "bf16",\n    "dtype_map": {\n      "dB": "f32",\n      "dW": "f32"\n    },\n    "param_dtypes": {\n      "Mean": "bf16",\n      "Rstd": "bf16",\n      "W": "bf16",\n      "X": "bf16",\n      "dB": "f32",\n      "dW": "f32",\n      "dX": "bf16",\n      "dY": "bf16"\n    },\n    "atomic_outputs": [\n      "dB",\n      "dW"\n    ],\n    "mode_consts": {},\n    "schedule_q": [\n      3,\n      0,\n      0,\n      2,\n      2,\n      0,\n      2,\n      1,\n      0,\n      1\n    ],\n    "schedule_dict": {\n      "p0.block_size": 512,\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 1,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.unroll": 4,\n      "p1.unroll": 1,\n      "f0.vec_width": 4,\n      "f1.vec_width": 2,\n      "p1.vec_width": 1,\n      "p0.rows_per_cta": 4\n    },\n    "rule": {\n      "dtype": "bf16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "(R + 3) / 4",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      512,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "48c611f01a305b320a0eb55923721082a06410a61132aa83561096d8ab4f11fb",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  },\n  {\n    "index": 1,\n    "variant_id": "f16_evolved",\n    "symbol": "bean_layernorm_bwd_saved__f16_evolved",\n    "target": "cuda",\n    "dtype": "f16",\n    "dtype_map": {\n      "dB": "f32",\n      "dW": "f32"\n    },\n    "param_dtypes": {\n      "Mean": "f16",\n      "Rstd": "f16",\n      "W": "f16",\n      "X": "f16",\n      "dB": "f32",\n      "dW": "f32",\n      "dX": "f16",\n      "dY": "f16"\n    },\n    "atomic_outputs": [\n      "dB",\n      "dW"\n    ],\n    "mode_consts": {},\n    "schedule_q": [\n      3,\n      0,\n      0,\n      3,\n      1,\n      0,\n      1,\n      1,\n      0,\n      2\n    ],\n    "schedule_dict": {\n      "p0.block_size": 512,\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 1,\n      "f1.reduce_mode": "smem_tree",\n      "f1.unroll": 2,\n      "p1.unroll": 1,\n      "f0.vec_width": 2,\n      "f1.vec_width": 2,\n      "p1.vec_width": 1,\n      "p0.rows_per_cta": 8\n    },\n    "rule": {\n      "dtype": "f16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "(R + 7) / 8",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      512,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "350bf9fa7be3a92b0f3e528543833fb3d8f667ced310318fac0ab0331a1a5f59",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  },\n  {\n    "index": 2,\n    "variant_id": "f32_evolved",\n    "symbol": "bean_layernorm_bwd_saved__f32_evolved",\n    "target": "cuda",\n    "dtype": "f32",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Mean": "f32",\n      "Rstd": "f32",\n      "W": "f32",\n      "X": "f32",\n      "dB": "f32",\n      "dW": "f32",\n      "dX": "f32",\n      "dY": "f32"\n    },\n    "atomic_outputs": [\n      "dB",\n      "dW"\n    ],\n    "mode_consts": {},\n    "schedule_q": [\n      3,\n      1,\n      0,\n      2,\n      2,\n      0,\n      1,\n      0,\n      0,\n      2\n    ],\n    "schedule_dict": {\n      "p0.block_size": 512,\n      "f0.reduce_mode": "smem_tree",\n      "f0.vec_width": 1,\n      "f0.unroll": 4,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.vec_width": 1,\n      "f1.unroll": 2,\n      "p1.unroll": 1,\n      "p1.vec_width": 1,\n      "p0.rows_per_cta": 8\n    },\n    "rule": {\n      "dtype": "f32",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "(R + 7) / 8",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      512,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "d7bf75baf2b02b66f6192c84b2440cb33d0e6f14bdf4a92cc7a5897c41f64e9a",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  }\n]')

_TORCH_TO_DTYPE = {
    torch.float32: ("f32", 0),
    torch.float16: ("f16", 1),
    torch.bfloat16: ("bf16", 2),
    torch.float8_e4m3fn: ("f8e4m3", 3),
    torch.float8_e5m2: ("f8e5m2", 4),
    torch.int8: ("i8", 5),
    torch.uint8: ("u8", 6),
    torch.int32: ("i32", 8),
}
_DTYPE_TO_TORCH = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f8e4m3": torch.float8_e4m3fn,
    "f8e5m2": torch.float8_e5m2,
    "i8": torch.int8,
    "u8": torch.uint8,
    "i4x2": torch.uint8,
    "i32": torch.int32,
}

# Auto-decompiled by Bean -> PyTorch Backend (standalone, zero Bean runtime deps)
# Program: layernorm_bwd_saved


def _torch_fallback_layernorm_bwd_saved(X: torch.Tensor, W: torch.Tensor, dY: torch.Tensor, Mean: torch.Tensor, Rstd: torch.Tensor):
    """Bean kernel `layernorm_bwd_saved(X: f32[R, D], W: f32[D], dY: f32[R, D], Mean: f32[R], Rstd: f32[R]) -> (dX: f32[R, D], dW: f32[D], dB: f32[D])`."""
    R, D = X.shape
    _dev = X.device
    dW = torch.zeros((D,), dtype=torch.float32, device=_dev)
    dB = torch.zeros((D,), dtype=torch.float32, device=_dev)
    mu = Mean.float()
    inv_std = Rstd.float()
    # tile_fold d in 0..D using Sum
    sum_dyw = torch.matmul(dY.float(), W.float())
    # tile_fold d in 0..D using Sum
    sum_dyw_xhat = ((((dY.float() * W.float().unsqueeze(0)) * (X.float() - mu.unsqueeze(-1)))).sum(dim=1) * inv_std)
    mean_dyw = (sum_dyw / float(D))
    mean_dyw_xhat = (sum_dyw_xhat / float(D))
    x_hat = ((X.float() - mu.unsqueeze(-1)) * inv_std.unsqueeze(-1))
    dy = dY.float()
    dX = (((((dy * W.float().unsqueeze(0)) - mean_dyw.unsqueeze(-1)) - (x_hat * mean_dyw_xhat.unsqueeze(-1))) * inv_std.unsqueeze(-1))).to(torch.float32)
    dW = dW + (((dy * x_hat)).sum(dim=0)).to(torch.float32)
    dB = dB + ((dy).sum(dim=0)).to(torch.float32)
    return (dX, dW, dB)

_LIB = None
if _SO_FILE is not None and _SO_FILE.is_file():
    _LIB = ct.CDLL(str(_SO_FILE))
    _LIB.bean_dispatch_layernorm_bwd_saved.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_layernorm_bwd_saved.restype = ct.c_int
    _LIB.bean_dispatch_variant_layernorm_bwd_saved.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_variant_layernorm_bwd_saved.restype = ct.c_int


def _infer_dims_and_dtypes(arg_map: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, str], torch.device]:
    dims: Dict[str, int] = {}
    in_dtypes: Dict[str, str] = {}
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
        if val.dtype not in _TORCH_TO_DTYPE:
            raise TypeError(f"Unsupported tensor dtype {val.dtype} on {pm['name']!r} (fail-closed)")
        dt_s, _ = _TORCH_TO_DTYPE[val.dtype]
        if pm["dtype"] == "i4x2" and dt_s == "u8":
            dt_s = "i4x2"
        in_dtypes[pm["name"]] = dt_s
    if not in_dtypes or dev is None:
        raise ValueError("Bundle call requires at least one tensor input")
    return dims, in_dtypes, dev


def select_variant(X, W, dY, Mean, Rstd) -> Dict[str, Any]:
    """Return the manifest entry of the workload-dispatched variant (fail-closed if none match)."""
    arg_map = {'X': X, 'W': W, 'dY': dY, 'Mean': Mean, 'Rstd': Rstd}
    dims, in_dtypes, _ = _infer_dims_and_dtypes(arg_map)
    for vm in _VARIANTS:
        rule = vm["rule"]
        pdt = vm.get("param_dtypes") or {}
        if any(pdt.get(k, rule["dtype"]) != dt_s for k, dt_s in in_dtypes.items()):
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
    raise RuntimeError(f"No matching variant in bundle for input dtypes={in_dtypes}, dims={dims}")


def run_layernorm_bwd_saved(X, W, dY, Mean, Rstd, *, prefer_native: bool = True):
    """Execute `layernorm_bwd_saved` using the verified multi-schedule bundle (zero-copy CPU `.so` or PyTorch)."""
    arg_map = {'X': X, 'W': W, 'dY': dY, 'Mean': Mean, 'Rstd': Rstd}
    dims, in_dtypes, dev = _infer_dims_and_dtypes(arg_map)
    vm = select_variant(X, W, dY, Mean, Rstd)
    pdt = vm.get("param_dtypes") or {}
    atomic_outs = set(vm.get("atomic_outputs") or [])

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
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            out_dt = _DTYPE_TO_TORCH[out_dt_s]
            ot = torch.zeros(shape, dtype=out_dt, device=dev) if pm["name"] in atomic_outs else torch.empty(shape, dtype=out_dt, device=dev)
            outs.append(ot)
            ptrs.append(int(ot.data_ptr()))
        for d in _DIMS:
            cd = ct.c_int(int(dims[d]))
            keepalive.append(cd)
            ptrs.append(ct.addressof(cd))
        arr = (ct.c_void_p * len(ptrs))(*[ct.c_void_p(p) for p in ptrs])
        rc = _LIB.bean_dispatch_variant_layernorm_bwd_saved(ct.c_int(int(vm["index"])), arr)
        if rc != 0:
            raise RuntimeError(f"Native bundle dispatch failed (rc={rc}) for variant {vm['variant_id']!r}")
        return outs[0] if len(outs) == 1 else tuple(outs)

    # PyTorch / GPU / autograd path (casts each output to its exact per-parameter specialized dtype!)
    res = _torch_fallback_layernorm_bwd_saved(X, W, dY, Mean, Rstd)
    if isinstance(res, tuple):
        casted = []
        for pm, r in zip(_OUTPUTS_META, res):
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            casted.append(r.to(_DTYPE_TO_TORCH[out_dt_s]) if r.is_floating_point() else r)
        return tuple(casted)
    pm0 = _OUTPUTS_META[0]
    out_dt_s = pdt.get(pm0["name"], pm0["dtype"] if pm0["dtype"] == "i32" else vm["dtype"])
    return res.to(_DTYPE_TO_TORCH[out_dt_s]) if res.is_floating_point() else res
