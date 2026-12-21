"""Auto-generated Bean Multi-Schedule PyTorch Integration Bundle for `qknorm_rope_fwd`."""

from __future__ import annotations
import ctypes as ct
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

_BUNDLE_DIR = Path(__file__).resolve().parent
_SO_FILE = _BUNDLE_DIR / '' if '' else None
_CUH_FILE = _BUNDLE_DIR / 'p1_qknorm_rope_fwd.cuh' if 'p1_qknorm_rope_fwd.cuh' else None
_INPUTS_META = json.loads('[{"name": "Q", "dtype": "f32", "shape": ["BH", "T", "2", "Dh"]}, {"name": "W", "dtype": "f32", "shape": ["2", "Dh"]}, {"name": "Cos", "dtype": "f32", "shape": ["T", "Dh"]}, {"name": "Sin", "dtype": "f32", "shape": ["T", "Dh"]}, {"name": "eps", "dtype": "f32", "shape": []}, {"name": "weight_offset", "dtype": "f32", "shape": []}]')
_OUTPUTS_META = json.loads('[{"name": "Out", "dtype": "f32", "shape": ["BH", "T", "2", "Dh"]}]')
_DIMS = json.loads('["BH", "T", "Dh"]')
_VARIANTS = json.loads('[\n  {\n    "index": 0,\n    "variant_id": "bf16_evolved",\n    "symbol": "bean_qknorm_rope_fwd__bf16_evolved",\n    "target": "cuda",\n    "dtype": "bf16",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Cos": "bf16",\n      "Out": "bf16",\n      "Q": "bf16",\n      "Sin": "bf16",\n      "W": "bf16",\n      "eps": "f32",\n      "weight_offset": "f32"\n    },\n    "atomic_outputs": [],\n    "mode_consts": {},\n    "schedule_q": [\n      0,\n      0,\n      0,\n      0,\n      0\n    ],\n    "schedule_dict": {\n      "p0.block_size": 64,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 1,\n      "p2.unroll": 1\n    },\n    "rule": {\n      "dtype": "bf16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "BH * T",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      64,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "7a5b734d826db89cae89ad749c6b513160c6dcbb0b0c235fe3da668a7362e0ea",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  },\n  {\n    "index": 1,\n    "variant_id": "f16_evolved",\n    "symbol": "bean_qknorm_rope_fwd__f16_evolved",\n    "target": "cuda",\n    "dtype": "f16",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Cos": "f16",\n      "Out": "f16",\n      "Q": "f16",\n      "Sin": "f16",\n      "W": "f16",\n      "eps": "f32",\n      "weight_offset": "f32"\n    },\n    "atomic_outputs": [],\n    "mode_consts": {},\n    "schedule_q": [\n      0,\n      0,\n      0,\n      0,\n      0\n    ],\n    "schedule_dict": {\n      "p0.block_size": 64,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 1,\n      "p2.unroll": 1\n    },\n    "rule": {\n      "dtype": "f16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "BH * T",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      64,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "0ede2222b50671f79639219341fbe1c3cc5385f373994ceb0817000de0be64fd",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  },\n  {\n    "index": 2,\n    "variant_id": "f32_evolved",\n    "symbol": "bean_qknorm_rope_fwd__f32_evolved",\n    "target": "cuda",\n    "dtype": "f32",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Cos": "f32",\n      "Out": "f32",\n      "Q": "f32",\n      "Sin": "f32",\n      "W": "f32",\n      "eps": "f32",\n      "weight_offset": "f32"\n    },\n    "atomic_outputs": [],\n    "mode_consts": {},\n    "schedule_q": [\n      0,\n      0,\n      0,\n      0,\n      0\n    ],\n    "schedule_dict": {\n      "p0.block_size": 64,\n      "p0.math_mode": "ieee",\n      "f0.reduce_mode": "warp_shfl",\n      "f0.unroll": 1,\n      "p2.unroll": 1\n    },\n    "rule": {\n      "dtype": "f32",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "BH * T",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      64,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "1d8498cce09b696a42b3d766d49265038347be9ce96239529d344710aaf02ffb",\n    "strict_fp_contract": "FPContract.ieeeStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  }\n]')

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
# Program: qknorm_rope_fwd


def _torch_fallback_qknorm_rope_fwd(Q: torch.Tensor, W: torch.Tensor, Cos: torch.Tensor, Sin: torch.Tensor, eps: float, weight_offset: float):
    """Bean kernel `qknorm_rope_fwd(Q: f32[BH, T, 2, Dh], W: f32[2, Dh], Cos: f32[T, Dh], Sin: f32[T, Dh], eps: f32, weight_offset: f32) -> (Out: f32[BH, T, 2, Dh])`."""
    BH = Q.shape[0]
    T = Q.shape[1]
    Dh = Q.shape[3]
    _dev = Q.device
    Out = torch.zeros((BH, T, 2, Dh), dtype=torch.float32, device=_dev)
    # tile_fold d in 0..Dh using Sum
    a = Q.float()[:, :, 0, :]
    b = Q.float()[:, :, 1, :]
    s_sq = (((a * a) + (b * b))).sum(dim=2)
    inv_rms = torch.rsqrt(((s_sq / (2.0 * float(Dh))) + eps))
    q0 = ((Q.float()[:, :, 0, :] * inv_rms.unsqueeze(-1)) * ((W.float()[0, :] + weight_offset))[None, None, :])
    q1 = ((Q.float()[:, :, 1, :] * inv_rms.unsqueeze(-1)) * ((W.float()[1, :] + weight_offset))[None, None, :])
    c = Cos.float()
    s = Sin.float()
    Out[:, :, 0, :] = (((q0 * c.unsqueeze(0)) - (q1 * s.unsqueeze(0)))).to(torch.float32)
    Out[:, :, 1, :] = (((q1 * c.unsqueeze(0)) + (q0 * s.unsqueeze(0)))).to(torch.float32)
    return Out

_LIB = None
if _SO_FILE is not None and _SO_FILE.is_file():
    _LIB = ct.CDLL(str(_SO_FILE))
    _LIB.bean_dispatch_qknorm_rope_fwd.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_qknorm_rope_fwd.restype = ct.c_int
    _LIB.bean_dispatch_variant_qknorm_rope_fwd.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_variant_qknorm_rope_fwd.restype = ct.c_int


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


def select_variant(Q, W, Cos, Sin, eps, weight_offset) -> Dict[str, Any]:
    """Return the manifest entry of the workload-dispatched variant (fail-closed if none match)."""
    arg_map = {'Q': Q, 'W': W, 'Cos': Cos, 'Sin': Sin, 'eps': eps, 'weight_offset': weight_offset}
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


def run_qknorm_rope_fwd(Q, W, Cos, Sin, eps, weight_offset, *, prefer_native: bool = True):
    """Execute `qknorm_rope_fwd` using the verified multi-schedule bundle (zero-copy CPU `.so` or PyTorch)."""
    arg_map = {'Q': Q, 'W': W, 'Cos': Cos, 'Sin': Sin, 'eps': eps, 'weight_offset': weight_offset}
    dims, in_dtypes, dev = _infer_dims_and_dtypes(arg_map)
    vm = select_variant(Q, W, Cos, Sin, eps, weight_offset)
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
        rc = _LIB.bean_dispatch_variant_qknorm_rope_fwd(ct.c_int(int(vm["index"])), arr)
        if rc != 0:
            raise RuntimeError(f"Native bundle dispatch failed (rc={rc}) for variant {vm['variant_id']!r}")
        return outs[0] if len(outs) == 1 else tuple(outs)

    # PyTorch / GPU / autograd path (casts each output to its exact per-parameter specialized dtype!)
    res = _torch_fallback_qknorm_rope_fwd(Q, W, Cos, Sin, eps, weight_offset)
    if isinstance(res, tuple):
        casted = []
        for pm, r in zip(_OUTPUTS_META, res):
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            casted.append(r.to(_DTYPE_TO_TORCH[out_dt_s]) if r.is_floating_point() else r)
        return tuple(casted)
    pm0 = _OUTPUTS_META[0]
    out_dt_s = pdt.get(pm0["name"], pm0["dtype"] if pm0["dtype"] == "i32" else vm["dtype"])
    return res.to(_DTYPE_TO_TORCH[out_dt_s]) if res.is_floating_point() else res
