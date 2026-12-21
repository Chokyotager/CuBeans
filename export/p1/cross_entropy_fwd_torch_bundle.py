"""Auto-generated Bean Multi-Schedule PyTorch Integration Bundle for `cross_entropy_fwd`."""

from __future__ import annotations
import ctypes as ct
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch

_BUNDLE_DIR = Path(__file__).resolve().parent
_SO_FILE = _BUNDLE_DIR / '' if '' else None
_CUH_FILE = _BUNDLE_DIR / 'p1_cross_entropy_fwd.cuh' if 'p1_cross_entropy_fwd.cuh' else None
_INPUTS_META = json.loads('[{"name": "Z", "dtype": "f32", "shape": ["R", "V"]}, {"name": "target", "dtype": "i32", "shape": ["R"]}, {"name": "label_smoothing", "dtype": "f32", "shape": []}, {"name": "z_loss_weight", "dtype": "f32", "shape": []}, {"name": "softcap", "dtype": "f32", "shape": []}, {"name": "use_softcap", "dtype": "i32", "shape": []}]')
_OUTPUTS_META = json.loads('[{"name": "loss", "dtype": "f32", "shape": ["R"]}, {"name": "lse", "dtype": "f32", "shape": ["R"]}]')
_DIMS = json.loads('["R", "V"]')
_VARIANTS = json.loads('[\n  {\n    "index": 0,\n    "variant_id": "bf16_evolved",\n    "symbol": "bean_cross_entropy_fwd__bf16_evolved",\n    "target": "cuda",\n    "dtype": "bf16",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Z": "bf16",\n      "label_smoothing": "f32",\n      "loss": "bf16",\n      "lse": "bf16",\n      "softcap": "f32",\n      "target": "i32",\n      "use_softcap": "i32",\n      "z_loss_weight": "f32"\n    },\n    "atomic_outputs": [],\n    "mode_consts": {},\n    "schedule_q": [\n      2,\n      0,\n      0,\n      1,\n      0,\n      2,\n      1\n    ],\n    "schedule_dict": {\n      "p0.block_size": 256,\n      "f0.reduce_mode": "warp_shfl",\n      "f0.math_mode": "ieee",\n      "f0.unroll": 2,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.unroll": 4,\n      "f1.vec_width": 2\n    },\n    "rule": {\n      "dtype": "bf16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      256,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "00f9b8ff7e8e4295610eb15d8bf4342a8105eb17611a497a5beb44f576fab760",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  },\n  {\n    "index": 1,\n    "variant_id": "f16_evolved",\n    "symbol": "bean_cross_entropy_fwd__f16_evolved",\n    "target": "cuda",\n    "dtype": "f16",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Z": "f16",\n      "label_smoothing": "f32",\n      "loss": "f16",\n      "lse": "f16",\n      "softcap": "f32",\n      "target": "i32",\n      "use_softcap": "i32",\n      "z_loss_weight": "f32"\n    },\n    "atomic_outputs": [],\n    "mode_consts": {},\n    "schedule_q": [\n      2,\n      1,\n      0,\n      2,\n      0,\n      2,\n      0\n    ],\n    "schedule_dict": {\n      "p0.block_size": 256,\n      "f0.reduce_mode": "smem_tree",\n      "f0.math_mode": "ieee",\n      "f0.unroll": 4,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.unroll": 4,\n      "f1.vec_width": 1\n    },\n    "rule": {\n      "dtype": "f16",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      256,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "a18af7d9fa5a8e37e47ac7292b5913bd32df30cda797ede2f6d1b941942738f3",\n    "strict_fp_contract": "FPContract.mixedStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  },\n  {\n    "index": 2,\n    "variant_id": "f32_evolved",\n    "symbol": "bean_cross_entropy_fwd__f32_evolved",\n    "target": "cuda",\n    "dtype": "f32",\n    "dtype_map": {},\n    "param_dtypes": {\n      "Z": "f32",\n      "label_smoothing": "f32",\n      "loss": "f32",\n      "lse": "f32",\n      "softcap": "f32",\n      "target": "i32",\n      "use_softcap": "i32",\n      "z_loss_weight": "f32"\n    },\n    "atomic_outputs": [],\n    "mode_consts": {},\n    "schedule_q": [\n      3,\n      1,\n      0,\n      1,\n      0,\n      2,\n      1\n    ],\n    "schedule_dict": {\n      "p0.block_size": 512,\n      "f0.reduce_mode": "smem_tree",\n      "f0.math_mode": "ieee",\n      "f0.unroll": 2,\n      "f1.reduce_mode": "warp_shfl",\n      "f1.vec_width": 4,\n      "f1.unroll": 2\n    },\n    "rule": {\n      "dtype": "f32",\n      "mode_eq": {},\n      "dim_bounds": {},\n      "is_default": true\n    },\n    "metrics": {},\n    "grid_expr": [\n      "R",\n      "1",\n      "1"\n    ],\n    "block_dims": [\n      512,\n      1,\n      1\n    ],\n    "smem_bytes": 0,\n    "warp_size": 32,\n    "skip_plans": 0,\n    "strict_verified": true,\n    "interval_skip_verified": true,\n    "strict_error": "",\n    "strict_binding_digest": "25844f417ab234cdcce4b5dc3f33d0787a0952f9c77d6e9670ee8c497d816d72",\n    "strict_fp_contract": "FPContract.ieeeStandard",\n    "strict_hw_contract": "HWContract.cudaDefault"\n  }\n]')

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
# Program: cross_entropy_fwd

def _bean_to_tensor(v, dev, dtype):
    return v.to(device=dev, dtype=dtype) if isinstance(v, torch.Tensor) else torch.tensor(v, device=dev, dtype=dtype)

def _bean_fill(v, shape, dev, dtype):
    t = _bean_to_tensor(v, dev, dtype)
    return t.expand(shape).clone() if shape else t

def _bean_div_t(a, b, mask=None):
    if mask is None:
        return a / b
    if not isinstance(mask, torch.Tensor):
        return (a / b) if bool(mask) else (a * 0.0 if isinstance(a, torch.Tensor) else 0.0)
    m = mask.to(dtype=torch.bool)
    at = _bean_to_tensor(a, m.device, torch.float32)
    bt = _bean_to_tensor(b, m.device, torch.float32)
    b_safe = torch.where(m, bt, torch.ones((), device=m.device, dtype=torch.float32))
    return at / b_safe

def _bean_floordiv_t(a, b, mask=None):
    if mask is None:
        if isinstance(b, torch.Tensor):
            if bool((b == 0).any().item()):
                raise ZeroDivisionError('integer floor division by zero')
            return torch.div(a, b, rounding_mode='floor')
        if int(b) == 0:
            raise ZeroDivisionError('integer floor division by zero')
        return torch.div(a, int(b), rounding_mode='floor') if isinstance(a, torch.Tensor) else (int(a) // int(b))
    if not isinstance(mask, torch.Tensor):
        if not bool(mask):
            return torch.zeros_like(a, dtype=torch.int64) if isinstance(a, torch.Tensor) else 0
        return _bean_floordiv_t(a, b, None)
    m = mask.to(dtype=torch.bool)
    at = _bean_to_tensor(a, m.device, torch.int64)
    bt = _bean_to_tensor(b, m.device, torch.int64)
    if bool(((bt == 0) & m).any().item()):
        raise ZeroDivisionError('integer floor division by zero')
    b_safe = torch.where(m, bt, torch.ones((), device=m.device, dtype=torch.int64))
    return torch.div(at, b_safe, rounding_mode='floor')

def _bean_mod_t(a, b, mask=None):
    if mask is None:
        if isinstance(b, torch.Tensor):
            if bool((b == 0).any().item()):
                raise ZeroDivisionError('integer modulo by zero')
            return torch.remainder(a, b)
        if int(b) == 0:
            raise ZeroDivisionError('integer modulo by zero')
        return torch.remainder(a, int(b)) if isinstance(a, torch.Tensor) else (int(a) % int(b))
    if not isinstance(mask, torch.Tensor):
        if not bool(mask):
            return torch.zeros_like(a, dtype=torch.int64) if isinstance(a, torch.Tensor) else 0
        return _bean_mod_t(a, b, None)
    m = mask.to(dtype=torch.bool)
    at = _bean_to_tensor(a, m.device, torch.int64)
    bt = _bean_to_tensor(b, m.device, torch.int64)
    if bool(((bt == 0) & m).any().item()):
        raise ZeroDivisionError('integer modulo by zero')
    b_safe = torch.where(m, bt, torch.ones((), device=m.device, dtype=torch.int64))
    return torch.remainder(at, b_safe)

def _bean_safe_arg(x, mask, safe_val):
    if mask is None:
        return x
    if not isinstance(mask, torch.Tensor):
        return x if bool(mask) else safe_val
    m = mask.to(dtype=torch.bool)
    xt = _bean_to_tensor(x, m.device, torch.float32)
    return torch.where(m, xt, torch.tensor(safe_val, device=m.device, dtype=torch.float32))

def _bean_attach_zero_grad(out, deps):
    if not torch.is_grad_enabled() or not out.is_floating_point() or not deps:
        return out
    z = None
    for d in deps:
        if isinstance(d, torch.Tensor) and d.requires_grad:
            # An empty sum connects autograd without reading any skipped values.
            term = d.unsqueeze(0)[:0].sum().to(device=out.device, dtype=out.dtype)
            z = term if z is None else (z + term)
    return (out + z) if z is not None else out

def _bean_where(cond, true_fn, false_fn, dev, dtype, outer_mask=None, shape=None, c_align_fn=None, t_deps=(), f_deps=()):
    if not isinstance(cond, torch.Tensor):
        take_t = bool(cond)
        val = true_fn(outer_mask) if take_t else false_fn(outer_mask)
        t = _bean_to_tensor(val, dev, dtype)
        out = t.expand(shape) if (shape is not None and t.shape != shape) else t
        return _bean_attach_zero_grad(out, f_deps if take_t else t_deps)
    c = cond.to(device=dev, dtype=torch.bool)
    if c.ndim == 0:
        take_t = bool(c.item())
        val = true_fn(outer_mask) if take_t else false_fn(outer_mask)
        t = _bean_to_tensor(val, dev, dtype)
        out = t.expand(shape) if (shape is not None and t.shape != shape) else t
        return _bean_attach_zero_grad(out, f_deps if take_t else t_deps)
    if outer_mask is not None and isinstance(outer_mask, torch.Tensor):
        om = outer_mask.to(device=dev, dtype=torch.bool)
        mt, mf = om & c, om & (~c)
    else:
        mt, mf = c, ~c
    c_w = c_align_fn(c) if c_align_fn is not None else c
    has_t, has_f = bool(mt.any().item()), bool(mf.any().item())
    if has_t and not has_f:
        t = _bean_to_tensor(true_fn(mt), dev, dtype)
        out = (t.expand(shape) if t.shape != shape else t) if shape is not None else t.expand(torch.broadcast_shapes(c_w.shape, t.shape))
        return _bean_attach_zero_grad(out, f_deps)
    if has_f and not has_t:
        t = _bean_to_tensor(false_fn(mf), dev, dtype)
        out = (t.expand(shape) if t.shape != shape else t) if shape is not None else t.expand(torch.broadcast_shapes(c_w.shape, t.shape))
        return _bean_attach_zero_grad(out, t_deps)
    if not has_t and not has_f:
        out = torch.zeros(shape if shape is not None else c_w.shape, device=dev, dtype=dtype)
        return _bean_attach_zero_grad(out, t_deps + f_deps)
    tv = _bean_to_tensor(true_fn(mt), dev, dtype)
    fv = _bean_to_tensor(false_fn(mf), dev, dtype)
    out = torch.where(c_w, tv, fv)
    return out.expand(shape) if (shape is not None and out.shape != shape) else out

def _bean_and(lhs, rhs_fn, dev, outer_mask=None, shape=None, l_align_fn=None):
    if not isinstance(lhs, torch.Tensor):
        if not bool(lhs):
            return torch.zeros(shape, device=dev, dtype=torch.bool) if shape is not None else False
        val = rhs_fn(outer_mask)
        t = _bean_to_tensor(val, dev, torch.bool)
        return t.expand(shape) if (shape is not None and t.shape != shape) else t
    lt = lhs.to(device=dev, dtype=torch.bool)
    mt = (outer_mask.to(device=dev, dtype=torch.bool) & lt) if isinstance(outer_mask, torch.Tensor) else lt
    lt_w = l_align_fn(lt) if l_align_fn is not None else lt
    if not bool(mt.any().item()):
        return torch.zeros(shape if shape is not None else lt_w.shape, device=dev, dtype=torch.bool)
    rt = _bean_to_tensor(rhs_fn(mt), dev, torch.bool)
    out = lt_w & rt
    return out.expand(shape) if (shape is not None and out.shape != shape) else out

def _bean_or(lhs, rhs_fn, dev, outer_mask=None, shape=None, l_align_fn=None):
    if not isinstance(lhs, torch.Tensor):
        if bool(lhs):
            return torch.ones(shape, device=dev, dtype=torch.bool) if shape is not None else True
        val = rhs_fn(outer_mask)
        t = _bean_to_tensor(val, dev, torch.bool)
        return t.expand(shape) if (shape is not None and t.shape != shape) else t
    lt = lhs.to(device=dev, dtype=torch.bool)
    mf = (outer_mask.to(device=dev, dtype=torch.bool) & (~lt)) if isinstance(outer_mask, torch.Tensor) else (~lt)
    lt_w = l_align_fn(lt) if l_align_fn is not None else lt
    if not bool(mf.any().item()):
        return torch.ones(shape if shape is not None else lt_w.shape, device=dev, dtype=torch.bool)
    rt = _bean_to_tensor(rhs_fn(mf), dev, torch.bool)
    out = lt_w | rt
    return out.expand(shape) if (shape is not None and out.shape != shape) else out


def _torch_fallback_cross_entropy_fwd(Z: torch.Tensor, target: torch.Tensor, label_smoothing: float, z_loss_weight: float, softcap: float, use_softcap: int):
    """Bean kernel `cross_entropy_fwd(Z: f32[R, V], target: i32[R], label_smoothing: f32, z_loss_weight: f32, softcap: f32, use_softcap: i32) -> (loss: f32[R], lse: f32[R])`."""
    R, V = Z.shape
    _dev = Z.device
    v = torch.arange(V, device=_dev, dtype=torch.int64)
    # tile_fold v in 0..V using Product(OnlineLSE, Sum)
    s = _bean_where((use_softcap == 0), lambda _m0: Z.float(), lambda _m1: (softcap * torch.tanh((Z.float() / softcap))), _dev, torch.float32, None, (R, V), None, (Z,), (softcap, Z))
    lse_v = s
    hit = torch.where((v.unsqueeze(0) == target.to(torch.int64).unsqueeze(-1)), s, _bean_to_tensor(0.0, _dev, torch.float32))
    _lse_x2 = lse_v
    m = _lse_x2.amax(dim=1)
    l = torch.exp(_lse_x2 - m.unsqueeze(1)).sum(dim=1)
    s_tgt = (hit).sum(dim=1)
    # tile_fold v in 0..V using Sum
    sum_s = (_bean_where((use_softcap == 0), lambda _m3: Z.float(), lambda _m4: (softcap * torch.tanh((Z.float() / softcap))), _dev, torch.float32, None, (R, V), None, (Z,), (softcap, Z))).sum(dim=1)
    lse_val = (m + torch.log(l))
    nll = (lse_val - s_tgt)
    smooth_loss = (lse_val - (sum_s / float(V)))
    ce = (((1.0 - label_smoothing) * nll) + (label_smoothing * smooth_loss))
    total = (ce + ((z_loss_weight * lse_val) * lse_val))
    lse = (lse_val).to(torch.float32)
    loss = (torch.where((target.to(torch.int64) < 0), _bean_to_tensor(0.0, _dev, torch.float32), total)).to(torch.float32)
    return (loss, lse)

_LIB = None
if _SO_FILE is not None and _SO_FILE.is_file():
    _LIB = ct.CDLL(str(_SO_FILE))
    _LIB.bean_dispatch_cross_entropy_fwd.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_cross_entropy_fwd.restype = ct.c_int
    _LIB.bean_dispatch_variant_cross_entropy_fwd.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
    _LIB.bean_dispatch_variant_cross_entropy_fwd.restype = ct.c_int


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


def select_variant(Z, target, label_smoothing, z_loss_weight, softcap, use_softcap) -> Dict[str, Any]:
    """Return the manifest entry of the workload-dispatched variant (fail-closed if none match)."""
    arg_map = {'Z': Z, 'target': target, 'label_smoothing': label_smoothing, 'z_loss_weight': z_loss_weight, 'softcap': softcap, 'use_softcap': use_softcap}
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


def run_cross_entropy_fwd(Z, target, label_smoothing, z_loss_weight, softcap, use_softcap, *, prefer_native: bool = True):
    """Execute `cross_entropy_fwd` using the verified multi-schedule bundle (zero-copy CPU `.so` or PyTorch)."""
    arg_map = {'Z': Z, 'target': target, 'label_smoothing': label_smoothing, 'z_loss_weight': z_loss_weight, 'softcap': softcap, 'use_softcap': use_softcap}
    dims, in_dtypes, dev = _infer_dims_and_dtypes(arg_map)
    vm = select_variant(Z, target, label_smoothing, z_loss_weight, softcap, use_softcap)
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
        rc = _LIB.bean_dispatch_variant_cross_entropy_fwd(ct.c_int(int(vm["index"])), arr)
        if rc != 0:
            raise RuntimeError(f"Native bundle dispatch failed (rc={rc}) for variant {vm['variant_id']!r}")
        return outs[0] if len(outs) == 1 else tuple(outs)

    # PyTorch / GPU / autograd path (casts each output to its exact per-parameter specialized dtype!)
    res = _torch_fallback_cross_entropy_fwd(Z, target, label_smoothing, z_loss_weight, softcap, use_softcap)
    if isinstance(res, tuple):
        casted = []
        for pm, r in zip(_OUTPUTS_META, res):
            out_dt_s = pdt.get(pm["name"], pm["dtype"] if pm["dtype"] == "i32" else vm["dtype"])
            casted.append(r.to(_DTYPE_TO_TORCH[out_dt_s]) if r.is_floating_point() else r)
        return tuple(casted)
    pm0 = _OUTPUTS_META[0]
    out_dt_s = pdt.get(pm0["name"], pm0["dtype"] if pm0["dtype"] == "i32" else vm["dtype"])
    return res.to(_DTYPE_TO_TORCH[out_dt_s]) if res.is_floating_point() else res
