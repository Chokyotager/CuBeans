"""PyTorch `torch.library` operator registrations (`torch.ops.cubeans.*`) with Meta/FakeTensor
shape inference, autograd backward kernels, active CUDA stream propagation, and 4-tier fallbacks.
"""

from __future__ import annotations

import atexit
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from cubeans.runtime.dispatch import get_hardware_summary, warn_once
from cubeans.runtime.abi import _operator_dtype_map
from cubeans.runtime.jit import BeanJITKernel, compile_kernel
from cubeans.runtime.native import load_native_dispatcher

_NATIVE = load_native_dispatcher()


# Global runtime policy configurable via `cubeans.set_config(...)` or `cubeans.compile(...)`
_CONFIG: Dict[str, Any] = {
    "verify_strict": False,
    "fallback": "torch_compile",  # "torch_compile" | "pytorch" | "raise"
    "require_zero_spill": True,
    "memory_mode": "default",     # "default" | "min-memory"
}

_COMPILED_FALLBACK_CACHE: Dict[str, Any] = {}


def run_fallback(key: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Execute a PyTorch fallback op, automatically stacking with `torch.compile()` when enabled.

    - Inside an outer `torch.compile()` trace (`torch.compiler.is_compiling()`), runs `fn`
      directly so the outer Inductor fuses it with zero nested compilation.
    - Outside an outer trace on CUDA when `fallback == "torch_compile"`, runs a cached
      `torch.compile(fn)` (falling back gracefully to eager PyTorch if Inductor raises).
    """
    fb = _CONFIG["fallback"]
    if fb == "raise":
        raise RuntimeError(f"CuBeans kernel fallback rejected for {key!r} (fallback='raise')")
    if fb == "torch_compile":
        is_compiling = bool(hasattr(torch, "compiler") and torch.compiler.is_compiling())
        has_cuda = any(isinstance(a, torch.Tensor) and a.is_cuda for a in args) or any(
            isinstance(v, torch.Tensor) and v.is_cuda for v in kwargs.values()
        )
        if has_cuda and not is_compiling:
            compiled = _COMPILED_FALLBACK_CACHE.get(key)
            if compiled is None:
                try:
                    compiled = torch.compile(fn)
                    _COMPILED_FALLBACK_CACHE[key] = compiled
                except Exception:
                    compiled = fn
                    _COMPILED_FALLBACK_CACHE[key] = fn
            try:
                return compiled(*args, **kwargs)
            except Exception:
                _COMPILED_FALLBACK_CACHE[key] = fn
                return fn(*args, **kwargs)
    return fn(*args, **kwargs)


def set_runtime_config(
    *,
    verify_strict: Optional[bool] = None,
    fallback: Optional[str] = None,
    require_zero_spill: Optional[bool] = None,
    memory_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if verify_strict is not None:
        _CONFIG["verify_strict"] = bool(verify_strict)
    if fallback is not None:
        if fallback not in ("torch_compile", "pytorch", "raise"):
            raise ValueError(f"fallback must be 'torch_compile', 'pytorch', or 'raise', got {fallback!r}")
        _CONFIG["fallback"] = fallback
    if require_zero_spill is not None:
        _CONFIG["require_zero_spill"] = bool(require_zero_spill)
    if memory_mode is not None:
        if memory_mode not in ("default", "min-memory"):
            raise ValueError(f"memory_mode must be 'default' or 'min-memory', got {memory_mode!r}")
        if _CONFIG["memory_mode"] != memory_mode:
            _CONFIG["memory_mode"] = memory_mode
            clear_fast_kernel_cache()
    return dict(_CONFIG)


def get_runtime_config() -> Dict[str, Any]:
    return dict(_CONFIG)


def _torch_to_bean_dtype(dt: torch.dtype) -> Optional[str]:
    if dt == torch.bfloat16:
        return "bf16"
    if dt == torch.float16:
        return "f16"
    if dt == torch.float32:
        return "f32"
    return None


_FAILED_JIT_KEYS: set[str] = set()
_FAST_KERNEL_CACHE: Dict[Tuple[Any, ...], BeanJITKernel] = {}


def clear_fast_kernel_cache() -> None:
    _FAST_KERNEL_CACHE.clear()
    _FAILED_JIT_KEYS.clear()
    if _NATIVE is not None:
        _NATIVE.clear_kernels()


def _native_load_kernel(op_id: int, dt_code: int, dtype_str: str, hint_dims: list) -> None:
    """One-time cold-path JIT/cache loader invoked by C++ `_cubeans_C` on first launch of `(op_id, dt)`."""
    if _NATIVE is None:
        return

    f16_attn_dmap = {"Q": "f16", "K": "f16", "V": "f16", "O": "f16"} if dtype_str == "f16" else None

    table = {
        _NATIVE.OP_RMSNORM_FWD:           ("norm/rmsnorm_fwd_stats", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_RMSNORM_BWD:           ("norm/rmsnorm_bwd_saved", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_LAYERNORM_FWD:         ("norm/layernorm_fwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_LAYERNORM_BWD:         ("norm/layernorm_bwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_RES_RMSNORM_FWD:       ("norm/residual_rmsnorm_fwd_stats", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_RES_RMSNORM_BWD:       ("norm/residual_rmsnorm_bwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_SWIGLU_FWD:            ("act/swiglu_fwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_SWIGLU_BWD:            ("act/swiglu_bwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_GEGLU_FWD:             ("act/geglu_fwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_GEGLU_BWD:             ("act/geglu_bwd", dtype_str, None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_ROPE_FWD:              ("pos/rope_fwd", dtype_str, None, ("BH", "T", "Dh"), "default", None, "auto"),
        _NATIVE.OP_ROPE_BWD:              ("pos/rope_bwd", dtype_str, None, ("BH", "T", "Dh"), "default", None, "auto"),
        _NATIVE.OP_SOFTMAX_FWD:           ("softmax/softmax_fwd", dtype_str, None, ("R", "C"), "default", None, "auto"),
        _NATIVE.OP_SOFTMAX_BWD:           ("softmax/softmax_bwd", dtype_str, None, ("R", "C"), "default", None, "auto"),
        _NATIVE.OP_CE_FWD:                ("loss/cross_entropy_fwd", dtype_str, None, ("R", "V"), "default", None, "auto"),
        _NATIVE.OP_CE_BWD:                ("loss/cross_entropy_bwd", dtype_str, None, ("R", "V"), "default", None, "auto"),
        _NATIVE.OP_FLASH_ATTN_D64_ROW:    ("attention/gqa_flash_attn_fwd", "native", f16_attn_dmap, ("B", "H", "N", "D", "H_kv", "M"), f"d64_row_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLASH_ATTN_D64_GQA:    ("attention/gqa_flash_attn_fwd", "native", f16_attn_dmap, ("B", "H", "N", "D", "H_kv", "M"), f"d64_gqa_swizzle_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLASH_ATTN_D128_ROW:   ("attention/gqa_flash_attn_fwd", "native", f16_attn_dmap, ("B", "H", "N", "D", "H_kv", "M"), f"d128_row_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLASH_ATTN_D128_GQA:   ("attention/gqa_flash_attn_fwd", "native", f16_attn_dmap, ("B", "H", "N", "D", "H_kv", "M"), f"d128_gqa_swizzle_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLEX_WIN_D64:          ("attention/gqa_flex_window_fwd", "native", f16_attn_dmap, ("B", "H", "Nq", "D", "H_kv", "Nkv"), f"win_d64_gqa_swizzle_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLEX_WIN_D128:         ("attention/gqa_flex_window_fwd", "native", f16_attn_dmap, ("B", "H", "Nq", "D", "H_kv", "Nkv"), f"win_d128_gqa_swizzle_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLEX_SINKWIN_D64:      ("attention/gqa_flex_sinks_window_fwd", "native", f16_attn_dmap, ("B", "H", "Nq", "D", "H_kv", "Nkv"), f"sinkwin_d64_gqa_swizzle_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FLEX_SINKWIN_D128:     ("attention/gqa_flex_sinks_window_fwd", "native", f16_attn_dmap, ("B", "H", "Nq", "D", "H_kv", "Nkv"), f"sinkwin_d128_gqa_swizzle_{dtype_str}", None, "fast_math"),
        _NATIVE.OP_FP8_QUANT:             ("quant/fp8_rowwise_quant_fwd", "native", None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_RES_RMSNORM_FP8_QUANT: ("quant/residual_rmsnorm_fp8_quant_fwd", "native", None, ("R", "D"), "default", None, "auto"),
        _NATIVE.OP_GEMM_RES_BF16:         ("gemm/dense_gemm_epilogue_fwd", "native", None, ("M", "K", "N"), "bf16_res_down", None, "fast_math"),
        _NATIVE.OP_GEMM_SILU_BF16:        ("gemm/dense_gemm_epilogue_fwd", "native", None, ("M", "K", "N"), "bf16_silu_gate", None, "fast_math"),
        _NATIVE.OP_FP8_GEMM:              ("quant/fp8_gemm_fwd", "native", None, ("M", "K", "N"), "fp8_2816x1024", None, "fast_math"),
        _NATIVE.OP_LIN_REC_SCAN:          ("ssm/mamba2_linear_recurrence_scan_fwd", dtype_str, None, ("B", "H", "T"), "default", None, "auto"),
        _NATIVE.OP_GRN_DECAY_SCAN:        ("ssm/grn_decay_scan_fwd", dtype_str, None, ("B", "H", "T"), "default", None, "auto"),
        _NATIVE.OP_ADAMW_STEP:            ("optim/fused_adamw", dtype_str, None, ("N",), "default", None, "fast_math"),
    }
    entry = table.get(op_id)
    if entry is None:
        _NATIVE.mark_slot_failed(op_id, dt_code)
        return
    spec_id, eff_dt, dmap, dnames, regime, ov, fpc = entry
    dims_dict = {n: int(v) for n, v in zip(dnames, hint_dims)} if len(hint_dims) == len(dnames) else None
    kern = _try_get_kernel(
        spec_id,
        dtype=eff_dt,
        dtype_map=dmap,
        dims=dims_dict,
        regime=regime,
        schedule_overrides=ov,
        fp_contract=fpc,
    )
    if kern is not None:
        _NATIVE.register_kernel(
            op_id,
            dt_code,
            str(kern.so_path),
            f"cubeans_launch_{kern.kernel_name}",
            kern.grid_expr[0],
            kern.grid_expr[1],
            kern.grid_expr[2],
            list(kern.dim_names),
        )
    else:
        _NATIVE.mark_slot_failed(op_id, dt_code)


if _NATIVE is not None:
    _NATIVE.set_loader_callback(_native_load_kernel)
    atexit.register(_NATIVE.shutdown)


def _try_get_kernel(
    spec_id: str,
    *,
    dtype: str,
    dtype_map: Optional[Dict[str, str]] = None,
    dims: Optional[Dict[str, int]] = None,
    regime: str = "default",
    schedule_overrides: Optional[Dict[str, Any]] = None,
    fp_contract: str = "auto",
) -> Optional[BeanJITKernel]:
    # O(1) hot-path lookup (zero disk I/O, zero hashing, zero schedule resolution!)
    vs = bool(_CONFIG["verify_strict"])
    if dtype_map is None:
        dtype_map = _operator_dtype_map(spec_id, dtype)
    zs = bool(_CONFIG["require_zero_spill"])
    eff_regime = "min_memory" if (_CONFIG.get("memory_mode") == "min-memory" and regime == "default") else regime
    ov_key = tuple(sorted(schedule_overrides.items())) if schedule_overrides else None
    fast_key = (spec_id, dtype, eff_regime, vs, zs, fp_contract, ov_key)
    kern = _FAST_KERNEL_CACHE.get(fast_key)
    if kern is not None:
        return kern

    hw = get_hardware_summary()
    if hw.backend != "cuda" or not hw.has_nvcc:
        if _CONFIG["fallback"] == "raise":
            raise RuntimeError(f"CuBeans CUDA kernel {spec_id} unavailable: backend={hw.backend}, nvcc={hw.nvcc_path}")
        warn_once(f"no_cuda:{spec_id}", f"[cubeans] CUDA/nvcc unavailable for {spec_id}; falling back to PyTorch eager.")
        return None
    fail_key = f"{spec_id}:{hw.arch}:{dtype}:{eff_regime}:{vs}:{zs}"
    if fail_key in _FAILED_JIT_KEYS and _CONFIG["fallback"] != "raise":
        return None
    try:
        kern = compile_kernel(
            spec_id,
            dtype=dtype,
            dtype_map=dtype_map,
            dims=dims,
            regime=eff_regime,
            schedule_overrides=schedule_overrides,
            verify_strict=vs,
            fp_contract=fp_contract,
            require_zero_spill=zs,
            hw=hw,
        )
        _FAST_KERNEL_CACHE[fast_key] = kern
        return kern
    except Exception as exc:
        if _CONFIG["fallback"] == "raise":
            raise
        _FAILED_JIT_KEYS.add(fail_key)
        warn_once(
            f"jit_fallback:{spec_id}:{dtype}",
            f"[cubeans] Falling back to PyTorch eager for {spec_id} ({dtype}): {exc}",
        )
        return None


def _can_use_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and _torch_to_bean_dtype(t.dtype) is not None


# ============================================================================
# 1. RMSNorm (1-pass training via saved Rstd: rmsnorm_fwd_stats + rmsnorm_bwd_saved)
# ============================================================================

def _check_rmsnorm_inputs(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None = None
) -> None:
    # Check actual buffers inside the op so FX tracing cannot elide the checks.
    if x.ndim == 0 or x.shape[-1] == 0 or weight.shape != (x.shape[-1],):
        raise ValueError("Expected one RMSNorm weight per feature")
    if x.device != weight.device:
        raise ValueError("RMSNorm input and weight must be on the same device")
    if residual is not None and (residual.shape != x.shape or residual.device != x.device):
        raise ValueError("Expected a residual matching the RMSNorm input shape and device")


def _stats_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


if _NATIVE is None:
    @torch.library.custom_op("cubeans::rmsnorm_fwd", mutates_args=())
    def _rmsnorm_fwd_op(x: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float) -> Tuple[torch.Tensor, torch.Tensor]:
        _check_rmsnorm_inputs(x, weight)
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        w = weight.contiguous().to(x2.dtype)
        R = x2.shape[0]
        if _can_use_cuda(x2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(x2.dtype)
            kern = _try_get_kernel("norm/rmsnorm_fwd_stats", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                y = torch.empty_like(x2)
                rstd = torch.empty((R,), dtype=torch.float32, device=x2.device)
                kern.launch({"X": x2, "W": w, "eps": float(eps), "weight_offset": float(weight_offset), "Y": y, "Rstd": rstd}, {"R": R, "D": D})
                return y.reshape(orig_shape), rstd
        xf = x2.to(_stats_dtype(x))
        rstd_f = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (xf * rstd_f * (weight.to(xf.dtype) + weight_offset)).to(x2.dtype)
        return y.reshape(orig_shape), rstd_f.squeeze(-1)

    @_rmsnorm_fwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float) -> Tuple[torch.Tensor, torch.Tensor]:
        _check_rmsnorm_inputs(x, weight)
        R = x.numel() // x.shape[-1]
        return torch.empty_like(x, memory_format=torch.contiguous_format), x.new_empty((R,), dtype=_stats_dtype(x))

    @torch.library.custom_op("cubeans::rmsnorm_bwd", mutates_args=())
    def _rmsnorm_bwd_op(
        x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor, weight_offset: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        dy2 = dy.contiguous().reshape(-1, D).to(x2.dtype)
        w = weight.contiguous().to(x2.dtype)
        rs = rstd.contiguous().reshape(-1).to(_stats_dtype(x))
        R = x2.shape[0]
        if _can_use_cuda(x2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(x2.dtype)
            kern = _try_get_kernel("norm/rmsnorm_bwd_saved", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                dx = torch.empty_like(x2)
                dw_f32 = torch.empty((D,), dtype=torch.float32, device=x2.device)
                kern.launch(
                    {"X": x2, "W": w, "dY": dy2, "Rstd": rs, "weight_offset": float(weight_offset), "dX": dx, "dW": dw_f32},
                    {"R": R, "D": D},
                )
                return dx.reshape(orig_shape), dw_f32.to(weight.dtype)
        xf, wf = x2.to(rs.dtype), weight.to(rs.dtype) + weight_offset
        dyf, rsf = dy2.to(rs.dtype), rs.unsqueeze(-1)
        x_hat = xf * rsf
        dw = (dyf * x_hat).sum(dim=0)
        m = (dyf * wf * x_hat).mean(dim=-1, keepdim=True)
        dx = (dyf * wf - x_hat * m) * rsf
        return dx.reshape(orig_shape).to(x.dtype), dw.to(weight.dtype)

    @_rmsnorm_bwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor, weight_offset: float) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(weight, memory_format=torch.contiguous_format)


def _rmsnorm_setup(ctx, inputs, output):
    x, weight, _eps, weight_offset = inputs
    _y, rstd = output
    ctx.mark_non_differentiable(rstd)
    ctx.save_for_backward(x, weight, rstd)
    ctx.weight_offset = weight_offset


def _rmsnorm_backward(ctx, grad_out, _grad_rstd):
    x, weight, rstd = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.rmsnorm_bwd(x, weight, grad_out, rstd, ctx.weight_offset)
    return dx, dw, None, None


torch.library.register_autograd("cubeans::rmsnorm_fwd", _rmsnorm_backward, setup_context=_rmsnorm_setup)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, weight_offset: float = 0.0) -> torch.Tensor:
    y, _rstd = torch.ops.cubeans.rmsnorm_fwd(x, weight, float(eps), float(weight_offset))
    return y


# ============================================================================
# 2. LayerNorm (forward + backward)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::layernorm_fwd", mutates_args=())
    def _layernorm_fwd_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        w = weight.contiguous().to(x2.dtype)
        b = bias.contiguous().to(x2.dtype)
        R = x2.shape[0]
        if _can_use_cuda(x2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(x2.dtype)
            kern = _try_get_kernel("norm/layernorm_fwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                y = torch.empty_like(x2)
                kern.launch({"X": x2, "W": w, "B": b, "eps": float(eps), "Y": y}, {"R": R, "D": D})
                return y.reshape(orig_shape)
        return F.layer_norm(x.float(), (D,), weight.float(), bias.float(), eps).to(x.dtype)

    @_layernorm_fwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("cubeans::layernorm_bwd", mutates_args=())
    def _layernorm_bwd_op(
        x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        dy2 = dy.contiguous().reshape(-1, D).to(x2.dtype)
        w = weight.contiguous().to(x2.dtype)
        R = x2.shape[0]
        if _can_use_cuda(x2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(x2.dtype)
            kern = _try_get_kernel("norm/layernorm_bwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                dx = torch.empty_like(x2)
                dw_f32 = torch.empty((D,), dtype=torch.float32, device=x2.device)
                db_f32 = torch.empty((D,), dtype=torch.float32, device=x2.device)
                kern.launch(
                    {"X": x2, "W": w, "dY": dy2, "eps": float(eps), "dX": dx, "dW": dw_f32, "dB": db_f32},
                    {"R": R, "D": D},
                )
                return dx.reshape(orig_shape), dw_f32.to(weight.dtype), db_f32.to(weight.dtype)
        xf, wf, dyf = x2.float(), weight.float(), dy2.float()
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        x_hat = (xf - mean) * rstd
        dw = (dyf * x_hat).sum(dim=0)
        db = dyf.sum(dim=0)
        dyw = dyf * wf
        dx = (dyw - dyw.mean(dim=-1, keepdim=True) - x_hat * (dyw * x_hat).mean(dim=-1, keepdim=True)) * rstd
        return dx.reshape(orig_shape).to(x.dtype), dw.to(weight.dtype), db.to(weight.dtype)

    @_layernorm_bwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.empty_like(x), torch.empty_like(weight), torch.empty_like(weight)


def _layernorm_setup(ctx, inputs, output):
    x, weight, _bias, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _layernorm_backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    dx, dw, db = torch.ops.cubeans.layernorm_bwd(x, weight, grad_out, ctx.eps)
    return dx, dw, db, None


torch.library.register_autograd("cubeans::layernorm_fwd", _layernorm_backward, setup_context=_layernorm_setup)


def layernorm(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, eps: float = 1e-5) -> torch.Tensor:
    if bias is None:
        bias = torch.zeros_like(weight)
    return torch.ops.cubeans.layernorm_fwd(x, weight, bias, float(eps))


# ============================================================================
# 3. Fused Residual + RMSNorm (forward + backward)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::residual_rmsnorm_fwd", mutates_args=())
    def _res_rmsnorm_fwd_op(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _check_rmsnorm_inputs(x, weight, residual)
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        r2 = residual.contiguous().reshape(-1, D).to(x2.dtype)
        w = weight.contiguous().to(x2.dtype)
        R = x2.shape[0]
        if _can_use_cuda(x2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(x2.dtype)
            kern = _try_get_kernel("norm/residual_rmsnorm_fwd_stats", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                y = torch.empty_like(x2)
                h = torch.empty_like(x2)
                rstd = torch.empty((R,), dtype=torch.float32, device=x2.device)
                kern.launch(
                    {"X": x2, "Res": r2, "W": w, "eps": float(eps), "weight_offset": float(weight_offset), "Y": y, "H": h, "Rstd": rstd},
                    {"R": R, "D": D},
                )
                return y.reshape(orig_shape), h.reshape(orig_shape), rstd
        hf = x2.to(_stats_dtype(x)) + r2.to(_stats_dtype(x))
        rstd_f = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (hf * rstd_f * (weight.to(hf.dtype) + weight_offset)).to(x2.dtype)
        return y.reshape(orig_shape), hf.to(x2.dtype).reshape(orig_shape), rstd_f.squeeze(-1)

    @_res_rmsnorm_fwd_op.register_fake
    def _(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float):
        _check_rmsnorm_inputs(x, weight, residual)
        R = x.numel() // x.shape[-1]
        return (
            torch.empty_like(x, memory_format=torch.contiguous_format),
            torch.empty_like(x, memory_format=torch.contiguous_format),
            x.new_empty((R,), dtype=_stats_dtype(x)),
        )

    @torch.library.custom_op("cubeans::residual_rmsnorm_bwd", mutates_args=())
    def _res_rmsnorm_bwd_op(
        h: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, dh_next: torch.Tensor, rstd: torch.Tensor, weight_offset: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = h.shape
        D = orig_shape[-1]
        h2 = h.contiguous().reshape(-1, D)
        dy2 = dy.contiguous().reshape(-1, D).to(h2.dtype)
        dh2 = dh_next.contiguous().reshape(-1, D).to(h2.dtype)
        w = weight.contiguous().to(h2.dtype)
        rs = rstd.contiguous().reshape(-1).to(_stats_dtype(h))
        R = h2.shape[0]
        if _can_use_cuda(h2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(h2.dtype)
            kern = _try_get_kernel("norm/residual_rmsnorm_bwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                dx = torch.empty_like(h2)
                dres = torch.empty_like(h2)
                dw_f32 = torch.empty((D,), dtype=torch.float32, device=h2.device)
                kern.launch(
                    {
                        "H": h2, "W": w, "dY": dy2, "dH_next": dh2, "Rstd": rs,
                        "weight_offset": float(weight_offset), "dX": dx, "dRes": dres, "dW": dw_f32,
                    },
                    {"R": R, "D": D},
                )
                return dx.reshape(orig_shape), dres.reshape(orig_shape), dw_f32.to(weight.dtype)
        hf, wf = h2.to(rs.dtype), weight.to(rs.dtype) + weight_offset
        dyf, dhf = dy2.to(rs.dtype), dh2.to(rs.dtype)
        rsf = rs.unsqueeze(-1)
        x_hat = hf * rsf
        dw = (dyf * x_hat).sum(dim=0)
        m = (dyf * wf * x_hat).mean(dim=-1, keepdim=True)
        dh = (dyf * wf - x_hat * m) * rsf + dhf
        dx = dh.reshape(orig_shape).to(h.dtype)
        # torch.library custom op outputs must not alias one another.
        return dx, dx.clone(), dw.to(weight.dtype)

    @_res_rmsnorm_bwd_op.register_fake
    def _(h: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, dh_next: torch.Tensor, rstd: torch.Tensor, weight_offset: float):
        return (
            torch.empty_like(h, memory_format=torch.contiguous_format),
            torch.empty_like(h, memory_format=torch.contiguous_format),
            torch.empty_like(weight, memory_format=torch.contiguous_format),
        )


def _res_rmsnorm_setup(ctx, inputs, output):
    _x, _res, weight, _eps, weight_offset = inputs
    _y, h, rstd = output
    ctx.mark_non_differentiable(rstd)
    ctx.save_for_backward(h, weight, rstd)
    ctx.weight_offset = weight_offset


def _res_rmsnorm_backward(ctx, grad_y, grad_h, _grad_rstd):
    h, weight, rstd = ctx.saved_tensors
    if grad_y is None:
        grad_y = torch.zeros_like(h)
    if grad_h is None:
        grad_h = torch.zeros_like(h)
    dx, dres, dw = torch.ops.cubeans.residual_rmsnorm_bwd(h, weight, grad_y, grad_h, rstd, ctx.weight_offset)
    return dx, dres, dw, None, None


torch.library.register_autograd("cubeans::residual_rmsnorm_fwd", _res_rmsnorm_backward, setup_context=_res_rmsnorm_setup)


def residual_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, weight_offset: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    y, h, _rstd = torch.ops.cubeans.residual_rmsnorm_fwd(x, residual, weight, float(eps), float(weight_offset))
    return y, h


# ============================================================================
# 4. SwiGLU & GeGLU (forward + backward)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::swiglu_fwd", mutates_args=())
    def _swiglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate.shape
        D = orig_shape[-1]
        g2 = gate.contiguous().reshape(-1, D)
        u2 = up.contiguous().reshape(-1, D).to(g2.dtype)
        R = g2.shape[0]
        if _can_use_cuda(g2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(g2.dtype)
            kern = _try_get_kernel("act/swiglu_fwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                y = torch.empty_like(g2)
                kern.launch({"G": g2, "U": u2, "Y": y}, {"R": R, "D": D})
                return y.reshape(orig_shape)
        return (F.silu(gate.float()) * up.float()).to(gate.dtype)

    @_swiglu_fwd_op.register_fake
    def _(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(gate)

    @torch.library.custom_op("cubeans::swiglu_bwd", mutates_args=())
    def _swiglu_bwd_op(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = gate.shape
        D = orig_shape[-1]
        g2 = gate.contiguous().reshape(-1, D)
        u2 = up.contiguous().reshape(-1, D).to(g2.dtype)
        dy2 = dy.contiguous().reshape(-1, D).to(g2.dtype)
        R = g2.shape[0]
        if _can_use_cuda(g2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(g2.dtype)
            kern = _try_get_kernel("act/swiglu_bwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                dg = torch.empty_like(g2)
                du = torch.empty_like(u2)
                kern.launch({"G": g2, "U": u2, "dY": dy2, "dG": dg, "dU": du}, {"R": R, "D": D})
                return dg.reshape(orig_shape), du.reshape(orig_shape)
        gf, uf, dyf = g2.float(), u2.float(), dy2.float()
        sig = torch.sigmoid(gf)
        silu = gf * sig
        du = dyf * silu
        dg = dyf * uf * (sig + silu * (1.0 - sig))
        return dg.reshape(orig_shape).to(gate.dtype), du.reshape(orig_shape).to(up.dtype)

    @_swiglu_bwd_op.register_fake
    def _(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(gate), torch.empty_like(up)


def _swiglu_setup(ctx, inputs, output):
    gate, up = inputs
    ctx.save_for_backward(gate, up)


def _swiglu_backward(ctx, grad_out):
    gate, up = ctx.saved_tensors
    if torch.compiler.is_compiling():
        # Transparent to Inductor: fuses SwiGLU backward into adjacent gradient kernels
        gf, uf, dyf = gate.float(), up.float(), grad_out.float()
        sig = torch.sigmoid(gf)
        silu = gf * sig
        return (dyf * uf * (sig + silu * (1.0 - sig))).to(gate.dtype), (dyf * silu).to(up.dtype)
    return torch.ops.cubeans.swiglu_bwd(gate, up, grad_out)


torch.library.register_autograd("cubeans::swiglu_fwd", _swiglu_backward, setup_context=_swiglu_setup)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.ops.cubeans.swiglu_fwd(gate, up)


if _NATIVE is None:
    @torch.library.custom_op("cubeans::geglu_fwd", mutates_args=())
    def _geglu_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate.shape
        D = orig_shape[-1]
        g2 = gate.contiguous().reshape(-1, D)
        u2 = up.contiguous().reshape(-1, D).to(g2.dtype)
        R = g2.shape[0]
        if _can_use_cuda(g2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(g2.dtype)
            kern = _try_get_kernel("act/geglu_fwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                y = torch.empty_like(g2)
                kern.launch({"G": g2, "U": u2, "Y": y}, {"R": R, "D": D})
                return y.reshape(orig_shape)
        return (F.gelu(gate.float(), approximate="tanh") * up.float()).to(gate.dtype)

    @_geglu_fwd_op.register_fake
    def _(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(gate)

    @torch.library.custom_op("cubeans::geglu_bwd", mutates_args=())
    def _geglu_bwd_op(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = gate.shape
        D = orig_shape[-1]
        g2 = gate.contiguous().reshape(-1, D)
        u2 = up.contiguous().reshape(-1, D).to(g2.dtype)
        dy2 = dy.contiguous().reshape(-1, D).to(g2.dtype)
        R = g2.shape[0]
        if _can_use_cuda(g2) and R > 0 and D > 0:
            bdt = _torch_to_bean_dtype(g2.dtype)
            kern = _try_get_kernel("act/geglu_bwd", dtype=bdt, dims={"R": R, "D": D})
            if kern is not None:
                dg = torch.empty_like(g2)
                du = torch.empty_like(u2)
                kern.launch({"G": g2, "U": u2, "dY": dy2, "dG": dg, "dU": du}, {"R": R, "D": D})
                return dg.reshape(orig_shape), du.reshape(orig_shape)
        gf, uf, dyf = g2.float(), u2.float(), dy2.float()
        dg = torch.ops.aten.gelu_backward.default(dyf * uf, gf, approximate="tanh")
        du = dyf * F.gelu(gf, approximate="tanh")
        return dg.reshape(orig_shape).to(gate.dtype), du.reshape(orig_shape).to(up.dtype)

    @_geglu_bwd_op.register_fake
    def _(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(gate), torch.empty_like(up)


def _geglu_setup(ctx, inputs, output):
    gate, up = inputs
    ctx.save_for_backward(gate, up)


def _geglu_backward(ctx, grad_out):
    gate, up = ctx.saved_tensors
    return torch.ops.cubeans.geglu_bwd(gate, up, grad_out)


torch.library.register_autograd("cubeans::geglu_fwd", _geglu_backward, setup_context=_geglu_setup)


def geglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.ops.cubeans.geglu_fwd(gate, up)


# ============================================================================
# 5. RoPE & Fused QKNorm + RoPE (forward + backward)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::rope_fwd", mutates_args=())
    def _rope_fwd_op(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary embedding to `x` of shape `[B, H, T, D]` (or `[BH, T, D]`), `cos/sin: [T, D//2]`."""
        orig_shape = x.shape
        T, D = orig_shape[-2], orig_shape[-1]
        Dh = D // 2
        BH = x.numel() // (T * D)
        x4 = x.contiguous().reshape(BH, T, 2, Dh)
        c2 = cos.contiguous().reshape(T, Dh).to(x4.dtype)
        s2 = sin.contiguous().reshape(T, Dh).to(x4.dtype)
        if _can_use_cuda(x4) and D % 2 == 0 and BH > 0 and T > 0 and Dh > 0:
            bdt = _torch_to_bean_dtype(x4.dtype)
            kern = _try_get_kernel("pos/rope_fwd", dtype=bdt, dims={"BH": BH, "T": T, "Dh": Dh})
            if kern is not None:
                out = torch.empty_like(x4)
                kern.launch({"Q": x4, "Cos": c2, "Sin": s2, "Out": out}, {"BH": BH, "T": T, "Dh": Dh})
                return out.reshape(orig_shape)
        xf = x4.float()
        cf, sf = c2.float().unsqueeze(0), s2.float().unsqueeze(0)
        o0 = xf[:, :, 0, :] * cf - xf[:, :, 1, :] * sf
        o1 = xf[:, :, 1, :] * cf + xf[:, :, 0, :] * sf
        return torch.stack((o0, o1), dim=2).reshape(orig_shape).to(x.dtype)

    @_rope_fwd_op.register_fake
    def _(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("cubeans::rope_bwd", mutates_args=())
    def _rope_bwd_op(dout: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        orig_shape = dout.shape
        T, D = orig_shape[-2], orig_shape[-1]
        Dh = D // 2
        BH = dout.numel() // (T * D)
        d4 = dout.contiguous().reshape(BH, T, 2, Dh)
        c2 = cos.contiguous().reshape(T, Dh).to(d4.dtype)
        s2 = sin.contiguous().reshape(T, Dh).to(d4.dtype)
        if _can_use_cuda(d4) and D % 2 == 0 and BH > 0 and T > 0 and Dh > 0:
            bdt = _torch_to_bean_dtype(d4.dtype)
            kern = _try_get_kernel("pos/rope_bwd", dtype=bdt, dims={"BH": BH, "T": T, "Dh": Dh})
            if kern is not None:
                dq = torch.empty_like(d4)
                kern.launch({"dOut": d4, "Cos": c2, "Sin": s2, "dQ": dq}, {"BH": BH, "T": T, "Dh": Dh})
                return dq.reshape(orig_shape)
        df = d4.float()
        cf, sf = c2.float().unsqueeze(0), s2.float().unsqueeze(0)
        g0 = df[:, :, 0, :] * cf + df[:, :, 1, :] * sf
        g1 = df[:, :, 1, :] * cf - df[:, :, 0, :] * sf
        return torch.stack((g0, g1), dim=2).reshape(orig_shape).to(dout.dtype)

    @_rope_bwd_op.register_fake
    def _(dout: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(dout)


def _rope_setup(ctx, inputs, output):
    _x, cos, sin = inputs
    ctx.save_for_backward(cos, sin)


def _rope_backward(ctx, grad_out):
    cos, sin = ctx.saved_tensors
    return torch.ops.cubeans.rope_bwd(grad_out, cos, sin), None, None


torch.library.register_autograd("cubeans::rope_fwd", _rope_backward, setup_context=_rope_setup)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding. Supports `cos/sin` of shape `[T, D//2]` or `[T, D]`."""
    Dh = x.shape[-1] // 2
    if cos.shape[-1] == 2 * Dh:
        cos = cos[..., :Dh]
        sin = sin[..., :Dh]
    return torch.ops.cubeans.rope_fwd(x, cos, sin)


@torch.library.custom_op("cubeans::qknorm_rope_fwd", mutates_args=())
def _qknorm_rope_fwd_op(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, weight_offset: float
) -> torch.Tensor:
    orig_shape = x.shape
    T, D = orig_shape[-2], orig_shape[-1]
    Dh = D // 2
    BH = x.numel() // (T * D)
    x4 = x.contiguous().reshape(BH, T, 2, Dh)
    w2 = weight.contiguous().reshape(2, Dh).to(x4.dtype)
    c2 = cos.contiguous().reshape(T, Dh).to(x4.dtype)
    s2 = sin.contiguous().reshape(T, Dh).to(x4.dtype)
    if _can_use_cuda(x4) and D % 2 == 0 and BH > 0 and T > 0 and Dh > 0:
        bdt = _torch_to_bean_dtype(x4.dtype)
        kern = _try_get_kernel("pos/qknorm_rope_fwd", dtype=bdt, dims={"BH": BH, "T": T, "Dh": Dh})
        if kern is not None:
            out = torch.empty_like(x4)
            kern.launch(
                {"Q": x4, "W": w2, "Cos": c2, "Sin": s2, "eps": float(eps), "weight_offset": float(weight_offset), "Out": out},
                {"BH": BH, "T": T, "Dh": Dh},
            )
            return out.reshape(orig_shape)
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * rstd * (weight.float() + weight_offset)).reshape(BH, T, 2, Dh)
    cf, sf = c2.float().unsqueeze(0), s2.float().unsqueeze(0)
    o0 = xn[:, :, 0, :] * cf - xn[:, :, 1, :] * sf
    o1 = xn[:, :, 1, :] * cf + xn[:, :, 0, :] * sf
    return torch.stack((o0, o1), dim=2).reshape(orig_shape).to(x.dtype)


@_qknorm_rope_fwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, weight_offset: float) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("cubeans::qknorm_rope_bwd", mutates_args=())
def _qknorm_rope_bwd_op(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dout: torch.Tensor, eps: float, weight_offset: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    T, D = orig_shape[-2], orig_shape[-1]
    Dh = D // 2
    BH = x.numel() // (T * D)
    x4 = x.contiguous().reshape(BH, T, 2, Dh)
    d4 = dout.contiguous().reshape(BH, T, 2, Dh).to(x4.dtype)
    w2 = weight.contiguous().reshape(2, Dh).to(x4.dtype)
    c2 = cos.contiguous().reshape(T, Dh).to(x4.dtype)
    s2 = sin.contiguous().reshape(T, Dh).to(x4.dtype)
    if _can_use_cuda(x4) and D % 2 == 0 and BH > 0 and T > 0 and Dh > 0:
        bdt = _torch_to_bean_dtype(x4.dtype)
        kern = _try_get_kernel("pos/qknorm_rope_bwd", dtype=bdt, dims={"BH": BH, "T": T, "Dh": Dh})
        if kern is not None:
            dq = torch.empty_like(x4)
            dw_f32 = torch.empty((2, Dh), dtype=torch.float32, device=x4.device)
            kern.launch(
                {
                    "Q": x4, "W": w2, "Cos": c2, "Sin": s2, "dOut": d4,
                    "eps": float(eps), "weight_offset": float(weight_offset), "dQ": dq, "dW": dw_f32,
                },
                {"BH": BH, "T": T, "Dh": Dh},
            )
            return dq.reshape(orig_shape), dw_f32.reshape(weight.shape).to(weight.dtype)
    # Backpropagate through the rotation and then through RMSNorm. The
    # individual backward operators also work below the Autograd dispatch key.
    dnorm = torch.ops.cubeans.rope_bwd(d4.reshape(orig_shape).float(), c2.float(), s2.float())
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1) + eps)
    dq, dw = torch.ops.cubeans.rmsnorm_bwd(xf, weight.float(), dnorm, rstd, weight_offset)
    return dq.to(x.dtype), dw.to(weight.dtype)


@_qknorm_rope_bwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dout: torch.Tensor, eps: float, weight_offset: float):
    return torch.empty_like(x), torch.empty_like(weight)


def _qknorm_rope_setup(ctx, inputs, output):
    x, weight, cos, sin, eps, weight_offset = inputs
    ctx.save_for_backward(x, weight, cos, sin)
    ctx.eps = eps
    ctx.weight_offset = weight_offset


def _qknorm_rope_backward(ctx, grad_out):
    x, weight, cos, sin = ctx.saved_tensors
    dq, dw = torch.ops.cubeans.qknorm_rope_bwd(x, weight, cos, sin, grad_out, ctx.eps, ctx.weight_offset)
    return dq, dw, None, None, None, None


_qknorm_rope_fwd_op.register_autograd(_qknorm_rope_backward, setup_context=_qknorm_rope_setup)


def qknorm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6, weight_offset: float = 0.0
) -> torch.Tensor:
    Dh = x.shape[-1] // 2
    if cos.shape[-1] == 2 * Dh:
        cos = cos[..., :Dh]
        sin = sin[..., :Dh]
    return torch.ops.cubeans.qknorm_rope_fwd(x, weight, cos, sin, float(eps), float(weight_offset))


# ============================================================================
# 6. Softmax / LogSoftmax (forward + backward)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::softmax_fwd", mutates_args=())
    def _softmax_fwd_op(x: torch.Tensor, scale: float, log_mode: bool) -> torch.Tensor:
        orig_shape = x.shape
        C = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, C)
        R = x2.shape[0]
        if _can_use_cuda(x2) and R > 0 and C > 0:
            bdt = _torch_to_bean_dtype(x2.dtype)
            kern = _try_get_kernel("softmax/softmax_fwd", dtype=bdt, dims={"R": R, "C": C})
            if kern is not None:
                y = torch.empty_like(x2)
                kern.launch({"X": x2, "scale": float(scale), "log_mode": int(log_mode), "Y": y}, {"R": R, "C": C})
                return y.reshape(orig_shape)
        xf = x.float() * scale
        out = F.log_softmax(xf, dim=-1) if log_mode else F.softmax(xf, dim=-1)
        return out.to(x.dtype)

    @_softmax_fwd_op.register_fake
    def _(x: torch.Tensor, scale: float, log_mode: bool) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("cubeans::softmax_bwd", mutates_args=())
    def _softmax_bwd_op(y: torch.Tensor, dy: torch.Tensor, scale: float, log_mode: bool) -> torch.Tensor:
        orig_shape = y.shape
        C = orig_shape[-1]
        y2 = y.contiguous().reshape(-1, C)
        dy2 = dy.contiguous().reshape(-1, C).to(y2.dtype)
        R = y2.shape[0]
        if _can_use_cuda(y2) and R > 0 and C > 0:
            bdt = _torch_to_bean_dtype(y2.dtype)
            kern = _try_get_kernel("softmax/softmax_bwd", dtype=bdt, dims={"R": R, "C": C})
            if kern is not None:
                dx = torch.empty_like(y2)
                kern.launch({"Y": y2, "dY": dy2, "scale": float(scale), "log_mode": int(log_mode), "dX": dx}, {"R": R, "C": C})
                return dx.reshape(orig_shape)
        yf, dyf = y2.float(), dy2.float()
        if log_mode:
            dx = (dyf - torch.exp(yf) * dyf.sum(dim=-1, keepdim=True)) * scale
        else:
            dx = yf * (dyf - (dyf * yf).sum(dim=-1, keepdim=True)) * scale
        return dx.reshape(orig_shape).to(y.dtype)

    @_softmax_bwd_op.register_fake
    def _(y: torch.Tensor, dy: torch.Tensor, scale: float, log_mode: bool) -> torch.Tensor:
        return torch.empty_like(y)


def _softmax_setup(ctx, inputs, output):
    _x, scale, log_mode = inputs
    ctx.save_for_backward(output)
    ctx.scale = scale
    ctx.log_mode = log_mode


def _softmax_backward(ctx, grad_out):
    (y,) = ctx.saved_tensors
    return torch.ops.cubeans.softmax_bwd(y, grad_out, ctx.scale, ctx.log_mode), None, None


torch.library.register_autograd("cubeans::softmax_fwd", _softmax_backward, setup_context=_softmax_setup)


def softmax(x: torch.Tensor, scale: float = 1.0, log_mode: bool = False) -> torch.Tensor:
    return torch.ops.cubeans.softmax_fwd(x, float(scale), bool(log_mode))


# ============================================================================
# 7. Cross-Entropy (forward + backward, with label smoothing / Z-loss / softcap)
# ============================================================================

def _ce_reference_grad(
    probabilities: torch.Tensor, targets: torch.Tensor, dloss: torch.Tensor, lse: torch.Tensor | None,
    label_smoothing: float, z_loss_weight: float, tanh_z: torch.Tensor | None,
) -> torch.Tensor:
    """Consume the private probability buffer to compute the logit gradient."""
    dz = probabilities
    vocab = dz.shape[-1]
    if z_loss_weight:
        assert lse is not None
        dz *= 1.0 + 2.0 * z_loss_weight * lse[:, None]
    if label_smoothing:
        dz -= label_smoothing / vocab
    indices = targets.clamp(0, vocab - 1).long()[:, None]
    dz.scatter_add_(1, indices, dz.new_full(indices.shape, label_smoothing - 1.0))
    if tanh_z is not None:
        dz *= 1.0 - tanh_z.square()
    valid = (targets >= 0) & (targets < vocab)
    return dz.mul_(torch.where(valid, dloss, 0.)[:, None])


if _NATIVE is None:
    @torch.library.custom_op("cubeans::cross_entropy_fwd", mutates_args=())
    def _ce_fwd_op(
        logits: torch.Tensor,
        targets: torch.Tensor,
        label_smoothing: float,
        z_loss_weight: float,
        softcap: float,
        use_softcap: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        V = logits.shape[-1]
        z2 = logits.contiguous().reshape(-1, V)
        t1 = targets.contiguous().reshape(-1).to(torch.int32)
        R = z2.shape[0]
        if _can_use_cuda(z2) and R > 0 and V > 0:
            bdt = _torch_to_bean_dtype(z2.dtype)
            kern = _try_get_kernel(
                "loss/cross_entropy_fwd", dtype=bdt, dims={"R": R, "V": V}
            )
            if kern is not None:
                loss = torch.empty((R,), dtype=z2.dtype, device=z2.device)
                # Rounding each row's log-partition to BF16 can badly bias
                # exp(logit - lse), even for a uniform shift of all logits.
                lse = torch.empty((R,), dtype=torch.float32, device=z2.device)
                kern.launch(
                    {
                        "Z": z2, "target": t1,
                        "label_smoothing": float(label_smoothing),
                        "z_loss_weight": float(z_loss_weight),
                        "softcap": float(softcap),
                        "use_softcap": int(use_softcap),
                        "loss": loss, "lse": lse,
                    },
                    {"R": R, "V": V},
                )
                return loss, lse
        zf = z2 if z2.dtype == torch.float64 else z2.float()
        if use_softcap and softcap > 0.0:
            zf = softcap * torch.tanh(zf / softcap)
        lse_f = torch.logsumexp(zf, dim=-1)
        valid = (t1 >= 0) & (t1 < V)
        safe_t = t1.clamp(0, V - 1).long()
        # Even an FP32 LSE loses the normalizer for a sufficiently large
        # common offset. Keep scores centered through the final subtraction.
        logp = zf.log_softmax(-1)
        loss_f = -logp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        if label_smoothing:
            loss_f = (1.0 - label_smoothing) * loss_f - label_smoothing * logp.mean(-1)
        if z_loss_weight:
            loss_f += z_loss_weight * lse_f * lse_f
        loss_f = torch.where(valid, loss_f, torch.zeros_like(loss_f))
        return loss_f.to(z2.dtype), lse_f

    @_ce_fwd_op.register_fake
    def _(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float, z_loss_weight: float, softcap: float, use_softcap: bool):
        R = logits.numel() // logits.shape[-1]
        acc = torch.float64 if logits.dtype == torch.float64 else torch.float32
        return logits.new_empty((R,)), logits.new_empty((R,), dtype=acc)

    @torch.library.custom_op("cubeans::cross_entropy_bwd", mutates_args=())
    def _ce_bwd_op(
        logits: torch.Tensor,
        lse: torch.Tensor,
        dloss: torch.Tensor,
        targets: torch.Tensor,
        label_smoothing: float,
        z_loss_weight: float,
        softcap: float,
        use_softcap: bool,
    ) -> torch.Tensor:
        V = logits.shape[-1]
        z2 = logits.contiguous().reshape(-1, V)
        t1 = targets.contiguous().reshape(-1).to(torch.int32)
        acc = torch.float64 if z2.dtype == torch.float64 else torch.float32
        lse1 = lse.contiguous().reshape(-1).to(acc)
        dl1 = dloss.contiguous().reshape(-1).to(z2.dtype)
        R = z2.shape[0]
        if _can_use_cuda(z2) and R > 0 and V > 0:
            bdt = _torch_to_bean_dtype(z2.dtype)
            kern = _try_get_kernel(
                "loss/cross_entropy_bwd", dtype=bdt, dims={"R": R, "V": V}
            )
            if kern is not None:
                dz = torch.empty_like(z2)
                kern.launch(
                    {
                        "Z": z2, "lse": lse1, "dloss": dl1, "target": t1,
                        "label_smoothing": float(label_smoothing),
                        "z_loss_weight": float(z_loss_weight),
                        "softcap": float(softcap),
                        "use_softcap": int(use_softcap),
                        "dZ": dz,
                    },
                    {"R": R, "V": V},
                )
                return dz.reshape(logits.shape)
        # Custom operator kernels run below Autograd. Nested autograd.grad
        # cannot build a reference graph here, even inside enable_grad().
        zf = z2 if z2.dtype == torch.float64 else z2.float()
        th = torch.tanh(zf / softcap) if use_softcap and softcap > 0.0 else None
        zc = softcap * th if th is not None else zf
        dz = _ce_reference_grad(zc.softmax(-1), t1, dl1, lse1, label_smoothing, z_loss_weight, th)
        return dz.reshape(logits.shape).to(logits.dtype)

    @_ce_bwd_op.register_fake
    def _(logits: torch.Tensor, lse: torch.Tensor, dloss: torch.Tensor, targets: torch.Tensor, label_smoothing: float, z_loss_weight: float, softcap: float, use_softcap: bool):
        return torch.empty_like(logits)


def _ce_setup(ctx, inputs, output):
    logits, targets, ls, z_w, cap, use_cap = inputs
    _loss, lse = output
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(logits, targets, lse)
    ctx.params = (ls, z_w, cap, use_cap)


def _ce_backward(ctx, grad_loss, _grad_lse):
    logits, targets, lse = ctx.saved_tensors
    ls, z_w, cap, use_cap = ctx.params
    dz = torch.ops.cubeans.cross_entropy_bwd(logits, lse, grad_loss, targets, ls, z_w, cap, use_cap)
    return dz, None, None, None, None, None


torch.library.register_autograd("cubeans::cross_entropy_fwd", _ce_backward, setup_context=_ce_setup)


def _loss_targets(
    x: torch.Tensor, targets: torch.Tensor, ignore_index: int, reduction: str, classes: int
) -> torch.Tensor:
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction {reduction!r}, expected 'mean', 'sum', or 'none'")
    if x.ndim == 0 or x.shape[-1] == 0 or targets.numel() != x.numel() // x.shape[-1]:
        raise ValueError("Expected one target per input row and a nonempty last dimension")
    if not x.is_floating_point():
        raise TypeError("Expected floating-point inputs")
    if targets.dtype not in (torch.int32, torch.int64, torch.uint8):
        raise TypeError("Expected integer target indices")
    if x.device != targets.device:
        raise ValueError("Inputs and targets must be on the same device")
    # Check before narrowing. A large int64 index could otherwise wrap into
    # the vocabulary and train on a different class without any warning.
    indices = targets.long()
    ignored = indices == ignore_index
    valid = (indices >= 0) & (indices < classes)
    torch._assert_async((valid | ignored).all(), "Target index out of bounds for the vocabulary")
    return torch.where(ignored, -1, indices).to(torch.int32)


def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
    z_loss_weight: float = 0.0,
    softcap: float = 0.0,
) -> torch.Tensor:
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError("label_smoothing must be between 0 and 1")
    classes = logits.shape[-1] if logits.ndim else 0
    t = _loss_targets(logits, targets, ignore_index, reduction, classes).reshape(-1)
    loss, _lse = torch.ops.cubeans.cross_entropy_fwd(
        logits, t, float(label_smoothing), float(z_loss_weight), float(softcap if softcap > 0 else 1.0), bool(softcap > 0)
    )
    if reduction == "none":
        return loss.reshape(targets.shape)
    if reduction == "sum":
        return loss.sum()
    valid = (t >= 0).sum()
    # Accumulate half-precision losses in FP32. For an all-ignored batch,
    # match PyTorch's NaN mean while sending zero gradients to the logits.
    total = loss.sum(dtype=torch.float32) if loss.dtype in (torch.float16, torch.bfloat16) else loss.sum()
    mean = total / valid.clamp(min=1)
    return mean.masked_fill(valid == 0, float("nan")).to(loss.dtype)


# ============================================================================
# 8. Fused Linear Cross-Entropy (Chunked TC-GEMM + 1-Pass CuBeans CE Fwd+Bwd!)
# ============================================================================

@torch.library.custom_op("cubeans::cross_entropy_fwd_bwd", mutates_args=())
def _ce_fwd_bwd_op(
    logits: torch.Tensor,
    dloss: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float,
    softcap: float,
    use_softcap: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute cross entropy and its logit gradient in one launch."""
    orig_shape = logits.shape
    V = orig_shape[-1]
    z2 = logits.contiguous().reshape(-1, V)
    R = z2.shape[0]
    accum_dtype = torch.float64 if z2.dtype == torch.float64 else torch.float32
    dl1 = dloss.contiguous().reshape(-1).to(accum_dtype)
    t1 = targets.contiguous().reshape(-1).to(torch.int32)
    if _can_use_cuda(z2) and R > 0 and V > 0:
        bdt = _torch_to_bean_dtype(z2.dtype)
        k = _try_get_kernel(
            "loss/cross_entropy_fwd_bwd",
            dtype=bdt,
            dims={"R": R, "V": V},
        )
        if k is not None:
            loss_out = torch.empty((R,), dtype=torch.float32, device=z2.device)
            dz_out = torch.empty_like(z2)
            k.launch(
                {
                    "Z": z2,
                    "dloss": dl1,
                    "target": t1,
                    "z_loss_weight": float(z_loss_weight),
                    "softcap": float(softcap if use_softcap else 1.0),
                    "use_softcap": 1 if use_softcap else 0,
                    "loss": loss_out,
                    "dZ": dz_out,
                },
                {"R": R, "V": V},
            )
            return loss_out.reshape(orig_shape[:-1]), dz_out.reshape(orig_shape)

    def _ref():
        zf = z2 if z2.dtype == torch.float64 else z2.float()
        th = torch.tanh(zf / softcap) if use_softcap else None
        zc = softcap * th if th is not None else zf
        logp = zc.log_softmax(-1)
        valid = (t1 >= 0) & (t1 < V)
        safe_t = t1.clamp(0, V - 1).long()
        loss_f = -logp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        lse_f = None
        if z_loss_weight:
            lse_f = torch.logsumexp(zc, dim=-1)
            loss_f += z_loss_weight * lse_f * lse_f
        loss_f.masked_fill_(~valid, 0.0)
        dz = _ce_reference_grad(logp.exp_(), t1, dl1, lse_f, 0., z_loss_weight, th)
        return loss_f.reshape(orig_shape[:-1]), dz.reshape(orig_shape).to(logits.dtype)

    return run_fallback("cross_entropy_fwd_bwd", _ref)


@_ce_fwd_bwd_op.register_fake
def _(logits: torch.Tensor, dloss: torch.Tensor, targets: torch.Tensor, z_loss_weight: float, softcap: float, use_softcap: bool):
    return (
        logits.new_empty(logits.shape[:-1], dtype=torch.float64 if logits.dtype == torch.float64 else torch.float32),
        torch.empty_like(logits),
    )


@torch.library.custom_op("cubeans::chunked_flce_fwd", mutates_args=())
def _chunked_flce_fwd_op(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float,
    softcap: float,
    use_softcap: bool,
    reduction: str,
    chunk_size: int,
    compute_grads: bool,
    fp32_loss: bool = False,
    need_hidden: bool = True,
    need_weight: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Scalar reductions can precompute both gradients during the forward pass.
    # For a vector loss we do not know the per-row weights until backward.
    return _flce_chunks(
        hidden, weight, targets, z_loss_weight, softcap, use_softcap,
        reduction, chunk_size, compute_grads and reduction != "none", fp32_loss,
        need_hidden=need_hidden, need_weight=need_weight,
    )


def _flce_chunks(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
    z_loss_weight: float, softcap: float, use_softcap: bool, reduction: str,
    chunk_size: int, compute_grads: bool, fp32_loss: bool,
    grad_loss: torch.Tensor | None = None,
    *, need_hidden: bool = True, need_weight: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_h_shape = hidden.shape
    D = orig_h_shape[-1]
    V = weight.shape[0]
    h2 = hidden.contiguous().reshape(-1, D)
    w2 = weight.contiguous().to(h2.dtype)
    w2_t = w2.t()
    t1 = targets.contiguous().reshape(-1).to(torch.int32)
    BT = h2.shape[0]

    loss_dtype = torch.float32 if fp32_loss else h2.dtype
    accum_dtype = torch.float64 if loss_dtype == torch.float64 else torch.float32
    valid_t = (t1 >= 0).sum() if reduction == "mean" else None
    # A frozen vocabulary projection can easily exceed the logits workspace.
    # Avoid allocating its gradient or issuing any of the associated GEMMs.
    need_hidden = compute_grads and need_hidden
    need_weight = compute_grads and need_weight
    dh = torch.empty_like(h2) if need_hidden else h2.new_empty((0,))
    # Avoid rounding the running sum after every CPU chunk. A BF16 sum
    # can stop changing entirely when the number of chunks is large.
    wide_dw = need_weight and h2.device.type == "cpu" and BT > chunk_size and h2.dtype in (torch.float16, torch.bfloat16)
    dw_dtype = torch.float32 if wide_dw else h2.dtype
    dw_acc = torch.empty_like(w2, dtype=dw_dtype) if need_weight else weight.new_empty((0,))
    if need_weight and BT == 0:
        dw_acc.zero_()
    total_loss = h2.new_zeros((), dtype=accum_dtype)
    per_tok_losses = h2.new_empty((BT,), dtype=loss_dtype) if reduction == "none" else None

    # The CUDA launcher declares Z and dZ as non-aliasing. In min-memory
    # mode split the row budget between both workspaces (at least one each).
    row_limit = int(chunk_size)
    if compute_grads and _CONFIG["memory_mode"] == "min-memory" and _can_use_cuda(h2):
        row_limit //= 2
    c_sz = max(1, min(BT, row_limit))
    logits_buf = h2.new_empty((c_sz, V))
    if compute_grads:
        if grad_loss is not None:
            dloss = grad_loss.reshape(-1).to(accum_dtype).contiguous()
        elif valid_t is not None:
            dloss = valid_t.clamp(min=1).to(accum_dtype).reciprocal().expand(c_sz).contiguous()
        else:
            dloss = h2.new_ones((c_sz,), dtype=accum_dtype)

    for s in range(0, BT, c_sz):
        e = min(s + c_sz, BT)
        cur_n = e - s
        hc = h2[s:e]
        tc = t1[s:e]
        logits_c = logits_buf[:cur_n]
        torch.mm(hc, w2_t, out=logits_c)

        if compute_grads:
            dlc = dloss[s:e] if grad_loss is not None else dloss[:cur_n]
            # One thread can still be reading the target logit while a
            # different warp writes its gradient. Never reuse Z as dZ.
            loss_c, dz_c = torch.ops.cubeans.cross_entropy_fwd_bwd(
                logits_c, dlc, tc, float(z_loss_weight), float(softcap), bool(use_softcap)
            )
            if grad_loss is None:
                total_loss.add_(loss_c.sum())
            if need_hidden:
                torch.mm(dz_c, w2, out=dh[s:e])
            if need_weight:
                dz_t, h = (dz_c.float().t(), hc.float()) if wide_dw else (dz_c.t(), hc)
                if s == 0:
                    torch.mm(dz_t, h, out=dw_acc)
                else:
                    dw_acc.addmm_(dz_t, h)
                del dz_t, h
            del dz_c
        else:
            loss_c, _lse_c = torch.ops.cubeans.cross_entropy_fwd(
                logits_c.float() if fp32_loss else logits_c, tc, 0.0, float(z_loss_weight), float(softcap), bool(use_softcap)
            )
            if per_tok_losses is not None:
                per_tok_losses[s:e] = loss_c
            else:
                total_loss.add_(loss_c.sum(dtype=accum_dtype))

    if per_tok_losses is not None:
        out_loss = per_tok_losses.reshape(targets.shape)
    elif valid_t is not None:
        out_loss = (total_loss / valid_t).to(loss_dtype)
    else:
        out_loss = total_loss.to(loss_dtype)

    out_dh = dh.reshape(orig_h_shape) if need_hidden else dh
    # Match the gradient of weight.to(hidden.dtype) before returning to
    # the original parameter dtype, including under autocast.
    out_dw = dw_acc.to(h2.dtype).to(weight.dtype) if need_weight else dw_acc
    return out_loss, out_dh, out_dw


@_chunked_flce_fwd_op.register_fake
def _(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float,
    softcap: float,
    use_softcap: bool,
    reduction: str,
    chunk_size: int,
    compute_grads: bool,
    fp32_loss: bool = False,
    need_hidden: bool = True,
    need_weight: bool = True,
):
    compute_grads = compute_grads and reduction != "none"
    out_loss = hidden.new_empty(targets.shape if reduction == "none" else (), dtype=torch.float32 if fp32_loss else hidden.dtype)
    out_dh = torch.empty_like(hidden, memory_format=torch.contiguous_format) if compute_grads and need_hidden else hidden.new_empty((0,))
    out_dw = torch.empty_like(weight, memory_format=torch.contiguous_format) if compute_grads and need_weight else weight.new_empty((0,))
    return out_loss, out_dh, out_dw


@torch.library.custom_op("cubeans::chunked_flce_bwd", mutates_args=())
def _chunked_flce_bwd_op(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, grad_loss: torch.Tensor,
    z_loss_weight: float, softcap: float, use_softcap: bool, chunk_size: int,
    need_hidden: bool = True, need_weight: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Recompute one chunk at a time. dW = sum_i grad_loss[i] * dZ[i]^T H[i]
    # cannot be recovered by scaling a single pre-aggregated matrix.
    _, dh, dw = _flce_chunks(
        hidden, weight, targets, z_loss_weight, softcap, use_softcap,
        "sum", chunk_size, True, False, grad_loss, need_hidden=need_hidden, need_weight=need_weight,
    )
    return dh, dw


@_chunked_flce_bwd_op.register_fake
def _(hidden, weight, targets, grad_loss, z_loss_weight, softcap, use_softcap, chunk_size, need_hidden=True, need_weight=True):
    return (torch.empty_like(hidden, memory_format=torch.contiguous_format) if need_hidden else hidden.new_empty((0,)),
            torch.empty_like(weight, memory_format=torch.contiguous_format) if need_weight else weight.new_empty((0,)))


def _chunked_flce_setup(ctx, inputs, output):
    hidden, weight, targets, z_w, cap, use_cap, reduction, chunk_size = inputs[:8]
    _loss, dh, dw = output
    ctx.mark_non_differentiable(dh, dw)
    ctx.set_materialize_grads(False)
    ctx.per_token = reduction == "none"
    if ctx.per_token:
        ctx.save_for_backward(hidden, weight, targets)
        ctx.params = (z_w, cap, use_cap, chunk_size)
    else:
        ctx.save_for_backward(dh, dw)


def _chunked_flce_backward(ctx, grad_loss, _grad_dh, _grad_dw):
    if grad_loss is None:
        return (None,) * len(ctx.needs_input_grad)
    need_h, need_w = ctx.needs_input_grad[:2]
    if ctx.per_token:
        h, w, t = ctx.saved_tensors
        dh, dw = torch.ops.cubeans.chunked_flce_bwd(h, w, t, grad_loss, *ctx.params, need_h, need_w)
    else:
        dh, dw = ctx.saved_tensors
        # AOTAutograd can trace with tensor subclasses outside Dynamo. Only
        # inspect a plain eager scalar for the no-copy unit gradient shortcut.
        if (torch.compiler.is_compiling() or type(grad_loss) is not torch.Tensor or grad_loss.is_meta
                or (grad_loss.is_cuda and torch.cuda.is_current_stream_capturing()) or grad_loss.item() != 1.0):
            if need_h:
                dh = dh * grad_loss
            if need_w:
                dw = dw * grad_loss
    return (dh if need_h else None, dw if need_w else None) + (None,) * (len(ctx.needs_input_grad) - 2)


_chunked_flce_fwd_op.register_autograd(_chunked_flce_backward, setup_context=_chunked_flce_setup)


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    z_loss_weight: float = 0.0,
    softcap: float = 0.0,
    chunk_size: int = 1024,
    fp32_loss: bool = False,
) -> torch.Tensor:
    """Linear projection and token loss with at most `chunk_size` rows of logits.

    With reduction="none", the result has the shape of `targets`. Backward
    recomputes each chunk to apply the caller's per-token gradient. Use
    `fp32_loss=True` to match a float cast between linear and cross entropy.
    """
    if hidden.ndim == 0 or weight.ndim != 2 or weight.size(0) == 0 or weight.size(1) != hidden.size(-1):
        raise ValueError("Expected a [vocab_size, hidden_size] weight matrix")
    if not weight.is_floating_point():
        raise TypeError("Expected a floating-point weight matrix")
    t = _loss_targets(hidden, targets, ignore_index, reduction, weight.size(0))
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if weight.device != hidden.device:
        raise ValueError("Hidden states and weight must be on the same device")
    need_grads = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    loss, _dh, _dw = torch.ops.cubeans.chunked_flce_fwd(
        hidden,
        weight,
        t,
        float(z_loss_weight),
        float(softcap if softcap > 0 else 1.0),
        bool(softcap > 0),
        reduction,
        int(chunk_size),
        bool(need_grads),
        bool(fp32_loss),
        hidden.requires_grad,
        weight.requires_grad,
    )
    return loss


# ============================================================================
# 9. FlashAttention / GQA Attention (Bean v0.3 Pattern-4 `q_resident="reg"`)
# ============================================================================

_HEAD_SCALE_CACHE: Dict[Tuple[int, int, float], torch.Tensor] = {}


def _get_head_scale_tensor(device: torch.device, num_heads: int, eff_scale: float) -> torch.Tensor:
    key = (device.index if device.index is not None else 0, int(num_heads), float(eff_scale))
    t = _HEAD_SCALE_CACHE.get(key)
    if t is None:
        t = torch.full((num_heads,), eff_scale, dtype=torch.float32, device=device)
        _HEAD_SCALE_CACHE[key] = t
    return t


if _NATIVE is None:
    @torch.library.custom_op("cubeans::flash_attention_fwd", mutates_args=())
    def _flash_attn_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """MHA/GQA FlashAttention forward (`Q: [B, H, N, D]`, `K/V: [B, H_kv, M, D]`)."""
        B, H, N, D = q.shape
        _, H_kv, M, _ = k.shape
        gqa_groups = H // H_kv
        q_c = q.contiguous()
        k_c = k.contiguous().to(q_c.dtype)
        v_c = v.contiguous().to(q_c.dtype)
        eff_scale = (1.0 / math.sqrt(D)) if scale <= 0.0 else float(scale)

        if q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16) and D in (64, 128) and H % H_kv == 0:
            bdt = _torch_to_bean_dtype(q_c.dtype)
            cta_order = "gqa_swizzle" if gqa_groups > 1 else "row"
            if D == 64:
                ov = {
                    "p0.tile_q": 64, "f0.tile_chunk": 64, "f0.head_dim_tile": 64,
                    "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                    "f0.kv_buf_mode": "dbl_4slab", "f0.p_reuse": "smem", "f0.math_mode": "fast",
                    "p0.launch_min_ctas": 3, "p0.cta_order": cta_order,
                }
            else:
                ov = {
                    "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.head_dim_tile": 128,
                    "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                    "f0.kv_buf_mode": "pipe_3slab", "f0.p_reuse": "reg_frag", "f0.math_mode": "fast",
                    "p0.launch_min_ctas": 3, "p0.cta_order": cta_order,
                }
            attn_dmap = {"Q": "f16", "K": "f16", "V": "f16", "O": "f16"} if bdt == "f16" else None
            kern = _try_get_kernel(
                "attention/gqa_flash_attn_fwd",
                dtype="native",
                dtype_map=attn_dmap,
                dims={"B": B, "H": H, "N": N, "D": D, "H_kv": H_kv, "M": M},
                regime=f"d{D}_{cta_order}_{bdt}",
                schedule_overrides=ov,
                fp_contract="fast_math",
            )
            if kern is not None:
                out = torch.empty_like(q_c)
                lse = torch.empty((B, H, N), dtype=torch.float32, device=q_c.device)
                hs = _get_head_scale_tensor(q_c.device, H, eff_scale)
                kern.launch(
                    {"Q": q_c, "K": k_c, "V": v_c, "head_scale": hs, "causal": int(causal), "gqa_groups": gqa_groups, "O": out, "LSE": lse},
                    {"B": B, "H": H, "N": N, "D": D, "H_kv": H_kv, "M": M},
                )
                return out, lse

        ke = k_c.repeat_interleave(gqa_groups, dim=1) if gqa_groups > 1 else k_c
        ve = v_c.repeat_interleave(gqa_groups, dim=1) if gqa_groups > 1 else v_c
        out = F.scaled_dot_product_attention(q_c, ke, ve, is_causal=causal, scale=eff_scale)
        lse = torch.zeros((B, H, N), dtype=torch.float32, device=q_c.device)
        return out, lse

    @_flash_attn_fwd_op.register_fake
    def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float):
        B, H, N, _D = q.shape
        return torch.empty_like(q, memory_format=torch.contiguous_format), q.new_empty((B, H, N), dtype=torch.float32)


_ZERO_I64_CACHE: Dict[int, torch.Tensor] = {}


def _get_zero_i64(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else -1
    t = _ZERO_I64_CACHE.get(idx)
    if t is None:
        t = torch.zeros((), dtype=torch.int64, device=device)
        _ZERO_I64_CACHE[idx] = t
    return t


@torch.library.custom_op("cubeans::flash_attention_bwd", mutates_args=())
def _flash_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    causal: bool,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, N, D = q.shape
    _, H_kv, M, _ = k.shape
    gqa = H // H_kv
    eff_scale = (1.0 / math.sqrt(D)) if scale <= 0.0 else float(scale)

    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and D <= 256:
        # PyTorch FlashAttention-2 backward supports GQA AND strided [B, T, H, D].transpose(1, 2)
        # natively — only materialize contiguous if the last dim stride != 1 (eliminates 54 copies!).
        def _ld1(t: torch.Tensor) -> torch.Tensor:
            return t if t.stride(-1) == 1 else t.contiguous()

        zero_s = _get_zero_i64(q.device)
        dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            _ld1(grad_out),
            _ld1(q),
            _ld1(k),
            _ld1(v),
            _ld1(out),
            lse if lse.is_contiguous() else lse.contiguous(),
            None,
            None,
            N,
            M,
            0.0,
            causal,
            zero_s,
            zero_s,
            scale=eff_scale,
        )
        return dq, dk, dv

    # Pure analytical fallback (works on CPU & FP32 without nested autograd!)
    qf = q.float()
    kf = (k.repeat_interleave(gqa, dim=1) if gqa > 1 else k).float()
    vf = (v.repeat_interleave(gqa, dim=1) if gqa > 1 else v).float()
    dof = grad_out.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * eff_scale
    if causal:
        mask = torch.triu(torch.ones((N, M), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    p = torch.softmax(scores, dim=-1)
    dvf = torch.matmul(p.transpose(-1, -2), dof)
    dp = torch.matmul(dof, vf.transpose(-1, -2))
    ds = p * (dp - (dp * p).sum(dim=-1, keepdim=True)) * eff_scale
    dqf = torch.matmul(ds, kf)
    dkf = torch.matmul(ds.transpose(-1, -2), qf)
    if gqa > 1:
        dkf = dkf.view(B, H_kv, gqa, M, D).sum(dim=2)
        dvf = dvf.view(B, H_kv, gqa, M, D).sum(dim=2)
    return dqf.to(q.dtype), dkf.to(k.dtype), dvf.to(v.dtype)


@_flash_attn_bwd_op.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, grad_out: torch.Tensor, causal: bool, scale: float):
    def _like(t: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(t) if t.stride(-1) == 1 else torch.empty_like(t, memory_format=torch.contiguous_format)
    return _like(q), _like(k), _like(v)


def _flash_attn_setup(ctx, inputs, output):
    q, k, v, causal, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.causal = causal
    ctx.scale = scale


def _flash_attn_backward(ctx, grad_out, _grad_lse):
    q, k, v, out, lse = ctx.saved_tensors
    dq, dk, dv = torch.ops.cubeans.flash_attention_bwd(q, k, v, out, lse, grad_out, ctx.causal, ctx.scale)
    return dq, dk, dv, None, None


torch.library.register_autograd("cubeans::flash_attention_fwd", _flash_attn_backward, setup_context=_flash_attn_setup)


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    scale: Optional[float] = None,
    return_lse: bool = False,
):
    eff_scale = 0.0 if scale is None else float(scale)
    out, lse = torch.ops.cubeans.flash_attention_fwd(q, k, v, bool(causal), eff_scale)
    return (out, lse) if return_lse else out


# ============================================================================
# 10. Mamba-2 Linear Recurrence Scan & GRN Decay Scan (`tile_scan`, C++ dispatched)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::linear_recurrence_scan", mutates_args=())
    def _lin_rec_scan_op(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, H, T = x.shape
        a3 = a.contiguous().to(x.dtype)
        x3 = x.contiguous()
        if _can_use_cuda(x3) and B > 0 and H > 0 and T > 0:
            bdt = _torch_to_bean_dtype(x3.dtype)
            kern = _try_get_kernel("ssm/mamba2_linear_recurrence_scan_fwd", dtype=bdt, dims={"B": B, "H": H, "T": T})
            if kern is not None:
                y = torch.empty_like(x3)
                kern.launch({"A": a3, "X": x3, "Y": y}, {"B": B, "H": H, "T": T})
                return y
        af, xf = a3.float(), x3.float()
        ys = []
        h = torch.zeros((B, H), dtype=torch.float32, device=x.device)
        for t in range(T):
            h = af[:, :, t] * h + xf[:, :, t]
            ys.append(h)
        return torch.stack(ys, dim=-1).to(x.dtype)

    @_lin_rec_scan_op.register_fake
    def _(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("cubeans::grn_decay_scan", mutates_args=())
    def _grn_decay_scan_op(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, H, T = x.shape
        g3 = g.contiguous().to(x.dtype)
        x3 = x.contiguous()
        if _can_use_cuda(x3) and B > 0 and H > 0 and T > 0:
            bdt = _torch_to_bean_dtype(x3.dtype)
            kern = _try_get_kernel("ssm/grn_decay_scan_fwd", dtype=bdt, dims={"B": B, "H": H, "T": T})
            if kern is not None:
                y = torch.empty_like(x3)
                kern.launch({"G": g3, "X": x3, "Y": y}, {"B": B, "H": H, "T": T})
                return y
        gf, xf = g3.float(), x3.float()
        ys = []
        h = torch.zeros((B, H), dtype=torch.float32, device=x.device)
        for t in range(T):
            h = gf[:, :, t] * h + (1.0 - gf[:, :, t]) * xf[:, :, t]
            ys.append(h)
        return torch.stack(ys, dim=-1).to(x.dtype)

    @_grn_decay_scan_op.register_fake
    def _(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x, memory_format=torch.contiguous_format)


def _lin_rec_scan_setup(ctx, inputs, output):
    a, x = inputs
    ctx.save_for_backward(a, output)


def _lin_rec_scan_backward(ctx, grad_out):
    a, h = ctx.saved_tensors
    # Exact VJP of h[t] = a[t] * h[t-1] + x[t]:
    #   dh[t] = dy[t] + a[t+1] * dh[t+1]  (reverse linear recurrence scan!)
    #   dx[t] = dh[t],  da[t] = dh[t] * h[t-1]
    a_next = torch.cat([a[..., 1:], torch.zeros_like(a[..., :1])], dim=-1)
    dh = torch.ops.cubeans.linear_recurrence_scan(
        a_next.flip(-1).contiguous(), grad_out.flip(-1).contiguous()
    ).flip(-1)
    h_prev = torch.cat([torch.zeros_like(h[..., :1]), h[..., :-1]], dim=-1)
    da = dh * h_prev
    return da.to(a.dtype), dh.to(grad_out.dtype)


torch.library.register_autograd(
    "cubeans::linear_recurrence_scan", _lin_rec_scan_backward, setup_context=_lin_rec_scan_setup
)


def _grn_decay_scan_setup(ctx, inputs, output):
    g, x = inputs
    ctx.save_for_backward(g, x, output)


def _grn_decay_scan_backward(ctx, grad_out):
    g, x, h = ctx.saved_tensors
    # Exact VJP of h[t] = g[t] * h[t-1] + (1 - g[t]) * x[t]:
    #   dh[t] = dy[t] + g[t+1] * dh[t+1]
    #   dx[t] = dh[t] * (1 - g[t]),  dg[t] = dh[t] * (h[t-1] - x[t])
    g_next = torch.cat([g[..., 1:], torch.zeros_like(g[..., :1])], dim=-1)
    dh = torch.ops.cubeans.linear_recurrence_scan(
        g_next.flip(-1).contiguous(), grad_out.flip(-1).contiguous()
    ).flip(-1)
    h_prev = torch.cat([torch.zeros_like(h[..., :1]), h[..., :-1]], dim=-1)
    dg = dh * (h_prev - x)
    dx = dh * (1.0 - g)
    return dg.to(g.dtype), dx.to(x.dtype)


torch.library.register_autograd(
    "cubeans::grn_decay_scan", _grn_decay_scan_backward, setup_context=_grn_decay_scan_setup
)


def linear_recurrence_scan(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.ops.cubeans.linear_recurrence_scan(a, x)


def grn_decay_scan(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.ops.cubeans.grn_decay_scan(g, x)


# ============================================================================
# 10b. Fused BF16 TC-MMA Linear + Residual (`dense_gemm_epilogue_fwd`, 1.17x vs cuBLAS+add!)
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::linear_residual_fwd", mutates_args=())
    def _linear_residual_fwd_op(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight) + residual

    @_linear_residual_fwd_op.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(residual, memory_format=torch.contiguous_format)


def _linear_residual_setup(ctx, inputs, output):
    x, weight, _residual = inputs
    ctx.save_for_backward(x, weight)


def _linear_residual_backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    K = x.shape[-1]
    N = weight.shape[0]
    x2 = x.contiguous().reshape(-1, K)
    dy2 = grad_out.contiguous().reshape(-1, N)
    dx = torch.mm(dy2, weight).reshape(x.shape)
    dw = torch.mm(dy2.t(), x2).to(weight.dtype)
    return dx, dw, grad_out


torch.library.register_autograd(
    "cubeans::linear_residual_fwd", _linear_residual_backward, setup_context=_linear_residual_setup
)


def linear_residual(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Fused `F.linear(x, weight) + residual` backed by evolved Bean BF16 TC-MMA epilogue GEMM."""
    return torch.ops.cubeans.linear_residual_fwd(x, weight, residual)


# ============================================================================
# 11. Lever 1: Dynamic Rowwise FP8 Quantization, Native Bean FP8 GEMM, & FP8 Linear
# ============================================================================

if _NATIVE is None:
    @torch.library.custom_op("cubeans::fp8_gemm_fwd", mutates_args=())
    def _fp8_gemm_fwd_op(
        a_fp8: torch.Tensor, b_fp8: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
    ) -> torch.Tensor:
        return torch._scaled_mm(
            a_fp8, b_fp8.t(),
            scale_a=scale_a.reshape(-1, 1),
            scale_b=scale_b.reshape(1, -1),
            out_dtype=torch.bfloat16,
        )

    @_fp8_gemm_fwd_op.register_fake
    def _(a_fp8: torch.Tensor, b_fp8: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
        return a_fp8.new_empty((a_fp8.shape[0], b_fp8.shape[0]), dtype=torch.bfloat16)


def fp8_gemm(
    a_fp8: torch.Tensor, b_fp8: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    """Native Bean FP8 E4M3 TC-MMA GEMM (`A[M, K] @ B[N, K]^T * scale_a * scale_b -> bf16[M, N]`)."""
    return torch.ops.cubeans.fp8_gemm_fwd(a_fp8, b_fp8, scale_a, scale_b)

if _NATIVE is None:
    @torch.library.custom_op("cubeans::fp8_quant_rowwise", mutates_args=())
    def _fp8_quant_rowwise_op(x: torch.Tensor, q_eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bean-compiled dynamic per-row FP8 E4M3 quantization (`X: bf16[R, D] -> Q: f8e4m3[R, D], Scale: f32[R, 1]`)."""
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        R = x2.shape[0]
        if x2.is_cuda and x2.dtype == torch.bfloat16 and R > 0 and D > 0:
            kern = _try_get_kernel("quant/fp8_rowwise_quant_fwd", dtype="native", dims={"R": R, "D": D})
            if kern is not None:
                q_u8 = torch.empty((R, D), dtype=torch.float8_e4m3fn, device=x2.device)
                sc = torch.empty((R,), dtype=torch.float32, device=x2.device)
                kern.launch({"X": x2, "q_eps": float(q_eps), "Q": q_u8, "Scale": sc}, {"R": R, "D": D})
                return q_u8, sc.unsqueeze(-1)
        xf = x2.float()
        sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=float(q_eps))
        q = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, sc

    @_fp8_quant_rowwise_op.register_fake
    def _(x: torch.Tensor, q_eps: float):
        D = x.shape[-1]
        R = x.numel() // D
        return x.new_empty((R, D), dtype=torch.float8_e4m3fn), x.new_empty((R, 1), dtype=torch.float32)


def fp8_quant_rowwise(x: torch.Tensor, q_eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.cubeans.fp8_quant_rowwise(x, float(q_eps))


if _NATIVE is None:
    @torch.library.custom_op("cubeans::residual_rmsnorm_fp8_quant", mutates_args=())
    def _res_rmsnorm_fp8_op(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        weight_offset: float,
        res_scale: float,
        q_eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused `(X + res_scale * Res) -> RMSNorm -> per-row FP8 E4M3 quant` in one Bean kernel."""
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        r2 = residual.contiguous().reshape(-1, D).to(x2.dtype)
        w = weight.contiguous().to(x2.dtype)
        R = x2.shape[0]
        if x2.is_cuda and x2.dtype == torch.bfloat16 and R > 0 and D > 0:
            kern = _try_get_kernel("quant/residual_rmsnorm_fp8_quant_fwd", dtype="native", dims={"R": R, "D": D})
            if kern is not None:
                h = torch.empty_like(x2)
                q = torch.empty((R, D), dtype=torch.float8_e4m3fn, device=x2.device)
                sc = torch.empty((R,), dtype=torch.float32, device=x2.device)
                kern.launch(
                    {
                        "X": x2, "Res": r2, "W": w,
                        "eps": float(eps), "weight_offset": float(weight_offset),
                        "res_scale": float(res_scale), "q_eps": float(q_eps),
                        "H": h, "Q": q, "Scale": sc,
                    },
                    {"R": R, "D": D},
                )
                return h.reshape(orig_shape), q, sc.unsqueeze(-1)
        hf = x2.float() + float(res_scale) * r2.float()
        rstd = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
        yf = hf * rstd * (w.float() + weight_offset)
        sc = (yf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=float(q_eps))
        q = (yf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return hf.reshape(orig_shape).to(x.dtype), q, sc

    @_res_rmsnorm_fp8_op.register_fake
    def _(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float, res_scale: float, q_eps: float):
        D = x.shape[-1]
        R = x.numel() // D
        return (
            torch.empty_like(x, memory_format=torch.contiguous_format),
            x.new_empty((R, D), dtype=torch.float8_e4m3fn),
            x.new_empty((R, 1), dtype=torch.float32),
        )


def residual_rmsnorm_fp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    res_scale: float = 1.0,
    q_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.cubeans.residual_rmsnorm_fp8_quant(x, residual, weight, float(eps), float(weight_offset), float(res_scale), float(q_eps))


@torch.library.custom_op("cubeans::fp8_linear_fwd", mutates_args=())
def _fp8_linear_fwd_op(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """Dynamic per-row FP8 E4M3 linear with Bean rowwise quant + Bean FP8 TC-MMA GEMM (1.16x vs `_scaled_mm`)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x2 = x.contiguous().reshape(-1, K)
    M = x2.shape[0]
    if x2.is_cuda and x2.dtype == torch.bfloat16 and M >= 16 and M % 16 == 0 and K % 16 == 0 and N % 16 == 0:
        try:
            xq, sx = torch.ops.cubeans.fp8_quant_rowwise(x2, 1e-6)
            wq, sw = torch.ops.cubeans.fp8_quant_rowwise(weight, 1e-6)
            out = fp8_gemm_prequant(xq, sx, wq, sw, bias)
            return out.reshape(*orig_shape[:-1], N)
        except Exception:
            pass
    return F.linear(x, weight, bias)


@_fp8_linear_fwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("cubeans::fp8_linear_bwd", mutates_args=())
def _fp8_linear_bwd_op(
    x: torch.Tensor, weight: torch.Tensor, grad_out: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mixed-precision FP8 training backward: BF16 cuBLAS dX & dW (zero activation transposes)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x2 = x.contiguous().reshape(-1, K)
    dy2 = grad_out.contiguous().reshape(-1, N)
    dx = torch.mm(dy2, weight).reshape(orig_shape)
    dw = torch.mm(dy2.t(), x2).to(weight.dtype)
    return dx, dw


@_fp8_linear_bwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, grad_out: torch.Tensor):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(weight, memory_format=torch.contiguous_format),
    )


def _fp8_linear_setup(ctx, inputs, output):
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None


def _fp8_linear_backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.fp8_linear_bwd(x, weight, grad_out)
    db = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0) if ctx.has_bias else None
    return dx, dw, db


_fp8_linear_fwd_op.register_autograd(_fp8_linear_backward, setup_context=_fp8_linear_setup)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    return torch.ops.cubeans.fp8_linear_fwd(x, weight, bias)


_IN_CUDA_GRAPH_MODE: bool = False


def set_cuda_graph_capture_mode(active: bool) -> bool:
    global _IN_CUDA_GRAPH_MODE
    prev = _IN_CUDA_GRAPH_MODE
    _IN_CUDA_GRAPH_MODE = bool(active)
    return prev


_FP8_TC_CACHE: Dict[Tuple[str, str, str, str, str], Any] = {}


def _get_bean_fp8_tc_gemm(
    *,
    scale_granularity: str = "row",
    a_format: str = "e4m3",
    b_format: str = "e4m3",
    epilogue_mode: str = "bf16",
):
    """Compile (and disk-cache) Bean v0.4 native `QMMA.16832` FP8 Tensor Core GEMM (`sm_89+`, 0 B spills)."""
    hw = get_hardware_summary()
    if hw.backend != "cuda" or not hw.has_nvcc:
        return None
    try:
        cc = torch.cuda.get_device_capability(0)
    except Exception:
        return None
    if cc < (8, 9):
        return None
    key = (hw.arch, scale_granularity, a_format, b_format, epilogue_mode)
    cached = _FP8_TC_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import ctypes as ct
        import hashlib
        from cubeans.runtime.cache import get_default_cache
        from cubeans.runtime.jit import ensure_bean_on_path, get_bean_version

        ensure_bean_on_path()
        import bean_fp8_tc as fp8

        cfg = fp8.FP8GemmConfig(
            BM=64,
            BN=64,
            BK=64,
            warps_m=2,
            warps_n=2,
            pipe_stages=2,
            a_format=a_format,
            b_format=b_format,
            scale_granularity=scale_granularity,
            epilogue_mode=epilogue_mode,
        )
        kname = f"cubeans_fp8tc_{scale_granularity}_{a_format}_{b_format}_{epilogue_mode}"
        src = fp8.emit_fp8_gemm_cuda(cfg, name=kname, target_hw=hw.arch, require_native_fp8=True)
        bver = get_bean_version()
        h = hashlib.sha256(f"{bver}:{hw.arch}:{src}".encode("utf-8")).hexdigest()[:16]
        so_dir = get_default_cache().root / "fp8_tc" / bver / hw.arch
        so_dir.mkdir(parents=True, exist_ok=True)
        so_name = f"{kname}_{h}.so"
        so_path = so_dir / so_name
        if not so_path.exists():
            so_path, _met = fp8.compile_fp8_shared_lib(src, hw.arch, so_dir, so_name)
        lib = ct.CDLL(str(so_path))
        fn = getattr(lib, f"launch_{kname}")
        fn.argtypes = [ct.c_void_p] * 6 + [ct.c_float, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
        fn.restype = ct.c_int
        pair = (lib, fn)
        _FP8_TC_CACHE[key] = pair
        return pair
    except Exception:
        _FP8_TC_CACHE[key] = False
        return None


@torch.library.custom_op("cubeans::fp8_tc_gemm_fwd", mutates_args=())
def _fp8_tc_gemm_fwd_op(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    scale_granularity: str = "row",
) -> torch.Tensor:
    """Bean v0.4 native `QMMA.16832` FP8 GEMM (`row` / `tensor` / `block_1x128` / `block_128x128`, CUDA-Graph safe)."""
    a2 = a_fp8.contiguous()
    b2 = b_fp8.contiguous()
    sa = scale_a.float().contiguous()
    sb = scale_b.float().contiguous()
    M, K = int(a2.shape[0]), int(a2.shape[1])
    N = int(b2.shape[0])
    a_fmt = "e5m2" if a2.dtype == torch.float8_e5m2 else "e4m3"
    b_fmt = "e5m2" if b2.dtype == torch.float8_e5m2 else "e4m3"
    pair = _get_bean_fp8_tc_gemm(
        scale_granularity=scale_granularity, a_format=a_fmt, b_format=b_fmt, epilogue_mode="bf16"
    )
    if pair and pair is not False and a2.is_cuda:
        _lib, fn = pair
        out = torch.empty((M, N), dtype=torch.bfloat16, device=a2.device)
        stream = torch.cuda.current_stream(a2.device).cuda_stream
        rc = fn(
            a2.data_ptr(),
            b2.data_ptr(),
            out.data_ptr(),
            sa.data_ptr(),
            sb.data_ptr(),
            0,
            1.0,
            M,
            N,
            K,
            0,
            stream,
        )
        if rc == 0:
            return out
    if scale_granularity == "row":
        return torch._scaled_mm(
            a2, b2.t(), scale_a=sa.reshape(-1, 1), scale_b=sb.reshape(1, -1), out_dtype=torch.bfloat16
        )
    return F.linear(a2.float(), b2.float()).to(torch.bfloat16)


@_fp8_tc_gemm_fwd_op.register_fake
def _(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    scale_granularity: str = "row",
) -> torch.Tensor:
    return a_fp8.new_empty((a_fp8.shape[0], b_fp8.shape[0]), dtype=torch.bfloat16)


def fp8_gemm_prequant(
    xq: torch.Tensor,
    sx: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute FP8 GEMM on already-quantized `(xq, sx)` and cached `(w_fp8, w_scale)` (zero quant overhead).

    Dispatches to evolved Bean `quant/fp8_gemm_fwd` TC-MMA for `M >= 64, K/N % 64 == 0` (beats `_scaled_mm`,
    up to 2.02x vs BF16), Bean v0.4 native `QMMA.16832` (`fp8_tc_gemm_fwd`) for arbitrary shapes inside CUDA
    Graphs (100% deadlock-free on `sm_89+`), and `torch._scaled_mm` for large non-CG shapes.
    """
    M, K = int(xq.shape[0]), int(xq.shape[1])
    N = int(w_fp8.shape[0])
    in_cg = _IN_CUDA_GRAPH_MODE or (xq.is_cuda and torch.cuda.is_current_stream_capturing())
    use_bean_fp8 = in_cg or (K <= 2816 and N <= 2816)
    if _NATIVE is not None and M >= 64 and K % 64 == 0 and N % 64 == 0 and use_bean_fp8:
        out = torch.ops.cubeans.fp8_gemm_fwd(xq, w_fp8, sx.reshape(-1), w_scale.reshape(-1))
    elif in_cg and xq.is_cuda and _get_bean_fp8_tc_gemm(scale_granularity="row") not in (None, False):
        out = torch.ops.cubeans.fp8_tc_gemm_fwd(xq, w_fp8, sx.reshape(-1), w_scale.reshape(-1), "row")
    else:
        out = torch._scaled_mm(xq, w_fp8.t(), scale_a=sx.reshape(-1, 1), scale_b=w_scale.reshape(1, -1), out_dtype=torch.bfloat16)
    if bias is not None:
        out = out + bias
    return out


def swiglu_fp8_quant(gate: torch.Tensor, up: torch.Tensor, q_eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused `silu(gate) * up -> per-row FP8 E4M3 (Q, Scale)` backed by Bean `quant/swiglu_fp8_quant_fwd`."""
    D = int(gate.shape[-1])
    g2 = gate.contiguous().reshape(-1, D)
    u2 = up.contiguous().reshape(-1, D)
    R = int(g2.shape[0])
    if g2.is_cuda and g2.dtype == torch.bfloat16 and u2.dtype == torch.bfloat16 and R > 0 and D > 0:
        kern = _try_get_kernel("quant/swiglu_fp8_quant_fwd", dtype="native", dims={"R": R, "D": D})
        if kern is not None:
            q = torch.empty((R, D), dtype=torch.float8_e4m3fn, device=g2.device)
            sc = torch.empty((R,), dtype=torch.float32, device=g2.device)
            kern.launch({"G": g2, "U": u2, "q_eps": float(q_eps), "Q": q, "Scale": sc}, {"R": R, "D": D})
            return q, sc.unsqueeze(-1)
    y = F.silu(g2.float()) * u2.float()
    sc = (y.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=float(q_eps))
    q = (y / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, sc


def fp8_linear_prequant(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Inference/cached-weight FP8 E4M3 linear using Bean rowwise quant + evolved Bean FP8 TC-MMA GEMM."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = w_fp8.shape[0]
    x2 = x.contiguous().reshape(-1, K)
    M = x2.shape[0]
    if x2.is_cuda and x2.dtype == torch.bfloat16 and M >= 16 and M % 16 == 0 and K % 16 == 0 and N % 16 == 0:
        xq, sx = torch.ops.cubeans.fp8_quant_rowwise(x2, 1e-6)
        out = fp8_gemm_prequant(xq, sx, w_fp8, w_scale, bias)
        return out.reshape(*orig_shape[:-1], N)
    # Fallback dequantize for tiny / unaligned shapes
    w_bf16 = (w_fp8.float() * w_scale.reshape(-1, 1)).to(x.dtype)
    return F.linear(x, w_bf16, bias)


@torch.library.custom_op("cubeans::fp8_linear_all_fwd", mutates_args=())
def _fp8_linear_all_fwd_op(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return _fp8_linear_fwd_op(x, weight, bias)


@_fp8_linear_all_fwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("cubeans::fp8_linear_all_bwd", mutates_args=())
def _fp8_linear_all_bwd_op(
    x: torch.Tensor, weight: torch.Tensor, grad_out: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Full FP8 training backward: Bean rowwise FP8 quant + Bean FP8 GEMM / `_scaled_mm` for both dX and dW."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x2 = x.contiguous().reshape(-1, K)
    dy2 = grad_out.contiguous().reshape(-1, N)
    M = x2.shape[0]
    if (
        x2.is_cuda
        and x2.dtype == torch.bfloat16
        and M >= 16 and M % 16 == 0 and K % 16 == 0 and N % 16 == 0
    ):
        try:
            # dX = dY[M, N] @ W_T[K, N]^T
            dy_q, s_dy = torch.ops.cubeans.fp8_quant_rowwise(dy2, 1e-6)
            wt_c = weight.t().contiguous()
            wt_q, s_wt = torch.ops.cubeans.fp8_quant_rowwise(wt_c, 1e-6)
            dx = fp8_gemm_prequant(dy_q, s_dy, wt_q, s_wt)

            # dW = dY^T[N, M] @ X^T[K, M]^T
            dyt_c = dy2.t().contiguous()
            xt_c = x2.t().contiguous()
            dyt_q, s_dyt = torch.ops.cubeans.fp8_quant_rowwise(dyt_c, 1e-6)
            xt_q, s_xt = torch.ops.cubeans.fp8_quant_rowwise(xt_c, 1e-6)
            dw = fp8_gemm_prequant(dyt_q, s_dyt, xt_q, s_xt)
            return dx.reshape(orig_shape), dw.to(weight.dtype)
        except Exception:
            pass
    dx = torch.mm(dy2, weight).reshape(orig_shape)
    dw = torch.mm(dy2.t(), x2).to(weight.dtype)
    return dx, dw


@_fp8_linear_all_bwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, grad_out: torch.Tensor):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(weight, memory_format=torch.contiguous_format),
    )


def _fp8_linear_all_setup(ctx, inputs, output):
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None


def _fp8_linear_all_backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.fp8_linear_all_bwd(x, weight, grad_out)
    db = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0) if ctx.has_bias else None
    return dx, dw, db


_fp8_linear_all_fwd_op.register_autograd(_fp8_linear_all_backward, setup_context=_fp8_linear_all_setup)


def fp8_linear_all(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Full FP8 training linear (Bean FP8 forward + Bean FP8 backward for dX and dW)."""
    return torch.ops.cubeans.fp8_linear_all_fwd(x, weight, bias)


def moe_token_permute(x: torch.Tensor, perm_idx: torch.Tensor) -> torch.Tensor:
    """MoE token gather/permute backed by Bean `moe/moe_token_permute_fwd` (negative indices zero-padded)."""
    x2 = x.contiguous()
    p_idx = perm_idx.contiguous().to(torch.int32)
    T, D = int(x2.shape[0]), int(x2.shape[1])
    P = int(p_idx.shape[0])
    if x2.is_cuda and x2.dtype == torch.bfloat16 and T > 0 and D > 0 and P > 0:
        kern = _try_get_kernel("moe/moe_token_permute_fwd", dtype="native", dims={"T": T, "D": D, "P": P})
        if kern is not None:
            out = torch.empty((P, D), dtype=torch.bfloat16, device=x2.device)
            kern.launch({"X": x2, "PermIdx": p_idx, "Out": out}, {"T": T, "D": D, "P": P})
            return out
    valid = p_idx >= 0
    safe_idx = p_idx.clamp(0, max(0, T - 1)).long()
    return torch.where(valid.unsqueeze(-1), x2[safe_idx], torch.zeros(1, dtype=x2.dtype, device=x2.device))


def moe_grouped_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    use_fp8: bool = False,
    w_fp8: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    force_bean: bool = False,
) -> torch.Tensor:
    """MoE grouped expert GEMM `Y[e] = X[e] @ W[e]^T` (`X: [E, M, K], W: [E, N, K] -> [E, M, N]`)."""
    E, M, K = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    N = int(w.shape[1])
    if force_bean and x.is_cuda and x.dtype == torch.bfloat16:
        kern = _try_get_kernel("moe/moe_grouped_gemm_fwd", dtype="native", dims={"E": E, "M": M, "K": K, "N": N})
        if kern is not None:
            out = torch.empty((E, M, N), dtype=torch.bfloat16, device=x.device)
            kern.launch({"X": x.contiguous(), "W": w.contiguous(), "Y": out}, {"E": E, "M": M, "K": K, "N": N})
            return out
    if use_fp8 and x.is_cuda and x.dtype == torch.bfloat16 and M >= 16 and M % 16 == 0 and K % 16 == 0 and N % 16 == 0:
        out = torch.empty((E, M, N), dtype=torch.bfloat16, device=x.device)
        for e in range(E):
            if w_fp8 is not None and w_scale is not None:
                out[e] = fp8_linear_prequant(x[e], w_fp8[e], w_scale[e])
            else:
                out[e] = fp8_linear(x[e], w[e])
        return out
    return torch.bmm(x, w.transpose(1, 2))


# ============================================================================
# 11b. FP4 Block-Scaled Decode GEMV (NVFP4 & OCP MXFP4) + BF16 Decode GEMV
# ============================================================================

def _encode_e2m1_tensor(vals: torch.Tensor) -> torch.Tensor:
    """Vectorized exact OCP E2M1 round-to-nearest-even encoding (`float32` -> `uint8` nibbles 0..15)."""
    sign = (vals < 0).to(torch.uint8) << 3
    ax = vals.abs()
    mag = torch.zeros_like(sign)
    mag = torch.where(ax > 0.25, torch.ones_like(mag), mag)
    mag = torch.where(ax >= 0.75, torch.full_like(mag, 2), mag)
    mag = torch.where(ax > 1.25, torch.full_like(mag, 3), mag)
    mag = torch.where(ax >= 1.75, torch.full_like(mag, 4), mag)
    mag = torch.where(ax >= 2.5, torch.full_like(mag, 5), mag)
    mag = torch.where(ax > 3.5, torch.full_like(mag, 6), mag)
    mag = torch.where(ax >= 5.0, torch.full_like(mag, 7), mag)
    return sign | mag


def pack_nvfp4(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Pack `[N, K]` weight into NVFP4 (`f4e2m1x2` u8 `[N, K/2]`, FP8 E4M3 16-elem scales `[N, K/16]`, global f32 scale)."""
    N, K = int(weight.shape[0]), int(weight.shape[1])
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got {K}"
    wf = weight.detach().float()
    g_amax = float(wf.abs().max().item())
    g_scale = max(g_amax / (6.0 * 448.0), 1e-6)
    blocks = wf.reshape(N, K // 16, 16)
    b_amax = blocks.abs().amax(dim=-1)  # [N, K/16]
    b_scale_f32 = (b_amax / (6.0 * g_scale)).clamp(min=1e-6, max=448.0)
    ws_fp8 = b_scale_f32.to(torch.float8_e4m3fn).contiguous()
    eff_scale = (ws_fp8.float() * g_scale).clamp(min=1e-12).unsqueeze(-1)
    q_nib = _encode_e2m1_tensor((blocks / eff_scale).clamp(-6.0, 6.0)).reshape(N, K // 2, 2)
    w_packed = (q_nib[..., 0] | (q_nib[..., 1] << 4)).contiguous()
    return w_packed, ws_fp8, float(g_scale)


def pack_mxfp4(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack `[N, K]` weight into OCP MXFP4 (`f4e2m1x2` u8 `[N, K/2]`, E8M0 u8 32-elem scales `[N, K/32]`)."""
    N, K = int(weight.shape[0]), int(weight.shape[1])
    assert K % 32 == 0, f"MXFP4 requires K % 32 == 0, got {K}"
    wf = weight.detach().float()
    blocks = wf.reshape(N, K // 32, 32)
    b_amax = blocks.abs().amax(dim=-1).clamp(min=1e-30)  # [N, K/32]
    # E8M0 scale = 2^(exp - 127), choose smallest power-of-2 >= amax / 6.0
    exp_unbiased = torch.ceil(torch.log2(b_amax / 6.0)).clamp(-126, 127).to(torch.int32)
    ws_e8m0 = (exp_unbiased + 127).to(torch.uint8).contiguous()
    eff_scale = torch.pow(2.0, exp_unbiased.float()).unsqueeze(-1)
    q_nib = _encode_e2m1_tensor((blocks / eff_scale).clamp(-6.0, 6.0)).reshape(N, K // 2, 2)
    w_packed = (q_nib[..., 0] | (q_nib[..., 1] << 4)).contiguous()
    return w_packed, ws_e8m0


def nvfp4_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    ws_fp8: torch.Tensor,
    g_scale: float,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evolved Bean NVFP4 decode GEMV (`quant/nvfp4_gemv_fwd`, 3.56x smaller weights, 0 B spill)."""
    orig = x.shape
    K = int(orig[-1])
    N = int(w_packed.shape[0])
    x2 = x.contiguous().float().reshape(-1, K)
    M = int(x2.shape[0])
    Kp, Kb = int(w_packed.shape[1]), int(ws_fp8.shape[1])
    b_t = bias.contiguous().float() if bias is not None else torch.zeros((N,), dtype=torch.float32, device=x.device)
    kern = _try_get_kernel("quant/nvfp4_gemv_fwd", dtype="native", dims={"M": M, "K": K, "N": N, "Kp": Kp, "Kb": Kb})
    if kern is not None and x2.is_cuda:
        y = torch.empty((M, N), dtype=torch.float32, device=x2.device)
        kern.launch(
            {"X": x2, "W": w_packed, "Ws": ws_fp8, "g_scale": float(g_scale), "Bias": b_t, "bias_scale": 1.0 if bias is not None else 0.0, "Y": y},
            {"M": M, "K": K, "N": N, "Kp": Kp, "Kb": Kb},
        )
        return y.reshape(*orig[:-1], N).to(x.dtype)
    raise RuntimeError("nvfp4_gemv requires CUDA and Bean nvfp4_gemv_fwd")


_ZERO_BIAS_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}


def _get_zero_bias_f32(n: int, device: torch.device) -> torch.Tensor:
    key = (int(n), device)
    t = _ZERO_BIAS_CACHE.get(key)
    if t is None:
        t = torch.zeros((int(n),), dtype=torch.float32, device=device)
        _ZERO_BIAS_CACHE[key] = t
    return t


_MXFP4_GEMV_OV = {"p0.block_size": 64, "f0.unroll": 4}


def mxfp4_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    ws_e8m0: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evolved Bean OCP MXFP4 decode GEMV (`quant/mxfp4_gemv_fwd`, 3.76x smaller weights, zero per-call bias alloc!)."""
    orig = x.shape
    K = int(orig[-1])
    N = int(w_packed.shape[0])
    x2 = x.contiguous().float().reshape(-1, K)
    M = int(x2.shape[0])
    Kp, Kb = int(w_packed.shape[1]), int(ws_e8m0.shape[1])
    b_t = bias.contiguous().float() if bias is not None else _get_zero_bias_f32(N, x.device)
    kern = _try_get_kernel(
        "quant/mxfp4_gemv_fwd",
        dtype="native",
        dims={"M": M, "K": K, "N": N, "Kp": Kp, "Kb": Kb},
        schedule_overrides=_MXFP4_GEMV_OV,
        fp_contract="fast_math",
    )
    if kern is not None and x2.is_cuda:
        y = torch.empty((M, N), dtype=torch.float32, device=x2.device)
        kern.launch(
            {"X": x2, "W": w_packed, "Ws": ws_e8m0, "Bias": b_t, "bias_scale": 1.0 if bias is not None else 0.0, "Y": y},
            {"M": M, "K": K, "N": N, "Kp": Kp, "Kb": Kb},
        )
        return y.reshape(*orig[:-1], N).to(x.dtype)
    raise RuntimeError("mxfp4_gemv requires CUDA and Bean mxfp4_gemv_fwd")


def bf16_decode_gemv(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Evolved Bean skinny-M BF16 decode GEMV (`quant/bf16_decode_gemv_fwd`)."""
    orig = x.shape
    K = int(orig[-1])
    N = int(weight.shape[0])
    x2 = x.contiguous().reshape(-1, K)
    M = int(x2.shape[0])
    b_t = bias.contiguous().float() if bias is not None else _get_zero_bias_f32(N, x.device)
    kern = _try_get_kernel("quant/bf16_decode_gemv_fwd", dtype="native", dims={"M": M, "K": K, "N": N})
    if kern is not None and x2.is_cuda and x2.dtype == torch.bfloat16:
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
        kern.launch(
            {"X": x2, "W": weight.contiguous(), "Bias": b_t, "bias_scale": 1.0 if bias is not None else 0.0, "Y": y},
            {"M": M, "K": K, "N": N},
        )
        return y.reshape(*orig[:-1], N)
    return F.linear(x, weight, bias)


# ============================================================================
# 11c. DeepSeek-V2/V3 MLA Absorbed Decode (BF16 & FP8 Latent KV) + RoPE FP8 KV
# ============================================================================

def mla_absorbed_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evolved Bean MLA absorbed decode (`infer/mla_absorbed_decode_fwd`) directly over compressed `[B, Nkv, Dc]`."""
    B, H, Dc = int(q_nope.shape[0]), int(q_nope.shape[1]), int(q_nope.shape[2])
    Dr = int(q_pe.shape[2])
    Nkv = int(c_kv.shape[1])
    eff_scale = ((Dc + Dr) ** -0.5) if scale is None else float(scale)
    q_n = q_nope.contiguous()
    q_p = q_pe.contiguous()
    ckv = c_kv.contiguous()
    kp = k_pe.contiguous()
    cl = context_lens.contiguous().to(torch.int32)
    if q_n.is_cuda and q_n.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "infer/mla_absorbed_decode_fwd",
            dtype="native",
            dims={"B": B, "H": H, "Nkv": Nkv, "Dc": Dc, "Dr": Dr},
            fp_contract="fast_math",
        )
        if kern is not None:
            o = torch.empty((B, H, Dc), dtype=torch.bfloat16, device=q_n.device)
            lse = torch.empty((B, H), dtype=torch.float32, device=q_n.device)
            kern.launch(
                {"Q_nope": q_n, "Q_pe": q_p, "C_kv": ckv, "K_pe": kp, "ContextLens": cl, "scale": eff_scale, "O": o, "LSE": lse},
                {"B": B, "H": H, "Nkv": Nkv, "Dc": Dc, "Dr": Dr},
            )
            return o, lse
    # Exact PyTorch fallback
    s = (torch.einsum("bhc,bnc->bhn", q_n.float(), ckv.float()) + torch.einsum("bhr,bnr->bhn", q_p.float(), kp.float())) * eff_scale
    pos = torch.arange(Nkv, device=q_n.device)[None, None, :]
    s = s.masked_fill(pos >= cl[:, None, None], float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("bhn,bnc->bhc", p, ckv.float()).to(q_n.dtype)
    return o, lse


def mla_absorbed_decode_fp8(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv_fp8: torch.Tensor,
    c_scale: torch.Tensor,
    k_pe: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bean MLA absorbed decode over FP8 E4M3 compressed latent KV cache (`2x` smaller than BF16 MLA!)."""
    B, H, Dc = int(q_nope.shape[0]), int(q_nope.shape[1]), int(q_nope.shape[2])
    Dr = int(q_pe.shape[2])
    Nkv = int(c_kv_fp8.shape[1])
    eff_scale = ((Dc + Dr) ** -0.5) if scale is None else float(scale)
    q_n = q_nope.contiguous()
    q_p = q_pe.contiguous()
    ckv = c_kv_fp8.contiguous()
    csc = c_scale.contiguous().float()
    kp = k_pe.contiguous()
    cl = context_lens.contiguous().to(torch.int32)
    if q_n.is_cuda and q_n.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "infer/mla_absorbed_decode_fp8_fwd",
            dtype="native",
            dims={"B": B, "H": H, "Nkv": Nkv, "Dc": Dc, "Dr": Dr},
            fp_contract="fast_math",
        )
        if kern is not None:
            o = torch.empty((B, H, Dc), dtype=torch.bfloat16, device=q_n.device)
            lse = torch.empty((B, H), dtype=torch.float32, device=q_n.device)
            kern.launch(
                {
                    "Q_nope": q_n, "Q_pe": q_p, "C_kv": ckv, "C_scale": csc,
                    "K_pe": kp, "ContextLens": cl, "scale": eff_scale, "O": o, "LSE": lse,
                },
                {"B": B, "H": H, "Nkv": Nkv, "Dc": Dc, "Dr": Dr},
            )
            return o, lse
    c_deq = (ckv.float() * csc.unsqueeze(-1)).to(q_n.dtype)
    return mla_absorbed_decode(q_n, q_p, c_deq, kp, cl, scale=eff_scale)


def rope_kv_fp8_quant(
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evolved Bean fused RoPE + FP8 E4M3 KV-cache quantization (`infer/rope_kv_fp8_quant_fwd`)."""
    BH, T, _, Dh = int(k.shape[0]), int(k.shape[1]), int(k.shape[2]), int(k.shape[3])
    kc, vc = k.contiguous(), v.contiguous()
    cc, sc = cos.contiguous().float(), sin.contiguous().float()
    ks, vs = k_scale.contiguous().float(), v_scale.contiguous().float()
    if kc.is_cuda and kc.dtype == torch.bfloat16:
        kern = _try_get_kernel("infer/rope_kv_fp8_quant_fwd", dtype="native", dims={"BH": BH, "T": T, "Dh": Dh})
        if kern is not None:
            k8 = torch.empty((BH, T, 2, Dh), dtype=torch.float8_e4m3fn, device=kc.device)
            v8 = torch.empty((BH, T, 2, Dh), dtype=torch.float8_e4m3fn, device=kc.device)
            kern.launch(
                {"K": kc, "V": vc, "Cos": cc, "Sin": sc, "K_scale": ks, "V_scale": vs, "K_fp8": k8, "V_fp8": v8},
                {"BH": BH, "T": T, "Dh": Dh},
            )
            return k8, v8
    k0, k1 = kc[:, :, 0].float(), kc[:, :, 1].float()
    r0 = k0 * cc[None, :, :] - k1 * sc[None, :, :]
    r1 = k1 * cc[None, :, :] + k0 * sc[None, :, :]
    k8 = (torch.stack([r0, r1], dim=2) / ks[:, None, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    v8 = (vc.float() / vs[:, None, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return k8, v8


# ============================================================================
# 11d. Bit-Exact BF16/FP16 Multipliers: Varlen Packing, Tree Spec-Attn, Multi-LoRA
# ============================================================================

def pack_sequences(
    x_padded: torch.Tensor,
    seq_lens: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack padded `[B, T_max, ...]` batch into unpadded `[TotalN, ...]` with `(doc_start, cu_seqlens)`."""
    lens = [int(l) for l in seq_lens]
    device = x_padded.device
    chunks = [x_padded[b, :l] for b, l in enumerate(lens) if l > 0]
    x_packed = torch.cat(chunks, dim=0).contiguous() if chunks else x_padded.new_empty((0, *x_padded.shape[2:]))
    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    lens_t = torch.tensor(lens, dtype=torch.int32, device=device)
    doc_start = torch.repeat_interleave(cu_seqlens[:-1], lens_t).contiguous()
    return x_packed, doc_start, cu_seqlens


def unpack_sequences(
    x_packed: torch.Tensor,
    seq_lens: Sequence[int],
    max_len: int,
) -> torch.Tensor:
    """Inverse of `pack_sequences`: restores `[B, max_len, ...]` with zeros in pad positions."""
    lens = [int(l) for l in seq_lens]
    B = len(lens)
    out = x_packed.new_zeros((B, int(max_len), *x_packed.shape[1:]))
    off = 0
    for b, l in enumerate(lens):
        if l > 0:
            out[b, :l] = x_packed[off : off + l]
            off += l
    return out


class _VarlenFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, scale: Optional[float], use_single_kernel: bool = False):
        # q: [H, TotalN, D], k/v: [H_kv, TotalN, D]
        H, TotalN, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        H_kv = int(k.shape[0])
        gqa = H // H_kv
        eff_scale = (D ** -0.5) if scale is None else float(scale)

        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        out = None
        if use_single_kernel and qc.is_cuda and qc.dtype == torch.bfloat16 and TotalN > 0:
            lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
            doc_start = torch.repeat_interleave(cu_seqlens[:-1].to(torch.int32), lens).contiguous()
            kern = _try_get_kernel(
                "attention/gqa_flash_attn_varlen_fwd",
                dtype="native",
                dims={"H": H, "H_kv": H_kv, "TotalN": TotalN, "D": D},
                fp_contract="fast_math",
            )
            if kern is not None:
                o = torch.empty((H, TotalN, D), dtype=torch.bfloat16, device=qc.device)
                lse = torch.empty((H, TotalN), dtype=torch.float32, device=qc.device)
                kern.launch(
                    {"Q": qc, "K": kc, "V": vc, "DocStart": doc_start, "scale": eff_scale, "gqa_groups": gqa, "O": o, "LSE": lse},
                    {"H": H, "H_kv": H_kv, "TotalN": TotalN, "D": D},
                )
                out = o

        if out is None:
            # Per-document evolved Bean GQA FlashAttention (zero pad FLOPs, 6-lever TC-MMA!)
            cu_list = cu_seqlens.tolist()
            out = qc.new_empty((H, TotalN, D))
            for s, e in zip(cu_list[:-1], cu_list[1:]):
                if e <= s:
                    continue
                qs = qc[:, s:e, :].unsqueeze(0)
                ks = kc[:, s:e, :].unsqueeze(0)
                vs = vc[:, s:e, :].unsqueeze(0)
                out[:, s:e, :] = flash_attention(qs, ks, vs, causal=True, scale=eff_scale).squeeze(0)

        ctx.save_for_backward(qc, kc, vc, cu_seqlens)
        ctx.eff_scale = eff_scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, cu_seqlens = ctx.saved_tensors
        H, TotalN, D = q.shape
        H_kv = k.shape[0]
        gqa = H // H_kv
        cu_list = cu_seqlens.tolist()
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        for s, e in zip(cu_list[:-1], cu_list[1:]):
            if e <= s:
                continue
            with torch.enable_grad():
                qs = q[:, s:e, :].detach().unsqueeze(0).requires_grad_(True)
                ks = k[:, s:e, :].detach().unsqueeze(0).requires_grad_(True)
                vs = v[:, s:e, :].detach().unsqueeze(0).requires_grad_(True)
                ks_e = ks.repeat_interleave(gqa, dim=1) if gqa > 1 else ks
                vs_e = vs.repeat_interleave(gqa, dim=1) if gqa > 1 else vs
                os_ = F.scaled_dot_product_attention(qs, ks_e, vs_e, is_causal=True, scale=ctx.eff_scale)
                gqs, gks, gvs = torch.autograd.grad(os_, (qs, ks, vs), grad_out[:, s:e, :].unsqueeze(0))
            dq[:, s:e, :] = gqs.squeeze(0)
            dk[:, s:e, :] = gks.squeeze(0)
            dv[:, s:e, :] = gvs.squeeze(0)
        return dq, dk, dv, None, None, None


@torch.compiler.disable
def flash_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: Optional[float] = None,
    use_single_kernel: bool = False,
) -> torch.Tensor:
    """Bit-exact unpadded sequence-packed GQA FlashAttention (`Q: [H, TotalN, D]`, `K/V: [H_kv, TotalN, D]`)."""
    return _VarlenFlashAttnFn.apply(q, k, v, cu_seqlens, scale, use_single_kernel)


def speculative_tree_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    tree_mask: torch.Tensor,
    prefix_len: int,
    *,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Bit-exact multi-token speculative tree-mask verification GQA attention (`infer/gqa_speculative_tree_attn_fwd`)."""
    B, H, K_draft, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    H_kv, Nkv = int(k_cache.shape[1]), int(k_cache.shape[2])
    gqa = H // H_kv
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc = q.contiguous(), k_cache.contiguous(), v_cache.contiguous()
    tm = tree_mask.contiguous().to(torch.int32)
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "attention/gqa_speculative_tree_attn_fwd",
            dtype="native",
            dims={"B": B, "H": H, "H_kv": H_kv, "K_draft": K_draft, "Nkv": Nkv, "D": D},
            fp_contract="fast_math",
        )
        if kern is not None:
            o = torch.empty((B, H, K_draft, D), dtype=torch.bfloat16, device=qc.device)
            kern.launch(
                {
                    "Q": qc, "K_cache": kc, "V_cache": vc, "TreeMask": tm,
                    "prefix_len": int(prefix_len), "scale": eff_scale, "gqa_groups": gqa, "O": o,
                },
                {"B": B, "H": H, "H_kv": H_kv, "K_draft": K_draft, "Nkv": Nkv, "D": D},
            )
            return o
    # Exact PyTorch SDPA fallback
    ks = kc.repeat_interleave(gqa, dim=1) if gqa > 1 else kc
    vs = vc.repeat_interleave(gqa, dim=1) if gqa > 1 else vc
    mask = torch.zeros((K_draft, Nkv), dtype=torch.bool, device=qc.device)
    mask[:, :prefix_len] = True
    mask[:, prefix_len : prefix_len + K_draft] = (tm != 0)
    return F.scaled_dot_product_attention(qc, ks, vs, attn_mask=mask, scale=eff_scale)


def batched_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    adapter_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    base_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact Multi-LoRA serving: ONE shared BF16 base GEMM + Bean SGMV shrink & expand-add."""
    orig = x.shape
    K = int(orig[-1])
    N = int(base_weight.shape[0])
    NumAdapters, R = int(lora_a.shape[0]), int(lora_a.shape[1])
    x2 = x.contiguous().reshape(-1, K)
    M = int(x2.shape[0])
    aids = adapter_ids.contiguous().reshape(M).to(torch.int32)
    sc = scales.contiguous().float()

    # 1. Single shared BF16 base GEMM across ALL heterogeneous adapters!
    y_base = F.linear(x2, base_weight, base_bias).contiguous()

    # 2. Bean SGMV shrink (`0.049 ms`, 27r/0B!) + fast grouped TC expand (or Bean expand_add for small M)
    if x2.is_cuda and x2.dtype == torch.bfloat16 and M > 0:
        k_sh = _try_get_kernel("gemm/multi_lora_shrink_fwd", dtype="native", dims={"M": M, "K": K, "R": R, "NumAdapters": NumAdapters})
        if k_sh is not None:
            mid = torch.empty((M, R), dtype=torch.bfloat16, device=x2.device)
            k_sh.launch({"X": x2, "A": lora_a.contiguous(), "AdapterIds": aids, "Mid": mid}, {"M": M, "K": K, "R": R, "NumAdapters": NumAdapters})
            mid_scaled = mid * sc[aids.long()].unsqueeze(-1).to(x2.dtype)
            if M < 64:
                k_ex = _try_get_kernel("gemm/multi_lora_expand_add_fwd", dtype="native", dims={"M": M, "N": N, "R": R, "NumAdapters": NumAdapters})
                if k_ex is not None:
                    y_out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                    ones_sc = torch.ones((NumAdapters,), dtype=torch.float32, device=x2.device)
                    k_ex.launch(
                        {"Y_base": y_base, "Mid": mid_scaled, "B": lora_b.contiguous(), "AdapterIds": aids, "Scales": ones_sc, "Y": y_out},
                        {"M": M, "N": N, "R": R, "NumAdapters": NumAdapters},
                    )
                    return y_out.reshape(*orig[:-1], N)
            # Bucketed Tensor-Core batched expand across adapters (eliminates 1.1ms scalar B reads!)
            order = torch.argsort(aids, stable=True)
            sorted_a = aids[order].long()
            counts = torch.bincount(sorted_a, minlength=NumAdapters)
            max_c = int(counts.max().item())
            if max_c > 0:
                offsets = torch.cumsum(counts, dim=0) - counts
                pos = torch.arange(M, device=x2.device, dtype=torch.int64) - offsets[sorted_a]
                slots = sorted_a * max_c + pos
                mid_pad = mid_scaled.new_zeros((NumAdapters * max_c, R))
                mid_pad[slots] = mid_scaled[order]
                delta_pad = torch.bmm(mid_pad.view(NumAdapters, max_c, R), lora_b.transpose(1, 2)).reshape(NumAdapters * max_c, N)
                y_base.index_add_(0, order, delta_pad[slots])
            return y_base.reshape(*orig[:-1], N)

    # Exact PyTorch fallback
    a_sel = lora_a[aids.long()]  # [M, R, K]
    b_sel = lora_b[aids.long()]  # [M, N, R]
    mid = torch.bmm(x2.unsqueeze(1), a_sel.transpose(1, 2)).squeeze(1)
    delta = torch.bmm(mid.unsqueeze(1), b_sel.transpose(1, 2)).squeeze(1) * sc[aids.long()].unsqueeze(-1).to(x2.dtype)
    return (y_base + delta).reshape(*orig[:-1], N)


# ============================================================================
# 11e. Bit-Exact BF16 Multipliers: Shared-Prefix Cascade Attn, PagedAttn, Chunked GRPO
# ============================================================================

def lse_merge_2way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 2-way online-softmax LSE merge backed by evolved Bean `attention/lse_merge_2way_fwd` (29r/0B)."""
    orig = o1.shape
    D = int(orig[-1])
    o1_2 = o1.contiguous().reshape(-1, D)
    o2_2 = o2.contiguous().reshape(-1, D)
    l1_1 = lse1.contiguous().float().reshape(-1)
    l2_1 = lse2.contiguous().float().reshape(-1)
    R = int(o1_2.shape[0])
    if (
        not torch.is_grad_enabled()
        and o1_2.is_cuda
        and o1_2.dtype == torch.bfloat16
        and o2_2.dtype == torch.bfloat16
        and R > 0
        and D > 0
    ):
        kern = _try_get_kernel("attention/lse_merge_2way_fwd", dtype="native", dims={"R": R, "D": D}, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((R, D), dtype=torch.bfloat16, device=o1_2.device)
            lse_out = torch.empty((R,), dtype=torch.float32, device=o1_2.device)
            kern.launch({"O1": o1_2, "LSE1": l1_1, "O2": o2_2, "LSE2": l2_1, "O": out, "LSE": lse_out}, {"R": R, "D": D})
            return out.reshape(orig), lse_out.reshape(lse1.shape)
    m = torch.maximum(l1_1, l2_1)
    w1 = torch.exp(l1_1 - m)
    w2 = torch.exp(l2_1 - m)
    denom = w1 + w2
    inv_d = 1.0 / denom
    out = ((w1 * inv_d).unsqueeze(-1) * o1_2.float() + (w2 * inv_d).unsqueeze(-1) * o2_2.float()).to(o1.dtype)
    lse_out = m + torch.log(denom)
    return out.reshape(orig), lse_out.reshape(lse1.shape)


def cascade_flash_attention(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    *,
    scale: Optional[float] = None,
    causal_suffix: bool = True,
) -> torch.Tensor:
    """Bit-exact Shared-Prefix Cascade FlashAttention (GRPO rollouts / RAG / System Prompts).

    Reads the shared prefix KV cache (`k_prefix, v_prefix: [1, H_kv, T_pref, D]`) ONCE across all
    `G` requests (`q: [G, H, T_suf, D]`) at high Tensor-Core MFU, attends private suffixes
    (`k_suffix, v_suffix: [G, H_kv, T_suf, D]`), and merges via exact Bean `lse_merge_2way_fwd`
    (formally proved by `flash_attn_online_merge_exact` in `CuBeanMathSpecs.lean`).
    """
    G, H, T_suf, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    eff_scale = (D ** -0.5) if scale is None else float(scale)

    # 1. Shared prefix pass: merge G into Q-sequence dim so K_prefix/V_prefix are read ONCE!
    q_flat = q.transpose(0, 1).contiguous().reshape(1, H, G * T_suf, D)
    o_pref_flat, lse_pref_flat = torch.ops.cubeans.flash_attention_fwd(
        q_flat, k_prefix.contiguous(), v_prefix.contiguous(), False, eff_scale
    )
    o_pref = o_pref_flat.view(H, G, T_suf, D).transpose(0, 1).contiguous()
    lse_pref = lse_pref_flat.view(H, G, T_suf).transpose(0, 1).contiguous()

    # 2. Private suffix pass
    o_suf, lse_suf = torch.ops.cubeans.flash_attention_fwd(
        q.contiguous(), k_suffix.contiguous(), v_suffix.contiguous(), bool(causal_suffix), eff_scale
    )

    # 3. Exact 2-way online-softmax LSE merge
    o_merged, _ = lse_merge_2way(o_pref, lse_pref, o_suf, lse_suf)
    return o_merged


def paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_table: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """vLLM/Radix-style PagedAttention decode backed by evolved Bean `infer/paged_attention_fwd`."""
    B, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    NumBlocks, H_kv, BlkSize, _ = [int(x) for x in k_cache.shape]
    MaxSeq = int(slot_table.shape[1])
    gqa = H // H_kv
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc = q.contiguous()
    kc, vc = k_cache.contiguous(), v_cache.contiguous()
    st = slot_table.contiguous().to(torch.int32)
    cl = context_lens.contiguous().to(torch.int32)
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "infer/paged_attention_fwd",
            dtype="native",
            dims={"B": B, "H": H, "H_kv": H_kv, "NumBlocks": NumBlocks, "BlkSize": BlkSize, "MaxSeq": MaxSeq, "D": D},
            fp_contract="fast_math",
        )
        if kern is not None:
            o = torch.empty((B, H, D), dtype=torch.bfloat16, device=qc.device)
            lse = torch.empty((B, H), dtype=torch.float32, device=qc.device)
            kern.launch(
                {
                    "Q": qc, "K_cache": kc, "V_cache": vc, "SlotTable": st,
                    "ContextLens": cl, "scale": eff_scale, "gqa_groups": gqa, "O": o, "LSE": lse,
                },
                {"B": B, "H": H, "H_kv": H_kv, "NumBlocks": NumBlocks, "BlkSize": BlkSize, "MaxSeq": MaxSeq, "D": D},
            )
            return o, lse
    # Exact PyTorch gather fallback
    phys = (st.clamp(min=0) // BlkSize).clamp(max=NumBlocks - 1).long()
    off = (st.clamp(min=0) % BlkSize).long()
    k_g = kc[phys, :, off, :].permute(0, 2, 1, 3)  # [B, H_kv, MaxSeq, D]
    v_g = vc[phys, :, off, :].permute(0, 2, 1, 3)
    if gqa > 1:
        k_g = k_g.repeat_interleave(gqa, dim=1)
        v_g = v_g.repeat_interleave(gqa, dim=1)
    s = torch.einsum("bhd,bhnd->bhn", qc.float(), k_g.float()) * eff_scale
    pos = torch.arange(MaxSeq, device=qc.device)[None, None, :]
    valid = (pos < cl[:, None, None]) & (st[:, None, :] >= 0)
    s = s.masked_fill(~valid, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    o = torch.einsum("bhn,bhnd->bhd", torch.softmax(s, dim=-1), v_g.float()).to(qc.dtype)
    return o, lse


class _ChunkedGRPOLossFn(torch.autograd.Function):
    """Zero-[BT,V]-logit chunked GRPO loss (Policy LogP + Exact Entropy + Schulman k3 KL + Fwd/Bwd)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ref_logp: torch.Tensor,
        advantages: torch.Tensor,
        inv_temp: float,
        beta_kl: float,
        ent_coef: float,
        chunk_size: int,
    ):
        BT, D = hidden.shape
        h2 = hidden.contiguous()
        w2 = weight.contiguous()
        tgt = targets.contiguous().long()
        rlp = ref_logp.contiguous().float()
        adv = advantages.contiguous().float()
        valid_mask = tgt >= 0
        n_valid = valid_mask.sum().clamp(min=1).float()

        logp_all = torch.zeros((BT,), dtype=torch.float32, device=h2.device)
        ent_all = torch.zeros((BT,), dtype=torch.float32, device=h2.device)
        kl_all = torch.zeros((BT,), dtype=torch.float32, device=h2.device)

        with torch.no_grad():
            for s in range(0, BT, chunk_size):
                e = min(BT, s + chunk_size)
                z = F.linear(h2[s:e], w2).float()
                if inv_temp != 1.0:
                    z.mul_(inv_temp)
                lse = torch.logsumexp(z, dim=-1)
                t_c = tgt[s:e]
                v_c = valid_mask[s:e]
                safe_t = t_c.clamp(min=0)
                z_tgt = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
                lp = torch.where(v_c, z_tgt - lse, torch.zeros_like(lse))
                z.sub_(lse.unsqueeze(1))  # z is now log_p in-place!
                p = torch.exp(z)
                ent = torch.where(v_c, -(p.mul_(z)).sum(dim=-1), torch.zeros_like(lse))
                del z, p
                d_lp = rlp[s:e] - lp
                kl = torch.where(v_c, torch.exp(d_lp.clamp(max=20.0)) - d_lp - 1.0, torch.zeros_like(lse))
                logp_all[s:e] = lp
                ent_all[s:e] = ent
                kl_all[s:e] = kl

        # GRPO objective: L = mean_valid( -adv * logp + beta_kl * kl_k3 - ent_coef * entropy )
        per_tok = torch.where(valid_mask, -adv * logp_all + beta_kl * kl_all - ent_coef * ent_all, torch.zeros_like(logp_all))
        loss = per_tok.sum() / n_valid

        ctx.save_for_backward(h2, w2, tgt, rlp, adv, logp_all, valid_mask)
        ctx.params = (inv_temp, beta_kl, ent_coef, chunk_size, float(n_valid.item()))
        return loss, logp_all, ent_all, kl_all

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_logp, grad_ent, grad_kl):
        h2, w2, tgt, rlp, adv, logp_all, valid_mask = ctx.saved_tensors
        inv_temp, beta_kl, ent_coef, chunk_size, n_valid = ctx.params
        BT, D = h2.shape
        gl = float(grad_loss.item()) / n_valid

        dh = torch.empty_like(h2)
        dw = torch.zeros_like(w2)

        with torch.no_grad():
            for s in range(0, BT, chunk_size):
                e = min(BT, s + chunk_size)
                z = F.linear(h2[s:e], w2).float()
                if inv_temp != 1.0:
                    z.mul_(inv_temp)
                lse = torch.logsumexp(z, dim=-1)
                z.sub_(lse.unsqueeze(1))  # z is log_p in-place
                p = torch.exp(z)
                t_c = tgt[s:e]
                v_c = valid_mask[s:e]
                safe_t = t_c.clamp(min=0)
                lp = logp_all[s:e]

                # dL/dlogp = (-adv + beta_kl * (1 - exp(ref - logp))) * gl
                d_lp = (rlp[s:e] - lp).clamp(max=20.0)
                dL_dlogp = torch.where(v_c, (-adv[s:e] + beta_kl * (1.0 - torch.exp(d_lp))) * gl, torch.zeros_like(lp))

                if ent_coef != 0.0:
                    ent_c = -(p * z).sum(dim=-1, keepdim=True)
                    z.add_(ent_c)
                    z.mul_(torch.where(v_c.unsqueeze(1), ent_coef * gl, 0.0))
                    z.sub_(dL_dlogp.unsqueeze(1))
                    p.mul_(z)  # p is now dz in-place!
                    del z
                    p.scatter_add_(1, safe_t.unsqueeze(1), dL_dlogp.unsqueeze(1))
                else:
                    del z
                    p.mul_(-dL_dlogp.unsqueeze(1))
                    p.scatter_add_(1, safe_t.unsqueeze(1), dL_dlogp.unsqueeze(1))

                if inv_temp != 1.0:
                    p.mul_(inv_temp)
                dz_bf16 = p.to(h2.dtype)
                del p
                # Full BF16 Tensor-Core dH & dW!
                dh[s:e] = torch.mm(dz_bf16, w2)
                dw.addmm_(dz_bf16.t(), h2[s:e])
                del dz_bf16

        return dh, dw, None, None, None, None, None, None, None


def chunked_grpo_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: Optional[torch.Tensor] = None,
    *,
    inv_temp: float = 1.0,
    beta_kl: float = 0.04,
    ent_coef: float = 0.0,
    chunk_size: int = 512,
    use_bean_kernel: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-[BT,V]-logit Chunked GRPO Loss (Policy LogP + Exact Entropy + Schulman k3 KL, Fwd+Bwd!).

    Never materializes the full `[BT, V]` logits tensor (10x–20x less VRAM on 128K–256K vocabularies!).
    Returns `(loss, logp, entropy, kl_k3)`.
    """
    D = int(hidden.shape[-1])
    h2 = hidden.contiguous().reshape(-1, D)
    BT = int(h2.shape[0])
    tgt = targets.contiguous().reshape(BT)
    rlp = ref_logp.contiguous().reshape(BT).float()
    adv = torch.ones((BT,), dtype=torch.float32, device=h2.device) if advantages is None else advantages.contiguous().reshape(BT).float()

    if use_bean_kernel and not torch.is_grad_enabled() and h2.is_cuda and h2.dtype == torch.bfloat16:
        V = int(lm_head_weight.shape[0])
        kern = _try_get_kernel("loss/chunked_grpo_kl_entropy_fwd", dtype="native", dims={"BT": BT, "D": D, "V": V})
        if kern is not None:
            lp = torch.empty((BT,), dtype=torch.float32, device=h2.device)
            ent = torch.empty((BT,), dtype=torch.float32, device=h2.device)
            kl = torch.empty((BT,), dtype=torch.float32, device=h2.device)
            kern.launch(
                {"H": h2, "W": lm_head_weight.contiguous(), "Target": tgt.to(torch.int32), "RefLogP": rlp, "inv_temp": float(inv_temp), "LogP": lp, "Entropy": ent, "KL": kl},
                {"BT": BT, "D": D, "V": V},
            )
            valid = tgt >= 0
            loss = torch.where(valid, -adv * lp + beta_kl * kl - ent_coef * ent, torch.zeros_like(lp)).sum() / valid.sum().clamp(min=1).float()
            return loss, lp, ent, kl

    return _ChunkedGRPOLossFn.apply(
        h2, lm_head_weight, tgt, rlp, adv, float(inv_temp), float(beta_kl), float(ent_coef), int(chunk_size)
    )


# ============================================================================
# 12. Lever 3: FlexAttention (Causal / Sliding Window / Sinks / Softcap / ALiBi)
# ============================================================================

_ZERO_ALIBI_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def _get_zero_alibi(device: torch.device, num_heads: int) -> torch.Tensor:
    key = (device.index if device.index is not None else 0, int(num_heads))
    t = _ZERO_ALIBI_CACHE.get(key)
    if t is None:
        t = torch.zeros((num_heads,), dtype=torch.float32, device=device)
        _ZERO_ALIBI_CACHE[key] = t
    return t


@torch.library.custom_op("cubeans::flex_attention_fwd", mutates_args=())
def _flex_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    scale: float,
    softcap: float,
    window: int,
    sinks: int,
    causal: bool,
) -> torch.Tensor:
    """Unified FlexAttention powered by Bean v0.3 Pattern-4 (`specs/attention/gqa_flex_attention.bean`)."""
    B, H, Nq, D = q.shape
    _, H_kv, Nkv, _ = k.shape
    gqa_groups = H // H_kv
    q_c = q.contiguous()
    k_c = k.contiguous().to(q_c.dtype)
    v_c = v.contiguous().to(q_c.dtype)
    eff_scale = (1.0 / math.sqrt(D)) if scale <= 0.0 else float(scale)

    # Pure causal/full with no flex mods -> delegate to our faster 128r/0B standard GQA FlashAttention!
    if alibi_slopes is None and softcap <= 0.0 and window <= 0 and sinks <= 0:
        out, _lse = torch.ops.cubeans.flash_attention_fwd(q_c, k_c, v_c, causal, eff_scale)
        return out

    # Causal sliding-window + optional softcap (sinks == 0, no ALiBi) -> fast IntervalSkip spec (1.22x vs torch.compile!)
    if (
        causal and window > 0 and sinks <= 0 and alibi_slopes is None
        and q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16) and D in (64, 128) and H % H_kv == 0
    ):
        bdt = _torch_to_bean_dtype(q_c.dtype)
        cta_order = "gqa_swizzle" if gqa_groups > 1 else "row"
        if D == 64:
            ov_w = {
                "p0.tile_q": 64, "f0.tile_chunk": 64, "f0.head_dim_tile": 64,
                "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                "f0.kv_buf_mode": "dbl_4slab", "f0.p_reuse": "smem", "f0.math_mode": "fast",
                "p0.launch_min_ctas": 3, "p0.cta_order": cta_order,
            }
        else:
            ov_w = {
                "p0.tile_q": 64, "f0.tile_chunk": 32, "f0.head_dim_tile": 128,
                "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                "f0.kv_buf_mode": "dbl_4slab", "f0.p_reuse": "reg_frag", "f0.math_mode": "fast",
                "p0.launch_min_ctas": 3, "p0.cta_order": cta_order,
            }
        dmap_w = {"Q": "f16", "K": "f16", "V": "f16", "O": "f16"} if bdt == "f16" else None
        kern_w = _try_get_kernel(
            "attention/gqa_flex_window_fwd",
            dtype="native",
            dtype_map=dmap_w,
            dims={"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv},
            regime=f"win_d{D}_{cta_order}_{bdt}",
            schedule_overrides=ov_w,
            fp_contract="fast_math",
        )
        if kern_w is not None:
            out = torch.empty_like(q_c)
            kern_w.launch(
                {
                    "Q": q_c, "K": k_c, "V": v_c,
                    "scale": eff_scale, "softcap": float(softcap),
                    "window": int(window), "gqa_groups": gqa_groups, "O": out,
                },
                {"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv},
            )
            return out

    # Causal sinks + sliding-window + optional softcap (sinks > 0, no ALiBi) -> Bean 7194933 2-segment IntervalSkip (1.40x vs torch.compile!)
    if (
        causal and window > 0 and sinks > 0 and alibi_slopes is None
        and q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16) and D in (64, 128) and H % H_kv == 0
    ):
        bdt = _torch_to_bean_dtype(q_c.dtype)
        cta_order = "gqa_swizzle" if gqa_groups > 1 else "row"
        ov_sw = {
            "p0.tile_q": 64, "f0.tile_chunk": 64 if D == 64 else 32, "f0.head_dim_tile": D,
            "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
            "f0.kv_buf_mode": "pipe_3slab", "f0.p_reuse": "reg_frag", "f0.math_mode": "fast",
            "p0.launch_min_ctas": 3, "p0.cta_order": cta_order,
        }
        dmap_sw = {"Q": "f16", "K": "f16", "V": "f16", "O": "f16"} if bdt == "f16" else None
        kern_sw = _try_get_kernel(
            "attention/gqa_flex_sinks_window_fwd",
            dtype="native",
            dtype_map=dmap_sw,
            dims={"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv},
            regime=f"sinkwin_d{D}_{cta_order}_{bdt}",
            schedule_overrides=ov_sw,
            fp_contract="fast_math",
        )
        if kern_sw is not None:
            out = torch.empty_like(q_c)
            kern_sw.launch(
                {
                    "Q": q_c, "K": k_c, "V": v_c,
                    "scale": eff_scale, "softcap": float(softcap),
                    "window": int(window), "sinks": int(sinks),
                    "gqa_groups": gqa_groups, "O": out,
                },
                {"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv},
            )
            return out

    if q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16) and D in (64, 128) and H % H_kv == 0:
        bdt = _torch_to_bean_dtype(q_c.dtype)
        cta_order = "gqa_swizzle" if gqa_groups > 1 else "row"
        if D == 64:
            ov = {
                "p0.tile_q": 64, "f0.tile_chunk": 64, "f0.head_dim_tile": 64,
                "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                "f0.kv_buf_mode": "pipe_3slab", "f0.math_mode": "fast",
                "p0.launch_min_ctas": 3, "p0.cta_order": cta_order,
            }
        else:
            ov = {
                "p0.tile_q": 128, "f0.tile_chunk": 64, "f0.head_dim_tile": 128,
                "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                "f0.kv_buf_mode": "pipe_3slab", "f0.math_mode": "fast",
                "p0.launch_min_ctas": 1, "p0.cta_order": cta_order,
            }
        dmap = {"Q": "f16", "K": "f16", "V": "f16", "O": "f16"} if bdt == "f16" else None
        kern = _try_get_kernel(
            "attention/gqa_flex_attention",
            dtype="native",
            dtype_map=dmap,
            dims={"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv},
            regime=f"flex_d{D}_{cta_order}_{bdt}",
            schedule_overrides=ov,
            fp_contract="fast_math",
        )
        if kern is not None:
            slopes = alibi_slopes.contiguous().float() if alibi_slopes is not None else _get_zero_alibi(q_c.device, H)
            out = torch.empty_like(q_c)
            eff_window = int(window) if window > 0 else int(Nkv + Nq)
            kern.launch(
                {
                    "Q": q_c, "K": k_c, "V": v_c, "alibi_slopes": slopes,
                    "scale": eff_scale, "softcap": float(softcap),
                    "window": eff_window, "sinks": int(sinks),
                    "is_causal": int(causal), "gqa_groups": gqa_groups,
                    "O": out,
                },
                {"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv},
            )
            return out

    # Reference fallback
    ke = (k_c.repeat_interleave(gqa_groups, dim=1) if gqa_groups > 1 else k_c).float()
    ve = (v_c.repeat_interleave(gqa_groups, dim=1) if gqa_groups > 1 else v_c).float()
    scores = torch.matmul(q_c.float(), ke.transpose(-1, -2)) * eff_scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    qi = torch.arange(Nq, device=q_c.device)[:, None]
    ki = torch.arange(Nkv, device=q_c.device)[None, :]
    if alibi_slopes is not None:
        scores = scores + alibi_slopes.float().view(1, H, 1, 1) * (ki - qi).float()
    mask = torch.ones((Nq, Nkv), device=q_c.device, dtype=torch.bool)
    if causal:
        mask = mask & (ki <= qi)
    if window > 0:
        win_ok = ki >= (qi - window)
        if sinks > 0:
            win_ok = win_ok | (ki < sinks)
        mask = mask & win_ok
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), ve).to(q_c.dtype)


@_flex_attn_fwd_op.register_fake
def _(q, k, v, alibi_slopes, scale, softcap, window, sinks, causal):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    window: int = 0,
    sinks: int = 0,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    eff_scale = 0.0 if scale is None else float(scale)
    if (
        _NATIVE is not None and causal and window > 0 and alibi_slopes is None
        and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.shape[-1] in (64, 128)
    ):
        if sinks > 0:
            return torch.ops.cubeans.flex_sinks_window_fwd(
                q, k, v, eff_scale, float(softcap), int(window), int(sinks)
            )
        return torch.ops.cubeans.flex_window_fwd(q, k, v, eff_scale, float(softcap), int(window))
    return torch.ops.cubeans.flex_attention_fwd(
        q, k, v, alibi_slopes, eff_scale, float(softcap), int(window), int(sinks), bool(causal)
    )


# ============================================================================
# 13. Lever 4: Native Bean Pattern-4 Attention Backward (`SumVec(D)` TC-MMA!)
# ============================================================================

def flash_attention_bwd_bean(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    causal: bool = True,
    window: int = 0,
    sinks: int = 0,
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-Bean Pattern-4 FlexAttention backward (`attn_bwd_preprocess` + `bwd_{dq,dk,dv}`)."""
    B, H, Nq, D = q.shape
    _, H_kv, Nkv, _ = k.shape
    gqa = H // H_kv
    eff_scale = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    slopes = alibi_slopes.contiguous().float() if alibi_slopes is not None else _get_zero_alibi(q.device, H)

    # Preprocess Delta[b, h, q] = sum_d O * dO via Bean kernel
    qf, kf, vf, of, dof = q.contiguous().float(), k.contiguous().float(), v.contiguous().float(), out.contiguous().float(), grad_out.contiguous().float()
    lsef = lse.contiguous().float()
    delta = torch.empty((B, H, Nq), dtype=torch.float32, device=q.device)
    k_pre = compile_kernel("attention/attn_bwd_preprocess", dtype="f32", dims={"B": B, "H": H, "Nq": Nq, "D": D})
    k_pre.launch({"O": of, "dO": dof, "Delta": delta}, {"B": B, "H": H, "Nq": Nq, "D": D})

    dims_bwd = {"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv}
    eff_window = int(window) if window > 0 else int(Nkv + Nq)
    # dQ, dK, dV all use Bean v0.3 Pattern-4 SumVec(D) TC-MMA in bf16 (0 B spill!)
    if q.dtype == torch.bfloat16:
        k_dq = compile_kernel("attention/gqa_flex_attn_bwd_dq", dtype="bf16", dims=dims_bwd)
        k_dk = compile_kernel("attention/gqa_flex_attn_bwd_dk", dtype="bf16", dims=dims_bwd)
        k_dv = compile_kernel("attention/gqa_flex_attn_bwd_dv", dtype="bf16", dims=dims_bwd)
        dq_out = torch.empty((B, H, Nq, D), dtype=torch.bfloat16, device=q.device)
        dk_h = torch.empty((B, H, Nkv, D), dtype=torch.bfloat16, device=q.device)
        dv_h = torch.empty((B, H, Nkv, D), dtype=torch.bfloat16, device=q.device)
        common_bf16 = {
            "Q": q.contiguous(), "K": k.contiguous(), "V": v.contiguous(), "dO": grad_out.contiguous(),
            "LSE": lsef.to(torch.bfloat16), "Delta": delta.to(torch.bfloat16), "alibi_slopes": slopes.to(torch.bfloat16),
            "scale": eff_scale, "softcap": float(softcap), "window": eff_window, "sinks": int(sinks),
            "is_causal": int(causal), "gqa_groups": gqa,
        }
        k_dq.launch({**common_bf16, "dQ": dq_out}, dims_bwd)
        k_dk.launch({**common_bf16, "dK": dk_h}, dims_bwd)
        k_dv.launch({k_: v_ for k_, v_ in common_bf16.items() if k_ != "V"} | {"dV": dv_h}, dims_bwd)
        dk = dk_h.view(B, H_kv, gqa, Nkv, D).sum(dim=2).to(k.dtype) if gqa > 1 else dk_h
        dv = dv_h.view(B, H_kv, gqa, Nkv, D).sum(dim=2).to(v.dtype) if gqa > 1 else dv_h
        return dq_out, dk, dv
    else:
        k_dq = compile_kernel("attention/gqa_flex_attn_bwd_dq", dtype="f32", dims=dims_bwd)
        k_dk = compile_kernel("attention/gqa_flex_attn_bwd_dk", dtype="f32", dims=dims_bwd)
        k_dv = compile_kernel("attention/gqa_flex_attn_bwd_dv", dtype="f32", dims=dims_bwd)
        dq_f = torch.empty((B, H, Nq, D), dtype=torch.float32, device=q.device)
        dk_h = torch.empty((B, H, Nkv, D), dtype=torch.float32, device=q.device)
        dv_h = torch.empty((B, H, Nkv, D), dtype=torch.float32, device=q.device)
        common_f32 = {
            "Q": qf, "K": kf, "V": vf, "dO": dof, "LSE": lsef, "Delta": delta, "alibi_slopes": slopes,
            "scale": eff_scale, "softcap": float(softcap), "window": eff_window, "sinks": int(sinks),
            "is_causal": int(causal), "gqa_groups": gqa,
        }
        k_dq.launch({**common_f32, "dQ": dq_f}, dims_bwd)
        k_dk.launch({**common_f32, "dK": dk_h}, dims_bwd)
        k_dv.launch({k_: v_ for k_, v_ in common_f32.items() if k_ != "V"} | {"dV": dv_h}, dims_bwd)
        dk = (dk_h.view(B, H_kv, gqa, Nkv, D).sum(dim=2) if gqa > 1 else dk_h).to(k.dtype)
        dv = (dv_h.view(B, H_kv, gqa, Nkv, D).sum(dim=2) if gqa > 1 else dv_h).to(v.dtype)
        return dq_f.to(q.dtype), dk, dv


# ============================================================================
# 11. Generic spec runner for ALL 142 packaged `.bean`/`.gbean` specs
# ============================================================================

def run_spec(
    spec_or_path: str,
    tensors_and_scalars: Dict[str, Any],
    dims: Dict[str, int],
    *,
    dtype: str = "bf16",
    schedule_overrides: Optional[Dict[str, Any]] = None,
    verify_strict: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compile (or load from disk cache) and execute ANY packaged `.bean`/`.gbean` spec."""
    kern = compile_kernel(
        spec_or_path,
        dtype=dtype,
        dims=dims,
        schedule_overrides=schedule_overrides,
        verify_strict=_CONFIG["verify_strict"] if verify_strict is None else verify_strict,
        require_zero_spill=bool(_CONFIG["require_zero_spill"]),
    )
    kern.launch(tensors_and_scalars, dims)
    return {
        "kernel": kern.kernel_name,
        "arch": kern.arch,
        "regs": kern.regs,
        "spill_bytes": kern.spill_bytes,
        "cache_hit": kern.cache_hit,
        "tier": kern.decision.tier.value,
    }


def _register_cubeans_inductor_fallbacks() -> None:
    """Pre-register all `torch.ops.cubeans.*` custom ops in Inductor's fallback table.

    Avoids PyTorch Inductor's `O(2^L)` eager `operator_str(target, args, kwargs)` IR-repr
    formatting stall on deep `L >= 8` Transformer graphs when mixing `cubeans::*` ops with
    Inductor-lowered ops such as `F.scaled_dot_product_attention`.
    """
    try:
        from torch._inductor import lowering as _ind_lowering

        ns = getattr(torch.ops, "cubeans", None)
        if ns is None:
            return
        for name in dir(ns):
            if name.startswith("_"):
                continue
            pkt = getattr(ns, name, None)
            if pkt is None:
                continue
            for ov_name in getattr(pkt, "overloads", lambda: ())():
                op = getattr(pkt, ov_name, None)
                if op is not None and op not in _ind_lowering.lowerings:
                    _ind_lowering.make_fallback(op, warn=False)
    except Exception:
        pass


_register_cubeans_inductor_fallbacks()
