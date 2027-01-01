"""HuggingFace Transformers & generic PyTorch model patching (`cubeans.apply_to_model`)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence
import torch
import torch.nn as nn

from cubeans.nn import AdaptiveLinear, FP8FusedSwiGLUMLP, FP8Linear, GeGLUMLP, LayerNorm, RMSNorm, SwiGLUMLP


_RMSNORM_CLASS_HINTS = (
    "rmsnorm",
    "llamarmsnorm",
    "qwen2rmsnorm",
    "qwen3rmsnorm",
    "mistralrmsnorm",
    "mixtralrmsnorm",
    "gemmarmsnorm",
    "gemma2rmsnorm",
    "deepseekrmsnorm",
    "phirmsnorm",
)

_SWIGLU_MLP_HINTS = (
    "llamamlp",
    "qwen2mlp",
    "qwen3mlp",
    "qwen4mlp",
    "mistralmlp",
    "deepseekmlp",
    "swiglumlp",
    "swiglu",
)

_GEGLU_MLP_HINTS = (
    "gemmamlp",
    "gemma2mlp",
    "geglumlp",
)


def _extract_eps(mod: nn.Module, default: float = 1e-6) -> float:
    for attr in ("variance_epsilon", "eps", "epsilon"):
        val = getattr(mod, attr, None)
        if val is not None:
            return float(val)
    return default


def _is_gemma_rmsnorm(mod: nn.Module) -> bool:
    cname = mod.__class__.__name__.lower()
    return "gemma" in cname and "rmsnorm" in cname


def _wrap_rmsnorm(mod: nn.Module) -> Optional[RMSNorm]:
    if isinstance(mod, getattr(nn, "RMSNorm", ())) and mod.eps is None:
        # PyTorch computes its default epsilon from the input precision.
        return None
    weight = getattr(mod, "weight", None)
    if not isinstance(weight, nn.Parameter) or weight.ndim != 1:
        return None
    offset = 1.0 if _is_gemma_rmsnorm(mod) else float(getattr(mod, "weight_offset", 0.0))
    eps = _extract_eps(mod, 1e-6)
    new_mod = RMSNorm(weight.shape[0], eps=eps, weight_offset=offset, device=weight.device, dtype=weight.dtype)
    new_mod.weight = weight  # Zero-copy parameter sharing!
    return new_mod


def _wrap_layernorm(mod: nn.LayerNorm) -> Optional[LayerNorm]:
    if len(mod.normalized_shape) != 1:
        return None
    D = int(mod.normalized_shape[0])
    new_mod = LayerNorm(D, eps=float(mod.eps), elementwise_affine=bool(mod.elementwise_affine))
    if mod.elementwise_affine:
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
    return new_mod


def _wrap_gated_mlp(mod: nn.Module, kind: str) -> Optional[nn.Module]:
    gp = getattr(mod, "gate_proj", None)
    up = getattr(mod, "up_proj", None)
    dp = getattr(mod, "down_proj", None)
    if not (isinstance(gp, nn.Linear) and isinstance(up, nn.Linear) and isinstance(dp, nn.Linear)):
        return None
    cls = SwiGLUMLP if kind == "swiglu" else GeGLUMLP
    new_mod = cls(gp.in_features, gp.out_features, bias=gp.bias is not None)
    new_mod.gate_proj = gp
    new_mod.up_proj = up
    new_mod.down_proj = dp
    return new_mod


def _wrap_fp8_linear(mod: nn.Linear) -> Optional[AdaptiveLinear]:
    if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
        return None
    return AdaptiveLinear.from_linear(mod, mode="fp8_cached")


def apply_to_model(
    model: nn.Module,
    *,
    rms_norm: bool = True,
    layer_norm: bool = True,
    swiglu: bool = True,
    geglu: bool = True,
    fp8: bool = False,
    fp8_skip_names: Sequence[str] = ("lm_head", "embed", "head", "classifier"),
    inplace: bool = True,
    model_type: Optional[str] = None,
) -> Dict[str, int]:
    """Patch compatible Transformer modules in `model` with CuBeans drop-in layers.

    Works with HuggingFace `transformers` models (Llama, Qwen2/3, Mistral, Gemma/Gemma2, DeepSeek)
    as well as custom PyTorch models using standard naming (`*RMSNorm`, `nn.LayerNorm`, `*MLP` with
    `gate_proj`/`up_proj`/`down_proj`). When `fp8=True`, also patches eligible `nn.Linear` layers
    (excluding `lm_head`/embeddings) to `cubeans.nn.FP8Linear` (`169 TF` on Ada `sm_89`).
    Shares parameter tensors zero-copy so optimizer states stay intact.

    Returns a summary dict of patched module counts.
    """
    _ = model_type
    counts = {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0, "fp8_linear": 0}

    def _patch_children(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            cname = child.__class__.__name__.lower()
            replacement: Optional[nn.Module] = None

            if not child.__class__.__module__.startswith("cubeans."):
                if rms_norm and (
                    any(h in cname for h in _RMSNORM_CLASS_HINTS)
                    or (hasattr(nn, "RMSNorm") and isinstance(child, nn.RMSNorm))
                ):
                    replacement = _wrap_rmsnorm(child)
                    if replacement is not None:
                        counts["rmsnorm"] += 1

                elif layer_norm and isinstance(child, nn.LayerNorm):
                    replacement = _wrap_layernorm(child)
                    if replacement is not None:
                        counts["layernorm"] += 1

                elif swiglu and any(h in cname for h in _SWIGLU_MLP_HINTS):
                    replacement = _wrap_gated_mlp(child, "swiglu")
                    if replacement is not None:
                        if fp8 and isinstance(replacement, SwiGLUMLP):
                            replacement = FP8FusedSwiGLUMLP.from_swiglu_mlp(replacement)
                        counts["swiglu_mlp"] += 1

                elif geglu and any(h in cname for h in _GEGLU_MLP_HINTS):
                    replacement = _wrap_gated_mlp(child, "geglu")
                    if replacement is not None:
                        counts["geglu_mlp"] += 1

                elif fp8 and isinstance(child, nn.Linear):
                    if not any(sk in full_name.lower() for sk in fp8_skip_names):
                        replacement = _wrap_fp8_linear(child)
                        if replacement is not None:
                            counts["fp8_linear"] += 1

            if replacement is not None:
                replacement.training = child.training
                setattr(parent, name, replacement)
                # Recurse into newly wrapped SwiGLUMLP/GeGLUMLP so their gate/up/down linears become FP8!
                if fp8 and isinstance(replacement, (SwiGLUMLP, GeGLUMLP)):
                    _patch_children(replacement, full_name)
            else:
                _patch_children(child, full_name)

    _patch_children(model)
    return counts


__all__ = ["apply_to_model"]
