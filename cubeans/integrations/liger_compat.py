"""Drop-in Liger Kernel compatibility API backed by CuBeans."""

from __future__ import annotations

from typing import Dict, Optional
import torch.nn as nn

from cubeans.integrations.huggingface import apply_to_model
from cubeans.nn import (
    CrossEntropyLoss as LigerCrossEntropyLoss,
    FusedLinearCrossEntropyLoss as LigerFusedLinearCrossEntropyLoss,
    GeGLUMLP as LigerGEGLUMLP,
    LayerNorm as LigerLayerNorm,
    RMSNorm as LigerRMSNorm,
    SwiGLUMLP as LigerSwiGLUMLP,
)


def apply_cubeans_kernel_to_llama(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    """Drop-in equivalent of `liger_kernel.transformers.apply_liger_kernel_to_llama`."""
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="llama")


def apply_cubeans_kernel_to_qwen2(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="qwen2")


def apply_cubeans_kernel_to_mistral(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="mistral")


def apply_cubeans_kernel_to_gemma(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    geglu: bool = True,
) -> Dict[str, int]:
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=False, geglu=geglu, model_type="gemma")


def apply_cubeans_kernel_to_deepseek(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="deepseek")


def apply_cubeans_kernel_to_deepseek_v4(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    """Patch DeepSeek-V3.2 / DeepSeek-V4 models with CuBeans RMSNorm & SwiGLU kernels."""
    return apply_cubeans_kernel_to_deepseek(model, rms_norm=rms_norm, swiglu=swiglu)


def apply_cubeans_kernel_to_qwen3(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    """Patch Qwen3 / Qwen3-MoE models with CuBeans RMSNorm & SwiGLU kernels."""
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="qwen3")


def apply_cubeans_kernel_to_qwen3_next(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    """Patch Qwen3-Next / Qwen3.5 hybrid Gated-DeltaNet models (zero-centered `(1+w)` RMSNorm + SwiGLU)."""
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="gemma")


def apply_cubeans_kernel_to_qwen4(
    model: Optional[nn.Module] = None,
    *,
    rms_norm: bool = True,
    swiglu: bool = True,
) -> Dict[str, int]:
    """Patch Qwen4 (`Qwen4-35B-A3B` hybrid Gated-DeltaNet + QSA + PLE + MoE) models with CuBeans kernels."""
    if model is None:
        return {"rmsnorm": 0, "layernorm": 0, "swiglu_mlp": 0, "geglu_mlp": 0}
    return apply_to_model(model, rms_norm=rms_norm, layer_norm=False, swiglu=swiglu, geglu=False, model_type="gemma")


__all__ = [
    "LigerCrossEntropyLoss",
    "LigerFusedLinearCrossEntropyLoss",
    "LigerGEGLUMLP",
    "LigerLayerNorm",
    "LigerRMSNorm",
    "LigerSwiGLUMLP",
    "apply_cubeans_kernel_to_deepseek",
    "apply_cubeans_kernel_to_deepseek_v4",
    "apply_cubeans_kernel_to_gemma",
    "apply_cubeans_kernel_to_llama",
    "apply_cubeans_kernel_to_mistral",
    "apply_cubeans_kernel_to_qwen2",
    "apply_cubeans_kernel_to_qwen3",
    "apply_cubeans_kernel_to_qwen3_next",
    "apply_cubeans_kernel_to_qwen4",
]
