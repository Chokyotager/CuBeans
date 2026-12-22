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


__all__ = [
    "LigerCrossEntropyLoss",
    "LigerFusedLinearCrossEntropyLoss",
    "LigerGEGLUMLP",
    "LigerLayerNorm",
    "LigerRMSNorm",
    "LigerSwiGLUMLP",
    "apply_cubeans_kernel_to_deepseek",
    "apply_cubeans_kernel_to_gemma",
    "apply_cubeans_kernel_to_llama",
    "apply_cubeans_kernel_to_mistral",
    "apply_cubeans_kernel_to_qwen2",
]
