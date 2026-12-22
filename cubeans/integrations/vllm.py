"""vLLM inference integration hooks for CuBeans (RMSNorm, RoPE, SwiGLU, Flash/Paged Attention)."""

from __future__ import annotations

from typing import Any, Dict
import torch
import torch.nn as nn

from cubeans import ops
from cubeans.integrations.huggingface import apply_to_model


def get_vllm_custom_ops() -> Dict[str, Any]:
    """Return a mapping of vLLM custom-op names to CuBeans `torch.ops.cubeans.*` callables."""
    return {
        "rms_norm": ops.rmsnorm,
        "fused_add_rms_norm": ops.residual_rmsnorm,
        "rotary_embedding": ops.rope,
        "silu_and_mul": ops.swiglu,
        "gelu_and_mul": ops.geglu,
        "flash_attention": ops.flash_attention,
    }


def patch_vllm_model(model: nn.Module) -> Dict[str, int]:
    """Patch compatible RMSNorm / SwiGLU / GeGLU layers inside a vLLM model instance."""
    return apply_to_model(model, rms_norm=True, layer_norm=True, swiglu=True, geglu=True)


__all__ = ["get_vllm_custom_ops", "patch_vllm_model"]
