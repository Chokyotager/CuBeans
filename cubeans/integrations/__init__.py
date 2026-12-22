"""Framework integrations: `torch.compile` backend, HuggingFace, Liger drop-in, and vLLM."""

from cubeans.integrations.compile_backend import (
    backend,
    backend_eager,
    backend_min_memory,
    backend_min_memory_eager,
    compile,
)
from cubeans.integrations.huggingface import apply_to_model
from cubeans.integrations.liger_compat import (
    LigerCrossEntropyLoss,
    LigerFusedLinearCrossEntropyLoss,
    LigerGEGLUMLP,
    LigerLayerNorm,
    LigerRMSNorm,
    LigerSwiGLUMLP,
    apply_cubeans_kernel_to_deepseek,
    apply_cubeans_kernel_to_deepseek_v4,
    apply_cubeans_kernel_to_gemma,
    apply_cubeans_kernel_to_llama,
    apply_cubeans_kernel_to_mistral,
    apply_cubeans_kernel_to_qwen2,
    apply_cubeans_kernel_to_qwen3,
    apply_cubeans_kernel_to_qwen3_next,
    apply_cubeans_kernel_to_qwen4,
)
from cubeans.integrations.vllm import get_vllm_custom_ops, patch_vllm_model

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
    "apply_to_model",
    "backend",
    "backend_eager",
    "backend_min_memory",
    "backend_min_memory_eager",
    "compile",
    "get_vllm_custom_ops",
    "patch_vllm_model",
]
