"""Drop-in PyTorch `nn.Module` layers backed by `cubeans.ops.*` (`torch.ops.cubeans.*`)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from cubeans import ops
from cubeans.nn.sparse import (
    ATTN_SPARSITY_MODES,
    AdaptiveLinear,
    AdaptiveMLP,
    AdaptiveSparseAttention,
    BEAN_SP24_DTYPES,
    BLOCK_MODES,
    FP8FusedSwiGLUMLP,
    GRNScan,
    LINEAR_MODES,
    LM_HEAD_MODES,
    LOSSY_ATTN_MODES,
    LOSSY_BLOCK_MODES,
    LOSSY_LINEAR_MODES,
    LOSSY_MLP_MODES,
    MLP_MODES,
    Mamba2Scan,
    MoDBlock,
    ShortlistLMHead,
    SparseMoE,
    calibrate_model_salience,
    pack_sp24_weight,
    prune_24_magnitude,
    prune_24_wanda,
    run_bean_sp24_linear,
    supports_lowrank,
    supports_mxfp4,
    supports_sparse_24,
    unpack_sp24_dense,
)
from cubeans.nn.bio import (
    AtomBlockPairAttention,
    AtomWindowPairAttention,
    PairformerBlock,
    TriangleAttention,
    TriangleMultiplication,
)
from cubeans.nn.exact import (
    CascadePrefixAttention,
    ChunkedGRPOLoss,
    MultiLoRALinear,
    PagedAttention,
    SpeculativeTreeAttention,
    VarlenFlashAttention,
)
from cubeans.nn.ssm import ChunkedSSDAttention, MLAAbsorbedDecode
from cubeans.nn.frontier import (
    DeepSeekMoE,
    DeepSeekSparseAttention,
    EngramMemory,
    FineGrainedMoE,
    GatedAttention,
    GatedDeltaNet,
    ManifoldHyperConnection,
    PerLayerNgramEmbedding,
    Qwen3NextGatedDeltaNet,
    Qwen4DeltaNet,
    Qwen4MoE,
    QwenSparseAttention,
)


class RMSNorm(nn.Module):
    """Drop-in RMSNorm (supports Gemma `weight_offset=1.0`)."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        weight_offset: float = 0.0,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight_offset = float(weight_offset)
        init_val = 0.0 if weight_offset != 0.0 else 1.0
        self.weight = nn.Parameter(torch.full((self.hidden_size,), init_val, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.rmsnorm(x, self.weight, eps=self.eps, weight_offset=self.weight_offset)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, eps={self.eps}, weight_offset={self.weight_offset}"


class LayerNorm(nn.Module):
    """Drop-in LayerNorm backed by Bean CUDA kernels."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, elementwise_affine: bool = True, device=None, dtype=None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.hidden_size, device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros(self.hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight is not None else torch.ones(self.hidden_size, device=x.device, dtype=x.dtype)
        b = self.bias if self.bias is not None else torch.zeros(self.hidden_size, device=x.device, dtype=x.dtype)
        return ops.layernorm(x, w, b, eps=self.eps)


class ResidualRMSNorm(nn.Module):
    """Fused `(x + residual) -> RMSNorm`, returning `(normed, updated_residual)`."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, weight_offset: float = 0.0, device=None, dtype=None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight_offset = float(weight_offset)
        init_val = 0.0 if weight_offset != 0.0 else 1.0
        self.weight = nn.Parameter(torch.full((self.hidden_size,), init_val, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return ops.residual_rmsnorm(x, residual, self.weight, eps=self.eps, weight_offset=self.weight_offset)


class SwiGLU(nn.Module):
    """Fused SwiGLU activation `silu(gate) * up`."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return ops.swiglu(gate, up)


class GeGLU(nn.Module):
    """Fused GeGLU activation `gelu_tanh(gate) * up`."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return ops.geglu(gate, up)


class SwiGLUMLP(nn.Module):
    """Drop-in Llama/Qwen/Mistral/DeepSeek MLP using fused `cubeans.ops.swiglu`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device=device, dtype=dtype)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(ops.swiglu(self.gate_proj(x), self.up_proj(x)))


class GeGLUMLP(nn.Module):
    """Drop-in Gemma GeGLU MLP using fused `cubeans.ops.geglu`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device=device, dtype=dtype)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(ops.geglu(self.gate_proj(x), self.up_proj(x)))


class RotaryEmbedding(nn.Module):
    """Applies RoPE via `cubeans.ops.rope` (caching `cos`/`sin` tables lazily)."""

    def __init__(self, head_dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        return freqs.cos().to(dtype), freqs.sin().to(dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ):
        if cos is None or sin is None:
            cos, sin = self._cos_sin(q.shape[-2], q.device, q.dtype)
        q_out = ops.rope(q, cos, sin)
        if k is None:
            return q_out
        return q_out, ops.rope(k, cos, sin)


class QKNormRoPE(nn.Module):
    """Fused QK-RMSNorm + RoPE (Qwen3 / Gemma-3 style)."""

    def __init__(self, head_dim: int, eps: float = 1e-6, weight_offset: float = 0.0, device=None, dtype=None):
        super().__init__()
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight_offset = float(weight_offset)
        init_val = 0.0 if weight_offset != 0.0 else 1.0
        self.weight = nn.Parameter(torch.full((self.head_dim,), init_val, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return ops.qknorm_rope(x, self.weight, cos, sin, eps=self.eps, weight_offset=self.weight_offset)


class CrossEntropyLoss(nn.Module):
    """Fused Cross-Entropy with optional label smoothing, Z-loss, and logit softcap."""

    def __init__(
        self,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
        z_loss_weight: float = 0.0,
        softcap: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.reduction = reduction
        self.label_smoothing = float(label_smoothing)
        self.z_loss_weight = float(z_loss_weight)
        self.softcap = float(softcap)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return ops.cross_entropy(
            logits,
            targets,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
            z_loss_weight=self.z_loss_weight,
            softcap=self.softcap,
        )


class FusedLinearCrossEntropyLoss(nn.Module):
    """Compute projection and token loss with at most `chunk_size` rows of logits."""

    def __init__(
        self,
        ignore_index: int = -100,
        reduction: str = "mean",
        z_loss_weight: float = 0.0,
        softcap: float = 0.0,
        *,
        chunk_size: int = 1024,
        fp32_loss: bool = False,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.reduction = reduction
        self.z_loss_weight = float(z_loss_weight)
        self.softcap = float(softcap)
        self.chunk_size = int(chunk_size)
        self.fp32_loss = bool(fp32_loss)

    def forward(self, lm_head_weight: torch.Tensor, hidden_states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return ops.fused_linear_cross_entropy(
            hidden_states,
            lm_head_weight,
            targets,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            z_loss_weight=self.z_loss_weight,
            softcap=self.softcap,
            chunk_size=self.chunk_size,
            fp32_loss=self.fp32_loss,
        )


class FlashAttention(nn.Module):
    """MHA/GQA FlashAttention module powered by Bean v0.3 Pattern-4 `q_resident="reg"`."""

    def __init__(self, causal: bool = True, scale: Optional[float] = None):
        super().__init__()
        self.causal = bool(causal)
        self.scale = scale

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return ops.flash_attention(q, k, v, causal=self.causal, scale=self.scale)


class FlexAttention(nn.Module):
    """GQA FlexAttention supporting sliding window, attention sinks, logit softcap, and ALiBi."""

    def __init__(
        self,
        *,
        causal: bool = True,
        window: int = 0,
        sinks: int = 0,
        softcap: float = 0.0,
        scale: Optional[float] = None,
    ):
        super().__init__()
        self.causal = bool(causal)
        self.window = int(window)
        self.sinks = int(sinks)
        self.softcap = float(softcap)
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alibi_slopes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return ops.flex_attention(
            q, k, v,
            causal=self.causal,
            window=self.window,
            sinks=self.sinks,
            softcap=self.softcap,
            alibi_slopes=alibi_slopes,
            scale=self.scale,
        )


class FP8Linear(nn.Module):
    """Dynamic per-row FP8 E4M3 Linear layer (`169 TF` on Ada `sm_89`, zero-copy weight sharing)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, device=None, dtype=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.fp8_linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


__all__ = [
    "ATTN_SPARSITY_MODES",
    "AdaptiveLinear",
    "AdaptiveMLP",
    "AdaptiveSparseAttention",
    "AtomBlockPairAttention",
    "AtomWindowPairAttention",
    "BEAN_SP24_DTYPES",
    "CascadePrefixAttention",
    "ChunkedGRPOLoss",
    "ChunkedSSDAttention",
    "BLOCK_MODES",
    "CrossEntropyLoss",
    "DeepSeekMoE",
    "DeepSeekSparseAttention",
    "EngramMemory",
    "FP8FusedSwiGLUMLP",
    "FP8Linear",
    "FineGrainedMoE",
    "FlashAttention",
    "FlexAttention",
    "FusedLinearCrossEntropyLoss",
    "GatedAttention",
    "GatedDeltaNet",
    "GeGLU",
    "GeGLUMLP",
    "GRNScan",
    "LINEAR_MODES",
    "LM_HEAD_MODES",
    "LOSSY_ATTN_MODES",
    "LOSSY_BLOCK_MODES",
    "LOSSY_LINEAR_MODES",
    "LOSSY_MLP_MODES",
    "LayerNorm",
    "MLP_MODES",
    "MLAAbsorbedDecode",
    "Mamba2Scan",
    "ManifoldHyperConnection",
    "MoDBlock",
    "MultiLoRALinear",
    "PagedAttention",
    "PairformerBlock",
    "PerLayerNgramEmbedding",
    "QKNormRoPE",
    "Qwen3NextGatedDeltaNet",
    "Qwen4DeltaNet",
    "Qwen4MoE",
    "QwenSparseAttention",
    "RMSNorm",
    "ResidualRMSNorm",
    "RotaryEmbedding",
    "ShortlistLMHead",
    "SparseMoE",
    "SpeculativeTreeAttention",
    "SwiGLU",
    "SwiGLUMLP",
    "TriangleAttention",
    "TriangleMultiplication",
    "calibrate_model_salience",
    "VarlenFlashAttention",
    "pack_sp24_weight",
    "prune_24_magnitude",
    "prune_24_wanda",
    "run_bean_sp24_linear",
    "supports_lowrank",
    "supports_mxfp4",
    "supports_sparse_24",
    "unpack_sp24_dense",
]
