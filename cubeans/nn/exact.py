"""Bit-Exact Pure BF16/FP16 Compute Multiplier Modules (`VarlenFlashAttention`, `MultiLoRALinear`, `SpeculativeTreeAttention`).

Zero quantization, zero approximation, zero sparsity loss:
  - `VarlenFlashAttention`: Unpadded sequence-packed GQA FlashAttention (eliminates 40–65% `<pad>` FLOPs!)
  - `MultiLoRALinear`: Serves `K` heterogeneous LoRA adapters in ONE shared BF16 base GEMM + Bean SGMV
  - `SpeculativeTreeAttention`: Verifies `K_draft` EAGLE-3/Medusa tree tokens in ONE BF16 forward pass
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from cubeans import ops


class VarlenFlashAttention(nn.Module):
    """Unpadded sequence-packed GQA FlashAttention (`Q: [H, TotalN, D]`, `cu_seqlens: i32[B+1]`)."""

    def __init__(self, scale: Optional[float] = None) -> None:
        super().__init__()
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        return ops.flash_attention_varlen(q, k, v, cu_seqlens, scale=self.scale)


class SpeculativeTreeAttention(nn.Module):
    """Multi-token speculative tree-mask verification attention (pure BF16, bit-exact to sequential decode)."""

    def __init__(self, scale: Optional[float] = None) -> None:
        super().__init__()
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        tree_mask: torch.Tensor,
        prefix_len: int,
    ) -> torch.Tensor:
        return ops.speculative_tree_attention(q, k_cache, v_cache, tree_mask, prefix_len, scale=self.scale)


class MultiLoRALinear(nn.Module):
    """Drop-in BF16 base Linear + multi-adapter LoRA bank served via ONE shared base GEMM + Bean SGMV."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_adapters: int = 16,
        rank: int = 16,
        alpha: float = 16.0,
        bias: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_adapters = int(num_adapters)
        self.rank = int(rank)
        self.weight = nn.Parameter(
            torch.randn(self.out_features, self.in_features, device=device, dtype=dtype) * (self.in_features ** -0.5)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.lora_a = nn.Parameter(
            torch.randn(self.num_adapters, self.rank, self.in_features, device=device, dtype=dtype) * (self.in_features ** -0.5)
        )
        self.lora_b = nn.Parameter(
            torch.randn(self.num_adapters, self.out_features, self.rank, device=device, dtype=dtype) * (self.rank ** -0.5) * 0.05
        )
        self.register_buffer("scales", torch.full((self.num_adapters,), float(alpha) / float(rank), dtype=torch.float32, device=device))

    def forward(self, x: torch.Tensor, adapter_ids: torch.Tensor) -> torch.Tensor:
        return ops.batched_lora_linear(
            x, self.weight, self.lora_a, self.lora_b, adapter_ids, self.scales, base_bias=self.bias
        )


__all__ = [
    "MultiLoRALinear",
    "SpeculativeTreeAttention",
    "VarlenFlashAttention",
]
