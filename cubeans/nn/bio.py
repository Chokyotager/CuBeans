"""Drop-in AlphaFold3 / Boltz-2 / OpenBind-0 Pairformer & Diffusion Modules (`cubeans.nn.*`)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from cubeans import ops


class _BeanLayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.layernorm(x, self.weight, self.bias, eps=self.eps)


class TriangleAttention(nn.Module):
    """Drop-in AF2/AF3/Boltz-2 Triangle Attention (`starting_node` or `ending_node`) backed by Bean CUDA kernels."""

    def __init__(
        self,
        c_z: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        *,
        starting: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.c_z = int(c_z)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.starting = bool(starting)
        self.scale = self.head_dim ** -0.5
        hd_tot = self.num_heads * self.head_dim

        self.layer_norm = _BeanLayerNorm(self.c_z, device=device, dtype=dtype)
        self.qkvg_proj = nn.Linear(self.c_z, 4 * hd_tot, bias=False, device=device, dtype=dtype)
        self.bias_proj = nn.Linear(self.c_z, self.num_heads, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(hd_tot, self.c_z, bias=False, device=device, dtype=dtype)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """`z: [N, N, c_z]` -> `[N, N, c_z]`."""
        x = z if self.starting else z.transpose(0, 1).contiguous()
        N, _, _ = x.shape
        h = self.layer_norm(x)
        qkvg = self.qkvg_proj(h).view(N, N, 4, self.num_heads, self.head_dim)
        q = qkvg[:, :, 0].permute(0, 2, 1, 3).contiguous()  # [N, H, N, D]
        k = qkvg[:, :, 1].permute(0, 2, 1, 3).contiguous()
        v = qkvg[:, :, 2].permute(0, 2, 1, 3).contiguous()
        g = qkvg[:, :, 3].permute(0, 2, 1, 3).contiguous()
        pb = self.bias_proj(h).permute(2, 0, 1).contiguous()  # [H, N, N]
        o = ops.triangle_attention(q, k, v, pb, g, scale=self.scale)
        out = self.out_proj(o.permute(0, 2, 1, 3).contiguous().view(N, N, -1))
        return out if self.starting else out.transpose(0, 1).contiguous()


class TriangleMultiplication(nn.Module):
    """Drop-in AF2/AF3/Boltz-2 Triangle Multiplication (`outgoing` or `incoming`, BF16 or FP8)."""

    def __init__(
        self,
        c_z: int = 128,
        c_hidden: int = 128,
        *,
        outgoing: bool = True,
        fp8: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.c_z = int(c_z)
        self.c_hidden = int(c_hidden)
        self.outgoing = bool(outgoing)
        self.fp8 = bool(fp8)

        self.norm_in = _BeanLayerNorm(self.c_z, device=device, dtype=dtype)
        self.ab_proj = nn.Linear(self.c_z, 4 * self.c_hidden, bias=False, device=device, dtype=dtype)
        self.g_out_proj = nn.Linear(self.c_z, self.c_z, bias=False, device=device, dtype=dtype)
        self.norm_out = _BeanLayerNorm(self.c_hidden, device=device, dtype=dtype)
        self.out_proj = nn.Linear(self.c_hidden, self.c_z, bias=False, device=device, dtype=dtype)

    def forward(self, z: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`z: [N, N, c_z]` -> `[N, N, c_z]`."""
        N = int(z.shape[0])
        h = self.norm_in(z)
        ab = self.ab_proj(h).view(N, N, 4, self.c_hidden)
        m = torch.ones((N, N), dtype=z.dtype, device=z.device) if mask is None else mask.to(z.dtype)
        a_ch, b_ch = ops.tri_in_gate_transpose(ab[:, :, 0], ab[:, :, 1], ab[:, :, 2], ab[:, :, 3], m)
        if not self.outgoing:
            a_ch = a_ch.transpose(1, 2).contiguous()
            b_ch = b_ch.transpose(1, 2).contiguous()
        t_ch = ops.triangle_mult_contract(a_ch, b_ch, fp8=self.fp8)
        t = self.norm_out(t_ch.permute(1, 2, 0).contiguous())
        return self.out_proj(t) * torch.sigmoid(self.g_out_proj(h).float()).to(z.dtype)


class AtomBlockPairAttention(nn.Module):
    """Drop-in AF3/OpenBind-0 exact block-sparse `32 Q x 128 K` diffusion atom attention."""

    def __init__(self, scale: Optional[float] = None) -> None:
        super().__init__()
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pair_bias: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        return ops.atom_block_pair_attn(q, k, v, pair_bias, gate, scale=self.scale)


class AtomWindowPairAttention(nn.Module):
    """Drop-in AF3/OpenBind-0 Diffusion Local-Windowed Pair-Biased Atom Attention (Bean `IntervalSkip`)."""

    def __init__(self, half_win: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        self.half_win = int(half_win)
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        atom_bias: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        return ops.atom_window_pair_attn(q, k, v, atom_bias, gate, half_win=self.half_win, scale=self.scale)


class PairformerBlock(nn.Module):
    """Full AlphaFold3 / Boltz-2 / OpenBind-0 Pairformer pair-track block:
    `TriMultOut -> TriMultIn -> TriAttnStart -> TriAttnEnd -> SwiGLU Transition`."""

    def __init__(
        self,
        c_z: int = 128,
        c_hidden_tri: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        transition_n: int = 4,
        *,
        fp8: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.tri_mult_out = TriangleMultiplication(c_z, c_hidden_tri, outgoing=True, fp8=fp8, device=device, dtype=dtype)
        self.tri_mult_in = TriangleMultiplication(c_z, c_hidden_tri, outgoing=False, fp8=fp8, device=device, dtype=dtype)
        self.tri_attn_start = TriangleAttention(c_z, num_heads, head_dim, starting=True, device=device, dtype=dtype)
        self.tri_attn_end = TriangleAttention(c_z, num_heads, head_dim, starting=False, device=device, dtype=dtype)
        self.trans_norm = _BeanLayerNorm(c_z, device=device, dtype=dtype)
        c_mid = c_z * int(transition_n)
        self.trans_gate = nn.Linear(c_z, c_mid, bias=False, device=device, dtype=dtype)
        self.trans_up = nn.Linear(c_z, c_mid, bias=False, device=device, dtype=dtype)
        self.trans_down = nn.Linear(c_mid, c_z, bias=False, device=device, dtype=dtype)

    def forward(self, z: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = z + self.tri_mult_out(z, mask=mask)
        z = z + self.tri_mult_in(z, mask=mask)
        z = z + self.tri_attn_start(z)
        z = z + self.tri_attn_end(z)
        h = self.trans_norm(z)
        z = z + self.trans_down(ops.swiglu(self.trans_gate(h), self.trans_up(h)))
        return z


__all__ = [
    "AtomBlockPairAttention",
    "AtomWindowPairAttention",
    "PairformerBlock",
    "TriangleAttention",
    "TriangleMultiplication",
]
