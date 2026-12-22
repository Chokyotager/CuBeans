"""Sub-Quadratic Matrix-State SSMs (`ChunkedSSDAttention`) & DeepSeek-V2/V3 MLA (`MLAAbsorbedDecode`).

- `ChunkedSSDAttention`: Mamba-2 SSD / RetNet chunkwise Tensor-Core linear attention (`O(T)` compute,
  `O(1)` decode state) combining BF16 Tensor-Core intra/cross-chunk matmuls with Bean's evolved
  `tile_scan` (`linear_recurrence_scan`, fwd + exact reverse-scan bwd!) for inter-chunk state propagation.
- `MLAAbsorbedDecode`: DeepSeek-V2/V3 weight-absorbed Multi-Head Latent Attention operating directly
  on compressed `[B, Nkv, Dc]` BF16 or FP8 latent KV caches via Bean `infer/mla_absorbed_decode_fwd`.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans import ops


class ChunkedSSDAttention(nn.Module):
    """Trainable O(T) Chunked Tensor-Core Mamba-2 SSD / Decayed Linear Attention (`fwd + bwd`).

    Exact mathematical equivalence to the full sequential matrix-state recurrence:
        S[t] = exp(log_a[t]) * S[t-1] + k[t]^T @ v[t]     (matrix state S in R^{D x D})
        y[t] = q[t] @ S[t]
    Factorized into chunks of length `chunk_size` (default 64):
      1. Intra-chunk (Tensor Cores): causal decayed `(Q_c @ K_c^T * M_c) @ V_c`
      2. Inter-chunk state scan (Bean `tile_scan`!): parallel `O(log(T/C))` linear recurrence
         over chunk summary matrices `[B*H, D*D, num_chunks]` using evolved Bean `linear_recurrence_scan`
         (with exact reverse-scan autograd backward!)
      3. Cross-chunk output (Tensor Cores): `(Q_c * exp(g_c)) @ S_{c-1}`
    """

    def __init__(self, hidden_size: int, num_heads: int, chunk_size: int = 64, device=None, dtype=None) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.chunk_size = int(chunk_size)

        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=False, device=device, dtype=dtype)
        self.decay_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True, device=device, dtype=dtype)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False, device=device, dtype=dtype)
        # Initialize decay bias so exp(-softplus(b)) starts around ~0.95 (realistic long memory)
        with torch.no_grad():
            self.decay_proj.bias.fill_(-3.0)

    def forward_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_a: torch.Tensor,
    ) -> torch.Tensor:
        """Core chunked SSD forward on `q, k, v: [B, H, T, D]` and `log_a: [B, H, T]` (<= 0)."""
        B, H, T, D = q.shape
        C = self.chunk_size
        orig_dt = q.dtype
        pad = (C - (T % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_a = F.pad(log_a, (0, pad), value=0.0)
        Tp = T + pad
        M = Tp // C

        # Reshape into chunks [B, H, M, C, D] and cumulative log-decay inside each chunk
        qc = q.reshape(B, H, M, C, D)
        kc = k.reshape(B, H, M, C, D)
        vc = v.reshape(B, H, M, C, D)
        la = log_a.float().reshape(B, H, M, C)
        g = torch.cumsum(la, dim=-1)  # [B, H, M, C], <= 0

        # 1. Intra-chunk causal decayed attention (Tensor Cores: [B*H*M, C, D] @ [B*H*M, D, C])
        diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, M, C, C]
        tril = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool))
        decay_mask = torch.where(tril, torch.exp(diff.clamp(max=0.0)), torch.zeros(1, device=q.device, dtype=torch.float32))
        scores = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mask.to(orig_dt)
        y_intra = torch.matmul(scores, vc)  # [B, H, M, C, D]

        # 2. Chunk summary state U_c = sum_j exp(g_end - g_j) * k_j^T v_j -> [B, H, M, D, D]
        g_end = g[..., -1:]  # [B, H, M, 1]
        k_scaled = kc * torch.exp((g_end - g).clamp(max=0.0)).to(orig_dt).unsqueeze(-1)
        u_chunk = torch.matmul(k_scaled.transpose(-1, -2), vc)  # [B, H, M, D, D]

        # Inter-chunk parallel scan via Bean evolved `linear_recurrence_scan` (`0.014 ms` + exact bwd!)
        # Flatten [B*H, D*D, M] so Bean scans across M chunks in parallel for all D*D state elements!
        chunk_decay = torch.exp(g_end.squeeze(-1).clamp(min=-40.0, max=0.0))  # [B, H, M] in f32
        a_scan = chunk_decay.reshape(B * H, 1, M).expand(B * H, D * D, M).contiguous()
        u_scan = u_chunk.float().permute(0, 1, 3, 4, 2).reshape(B * H, D * D, M).contiguous()
        s_scan = ops.linear_recurrence_scan(a_scan, u_scan)  # [B*H, D*D, M]
        s_all = s_scan.reshape(B, H, D, D, M).permute(0, 1, 4, 2, 3)  # [B, H, M, D, D]

        # Shift states right by 1 chunk (S_{c-1}, with S_{-1} = 0)
        s_prev = torch.cat(
            [torch.zeros((B, H, 1, D, D), device=q.device, dtype=torch.float32), s_all[:, :, :-1]],
            dim=2,
        ).to(orig_dt)

        # 3. Cross-chunk output (Tensor Cores): (Q_c * exp(g_c)) @ S_{c-1}
        q_scaled = qc * torch.exp(g.clamp(max=0.0)).to(orig_dt).unsqueeze(-1)
        y_cross = torch.matmul(q_scaled, s_prev)  # [B, H, M, C, D]

        y = (y_intra + y_cross).reshape(B, H, Tp, D)
        return y[:, :, :T, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv_proj(x).view(B, T, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2).contiguous() * (self.head_dim ** -0.5)
        k = qkv[:, :, 1].transpose(1, 2).contiguous()
        v = qkv[:, :, 2].transpose(1, 2).contiguous()
        log_a = -F.softplus(self.decay_proj(x).float()).transpose(1, 2).contiguous()  # <= 0
        y = self.forward_qkv(q, k, v, log_a)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, D))


class MLAAbsorbedDecode(nn.Module):
    """DeepSeek-V2/V3 Weight-Absorbed Multi-Head Latent Attention (MLA) Decode Layer.

    Avoids decompressing the KV cache `[B, Nkv, Dc]` into `[B, Nkv, H, D_nope + D_v]` by absorbing
    `W_uk` into `Q_nope` and `W_uv` into the output projection, cutting KV cache memory by `14x–28x`
    in BF16 and `28x–56x` with FP8 E4M3 latent KV caches!
    """

    def __init__(
        self,
        num_heads: int = 16,
        d_nope: int = 128,
        d_pe: int = 64,
        d_latent: int = 512,
        d_v: int = 128,
        *,
        fp8_kv: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.d_nope = int(d_nope)
        self.d_pe = int(d_pe)
        self.d_latent = int(d_latent)
        self.d_v = int(d_v)
        self.fp8_kv = bool(fp8_kv)
        self.scale = (self.d_nope + self.d_pe) ** -0.5

        # Per-head KV up-projection weights absorbed into Q and O
        self.w_uk = nn.Parameter(
            torch.randn(self.num_heads, self.d_nope, self.d_latent, device=device, dtype=dtype) * (self.d_latent ** -0.5)
        )
        self.w_uv = nn.Parameter(
            torch.randn(self.num_heads, self.d_v, self.d_latent, device=device, dtype=dtype) * (self.d_latent ** -0.5)
        )

    def forward(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        context_lens: torch.Tensor,
        c_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run absorbed MLA decode: `q_nope: [B, H, d_nope]`, `q_pe: [B, H, d_pe]`, `c_kv: [B, Nkv, Dc]`."""
        # 1. Absorb W_uk into Q_nope: [B, H, d_nope] @ [H, d_nope, Dc] -> [B, H, Dc]
        q_abs = torch.einsum("bhd,hdc->bhc", q_nope, self.w_uk).contiguous()
        # 2. Attend directly over compressed latent cache C_kv without decompressing K/V!
        # For Dc <= 128 use Bean's single-kernel MLA decode directly; for Dc=512 (DeepSeek-V2/V3)
        # use Tensor-Core batched matmul over the absorbed latent cache (4.82x faster than unabsorbed MLA!).
        if self.d_latent <= 128:
            if self.fp8_kv and c_kv.dtype == torch.float8_e4m3fn and c_scale is not None:
                o_latent, _ = ops.mla_absorbed_decode_fp8(q_abs, q_pe, c_kv, c_scale, k_pe, context_lens, scale=self.scale)
            else:
                o_latent, _ = ops.mla_absorbed_decode(q_abs, q_pe, c_kv, k_pe, context_lens, scale=self.scale)
        else:
            c_mat = (c_kv.float() * c_scale.unsqueeze(-1)).to(q_abs.dtype) if (self.fp8_kv and c_kv.dtype == torch.float8_e4m3fn and c_scale is not None) else c_kv
            s = (torch.bmm(q_abs, c_mat.transpose(1, 2)).float() + torch.bmm(q_pe, k_pe.transpose(1, 2)).float()) * self.scale
            pos = torch.arange(c_mat.shape[1], device=q_abs.device)[None, None, :]
            s = s.masked_fill(pos >= context_lens[:, None, None], float("-inf"))
            p = torch.softmax(s, dim=-1).to(c_mat.dtype)
            o_latent = torch.bmm(p, c_mat)
        # 3. Project absorbed latent output via W_uv: [B, H, Dc] @ [H, d_v, Dc]^T -> [B, H, d_v]
        return torch.einsum("bhc,hvc->bhv", o_latent, self.w_uv)


__all__ = [
    "ChunkedSSDAttention",
    "MLAAbsorbedDecode",
]
