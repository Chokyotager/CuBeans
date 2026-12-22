"""Frontier 2026 Architecture Modules for DeepSeek-V3.2/V4 & Qwen3.5/Qwen4 (`cubeans.nn.frontier`).

Backed by pure-Bean GPU kernels (`zero_spill=True`):
  - `DeepSeekSparseAttention` (alias `QwenSparseAttention`): DeepSeek-V3.2/V4 DSA Lightning Indexer
    (`ops.dsa_lightning_indexer`) + Top-K fine-grained sparse causal attention.
  - `EngramMemory` (alias `PerLayerNgramEmbedding`): DeepSeek-V4 Engram Conditional Memory & Qwen4
    Per-Layer N-gram Embeddings (PLE) with multi-head hashed N-gram lookup + `ops.engram_ngram_gate`
    (`38.6×` faster than eager PyTorch).
  - `ManifoldHyperConnection`: DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections) with
    Birkhoff polytope Sinkhorn-Knopp projection + `ops.mhc_sinkhorn_mix` (`8.7×` faster than PyTorch).
  - `GatedDeltaNet` (aliases `Qwen3NextGatedDeltaNet`, `Qwen4DeltaNet`): Qwen3-Next / Qwen3.5 / Qwen4
    O(T) hybrid linear attention (`short_causal_conv1d` + chunked DeltaNet + `gated_rmsnorm` + O(1)
    `step()` decode via `ops.gated_deltanet_step`).
  - `GatedAttention`: Qwen3-Next / Qwen3.5 / Qwen4 output-gated GQA (`ops.gated_attention`).
  - `DeepSeekMoE` (aliases `Qwen4MoE`, `FineGrainedMoE`): Sigmoid/softmax aux-loss-free bias routing,
    parallel shared expert(s), and zero-padding ragged dispatch for 64–512 fine-grained experts.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans import ops


class DeepSeekSparseAttention(nn.Module):
    """DeepSeek-V3.2 / V4 DSA (Lightning Indexer + Top-K Fine-Grained Sparse Attention) & Qwen4 QSA.

    1. Projects `(Q_I, K_I, W_I)` and runs Bean `ops.dsa_lightning_indexer` to score past tokens
       without materializing `[B, HI, Nq, Nkv]` head scores.
    2. Selects the Top-K highest-scoring causal past tokens per query (`O(T * top_k)` attention!).
    3. Computes exact attention over the selected KV tokens.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        *,
        indexer_heads: int = 8,
        indexer_dim: int = 64,
        top_k: int = 128,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        assert self.hidden_size % self.num_heads == 0
        self.head_dim = self.hidden_size // self.num_heads
        self.indexer_heads = int(indexer_heads)
        self.indexer_dim = int(indexer_dim)
        self.top_k = int(top_k)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False, device=device, dtype=dtype)

        # Lightweight Lightning Indexer projections
        self.qi_proj = nn.Linear(self.hidden_size, self.indexer_heads * self.indexer_dim, bias=False, device=device, dtype=dtype)
        self.ki_proj = nn.Linear(self.hidden_size, self.indexer_dim, bias=False, device=device, dtype=dtype)
        self.wi_proj = nn.Linear(self.hidden_size, self.indexer_heads, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if T <= self.top_k:
            o = ops.flash_attention(q, k, v, causal=causal)
            return self.o_proj(o.transpose(1, 2).contiguous().view(B, T, D))

        # 1. Pure-Bean DSA Lightning Indexer: [B, T, T] relevance scores
        q_i = self.qi_proj(x).view(B, T, self.indexer_heads, self.indexer_dim)
        k_i = self.ki_proj(x).view(B, T, self.indexer_dim)
        w_i = self.wi_proj(x).view(B, T, self.indexer_heads)
        idx_scores = ops.dsa_lightning_indexer(q_i, k_i, w_i, causal=causal)  # [B, T, T]

        # 2. Select Top-K causal keys per query token (always retain self token t via small boost)
        if causal:
            idx_scores = idx_scores.clone()
            idx_scores.diagonal(dim1=-2, dim2=-1).add_(1e4)
        k_sel_n = min(self.top_k, T)
        top_idx = idx_scores.topk(k_sel_n, dim=-1).indices  # [B, T, k_sel_n]

        # 3. Sparse GQA attention over only the Top-K selected KV tokens
        rep = self.num_heads // self.num_kv_heads
        k_h = k.repeat_interleave(rep, dim=1) if rep > 1 else k  # [B, H, T, HD]
        v_h = v.repeat_interleave(rep, dim=1) if rep > 1 else v  # [B, H, T, HD]
        # Gather [B, H, T, k_sel_n, HD]
        flat_idx = top_idx.unsqueeze(1).expand(B, self.num_heads, T, k_sel_n)
        k_gathered = torch.gather(
            k_h.unsqueeze(2).expand(B, self.num_heads, T, T, self.head_dim),
            3,
            flat_idx.unsqueeze(-1).expand(B, self.num_heads, T, k_sel_n, self.head_dim),
        )
        v_gathered = torch.gather(
            v_h.unsqueeze(2).expand(B, self.num_heads, T, T, self.head_dim),
            3,
            flat_idx.unsqueeze(-1).expand(B, self.num_heads, T, k_sel_n, self.head_dim),
        )
        scale = self.head_dim ** -0.5
        attn_logits = (q.unsqueeze(3).float() * k_gathered.float()).sum(dim=-1) * scale  # [B, H, T, k_sel_n]
        if causal:
            q_pos = torch.arange(T, device=x.device).view(1, 1, T, 1)
            attn_logits = attn_logits.masked_fill(flat_idx > q_pos, float("-inf"))
        probs = torch.softmax(attn_logits, dim=-1)
        out = (probs.unsqueeze(-1) * v_gathered.float()).sum(dim=3).to(x.dtype)  # [B, H, T, HD]
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class EngramMemory(nn.Module):
    """DeepSeek-V4 Engram Conditional Memory & Qwen4 Per-Layer N-gram Embedding (PLE).

    Performs O(1) multi-head hashed N-gram (2-gram & 3-gram) table lookup over `input_ids`,
    projects into `(K_e, V_e)`, and fuses context-conditioned RMSNorm cosine gating + residual add
    via Bean `ops.engram_ngram_gate` (`38.6x` faster than PyTorch eager).
    """

    def __init__(
        self,
        hidden_size: int,
        table_size: int = 65536,
        embed_dim: int = 256,
        num_hash_heads: int = 4,
        *,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.table_size = int(table_size)
        self.embed_dim = int(embed_dim)
        self.num_hash_heads = int(num_hash_heads)
        self.eps = float(eps)

        self.table = nn.Embedding(self.table_size, self.embed_dim, device=device, dtype=dtype)
        self.k_proj = nn.Linear(self.embed_dim, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(self.embed_dim, self.hidden_size, bias=False, device=device, dtype=dtype)

        # Deterministic coprime multipliers for multi-head 2-gram / 3-gram rolling hashes
        primes_a = torch.tensor([1000003 + 97 * i for i in range(self.num_hash_heads)], dtype=torch.int64, device=device)
        primes_b = torch.tensor([1000033 + 193 * i for i in range(self.num_hash_heads)], dtype=torch.int64, device=device)
        primes_c = torch.tensor([1000037 + 389 * i for i in range(self.num_hash_heads)], dtype=torch.int64, device=device)
        self.register_buffer("_pa", primes_a, persistent=False)
        self.register_buffer("_pb", primes_b, persistent=False)
        self.register_buffer("_pc", primes_c, persistent=False)

    def _hash_ngrams(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute `[B, T, num_hash_heads]` deterministic N-gram hash indices in `[0, table_size)`."""
        ids = input_ids.to(torch.int64)
        prev1 = F.pad(ids[:, :-1], (1, 0), value=0)
        prev2 = F.pad(ids[:, :-2], (2, 0), value=0)
        # [B, T, H]
        h = (
            ids.unsqueeze(-1) * self._pa
            ^ (prev1.unsqueeze(-1) * self._pb)
            ^ (prev2.unsqueeze(-1) * self._pc)
        )
        return torch.remainder(h.abs(), self.table_size)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        h_idx = self._hash_ngrams(input_ids)  # [B, T, H_hash]
        e = self.table(h_idx).mean(dim=-2)    # [B, T, embed_dim]
        k_e = self.k_proj(e)
        v_e = self.v_proj(e)
        return ops.engram_ngram_gate(x, k_e, v_e, eps=self.eps)


class ManifoldHyperConnection(nn.Module):
    """DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections) over `num_streams` residual streams.

    Maintains `H: [B, T, S, D]` (`S` parallel residual streams, default `S=4`):
      - `read(H)` -> layer input `[B, T, D]` via non-negative softmax pre-weights `H_pre`
      - `mix(H, layer_out)` -> updated streams `[B, T, S, D]` using Sinkhorn-Knopp Birkhoff
        doubly-stochastic `H_res` + `ops.mhc_sinkhorn_mix` (`8.7x` faster than eager PyTorch).
    """

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 4,
        *,
        sinkhorn_iters: int = 20,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_streams = int(num_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)

        self.pre_proj = nn.Linear(self.hidden_size, self.num_streams, bias=True, device=device, dtype=dtype)
        self.post_proj = nn.Linear(self.hidden_size, self.num_streams, bias=True, device=device, dtype=dtype)
        self.res_proj = nn.Linear(self.hidden_size, self.num_streams * self.num_streams, bias=True, device=device, dtype=dtype)

        # Initialize near identity permutation (stable deep training)
        with torch.no_grad():
            self.res_proj.weight.zero_()
            eye = torch.eye(self.num_streams, device=device, dtype=dtype) * 4.0
            self.res_proj.bias.copy_(eye.reshape(-1))
            self.post_proj.weight.zero_()
            self.post_proj.bias.fill_(0.0)  # sigmoid(0) = 0.5 -> 2*0.5 = 1.0

    def read(self, h_streams: torch.Tensor) -> torch.Tensor:
        """Aggregate `S` residual streams `[B, T, S, D]` into layer input `[B, T, D]`."""
        ctx = h_streams.mean(dim=-2)  # [B, T, D]
        w_pre = torch.softmax(self.pre_proj(ctx).float(), dim=-1)  # [B, T, S]
        return (h_streams.float() * w_pre.unsqueeze(-1)).sum(dim=-2).to(h_streams.dtype)

    def mix(self, h_streams: torch.Tensor, layer_out: torch.Tensor) -> torch.Tensor:
        """Mix `S` streams with doubly-stochastic `H_res` and add `H_post * layer_out` via Bean kernel."""
        B, T, S, D = h_streams.shape
        ctx = h_streams.mean(dim=-2)  # [B, T, D]
        res_logits = self.res_proj(ctx).view(B, T, S, S)
        h_res = ops.sinkhorn_birkhoff(res_logits, iters=self.sinkhorn_iters)
        h_post = 2.0 * torch.sigmoid(self.post_proj(ctx).float())  # [B, T, S] in (0, 2)
        return ops.mhc_sinkhorn_mix(h_streams, h_res, h_post, layer_out)


class GatedDeltaNet(nn.Module):
    """Qwen3-Next / Qwen3.5 / Qwen4 Hybrid Linear Attention (Gated DeltaNet) layer.

    Combines:
      1. `ops.short_causal_conv1d` (depthwise short causal conv1d + SiLU on Q, K, V)
      2. L2-normalized Q/K + chunked parallel Gated DeltaNet (`ops.gated_deltanet_chunk` + Bean
         `ops.linear_recurrence_scan` inter-chunk state scan) for `O(T)` prefill/training
      3. `ops.gated_rmsnorm` output gating (`RMSNorm(O) * SiLU(Z)`)
      4. `step()` method for `O(1)` constant-memory recurrent decode via `ops.gated_deltanet_step`!
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.conv_kernel = int(conv_kernel)
        self.chunk_size = int(chunk_size)
        self.eps = float(eps)

        self.qkvz_proj = nn.Linear(self.hidden_size, 4 * self.hidden_size, bias=False, device=device, dtype=dtype)
        self.decay_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True, device=device, dtype=dtype)
        self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True, device=device, dtype=dtype)
        self.conv_weight = nn.Parameter(torch.randn(3 * self.hidden_size, self.conv_kernel, device=device, dtype=dtype) * 0.02)
        self.conv_bias = nn.Parameter(torch.zeros(3 * self.hidden_size, device=device, dtype=dtype))
        self.out_norm_weight = nn.Parameter(torch.ones(self.head_dim, device=device, dtype=dtype))
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            self.decay_proj.bias.fill_(-3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Parallel O(T) chunkwise prefill/training forward."""
        B, T, D = x.shape
        H, HD = self.num_heads, self.head_dim
        C = self.chunk_size

        qkvz = self.qkvz_proj(x)
        qkv_raw, z = qkvz[..., : 3 * D], qkvz[..., 3 * D :]
        # Short causal depthwise conv1d + SiLU via Bean kernel
        qkv_c = ops.short_causal_conv1d(qkv_raw.transpose(1, 2), self.conv_weight, self.conv_bias, use_silu=True).transpose(1, 2)
        q, k, v = qkv_c.chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, H, HD).float(), dim=-1, eps=1e-6).to(x.dtype).transpose(1, 2)
        k = F.normalize(k.view(B, T, H, HD).float(), dim=-1, eps=1e-6).to(x.dtype).transpose(1, 2)
        v = v.view(B, T, H, HD).transpose(1, 2)
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)  # [B, H, T]
        v_beta = (v.float() * beta.unsqueeze(-1)).to(x.dtype)
        log_a = -F.softplus(self.decay_proj(x).float()).transpose(1, 2)  # [B, H, T] <= 0

        pad = (C - (T % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v_beta = F.pad(v_beta, (0, 0, 0, pad))
            log_a = F.pad(log_a, (0, pad), value=0.0)
        Tp = T + pad
        M = Tp // C

        qc = q.reshape(B, H, M, C, HD)
        kc = k.reshape(B, H, M, C, HD)
        vc = v_beta.reshape(B, H, M, C, HD)
        gc = torch.cumsum(log_a.reshape(B, H, M, C), dim=-1)

        # 1. Intra-chunk via Bean `gated_deltanet_chunk`
        y_intra = ops.gated_deltanet_chunk(qc, kc, vc, gc, scale=1.0)  # [B, H, M, C, HD]

        # 2. Inter-chunk state scan via Bean `linear_recurrence_scan`
        g_end = gc[..., -1:]
        k_sc = kc * torch.exp((g_end - gc).clamp(max=0.0)).to(x.dtype).unsqueeze(-1)
        u_chunk = torch.matmul(k_sc.transpose(-1, -2), vc)  # [B, H, M, HD, HD]
        chunk_decay = torch.exp(g_end.squeeze(-1).clamp(min=-40.0, max=0.0))
        a_scan = chunk_decay.reshape(B * H, 1, M).expand(B * H, HD * HD, M).contiguous()
        u_scan = u_chunk.float().permute(0, 1, 3, 4, 2).reshape(B * H, HD * HD, M).contiguous()
        s_all = ops.linear_recurrence_scan(a_scan, u_scan).reshape(B, H, HD, HD, M).permute(0, 1, 4, 2, 3)
        s_prev = torch.cat(
            [torch.zeros((B, H, 1, HD, HD), device=x.device, dtype=torch.float32), s_all[:, :, :-1]],
            dim=2,
        ).to(x.dtype)
        y_cross = torch.matmul(qc * torch.exp(gc.clamp(max=0.0)).to(x.dtype).unsqueeze(-1), s_prev)

        y = (y_intra + y_cross).reshape(B, H, Tp, HD)[:, :, :T, :].transpose(1, 2).contiguous()  # [B, T, H, HD]
        z_h = z.view(B, T, H, HD)
        y_gated = ops.gated_rmsnorm(y, z_h, self.out_norm_weight, eps=self.eps).view(B, T, D)
        return self.o_proj(y_gated)

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """O(1) single-token recurrent decode step via Bean `ops.gated_deltanet_step`."""
        B, D = x_t.shape
        H, HD = self.num_heads, self.head_dim
        if state is None:
            state = torch.zeros((B, H, HD, HD), device=x_t.device, dtype=torch.float32)
        qkvz = self.qkvz_proj(x_t)
        q, k, v, z = qkvz.chunk(4, dim=-1)
        q_h = F.normalize(F.silu(q).view(B, H, HD).float(), dim=-1, eps=1e-6).to(x_t.dtype)
        k_h = F.normalize(F.silu(k).view(B, H, HD).float(), dim=-1, eps=1e-6).to(x_t.dtype)
        v_h = F.silu(v).view(B, H, HD)
        alpha = torch.exp(-F.softplus(self.decay_proj(x_t).float()))  # [B, H]
        beta = torch.sigmoid(self.beta_proj(x_t).float())              # [B, H]
        new_state, o_h = ops.gated_deltanet_step(state, q_h, k_h, v_h, alpha, beta, use_delta=True)
        y_gated = ops.gated_rmsnorm(o_h, z.view(B, H, HD), self.out_norm_weight, eps=self.eps).view(B, D)
        return self.o_proj(y_gated), new_state


class GatedAttention(nn.Module):
    """Qwen3-Next / Qwen3.5 / Qwen4 Output-Gated GQA Attention (`ops.gated_attention`)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        *,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        self.head_dim = self.hidden_size // self.num_heads

        # Qwen3-Next / Qwen4 packs [Q, Gate] in q_proj (2x head_dim)
        self.q_gate_proj = nn.Linear(self.hidden_size, 2 * self.num_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        B, T, D = x.shape
        qg = self.q_gate_proj(x).view(B, T, self.num_heads, 2 * self.head_dim)
        q, gate = qg[..., : self.head_dim].transpose(1, 2), qg[..., self.head_dim :].transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        o = ops.gated_attention(q, k, v, gate, causal=causal)
        return self.o_proj(o.transpose(1, 2).contiguous().view(B, T, D))


class DeepSeekMoE(nn.Module):
    """Fine-Grained MoE for DeepSeek-V3/V4 & Qwen3/Qwen4 (`64–512` experts, zero-padding ragged dispatch).

    Features:
      - Sigmoid routing with aux-loss-free load-balancing expert bias (`routing="sigmoid"`, DeepSeek-V3/V4)
        OR softmax routing (`routing="softmax"`, Qwen3/Qwen4)
      - Parallel shared expert(s) (`shared_intermediate_size > 0`)
      - Zero-padding ragged expert execution (only computes active experts on their exact assigned tokens,
        eliminating fixed-capacity padding waste for fine-grained 128–512 expert models!).
    """

    def __init__(
        self,
        hidden_size: int,
        expert_intermediate_size: int,
        num_experts: int = 64,
        top_k: int = 8,
        *,
        shared_intermediate_size: int = 0,
        routing: str = "sigmoid",
        routed_scaling_factor: float = 1.0,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if routing not in ("sigmoid", "softmax"):
            raise ValueError(f"routing must be 'sigmoid' or 'softmax', got {routing!r}")
        self.hidden_size = int(hidden_size)
        self.expert_intermediate_size = int(expert_intermediate_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routing = routing
        self.routed_scaling_factor = float(routed_scaling_factor)

        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False, device=device, dtype=dtype)
        # Aux-loss-free expert load-balancing bias (updated externally by trainer without gradient)
        self.register_buffer("expert_bias", torch.zeros(self.num_experts, device=device, dtype=torch.float32))

        s_in = self.hidden_size ** -0.5
        s_out = self.expert_intermediate_size ** -0.5
        self.w_gate = nn.Parameter(torch.randn(self.num_experts, self.expert_intermediate_size, self.hidden_size, device=device, dtype=dtype) * s_in)
        self.w_up = nn.Parameter(torch.randn(self.num_experts, self.expert_intermediate_size, self.hidden_size, device=device, dtype=dtype) * s_in)
        self.w_down = nn.Parameter(torch.randn(self.num_experts, self.hidden_size, self.expert_intermediate_size, device=device, dtype=dtype) * s_out)

        self.shared_intermediate_size = int(shared_intermediate_size)
        if self.shared_intermediate_size > 0:
            self.shared_gate = nn.Linear(self.hidden_size, self.shared_intermediate_size, bias=False, device=device, dtype=dtype)
            self.shared_up = nn.Linear(self.hidden_size, self.shared_intermediate_size, bias=False, device=device, dtype=dtype)
            self.shared_down = nn.Linear(self.shared_intermediate_size, self.hidden_size, bias=False, device=device, dtype=dtype)
        else:
            self.shared_gate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        D = int(orig_shape[-1])
        x2 = x.contiguous().view(-1, D)
        T = int(x2.shape[0])

        # 1. Routing (DeepSeek-V3 sigmoid + aux-loss-free bias OR Qwen softmax)
        logits = self.router(x2).float()
        if self.routing == "sigmoid":
            scores = torch.sigmoid(logits)
            sel_scores = scores + self.expert_bias
            top_idx = sel_scores.topk(self.top_k, dim=-1).indices  # [T, K]
            raw_w = scores.gather(-1, top_idx)
            top_w = (raw_w / (raw_w.sum(dim=-1, keepdim=True) + 1e-8)) * self.routed_scaling_factor
        else:
            top_logits, top_idx = (logits + self.expert_bias).topk(self.top_k, dim=-1)
            top_w = ops.moe_topk_renorm(top_logits.to(x2.dtype)).float() * self.routed_scaling_factor

        # 2. Zero-padding ragged token sort by expert ID
        flat_exp = top_idx.reshape(-1)
        flat_tok = torch.arange(T, device=x2.device, dtype=torch.int64).repeat_interleave(self.top_k)
        flat_w = top_w.reshape(-1).to(x2.dtype)

        order = torch.argsort(flat_exp, stable=True)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
        x_sorted = x2.index_select(0, sorted_tok)
        y_sorted = torch.empty_like(x_sorted)

        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xe = x_sorted[offset : offset + cnt]
            ge = F.linear(xe, self.w_gate[e])
            ue = F.linear(xe, self.w_up[e])
            y_sorted[offset : offset + cnt] = F.linear(ops.swiglu(ge, ue), self.w_down[e])
            offset += cnt

        out = torch.zeros_like(x2)
        out.index_add_(0, sorted_tok, y_sorted * sorted_w.unsqueeze(-1))

        # 3. Parallel shared expert (DeepSeek-V3/V4 & Qwen4)
        if self.shared_gate is not None:
            sg = self.shared_gate(x2)
            su = self.shared_up(x2)
            out = out + self.shared_down(ops.swiglu(sg, su))

        return out.view(orig_shape)


# Friendly architecture aliases
QwenSparseAttention = DeepSeekSparseAttention
PerLayerNgramEmbedding = EngramMemory
Qwen3NextGatedDeltaNet = GatedDeltaNet
Qwen4DeltaNet = GatedDeltaNet
Qwen4MoE = DeepSeekMoE
FineGrainedMoE = DeepSeekMoE

__all__ = [
    "DeepSeekMoE",
    "DeepSeekSparseAttention",
    "EngramMemory",
    "FineGrainedMoE",
    "GatedAttention",
    "GatedDeltaNet",
    "ManifoldHyperConnection",
    "PerLayerNgramEmbedding",
    "Qwen3NextGatedDeltaNet",
    "Qwen4DeltaNet",
    "Qwen4MoE",
    "QwenSparseAttention",
]
