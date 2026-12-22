"""Adaptive Mixed-Precision & Sparse Computation modules (`AdaptiveLinear`, `AdaptiveSparseAttention`, `SparseMoE`).

Provides zero-copy mode switching for automated Pareto search over:
  - Precision modes: `bf16`, `fp8_cached` (Bean FP8 TC-MMA), `fp8_fwd`, `fp8_all`
  - Weight sparsity: `sparse_24` (hardware 2:4 semi-structured `mma.sp` via cuSPARSELt)
  - Attention sparsity: Bean `IntervalSkip` causal sliding-window + attention sinks
  - Conditional routing sparsity: `SparseMoE` (Top-K routing + Bean `moe_token_permute` + grouped SwiGLU)
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans import ops

LINEAR_MODES = (
    "bf16",
    "fp8_cached",
    "fp8_fwd",
    "fp8_all",
    "sparse_24",
    # Opt-in aggressive lossy modes (NEVER enabled by default)
    "mxfp4",
    "lowrank_75",
    "lowrank_50",
    "lowrank_25",
    "lowrank_50_fp8",
    "lowrank_25_fp8",
)

LOSSY_LINEAR_MODES = (
    "mxfp4",
    "lowrank_75",
    "lowrank_50",
    "lowrank_25",
    "lowrank_50_fp8",
    "lowrank_25_fp8",
)

MLP_MODES = (
    "dense",
    "fp8",
    "sparse_24",
    # Opt-in aggressive lossy MLP modes (NEVER enabled by default)
    "keep_75",
    "keep_50",
    "keep_37",
    "keep_25",
    "keep_18",
    "sparse24_keep75",
    "sparse24_keep50",
    "sparse24_keep37",
    "sparse24_keep25",
    "mod50_sparse24_keep50",
    "fp8_keep_75",
    "fp8_keep_50",
    "fp8_keep_37",
    "fp8_keep_25",
    "mod50_keep50",
    "mod50_keep25",
    "skip",
)

LOSSY_MLP_MODES = (
    "keep_75",
    "keep_50",
    "keep_37",
    "keep_25",
    "keep_18",
    "sparse24_keep75",
    "sparse24_keep50",
    "sparse24_keep37",
    "sparse24_keep25",
    "mod50_sparse24_keep50",
    "fp8_keep_75",
    "fp8_keep_50",
    "fp8_keep_37",
    "fp8_keep_25",
    "mod50_keep50",
    "mod50_keep25",
    "skip",
)

BLOCK_MODES = (
    "dense",
    # Opt-in aggressive lossy full-block Mixture-of-Depths & skip modes (NEVER enabled by default)
    "mod_75",
    "mod_50",
    "mod_25",
    "skip",
)

LOSSY_BLOCK_MODES = (
    "mod_75",
    "mod_50",
    "mod_25",
    "skip",
)

LM_HEAD_MODES = (
    "full",
    "last_token",
    "shortlist_32k",
    "shortlist_16k",
)

ATTN_SPARSITY_MODES: Dict[str, Tuple[int, int]] = {
    # mode_name -> (window, sinks); window=0 means dense causal FlashAttention
    "dense": (0, 0),
    "window_1024": (1024, 0),
    "window_512": (512, 0),
    "sink4_win512": (512, 4),
    "sink4_win256": (256, 4),
    "sink4_win128": (128, 4),
    # Opt-in aggressive lossy attention modes (NEVER enabled by default)
    "sink4_win64": (64, 4),
    "sink4_win32": (32, 4),
    "nsa_top8": (-8, 64),   # negative window encodes dynamic Top-K block-sparse NSA (K=8, BS=64)
    "nsa_top4": (-4, 64),   # dynamic Top-K block-sparse NSA (K=4, BS=64)
    "nsa_top2": (-2, 64),   # dynamic Top-K block-sparse NSA (K=2, BS=64)
    "skip": (-1, 0),        # residual attention bypass (returns zeros)
}

LOSSY_ATTN_MODES = (
    "sink4_win64",
    "sink4_win32",
    "nsa_top8",
    "nsa_top4",
    "nsa_top2",
    "skip",
)


def prune_24_magnitude(weight: torch.Tensor) -> torch.Tensor:
    """Prune `weight` (`[N, K]`) to exact 2:4 semi-structured sparsity along `K` (top-2 per 4)."""
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if K % 4 != 0:
        raise ValueError(f"2:4 pruning requires K % 4 == 0, got K={K}")
    w4 = weight.reshape(N, K // 4, 4)
    idx = w4.abs().topk(2, dim=-1).indices
    mask = torch.zeros_like(w4, dtype=torch.bool).scatter_(-1, idx, True)
    return (w4 * mask).reshape(N, K).contiguous()


def prune_24_wanda(weight: torch.Tensor, col_rms: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Activation-aware Wanda 2:4 pruning (`|W_ij| * rms(X_j)`) per 4-element group along `K`."""
    if col_rms is None or int(col_rms.numel()) != int(weight.shape[1]):
        return prune_24_magnitude(weight)
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if K % 4 != 0:
        raise ValueError(f"2:4 pruning requires K % 4 == 0, got K={K}")
    scale = col_rms.to(device=weight.device, dtype=torch.float32).clamp_min(1e-6).unsqueeze(0)
    score = (weight.float().abs() * scale).reshape(N, K // 4, 4)
    idx = score.topk(2, dim=-1).indices
    w4 = weight.reshape(N, K // 4, 4)
    mask = torch.zeros_like(w4, dtype=torch.bool).scatter_(-1, idx, True)
    return (w4 * mask).reshape(N, K).contiguous()


def _to_sparse_24_cutlass(weight: torch.Tensor, col_rms: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Pack a BF16/FP16 `[N, K]` weight into a CUTLASS 2:4 `SparseSemiStructuredTensor` (CUDA-Graph safe)."""
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if not supports_sparse_24(K, N, weight.dtype, weight.device):
        return None
    try:
        from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured

        # CUTLASS 2:4 kernels consistently achieve 1.4x-1.9x on both dense & keep_50/37/25 shapes (and capture in CUDA Graphs),
        # whereas cuSPARSELt regresses on non-square pruned shapes like 4480x1536.
        if hasattr(SparseSemiStructuredTensor, "_FORCE_CUTLASS"):
            SparseSemiStructuredTensor._FORCE_CUTLASS = True
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w_pruned = prune_24_wanda(weight.detach(), col_rms)
            return to_sparse_semi_structured(w_pruned)
    except Exception:
        return None


def supports_sparse_24(in_features: int, out_features: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Check whether hardware 2:4 semi-structured `mma.sp` is supported & profitable for this shape/device."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    # CUTLASS 2:4 has a ~63us floor that regresses tiny projections (e.g. GQA k_proj/v_proj N=256);
    # require >= 512 on both dims where 2:4 Sparse TC consistently yields 1.4x-2.2x speedups.
    if in_features < 512 or out_features < 512:
        return False
    if in_features % 64 != 0 or out_features % 32 != 0:
        return False
    return hasattr(torch.sparse, "to_sparse_semi_structured")


def supports_mxfp4(in_features: int, out_features: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Check whether Bean W4A16 MXFP4 weight quantization (`ops.pack_mxfp4` + `ops.mxfp4_gemv`) is supported."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return in_features >= 64 and in_features % 32 == 0 and out_features >= 16


def _lowrank_rank(in_features: int, out_features: int, flop_frac: float) -> int:
    """Compute aligned SVD rank `r` so `2*r*(N+K) ~= flop_frac * 2*N*K`."""
    raw = int(round((in_features * out_features * flop_frac) / max(1, in_features + out_features)))
    align = 64 if min(in_features, out_features) >= 512 else 16
    r = max(align, (raw // align) * align)
    max_r = min(in_features, out_features) - align
    return min(r, max_r) if max_r >= align else 0


def supports_lowrank(in_features: int, out_features: int, flop_frac: float = 0.5) -> bool:
    """Check whether truncated SVD factorization meaningfully reduces FLOPs for `[out_features, in_features]`."""
    r = _lowrank_rank(in_features, out_features, flop_frac)
    if r <= 0:
        return False
    return (r * (in_features + out_features)) < int(0.85 * in_features * out_features)


class AdaptiveLinear(nn.Module):
    """Drop-in `nn.Linear` wrapper supporting live precision & 2:4 sparsity mode switching.

    Shares the underlying `weight` and `bias` `nn.Parameter`s with zero copy overhead, and
    lazily caches pre-quantized FP8 weights (`fp8_cached`) or 2:4 compressed weights (`sparse_24`),
    automatically invalidating if `weight._version` changes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: str = "bf16",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self._mode: str = "bf16"
        self._fp8_cache: Optional[Tuple[int, torch.Tensor, torch.Tensor]] = None
        self._sp24_cache: Optional[Tuple[int, int, torch.Tensor]] = None
        self._mxfp4_cache: Optional[Tuple[int, torch.Tensor, torch.Tensor]] = None
        self._lowrank_cache: Dict[Tuple[int, float, bool, int], Tuple[Any, ...]] = {}
        self._input_rms: Optional[torch.Tensor] = None
        self._calib_ver: int = 0
        self.set_mode(mode)

    @classmethod
    def from_linear(cls, lin: nn.Linear, mode: str = "bf16") -> "AdaptiveLinear":
        """Wrap an existing `nn.Linear` sharing its exact `weight` and `bias` Parameters."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features = int(lin.in_features)
        obj.out_features = int(lin.out_features)
        obj.weight = lin.weight
        obj.bias = lin.bias
        obj._mode = "bf16"
        obj._fp8_cache = None
        obj._sp24_cache = None
        obj._mxfp4_cache = None
        obj._lowrank_cache = {}
        obj._input_rms = None
        obj._calib_ver = 0
        obj.set_mode(mode)
        return obj

    def set_input_rms(self, rms: torch.Tensor) -> None:
        """Install activation-calibrated input column RMS `[in_features]` for Wanda-2:4 & weighted SVD."""
        self._input_rms = rms.detach().float().contiguous()
        self._calib_ver += 1
        self._sp24_cache = None
        self._lowrank_cache.clear()

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in LINEAR_MODES:
            raise ValueError(f"Unknown AdaptiveLinear mode {mode!r}; expected one of {LINEAR_MODES}")
        if mode != self._mode:
            if not mode.startswith("fp8"):
                self._fp8_cache = None
            if mode != "sparse_24":
                self._sp24_cache = None
            if mode != "mxfp4":
                self._mxfp4_cache = None
            if not mode.startswith("lowrank"):
                self._lowrank_cache.clear()
        self._mode = mode

    def invalidate_cache(self) -> None:
        self._fp8_cache = None
        self._sp24_cache = None
        self._mxfp4_cache = None
        self._lowrank_cache.clear()

    @torch.compiler.disable
    def _get_fp8_weight(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ver = int(self.weight._version)
        if self._fp8_cache is not None and self._fp8_cache[0] == ver:
            return self._fp8_cache[1], self._fp8_cache[2]
        with torch.no_grad():
            wq, sw = ops.fp8_quant_rowwise(self.weight.detach())
        self._fp8_cache = (ver, wq, sw)
        return wq, sw

    @torch.compiler.disable
    def _get_mxfp4_weight(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not supports_mxfp4(self.in_features, self.out_features, self.weight.dtype, self.weight.device):
            return None
        ver = int(self.weight._version)
        if self._mxfp4_cache is not None and self._mxfp4_cache[0] == ver:
            return self._mxfp4_cache[1], self._mxfp4_cache[2]
        with torch.no_grad():
            w_pk, w_sc = ops.pack_mxfp4(self.weight.detach())
        self._mxfp4_cache = (ver, w_pk, w_sc)
        return w_pk, w_sc

    @torch.compiler.disable
    def _get_lowrank_factors(self, flop_frac: float, use_fp8: bool) -> Optional[Tuple[Any, ...]]:
        r = _lowrank_rank(self.in_features, self.out_features, flop_frac)
        if r <= 0:
            return None
        ver = int(self.weight._version)
        key = (ver, flop_frac, use_fp8, self._calib_ver)
        cached = self._lowrank_cache.get(key)
        if cached is not None:
            return cached
        if any(k[0] != ver or k[3] != self._calib_ver for k in self._lowrank_cache):
            self._lowrank_cache.clear()
        with torch.no_grad():
            wf = self.weight.detach().float()
            # Activation-weighted SVD (ASVD): factorize W @ diag(rms(X)), then unscale V by 1/rms(X)
            col_rms = None
            if self._input_rms is not None and int(self._input_rms.numel()) == self.in_features:
                col_rms = self._input_rms.to(device=wf.device, dtype=torch.float32).clamp_min(1e-4)
                wf = wf * col_rms.unsqueeze(0)
            q_oversample = min(r + 16, min(self.in_features, self.out_features))
            u, s, v = torch.svd_lowrank(wf, q=q_oversample, niter=2)
            s_sqrt = s[:r].clamp_min(0.0).sqrt()
            u_f = (u[:, :r] * s_sqrt.unsqueeze(0)).to(self.weight.dtype).contiguous()
            v_mat = (v[:, :r] * s_sqrt.unsqueeze(0)).t()
            if col_rms is not None:
                v_mat = v_mat / col_rms.unsqueeze(0)
            v_f = v_mat.to(self.weight.dtype).contiguous()
            if use_fp8 and self.weight.is_cuda and self.weight.dtype == torch.bfloat16:
                vq, sv = ops.fp8_quant_rowwise(v_f)
                uq, su = ops.fp8_quant_rowwise(u_f)
                factors: Tuple[Any, ...] = (v_f, u_f, vq, sv, uq, su)
            else:
                factors = (v_f, u_f, None, None, None, None)
        self._lowrank_cache.clear()
        self._lowrank_cache[key] = factors
        return factors

    @torch.compiler.disable
    def _get_sparse24_weight(self) -> Optional[torch.Tensor]:
        if not supports_sparse_24(self.in_features, self.out_features, self.weight.dtype, self.weight.device):
            return None
        ver = int(self.weight._version)
        if self._sp24_cache is not None and self._sp24_cache[0] == ver and self._sp24_cache[1] == self._calib_ver:
            return self._sp24_cache[2]
        w_sp = _to_sparse_24_cutlass(self.weight, self._input_rms)
        if w_sp is None:
            return None
        self._sp24_cache = (ver, self._calib_ver, w_sp)
        return w_sp

    def forward_prequant(self, xq: torch.Tensor, sx: torch.Tensor, out_shape_prefix: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """Fast path consuming already-quantized FP8 activations `(xq: [M, K], sx: [M, 1])` — zero activation quant!"""
        wq, sw = self._get_fp8_weight()
        out = ops.fp8_gemm_prequant(xq, sx, wq, sw, self.bias)
        if out_shape_prefix is not None:
            return out.reshape(*out_shape_prefix, self.out_features)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self._mode
        if m == "bf16":
            return F.linear(x, self.weight, self.bias)
        if m == "fp8_cached" and not torch.is_grad_enabled():
            nrows = x.numel() // max(1, self.in_features)
            if x.is_cuda and x.dtype == torch.bfloat16 and nrows >= 16:
                wq, sw = self._get_fp8_weight()
                return ops.fp8_linear_prequant(x, wq, sw, self.bias)
            return F.linear(x, self.weight, self.bias)
        if m in ("fp8_fwd", "fp8_cached"):
            return ops.fp8_linear(x, self.weight, self.bias)
        if m == "fp8_all":
            return ops.fp8_linear_all(x, self.weight, self.bias)
        if m == "mxfp4" and not torch.is_grad_enabled():
            nrows = x.numel() // max(1, self.in_features)
            pk = self._get_mxfp4_weight()
            if pk is not None and nrows <= 16:
                w_pk, w_sc = pk
                orig = x.shape
                x2 = x.contiguous().reshape(nrows, self.in_features)
                y = ops.mxfp4_gemv(x2.float(), w_pk, w_sc).to(x.dtype)
                if self.bias is not None:
                    y = y + self.bias
                return y.reshape(*orig[:-1], self.out_features)
            # For large-M prefill, fall back to cached FP8 (if CUDA BF16) or BF16 linear
            if x.is_cuda and x.dtype == torch.bfloat16 and nrows >= 16:
                wq, sw = self._get_fp8_weight()
                return ops.fp8_linear_prequant(x, wq, sw, self.bias)
            return F.linear(x, self.weight, self.bias)
        if m in ("lowrank_75", "lowrank_50", "lowrank_25", "lowrank_50_fp8", "lowrank_25_fp8") and not torch.is_grad_enabled():
            flop_frac = 0.75 if "75" in m else (0.5 if "50" in m else 0.25)
            want_fp8 = m.endswith("_fp8")
            factors = self._get_lowrank_factors(flop_frac, want_fp8)
            if factors is not None:
                v_f, u_f, vq, sv, uq, su = factors
                nrows = x.numel() // max(1, self.in_features)
                if want_fp8 and vq is not None and x.is_cuda and x.dtype == torch.bfloat16 and nrows >= 16:
                    h = ops.fp8_linear_prequant(x, vq, sv)
                    return ops.fp8_linear_prequant(h, uq, su, self.bias)
                h = F.linear(x, v_f)
                return F.linear(h, u_f, self.bias)
            return F.linear(x, self.weight, self.bias)
        if m == "sparse_24":
            w_sp = self._get_sparse24_weight()
            if w_sp is not None and x.dim() >= 2:
                orig = x.shape
                x2 = x.contiguous().reshape(-1, self.in_features)
                if x2.shape[0] % 64 == 0:
                    out = F.linear(x2, w_sp, self.bias)
                    return out.reshape(*orig[:-1], self.out_features)
            # Graceful fallback to exact Wanda 2:4 pruned dense if M not 64-aligned
            w_pruned = prune_24_wanda(self.weight, self._input_rms) if self.in_features % 4 == 0 else self.weight
            return F.linear(x, w_pruned, self.bias)
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, mode={self._mode!r}"


class AdaptiveSparseAttention(nn.Module):
    """Drop-in GQA Attention module switching live across Bean `IntervalSkip` sparse attention patterns."""

    def __init__(self, mode: str = "dense", softcap: float = 0.0, scale: Optional[float] = None) -> None:
        super().__init__()
        self.softcap = float(softcap)
        self.scale = scale
        self._mode = "dense"
        self.set_mode(mode)

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in ATTN_SPARSITY_MODES:
            raise ValueError(f"Unknown attention sparsity mode {mode!r}; expected one of {tuple(ATTN_SPARSITY_MODES)}")
        self._mode = mode

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        window, sinks = ATTN_SPARSITY_MODES[self._mode]
        if window == -1:
            # Opt-in lossy residual attention bypass
            return torch.zeros_like(q)
        if window < -1:
            # Opt-in dynamic Top-K Block-Sparse NSA attention (`nsa_top2` / `nsa_top4` / `nsa_top8`)
            top_k = -window
            bs = sinks  # block size (64)
            B, H, T, D = q.shape
            HKV = k.shape[1]
            if T >= bs * max(2, top_k) and T % bs == 0 and k.shape[2] == T:
                S = T // bs
                qb = q.contiguous().view(B, H, S, bs, D)
                kb_kv = k.contiguous().view(B, HKV, S, bs, D)
                vb_kv = v.contiguous().view(B, HKV, S, bs, D)
                if HKV != H:
                    rep = H // HKV
                    kb = kb_kv.repeat_interleave(rep, dim=1)
                    vb = vb_kv.repeat_interleave(rep, dim=1)
                else:
                    kb, vb = kb_kv, vb_kv
                qc = qb.mean(dim=3)  # [B, H, S, D]
                kc = kb.mean(dim=3)  # [B, H, S, D]
                scale = float(self.scale if self.scale is not None else (D ** -0.5))
                sc = torch.matmul(qc, kc.transpose(-1, -2)) * scale  # [B, H, S, S]
                # Select top-(top_k - 1) strictly-past blocks (j < s), plus ALWAYS local block s last
                idx_s = torch.arange(S, device=q.device)
                past_mask = idx_s[None, :] >= idx_s[:, None]
                sc_past = sc.masked_fill(past_mask, -1e9)
                # Boost sink block 0 for all blocks s > 0
                sc_past[:, :, 1:, 0] = sc_past[:, :, 1:, 0] + 1e4
                tk_past = min(top_k - 1, S - 1)
                past_idx = sc_past.topk(tk_past, dim=-1).indices  # [B, H, S, tk_past]
                # Clamp invalid past indices for block s=0 safely to 0 (masked out below)
                local_idx = idx_s.view(1, 1, S, 1).expand(B, H, S, 1)
                blk_idx = torch.cat([past_idx, local_idx], dim=-1)  # [B, H, S, tk_total]
                tk_total = tk_past + 1
                flat_idx = blk_idx.reshape(B, H, S * tk_total, 1, 1).expand(B, H, S * tk_total, bs, D)
                k_sel = torch.gather(kb, 2, flat_idx).reshape(B * H, S, tk_total * bs, D)
                v_sel = torch.gather(vb, 2, flat_idx).reshape(B * H, S, tk_total * bs, D)
                q_sd = qb.reshape(B * H, S, bs, D)
                # Strict causal mask: past blocks valid when past_idx < s; local block lower-triangular
                past_valid = (past_idx < local_idx).reshape(B * H, S, 1, tk_past, 1).expand(B * H, S, bs, tk_past, bs).reshape(B * H, S, bs, tk_past * bs)
                loc_tril = torch.tril(torch.ones((bs, bs), dtype=torch.bool, device=q.device)).view(1, 1, bs, bs).expand(B * H, S, bs, bs)
                attn_mask = torch.cat([past_valid, loc_tril], dim=-1)  # [B*H, S, bs, tk_total*bs]
                out = F.scaled_dot_product_attention(q_sd, k_sel, v_sel, attn_mask=attn_mask, scale=scale)
                return out.reshape(B, H, T, D)
            # Short sequences fall back cleanly to Bean IntervalSkip sink4_win128
            return ops.flex_attention(q, k, v, causal=True, window=128, sinks=4, softcap=self.softcap, scale=self.scale)
        if window == 0 and sinks == 0 and self.softcap == 0.0:
            return ops.flash_attention(q, k, v, causal=True, scale=self.scale)
        return ops.flex_attention(
            q, k, v,
            causal=True,
            window=window,
            sinks=sinks,
            softcap=self.softcap,
            scale=self.scale,
        )

    def extra_repr(self) -> str:
        w, s = ATTN_SPARSITY_MODES[self._mode]
        return f"mode={self._mode!r}, window={w}, sinks={s}, softcap={self.softcap}"


class SparseMoE(nn.Module):
    """Drop-in Top-K Sparse Mixture-of-Experts SwiGLU FFN backed by Bean kernels.

    Routes each token to `top_k` of `num_experts` experts (skipping `(E - top_k) / E` of total
    FFN FLOPs), gathers tokens into expert buckets via Bean `moe_token_permute`, computes grouped
    `gate_proj` & `up_proj` + Bean `ops.swiglu` + `down_proj` (optionally in FP8!), and scatters back.
    """

    def __init__(
        self,
        hidden_size: int,
        expert_intermediate_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        *,
        capacity_factor: float = 1.25,
        use_fp8: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.expert_intermediate_size = int(expert_intermediate_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.capacity_factor = float(capacity_factor)
        self.use_fp8 = bool(use_fp8)

        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False, device=device, dtype=dtype)
        scale = self.hidden_size ** -0.5
        self.w_gate = nn.Parameter(
            torch.randn(self.num_experts, self.expert_intermediate_size, self.hidden_size, device=device, dtype=dtype) * scale
        )
        self.w_up = nn.Parameter(
            torch.randn(self.num_experts, self.expert_intermediate_size, self.hidden_size, device=device, dtype=dtype) * scale
        )
        self.w_down = nn.Parameter(
            torch.randn(self.num_experts, self.hidden_size, self.expert_intermediate_size, device=device, dtype=dtype) * (self.expert_intermediate_size ** -0.5)
        )
        self._fp8_cache: Optional[Tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def _get_fp8_expert_weights(self):
        v_g, v_u, v_d = int(self.w_gate._version), int(self.w_up._version), int(self.w_down._version)
        if self._fp8_cache is not None and self._fp8_cache[:3] == (v_g, v_u, v_d):
            return self._fp8_cache[3:]
        with torch.no_grad():
            def _q3(w3: torch.Tensor):
                qs, ss = [], []
                for e in range(self.num_experts):
                    qe, se = ops.fp8_quant_rowwise(w3[e].detach())
                    qs.append(qe)
                    ss.append(se)
                return torch.stack(qs, dim=0), torch.stack(ss, dim=0)
            wg_q, wg_s = _q3(self.w_gate)
            wu_q, wu_s = _q3(self.w_up)
            wd_q, wd_s = _q3(self.w_down)
        self._fp8_cache = (v_g, v_u, v_d, wg_q, wg_s, wu_q, wu_s, wd_q, wd_s)
        return wg_q, wg_s, wu_q, wu_s, wd_q, wd_s

    def forward_prequant(self, xq: torch.Tensor, sx: torch.Tensor, out_shape_prefix: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """Fast path consuming already-quantized FP8 activations `(xq: [M, K], sx: [M, 1])` — zero activation quant!"""
        wq, sw = self._get_fp8_weight()
        out = ops.fp8_gemm_prequant(xq, sx, wq, sw, self.bias)
        if out_shape_prefix is not None:
            return out.reshape(*out_shape_prefix, self.out_features)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().reshape(-1, D)
        T = int(x2.shape[0])
        E = self.num_experts
        K = self.top_k

        # 1. Top-K softmax router
        logits = self.router(x2)
        topk_logits, topk_idx = torch.topk(logits, K, dim=-1)
        topk_w = F.softmax(topk_logits.float(), dim=-1).to(x2.dtype)  # [T, K]

        # 2. Compute bucket capacity (16-aligned for Tensor Core / FP8 grouped GEMM)
        raw_cap = max(1, int(T * K * self.capacity_factor / E))
        cap = ((raw_cap + 15) // 16) * 16

        # 3. Build per-expert permutation index [E * cap] (negative = empty padding slot)
        flat_experts = topk_idx.reshape(-1)  # [T * K]
        flat_tokens = torch.arange(T, device=x2.device, dtype=torch.int32).repeat_interleave(K)
        flat_weights = topk_w.reshape(-1)

        order = torch.argsort(flat_experts, stable=True)
        sorted_exp = flat_experts[order]
        sorted_tok = flat_tokens[order]
        sorted_w = flat_weights[order]

        # Intra-expert rank via bincount prefix offsets (100% vectorized, zero Python loops over T!)
        counts = torch.bincount(sorted_exp, minlength=E)
        offsets = torch.cumsum(counts, dim=0) - counts
        pos_in_exp = torch.arange(T * K, device=x2.device, dtype=torch.int64) - offsets[sorted_exp]
        keep = pos_in_exp < cap

        perm_idx = torch.full((E * cap,), -1, dtype=torch.int32, device=x2.device)
        bucket_slot = sorted_exp[keep] * cap + pos_in_exp[keep]
        kept_tok = sorted_tok[keep]
        kept_w = sorted_w[keep]
        perm_idx[bucket_slot] = kept_tok

        # 4. Bean token gather/permute -> [E, cap, D]
        x_packed = ops.moe_token_permute(x2, perm_idx).reshape(E, cap, D)

        # 5. Grouped expert SwiGLU FFN (BF16 or stacked FP8!)
        if self.use_fp8 and not torch.is_grad_enabled() and x2.is_cuda and x2.dtype == torch.bfloat16:
            wg_q, wg_s, wu_q, wu_s, wd_q, wd_s = self._get_fp8_expert_weights()
            gate = ops.moe_grouped_gemm(x_packed, self.w_gate, use_fp8=True, w_fp8=wg_q, w_scale=wg_s)
            up = ops.moe_grouped_gemm(x_packed, self.w_up, use_fp8=True, w_fp8=wu_q, w_scale=wu_s)
            act = ops.swiglu(gate, up)
            y_packed = ops.moe_grouped_gemm(act, self.w_down, use_fp8=True, w_fp8=wd_q, w_scale=wd_s)
        else:
            gate = ops.moe_grouped_gemm(x_packed, self.w_gate, use_fp8=self.use_fp8)
            up = ops.moe_grouped_gemm(x_packed, self.w_up, use_fp8=self.use_fp8)
            act = ops.swiglu(gate, up)
            y_packed = ops.moe_grouped_gemm(act, self.w_down, use_fp8=self.use_fp8)

        # 6. Weighted scatter-add back to [T, D]
        y_flat = y_packed.reshape(E * cap, D)
        y_kept = y_flat[bucket_slot] * kept_w.unsqueeze(-1)
        out = torch.zeros((T, D), dtype=x2.dtype, device=x2.device)
        out.index_add_(0, kept_tok.long(), y_kept)
        return out.reshape(orig_shape)

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, expert_intermediate_size={self.expert_intermediate_size}, "
            f"num_experts={self.num_experts}, top_k={self.top_k}, use_fp8={self.use_fp8}"
        )


class AdaptiveMLP(nn.Module):
    """Drop-in SwiGLU MLP wrapper with opt-in lossy neuron-pruning, FP8 fusion, and layer-skip modes.

    Shares `gate_proj`, `up_proj`, and `down_proj` Parameters with zero copy overhead in `"dense"`
    mode, and lazily caches structured top-k neuron slices (`keep_50`, `keep_25`, `fp8_keep_50`,
    `fp8_keep_25`) ranked by weight/activation salience, plus `"skip"` (residual sublayer bypass).
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        mode: str = "dense",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device=device, dtype=dtype)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias, device=device, dtype=dtype)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias, device=device, dtype=dtype)
        self._mode: str = "dense"
        self._slice_cache: Dict[Tuple[int, int, int, float, bool, bool, int], Tuple[Any, ...]] = {}
        self._calib_salience: Optional[torch.Tensor] = None
        self._in_rms: Optional[torch.Tensor] = None
        self._act_rms: Optional[torch.Tensor] = None
        self._calib_ver: int = 0
        self.set_mode(mode)

    @classmethod
    def from_swiglu_mlp(cls, mlp: nn.Module, mode: str = "dense") -> "AdaptiveMLP":
        """Wrap any Llama/Qwen/Mistral/CuBeans SwiGLU MLP sharing its exact Parameters."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.gate_proj = mlp.gate_proj
        obj.up_proj = mlp.up_proj
        obj.down_proj = mlp.down_proj
        obj.hidden_size = int(mlp.gate_proj.in_features)
        obj.intermediate_size = int(mlp.gate_proj.out_features)
        obj._mode = "dense"
        obj._slice_cache = {}
        obj._calib_salience = None
        obj._in_rms = None
        obj._act_rms = None
        obj._calib_ver = 0
        obj.set_mode(mode)
        return obj

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in MLP_MODES:
            raise ValueError(f"Unknown AdaptiveMLP mode {mode!r}; expected one of {MLP_MODES}")
        if mode != self._mode:
            self._slice_cache.clear()
        self._mode = mode

    def set_calib_salience(
        self,
        scores: torch.Tensor,
        *,
        in_rms: Optional[torch.Tensor] = None,
        act_rms: Optional[torch.Tensor] = None,
    ) -> None:
        """Install activation-calibrated neuron salience + optional input/activation RMS for Wanda-2:4."""
        self._calib_salience = scores.detach().float().contiguous()
        if in_rms is not None:
            self._in_rms = in_rms.detach().float().contiguous()
        if act_rms is not None:
            self._act_rms = act_rms.detach().float().contiguous()
        self._calib_ver += 1
        self._slice_cache.clear()

    def invalidate_cache(self) -> None:
        self._slice_cache.clear()

    @torch.compiler.disable
    def _get_sliced_weights(self, keep_frac: float, use_fp8: bool, use_sp24: bool = False) -> Tuple[Any, ...]:
        vg = int(self.gate_proj.weight._version)
        vu = int(self.up_proj.weight._version)
        vd = int(self.down_proj.weight._version)
        key = (vg, vu, vd, keep_frac, use_fp8, use_sp24, self._calib_ver)
        cached = self._slice_cache.get(key)
        if cached is not None:
            return cached
        if any(k[:3] != (vg, vu, vd) for k in self._slice_cache):
            self._slice_cache.clear()

        with torch.no_grad():
            wg = self.gate_proj.weight.detach()
            wu = self.up_proj.weight.detach()
            wd = self.down_proj.weight.detach()
            bg = self.gate_proj.bias.detach() if self.gate_proj.bias is not None else None
            bu = self.up_proj.bias.detach() if self.up_proj.bias is not None else None
            bd = self.down_proj.bias.detach() if self.down_proj.bias is not None else None
            sel_idx: Optional[torch.Tensor] = None
            if keep_frac < 1.0:
                align = 64 if self.intermediate_size >= 512 else 16
                ik = max(align, (int(self.intermediate_size * keep_frac) // align) * align)
                ik = min(ik, self.intermediate_size)
                # Prefer activation-calibrated salience (orders of magnitude better PPL than static weight norms!)
                if self._calib_salience is not None and int(self._calib_salience.numel()) == self.intermediate_size:
                    score = self._calib_salience.to(device=wg.device)
                else:
                    g_norm = wg.float().norm(dim=1)
                    u_norm = wu.float().norm(dim=1)
                    d_norm = wd.float().norm(dim=0)
                    score = d_norm * (g_norm * u_norm).sqrt()
                sel_idx = score.topk(ik, largest=True, sorted=False).indices
                wg_s = wg.index_select(0, sel_idx).contiguous()
                wu_s = wu.index_select(0, sel_idx).contiguous()
                wd_s = wd.index_select(1, sel_idx).contiguous()
                bg_s = bg.index_select(0, sel_idx).contiguous() if bg is not None else None
                bu_s = bu.index_select(0, sel_idx).contiguous() if bu is not None else None
            else:
                wg_s, wu_s, wd_s = wg, wu, wd
                bg_s, bu_s = bg, bu

            if use_sp24:
                act_rms_s = (
                    self._act_rms.to(device=wd_s.device).index_select(0, sel_idx)
                    if (self._act_rms is not None and sel_idx is not None and int(self._act_rms.numel()) == self.intermediate_size)
                    else self._act_rms
                )
                wg_24 = _to_sparse_24_cutlass(wg_s, self._in_rms)
                wu_24 = _to_sparse_24_cutlass(wu_s, self._in_rms)
                wd_24 = _to_sparse_24_cutlass(wd_s, act_rms_s)
                if wg_24 is not None and wu_24 is not None and wd_24 is not None:
                    packed: Tuple[Any, ...] = (wg_24, wu_24, wd_24, bg_s, bu_s, bd, None, None, None, None, None, None, True)
                else:
                    # Graceful dense Wanda-2:4 fallback on CPU / non-64-aligned dims
                    wg_p = prune_24_wanda(wg_s, self._in_rms) if wg_s.shape[1] % 4 == 0 else wg_s
                    wu_p = prune_24_wanda(wu_s, self._in_rms) if wu_s.shape[1] % 4 == 0 else wu_s
                    wd_p = prune_24_wanda(wd_s, act_rms_s) if wd_s.shape[1] % 4 == 0 else wd_s
                    packed = (wg_p, wu_p, wd_p, bg_s, bu_s, bd, None, None, None, None, None, None, False)
            elif use_fp8 and wg_s.is_cuda and wg_s.dtype == torch.bfloat16 and bg_s is None and bu_s is None:
                wg_q, sg = ops.fp8_quant_rowwise(wg_s)
                wu_q, su = ops.fp8_quant_rowwise(wu_s)
                wd_q, sd = ops.fp8_quant_rowwise(wd_s)
                packed = (wg_s, wu_s, wd_s, bg_s, bu_s, bd, wg_q, sg, wu_q, su, wd_q, sd, False)
            else:
                packed = (wg_s, wu_s, wd_s, bg_s, bu_s, bd, None, None, None, None, None, None, False)
        self._slice_cache.clear()
        self._slice_cache[key] = packed
        return packed

    def _run_inner_mlp(
        self,
        x: torch.Tensor,
        want_fp8: bool,
        wg_s, wu_s, wd_s, bg_s, bu_s, bd, wg_q, sg, wu_q, su, wd_q, sd, is_sp24_packed: bool = False,
    ) -> torch.Tensor:
        orig = x.shape
        nrows = x.numel() // max(1, self.hidden_size)
        if (
            want_fp8
            and wg_q is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and nrows >= 16
            and nrows % 16 == 0
            and self.hidden_size % 16 == 0
            and wg_s.shape[0] % 16 == 0
        ):
            x2 = x.contiguous().reshape(nrows, self.hidden_size)
            xq, sx = ops.fp8_quant_rowwise(x2)
            g = ops.fp8_gemm_prequant(xq, sx, wg_q, sg)
            u = ops.fp8_gemm_prequant(xq, sx, wu_q, su)
            aq, sa = ops.swiglu_fp8_quant(g, u)
            out = ops.fp8_gemm_prequant(aq, sa, wd_q, sd, bd)
            return out.reshape(*orig[:-1], self.hidden_size)
        if is_sp24_packed:
            x2 = x.contiguous().reshape(nrows, self.hidden_size)
            pad = (64 - (nrows % 64)) % 64
            x_in = F.pad(x2, (0, 0, 0, pad)) if pad else x2
            # CUTLASS 2:4 returns column-major [M, I] (stride=(1, M)) and consumes column-major [M, I] fastest!
            # Running Bean swiglu on (g.t(), u.t()).t() avoids 3 full [M, I] HBM transposes (~1.4x faster MLP!).
            g = F.linear(x_in, wg_s, bg_s)
            u = F.linear(x_in, wu_s, bu_s)
            if (not g.is_contiguous()) and g.t().is_contiguous() and (not u.is_contiguous()) and u.t().is_contiguous():
                a = ops.swiglu(g.t(), u.t()).t()
            else:
                a = ops.swiglu(g, u)
            out = F.linear(a, wd_s, bd)
            if pad:
                out = out[:nrows]
            return out.reshape(*orig[:-1], self.hidden_size)
        g = F.linear(x, wg_s, bg_s)
        u = F.linear(x, wu_s, bu_s)
        return F.linear(ops.swiglu(g, u), wd_s, bd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self._mode
        if m == "skip":
            return torch.zeros_like(x)
        if m == "dense" or torch.is_grad_enabled():
            return self.down_proj(ops.swiglu(self.gate_proj(x), self.up_proj(x)))

        if "18" in m:
            keep_frac = 0.1875
        elif "25" in m:
            keep_frac = 0.25
        elif "37" in m:
            keep_frac = 0.375
        elif "50" in m and not m.endswith("mod50"):
            keep_frac = 0.50
        elif "75" in m:
            keep_frac = 0.75
        else:
            keep_frac = 1.0
        want_fp8 = m.startswith("fp8")
        want_sp24 = ("sparse_24" in m) or ("sparse24" in m)
        tok_keep = 0.50 if m.startswith("mod50") else 1.0
        packed = self._get_sliced_weights(keep_frac, want_fp8, want_sp24)

        if tok_keep < 1.0:
            orig = x.shape
            x2 = x.contiguous().reshape(-1, self.hidden_size)
            M = int(x2.shape[0])
            align_m = 64 if want_sp24 else 16
            k_tok = max(align_m, (int(M * tok_keep) // align_m) * align_m)
            if k_tok < M:
                idx = x2.float().norm(dim=-1).topk(k_tok, largest=True, sorted=False).indices
                out2 = torch.zeros_like(x2)
                out2.index_copy_(0, idx, self._run_inner_mlp(x2.index_select(0, idx), want_fp8, *packed))
                return out2.reshape(orig)

        return self._run_inner_mlp(x, want_fp8, *packed)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, mode={self._mode!r}"


class FP8FusedSwiGLUMLP(nn.Module):
    """Shared-activation FP8 SwiGLU MLP: quantizes input ONCE across `gate/up` + fused `swiglu_fp8_quant` -> `down`.

    Eliminates 2 of 3 FP8 activation quantizations and the `[BT, I]` BF16 intermediate round-trip!
    Also accepts pre-quantized `(xq, sx)` directly from `cubeans.ops.residual_rmsnorm_fp8_quant` (0 extra quants!).
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = AdaptiveLinear(self.hidden_size, self.intermediate_size, bias=bias, mode="fp8_cached", device=device, dtype=dtype)
        self.up_proj = AdaptiveLinear(self.hidden_size, self.intermediate_size, bias=bias, mode="fp8_cached", device=device, dtype=dtype)
        self.down_proj = AdaptiveLinear(self.intermediate_size, self.hidden_size, bias=bias, mode="fp8_cached", device=device, dtype=dtype)

    @classmethod
    def from_swiglu_mlp(cls, mlp: nn.Module) -> "FP8FusedSwiGLUMLP":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.hidden_size = int(mlp.gate_proj.in_features)
        obj.intermediate_size = int(mlp.gate_proj.out_features)
        obj.gate_proj = mlp.gate_proj if isinstance(mlp.gate_proj, AdaptiveLinear) else AdaptiveLinear.from_linear(mlp.gate_proj, mode="fp8_cached")
        obj.up_proj = mlp.up_proj if isinstance(mlp.up_proj, AdaptiveLinear) else AdaptiveLinear.from_linear(mlp.up_proj, mode="fp8_cached")
        obj.down_proj = mlp.down_proj if isinstance(mlp.down_proj, AdaptiveLinear) else AdaptiveLinear.from_linear(mlp.down_proj, mode="fp8_cached")
        return obj

    def forward_prequant(self, xq: torch.Tensor, sx: torch.Tensor, out_shape_prefix: Tuple[int, ...]) -> torch.Tensor:
        g = self.gate_proj.forward_prequant(xq, sx)
        u = self.up_proj.forward_prequant(xq, sx)
        act_q, act_s = ops.swiglu_fp8_quant(g, u)
        return self.down_proj.forward_prequant(act_q, act_s, out_shape_prefix=out_shape_prefix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16:
            orig = x.shape
            x2 = x.contiguous().reshape(-1, self.hidden_size)
            if x2.shape[0] >= 16 and x2.shape[0] % 16 == 0 and self.hidden_size % 16 == 0 and self.intermediate_size % 16 == 0:
                xq, sx = ops.fp8_quant_rowwise(x2)
                return self.forward_prequant(xq, sx, orig[:-1])
        return self.down_proj(ops.swiglu(self.gate_proj(x), self.up_proj(x)))


class MoDBlock(nn.Module):
    """Full-Block Mixture-of-Depths (MoD) & Layer-Skip wrapper for any Transformer decoder layer.

    Routes only the top-`k` highest-salience tokens (sorted in ascending sequence order to preserve
    exact causal attention & RoPE positions!) through **both Self-Attention AND MLP**, while letting
    the remaining tokens take the zero-cost residual highway. 100% CUDA-Graph capturable.

    Modes (`BLOCK_MODES`):
      - `"dense"`: standard full layer execution
      - `"mod_75"` / `"mod_50"` / `"mod_25"`: route top 75% / 50% / 25% tokens through Attention + MLP
      - `"skip"`: full residual layer bypass (`x_out = x_in`)
    """

    def __init__(self, layer: nn.Module, mode: str = "dense") -> None:
        super().__init__()
        self.layer = layer
        self._mode: str = "dense"
        self.redundancy_score: float = 0.0
        self._returns_tuple: Optional[bool] = None
        self.set_mode(mode)

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in BLOCK_MODES:
            raise ValueError(f"Unknown MoDBlock mode {mode!r}; expected one of {BLOCK_MODES}")
        self._mode = mode

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        m = self._mode
        if m == "skip":
            if self._returns_tuple:
                return (hidden_states,)
            return hidden_states
        if m == "dense" or torch.is_grad_enabled() or hidden_states.dim() != 3:
            out = self.layer(hidden_states, *args, **kwargs)
            self._returns_tuple = isinstance(out, tuple)
            return out

        B, T, D = hidden_states.shape
        keep_frac = 0.75 if m == "mod_75" else (0.50 if m == "mod_50" else 0.25)
        k = max(16, (int(T * keep_frac) // 16) * 16)
        if T < 32 or k >= T:
            out = self.layer(hidden_states, *args, **kwargs)
            self._returns_tuple = isinstance(out, tuple)
            return out

        # Select top-k tokens per batch & sort ascending to preserve exact causal order!
        scores = hidden_states.float().norm(dim=-1)  # [B, T]
        idx = scores.topk(k, dim=-1, largest=True, sorted=False).indices.sort(dim=-1).values  # [B, k]
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, D)
        h_sub = hidden_states.gather(1, idx_exp).contiguous()

        sub_kwargs = dict(kwargs)
        # Gather rotary `position_embeddings = (cos, sin)` at selected token positions
        pe = sub_kwargs.get("position_embeddings")
        if isinstance(pe, tuple) and len(pe) == 2 and isinstance(pe[0], torch.Tensor):
            cos, sin = pe
            if cos.dim() == 3 and cos.shape[1] == T:
                c_idx = idx.unsqueeze(-1).expand(-1, -1, cos.shape[-1])
                cos_b = cos.expand(B, -1, -1) if cos.shape[0] == 1 else cos
                sin_b = sin.expand(B, -1, -1) if sin.shape[0] == 1 else sin
                sub_kwargs["position_embeddings"] = (
                    cos_b.gather(1, c_idx).contiguous(),
                    sin_b.gather(1, c_idx).contiguous(),
                )
        pids = sub_kwargs.get("position_ids")
        if isinstance(pids, torch.Tensor) and pids.dim() == 2 and pids.shape[1] == T:
            p_b = pids.expand(B, -1) if pids.shape[0] == 1 else pids
            sub_kwargs["position_ids"] = p_b.gather(1, idx).contiguous()
        # Drop full-length 4D causal mask so SDPA uses native causal masking on the sorted k-subsequence
        am = sub_kwargs.get("attention_mask")
        if isinstance(am, torch.Tensor) and am.shape[-1] == T:
            sub_kwargs["attention_mask"] = None
        if "cache_position" in sub_kwargs and isinstance(sub_kwargs["cache_position"], torch.Tensor):
            sub_kwargs["cache_position"] = sub_kwargs["cache_position"][:k]

        out = self.layer(h_sub, *args, **sub_kwargs)
        self._returns_tuple = isinstance(out, tuple)
        h_out_sub = out[0] if isinstance(out, tuple) else out
        h_full = hidden_states.scatter(1, idx_exp, h_out_sub)
        if isinstance(out, tuple):
            return (h_full,) + out[1:]
        return h_full

    def extra_repr(self) -> str:
        return f"mode={self._mode!r}, redundancy={self.redundancy_score:.4f}"


class ShortlistLMHead(nn.Module):
    """Drop-in `lm_head` wrapper supporting `last_token` prefill and active-vocabulary shortlisting.

    Modes (`LM_HEAD_MODES`):
      - `"full"`: standard `[B, T, V]` projection
      - `"last_token"`: project only `x[:, -1:, :]` (`512x` faster generation prefill!)
      - `"shortlist_32k"` / `"shortlist_16k"`: project only top-K active vocabulary tokens (`5x-10x` faster)
    """

    def __init__(self, lm_head: nn.Module, mode: str = "full") -> None:
        super().__init__()
        self.lm_head = lm_head
        self._mode: str = "full"
        self.register_buffer("_vocab_idx", None)
        self._last_active_idx: Optional[torch.Tensor] = None
        self._short_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]] = {}
        self.set_mode(mode)

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in LM_HEAD_MODES:
            raise ValueError(f"Unknown ShortlistLMHead mode {mode!r}; expected one of {LM_HEAD_MODES}")
        if mode != self._mode and not mode.startswith("shortlist"):
            self._short_cache.clear()
            self._last_active_idx = None
        self._mode = mode

    def set_active_vocab(self, vocab_indices: torch.Tensor) -> None:
        self._vocab_idx = vocab_indices.detach().long().contiguous()
        self._short_cache.clear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self._mode
        if m == "full" or torch.is_grad_enabled():
            self._last_active_idx = None
            return self.lm_head(x)
        if m == "last_token" and x.dim() == 3:
            self._last_active_idx = None
            return self.lm_head(x[:, -1:, :])
        if m in ("shortlist_32k", "shortlist_16k"):
            k_v = 32768 if m == "shortlist_32k" else 16384
            w = self.lm_head.weight
            V = int(w.shape[0])
            if k_v >= V:
                self._last_active_idx = None
                return self.lm_head(x)
            ver = int(w._version)
            key = (ver, k_v)
            cached = self._short_cache.get(key)
            if cached is None:
                with torch.no_grad():
                    if self._vocab_idx is not None and int(self._vocab_idx.numel()) >= k_v:
                        idx = self._vocab_idx[:k_v].to(device=w.device)
                    else:
                        idx = w.detach().float().norm(dim=1).topk(k_v, largest=True, sorted=False).indices
                    ws = w.detach().index_select(0, idx).contiguous()
                    bs = (
                        self.lm_head.bias.detach().index_select(0, idx).contiguous()
                        if getattr(self.lm_head, "bias", None) is not None else None
                    )
                self._short_cache.clear()
                cached = (ws, bs, idx)
                self._short_cache[key] = cached
            self._last_active_idx = cached[2]
            return F.linear(x, cached[0], cached[1])
        self._last_active_idx = None
        return self.lm_head(x)


@torch.no_grad()
def calibrate_model_salience(model: nn.Module, sample_inputs: Any) -> Dict[str, Any]:
    """Run ONE fast calibration pass to compute activation-calibrated salience, Wanda RMS, & block redundancy.

    Populates:
      - `AdaptiveMLP._calib_salience` = `E[|silu(gate(x)) * up(x)|] * ||W_down[:, i]||_2`
      - `AdaptiveMLP._in_rms` / `_act_rms` = column RMS for Wanda 2:4 pruning on `gate/up` and `down`
      - `AdaptiveLinear._input_rms` = column RMS for Wanda 2:4 pruning & activation-weighted SVD
      - `MoDBlock.redundancy_score` = `mean(cos_sim(x_in, x_out))`
    """
    was_training = model.training
    model.eval()
    hooks: List[Any] = []
    n_mlps = 0
    n_linears = 0
    n_blocks = 0
    n_lm_heads = 0
    redundancy: Dict[str, float] = {}

    for name, mod in model.named_modules():
        if isinstance(mod, AdaptiveMLP):
            n_mlps += 1
            def _make_mlp_hook(m_ref: AdaptiveMLP):
                def _hook(_mod, inp, _out):
                    x = inp[0].detach()
                    xf = x.float().reshape(-1, x.shape[-1])
                    in_rms = xf.pow(2).mean(dim=0).sqrt()
                    g = m_ref.gate_proj(x)
                    u = m_ref.up_proj(x)
                    act_raw = F.silu(g.float()) * u.float()
                    act_2d = act_raw.reshape(-1, act_raw.shape[-1])
                    act_mean = act_2d.abs().mean(dim=0)
                    act_rms = act_2d.pow(2).mean(dim=0).sqrt()
                    wn = m_ref.down_proj.weight.detach().float().norm(dim=0)
                    m_ref.set_calib_salience(act_mean * wn, in_rms=in_rms, act_rms=act_rms)
                return _hook
            hooks.append(mod.register_forward_hook(_make_mlp_hook(mod)))
        elif isinstance(mod, AdaptiveLinear):
            n_linears += 1
            def _make_lin_hook(l_ref: AdaptiveLinear):
                def _hook(_mod, inp, _out):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    xf = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    l_ref.set_input_rms(xf.pow(2).mean(dim=0).sqrt())
                return _hook
            hooks.append(mod.register_forward_hook(_make_lin_hook(mod)))
        elif isinstance(mod, ShortlistLMHead):
            n_lm_heads += 1
            def _make_lmh_hook(h_ref: ShortlistLMHead):
                def _hook(_mod, _inp, out):
                    if not isinstance(out, torch.Tensor) or out.dim() < 2:
                        return
                    V = int(h_ref.lm_head.weight.shape[0])
                    if int(out.shape[-1]) != V:
                        return
                    # Rank vocab tokens by calibration probability mass (mean softmax + max logit bonus)
                    logits_2d = out.detach().float().reshape(-1, V)
                    probs_mean = F.softmax(logits_2d, dim=-1).mean(dim=0)
                    order = probs_mean.argsort(descending=True)
                    h_ref.set_active_vocab(order)
                return _hook
            hooks.append(mod.register_forward_hook(_make_lmh_hook(mod)))
        elif isinstance(mod, MoDBlock):
            n_blocks += 1
            def _make_blk_hook(b_name: str, b_ref: MoDBlock):
                def _hook(_mod, inp, out):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x_in = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    x_out_t = out[0] if isinstance(out, tuple) else out
                    if not isinstance(x_out_t, torch.Tensor):
                        return
                    x_out = x_out_t.detach().float().reshape(-1, x_out_t.shape[-1])
                    sim = float(F.cosine_similarity(x_in, x_out, dim=-1).mean().item())
                    b_ref.redundancy_score = sim
                    redundancy[b_name] = sim
                return _hook
            hooks.append(mod.register_forward_hook(_make_blk_hook(name, mod)))

    try:
        if isinstance(sample_inputs, torch.Tensor):
            model(sample_inputs)
        elif isinstance(sample_inputs, dict):
            model(**sample_inputs)
        elif isinstance(sample_inputs, (tuple, list)):
            model(*sample_inputs)
        else:
            model(sample_inputs)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return {
        "calibrated_mlps": n_mlps,
        "calibrated_linears": n_linears,
        "calibrated_blocks": n_blocks,
        "calibrated_lm_heads": n_lm_heads,
        "block_redundancy": redundancy,
    }


class Mamba2Scan(nn.Module):
    """Parallel associative linear recurrence scan `h[b, h, t] = a[b, h, t] * h[b, h, t-1] + x[b, h, t]` via Bean `tile_scan`."""

    def forward(self, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return ops.linear_recurrence_scan(a, x)


class GRNScan(nn.Module):
    """Parallel GRN-v3 gated decay scan `h[b, h, t] = g[b, h, t] * h[b, h, t-1] + (1 - g[b, h, t]) * x[b, h, t]` via Bean `tile_scan`."""

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return ops.grn_decay_scan(g, x)


__all__ = [
    "ATTN_SPARSITY_MODES",
    "AdaptiveLinear",
    "AdaptiveMLP",
    "AdaptiveSparseAttention",
    "BLOCK_MODES",
    "FP8FusedSwiGLUMLP",
    "GRNScan",
    "LINEAR_MODES",
    "LM_HEAD_MODES",
    "LOSSY_ATTN_MODES",
    "LOSSY_BLOCK_MODES",
    "LOSSY_LINEAR_MODES",
    "LOSSY_MLP_MODES",
    "MLP_MODES",
    "Mamba2Scan",
    "MoDBlock",
    "ShortlistLMHead",
    "SparseMoE",
    "calibrate_model_salience",
    "prune_24_magnitude",
    "prune_24_wanda",
    "supports_lowrank",
    "supports_mxfp4",
    "supports_sparse_24",
]
