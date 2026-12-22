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

LINEAR_MODES = ("bf16", "fp8_cached", "fp8_fwd", "fp8_all", "sparse_24")

ATTN_SPARSITY_MODES: Dict[str, Tuple[int, int]] = {
    # mode_name -> (window, sinks); window=0 means dense causal FlashAttention
    "dense": (0, 0),
    "window_1024": (1024, 0),
    "window_512": (512, 0),
    "sink4_win512": (512, 4),
    "sink4_win256": (256, 4),
    "sink4_win128": (128, 4),
}


def prune_24_magnitude(weight: torch.Tensor) -> torch.Tensor:
    """Prune `weight` (`[N, K]`) to exact 2:4 semi-structured sparsity along `K` (top-2 per 4)."""
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if K % 4 != 0:
        raise ValueError(f"2:4 pruning requires K % 4 == 0, got K={K}")
    w4 = weight.reshape(N, K // 4, 4)
    idx = w4.abs().topk(2, dim=-1).indices
    mask = torch.zeros_like(w4, dtype=torch.bool).scatter_(-1, idx, True)
    return (w4 * mask).reshape(N, K).contiguous()


def supports_sparse_24(in_features: int, out_features: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Check whether hardware 2:4 semi-structured `mma.sp` is supported for this shape/device."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return False
    if in_features % 64 != 0 or out_features % 64 != 0:
        return False
    return hasattr(torch.sparse, "to_sparse_semi_structured")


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
        self._sp24_cache: Optional[Tuple[int, torch.Tensor]] = None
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
        obj.set_mode(mode)
        return obj

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in LINEAR_MODES:
            raise ValueError(f"Unknown AdaptiveLinear mode {mode!r}; expected one of {LINEAR_MODES}")
        self._mode = mode

    def invalidate_cache(self) -> None:
        self._fp8_cache = None
        self._sp24_cache = None

    def _get_fp8_weight(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ver = int(self.weight._version)
        if self._fp8_cache is not None and self._fp8_cache[0] == ver:
            return self._fp8_cache[1], self._fp8_cache[2]
        with torch.no_grad():
            wq, sw = ops.fp8_quant_rowwise(self.weight.detach())
        self._fp8_cache = (ver, wq, sw)
        return wq, sw

    def _get_sparse24_weight(self) -> Optional[torch.Tensor]:
        if not supports_sparse_24(self.in_features, self.out_features, self.weight.dtype, self.weight.device):
            return None
        ver = int(self.weight._version)
        if self._sp24_cache is not None and self._sp24_cache[0] == ver:
            return self._sp24_cache[1]
        try:
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                w_pruned = prune_24_magnitude(self.weight.detach())
                w_sp = torch.sparse.to_sparse_semi_structured(w_pruned)
            self._sp24_cache = (ver, w_sp)
            return w_sp
        except Exception:
            return None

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
            wq, sw = self._get_fp8_weight()
            return ops.fp8_linear_prequant(x, wq, sw, self.bias)
        if m in ("fp8_fwd", "fp8_cached"):
            return ops.fp8_linear(x, self.weight, self.bias)
        if m == "fp8_all":
            return ops.fp8_linear_all(x, self.weight, self.bias)
        if m == "sparse_24":
            w_sp = self._get_sparse24_weight()
            if w_sp is not None and x.dim() >= 2:
                orig = x.shape
                x2 = x.contiguous().reshape(-1, self.in_features)
                if x2.shape[0] % 64 == 0:
                    out = F.linear(x2, w_sp, self.bias)
                    return out.reshape(*orig[:-1], self.out_features)
            # Graceful fallback to exact 2:4 pruned dense if M not 64-aligned
            w_pruned = prune_24_magnitude(self.weight) if self.in_features % 4 == 0 else self.weight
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
    "AdaptiveSparseAttention",
    "FP8FusedSwiGLUMLP",
    "GRNScan",
    "LINEAR_MODES",
    "Mamba2Scan",
    "SparseMoE",
    "prune_24_magnitude",
    "supports_sparse_24",
]
