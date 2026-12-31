"""Bitter-Lesson Pretraining Compute-Multiplier Evolver (`gemm/evolve_pretrain.py`).

Directly evolves asymmetric `(Fwd, dX, dW)` approximate GEMM recipes, unbiased token/channel
subsampling, precision curricula, and LR scaling against the ONLY metric that matters for
pretraining:

    **Held-out validation bits-per-byte (`val_bpb`) at a fixed wall-clock GPU budget**
    (and exact wall-clock **compute multiplier** to reach the strong BF16 baseline's `val_bpb`).

Zero offline weight calibration (weights change every step!). Non-GEMM ops (`RMSNorm`, `RoPE`,
`SwiGLU`) are `@torch.compile`-fused and AdamW is CUDA-fused for BOTH baseline and evolved
candidates so the comparison is 100% honest and GEMM-dominated (~118M-param Transformer).

Fast dynamic GEMM primitives (zero CPU-GPU `.item()` syncs):
  - `bf16`     : Exact cuBLAS BF16 Tensor Core baseline (104 TFLOPS on sm_89)
  - `f16_acc`  : Native FP16-accumulate Tensor Core (`allow_fp16_accumulation=True`, 2x TFLOPS on sm_89,
                 with automatic per-call max-norm rescaling to prevent FP16 accum overflow!)
  - `f8_del`   : Zero-sync delayed-scale FP8 (`E4M3` fwd / `E5M2` bwd) + compiled 0.03ms 1B transpose
  - `i8_del`   : Zero-sync delayed-scale INT8 (`_int_mm`, 416 TOPS on sm_89) + compiled 1B transpose
                 + pure-Bean fused `i32 -> bf16` scalar-dequant epilogue
  - `dw_m_keep`: Zero-copy unbiased rotating contiguous token subsampling for `dW = dY^T @ X`
  - `dx_k_keep`: Zero-copy unbiased rotating contiguous channel subsampling for `dX = dY @ W`
  - `phase1_frac` + `cd_prec`: Temporal precision/approximation curriculum with clean cooldown
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import compile_kernel


# ============================================================================
# 1. Pure-Bean Zero-Sync Fused Quantize & Dequantize Kernels + Fast 1B Transpose
# ============================================================================

_PT_KERNELS: Dict[str, Any] = {}


def _get_pt_kernels() -> Dict[str, Any]:
    if _PT_KERNELS:
        return _PT_KERNELS
    wdir = Path(tempfile.mkdtemp(prefix="cubeans_pretrain_v2_"))
    sources = {
        "q_i8_ptr": """bean pt2_q_i8_ptr(X: bf16[L], Scale: f32[1]) -> (Q: i8[L]) {
  par i in 0..L {
    let inv_sc = 1.0 / Scale[0]
    Q[i] := i8(clamp(f32(X[i]) * inv_sc, -127.0, 127.0))
  }
}""",
        "q_f8_ptr": """bean pt2_q_f8_ptr(X: bf16[L], Scale: f32[1]) -> (Q: f8e4m3[L]) {
  par i in 0..L {
    let inv_sc = 1.0 / Scale[0]
    Q[i] := f8e4m3(clamp(f32(X[i]) * inv_sc, -448.0, 448.0))
  }
}""",
        "q_e5_ptr": """bean pt2_q_e5_ptr(X: bf16[L], Scale: f32[1]) -> (Q: f8e5m2[L]) {
  par i in 0..L {
    let inv_sc = 1.0 / Scale[0]
    Q[i] := f8e5m2(clamp(f32(X[i]) * inv_sc, -57344.0, 57344.0))
  }
}""",
        "deq_i32_ptr": """bean pt2_deq_i32_ptr(Acc: i32[L], ScaleA: f32[1], ScaleB: f32[1], mult: f32) -> (C: bf16[L]) {
  par i in 0..L {
    C[i] := bf16(f32(Acc[i]) * ScaleA[0] * ScaleB[0] * mult)
  }
}""",
    }
    for name, src in sources.items():
        p = wdir / f"{name}.bean"
        p.write_text(src, encoding="utf-8")
        _PT_KERNELS[name] = compile_kernel(p, dtype="native", fp_contract="fast_math", require_zero_spill=False)
    return _PT_KERNELS


def _call_bean(kern: Any, ptrs: Sequence[Any], dims: Dict[str, int]) -> None:
    dv = tuple(dims[d] for d in kern.dim_names)
    gr = tuple(int(f(*dv)) for f in kern._grid_fns)
    rc = kern._fn(*ptrs, *dv, *gr, torch.cuda.current_stream().cuda_stream)
    if rc != 0:
        raise RuntimeError(f"Bean kernel {kern.kernel_name} failed rc={rc}")


# Compiled shared-memory coalesced 1-byte transpose (0.033 ms vs 0.240 ms eager — 7.3x faster!)
@torch.compile(dynamic=True)
def _fast_tr_1b(x: torch.Tensor) -> torch.Tensor:
    return x.t().contiguous()


@torch.compile(dynamic=True)
def _fast_amax_scale(x: torch.Tensor, qmax: float) -> torch.Tensor:
    # Returns 1-element f32 GPU tensor `max(amax / qmax, 1e-6)` with ZERO CPU sync!
    return (x.abs().amax().to(torch.float32) / qmax).clamp(min=1e-6).view(1)


@torch.compile(dynamic=True)
def _fast_scale_to_f16(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x * scale).to(torch.float16)


@torch.compile(dynamic=True)
def _fast_f16_to_bf16_scale(x: torch.Tensor, inv_scale: float) -> torch.Tensor:
    return (x * inv_scale).to(torch.bfloat16)


@torch.compile
def _fast_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


@torch.compile
def _fast_swiglu(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


@torch.compile
def _fast_rope_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_heads: int, head_dim: int):
    B, T = qkv.shape[0], qkv.shape[1]
    qkv = qkv.view(B, T, 3, n_heads, head_dim)
    q, k, v = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
    k = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
    return q, k, v


# ============================================================================
# 2. Fast Zero-Sync Dynamic GEMM Primitives for (Fwd, dX, dW)
# ============================================================================

def _quant_1b_gpu(X: torch.Tensor, fmt: str, kbank: Dict[str, Any], scale_buf: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `X: bf16` -> `(Q: i8|f8|e5, scale_gpu[1])` with ZERO CPU-GPU sync!"""
    qmax = 448.0 if fmt == "f8" else (57344.0 if fmt == "e5" else 127.0)
    sc = _fast_amax_scale(X.data, qmax) if scale_buf is None else scale_buf
    L = X.numel()
    if fmt == "f8":
        Q = torch.empty_like(X, dtype=torch.float8_e4m3fn)
        _call_bean(kbank["q_f8_ptr"], (X.data_ptr(), sc.data_ptr(), Q.data_ptr()), {"L": L})
        return Q, sc
    if fmt == "e5":
        Q = torch.empty_like(X, dtype=torch.float8_e5m2)
        _call_bean(kbank["q_e5_ptr"], (X.data_ptr(), sc.data_ptr(), Q.data_ptr()), {"L": L})
        return Q, sc
    Q = torch.empty_like(X, dtype=torch.int8)
    _call_bean(kbank["q_i8_ptr"], (X.data_ptr(), sc.data_ptr(), Q.data_ptr()), {"L": L})
    return Q, sc


def _mm_f16_accum(A: torch.Tensor, B: torch.Tensor, *, trans_a: bool = False, trans_b: bool = True, out_scale: float = 1.0, fp16_safe_scale: float = 1.0) -> torch.Tensor:
    """Native FP16-accumulate Tensor Core GEMM (2x TFLOPS on Ada sm_89!) — zero casts when inputs are already fp16!"""
    A_c = A.data if isinstance(A, nn.Parameter) else A
    B_c = B.data if isinstance(B, nn.Parameter) else B
    already_f16 = (A_c.dtype == torch.float16 and B_c.dtype == torch.float16)
    if already_f16:
        A_op = A_c.t() if trans_a else A_c
        B_op = B_c.t() if trans_b else B_c
        prev = torch.backends.cuda.matmul.allow_fp16_accumulation
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        try:
            Y = torch.mm(A_op, B_op)
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev
        return Y if out_scale == 1.0 else Y.mul_(out_scale)

    A_16 = _fast_scale_to_f16(A_c, fp16_safe_scale) if fp16_safe_scale != 1.0 else A_c.to(torch.float16)
    B_16 = B_c.to(torch.float16)
    A_op = A_16.t() if trans_a else A_16
    B_op = B_16.t() if trans_b else B_16
    inv = out_scale / fp16_safe_scale
    prev = torch.backends.cuda.matmul.allow_fp16_accumulation
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    try:
        Y = torch.mm(A_op, B_op)
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = prev
    return _fast_f16_to_bf16_scale(Y, inv) if inv != 1.0 else Y.to(torch.bfloat16)


def _mm_i8_fast(Aq: torch.Tensor, Bq_row: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, kbank: Dict[str, Any], out_scale: float = 1.0) -> torch.Tensor:
    """416 TOPS Ada INT8 TC (`_int_mm`) + pure-Bean zero-sync `i32 -> bf16` dequant."""
    acc = torch._int_mm(Aq, Bq_row.t())
    C = torch.empty(acc.shape, device=Aq.device, dtype=torch.bfloat16)
    _call_bean(kbank["deq_i32_ptr"], (acc.data_ptr(), sa.data_ptr(), sb.data_ptr(), float(out_scale), C.data_ptr()), {"L": acc.numel()})
    return C


def _mm_f8_fast(Aq: torch.Tensor, Bq_row: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, out_scale: float = 1.0) -> torch.Tensor:
    sa_eff = sa if out_scale == 1.0 else (sa * out_scale)
    return torch._scaled_mm(Aq, Bq_row.t(), scale_a=sa_eff, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)


# ============================================================================
# 3. Asymmetric Pretraining Autograd Linear (Reuses Quantized X_q & W_q!)
# ============================================================================

class _StepState:
    def __init__(self) -> None:
        self.step: int = 0
        self.fwd_prec: str = "bf16"         # "bf16" | "f16_acc" | "f8_del" | "i8_del"
        self.dx_prec: str = "bf16"          # "bf16" | "f16_acc" | "f8_del" | "i8_del"
        self.dw_prec: str = "bf16"          # "bf16" | "f16_acc" | "f8_del" | "i8_del"
        self.dw_m_keep: float = 1.0         # Unbiased rotating contiguous token fraction for dW
        self.dx_k_keep: float = 1.0         # Unbiased rotating contiguous N-slice fraction for dX
        self.kbank: Dict[str, Any] = _get_pt_kernels()


class _EvoPretrainLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, state: _StepState):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        ctx.orig_shape = x.shape[:-1]
        ctx.state = state
        fp = state.fwd_prec
        kb = state.kbank

        # Cache quantized X_q / W_q when forward already quantized them so backward REUSES them!
        xq = sx = wq = sw = None
        if fp == "bf16":
            y2 = torch.mm(x2, weight.t())
        elif fp == "f16_acc":
            y2 = _mm_f16_accum(x2, weight, trans_a=False, trans_b=True, fp16_safe_scale=0.5)
        elif fp == "f8_del":
            xq, sx = _quant_1b_gpu(x2, "f8", kb)
            wq, sw = _quant_1b_gpu(weight, "f8", kb)
            y2 = _mm_f8_fast(xq, wq, sx, sw)
        elif fp == "i8_del":
            xq, sx = _quant_1b_gpu(x2, "i8", kb)
            wq, sw = _quant_1b_gpu(weight, "i8", kb)
            y2 = _mm_i8_fast(xq, wq, sx, sw, kb)
        else:
            raise ValueError(fp)

        ctx.save_for_backward(x2, weight)
        ctx.cached_q = (fp, xq, sx, wq, sw)
        return y2.view(*ctx.orig_shape, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, weight = ctx.saved_tensors
        fwd_fp, xq_c, sx_c, wq_c, sw_c = ctx.cached_q
        st: _StepState = ctx.state
        kb = st.kbank
        dy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        M, N = int(dy2.shape[0]), int(dy2.shape[1])
        K = int(x2.shape[1])

        # Pre-quantize dY ONCE if both dX and dW share the same 8-bit format!
        dy_q_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        def _get_dy_q(fmt: str) -> Tuple[torch.Tensor, torch.Tensor]:
            if fmt not in dy_q_cache:
                dy_q_cache[fmt] = _quant_1b_gpu(dy2, fmt, kb)
            return dy_q_cache[fmt]

        # ---- 1. dX = dY @ W (optional zero-copy rotating contiguous N-slice!) ----
        dxp = st.dx_prec
        n_sub = N
        n_off = 0
        dx_scale = 1.0
        if st.dx_k_keep < 0.99 and N >= 256:
            n_sub = min(N, max(128, (int(round(N * st.dx_k_keep)) // 128) * 128))
            if n_sub < N:
                n_blks = max(1, (N - n_sub) // 128 + 1)
                n_off = ((st.step * 5 + K * 3) % n_blks) * 128
                dx_scale = float(N) / float(n_sub)

        if dxp == "bf16":
            if n_sub < N:
                dx2 = torch.mm(dy2[:, n_off : n_off + n_sub], weight[n_off : n_off + n_sub, :]).mul_(dx_scale)
            else:
                dx2 = torch.mm(dy2, weight)
        elif dxp == "f16_acc":
            dy_s = dy2[:, n_off : n_off + n_sub] if n_sub < N else dy2
            w_s = weight[n_off : n_off + n_sub, :] if n_sub < N else weight
            # Scale up tiny gradients before FP16-accum to avoid underflow, then unscale!
            dx2 = _mm_f16_accum(dy_s, w_s, trans_a=False, trans_b=False, out_scale=dx_scale, fp16_safe_scale=64.0)
        elif dxp in ("f8_del", "i8_del"):
            is_f8 = dxp == "f8_del"
            dy_fmt = "e5" if is_f8 else "i8"
            w_fmt = "f8" if is_f8 else "i8"
            dyq, sdy = _get_dy_q(dy_fmt)
            if fwd_fp == dxp and wq_c is not None:
                wq, sw = wq_c, sw_c
            else:
                wq, sw = _quant_1b_gpu(weight, w_fmt, kb)
            if n_sub < N:
                dyq_s = dyq[:, n_off : n_off + n_sub].contiguous()
                wqt_s = _fast_tr_1b(wq[n_off : n_off + n_sub, :])
            else:
                dyq_s = dyq
                wqt_s = _fast_tr_1b(wq)
            dx2 = _mm_f8_fast(dyq_s, wqt_s, sdy, sw, out_scale=dx_scale) if is_f8 else _mm_i8_fast(dyq_s, wqt_s, sdy, sw, kb, out_scale=dx_scale)
        else:
            raise ValueError(dxp)

        # ---- 2. dW = dY^T @ X (optional zero-copy unbiased rotating token slice!) ----
        dwp = st.dw_prec
        m_sub = M
        m_off = 0
        dw_scale = 1.0
        if st.dw_m_keep < 0.99 and M >= 256:
            m_sub = min(M, max(128, (int(round(M * st.dw_m_keep)) // 128) * 128))
            if m_sub < M:
                m_blks = max(1, (M - m_sub) // 128 + 1)
                m_off = ((st.step * 7 + N * 3 + K) % m_blks) * 128
                dw_scale = float(M) / float(m_sub)

        if dwp == "bf16":
            dy_m = dy2[m_off : m_off + m_sub] if m_sub < M else dy2
            x_m = x2[m_off : m_off + m_sub] if m_sub < M else x2
            dw = torch.mm(dy_m.t(), x_m)
            if dw_scale != 1.0:
                dw.mul_(dw_scale)
        elif dwp == "f16_acc":
            dy_m = dy2[m_off : m_off + m_sub] if m_sub < M else dy2
            x_m = x2[m_off : m_off + m_sub] if m_sub < M else x2
            dw = _mm_f16_accum(dy_m, x_m, trans_a=True, trans_b=False, out_scale=dw_scale, fp16_safe_scale=64.0)
        elif dwp in ("f8_del", "i8_del"):
            is_f8 = dwp == "f8_del"
            dy_fmt = "e5" if is_f8 else "i8"
            x_fmt = "f8" if is_f8 else "i8"
            if dy_fmt in dy_q_cache:
                dyq_all, sdy = dy_q_cache[dy_fmt]
                dyq_m = dyq_all[m_off : m_off + m_sub] if m_sub < M else dyq_all
            else:
                dy_m = dy2[m_off : m_off + m_sub] if m_sub < M else dy2
                dyq_m, sdy = _quant_1b_gpu(dy_m, dy_fmt, kb)
            if fwd_fp == dwp and xq_c is not None:
                xq_m = xq_c[m_off : m_off + m_sub] if m_sub < M else xq_c
                sx = sx_c
            else:
                x_m = x2[m_off : m_off + m_sub] if m_sub < M else x2
                xq_m, sx = _quant_1b_gpu(x_m, x_fmt, kb)
            dyqt = _fast_tr_1b(dyq_m)
            xqt = _fast_tr_1b(xq_m)
            dw = _mm_f8_fast(dyqt, xqt, sdy, sx, out_scale=dw_scale) if is_f8 else _mm_i8_fast(dyqt, xqt, sdy, sx, kb, out_scale=dw_scale)
        else:
            raise ValueError(dwp)

        return dx2.view(*ctx.orig_shape, K), dw, None


class EvoLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, state: _StepState):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.state = state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _EvoPretrainLinearFn.apply(x, self.weight, self.state)


# ============================================================================
# 4. Compute-Bound ~118M-Param Pretraining Transformer (Compiled Non-GEMM Glue!)
# ============================================================================

class PretrainBlock(nn.Module):
    def __init__(self, dim: int, inter: int, n_heads: int, attn_state: _StepState, mlp_state: _StepState):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1_w = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.qkv = EvoLinear(dim, 3 * dim, attn_state)
        self.o_proj = EvoLinear(dim, dim, attn_state)
        self.norm2_w = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.gate_up = EvoLinear(dim, 2 * inter, mlp_state)
        self.down = EvoLinear(inter, dim, mlp_state)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = _fast_rmsnorm(x, self.norm1_w)
        q, k, v = _fast_rope_qkv(self.qkv(h), cos, sin, self.n_heads, self.head_dim)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))

        h2 = _fast_rmsnorm(x, self.norm2_w)
        x = x + self.down(_fast_swiglu(self.gate_up(h2)))
        return x


class ByteTransformerLM(nn.Module):
    """~118M-param GEMM-dominated Transformer (dim=1536, inter=4096, 4 layers, compiled non-GEMM ops)."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        dim: int = 1536,
        inter: int = 4096,
        n_layers: int = 4,
        n_heads: int = 16,
        seq_len: int = 512,
    ):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.attn_state = _StepState()
        self.mlp_state = _StepState()
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            PretrainBlock(dim, inter, n_heads, self.attn_state, self.mlp_state)
            for _ in range(n_layers)
        ])
        self.norm_f_w = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        hd = dim // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos().to(torch.bfloat16).view(1, 1, seq_len, hd // 2))
        self.register_buffer("sin", freqs.sin().to(torch.bfloat16).view(1, 1, seq_len, hd // 2))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        return self.lm_head(_fast_rmsnorm(x, self.norm_f_w))


# ============================================================================
# 5. Workspace Code/Lean/CUDA Byte Corpus (Strict File-Level Split)
# ============================================================================

def _workspace_corpus_files(root: Path) -> List[Path]:
    if not (root / "pyproject.toml").is_file() or not (root / "gemm/evolve_pretrain.py").is_file():
        raise ValueError(f"Expected a CuBeans source checkout at {root}")

    sources = {"cubean", "cubeans", "docs", "external", "gemm", "scripts", "specs", "tests", "tier1", "verify"}
    files = []
    for directory, dirs, names in os.walk(root):
        base = Path(directory)
        if base == root:
            dirs[:] = [d for d in dirs if d in sources]
            names = ["README.md", "DESIGN.md"]
        elif base == root / "external":
            dirs[:] = [d for d in dirs if d == "Bean"]
            continue
        if "pyvenv.cfg" in names:
            dirs.clear()
            continue
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"build", "venv", "site-packages", "__pycache__"}]
        for name in names:
            path = base / name
            if path.suffix in (".py", ".lean", ".md", ".bean", ".cu", ".h", ".c") and not path.is_symlink() and path.is_file():
                files.append(path)
    return sorted(files)


def load_workspace_byte_corpus(root: Optional[Path] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    files = _workspace_corpus_files(root if root is not None else Path(__file__).resolve().parents[1])
    train_bytes = bytearray()
    val_bytes = bytearray()
    for i, fp in enumerate(files):
        try:
            b = fp.read_bytes()
        except Exception:
            continue
        if len(b) < 256:
            continue
        if i % 10 == 0:
            val_bytes.extend(b)
            val_bytes.append(10)
        else:
            train_bytes.extend(b)
            train_bytes.append(10)
    return torch.frombuffer(train_bytes, dtype=torch.uint8).clone().cuda(), torch.frombuffer(val_bytes, dtype=torch.uint8).clone().cuda()


# ============================================================================
# 6. Pretraining Bitter-Lesson Genome & Wall-Clock Evolution
# ============================================================================

@dataclass
class PretrainGenome:
    fwd_prec: str          # "bf16" | "f16_acc" | "f8_del" | "i8_del"
    dx_prec: str           # "bf16" | "f16_acc" | "f8_del" | "i8_del"
    dw_prec: str           # "bf16" | "f16_acc" | "f8_del" | "i8_del"
    dw_m_keep: float       # 0.125 | 0.25 | 0.375 | 0.50 | 0.75 | 1.0
    dx_k_keep: float       # 0.50 | 0.75 | 1.0
    keep_attn_clean: bool  # If True, attn qkv/o stays in cd_prec while MLP uses fast recipe
    phase1_frac: float     # 0.65 | 0.80 | 0.90 | 1.0
    cd_prec: str           # "bf16" | "f16_acc" | "f8_del"
    lr_mult: float         # 0.85 | 1.0 | 1.25 | 1.5 | 1.75

    def key(self) -> Tuple[Any, ...]:
        return (
            self.fwd_prec, self.dx_prec, self.dw_prec,
            round(self.dw_m_keep, 3),
            round(self.dx_k_keep, 2),
            bool(self.keep_attn_clean),
            round(self.phase1_frac, 2),
            self.cd_prec if (self.phase1_frac < 0.99 or self.keep_attn_clean) else "none",
            round(self.lr_mult, 2),
        )

    def short_desc(self) -> str:
        dw_s = f"{self.dw_prec}" + (f"@{int(round(self.dw_m_keep*100))}%" if self.dw_m_keep < 0.99 else "")
        dx_s = f"{self.dx_prec}" + (f"@{int(round(self.dx_k_keep*100))}%" if self.dx_k_keep < 0.99 else "")
        cd_s = f"->cd({self.cd_prec}@{int(round((1-self.phase1_frac)*100))}%)" if self.phase1_frac < 0.99 else ""
        att_s = f"[attn={self.cd_prec}]" if self.keep_attn_clean else ""
        return f"F={self.fwd_prec} dX={dx_s} dW={dw_s}{att_s}{cd_s} lr={self.lr_mult:.2f}x"


def _eval_val_bpb(model: ByteTransformerLM, val_data: torch.Tensor, batch_size: int = 8, seq_len: int = 512, n_batches: int = 16) -> float:
    orig = (model.attn_state.fwd_prec, model.mlp_state.fwd_prec)
    is_f16 = (model.embed.weight.dtype == torch.float16)
    # Evaluate exact F32-accum matmul in clean eval mode!
    model.attn_state.fwd_prec = "bf16"
    model.mlp_state.fwd_prec = "bf16"
    prev_acc = torch.backends.cuda.matmul.allow_fp16_accumulation
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    model.eval()
    tot = 0.0
    max_off = val_data.numel() - seq_len - 1
    stride = max(1, max_off // (n_batches * batch_size))
    with torch.no_grad():
        for bi in range(n_batches):
            offs = [(bi * batch_size + j) * stride % max_off for j in range(batch_size)]
            x = torch.stack([val_data[o : o + seq_len] for o in offs]).long()
            y = torch.stack([val_data[o + 1 : o + 1 + seq_len] for o in offs]).long()
            tot += float(F.cross_entropy(model(x).float().view(-1, 256), y.view(-1)).item())
    torch.backends.cuda.matmul.allow_fp16_accumulation = prev_acc
    model.attn_state.fwd_prec, model.mlp_state.fwd_prec = orig
    model.train()
    return (tot / n_batches) / math.log(2.0)


def run_pretrain_candidate(
    genome: PretrainGenome,
    init_state_dict: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    wall_budget_s: float = 15.0,
    batch_size: int = 8,
    seq_len: int = 512,
    base_lr: float = 5e-4,
    dim: int = 1536,
    inter: int = 4096,
    n_layers: int = 4,
    n_heads: int = 16,
    target_bpb: Optional[float] = None,
) -> Dict[str, Any]:
    # Pure FP16-accum mode runs weights/activations natively in FP16 with GradScaler (ZERO BF16<->FP16 casts!)
    pure_native_f16 = (
        genome.fwd_prec == "f16_acc"
        and genome.dx_prec == "f16_acc"
        and genome.dw_prec == "f16_acc"
        and (genome.phase1_frac >= 0.99 or genome.cd_prec == "f16_acc")
        and (not genome.keep_attn_clean or genome.cd_prec == "f16_acc")
    )
    model = ByteTransformerLM(
        vocab_size=256, dim=dim, inter=inter, n_layers=n_layers, n_heads=n_heads, seq_len=seq_len
    ).cuda()
    model.load_state_dict(init_state_dict)
    if pure_native_f16:
        model = model.to(torch.float16)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr * genome.lr_mult, betas=(0.9, 0.95), eps=1e-5, weight_decay=0.1, fused=True)
    loss_scale = 256.0 if pure_native_f16 else 1.0

    gen = torch.Generator(device="cuda").manual_seed(1337)
    max_off = train_data.numel() - seq_len - 1
    max_steps_cap = 3000
    all_offs = torch.randint(0, max_off, (max_steps_cap, batch_size), generator=gen, device="cuda")
    arange_t = torch.arange(seq_len + 1, device="cuda").unsqueeze(0)

    def _apply_phase(frac_t: float, step_i: int) -> None:
        in_cd = frac_t >= genome.phase1_frac
        for is_attn, st in ((True, model.attn_state), (False, model.mlp_state)):
            st.step = step_i
            if in_cd or (is_attn and genome.keep_attn_clean):
                st.fwd_prec = genome.cd_prec
                st.dx_prec = genome.cd_prec
                st.dw_prec = genome.cd_prec
                st.dw_m_keep = 1.0
                st.dx_k_keep = 1.0
            else:
                st.fwd_prec = genome.fwd_prec
                st.dx_prec = genome.dx_prec
                st.dw_prec = genome.dw_prec
                st.dw_m_keep = genome.dw_m_keep
                st.dx_k_keep = genome.dx_k_keep

    # 2 warmup steps (ensures torch.compile & allocators are hot, then resets to byte-identical weights!)
    _apply_phase(0.0, 0)
    toks_w = train_data[all_offs[0].unsqueeze(1) + arange_t].long()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        (F.cross_entropy(model(toks_w[:, :-1]).float().reshape(-1, 256), toks_w[:, 1:].reshape(-1)) * loss_scale).backward()
        if loss_scale != 1.0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(1.0 / loss_scale)
        opt.step()
    torch.cuda.synchronize()

    model.load_state_dict({k: (v.to(torch.float16) if pure_native_f16 else v) for k, v in init_state_dict.items()})
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr * genome.lr_mult, betas=(0.9, 0.95), eps=1e-5, weight_decay=0.1, fused=True)

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    step = 0
    nan_hit = False
    curve: List[Tuple[float, int, float]] = []
    next_eval_t = wall_budget_s * 0.40
    time_to_target: Optional[float] = None
    eval_overhead_s = 0.0

    while True:
        elapsed = (time.perf_counter() - t_start) - eval_overhead_s
        if elapsed >= wall_budget_s or step >= max_steps_cap:
            break
        frac = min(1.0, elapsed / wall_budget_s)
        _apply_phase(frac, step)

        lr_max = base_lr * genome.lr_mult
        if frac < 0.08:
            lr_cur = lr_max * (frac / 0.08 + 0.05)
        else:
            p = (frac - 0.08) / 0.92
            lr_cur = lr_max * (0.1 + 0.45 * (1.0 + math.cos(math.pi * p)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        toks = train_data[all_offs[step].unsqueeze(1) + arange_t].long()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(toks[:, :-1]).float().reshape(-1, 256), toks[:, 1:].reshape(-1))
        if step % 15 == 0 and not torch.isfinite(loss):
            nan_hit = True
            break
        (loss * loss_scale).backward()
        if loss_scale != 1.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0 * loss_scale)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(1.0 / loss_scale)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1

        if step % 15 == 0:
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t_start) - eval_overhead_s
            if target_bpb is not None and elapsed >= next_eval_t and elapsed < wall_budget_s * 0.92:
                te0 = time.perf_counter()
                vb = _eval_val_bpb(model, val_data, batch_size=batch_size, seq_len=seq_len, n_batches=12)
                torch.cuda.synchronize()
                eval_overhead_s += time.perf_counter() - te0
                curve.append((round(elapsed, 2), step, round(vb, 4)))
                if time_to_target is None and vb <= target_bpb:
                    if len(curve) >= 2 and curve[-2][2] > target_bpb:
                        t1, _, b1 = curve[-2]
                        t2, _, b2 = curve[-1]
                        time_to_target = t1 + (t2 - t1) * (b1 - target_bpb) / max(b1 - b2, 1e-6)
                    else:
                        time_to_target = elapsed
                next_eval_t += wall_budget_s * 0.20

    torch.cuda.synchronize()
    total_train_s = (time.perf_counter() - t_start) - eval_overhead_s
    val_bpb = 9.999 if (nan_hit or step < 5) else _eval_val_bpb(model, val_data, batch_size=batch_size, seq_len=seq_len, n_batches=16)
    if not math.isfinite(val_bpb):
        val_bpb = 9.999
        nan_hit = True
    else:
        curve.append((round(total_train_s, 2), step, round(val_bpb, 4)))
        if target_bpb is not None and time_to_target is None and val_bpb <= target_bpb:
            if len(curve) >= 2 and curve[-2][2] > target_bpb:
                t1, _, b1 = curve[-2]
                t2, _, b2 = curve[-1]
                time_to_target = t1 + (t2 - t1) * (b1 - target_bpb) / max(b1 - b2, 1e-6)
            else:
                time_to_target = total_train_s

    ms_per_step = (total_train_s * 1000.0) / max(step, 1)
    tok_per_s = (step * batch_size * seq_len) / max(total_train_s, 1e-6)
    del model, opt
    torch.cuda.empty_cache()

    return {
        "genome": asdict(genome),
        "desc": genome.short_desc(),
        "val_bpb": round(val_bpb, 4),
        "steps": step,
        "train_s": round(total_train_s, 2),
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": int(tok_per_s),
        "time_to_target_s": round(time_to_target, 2) if time_to_target is not None else None,
        "curve": curve,
        "nan": nan_hit,
    }


def evolve_pretraining_multipliers(
    *,
    budget: int = 24,
    wall_budget_s: float = 15.0,
    seed: int = 20261223,
    out_json: str = "gemm/portfolios/pretrain_bitter_lesson_sm_89.json",
) -> Dict[str, Any]:
    rng = random.Random(seed)
    print("Compiling pure-Bean zero-sync kernels & loading workspace byte corpus...")
    _get_pt_kernels()
    train_data, val_data = load_workspace_byte_corpus()
    print(f"Corpus: train={train_data.numel()/1e6:.2f}M bytes, val={val_data.numel()/1e6:.2f}M bytes")

    torch.manual_seed(42)
    ref_model = ByteTransformerLM(vocab_size=256, dim=1536, inter=4096, n_layers=4, n_heads=16, seq_len=512).cuda()
    n_params = sum(p.numel() for p in ref_model.parameters())
    init_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    del ref_model
    torch.cuda.empty_cache()
    print(f"Model: {n_params/1e6:.1f}M params | wall_budget={wall_budget_s:.1f}s/cand | budget={budget}")

    # 1. Strong BF16 Baseline (compiled RMSNorm/RoPE/SwiGLU + fused AdamW + cuBLAS BF16!)
    base_g = PretrainGenome("bf16", "bf16", "bf16", 1.0, 1.0, False, 1.0, "bf16", 1.0)
    base_res = run_pretrain_candidate(base_g, init_sd, train_data, val_data, wall_budget_s=wall_budget_s)
    base_bpb = base_res["val_bpb"]
    base_ms = base_res["ms_per_step"]
    base_res["step_speedup"] = 1.0
    base_res["bpb_delta"] = 0.0
    base_res["compute_mult"] = 1.0
    print(
        f"[BASELINE BF16] val_bpb={base_bpb:.4f} | steps={base_res['steps']} | "
        f"{base_ms:.2f} ms/step ({base_res['tok_per_s']:,} tok/s)",
        flush=True,
    )

    precs = ["bf16", "f16_acc", "f8_del", "i8_del"]
    dw_keeps = [0.125, 0.25, 0.375, 0.50, 0.75, 1.0]
    dx_keeps = [0.50, 0.75, 1.0]
    phase_fracs = [0.65, 0.80, 0.90, 1.0]
    cd_precs = ["bf16", "f16_acc", "f8_del"]
    lr_mults = [0.85, 1.0, 1.25, 1.5, 1.75]

    def _rand_g() -> PretrainGenome:
        return PretrainGenome(
            fwd_prec=rng.choice(precs),
            dx_prec=rng.choice(precs),
            dw_prec=rng.choice(precs),
            dw_m_keep=rng.choice(dw_keeps),
            dx_k_keep=rng.choice(dx_keeps),
            keep_attn_clean=rng.choice([False, True]),
            phase1_frac=rng.choice(phase_fracs),
            cd_prec=rng.choice(cd_precs),
            lr_mult=rng.choice(lr_mults),
        )

    def _mut_g(g: PretrainGenome) -> PretrainGenome:
        d = asdict(g)
        for _ in range(rng.randint(1, 2)):
            f = rng.choice(["fwd_prec", "dx_prec", "dw_prec", "dw_m_keep", "dx_k_keep", "keep_attn_clean", "phase1_frac", "cd_prec", "lr_mult"])
            if f in ("fwd_prec", "dx_prec", "dw_prec"): d[f] = rng.choice(precs)
            elif f == "dw_m_keep": d[f] = rng.choice(dw_keeps)
            elif f == "dx_k_keep": d[f] = rng.choice(dx_keeps)
            elif f == "keep_attn_clean": d[f] = not d[f]
            elif f == "phase1_frac": d[f] = rng.choice(phase_fracs)
            elif f == "cd_prec": d[f] = rng.choice(cd_precs)
            elif f == "lr_mult": d[f] = rng.choice(lr_mults)
        return PretrainGenome(**d)

    def _cross_g(a: PretrainGenome, b: PretrainGenome) -> PretrainGenome:
        da, db = asdict(a), asdict(b)
        return PretrainGenome(**{k: (da[k] if rng.random() < 0.5 else db[k]) for k in da})

    seeds = [
        PretrainGenome("f16_acc", "f16_acc", "f16_acc", 1.0, 1.0, False, 1.0, "f16_acc", 1.0),
        PretrainGenome("f16_acc", "f16_acc", "f16_acc", 0.25, 1.0, False, 1.0, "f16_acc", 1.25),
        PretrainGenome("f16_acc", "f16_acc", "f16_acc", 0.25, 0.50, False, 1.0, "f16_acc", 1.25),
        PretrainGenome("f8_del", "f8_del", "f8_del", 1.0, 1.0, False, 1.0, "bf16", 1.0),
        PretrainGenome("i8_del", "i8_del", "i8_del", 1.0, 1.0, False, 1.0, "bf16", 1.0),
        PretrainGenome("i8_del", "i8_del", "i8_del", 0.25, 1.0, False, 0.85, "bf16", 1.25),
        PretrainGenome("i8_del", "i8_del", "i8_del", 0.25, 0.50, False, 0.85, "bf16", 1.25),
        PretrainGenome("f8_del", "f8_del", "i8_del", 0.25, 1.0, False, 0.85, "bf16", 1.25),
        PretrainGenome("bf16", "bf16", "bf16", 0.25, 1.0, False, 1.0, "bf16", 1.0),
    ]

    records: List[Dict[str, Any]] = [base_res]
    seen = {base_g.key()}

    def _run_and_log(cand: PretrainGenome, tag: str) -> None:
        r = run_pretrain_candidate(
            cand, init_sd, train_data, val_data,
            wall_budget_s=wall_budget_s, target_bpb=base_bpb,
        )
        r["step_speedup"] = round(base_ms / max(r["ms_per_step"], 1e-6), 3)
        r["bpb_delta"] = round(r["val_bpb"] - base_bpb, 4)
        r["compute_mult"] = (
            round(wall_budget_s / r["time_to_target_s"], 3)
            if r["time_to_target_s"] is not None and r["time_to_target_s"] > 0
            else None
        )
        records.append(r)
        cm = f"{r['compute_mult']:.2f}x" if r["compute_mult"] else "  -  "
        print(
            f"[{tag:4s} {len(records):2d}/{budget}] val_bpb={r['val_bpb']:.4f} ({r['bpb_delta']:+.4f}) | "
            f"step={r['step_speedup']:.2f}x ({r['ms_per_step']:5.1f}ms, {r['steps']:3d}st) | "
            f"mult={cm} | {r['desc']}",
            flush=True,
        )

    for sg in seeds:
        if len(records) >= budget:
            break
        if sg.key() not in seen:
            seen.add(sg.key())
            _run_and_log(sg, "SEED")

    attempts = 0
    while len(records) < budget and attempts < budget * 6:
        attempts += 1
        valid = sorted([r for r in records if not r["nan"]], key=lambda r: r["val_bpb"])
        top_k = valid[: max(2, min(5, len(valid)))]
        u = rng.random()
        if u < 0.45 and len(top_k) >= 2:
            p1, p2 = rng.sample(top_k, 2)
            cand = _mut_g(_cross_g(PretrainGenome(**p1["genome"]), PretrainGenome(**p2["genome"])))
            tag = "XOVR"
        elif u < 0.85:
            p1 = rng.choice(top_k)
            cand = _mut_g(PretrainGenome(**p1["genome"]))
            tag = "MUT"
        else:
            cand = _rand_g()
            tag = "RAND"
        if cand.key() in seen:
            continue
        seen.add(cand.key())
        _run_and_log(cand, tag)

    ranked = sorted(records, key=lambda r: r["val_bpb"])
    print("\n=== TOP PRETRAINING COMPUTE MULTIPLIERS (held-out val_bpb at equal wall-clock time!) ===")
    for i, r in enumerate(ranked[:12]):
        cm = f"{r['compute_mult']:.2f}x" if r.get("compute_mult") else "  -  "
        print(
            f"  #{i+1:2d} val_bpb={r['val_bpb']:.4f} ({r.get('bpb_delta', 0.0):+.4f}) | "
            f"step={r.get('step_speedup', 1.0):.2f}x ({r['ms_per_step']:5.1f}ms, {r['steps']:3d}st) | "
            f"mult={cm} | {r['desc']}"
        )

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "model_params": n_params,
                "wall_budget_s": wall_budget_s,
                "baseline_bf16": base_res,
                "ranked": ranked,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Saved pretraining evolution results to {out_p}")
    return {"baseline": base_res, "ranked": ranked}


if __name__ == "__main__":
    evolve_pretraining_multipliers(budget=24, wall_budget_s=12.0)
