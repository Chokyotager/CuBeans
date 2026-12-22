"""3-Megakernel Split for End-to-End Transformer Training (`cubeans.mega.training`).

Implements the clean, O(1)-code-size 3-megakernel architecture on top of Bean v0.4-alpha.2
(`MegaGraph` + `MegaLayerLoop` + P0-5 BSHD FlashAttention + P1-8 Fused FA2 Backward + P2-12 `MegaParamTableLoop`):

  - **Megakernel 1 (`build_llama_fwd_loss_megagraph`)**:
      All `NUM_LAYERS` Transformer layers inside ONE native `MegaLayerLoop` (zero code duplication
      across layers — `L=2, 16, 32, 80` compile in ~3s!) + final RMSNorm + `lm_head` + CrossEntropy
      in ONE persistent CUDA launch.
  - **Megakernel 2 (`build_llama_bwd_megagraph`)**:
      `lm_head` `dH`/`dW` + final RMSNorm backward + reverse-order `NUM_LAYERS` Transformer backward
      inside ONE native `MegaLayerLoop` over reversed per-layer pointer arrays, writing every `dW*`
      straight into each parameter's native `p.grad` (zero copies, zero flattening!).
  - **Megakernel 3 (`MegaClipAdamW` in `optimizer_mega.py`)**:
      Dedicated high-occupancy (`<= 64 regs`) persistent `MegaParamTableLoop` global L2 grad-norm
      + clip + decoupled AdamW (`625 GB/s`, `1.53-1.92x` faster than PyTorch, zero flattening!).

Every mathematical op is a pure `.bean` spec; all execution scheduling, memory planning,
and Lean 4 `MegaSound` certification are delegated cleanly to upstream Bean v0.4.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from cubeans.mega.optimizer_mega import MegaClipAdamW
from cubeans.runtime.cache import get_default_cache
from cubeans.runtime.dispatch import get_hardware_summary
from cubeans.runtime.jit import ensure_bean_on_path, get_bean_version


# ============================================================================
# Pure-Bean Mathematical Specs for Training Megakernels 1 (Fwd+Loss) & 2 (Bwd)
# ============================================================================

def _cast_in(expr: str, dt: str) -> str:
    return f"f32({expr})" if dt != "f32" else expr


def _cast_out(expr: str, dt: str) -> str:
    return f"{dt}({expr})" if dt != "f32" else expr


def _rmsnorm_fwd_bean(dt: str) -> str:
    return f"""
bean trn_rmsnorm_fwd_{dt}(X: {dt}[M, D], W: {dt}[D]) -> (Y: {dt}[M, D], Rstd: f32[M]) {{
  par m in 0..M {{
    let s = tile_fold d in 0..D using Sum {{
      let v = {_cast_in("X[m, d]", dt)}
      v * v
    }}
    let inv = rsqrt(s / f32(D) + 1e-6)
    Rstd[m] := inv
    par d in 0..D {{
      Y[m, d] := {_cast_out(f"{_cast_in('X[m, d]', dt)} * inv * {_cast_in('W[d]', dt)}", dt)}
    }}
  }}
}}
"""


def _linear_fwd_bean(dt: str) -> str:
    return f"""
bean trn_linear_fwd_{dt}(X: {dt}[M, K], W: {dt}[N, K]) -> (Y: {dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      Y[m, n] := {_cast_out("contract(X[m, :], W[n, :]^T)", dt)}
    }}
  }}
}}
"""


def _linear_resid_fwd_bean(dt: str) -> str:
    return f"""
bean trn_linear_resid_fwd_{dt}(X: {dt}[M, K], W: {dt}[N, K], R: {dt}[M, N]) -> (Y: {dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      Y[m, n] := {_cast_out(f"{_cast_in('R[m, n]', dt)} + contract(X[m, :], W[n, :]^T)", dt)}
    }}
  }}
}}
"""


def _linear_add2_dx_bean(dt: str) -> str:
    """Fused `dX = dA @ Wa + dB @ Wb` (used for Gate+Up backward -> single kernel!)."""
    return f"""
bean trn_linear_add2_dx_{dt}(dA: {dt}[M, N], WaT: {dt}[K, N], dB: {dt}[M, N], WbT: {dt}[K, N]) -> (dX: {dt}[M, K]) {{
  par m in 0..M {{
    par k in 0..K {{
      dX[m, k] := {_cast_out("contract(dA[m, :], WaT[k, :]^T) + contract(dB[m, :], WbT[k, :]^T)", dt)}
    }}
  }}
}}
"""


def _copy_row_bean(dt: str) -> str:
    """Row-parallel 2D copy (`grid = (M, 1, 1)`): O(1) symbolic disjointness at any shape."""
    z = f"{_cast_in('X[m, clamp_idx(0, D)]', dt)} * 0.0"
    val = _cast_out(f"{_cast_in('X[m, d]', dt)} + dummy", dt)
    return f"""
bean trn_copy_row_{dt}(X: {dt}[M, D]) -> (Y: {dt}[M, D]) {{
  par m in 0..M {{
    let dummy = {z}
    par d in 0..D {{
      Y[m, d] := {val}
    }}
  }}
}}
"""


def _transpose2d_bean(dt: str) -> str:
    """Row-parallel 2D transpose (`grid = (C, 1, 1)`): coalesced writes & O(1) symbolic disjointness."""
    z = f"{_cast_in('A[clamp_idx(0, R), c]', dt)} * 0.0"
    val = _cast_out(f"{_cast_in('A[r, c]', dt)} + dummy", dt)
    return f"""
bean trn_transpose2d_{dt}(A: {dt}[R, C]) -> (AT: {dt}[C, R]) {{
  par c in 0..C {{
    let dummy = {z}
    par r in 0..R {{
      AT[c, r] := {val}
    }}
  }}
}}
"""


def _swiglu_fwd_bean(dt: str) -> str:
    z = f"{_cast_in('G[m, clamp_idx(0, I)]', dt)} * 0.0"
    return f"""
bean trn_swiglu_fwd_{dt}(G: {dt}[M, I], U: {dt}[M, I]) -> (Y: {dt}[M, I]) {{
  par m in 0..M {{
    let dummy = {z}
    par j in 0..I {{
      let g = {_cast_in("G[m, j]", dt)}
      let u = {_cast_in("U[m, j]", dt)}
      Y[m, j] := {_cast_out("(g * sigmoid(g)) * u + dummy", dt)}
    }}
  }}
}}
"""


def _swiglu_bwd_bean(dt: str) -> str:
    z = f"{_cast_in('G[m, clamp_idx(0, I)]', dt)} * 0.0"
    return f"""
bean trn_swiglu_bwd_{dt}(G: {dt}[M, I], U: {dt}[M, I], dY: {dt}[M, I]) -> (dG: {dt}[M, I], dU: {dt}[M, I]) {{
  par m in 0..M {{
    let dummy = {z}
    par j in 0..I {{
      let g = {_cast_in("G[m, j]", dt)}
      let u = {_cast_in("U[m, j]", dt)}
      let dy = {_cast_in("dY[m, j]", dt)}
      let s = sigmoid(g)
      let silu = g * s
      dU[m, j] := {_cast_out("dy * silu + dummy", dt)}
      dG[m, j] := {_cast_out("dy * u * (s + silu * (1.0 - s)) + dummy", dt)}
    }}
  }}
}}
"""


def _elem2d_sched() -> Dict[str, Any]:
    """Row-parallel 128-thread schedule (`p0.block_size=128`, `p1.unroll=4`) with coalesced writes."""
    return {"p0.block_size": 128, "p1.unroll": 4}


def _gemm_sched(dt: str) -> Dict[str, Any]:
    """Bean v0.4-alpha.2 TC-MMA schedule for 128-thread megakernels."""
    if dt in ("bf16", "f16"):
        return {
            "p0.tile_m": 64,
            "p1.tile_n": 64,
            "c0.mma_mode": "tc_mma",
            "c0.tile_k": 32,
            "c0.smem_prec": "native",
            "c0.pipe_stages": 2,
            "p0.warps_m": 2,
            "p1.warps_n": 2,
            "p1.epilogue_mode": "direct",
            "p0.cta_order": "row",
        }
    return {}


def _attn_fwd_sched(dt: str, head_dim: int = 64, seq_len: int = 64) -> Dict[str, Any]:
    """Bean v0.4-alpha.2 P0-5 BSHD TC-MMA FlashAttention forward schedule (fits 128 threads / 48 KB SMEM)."""
    hd_tile = 32 if head_dim <= 32 else (64 if head_dim <= 64 else 128)
    tc = 64 if (seq_len == 64 and head_dim <= 64) else 32
    tq = 64 if (seq_len == 64 and head_dim <= 64) else 32
    if dt in ("bf16", "f16"):
        return {
            "p0.tile_q": tq,
            "f0.tile_chunk": tc,
            "f0.mma_mode": "tc_mma",
            "f0.smem_prec": "native",
            "f0.q_resident": "reg",
            "f0.math_mode": "fast",
            "f0.head_dim_tile": hd_tile,
            "p0.cta_order": "row",
        }
    return {"p0.tile_q": tq, "f0.tile_chunk": tc, "f0.math_mode": "fast", "f0.head_dim_tile": hd_tile}


def _attn_bwd_sched(dt: str, head_dim: int = 64, seq_len: int = 64) -> Dict[str, Any]:
    """Bean v0.4-alpha.2 P1-8 BSHD TC-MMA FlashAttention backward schedule (`dQ` and fused `dK+dV`)."""
    hd_tile = 32 if head_dim <= 32 else (64 if head_dim <= 64 else 128)
    tc = 64 if (seq_len == 64 and head_dim <= 64) else 32
    tq = 64 if (seq_len == 64 and head_dim <= 64) else 32
    if dt in ("bf16", "f16"):
        return {
            "p0.tile_q": tq,
            "f0.tile_chunk": tc,
            "f0.mma_mode": "tc_mma",
            "f0.smem_prec": "native",
            "f0.q_resident": "reg",
            "f0.math_mode": "fast",
            "f0.head_dim_tile": hd_tile,
            "p0.cta_order": "row",
        }
    return {"p0.tile_q": tq, "f0.tile_chunk": tc, "f0.math_mode": "fast", "f0.head_dim_tile": hd_tile}


def _causal_attn_fwd_bean(dt: str) -> str:
    """Bean v0.4-alpha.2 P0-5 native BSHD `[B, T, H, HD]` Causal FlashAttention forward (zero 4D transposes!)."""
    return f"""
bean trn_causal_attn_fwd_{dt}(
    Q: {dt}[B, T, H, HD], K: {dt}[B, T, H, HD], V: {dt}[B, T, H, HD], inv_sqrt_hd: f32
) -> (O: {dt}[B, T, H, HD], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(HD) {{
          let s = contract(Q[b, q, h, :], K[b, kv, h, :]^T) * inv_sqrt_hd
          mask(kv <= q, (lift_lse(s), V[b, kv, h, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..HD {{
          O[b, q, h, d] := {_cast_out("mask(l > 0.0, o_vec[d] / l, 0.0)", dt)}
        }}
      }}
    }}
  }}
}}
"""


def _attn_bwd_pre_bean(dt: str) -> str:
    return f"""
bean trn_attn_bwd_pre_{dt}(O: {dt}[B, T, H, HD], dO: {dt}[B, T, H, HD]) -> (Delta: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let acc = tile_fold d in 0..HD using Sum {{
          {_cast_in("O[b, q, h, d]", dt)} * {_cast_in("dO[b, q, h, d]", dt)}
        }}
        Delta[b, h, q] := acc
      }}
    }}
  }}
}}
"""


def _attn_bwd_dq_bean(dt: str) -> str:
    """Bean v0.4-alpha.2 P1-8 BSHD TC-MMA FlashAttention backward `dQ` with causal IntervalSkip."""
    return f"""
bean trn_attn_bwd_dq_{dt}(
    Q: {dt}[B, T, H, HD], K: {dt}[B, T, H, HD], V: {dt}[B, T, H, HD],
    dO: {dt}[B, T, H, HD], LSE: f32[B, H, T], Delta: f32[B, H, T], inv_sqrt_hd: f32
) -> (dQ: {dt}[B, T, H, HD]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let dq_vec = tile_fold kv in 0..T using SumVec(HD) {{
          let s = contract(Q[b, q, h, :], K[b, kv, h, :]^T) * inv_sqrt_hd
          let dp = contract(dO[b, q, h, :], V[b, kv, h, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * inv_sqrt_hd
          mask(kv <= q, ds * K[b, kv, h, :], absent)
        }}
        par d in 0..HD {{
          dQ[b, q, h, d] := {_cast_out("dq_vec[d]", dt)}
        }}
      }}
    }}
  }}
}}
"""


def _attn_bwd_dkv_bean(dt: str) -> str:
    """Bean v0.4-alpha.2 P1-8 Fused BSHD TC-MMA FlashAttention backward `dK + dV` (`Product(SumVec, SumVec)`)."""
    return f"""
bean trn_attn_bwd_dkv_{dt}(
    Q: {dt}[B, T, H, HD], K: {dt}[B, T, H, HD], V: {dt}[B, T, H, HD],
    dO: {dt}[B, T, H, HD], LSE: f32[B, H, T], Delta: f32[B, H, T], inv_sqrt_hd: f32
) -> (dK: {dt}[B, T, H, HD], dV: {dt}[B, T, H, HD]) {{
  par b in 0..B {{
    par h in 0..H {{
      par kv in 0..T {{
        let (dk_vec, dv_vec) = tile_fold q in 0..T using Product(SumVec(HD), SumVec(HD)) {{
          let s = contract(K[b, kv, h, :], Q[b, q, h, :]^T) * inv_sqrt_hd
          let dp = contract(V[b, kv, h, :], dO[b, q, h, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * inv_sqrt_hd
          mask(q >= kv, (ds * Q[b, q, h, :], p * dO[b, q, h, :]), absent)
        }}
        par d in 0..HD {{
          dK[b, kv, h, d] := {_cast_out("dk_vec[d]", dt)}
          dV[b, kv, h, d] := {_cast_out("dv_vec[d]", dt)}
        }}
      }}
    }}
  }}
}}
"""


def _rmsnorm_bwd_dx_res_bean(dt: str) -> str:
    """Fused RMSNorm backward `dX` + residual skip add (`dH_out = dX_norm + dRes_in`)."""
    return f"""
bean trn_rmsnorm_bwd_dx_res_{dt}(
    X: {dt}[M, D], W: {dt}[D], dY: {dt}[M, D], dRes: {dt}[M, D], Rstd: f32[M]
) -> (dH: {dt}[M, D]) {{
  par m in 0..M {{
    let inv = Rstd[m]
    let dot = tile_fold d in 0..D using Sum {{
      {_cast_in("dY[m, d]", dt)} * {_cast_in("W[d]", dt)} * {_cast_in("X[m, d]", dt)} * inv
    }}
    let mean_dot = dot / f32(D)
    par d in 0..D {{
      let xh = {_cast_in("X[m, d]", dt)} * inv
      let dx = ({_cast_in("dY[m, d]", dt)} * {_cast_in("W[d]", dt)} - xh * mean_dot) * inv
      dH[m, d] := {_cast_out(f"dx + {_cast_in('dRes[m, d]', dt)}", dt)}
    }}
  }}
}}
"""


def _rmsnorm_bwd_dx_bean(dt: str) -> str:
    return f"""
bean trn_rmsnorm_bwd_dx_{dt}(
    X: {dt}[M, D], W: {dt}[D], dY: {dt}[M, D], Rstd: f32[M]
) -> (dH: {dt}[M, D]) {{
  par m in 0..M {{
    let inv = Rstd[m]
    let dot = tile_fold d in 0..D using Sum {{
      {_cast_in("dY[m, d]", dt)} * {_cast_in("W[d]", dt)} * {_cast_in("X[m, d]", dt)} * inv
    }}
    let mean_dot = dot / f32(D)
    par d in 0..D {{
      let xh = {_cast_in("X[m, d]", dt)} * inv
      let dx = ({_cast_in("dY[m, d]", dt)} * {_cast_in("W[d]", dt)} - xh * mean_dot) * inv
      dH[m, d] := {_cast_out("dx", dt)}
    }}
  }}
}}
"""


def _rmsnorm_bwd_dw_bean(dt: str) -> str:
    """Deterministic, zero-atomic `dW[d] = sum_m dY[m, d] * X[m, d] * Rstd[m]`."""
    return f"""
bean trn_rmsnorm_bwd_dw_{dt}(X: {dt}[M, D], dY: {dt}[M, D], Rstd: f32[M]) -> (dW: {dt}[D]) {{
  par d in 0..D {{
    let s = tile_fold m in 0..M using Sum {{
      {_cast_in("dY[m, d]", dt)} * {_cast_in("X[m, d]", dt)} * Rstd[m]
    }}
    dW[d] := {_cast_out("s", dt)}
  }}
}}
"""


def _ce_lse_loss_bean(dt: str) -> str:
    """CrossEntropy forward row LSE + loss (`grid=(M, 1, 1)`)."""
    return f"""
bean trn_ce_lse_loss_{dt}(Z: {dt}[M, V], Targets: i32[M]) -> (LossRow: f32[M], CeLse: f32[M]) {{
  par m in 0..M {{
    let tgt = Targets[m]
    let (mx, l) = tile_fold v in 0..V using OnlineLSE {{
      lift_lse({_cast_in("Z[m, v]", dt)})
    }}
    let lse = mx + log(l)
    CeLse[m] := lse
    LossRow[m] := lse - {_cast_in("Z[m, clamp_idx(tgt, V)]", dt)}
  }}
}}
"""


def _ce_dz_2d_bean(dt: str) -> str:
    """2D-tiled CrossEntropy `dLogits` (`mean` reduction): universal disjointness at any `M x V`."""
    return f"""
bean trn_ce_dz_{dt}(Z: {dt}[M, V], CeLse: f32[M], Targets: i32[M]) -> (dZ: {dt}[M, V]) {{
  par m in 0..M {{
    par v in 0..V {{
      let tgt = Targets[m]
      let p = exp({_cast_in("Z[m, v]", dt)} - CeLse[m])
      let ind = mask(v == tgt, 1.0, 0.0)
      dZ[m, v] := {_cast_out("(p - ind) / f32(M)", dt)}
    }}
  }}
}}
"""


def _linear_add3_dx_bean(dt: str) -> str:
    """Fused `dX = dQ @ Wq + dK @ Wk + dV @ Wv` in ONE kernel!"""
    return f"""
bean trn_linear_add3_dx_{dt}(
    dQ: {dt}[M, D], WqT: {dt}[D, D],
    dK: {dt}[M, D], WkT: {dt}[D, D],
    dV: {dt}[M, D], WvT: {dt}[D, D]
) -> (dX: {dt}[M, D]) {{
  par m in 0..M {{
    par k in 0..D {{
      dX[m, k] := {_cast_out("contract(dQ[m, :], WqT[k, :]^T) + contract(dK[m, :], WkT[k, :]^T) + contract(dV[m, :], WvT[k, :]^T)", dt)}
    }}
  }}
}}
"""


_LAYER_W_NAMES = ("norm1", "q", "k", "v", "o", "norm2", "gate", "up", "down")
_LAYER_S_SPECS = (
    ("h1", "dt", ("M", "D")),
    ("rstd1", "f32", ("M",)),
    ("xn1", "dt", ("M", "D")),
    ("q", "dt", ("M", "D")),
    ("k", "dt", ("M", "D")),
    ("v", "dt", ("M", "D")),
    ("o", "dt", ("M", "D")),
    ("lse", "f32", ("B", "NH", "T")),
    ("h2", "dt", ("M", "D")),
    ("rstd2", "f32", ("M",)),
    ("xn2", "dt", ("M", "D")),
    ("gate", "dt", ("M", "I")),
    ("up", "dt", ("M", "I")),
    ("sw", "dt", ("M", "I")),
)


# ============================================================================
# Megakernel 1: Native `MegaLayerLoop` Forward + Fused Loss (O(1) code size!)
# ============================================================================

def build_llama_fwd_loss_megagraph(
    *,
    num_layers: int = 2,
    dtype: str = "bf16",
    head_dim: int = 64,
    seq_len: int = 64,
    name: Optional[str] = None,
) -> Any:
    """Build **Megakernel 1**: O(1)-code-size `MegaLayerLoop` Forward + Final RMSNorm + LM Head + CE Loss.

    12 layer-loop nodes + 4 post-loop nodes regardless of `NUM_LAYERS` (`L = 1..80` compile in ~3s!).
    """
    ensure_bean_on_path()
    from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaLayerLoop, MegaNode

    gname = name or f"llama_mk1_loop_{dtype}"
    gemm_ov = _gemm_sched(dtype)
    attn_ov = _attn_fwd_sched(dtype, head_dim=head_dim, seq_len=seq_len)
    e2d_ov = _elem2d_sched()

    buffers: List[Any] = [
        MegaBuffer("H", dtype, ("M", "D"), kind="activation", owner="caller"),
        MegaBuffer("Targets", "i32", ("M",), kind="input", owner="caller"),
        MegaBuffer("LossRow", "f32", ("M",), kind="output", owner="caller"),
        MegaBuffer("dLogits", dtype, ("M", "V"), kind="output", owner="caller"),
        MegaBuffer("H_final", dtype, ("M", "D"), kind="output", owner="caller"),
        MegaBuffer("Rstd_final", "f32", ("M",), kind="output", owner="caller"),
        MegaBuffer("W_final", dtype, ("D",), kind="weight", owner="caller"),
        MegaBuffer("W_lm", dtype, ("V", "D"), kind="weight", owner="caller"),
        MegaBuffer("Logits", dtype, ("M", "V"), kind="scratch", owner="megakernel"),
        MegaBuffer("CeLse", "f32", ("M",), kind="scratch", owner="megakernel"),
        # Per-layer weight pointer arrays (`const T* const*`)
        MegaBuffer("W_norm1", dtype, ("D",), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_q", dtype, ("D", "D"), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_k", dtype, ("D", "D"), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_v", dtype, ("D", "D"), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_o", dtype, ("D", "D"), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_norm2", dtype, ("D",), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_gate", dtype, ("I", "D"), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_up", dtype, ("I", "D"), kind="weight", owner="layer_array", is_layer_array=True),
        MegaBuffer("W_down", dtype, ("D", "I"), kind="weight", owner="layer_array", is_layer_array=True),
    ]
    for sname, sdt_tag, shp in _LAYER_S_SPECS:
        sdt = dtype if sdt_tag == "dt" else sdt_tag
        buffers.append(MegaBuffer(f"S_{sname}", sdt, shp, kind="kv_cache", owner="layer_array", is_layer_array=True))

    loop_nodes = [
        MegaNode("l_sh1", f"trn_copy_row_{dtype}", _copy_row_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"X": BufferBinding("H", 0)}, output_bindings={"Y": BufferBinding("S_h1", 1)},
                 dim_bindings={"M": "M", "D": "D"}, stage=0, layer_scoped=True),
        MegaNode("l_n1", f"trn_rmsnorm_fwd_{dtype}", _rmsnorm_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H", 0), "W": BufferBinding("W_norm1", 0)},
                 output_bindings={"Y": BufferBinding("S_xn1", 1), "Rstd": BufferBinding("S_rstd1", 1)},
                 dim_bindings={"M": "M", "D": "D"}, stage=0, layer_scoped=True),
        MegaNode("l_q", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_xn1", 1), "W": BufferBinding("W_q", 0)},
                 output_bindings={"Y": BufferBinding("S_q", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"},
                 stage=1, layer_scoped=True),
        MegaNode("l_k", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_xn1", 1), "W": BufferBinding("W_k", 0)},
                 output_bindings={"Y": BufferBinding("S_k", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"},
                 stage=1, layer_scoped=True),
        MegaNode("l_v", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_xn1", 1), "W": BufferBinding("W_v", 0)},
                 output_bindings={"Y": BufferBinding("S_v", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"},
                 stage=1, layer_scoped=True),
        MegaNode("l_att", f"trn_causal_attn_fwd_{dtype}", _causal_attn_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(attn_ov),
                 input_bindings={"Q": BufferBinding("S_q", 1), "K": BufferBinding("S_k", 1), "V": BufferBinding("S_v", 1)},
                 output_bindings={"O": BufferBinding("S_o", 1), "LSE": BufferBinding("S_lse", 1)},
                 scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"},
                 dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=2, layer_scoped=True),
        MegaNode("l_o", f"trn_linear_resid_fwd_{dtype}", _linear_resid_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_o", 1), "W": BufferBinding("W_o", 0), "R": BufferBinding("S_h1", 1)},
                 output_bindings={"Y": BufferBinding("S_h2", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"},
                 stage=3, layer_scoped=True),
        MegaNode("l_n2", f"trn_rmsnorm_fwd_{dtype}", _rmsnorm_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("S_h2", 1), "W": BufferBinding("W_norm2", 0)},
                 output_bindings={"Y": BufferBinding("S_xn2", 1), "Rstd": BufferBinding("S_rstd2", 1)},
                 dim_bindings={"M": "M", "D": "D"}, stage=4, layer_scoped=True),
        MegaNode("l_g", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_xn2", 1), "W": BufferBinding("W_gate", 0)},
                 output_bindings={"Y": BufferBinding("S_gate", 1)}, dim_bindings={"M": "M", "K": "D", "N": "I"},
                 stage=5, layer_scoped=True),
        MegaNode("l_u", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_xn2", 1), "W": BufferBinding("W_up", 0)},
                 output_bindings={"Y": BufferBinding("S_up", 1)}, dim_bindings={"M": "M", "K": "D", "N": "I"},
                 stage=5, layer_scoped=True),
        MegaNode("l_sw", f"trn_swiglu_fwd_{dtype}", _swiglu_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"G": BufferBinding("S_gate", 1), "U": BufferBinding("S_up", 1)},
                 output_bindings={"Y": BufferBinding("S_sw", 1)}, dim_bindings={"M": "M", "I": "I"},
                 stage=6, layer_scoped=True),
        MegaNode("l_dn", f"trn_linear_resid_fwd_{dtype}", _linear_resid_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("S_sw", 1), "W": BufferBinding("W_down", 0), "R": BufferBinding("S_h2", 1)},
                 output_bindings={"Y": BufferBinding("H", 2)}, dim_bindings={"M": "M", "K": "I", "N": "D"},
                 stage=7, layer_scoped=True),
    ]

    post_nodes = [
        MegaNode("n_final_norm", f"trn_rmsnorm_fwd_{dtype}", _rmsnorm_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H", 2), "W": BufferBinding("W_final", 0)},
                 output_bindings={"Y": BufferBinding("H_final", 1), "Rstd": BufferBinding("Rstd_final", 1)},
                 dim_bindings={"M": "M", "D": "D"}, stage=8),
        MegaNode("n_lm_head", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("H_final", 1), "W": BufferBinding("W_lm", 0)},
                 output_bindings={"Y": BufferBinding("Logits", 1)}, dim_bindings={"M": "M", "K": "D", "N": "V"}, stage=9),
        MegaNode("n_ce_loss", f"trn_ce_lse_loss_{dtype}", _ce_lse_loss_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"Z": BufferBinding("Logits", 1), "Targets": BufferBinding("Targets", 0)},
                 output_bindings={"LossRow": BufferBinding("LossRow", 1), "CeLse": BufferBinding("CeLse", 1)},
                 dim_bindings={"M": "M", "V": "V"}, stage=10),
        MegaNode("n_ce_dz", f"trn_ce_dz_{dtype}", _ce_dz_2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides={"p0.tile_m": 8, "p1.tile_n": 16},
                 input_bindings={"Z": BufferBinding("Logits", 1), "CeLse": BufferBinding("CeLse", 1), "Targets": BufferBinding("Targets", 0)},
                 output_bindings={"dZ": BufferBinding("dLogits", 1)}, dim_bindings={"M": "M", "V": "V"}, stage=11),
    ]

    edges = [
        MegaEdge("e_n1_q", "l_n1", "l_q", "tile_dep", "S_xn1", 1),
        MegaEdge("e_n1_k", "l_n1", "l_k", "tile_dep", "S_xn1", 1),
        MegaEdge("e_n1_v", "l_n1", "l_v", "tile_dep", "S_xn1", 1),
        MegaEdge("e_q_a", "l_q", "l_att", "tile_dep", "S_q", 1),
        MegaEdge("e_k_a", "l_k", "l_att", "tile_dep", "S_k", 1),
        MegaEdge("e_v_a", "l_v", "l_att", "tile_dep", "S_v", 1),
        MegaEdge("e_a_o", "l_att", "l_o", "tile_dep", "S_o", 1),
        MegaEdge("e_sh1_o", "l_sh1", "l_o", "tile_dep", "S_h1", 1),
        MegaEdge("e_o_n2", "l_o", "l_n2", "tile_dep", "S_h2", 1),
        MegaEdge("e_n2_g", "l_n2", "l_g", "tile_dep", "S_xn2", 1),
        MegaEdge("e_n2_u", "l_n2", "l_u", "tile_dep", "S_xn2", 1),
        MegaEdge("e_g_sw", "l_g", "l_sw", "tile_dep", "S_gate", 1),
        MegaEdge("e_u_sw", "l_u", "l_sw", "tile_dep", "S_up", 1),
        MegaEdge("e_sw_dn", "l_sw", "l_dn", "tile_dep", "S_sw", 1),
        MegaEdge("e_o_dn", "l_o", "l_dn", "tile_dep", "S_h2", 1),
        MegaEdge("e_dn_fn", "l_dn", "n_final_norm", "tile_dep", "H", 2),
        MegaEdge("e_fn_lm", "n_final_norm", "n_lm_head", "tile_dep", "H_final", 1),
        MegaEdge("e_lm_ce", "n_lm_head", "n_ce_loss", "tile_dep", "Logits", 1),
        MegaEdge("e_lm_dz", "n_lm_head", "n_ce_dz", "tile_dep", "Logits", 1),
        MegaEdge("e_ce_dz", "n_ce_loss", "n_ce_dz", "tile_dep", "CeLse", 1),
    ]

    ll = MegaLayerLoop(
        loop_id="ll_fwd",
        num_layers_dim="NUM_LAYERS",
        body_node_ids=tuple(n.node_id for n in loop_nodes),
        layer_var="layer",
        layer_weight_buffers=tuple(f"W_{k}" for k in _LAYER_W_NAMES),
        layer_state_buffers=tuple(f"S_{s[0]}" for s in _LAYER_S_SPECS),
        carried_in_buffer="H",
        carried_out_buffer="H",
    )

    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=loop_nodes + post_nodes,
        edges=edges,
        dim_args=("B", "T", "M", "NH", "HD", "D", "I", "V", "NUM_LAYERS"),
        layer_loops=[ll],
        metadata={"architecture": "llama_mk1_loop_v04a2", "dtype": dtype, "default_num_layers": num_layers},
    )
    graph.validate()
    return graph


# ============================================================================
# Megakernel 2: Native `MegaLayerLoop` Reverse-Layer Backward (O(1) code size!)
# ============================================================================

def build_llama_bwd_megagraph(
    *,
    num_layers: int = 2,
    dtype: str = "bf16",
    head_dim: int = 64,
    seq_len: int = 64,
    name: Optional[str] = None,
) -> Any:
    """Build **Megakernel 2**: `lm_head` + final RMSNorm bwd + O(1)-code-size `MegaLayerLoop` reverse backward.

    Receives reversed per-layer pointer arrays `(W[L-1..0], S[L-1..0], dW[L-1..0])` so 1 layer
    and 80 layers compile to the exact same ~33-node CUDA device body!
    """
    ensure_bean_on_path()
    from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaLayerLoop, MegaNode

    gname = name or f"llama_mk2_loop_{dtype}"
    gemm_ov = _gemm_sched(dtype)
    gemm_1stg_ov = {**gemm_ov, **({"c0.pipe_stages": 1} if gemm_ov else {})}
    attn_bwd_ov = _attn_bwd_sched(dtype, head_dim=head_dim, seq_len=seq_len)
    e2d_ov = _elem2d_sched()

    buffers: List[Any] = [
        MegaBuffer("dLogits", dtype, ("M", "V"), kind="input", owner="caller"),
        MegaBuffer("H_final_in", dtype, ("M", "D"), kind="input", owner="caller"),
        MegaBuffer("H_final", dtype, ("M", "D"), kind="input", owner="caller"),
        MegaBuffer("Rstd_final", "f32", ("M",), kind="input", owner="caller"),
        MegaBuffer("W_final", dtype, ("D",), kind="weight", owner="caller"),
        MegaBuffer("W_lm", dtype, ("V", "D"), kind="weight", owner="caller"),
        MegaBuffer("dW_lm", dtype, ("V", "D"), kind="output", owner="caller"),
        MegaBuffer("dW_final", dtype, ("D",), kind="output", owner="caller"),
        # Carried backward activation gradient `dH`: pre-loop writes v1, loop reads v1 and writes v2!
        MegaBuffer("dH", dtype, ("M", "D"), kind="activation", owner="caller"),
        # Unaliased scratch buffers (each `phys_base=0` for universal disjointness!)
        MegaBuffer("dH_final", dtype, ("M", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("W_lm_T", dtype, ("D", "V"), kind="scratch", owner="megakernel"),
        MegaBuffer("dLogits_T", dtype, ("V", "M"), kind="scratch", owner="megakernel"),
        MegaBuffer("H_final_T", dtype, ("D", "M"), kind="scratch", owner="megakernel"),
    ]
    # Reversed per-layer weights, saved activations (read-only), and dW outputs (writable layer_state!)
    for wname, shp in (
        ("W_norm1", ("D",)), ("W_q", ("D", "D")), ("W_k", ("D", "D")),
        ("W_v", ("D", "D")), ("W_o", ("D", "D")), ("W_norm2", ("D",)),
        ("W_gate", ("I", "D")), ("W_up", ("I", "D")), ("W_down", ("D", "I")),
    ):
        buffers.append(MegaBuffer(wname, dtype, shp, kind="weight", owner="layer_array", is_layer_array=True))
        buffers.append(MegaBuffer("d" + wname, dtype, shp, kind="kv_cache", owner="layer_array", is_layer_array=True))
    for sname, sdt_tag, shp in _LAYER_S_SPECS:
        sdt = dtype if sdt_tag == "dt" else sdt_tag
        buffers.append(MegaBuffer(f"S_{sname}", sdt, shp, kind="weight", owner="layer_array", is_layer_array=True))

    # Shared layer-local scratch buffers (reused across all layers!)
    for scname, sdt, shp in (
        ("b_wdnT", dtype, ("I", "D")), ("b_dhT", dtype, ("D", "M")), ("b_sswT", dtype, ("I", "M")),
        ("b_dSw", dtype, ("M", "I")), ("b_dG", dtype, ("M", "I")), ("b_dU", dtype, ("M", "I")),
        ("b_dGT", dtype, ("I", "M")), ("b_dUT", dtype, ("I", "M")), ("b_xn2T", dtype, ("D", "M")),
        ("b_wgT", dtype, ("D", "I")), ("b_wuT", dtype, ("D", "I")), ("b_dXn2", dtype, ("M", "D")),
        ("b_dHm", dtype, ("M", "D")), ("b_woT", dtype, ("D", "D")), ("b_dHmT", dtype, ("D", "M")),
        ("b_soT", dtype, ("D", "M")), ("b_dAF", dtype, ("M", "D")),
        ("b_Del", "f32", ("B", "NH", "T")),
        ("b_dQF", dtype, ("M", "D")), ("b_dKF", dtype, ("M", "D")), ("b_dVF", dtype, ("M", "D")),
        ("b_dQT", dtype, ("D", "M")), ("b_dKT", dtype, ("D", "M")), ("b_dVT", dtype, ("D", "M")),
        ("b_xn1T", dtype, ("D", "M")), ("b_wqT", dtype, ("D", "D")), ("b_wkT", dtype, ("D", "D")),
        ("b_wvT", dtype, ("D", "D")), ("b_dXn1", dtype, ("M", "D")),
    ):
        buffers.append(MegaBuffer(scname, sdt, shp, kind="scratch", owner="megakernel"))

    pre_nodes = [
        MegaNode("b_wlm_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_lm", 0)}, output_bindings={"AT": BufferBinding("W_lm_T", 1)},
                 dim_bindings={"R": "V", "C": "D"}, stage=0),
        MegaNode("b_dl_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("dLogits", 0)}, output_bindings={"AT": BufferBinding("dLogits_T", 1)},
                 dim_bindings={"R": "M", "C": "V"}, stage=0),
        MegaNode("b_hf_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("H_final", 0)}, output_bindings={"AT": BufferBinding("H_final_T", 1)},
                 dim_bindings={"R": "M", "C": "D"}, stage=0),
        MegaNode("b_lm_dh", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("dLogits", 0), "W": BufferBinding("W_lm_T", 1)},
                 output_bindings={"Y": BufferBinding("dH_final", 1)}, dim_bindings={"M": "M", "K": "V", "N": "D"}, stage=1),
        MegaNode("b_lm_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("dLogits_T", 1), "W": BufferBinding("H_final_T", 1)},
                 output_bindings={"Y": BufferBinding("dW_lm", 1)}, dim_bindings={"M": "V", "K": "M", "N": "D"}, stage=1),
        MegaNode("b_fn_dx", f"trn_rmsnorm_bwd_dx_{dtype}", _rmsnorm_bwd_dx_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H_final_in", 0), "W": BufferBinding("W_final", 0), "dY": BufferBinding("dH_final", 1), "Rstd": BufferBinding("Rstd_final", 0)},
                 output_bindings={"dH": BufferBinding("dH", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=2),
        MegaNode("b_fn_dw", f"trn_rmsnorm_bwd_dw_{dtype}", _rmsnorm_bwd_dw_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H_final_in", 0), "dY": BufferBinding("dH_final", 1), "Rstd": BufferBinding("Rstd_final", 0)},
                 output_bindings={"dW": BufferBinding("dW_final", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=2),
    ]

    loop_nodes = [
        MegaNode("b_wdn_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_down", 0)}, output_bindings={"AT": BufferBinding("b_wdnT", 1)}, dim_bindings={"R": "D", "C": "I"}, stage=3, layer_scoped=True),
        MegaNode("b_dh_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("dH", 1)}, output_bindings={"AT": BufferBinding("b_dhT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=3, layer_scoped=True),
        MegaNode("b_ssw_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("S_sw", 0)}, output_bindings={"AT": BufferBinding("b_sswT", 1)}, dim_bindings={"R": "M", "C": "I"}, stage=3, layer_scoped=True),
        MegaNode("b_dn_dx", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("dH", 1), "W": BufferBinding("b_wdnT", 1)}, output_bindings={"Y": BufferBinding("b_dSw", 1)}, dim_bindings={"M": "M", "K": "D", "N": "I"}, stage=4, layer_scoped=True),
        MegaNode("b_dn_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dhT", 1), "W": BufferBinding("b_sswT", 1)}, output_bindings={"Y": BufferBinding("dW_down", 1)}, dim_bindings={"M": "D", "K": "M", "N": "I"}, stage=4, layer_scoped=True),
        MegaNode("b_sw", f"trn_swiglu_bwd_{dtype}", _swiglu_bwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"G": BufferBinding("S_gate", 0), "U": BufferBinding("S_up", 0), "dY": BufferBinding("b_dSw", 1)},
                 output_bindings={"dG": BufferBinding("b_dG", 1), "dU": BufferBinding("b_dU", 1)}, dim_bindings={"M": "M", "I": "I"}, stage=5, layer_scoped=True),
        MegaNode("b_dg_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("b_dG", 1)}, output_bindings={"AT": BufferBinding("b_dGT", 1)}, dim_bindings={"R": "M", "C": "I"}, stage=6, layer_scoped=True),
        MegaNode("b_du_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("b_dU", 1)}, output_bindings={"AT": BufferBinding("b_dUT", 1)}, dim_bindings={"R": "M", "C": "I"}, stage=6, layer_scoped=True),
        MegaNode("b_xn2_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("S_xn2", 0)}, output_bindings={"AT": BufferBinding("b_xn2T", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=6, layer_scoped=True),
        MegaNode("b_wg_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_gate", 0)}, output_bindings={"AT": BufferBinding("b_wgT", 1)}, dim_bindings={"R": "I", "C": "D"}, stage=6, layer_scoped=True),
        MegaNode("b_wu_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_up", 0)}, output_bindings={"AT": BufferBinding("b_wuT", 1)}, dim_bindings={"R": "I", "C": "D"}, stage=6, layer_scoped=True),
        MegaNode("b_g_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dGT", 1), "W": BufferBinding("b_xn2T", 1)}, output_bindings={"Y": BufferBinding("dW_gate", 1)}, dim_bindings={"M": "I", "K": "M", "N": "D"}, stage=7, layer_scoped=True),
        MegaNode("b_u_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dUT", 1), "W": BufferBinding("b_xn2T", 1)}, output_bindings={"Y": BufferBinding("dW_up", 1)}, dim_bindings={"M": "I", "K": "M", "N": "D"}, stage=7, layer_scoped=True),
        MegaNode("b_gu_dx", f"trn_linear_add2_dx_{dtype}", _linear_add2_dx_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_1stg_ov),
                 input_bindings={"dA": BufferBinding("b_dG", 1), "WaT": BufferBinding("b_wgT", 1), "dB": BufferBinding("b_dU", 1), "WbT": BufferBinding("b_wuT", 1)},
                 output_bindings={"dX": BufferBinding("b_dXn2", 1)}, dim_bindings={"M": "M", "N": "I", "K": "D"}, stage=7, layer_scoped=True),
        MegaNode("b_n2_dx", f"trn_rmsnorm_bwd_dx_res_{dtype}", _rmsnorm_bwd_dx_res_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("S_h2", 0), "W": BufferBinding("W_norm2", 0), "dY": BufferBinding("b_dXn2", 1), "dRes": BufferBinding("dH", 1), "Rstd": BufferBinding("S_rstd2", 0)},
                 output_bindings={"dH": BufferBinding("b_dHm", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=8, layer_scoped=True),
        MegaNode("b_n2_dw", f"trn_rmsnorm_bwd_dw_{dtype}", _rmsnorm_bwd_dw_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("S_h2", 0), "dY": BufferBinding("b_dXn2", 1), "Rstd": BufferBinding("S_rstd2", 0)},
                 output_bindings={"dW": BufferBinding("dW_norm2", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=8, layer_scoped=True),
        MegaNode("b_wo_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_o", 0)}, output_bindings={"AT": BufferBinding("b_woT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=9, layer_scoped=True),
        MegaNode("b_dhm_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("b_dHm", 1)}, output_bindings={"AT": BufferBinding("b_dHmT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=9, layer_scoped=True),
        MegaNode("b_so_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("S_o", 0)}, output_bindings={"AT": BufferBinding("b_soT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=9, layer_scoped=True),
        MegaNode("b_o_dx", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dHm", 1), "W": BufferBinding("b_woT", 1)}, output_bindings={"Y": BufferBinding("b_dAF", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"}, stage=10, layer_scoped=True),
        MegaNode("b_o_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dHmT", 1), "W": BufferBinding("b_soT", 1)}, output_bindings={"Y": BufferBinding("dW_o", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=10, layer_scoped=True),
        MegaNode("b_a_pre", f"trn_attn_bwd_pre_{dtype}", _attn_bwd_pre_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"O": BufferBinding("S_o", 0), "dO": BufferBinding("b_dAF", 1)}, output_bindings={"Delta": BufferBinding("b_Del", 1)}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=11, layer_scoped=True),
        MegaNode("b_a_dq", f"trn_attn_bwd_dq_{dtype}", _attn_bwd_dq_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(attn_bwd_ov),
                 input_bindings={"Q": BufferBinding("S_q", 0), "K": BufferBinding("S_k", 0), "V": BufferBinding("S_v", 0), "dO": BufferBinding("b_dAF", 1), "LSE": BufferBinding("S_lse", 0), "Delta": BufferBinding("b_Del", 1)},
                 output_bindings={"dQ": BufferBinding("b_dQF", 1)}, scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=12, layer_scoped=True),
        MegaNode("b_a_dkv", f"trn_attn_bwd_dkv_{dtype}", _attn_bwd_dkv_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(attn_bwd_ov),
                 input_bindings={"Q": BufferBinding("S_q", 0), "K": BufferBinding("S_k", 0), "V": BufferBinding("S_v", 0), "dO": BufferBinding("b_dAF", 1), "LSE": BufferBinding("S_lse", 0), "Delta": BufferBinding("b_Del", 1)},
                 output_bindings={"dK": BufferBinding("b_dKF", 1), "dV": BufferBinding("b_dVF", 1)}, scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=12, layer_scoped=True),
        MegaNode("b_dq_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("b_dQF", 1)}, output_bindings={"AT": BufferBinding("b_dQT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_dk_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("b_dKF", 1)}, output_bindings={"AT": BufferBinding("b_dKT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_dv_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("b_dVF", 1)}, output_bindings={"AT": BufferBinding("b_dVT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_xn1_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("S_xn1", 0)}, output_bindings={"AT": BufferBinding("b_xn1T", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_wq_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_q", 0)}, output_bindings={"AT": BufferBinding("b_wqT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_wk_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_k", 0)}, output_bindings={"AT": BufferBinding("b_wkT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_wv_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(e2d_ov),
                 input_bindings={"A": BufferBinding("W_v", 0)}, output_bindings={"AT": BufferBinding("b_wvT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=13, layer_scoped=True),
        MegaNode("b_q_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dQT", 1), "W": BufferBinding("b_xn1T", 1)}, output_bindings={"Y": BufferBinding("dW_q", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=14, layer_scoped=True),
        MegaNode("b_k_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dKT", 1), "W": BufferBinding("b_xn1T", 1)}, output_bindings={"Y": BufferBinding("dW_k", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=14, layer_scoped=True),
        MegaNode("b_v_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_ov),
                 input_bindings={"X": BufferBinding("b_dVT", 1), "W": BufferBinding("b_xn1T", 1)}, output_bindings={"Y": BufferBinding("dW_v", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=14, layer_scoped=True),
        MegaNode("b_qkv_dx", f"trn_linear_add3_dx_{dtype}", _linear_add3_dx_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 sched_overrides=dict(gemm_1stg_ov),
                 input_bindings={"dQ": BufferBinding("b_dQF", 1), "WqT": BufferBinding("b_wqT", 1), "dK": BufferBinding("b_dKF", 1), "WkT": BufferBinding("b_wkT", 1), "dV": BufferBinding("b_dVF", 1), "WvT": BufferBinding("b_wvT", 1)},
                 output_bindings={"dX": BufferBinding("b_dXn1", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=14, layer_scoped=True),
        MegaNode("b_n1_dx", f"trn_rmsnorm_bwd_dx_res_{dtype}", _rmsnorm_bwd_dx_res_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("S_h1", 0), "W": BufferBinding("W_norm1", 0), "dY": BufferBinding("b_dXn1", 1), "dRes": BufferBinding("b_dHm", 1), "Rstd": BufferBinding("S_rstd1", 0)},
                 output_bindings={"dH": BufferBinding("dH", 2)}, dim_bindings={"M": "M", "D": "D"}, stage=15, layer_scoped=True),
        MegaNode("b_n1_dw", f"trn_rmsnorm_bwd_dw_{dtype}", _rmsnorm_bwd_dw_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("S_h1", 0), "dY": BufferBinding("b_dXn1", 1), "Rstd": BufferBinding("S_rstd1", 0)},
                 output_bindings={"dW": BufferBinding("dW_norm1", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=15, layer_scoped=True),
    ]

    edges = [
        # Pre-loop edges
        MegaEdge("eb_wlm_dh", "b_wlm_t", "b_lm_dh", "tile_dep", "W_lm_T", 1),
        MegaEdge("eb_dl_dw", "b_dl_t", "b_lm_dw", "tile_dep", "dLogits_T", 1),
        MegaEdge("eb_hf_dw", "b_hf_t", "b_lm_dw", "tile_dep", "H_final_T", 1),
        MegaEdge("eb_dh_fnx", "b_lm_dh", "b_fn_dx", "tile_dep", "dH_final", 1),
        MegaEdge("eb_dh_fnw", "b_lm_dh", "b_fn_dw", "tile_dep", "dH_final", 1),
        # Pre-loop -> loop edges (`wait_mult_kind="one"`)
        MegaEdge("eb_dh_t", "b_fn_dx", "b_dh_t", "tile_dep", "dH", 1),
        MegaEdge("eb_dh_dnx", "b_fn_dx", "b_dn_dx", "tile_dep", "dH", 1),
        MegaEdge("eb_dh_n2x", "b_fn_dx", "b_n2_dx", "tile_dep", "dH", 1),
        # Intra-loop edges
        MegaEdge("eb_wdn_dx", "b_wdn_t", "b_dn_dx", "tile_dep", "b_wdnT", 1),
        MegaEdge("eb_dht_dw", "b_dh_t", "b_dn_dw", "tile_dep", "b_dhT", 1),
        MegaEdge("eb_ssw_dw", "b_ssw_t", "b_dn_dw", "tile_dep", "b_sswT", 1),
        MegaEdge("eb_dn_sw", "b_dn_dx", "b_sw", "tile_dep", "b_dSw", 1),
        MegaEdge("eb_sw_dgt", "b_sw", "b_dg_t", "tile_dep", "b_dG", 1),
        MegaEdge("eb_sw_dut", "b_sw", "b_du_t", "tile_dep", "b_dU", 1),
        MegaEdge("eb_sw_gug", "b_sw", "b_gu_dx", "tile_dep", "b_dG", 1),
        MegaEdge("eb_sw_guu", "b_sw", "b_gu_dx", "tile_dep", "b_dU", 1),
        MegaEdge("eb_dgt_gdw", "b_dg_t", "b_g_dw", "tile_dep", "b_dGT", 1),
        MegaEdge("eb_xn2_gdw", "b_xn2_t", "b_g_dw", "tile_dep", "b_xn2T", 1),
        MegaEdge("eb_dut_udw", "b_du_t", "b_u_dw", "tile_dep", "b_dUT", 1),
        MegaEdge("eb_xn2_udw", "b_xn2_t", "b_u_dw", "tile_dep", "b_xn2T", 1),
        MegaEdge("eb_wgt_dx", "b_wg_t", "b_gu_dx", "tile_dep", "b_wgT", 1),
        MegaEdge("eb_wut_dx", "b_wu_t", "b_gu_dx", "tile_dep", "b_wuT", 1),
        MegaEdge("eb_gu_n2x", "b_gu_dx", "b_n2_dx", "tile_dep", "b_dXn2", 1),
        MegaEdge("eb_gu_n2w", "b_gu_dx", "b_n2_dw", "tile_dep", "b_dXn2", 1),
        MegaEdge("eb_n2_dhmt", "b_n2_dx", "b_dhm_t", "tile_dep", "b_dHm", 1),
        MegaEdge("eb_n2_odx", "b_n2_dx", "b_o_dx", "tile_dep", "b_dHm", 1),
        MegaEdge("eb_n2_n1x", "b_n2_dx", "b_n1_dx", "tile_dep", "b_dHm", 1),
        MegaEdge("eb_wo_odx", "b_wo_t", "b_o_dx", "tile_dep", "b_woT", 1),
        MegaEdge("eb_dhmt_odw", "b_dhm_t", "b_o_dw", "tile_dep", "b_dHmT", 1),
        MegaEdge("eb_sot_odw", "b_so_t", "b_o_dw", "tile_dep", "b_soT", 1),
        MegaEdge("eb_odx_pre", "b_o_dx", "b_a_pre", "tile_dep", "b_dAF", 1),
        MegaEdge("eb_odx_dq", "b_o_dx", "b_a_dq", "tile_dep", "b_dAF", 1),
        MegaEdge("eb_odx_dkv", "b_o_dx", "b_a_dkv", "tile_dep", "b_dAF", 1),
        MegaEdge("eb_pre_dq", "b_a_pre", "b_a_dq", "tile_dep", "b_Del", 1),
        MegaEdge("eb_pre_dkv", "b_a_pre", "b_a_dkv", "tile_dep", "b_Del", 1),
        MegaEdge("eb_dqf_t", "b_a_dq", "b_dq_t", "tile_dep", "b_dQF", 1),
        MegaEdge("eb_dkf_t", "b_a_dkv", "b_dk_t", "tile_dep", "b_dKF", 1),
        MegaEdge("eb_dvf_t", "b_a_dkv", "b_dv_t", "tile_dep", "b_dVF", 1),
        MegaEdge("eb_dqf_dx", "b_a_dq", "b_qkv_dx", "tile_dep", "b_dQF", 1),
        MegaEdge("eb_dkf_dx", "b_a_dkv", "b_qkv_dx", "tile_dep", "b_dKF", 1),
        MegaEdge("eb_dvf_dx", "b_a_dkv", "b_qkv_dx", "tile_dep", "b_dVF", 1),
        MegaEdge("eb_dqt_dw", "b_dq_t", "b_q_dw", "tile_dep", "b_dQT", 1),
        MegaEdge("eb_dkt_dw", "b_dk_t", "b_k_dw", "tile_dep", "b_dKT", 1),
        MegaEdge("eb_dvt_dw", "b_dv_t", "b_v_dw", "tile_dep", "b_dVT", 1),
        MegaEdge("eb_xn1_qdw", "b_xn1_t", "b_q_dw", "tile_dep", "b_xn1T", 1),
        MegaEdge("eb_xn1_kdw", "b_xn1_t", "b_k_dw", "tile_dep", "b_xn1T", 1),
        MegaEdge("eb_xn1_vdw", "b_xn1_t", "b_v_dw", "tile_dep", "b_xn1T", 1),
        MegaEdge("eb_wqt_dx", "b_wq_t", "b_qkv_dx", "tile_dep", "b_wqT", 1),
        MegaEdge("eb_wkt_dx", "b_wk_t", "b_qkv_dx", "tile_dep", "b_wkT", 1),
        MegaEdge("eb_wvt_dx", "b_wv_t", "b_qkv_dx", "tile_dep", "b_wvT", 1),
        MegaEdge("eb_qkv_n1x", "b_qkv_dx", "b_n1_dx", "tile_dep", "b_dXn1", 1),
        MegaEdge("eb_qkv_n1w", "b_qkv_dx", "b_n1_dw", "tile_dep", "b_dXn1", 1),
        # Explicit P2-12 WAR edge: ensure `b_dh_t` finishes reading `dH(v1)` before `b_n1_dx` writes `dH(v2)`!
        MegaEdge("eb_war_dh", "b_dh_t", "b_n1_dx", "tile_dep", "dH", 1, dep_kind="war"),
    ]

    ll = MegaLayerLoop(
        loop_id="ll_bwd",
        num_layers_dim="NUM_LAYERS",
        body_node_ids=tuple(n.node_id for n in loop_nodes),
        layer_var="layer",
        layer_weight_buffers=(
            tuple(f"W_{k}" for k in _LAYER_W_NAMES)
            + tuple(f"S_{s[0]}" for s in _LAYER_S_SPECS)
        ),
        layer_state_buffers=tuple(f"dW_{k}" for k in _LAYER_W_NAMES),
        carried_in_buffer="dH",
        carried_out_buffer="dH",
    )

    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=pre_nodes + loop_nodes,
        edges=edges,
        dim_args=("B", "T", "M", "NH", "HD", "D", "I", "V", "NUM_LAYERS"),
        layer_loops=[ll],
        metadata={"architecture": "llama_mk2_loop_v04a2", "dtype": dtype, "default_num_layers": num_layers},
    )
    graph.validate()
    return graph


def _compile_cached_mega_so(
    graph: Any,
    dims: Dict[str, int],
    *,
    block_threads: int = 128,
    max_regs: int = 168,
    scheduling_mode: str = "static",
    num_ctas: Optional[int] = None,
    q_vec: Optional[List[int]] = None,
    use_arena: bool = True,
) -> Tuple[Any, Any, Any, Any, int]:
    """Plan scratch arena (optional), emit, compile (disk-cached), and load a Bean v0.4 megakernel."""
    ensure_bean_on_path()
    from bean_mega_emit import emit_mega_cuda
    from bean_mega_plan import plan_megakernel_memory
    from bean_sched import MegaEnvelope
    from cubeans.evolve.mega import apply_mega_genome, derive_mega_genome_schema

    hw = get_hardware_summary()
    sm_count = max(1, int(hw.sm_count or 64))
    if q_vec is not None:
        schema, op_knames = derive_mega_genome_schema(graph, arch=hw.arch)
        g_p, env, plan, sched_mode, eff_ctas, _cfg = apply_mega_genome(
            graph, schema, q_vec, dims, arch=hw.arch, sm_count=sm_count, op_knob_names=op_knames
        )
    else:
        # 2 persistent CTAs/SM hides DRAM/SMEM latency across GEMM + memory-bound stages (+18% MK1 / +35% MK2!)
        eff_ctas = int(num_ctas or (sm_count * 2))
        if use_arena:
            plan = plan_megakernel_memory(graph, dims, strategy="best_fit")
            g_p = plan.apply_to_graph(graph)
        else:
            plan = None
            g_p = graph
        env = MegaEnvelope.for_arch(hw.arch, block_threads=block_threads, max_regs=max_regs, max_smem_bytes=49152, zero_spill=True)
        sched_mode = scheduling_mode

    em = emit_mega_cuda(g_p, dims, envelope=env, scheduling_mode=sched_mode, num_ctas=eff_ctas, allow_fallback=False)

    cache = get_default_cache()
    bver = get_bean_version()
    h = hashlib.sha256(f"{bver}:{hw.arch}:{em.cu_sha256}".encode("utf-8")).hexdigest()[:16]
    so_dir = cache.root / "mega" / bver / hw.arch
    so_dir.mkdir(parents=True, exist_ok=True)
    so_p = so_dir / f"{graph.name}_{h}.so"
    if not so_p.exists():
        cu_p = so_dir / f"{graph.name}_{h}.cu"
        cu_p.write_text(em.cu_source, encoding="utf-8")
        r = subprocess.run(
            [hw.nvcc_path, "-std=c++17", "-O3", "--use_fast_math", f"-arch={hw.arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
            capture_output=True, text=True, timeout=120,
        )
        if r.returncode != 0:
            raise RuntimeError(f"nvcc failed compiling {graph.name}:\n{r.stderr[-800:]}")
    lib = ct.CDLL(str(so_p))
    fn = getattr(lib, em.launcher_name)
    fn.argtypes = (
        [ct.c_void_p] * len(em.abi_buffer_order)
        + [ct.c_int] * len(em.abi_dim_order)
        + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    )
    fn.restype = ct.c_int
    return lib, fn, em, plan, eff_ctas


class ThreeMegaLlamaTrainer:
    """Complete O(1)-Code-Size 3-Megakernel Split Trainer (`MK1 Fwd+Loss -> MK2 Bwd -> MK3 ClipAdamW`).

    Uses native Bean `MegaLayerLoop` for BOTH MK1 and MK2 so `L=2, 16, 32, 80` layers compile
    in ~5 seconds total and run in exactly 3 persistent CUDA kernel launches per training step!
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        intermediate_size: int,
        vocab_size: int,
        dtype: str = "bf16",
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        q_mk1: Optional[List[int]] = None,
        q_mk2: Optional[List[int]] = None,
        scheduling_mode: str = "static",
        num_ctas: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.dtype = dtype
        self.tdt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype]
        self.dev = torch.device("cuda")
        self.L = int(num_layers)
        D = int(num_heads * head_dim)
        M = int(batch_size * seq_len)
        self.dims = dict(
            B=batch_size, T=seq_len, M=M, NH=num_heads, HD=head_dim,
            D=D, I=intermediate_size, V=vocab_size, NUM_LAYERS=self.L,
        )

        self.layers = nn.ModuleList([
            nn.ParameterDict({
                "norm1": nn.Parameter(torch.ones(D, device=self.dev, dtype=self.tdt)),
                "q": nn.Parameter(torch.randn(D, D, device=self.dev, dtype=self.tdt) * (D ** -0.5)),
                "k": nn.Parameter(torch.randn(D, D, device=self.dev, dtype=self.tdt) * (D ** -0.5)),
                "v": nn.Parameter(torch.randn(D, D, device=self.dev, dtype=self.tdt) * (D ** -0.5)),
                "o": nn.Parameter(torch.randn(D, D, device=self.dev, dtype=self.tdt) * (D ** -0.5)),
                "norm2": nn.Parameter(torch.ones(D, device=self.dev, dtype=self.tdt)),
                "gate": nn.Parameter(torch.randn(intermediate_size, D, device=self.dev, dtype=self.tdt) * (D ** -0.5)),
                "up": nn.Parameter(torch.randn(intermediate_size, D, device=self.dev, dtype=self.tdt) * (D ** -0.5)),
                "down": nn.Parameter(torch.randn(D, intermediate_size, device=self.dev, dtype=self.tdt) * (intermediate_size ** -0.5)),
            })
            for _ in range(self.L)
        ])
        self.w_final = nn.Parameter(torch.ones(D, device=self.dev, dtype=self.tdt))
        self.w_lm = nn.Parameter(torch.randn(vocab_size, D, device=self.dev, dtype=self.tdt) * (D ** -0.5))
        self.all_params = list(self.layers.parameters()) + [self.w_final, self.w_lm]

        # MK3: Persistent P2-12 MegaParamTableLoop Global Grad-Norm Clip + Decoupled AdamW (zero flattening!)
        n_tot = sum(p.numel() for p in self.all_params)
        chunk_sz = 32768 if n_tot >= 1_000_000 else 4096
        self.optimizer = MegaClipAdamW(
            self.all_params, lr=lr, weight_decay=weight_decay, max_grad_norm=max_grad_norm, chunk_size=chunk_sz
        )

        # Build & compile O(1)-code-size MegaLayerLoop MK1 (Fwd+Loss) and MK2 (Backward)
        self.g_mk1 = build_llama_fwd_loss_megagraph(num_layers=self.L, dtype=dtype, head_dim=head_dim, seq_len=seq_len)
        self.g_mk2 = build_llama_bwd_megagraph(num_layers=self.L, dtype=dtype, head_dim=head_dim, seq_len=seq_len)
        self._lib1, self._fn1, self._em1, self._plan1, self._ctas1 = _compile_cached_mega_so(
            self.g_mk1, self.dims, q_vec=q_mk1, scheduling_mode=scheduling_mode, num_ctas=num_ctas, use_arena=True
        )
        self._lib2, self._fn2, self._em2, self._plan2, self._ctas2 = _compile_cached_mega_so(
            self.g_mk2, self.dims, q_vec=q_mk2, scheduling_mode=scheduling_mode, num_ctas=num_ctas, use_arena=False
        )

        # Persistent activation & workspace buffers (allocated once!)
        self.h_work = torch.empty(M, D, device=self.dev, dtype=self.tdt)
        self.loss_row = torch.empty(M, device=self.dev, dtype=torch.float32)
        self.dlogits = torch.empty(M, vocab_size, device=self.dev, dtype=self.tdt)
        self.h_final = torch.empty(M, D, device=self.dev, dtype=self.tdt)
        self.rstd_final = torch.empty(M, device=self.dev, dtype=torch.float32)
        self.dh_work = torch.empty(M, D, device=self.dev, dtype=self.tdt)

        # Per-layer saved activation tensors + device pointer arrays (forward order for MK1, reversed for MK2!)
        self.saved: Dict[str, List[torch.Tensor]] = {s[0]: [] for s in _LAYER_S_SPECS}
        _dt_map = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32, "i32": torch.int32, "u8": torch.uint8}
        for _l in range(self.L):
            for sname, sdt_tag, shp in _LAYER_S_SPECS:
                td = self.tdt if sdt_tag == "dt" else _dt_map[sdt_tag]
                tshp = tuple(int(self.dims[d]) for d in shp)
                self.saved[sname].append(torch.empty(tshp, device=self.dev, dtype=td))

        self._w_ptrs_fwd: Dict[str, torch.Tensor] = {}
        self._w_ptrs_rev: Dict[str, torch.Tensor] = {}
        self._dw_ptrs_rev: Dict[str, torch.Tensor] = {}
        for k in _LAYER_W_NAMES:
            fwd_p = [self.layers[l][k].data_ptr() for l in range(self.L)]
            rev_p = list(reversed(fwd_p))
            rev_dp = [self.layers[l][k].grad.data_ptr() for l in reversed(range(self.L))]
            self._w_ptrs_fwd[f"W_{k}"] = torch.tensor(fwd_p, device=self.dev, dtype=torch.int64)
            self._w_ptrs_rev[f"W_{k}"] = torch.tensor(rev_p, device=self.dev, dtype=torch.int64)
            self._dw_ptrs_rev[f"dW_{k}"] = torch.tensor(rev_dp, device=self.dev, dtype=torch.int64)

        self._s_ptrs_fwd: Dict[str, torch.Tensor] = {}
        self._s_ptrs_rev: Dict[str, torch.Tensor] = {}
        for sname, _, _ in _LAYER_S_SPECS:
            fwd_sp = [t.data_ptr() for t in self.saved[sname]]
            self._s_ptrs_fwd[f"S_{sname}"] = torch.tensor(fwd_sp, device=self.dev, dtype=torch.int64)
            self._s_ptrs_rev[f"S_{sname}"] = torch.tensor(list(reversed(fwd_sp)), device=self.dev, dtype=torch.int64)

        self._arena1 = (
            torch.zeros(max(256, self._plan1.peak_arena_bytes), dtype=torch.uint8, device=self.dev)
            if self._plan1 is not None else None
        )
        self._arena2 = (
            torch.zeros(max(256, self._plan2.peak_arena_bytes), dtype=torch.uint8, device=self.dev)
            if self._plan2 is not None else None
        )
        self._scratch1: Dict[str, torch.Tensor] = {}
        self._scratch2: Dict[str, torch.Tensor] = {}
        if self._plan1 is None:
            for buf in self.g_mk1.buffers:
                if buf.kind == "scratch":
                    shp = tuple(int(self.dims[d]) if isinstance(d, str) else int(d) for d in buf.shape)
                    self._scratch1[buf.name] = torch.empty(shp, dtype=_dt_map[buf.dtype], device=self.dev)
        if self._plan2 is None:
            for buf in self.g_mk2.buffers:
                if buf.kind == "scratch":
                    shp = tuple(int(self.dims[d]) if isinstance(d, str) else int(d) for d in buf.shape)
                    self._scratch2[buf.name] = torch.empty(shp, dtype=_dt_map[buf.dtype], device=self.dev)

        self._cnt1 = torch.zeros(max(256, self._em1.num_counters + 32), dtype=torch.int32, device=self.dev)
        self._cur1 = torch.zeros(max(2048, getattr(self._em1, "required_work_cursors", 0) + 256), dtype=torch.int32, device=self.dev)
        self._cnt2 = torch.zeros(max(256, self._em2.num_counters + 32), dtype=torch.int32, device=self.dev)
        self._cur2 = torch.zeros(max(2048, getattr(self._em2, "required_work_cursors", 0) + 256), dtype=torch.int32, device=self.dev)

        self._sc1_ptrs = {k: v.data_ptr() for k, v in self._scratch1.items()}
        self._sc2_ptrs = {k: v.data_ptr() for k, v in self._scratch2.items()}
        self._w_fwd_ptrs = {k: v.data_ptr() for k, v in self._w_ptrs_fwd.items()}
        self._w_rev_ptrs = {k: v.data_ptr() for k, v in self._w_ptrs_rev.items()}
        self._dw_rev_ptrs = {k: v.data_ptr() for k, v in self._dw_ptrs_rev.items()}
        self._s_fwd_ptrs = {k: v.data_ptr() for k, v in self._s_ptrs_fwd.items()}
        self._s_rev_ptrs = {k: v.data_ptr() for k, v in self._s_ptrs_rev.items()}

    def _build_args(self, h_in: torch.Tensor, targets: torch.Tensor) -> Tuple[List[Any], List[Any]]:
        stream = torch.cuda.current_stream().cuda_stream
        bp1 = {
            **({self._plan1.arena_name: self._arena1.data_ptr()} if self._plan1 is not None else self._sc1_ptrs),
            "H": self.h_work.data_ptr(),
            "Targets": targets.data_ptr(),
            "LossRow": self.loss_row.data_ptr(),
            "dLogits": self.dlogits.data_ptr(),
            "H_final": self.h_final.data_ptr(),
            "Rstd_final": self.rstd_final.data_ptr(),
            "W_final": self.w_final.data_ptr(),
            "W_lm": self.w_lm.data_ptr(),
            **self._w_fwd_ptrs,
            **self._s_fwd_ptrs,
        }
        a1 = (
            [bp1[b] for b in self._em1.abi_buffer_order]
            + [self.dims[d] for d in self._em1.abi_dim_order]
            + [self._cnt1.data_ptr(), self._cur1.data_ptr(), 0, 0, self._ctas1, stream]
        )
        bp2 = {
            **({self._plan2.arena_name: self._arena2.data_ptr()} if self._plan2 is not None else self._sc2_ptrs),
            "dLogits": self.dlogits.data_ptr(),
            "H_final_in": self.h_work.data_ptr(),  # after MK1 loop, `h_work` holds final pre-norm hidden state!
            "H_final": self.h_final.data_ptr(),
            "Rstd_final": self.rstd_final.data_ptr(),
            "W_final": self.w_final.data_ptr(),
            "W_lm": self.w_lm.data_ptr(),
            "dW_lm": self.w_lm.grad.data_ptr(),
            "dW_final": self.w_final.grad.data_ptr(),
            "dH": self.dh_work.data_ptr(),
            **self._w_rev_ptrs,
            **self._dw_rev_ptrs,
            **self._s_rev_ptrs,
        }
        a2 = (
            [bp2[b] for b in self._em2.abi_buffer_order]
            + [self.dims[d] for d in self._em2.abi_dim_order]
            + [self._cnt2.data_ptr(), self._cur2.data_ptr(), 0, 0, self._ctas2, stream]
        )
        return a1, a2

    @torch.no_grad()
    def step(self, h_in: torch.Tensor, targets: torch.Tensor, *, return_loss: bool = True) -> Optional[float]:
        """Execute ONE complete training step in 3 persistent CUDA launches (MK1 -> MK2 -> MK3)."""
        self.h_work.copy_(h_in.contiguous())
        a1, a2 = self._build_args(self.h_work, targets.contiguous())
        rc1 = self._fn1(*a1)
        if rc1 != 0:
            raise RuntimeError(f"MK1 (Fwd+Loss) failed with code {rc1}")
        rc2 = self._fn2(*a2)
        if rc2 != 0:
            raise RuntimeError(f"MK2 (Backward) failed with code {rc2}")
        self.optimizer.step()
        if return_loss:
            return float(self.loss_row.mean().item())
        return None
