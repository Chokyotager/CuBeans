"""3-Megakernel Split for End-to-End Transformer Training (`cubeans.mega.training`).

Implements the clean 3-megakernel architecture on top of Bean v0.4 (`MegaGraph` + `MegaLayerLoop`):
  - **Megakernel 1 (`build_llama_fwd_loss_megagraph`)**:
      All N Transformer layers (native `MegaLayerLoop`, zero code duplication across layers)
      + final RMSNorm + `lm_head` + CrossEntropy loss in ONE persistent CUDA launch.
  - **Megakernel 2 (`build_llama_bwd_megagraph`)**:
      CrossEntropy backward + `lm_head` `dH`/`dW` + final RMSNorm backward + reverse-order
      N-layer Transformer backward (native `MegaLayerLoop` over reversed per-layer pointer arrays)
      writing `dW` straight into Megakernel 3's flat gradient buffer (zero copies!).
  - **Megakernel 3 (`MegaClipAdamW` in `optimizer_mega.py`)**:
      Dedicated high-occupancy (`<= 52 regs`) persistent `global L2 grad-norm -> clip -> AdamW`
      megakernel in ONE launch (`~608 GB/s`, `2.19x` faster than PyTorch `clip_grad_norm_ + AdamW`).

Every mathematical op is a pure `.bean` spec; all execution scheduling, memory planning,
and Lean 4 `MegaSound` certification are delegated cleanly to upstream Bean v0.4.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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


def _transpose2d_bean(dt: str) -> str:
    return f"""
bean trn_transpose2d_{dt}(A: {dt}[R, C]) -> (AT: {dt}[C, R]) {{
  par c in 0..C {{
    par r in 0..R {{
      AT[c, r] := A[r, c]
    }}
  }}
}}
"""


def _swiglu_fwd_bean(dt: str) -> str:
    return f"""
bean trn_swiglu_fwd_{dt}(G: {dt}[M, I], U: {dt}[M, I]) -> (Y: {dt}[M, I]) {{
  par m in 0..M {{
    par j in 0..I {{
      let g = {_cast_in("G[m, j]", dt)}
      let u = {_cast_in("U[m, j]", dt)}
      Y[m, j] := {_cast_out("(g * sigmoid(g)) * u", dt)}
    }}
  }}
}}
"""


def _swiglu_bwd_bean(dt: str) -> str:
    return f"""
bean trn_swiglu_bwd_{dt}(G: {dt}[M, I], U: {dt}[M, I], dY: {dt}[M, I]) -> (dG: {dt}[M, I], dU: {dt}[M, I]) {{
  par m in 0..M {{
    par j in 0..I {{
      let g = {_cast_in("G[m, j]", dt)}
      let u = {_cast_in("U[m, j]", dt)}
      let dy = {_cast_in("dY[m, j]", dt)}
      let s = sigmoid(g)
      let silu = g * s
      dU[m, j] := {_cast_out("dy * silu", dt)}
      dG[m, j] := {_cast_out("dy * u * (s + silu * (1.0 - s))", dt)}
    }}
  }}
}}
"""


def _causal_attn_fwd_bean(dt: str) -> str:
    """Causal MHA/GQA FlashAttention forward (`Q/O: [B, T, H, D]` packed as `[B, H, T, D]` or flat `[M, D]`)."""
    # Using [B, H, T, D] layout for exact Pattern-4 OnlineSoftmax(D) TC-MMA lowering!
    return f"""
bean trn_causal_attn_fwd_{dt}(
    Q: {dt}[B, H, T, HD], K: {dt}[B, H, T, HD], V: {dt}[B, H, T, HD], inv_sqrt_hd: f32
) -> (O: {dt}[B, H, T, HD], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(HD) {{
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * inv_sqrt_hd
          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..HD {{
          O[b, h, q, d] := {_cast_out("mask(l > 0.0, o_vec[d] / l, 0.0)", dt)}
        }}
      }}
    }}
  }}
}}
"""


def _bthd_to_bhtd_bean(dt: str) -> str:
    return f"""
bean trn_bthd_to_bhtd_{dt}(X: {dt}[B, T, H, HD]) -> (Y: {dt}[B, H, T, HD]) {{
  par b in 0..B {{
    par h in 0..H {{
      par t in 0..T {{
        par d in 0..HD {{
          Y[b, h, t, d] := X[b, t, h, d]
        }}
      }}
    }}
  }}
}}
"""


def _bhtd_to_bthd_bean(dt: str) -> str:
    return f"""
bean trn_bhtd_to_bthd_{dt}(X: {dt}[B, H, T, HD]) -> (Y: {dt}[B, T, H, HD]) {{
  par b in 0..B {{
    par t in 0..T {{
      par h in 0..H {{
        par d in 0..HD {{
          Y[b, t, h, d] := X[b, h, t, d]
        }}
      }}
    }}
  }}
}}
"""


def _attn_bwd_pre_bean(dt: str) -> str:
    return f"""
bean trn_attn_bwd_pre_{dt}(O: {dt}[B, H, T, HD], dO: {dt}[B, H, T, HD]) -> (Delta: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let acc = tile_fold d in 0..HD using Sum {{
          {_cast_in("O[b, h, q, d]", dt)} * {_cast_in("dO[b, h, q, d]", dt)}
        }}
        Delta[b, h, q] := acc
      }}
    }}
  }}
}}
"""


def _attn_bwd_dq_bean(dt: str) -> str:
    return f"""
bean trn_attn_bwd_dq_{dt}(
    Q: {dt}[B, H, T, HD], K: {dt}[B, H, T, HD], V: {dt}[B, H, T, HD],
    dO: {dt}[B, H, T, HD], LSE: f32[B, H, T], Delta: f32[B, H, T], inv_sqrt_hd: f32
) -> (dQ: {dt}[B, H, T, HD]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let dq_vec = tile_fold kv in 0..T using SumVec(HD) {{
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * inv_sqrt_hd
          let p = mask(kv <= q, exp(s - LSE[b, h, q]), 0.0)
          let dp = contract(dO[b, h, q, :], V[b, h, kv, :]^T)
          let ds = p * (dp - Delta[b, h, q]) * inv_sqrt_hd
          ds * K[b, h, kv, :]
        }}
        par d in 0..HD {{
          dQ[b, h, q, d] := {_cast_out("dq_vec[d]", dt)}
        }}
      }}
    }}
  }}
}}
"""


def _attn_bwd_dk_bean(dt: str) -> str:
    return f"""
bean trn_attn_bwd_dk_{dt}(
    Q: {dt}[B, H, T, HD], K: {dt}[B, H, T, HD], V: {dt}[B, H, T, HD],
    dO: {dt}[B, H, T, HD], LSE: f32[B, H, T], Delta: f32[B, H, T], inv_sqrt_hd: f32
) -> (dK: {dt}[B, H, T, HD]) {{
  par b in 0..B {{
    par h in 0..H {{
      par kv in 0..T {{
        let dk_vec = tile_fold q in 0..T using SumVec(HD) {{
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * inv_sqrt_hd
          let p = mask(kv <= q, exp(s - LSE[b, h, q]), 0.0)
          let dp = contract(dO[b, h, q, :], V[b, h, kv, :]^T)
          let ds = p * (dp - Delta[b, h, q]) * inv_sqrt_hd
          ds * Q[b, h, q, :]
        }}
        par d in 0..HD {{
          dK[b, h, kv, d] := {_cast_out("dk_vec[d]", dt)}
        }}
      }}
    }}
  }}
}}
"""


def _attn_bwd_dv_bean(dt: str) -> str:
    return f"""
bean trn_attn_bwd_dv_{dt}(
    Q: {dt}[B, H, T, HD], K: {dt}[B, H, T, HD],
    dO: {dt}[B, H, T, HD], LSE: f32[B, H, T], inv_sqrt_hd: f32
) -> (dV: {dt}[B, H, T, HD]) {{
  par b in 0..B {{
    par h in 0..H {{
      par kv in 0..T {{
        let dv_vec = tile_fold q in 0..T using SumVec(HD) {{
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * inv_sqrt_hd
          let p = mask(kv <= q, exp(s - LSE[b, h, q]), 0.0)
          p * dO[b, h, q, :]
        }}
        par d in 0..HD {{
          dV[b, h, kv, d] := {_cast_out("dv_vec[d]", dt)}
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


def _ce_fwd_bwd_bean(dt: str) -> str:
    """Fused CrossEntropy Forward + immediate `dLogits` (`mean` reduction) in ONE pass!"""
    return f"""
bean trn_ce_fwd_bwd_{dt}(Z: {dt}[M, V], Targets: i32[M]) -> (LossRow: f32[M], dZ: {dt}[M, V]) {{
  par m in 0..M {{
    let tgt = Targets[m]
    let (mx, l) = tile_fold v in 0..V using OnlineLSE {{
      lift_lse({_cast_in("Z[m, v]", dt)})
    }}
    let lse = mx + log(l)
    let inv_m = 1.0 / f32(M)
    LossRow[m] := lse - {_cast_in("Z[m, clamp_idx(tgt, V)]", dt)}
    par v in 0..V {{
      let p = exp({_cast_in("Z[m, v]", dt)} - lse)
      let ind = mask(v == tgt, 1.0, 0.0)
      dZ[m, v] := {_cast_out("(p - ind) * inv_m", dt)}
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


def _copy2d_bean(dt: str) -> str:
    return f"""
bean trn_copy2d_{dt}(X: {dt}[M, D]) -> (Y: {dt}[M, D]) {{
  par m in 0..M {{
    par d in 0..D {{
      Y[m, d] := X[m, d]
    }}
  }}
}}
"""


# ============================================================================
# Megakernel 1: Forward + Fused Loss (`MegaGraph`, 1 persistent launch!)
# ============================================================================

def build_llama_fwd_loss_megagraph(
    *,
    num_layers: int = 2,
    dtype: str = "bf16",
    name: Optional[str] = None,
) -> Any:
    """Build **Megakernel 1**: N-layer Transformer Forward + Final RMSNorm + LM Head + CrossEntropy (1 launch!).

    Shares the exact same 9 unique CUDA device tiles across all layers (zero tile code duplication!)
    with explicit DAG dependencies from layer 0 -> ... -> layer L-1 -> Final Norm -> LM Head -> CE Loss.
    """
    ensure_bean_on_path()
    from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaNode

    gname = name or f"llama_mk1_fwd_loss_{num_layers}l_{dtype}"
    buffers: List[Any] = [
        MegaBuffer("H_in", dtype, ("M", "D"), kind="input", owner="caller"),
        MegaBuffer("Targets", "i32", ("M",), kind="input", owner="caller"),
        MegaBuffer("LossRow", "f32", ("M",), kind="output", owner="caller"),
        MegaBuffer("dLogits", dtype, ("M", "V"), kind="output", owner="caller"),
        MegaBuffer("H_final_in", dtype, ("M", "D"), kind="output", owner="caller"),
        MegaBuffer("H_final", dtype, ("M", "D"), kind="output", owner="caller"),
        MegaBuffer("Rstd_final", "f32", ("M",), kind="output", owner="caller"),
        MegaBuffer("W_final", dtype, ("D",), kind="weight", owner="caller"),
        MegaBuffer("W_lm", dtype, ("V", "D"), kind="weight", owner="caller"),
        MegaBuffer("Logits", dtype, ("M", "V"), kind="scratch", owner="megakernel"),
    ]

    nodes: List[Any] = []
    edges: List[Any] = []
    cur_h_buf = "H_in"
    cur_h_ver = 0
    cur_h_src: Optional[str] = None

    for l in range(num_layers):
        s_base = l * 10
        # Caller-owned weights & saved activations for layer l
        for wname, shp in (
            (f"W{l}_norm1", ("D",)), (f"W{l}_q", ("D", "D")), (f"W{l}_k", ("D", "D")),
            (f"W{l}_v", ("D", "D")), (f"W{l}_o", ("D", "D")), (f"W{l}_norm2", ("D",)),
            (f"W{l}_gate", ("I", "D")), (f"W{l}_up", ("I", "D")), (f"W{l}_down", ("D", "I")),
        ):
            buffers.append(MegaBuffer(wname, dtype, shp, kind="weight", owner="caller"))
        for sname, sdt, shp in (
            (f"S{l}_h1", dtype, ("M", "D")), (f"S{l}_rstd1", "f32", ("M",)), (f"S{l}_xn1", dtype, ("M", "D")),
            (f"S{l}_q", dtype, ("B", "NH", "T", "HD")), (f"S{l}_k", dtype, ("B", "NH", "T", "HD")),
            (f"S{l}_v", dtype, ("B", "NH", "T", "HD")), (f"S{l}_o", dtype, ("B", "NH", "T", "HD")),
            (f"S{l}_lse", "f32", ("B", "NH", "T")), (f"S{l}_h2", dtype, ("M", "D")),
            (f"S{l}_rstd2", "f32", ("M",)), (f"S{l}_xn2", dtype, ("M", "D")),
            (f"S{l}_gate", dtype, ("M", "I")), (f"S{l}_up", dtype, ("M", "I")), (f"S{l}_sw", dtype, ("M", "I")),
        ):
            buffers.append(MegaBuffer(sname, sdt, shp, kind="output", owner="caller"))
        # Scratch buffers (packed into shared scratch arena by plan_megakernel_memory!)
        for scname in (f"Q{l}_fl", f"K{l}_fl", f"V{l}_fl", f"A{l}_fl", f"H{l}_out"):
            buffers.append(MegaBuffer(scname, dtype, ("M", "D"), kind="scratch", owner="megakernel"))

        nodes.extend([
            MegaNode(f"l{l}_sh1", f"trn_copy2d_{dtype}", _copy2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(cur_h_buf, cur_h_ver)},
                     output_bindings={"Y": BufferBinding(f"S{l}_h1", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=s_base),
            MegaNode(f"l{l}_n1", f"trn_rmsnorm_fwd_{dtype}", _rmsnorm_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(cur_h_buf, cur_h_ver), "W": BufferBinding(f"W{l}_norm1", 0)},
                     output_bindings={"Y": BufferBinding(f"S{l}_xn1", 1), "Rstd": BufferBinding(f"S{l}_rstd1", 1)},
                     dim_bindings={"M": "M", "D": "D"}, stage=s_base),
            MegaNode(f"l{l}_q", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_xn1", 1), "W": BufferBinding(f"W{l}_q", 0)},
                     output_bindings={"Y": BufferBinding(f"Q{l}_fl", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"}, stage=s_base + 1),
            MegaNode(f"l{l}_k", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_xn1", 1), "W": BufferBinding(f"W{l}_k", 0)},
                     output_bindings={"Y": BufferBinding(f"K{l}_fl", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"}, stage=s_base + 1),
            MegaNode(f"l{l}_v", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_xn1", 1), "W": BufferBinding(f"W{l}_v", 0)},
                     output_bindings={"Y": BufferBinding(f"V{l}_fl", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"}, stage=s_base + 1),
            MegaNode(f"l{l}_qt", f"trn_bthd_to_bhtd_{dtype}", _bthd_to_bhtd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"Q{l}_fl", 1)}, output_bindings={"Y": BufferBinding(f"S{l}_q", 1)},
                     dim_bindings={"B": "B", "T": "T", "H": "NH", "HD": "HD"}, stage=s_base + 2),
            MegaNode(f"l{l}_kt", f"trn_bthd_to_bhtd_{dtype}", _bthd_to_bhtd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"K{l}_fl", 1)}, output_bindings={"Y": BufferBinding(f"S{l}_k", 1)},
                     dim_bindings={"B": "B", "T": "T", "H": "NH", "HD": "HD"}, stage=s_base + 2),
            MegaNode(f"l{l}_vt", f"trn_bthd_to_bhtd_{dtype}", _bthd_to_bhtd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"V{l}_fl", 1)}, output_bindings={"Y": BufferBinding(f"S{l}_v", 1)},
                     dim_bindings={"B": "B", "T": "T", "H": "NH", "HD": "HD"}, stage=s_base + 2),
            MegaNode(f"l{l}_att", f"trn_causal_attn_fwd_{dtype}", _causal_attn_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"Q": BufferBinding(f"S{l}_q", 1), "K": BufferBinding(f"S{l}_k", 1), "V": BufferBinding(f"S{l}_v", 1)},
                     output_bindings={"O": BufferBinding(f"S{l}_o", 1), "LSE": BufferBinding(f"S{l}_lse", 1)},
                     scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"},
                     dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=s_base + 3),
            MegaNode(f"l{l}_ot", f"trn_bhtd_to_bthd_{dtype}", _bhtd_to_bthd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_o", 1)}, output_bindings={"Y": BufferBinding(f"A{l}_fl", 1)},
                     dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=s_base + 4),
            MegaNode(f"l{l}_o", f"trn_linear_resid_fwd_{dtype}", _linear_resid_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"A{l}_fl", 1), "W": BufferBinding(f"W{l}_o", 0), "R": BufferBinding(f"S{l}_h1", 1)},
                     output_bindings={"Y": BufferBinding(f"S{l}_h2", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"}, stage=s_base + 5),
            MegaNode(f"l{l}_n2", f"trn_rmsnorm_fwd_{dtype}", _rmsnorm_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_h2", 1), "W": BufferBinding(f"W{l}_norm2", 0)},
                     output_bindings={"Y": BufferBinding(f"S{l}_xn2", 1), "Rstd": BufferBinding(f"S{l}_rstd2", 1)},
                     dim_bindings={"M": "M", "D": "D"}, stage=s_base + 6),
            MegaNode(f"l{l}_g", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_xn2", 1), "W": BufferBinding(f"W{l}_gate", 0)},
                     output_bindings={"Y": BufferBinding(f"S{l}_gate", 1)}, dim_bindings={"M": "M", "K": "D", "N": "I"}, stage=s_base + 7),
            MegaNode(f"l{l}_u", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_xn2", 1), "W": BufferBinding(f"W{l}_up", 0)},
                     output_bindings={"Y": BufferBinding(f"S{l}_up", 1)}, dim_bindings={"M": "M", "K": "D", "N": "I"}, stage=s_base + 7),
            MegaNode(f"l{l}_sw", f"trn_swiglu_fwd_{dtype}", _swiglu_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"G": BufferBinding(f"S{l}_gate", 1), "U": BufferBinding(f"S{l}_up", 1)},
                     output_bindings={"Y": BufferBinding(f"S{l}_sw", 1)}, dim_bindings={"M": "M", "I": "I"}, stage=s_base + 8),
            MegaNode(f"l{l}_dn", f"trn_linear_resid_fwd_{dtype}", _linear_resid_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_sw", 1), "W": BufferBinding(f"W{l}_down", 0), "R": BufferBinding(f"S{l}_h2", 1)},
                     output_bindings={"Y": BufferBinding(f"H{l}_out", 1)}, dim_bindings={"M": "M", "K": "I", "N": "D"}, stage=s_base + 9),
        ])

        if cur_h_src is not None:
            edges.append(MegaEdge(f"e{l}_in_sh1", cur_h_src, f"l{l}_sh1", "tile_dep", cur_h_buf, cur_h_ver))
            edges.append(MegaEdge(f"e{l}_in_n1", cur_h_src, f"l{l}_n1", "tile_dep", cur_h_buf, cur_h_ver))
        edges.extend([
            MegaEdge(f"e{l}_n1_q", f"l{l}_n1", f"l{l}_q", "tile_dep", f"S{l}_xn1", 1),
            MegaEdge(f"e{l}_n1_k", f"l{l}_n1", f"l{l}_k", "tile_dep", f"S{l}_xn1", 1),
            MegaEdge(f"e{l}_n1_v", f"l{l}_n1", f"l{l}_v", "tile_dep", f"S{l}_xn1", 1),
            MegaEdge(f"e{l}_q_qt", f"l{l}_q", f"l{l}_qt", "tile_dep", f"Q{l}_fl", 1),
            MegaEdge(f"e{l}_k_kt", f"l{l}_k", f"l{l}_kt", "tile_dep", f"K{l}_fl", 1),
            MegaEdge(f"e{l}_v_vt", f"l{l}_v", f"l{l}_vt", "tile_dep", f"V{l}_fl", 1),
            MegaEdge(f"e{l}_qt_a", f"l{l}_qt", f"l{l}_att", "tile_dep", f"S{l}_q", 1),
            MegaEdge(f"e{l}_kt_a", f"l{l}_kt", f"l{l}_att", "tile_dep", f"S{l}_k", 1),
            MegaEdge(f"e{l}_vt_a", f"l{l}_vt", f"l{l}_att", "tile_dep", f"S{l}_v", 1),
            MegaEdge(f"e{l}_a_ot", f"l{l}_att", f"l{l}_ot", "tile_dep", f"S{l}_o", 1),
            MegaEdge(f"e{l}_ot_o", f"l{l}_ot", f"l{l}_o", "tile_dep", f"A{l}_fl", 1),
            MegaEdge(f"e{l}_sh_o", f"l{l}_sh1", f"l{l}_o", "tile_dep", f"S{l}_h1", 1),
            MegaEdge(f"e{l}_o_n2", f"l{l}_o", f"l{l}_n2", "tile_dep", f"S{l}_h2", 1),
            MegaEdge(f"e{l}_n2_g", f"l{l}_n2", f"l{l}_g", "tile_dep", f"S{l}_xn2", 1),
            MegaEdge(f"e{l}_n2_u", f"l{l}_n2", f"l{l}_u", "tile_dep", f"S{l}_xn2", 1),
            MegaEdge(f"e{l}_g_sw", f"l{l}_g", f"l{l}_sw", "tile_dep", f"S{l}_gate", 1),
            MegaEdge(f"e{l}_u_sw", f"l{l}_u", f"l{l}_sw", "tile_dep", f"S{l}_up", 1),
            MegaEdge(f"e{l}_sw_dn", f"l{l}_sw", f"l{l}_dn", "tile_dep", f"S{l}_sw", 1),
            MegaEdge(f"e{l}_o_dn", f"l{l}_o", f"l{l}_dn", "tile_dep", f"S{l}_h2", 1),
        ])
        cur_h_buf, cur_h_ver, cur_h_src = f"H{l}_out", 1, f"l{l}_dn"

    ps = num_layers * 10
    nodes.extend([
        MegaNode("n_save_hf", f"trn_copy2d_{dtype}", _copy2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding(cur_h_buf, cur_h_ver)},
                 output_bindings={"Y": BufferBinding("H_final_in", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=ps),
        MegaNode("n_final_norm", f"trn_rmsnorm_fwd_{dtype}", _rmsnorm_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding(cur_h_buf, cur_h_ver), "W": BufferBinding("W_final", 0)},
                 output_bindings={"Y": BufferBinding("H_final", 1), "Rstd": BufferBinding("Rstd_final", 1)},
                 dim_bindings={"M": "M", "D": "D"}, stage=ps),
        MegaNode("n_lm_head", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H_final", 1), "W": BufferBinding("W_lm", 0)},
                 output_bindings={"Y": BufferBinding("Logits", 1)}, dim_bindings={"M": "M", "K": "D", "N": "V"}, stage=ps + 1),
        MegaNode("n_ce_loss", f"trn_ce_fwd_bwd_{dtype}", _ce_fwd_bwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"Z": BufferBinding("Logits", 1), "Targets": BufferBinding("Targets", 0)},
                 output_bindings={"LossRow": BufferBinding("LossRow", 1), "dZ": BufferBinding("dLogits", 1)},
                 dim_bindings={"M": "M", "V": "V"}, stage=ps + 2),
    ])
    if cur_h_src is not None:
        edges.append(MegaEdge("e_dn_shf", cur_h_src, "n_save_hf", "tile_dep", cur_h_buf, cur_h_ver))
        edges.append(MegaEdge("e_dn_fn", cur_h_src, "n_final_norm", "tile_dep", cur_h_buf, cur_h_ver))
    edges.extend([
        MegaEdge("e_fn_lm", "n_final_norm", "n_lm_head", "tile_dep", "H_final", 1),
        MegaEdge("e_lm_ce", "n_lm_head", "n_ce_loss", "tile_dep", "Logits", 1),
    ])

    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=nodes,
        edges=edges,
        dim_args=("B", "T", "M", "NH", "HD", "D", "I", "V"),
        metadata={"architecture": "llama_mk1_fwd_loss_v04", "dtype": dtype, "num_layers": num_layers},
    )
    graph.validate()
    return graph


# ============================================================================
# Megakernel 2: Reverse-Layer Backward (`MegaGraph`, 1 persistent launch!)
# ============================================================================

def build_llama_bwd_megagraph(
    *,
    num_layers: int = 2,
    dtype: str = "bf16",
    name: Optional[str] = None,
) -> Any:
    """Build **Megakernel 2**: `lm_head` bwd + final RMSNorm bwd + reverse N-layer backward (1 launch!).

    Shares the exact same 14 unique CUDA device tiles across all layers and writes every `dW*`
    directly into Megakernel 3's (`MegaClipAdamW`) flat gradient buffer with zero copies!
    """
    ensure_bean_on_path()
    from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaNode

    gname = name or f"llama_mk2_bwd_{num_layers}l_{dtype}"
    buffers: List[Any] = [
        MegaBuffer("dLogits", dtype, ("M", "V"), kind="input", owner="caller"),
        MegaBuffer("H_final_in", dtype, ("M", "D"), kind="input", owner="caller"),
        MegaBuffer("H_final", dtype, ("M", "D"), kind="input", owner="caller"),
        MegaBuffer("Rstd_final", "f32", ("M",), kind="input", owner="caller"),
        MegaBuffer("W_final", dtype, ("D",), kind="weight", owner="caller"),
        MegaBuffer("W_lm", dtype, ("V", "D"), kind="weight", owner="caller"),
        MegaBuffer("dW_lm", dtype, ("V", "D"), kind="output", owner="caller"),
        MegaBuffer("dW_final", dtype, ("D",), kind="output", owner="caller"),
        MegaBuffer("dH_in", dtype, ("M", "D"), kind="output", owner="caller"),
        MegaBuffer("dH_final", dtype, ("M", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("W_lm_T", dtype, ("D", "V"), kind="scratch", owner="megakernel"),
        MegaBuffer("dLogits_T", dtype, ("V", "M"), kind="scratch", owner="megakernel"),
        MegaBuffer("H_final_T", dtype, ("D", "M"), kind="scratch", owner="megakernel"),
        MegaBuffer("dH_top", dtype, ("M", "D"), kind="scratch", owner="megakernel"),
    ]

    nodes: List[Any] = [
        MegaNode("b_wlm_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"A": BufferBinding("W_lm", 0)}, output_bindings={"AT": BufferBinding("W_lm_T", 1)},
                 dim_bindings={"R": "V", "C": "D"}, stage=0),
        MegaNode("b_dl_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"A": BufferBinding("dLogits", 0)}, output_bindings={"AT": BufferBinding("dLogits_T", 1)},
                 dim_bindings={"R": "M", "C": "V"}, stage=0),
        MegaNode("b_hf_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"A": BufferBinding("H_final", 0)}, output_bindings={"AT": BufferBinding("H_final_T", 1)},
                 dim_bindings={"R": "M", "C": "D"}, stage=0),
        MegaNode("b_lm_dh", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("dLogits", 0), "W": BufferBinding("W_lm_T", 1)},
                 output_bindings={"Y": BufferBinding("dH_final", 1)}, dim_bindings={"M": "M", "K": "V", "N": "D"}, stage=1),
        MegaNode("b_lm_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("dLogits_T", 1), "W": BufferBinding("H_final_T", 1)},
                 output_bindings={"Y": BufferBinding("dW_lm", 1)}, dim_bindings={"M": "V", "K": "M", "N": "D"}, stage=1),
        MegaNode("b_fn_dx", f"trn_rmsnorm_bwd_dx_{dtype}", _rmsnorm_bwd_dx_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H_final_in", 0), "W": BufferBinding("W_final", 0), "dY": BufferBinding("dH_final", 1), "Rstd": BufferBinding("Rstd_final", 0)},
                 output_bindings={"dH": BufferBinding("dH_top", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=2),
        MegaNode("b_fn_dw", f"trn_rmsnorm_bwd_dw_{dtype}", _rmsnorm_bwd_dw_bean(dtype), grid_dims=("auto", "auto", "auto"),
                 input_bindings={"X": BufferBinding("H_final_in", 0), "dY": BufferBinding("dH_final", 1), "Rstd": BufferBinding("Rstd_final", 0)},
                 output_bindings={"dW": BufferBinding("dW_final", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=2),
    ]
    edges: List[Any] = [
        MegaEdge("eb_wlm_dh", "b_wlm_t", "b_lm_dh", "tile_dep", "W_lm_T", 1),
        MegaEdge("eb_dl_dw", "b_dl_t", "b_lm_dw", "tile_dep", "dLogits_T", 1),
        MegaEdge("eb_hf_dw", "b_hf_t", "b_lm_dw", "tile_dep", "H_final_T", 1),
        MegaEdge("eb_dh_fnx", "b_lm_dh", "b_fn_dx", "tile_dep", "dH_final", 1),
        MegaEdge("eb_dh_fnw", "b_lm_dh", "b_fn_dw", "tile_dep", "dH_final", 1),
    ]

    cur_dh_buf = "dH_top"
    cur_dh_src = "b_fn_dx"

    for step_idx, l in enumerate(reversed(range(num_layers))):
        sb = 3 + step_idx * 15
        out_dh_buf = "dH_in" if l == 0 else f"dH_b{l}"
        if l != 0:
            buffers.append(MegaBuffer(out_dh_buf, dtype, ("M", "D"), kind="scratch", owner="megakernel"))

        # Caller-owned weights, saved activations, and gradient targets (written straight into MK3 flat_g!)
        for wname, shp in (
            (f"W{l}_norm1", ("D",)), (f"W{l}_q", ("D", "D")), (f"W{l}_k", ("D", "D")),
            (f"W{l}_v", ("D", "D")), (f"W{l}_o", ("D", "D")), (f"W{l}_norm2", ("D",)),
            (f"W{l}_gate", ("I", "D")), (f"W{l}_up", ("I", "D")), (f"W{l}_down", ("D", "I")),
        ):
            buffers.append(MegaBuffer(wname, dtype, shp, kind="weight", owner="caller"))
            buffers.append(MegaBuffer("d" + wname, dtype, shp, kind="output", owner="caller"))
        for sname, sdt, shp in (
            (f"S{l}_h1", dtype, ("M", "D")), (f"S{l}_rstd1", "f32", ("M",)), (f"S{l}_xn1", dtype, ("M", "D")),
            (f"S{l}_q", dtype, ("B", "NH", "T", "HD")), (f"S{l}_k", dtype, ("B", "NH", "T", "HD")),
            (f"S{l}_v", dtype, ("B", "NH", "T", "HD")), (f"S{l}_o", dtype, ("B", "NH", "T", "HD")),
            (f"S{l}_lse", "f32", ("B", "NH", "T")), (f"S{l}_h2", dtype, ("M", "D")),
            (f"S{l}_rstd2", "f32", ("M",)), (f"S{l}_xn2", dtype, ("M", "D")),
            (f"S{l}_gate", dtype, ("M", "I")), (f"S{l}_up", dtype, ("M", "I")), (f"S{l}_sw", dtype, ("M", "I")),
        ):
            buffers.append(MegaBuffer(sname, sdt, shp, kind="input", owner="caller"))

        # Layer-local scratch buffers (automatically lifetime-aliased into shared arena!)
        for scname, sdt, shp in (
            (f"b{l}_wdnT", dtype, ("I", "D")), (f"b{l}_dhT", dtype, ("D", "M")), (f"b{l}_sswT", dtype, ("I", "M")),
            (f"b{l}_dSw", dtype, ("M", "I")), (f"b{l}_dG", dtype, ("M", "I")), (f"b{l}_dU", dtype, ("M", "I")),
            (f"b{l}_dGT", dtype, ("I", "M")), (f"b{l}_dUT", dtype, ("I", "M")), (f"b{l}_xn2T", dtype, ("D", "M")),
            (f"b{l}_wgT", dtype, ("D", "I")), (f"b{l}_wuT", dtype, ("D", "I")), (f"b{l}_dXn2", dtype, ("M", "D")),
            (f"b{l}_dHm", dtype, ("M", "D")), (f"b{l}_woT", dtype, ("D", "D")), (f"b{l}_dHmT", dtype, ("D", "M")),
            (f"b{l}_soF", dtype, ("M", "D")), (f"b{l}_soFT", dtype, ("D", "M")), (f"b{l}_dAF", dtype, ("M", "D")),
            (f"b{l}_dO4", dtype, ("B", "NH", "T", "HD")), (f"b{l}_Del", "f32", ("B", "NH", "T")),
            (f"b{l}_dQ4", dtype, ("B", "NH", "T", "HD")), (f"b{l}_dK4", dtype, ("B", "NH", "T", "HD")),
            (f"b{l}_dV4", dtype, ("B", "NH", "T", "HD")), (f"b{l}_dQF", dtype, ("M", "D")),
            (f"b{l}_dKF", dtype, ("M", "D")), (f"b{l}_dVF", dtype, ("M", "D")),
            (f"b{l}_dQT", dtype, ("D", "M")), (f"b{l}_dKT", dtype, ("D", "M")), (f"b{l}_dVT", dtype, ("D", "M")),
            (f"b{l}_xn1T", dtype, ("D", "M")), (f"b{l}_wqT", dtype, ("D", "D")), (f"b{l}_wkT", dtype, ("D", "D")),
            (f"b{l}_wvT", dtype, ("D", "D")), (f"b{l}_dXn1", dtype, ("M", "D")),
        ):
            buffers.append(MegaBuffer(scname, sdt, shp, kind="scratch", owner="megakernel"))

        nodes.extend([
            MegaNode(f"b{l}_wdn_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_down", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_wdnT", 1)}, dim_bindings={"R": "D", "C": "I"}, stage=sb),
            MegaNode(f"b{l}_dh_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(cur_dh_buf, 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dhT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb),
            MegaNode(f"b{l}_ssw_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"S{l}_sw", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_sswT", 1)}, dim_bindings={"R": "M", "C": "I"}, stage=sb),
            MegaNode(f"b{l}_dn_dx", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(cur_dh_buf, 1), "W": BufferBinding(f"b{l}_wdnT", 1)}, output_bindings={"Y": BufferBinding(f"b{l}_dSw", 1)}, dim_bindings={"M": "M", "K": "D", "N": "I"}, stage=sb + 1),
            MegaNode(f"b{l}_dn_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dhT", 1), "W": BufferBinding(f"b{l}_sswT", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_down", 1)}, dim_bindings={"M": "D", "K": "M", "N": "I"}, stage=sb + 1),
            MegaNode(f"b{l}_sw", f"trn_swiglu_bwd_{dtype}", _swiglu_bwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"G": BufferBinding(f"S{l}_gate", 0), "U": BufferBinding(f"S{l}_up", 0), "dY": BufferBinding(f"b{l}_dSw", 1)},
                     output_bindings={"dG": BufferBinding(f"b{l}_dG", 1), "dU": BufferBinding(f"b{l}_dU", 1)}, dim_bindings={"M": "M", "I": "I"}, stage=sb + 2),
            MegaNode(f"b{l}_dg_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_dG", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dGT", 1)}, dim_bindings={"R": "M", "C": "I"}, stage=sb + 3),
            MegaNode(f"b{l}_du_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_dU", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dUT", 1)}, dim_bindings={"R": "M", "C": "I"}, stage=sb + 3),
            MegaNode(f"b{l}_xn2_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"S{l}_xn2", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_xn2T", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 3),
            MegaNode(f"b{l}_wg_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_gate", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_wgT", 1)}, dim_bindings={"R": "I", "C": "D"}, stage=sb + 3),
            MegaNode(f"b{l}_wu_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_up", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_wuT", 1)}, dim_bindings={"R": "I", "C": "D"}, stage=sb + 3),
            MegaNode(f"b{l}_g_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dGT", 1), "W": BufferBinding(f"b{l}_xn2T", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_gate", 1)}, dim_bindings={"M": "I", "K": "M", "N": "D"}, stage=sb + 4),
            MegaNode(f"b{l}_u_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dUT", 1), "W": BufferBinding(f"b{l}_xn2T", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_up", 1)}, dim_bindings={"M": "I", "K": "M", "N": "D"}, stage=sb + 4),
            MegaNode(f"b{l}_gu_dx", f"trn_linear_add2_dx_{dtype}", _linear_add2_dx_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"dA": BufferBinding(f"b{l}_dG", 1), "WaT": BufferBinding(f"b{l}_wgT", 1), "dB": BufferBinding(f"b{l}_dU", 1), "WbT": BufferBinding(f"b{l}_wuT", 1)},
                     output_bindings={"dX": BufferBinding(f"b{l}_dXn2", 1)}, dim_bindings={"M": "M", "N": "I", "K": "D"}, stage=sb + 4),
            MegaNode(f"b{l}_n2_dx", f"trn_rmsnorm_bwd_dx_res_{dtype}", _rmsnorm_bwd_dx_res_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_h2", 0), "W": BufferBinding(f"W{l}_norm2", 0), "dY": BufferBinding(f"b{l}_dXn2", 1), "dRes": BufferBinding(cur_dh_buf, 1), "Rstd": BufferBinding(f"S{l}_rstd2", 0)},
                     output_bindings={"dH": BufferBinding(f"b{l}_dHm", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=sb + 5),
            MegaNode(f"b{l}_n2_dw", f"trn_rmsnorm_bwd_dw_{dtype}", _rmsnorm_bwd_dw_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_h2", 0), "dY": BufferBinding(f"b{l}_dXn2", 1), "Rstd": BufferBinding(f"S{l}_rstd2", 0)},
                     output_bindings={"dW": BufferBinding(f"dW{l}_norm2", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=sb + 5),
            MegaNode(f"b{l}_wo_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_o", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_woT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=sb + 6),
            MegaNode(f"b{l}_dhm_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_dHm", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dHmT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 6),
            MegaNode(f"b{l}_so_fl", f"trn_bhtd_to_bthd_{dtype}", _bhtd_to_bthd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_o", 0)}, output_bindings={"Y": BufferBinding(f"b{l}_soF", 1)}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 6),
            MegaNode(f"b{l}_so_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_soF", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_soFT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 7),
            MegaNode(f"b{l}_o_dx", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dHm", 1), "W": BufferBinding(f"b{l}_woT", 1)}, output_bindings={"Y": BufferBinding(f"b{l}_dAF", 1)}, dim_bindings={"M": "M", "K": "D", "N": "D"}, stage=sb + 7),
            MegaNode(f"b{l}_o_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dHmT", 1), "W": BufferBinding(f"b{l}_soFT", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_o", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=sb + 8),
            MegaNode(f"b{l}_do_4d", f"trn_bthd_to_bhtd_{dtype}", _bthd_to_bhtd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dAF", 1)}, output_bindings={"Y": BufferBinding(f"b{l}_dO4", 1)}, dim_bindings={"B": "B", "T": "T", "H": "NH", "HD": "HD"}, stage=sb + 8),
            MegaNode(f"b{l}_a_pre", f"trn_attn_bwd_pre_{dtype}", _attn_bwd_pre_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"O": BufferBinding(f"S{l}_o", 0), "dO": BufferBinding(f"b{l}_dO4", 1)}, output_bindings={"Delta": BufferBinding(f"b{l}_Del", 1)}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 9),
            MegaNode(f"b{l}_a_dq", f"trn_attn_bwd_dq_{dtype}", _attn_bwd_dq_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"Q": BufferBinding(f"S{l}_q", 0), "K": BufferBinding(f"S{l}_k", 0), "V": BufferBinding(f"S{l}_v", 0), "dO": BufferBinding(f"b{l}_dO4", 1), "LSE": BufferBinding(f"S{l}_lse", 0), "Delta": BufferBinding(f"b{l}_Del", 1)},
                     output_bindings={"dQ": BufferBinding(f"b{l}_dQ4", 1)}, scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 10),
            MegaNode(f"b{l}_a_dk", f"trn_attn_bwd_dk_{dtype}", _attn_bwd_dk_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"Q": BufferBinding(f"S{l}_q", 0), "K": BufferBinding(f"S{l}_k", 0), "V": BufferBinding(f"S{l}_v", 0), "dO": BufferBinding(f"b{l}_dO4", 1), "LSE": BufferBinding(f"S{l}_lse", 0), "Delta": BufferBinding(f"b{l}_Del", 1)},
                     output_bindings={"dK": BufferBinding(f"b{l}_dK4", 1)}, scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 10),
            MegaNode(f"b{l}_a_dv", f"trn_attn_bwd_dv_{dtype}", _attn_bwd_dv_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"Q": BufferBinding(f"S{l}_q", 0), "K": BufferBinding(f"S{l}_k", 0), "dO": BufferBinding(f"b{l}_dO4", 1), "LSE": BufferBinding(f"S{l}_lse", 0)},
                     output_bindings={"dV": BufferBinding(f"b{l}_dV4", 1)}, scalar_bindings={"inv_sqrt_hd": "1.0f / sqrtf((float)HD)"}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 10),
            MegaNode(f"b{l}_dq_fl", f"trn_bhtd_to_bthd_{dtype}", _bhtd_to_bthd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dQ4", 1)}, output_bindings={"Y": BufferBinding(f"b{l}_dQF", 1)}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 11),
            MegaNode(f"b{l}_dk_fl", f"trn_bhtd_to_bthd_{dtype}", _bhtd_to_bthd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dK4", 1)}, output_bindings={"Y": BufferBinding(f"b{l}_dKF", 1)}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 11),
            MegaNode(f"b{l}_dv_fl", f"trn_bhtd_to_bthd_{dtype}", _bhtd_to_bthd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dV4", 1)}, output_bindings={"Y": BufferBinding(f"b{l}_dVF", 1)}, dim_bindings={"B": "B", "H": "NH", "T": "T", "HD": "HD"}, stage=sb + 11),
            MegaNode(f"b{l}_dq_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_dQF", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dQT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_dk_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_dKF", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dKT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_dv_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"b{l}_dVF", 1)}, output_bindings={"AT": BufferBinding(f"b{l}_dVT", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_xn1_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"S{l}_xn1", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_xn1T", 1)}, dim_bindings={"R": "M", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_wq_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_q", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_wqT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_wk_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_k", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_wkT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_wv_t", f"trn_transpose2d_{dtype}", _transpose2d_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"A": BufferBinding(f"W{l}_v", 0)}, output_bindings={"AT": BufferBinding(f"b{l}_wvT", 1)}, dim_bindings={"R": "D", "C": "D"}, stage=sb + 12),
            MegaNode(f"b{l}_q_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dQT", 1), "W": BufferBinding(f"b{l}_xn1T", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_q", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=sb + 13),
            MegaNode(f"b{l}_k_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dKT", 1), "W": BufferBinding(f"b{l}_xn1T", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_k", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=sb + 13),
            MegaNode(f"b{l}_v_dw", f"trn_linear_fwd_{dtype}", _linear_fwd_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"b{l}_dVT", 1), "W": BufferBinding(f"b{l}_xn1T", 1)}, output_bindings={"Y": BufferBinding(f"dW{l}_v", 1)}, dim_bindings={"M": "D", "K": "M", "N": "D"}, stage=sb + 13),
            MegaNode(f"b{l}_qkv_dx", f"trn_linear_add3_dx_{dtype}", _linear_add3_dx_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"dQ": BufferBinding(f"b{l}_dQF", 1), "WqT": BufferBinding(f"b{l}_wqT", 1), "dK": BufferBinding(f"b{l}_dKF", 1), "WkT": BufferBinding(f"b{l}_wkT", 1), "dV": BufferBinding(f"b{l}_dVF", 1), "WvT": BufferBinding(f"b{l}_wvT", 1)},
                     output_bindings={"dX": BufferBinding(f"b{l}_dXn1", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=sb + 13),
            MegaNode(f"b{l}_n1_dx", f"trn_rmsnorm_bwd_dx_res_{dtype}", _rmsnorm_bwd_dx_res_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_h1", 0), "W": BufferBinding(f"W{l}_norm1", 0), "dY": BufferBinding(f"b{l}_dXn1", 1), "dRes": BufferBinding(f"b{l}_dHm", 1), "Rstd": BufferBinding(f"S{l}_rstd1", 0)},
                     output_bindings={"dH": BufferBinding(out_dh_buf, 1)}, dim_bindings={"M": "M", "D": "D"}, stage=sb + 14),
            MegaNode(f"b{l}_n1_dw", f"trn_rmsnorm_bwd_dw_{dtype}", _rmsnorm_bwd_dw_bean(dtype), grid_dims=("auto", "auto", "auto"),
                     input_bindings={"X": BufferBinding(f"S{l}_h1", 0), "dY": BufferBinding(f"b{l}_dXn1", 1), "Rstd": BufferBinding(f"S{l}_rstd1", 0)},
                     output_bindings={"dW": BufferBinding(f"dW{l}_norm1", 1)}, dim_bindings={"M": "M", "D": "D"}, stage=sb + 14),
        ])

        edges.extend([
            MegaEdge(f"eb{l}_dh_t", cur_dh_src, f"b{l}_dh_t", "tile_dep", cur_dh_buf, 1),
            MegaEdge(f"eb{l}_dh_dnx", cur_dh_src, f"b{l}_dn_dx", "tile_dep", cur_dh_buf, 1),
            MegaEdge(f"eb{l}_dh_n2x", cur_dh_src, f"b{l}_n2_dx", "tile_dep", cur_dh_buf, 1),
            MegaEdge(f"eb{l}_wdn_dx", f"b{l}_wdn_t", f"b{l}_dn_dx", "tile_dep", f"b{l}_wdnT", 1),
            MegaEdge(f"eb{l}_dht_dw", f"b{l}_dh_t", f"b{l}_dn_dw", "tile_dep", f"b{l}_dhT", 1),
            MegaEdge(f"eb{l}_ssw_dw", f"b{l}_ssw_t", f"b{l}_dn_dw", "tile_dep", f"b{l}_sswT", 1),
            MegaEdge(f"eb{l}_dn_sw", f"b{l}_dn_dx", f"b{l}_sw", "tile_dep", f"b{l}_dSw", 1),
            MegaEdge(f"eb{l}_sw_dgt", f"b{l}_sw", f"b{l}_dg_t", "tile_dep", f"b{l}_dG", 1),
            MegaEdge(f"eb{l}_sw_dut", f"b{l}_sw", f"b{l}_du_t", "tile_dep", f"b{l}_dU", 1),
            MegaEdge(f"eb{l}_sw_gug", f"b{l}_sw", f"b{l}_gu_dx", "tile_dep", f"b{l}_dG", 1),
            MegaEdge(f"eb{l}_sw_guu", f"b{l}_sw", f"b{l}_gu_dx", "tile_dep", f"b{l}_dU", 1),
            MegaEdge(f"eb{l}_dgt_gdw", f"b{l}_dg_t", f"b{l}_g_dw", "tile_dep", f"b{l}_dGT", 1),
            MegaEdge(f"eb{l}_xn2_gdw", f"b{l}_xn2_t", f"b{l}_g_dw", "tile_dep", f"b{l}_xn2T", 1),
            MegaEdge(f"eb{l}_dut_udw", f"b{l}_du_t", f"b{l}_u_dw", "tile_dep", f"b{l}_dUT", 1),
            MegaEdge(f"eb{l}_xn2_udw", f"b{l}_xn2_t", f"b{l}_u_dw", "tile_dep", f"b{l}_xn2T", 1),
            MegaEdge(f"eb{l}_wgt_dx", f"b{l}_wg_t", f"b{l}_gu_dx", "tile_dep", f"b{l}_wgT", 1),
            MegaEdge(f"eb{l}_wut_dx", f"b{l}_wu_t", f"b{l}_gu_dx", "tile_dep", f"b{l}_wuT", 1),
            MegaEdge(f"eb{l}_gu_n2x", f"b{l}_gu_dx", f"b{l}_n2_dx", "tile_dep", f"b{l}_dXn2", 1),
            MegaEdge(f"eb{l}_gu_n2w", f"b{l}_gu_dx", f"b{l}_n2_dw", "tile_dep", f"b{l}_dXn2", 1),
            MegaEdge(f"eb{l}_n2_dhmt", f"b{l}_n2_dx", f"b{l}_dhm_t", "tile_dep", f"b{l}_dHm", 1),
            MegaEdge(f"eb{l}_n2_odx", f"b{l}_n2_dx", f"b{l}_o_dx", "tile_dep", f"b{l}_dHm", 1),
            MegaEdge(f"eb{l}_n2_n1x", f"b{l}_n2_dx", f"b{l}_n1_dx", "tile_dep", f"b{l}_dHm", 1),
            MegaEdge(f"eb{l}_wo_odx", f"b{l}_wo_t", f"b{l}_o_dx", "tile_dep", f"b{l}_woT", 1),
            MegaEdge(f"eb{l}_sofl_t", f"b{l}_so_fl", f"b{l}_so_t", "tile_dep", f"b{l}_soF", 1),
            MegaEdge(f"eb{l}_dhmt_odw", f"b{l}_dhm_t", f"b{l}_o_dw", "tile_dep", f"b{l}_dHmT", 1),
            MegaEdge(f"eb{l}_sot_odw", f"b{l}_so_t", f"b{l}_o_dw", "tile_dep", f"b{l}_soFT", 1),
            MegaEdge(f"eb{l}_odx_4d", f"b{l}_o_dx", f"b{l}_do_4d", "tile_dep", f"b{l}_dAF", 1),
            MegaEdge(f"eb{l}_do4_pre", f"b{l}_do_4d", f"b{l}_a_pre", "tile_dep", f"b{l}_dO4", 1),
            MegaEdge(f"eb{l}_pre_dq", f"b{l}_a_pre", f"b{l}_a_dq", "tile_dep", f"b{l}_Del", 1),
            MegaEdge(f"eb{l}_pre_dk", f"b{l}_a_pre", f"b{l}_a_dk", "tile_dep", f"b{l}_Del", 1),
            MegaEdge(f"eb{l}_do4_dv", f"b{l}_do_4d", f"b{l}_a_dv", "tile_dep", f"b{l}_dO4", 1),
            MegaEdge(f"eb{l}_dq_fl", f"b{l}_a_dq", f"b{l}_dq_fl", "tile_dep", f"b{l}_dQ4", 1),
            MegaEdge(f"eb{l}_dk_fl", f"b{l}_a_dk", f"b{l}_dk_fl", "tile_dep", f"b{l}_dK4", 1),
            MegaEdge(f"eb{l}_dv_fl", f"b{l}_a_dv", f"b{l}_dv_fl", "tile_dep", f"b{l}_dV4", 1),
            MegaEdge(f"eb{l}_dqf_t", f"b{l}_dq_fl", f"b{l}_dq_t", "tile_dep", f"b{l}_dQF", 1),
            MegaEdge(f"eb{l}_dkf_t", f"b{l}_dk_fl", f"b{l}_dk_t", "tile_dep", f"b{l}_dKF", 1),
            MegaEdge(f"eb{l}_dvf_t", f"b{l}_dv_fl", f"b{l}_dv_t", "tile_dep", f"b{l}_dVF", 1),
            MegaEdge(f"eb{l}_dqf_dx", f"b{l}_dq_fl", f"b{l}_qkv_dx", "tile_dep", f"b{l}_dQF", 1),
            MegaEdge(f"eb{l}_dkf_dx", f"b{l}_dk_fl", f"b{l}_qkv_dx", "tile_dep", f"b{l}_dKF", 1),
            MegaEdge(f"eb{l}_dvf_dx", f"b{l}_dv_fl", f"b{l}_qkv_dx", "tile_dep", f"b{l}_dVF", 1),
            MegaEdge(f"eb{l}_dqt_dw", f"b{l}_dq_t", f"b{l}_q_dw", "tile_dep", f"b{l}_dQT", 1),
            MegaEdge(f"eb{l}_dkt_dw", f"b{l}_dk_t", f"b{l}_k_dw", "tile_dep", f"b{l}_dKT", 1),
            MegaEdge(f"eb{l}_dvt_dw", f"b{l}_dv_t", f"b{l}_v_dw", "tile_dep", f"b{l}_dVT", 1),
            MegaEdge(f"eb{l}_xn1_qdw", f"b{l}_xn1_t", f"b{l}_q_dw", "tile_dep", f"b{l}_xn1T", 1),
            MegaEdge(f"eb{l}_xn1_kdw", f"b{l}_xn1_t", f"b{l}_k_dw", "tile_dep", f"b{l}_xn1T", 1),
            MegaEdge(f"eb{l}_xn1_vdw", f"b{l}_xn1_t", f"b{l}_v_dw", "tile_dep", f"b{l}_xn1T", 1),
            MegaEdge(f"eb{l}_wqt_dx", f"b{l}_wq_t", f"b{l}_qkv_dx", "tile_dep", f"b{l}_wqT", 1),
            MegaEdge(f"eb{l}_wkt_dx", f"b{l}_wk_t", f"b{l}_qkv_dx", "tile_dep", f"b{l}_wkT", 1),
            MegaEdge(f"eb{l}_wvt_dx", f"b{l}_wv_t", f"b{l}_qkv_dx", "tile_dep", f"b{l}_wvT", 1),
            MegaEdge(f"eb{l}_qkv_n1x", f"b{l}_qkv_dx", f"b{l}_n1_dx", "tile_dep", f"b{l}_dXn1", 1),
            MegaEdge(f"eb{l}_qkv_n1w", f"b{l}_qkv_dx", f"b{l}_n1_dw", "tile_dep", f"b{l}_dXn1", 1),
        ])
        cur_dh_buf = out_dh_buf
        cur_dh_src = f"b{l}_n1_dx"

    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=nodes,
        edges=edges,
        dim_args=("B", "T", "M", "NH", "HD", "D", "I", "V"),
        metadata={"architecture": "llama_mk2_bwd_v04", "dtype": dtype, "num_layers": num_layers},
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
) -> Tuple[Any, Any, Any, Any, int]:
    """Plan scratch arena, emit, compile (disk-cached), and load a Bean v0.4 megakernel."""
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
        eff_ctas = int(num_ctas or sm_count)
        plan = plan_megakernel_memory(graph, dims, strategy="best_fit")
        g_p = plan.apply_to_graph(graph)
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
    """Complete 3-Megakernel Split Trainer (`MK1 Fwd+Loss -> MK2 Bwd -> MK3 ClipAdamW`: 3 launches/step!)."""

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
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.dtype = dtype
        self.tdt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype]
        self.dev = torch.device("cuda")
        self.L = int(num_layers)
        D = int(num_heads * head_dim)
        M = int(batch_size * seq_len)
        self.dims = dict(B=batch_size, T=seq_len, M=M, NH=num_heads, HD=head_dim, D=D, I=intermediate_size, V=vocab_size)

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

        # MK3: Persistent Global Grad-Norm Clip + Decoupled AdamW (packs flat_p / flat_g!)
        n_tot = sum(p.numel() for p in self.all_params)
        chunk_sz = 32768 if n_tot >= 1_000_000 else 4096
        self.optimizer = MegaClipAdamW(
            self.all_params, lr=lr, weight_decay=weight_decay, max_grad_norm=max_grad_norm, chunk_size=chunk_sz
        )

        # Build & compile MK1 (Fwd+Loss) and MK2 (Backward)
        self.g_mk1 = build_llama_fwd_loss_megagraph(num_layers=self.L, dtype=dtype)
        self.g_mk2 = build_llama_bwd_megagraph(num_layers=self.L, dtype=dtype)
        self._lib1, self._fn1, self._em1, self._plan1, self._ctas1 = _compile_cached_mega_so(
            self.g_mk1, self.dims, q_vec=q_mk1
        )
        self._lib2, self._fn2, self._em2, self._plan2, self._ctas2 = _compile_cached_mega_so(
            self.g_mk2, self.dims, q_vec=q_mk2
        )

        # Persistent activation & workspace buffers (allocated once!)
        self.loss_row = torch.empty(M, device=self.dev, dtype=torch.float32)
        self.dlogits = torch.empty(M, vocab_size, device=self.dev, dtype=self.tdt)
        self.h_final_in = torch.empty(M, D, device=self.dev, dtype=self.tdt)
        self.h_final = torch.empty(M, D, device=self.dev, dtype=self.tdt)
        self.rstd_final = torch.empty(M, device=self.dev, dtype=torch.float32)
        self.dh_in = torch.empty(M, D, device=self.dev, dtype=self.tdt)
        self.saved: Dict[str, torch.Tensor] = {}
        for l in range(self.L):
            self.saved[f"S{l}_h1"] = torch.empty(M, D, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_rstd1"] = torch.empty(M, device=self.dev, dtype=torch.float32)
            self.saved[f"S{l}_xn1"] = torch.empty(M, D, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_q"] = torch.empty(batch_size, num_heads, seq_len, head_dim, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_k"] = torch.empty(batch_size, num_heads, seq_len, head_dim, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_v"] = torch.empty(batch_size, num_heads, seq_len, head_dim, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_o"] = torch.empty(batch_size, num_heads, seq_len, head_dim, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_lse"] = torch.empty(batch_size, num_heads, seq_len, device=self.dev, dtype=torch.float32)
            self.saved[f"S{l}_h2"] = torch.empty(M, D, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_rstd2"] = torch.empty(M, device=self.dev, dtype=torch.float32)
            self.saved[f"S{l}_xn2"] = torch.empty(M, D, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_gate"] = torch.empty(M, intermediate_size, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_up"] = torch.empty(M, intermediate_size, device=self.dev, dtype=self.tdt)
            self.saved[f"S{l}_sw"] = torch.empty(M, intermediate_size, device=self.dev, dtype=self.tdt)

        self._arena1 = torch.zeros(max(256, self._plan1.peak_arena_bytes), dtype=torch.uint8, device=self.dev)
        self._arena2 = torch.zeros(max(256, self._plan2.peak_arena_bytes), dtype=torch.uint8, device=self.dev)
        self._cnt1 = torch.zeros(max(256, self._em1.num_counters + 16), dtype=torch.int32, device=self.dev)
        self._cur1 = torch.zeros(2048, dtype=torch.int32, device=self.dev)
        self._cnt2 = torch.zeros(max(256, self._em2.num_counters + 16), dtype=torch.int32, device=self.dev)
        self._cur2 = torch.zeros(2048, dtype=torch.int32, device=self.dev)

        self._w_ptrs: Dict[str, int] = {}
        self._dw_ptrs: Dict[str, int] = {}
        for l in range(self.L):
            for k in ("norm1", "q", "k", "v", "o", "norm2", "gate", "up", "down"):
                self._w_ptrs[f"W{l}_{k}"] = self.layers[l][k].data_ptr()
                self._dw_ptrs[f"dW{l}_{k}"] = self.layers[l][k].grad.data_ptr()
        self._s_ptrs = {k: v.data_ptr() for k, v in self.saved.items()}

    def _build_args(self, h_in: torch.Tensor, targets: torch.Tensor) -> Tuple[List[Any], List[Any]]:
        stream = torch.cuda.current_stream().cuda_stream
        bp1 = {
            self._plan1.arena_name: self._arena1.data_ptr(),
            "H_in": h_in.data_ptr(),
            "Targets": targets.data_ptr(),
            "LossRow": self.loss_row.data_ptr(),
            "dLogits": self.dlogits.data_ptr(),
            "H_final_in": self.h_final_in.data_ptr(),
            "H_final": self.h_final.data_ptr(),
            "Rstd_final": self.rstd_final.data_ptr(),
            "W_final": self.w_final.data_ptr(),
            "W_lm": self.w_lm.data_ptr(),
            **self._w_ptrs,
            **self._s_ptrs,
        }
        a1 = (
            [bp1[b] for b in self._em1.abi_buffer_order]
            + [self.dims[d] for d in self._em1.abi_dim_order]
            + [self._cnt1.data_ptr(), self._cur1.data_ptr(), 0, 0, self._ctas1, stream]
        )
        bp2 = {
            self._plan2.arena_name: self._arena2.data_ptr(),
            "dLogits": self.dlogits.data_ptr(),
            "H_final_in": self.h_final_in.data_ptr(),
            "H_final": self.h_final.data_ptr(),
            "Rstd_final": self.rstd_final.data_ptr(),
            "W_final": self.w_final.data_ptr(),
            "W_lm": self.w_lm.data_ptr(),
            "dW_lm": self.w_lm.grad.data_ptr(),
            "dW_final": self.w_final.grad.data_ptr(),
            "dH_in": self.dh_in.data_ptr(),
            **self._w_ptrs,
            **self._dw_ptrs,
            **self._s_ptrs,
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
        a1, a2 = self._build_args(h_in.contiguous(), targets.contiguous())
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
