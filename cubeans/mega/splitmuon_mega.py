"""Fused SplitMuon-D & SplitMuon-P Megakernels (`cubeans.mega.splitmuon_mega`).

Powered by pure-Bean v0.4-alpha.2 `MegaGraph` + P2-12 `MegaParamTableLoop` (`zero_spill=True`):

  1. **AdamW group** (embeddings, `lm_head`, 1-D norms/biases):
     Routed directly to CuBeans' P2-12 `MegaParamTableLoop` AdamW (`~625 GB/s`, 1 launch/group,
     zero flattening, FP32 master moments).
  2. **Pre-NS Megakernel** (1 persistent launch per `(R, C)` bucket of `K` hidden 2-D matrices):
     Fuses Proportional Drift Homeostat (`<m, g>`, `||m||`, `||g||`, `C_t` lerp, `exp`),
     momentum EMA `m`, decoupled Nesterov lookahead `D`, factored 1-D `vr`/`vc` `g^2` EMA,
     RMS-floored `sr_pre`/`sc_pre` & `sr_post`/`sc_post`, Frobenius norm `||D||_F`, and
     `ns_dtype` cast directly into contiguous `X_ns[K, R, C]` — replacing ~35 eager launches/matrix!
  3. **Polar Express 5-step Orthogonalization (`nsfunc`)**:
     Batched Tensor Core `bmm`/`baddbmm` in `ns_dtype` (`bf16` or `f32`), zero `.float()` copy.
  4. **Post-NS Megakernel** (1 persistent launch per `(R, C)` bucket):
     Reads `O` directly in `ns_dtype` (`bf16`/`f32`), applies exact algebraic folding
     (`||O_post||_F^2 = sum_i S_i` and `pn^2 = sum_i inv_i^2 * S_i`, eliminating `O.float()`,
     `O_u`, and `O_scaled` buffers!), updates `NorMuon` `vo`, applies intrinsic spectral µP
     (`SplitMuon-P`) or RMS (`SplitMuon-D`) or trust-ratio scaling modulated by `s_homeo`,
     and fuses decoupled weight decay `p * (1 - lr*wd) + dW` in-place — replacing ~18 launches/matrix!

Drop-in compatible with `Chokyotager/SplitMuon` (`SplitMuonD` & `SplitMuonP`).
"""

from __future__ import annotations

from collections import defaultdict
import ctypes as ct
import hashlib
import math
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.optim import Optimizer

from cubeans.mega.optimizer_mega import compile_optimizer_megakernel
from cubeans.runtime.cache import get_default_cache
from cubeans.runtime.dispatch import get_hardware_summary
from cubeans.runtime.jit import ensure_bean_on_path, get_bean_version


EPS = 1e-8
WR_FLOOR = 0.02

# Fixed Muon quintic coefficients (Keller Jordan)
MUON_NS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# 5-step Polar Express minimax quintic coefficients on [1e-3, 1] with 1.01
# finite-precision safety cushion on steps 1..4 (Amsel et al., arXiv:2505.16932)
POLAR_EXPRESS_5: Tuple[Tuple[float, float, float], ...] = (
    (8.3864641622, -24.3696499437, 17.7251165175),  # step 1
    (4.1414199835, -3.0172746701, 0.5524273353),    # step 2
    (3.9226309693, -2.8671851686, 0.5356524592),    # step 3
    (3.2540457594, -2.3922330800, 0.4827334371),    # step 4
    (2.2737499944, -1.6446603679, 0.4161909275),    # step 5
)


def nsfunc(
    X: torch.Tensor,
    steps: int = 5,
    coeffs: Optional[Sequence[Tuple[float, float, float]]] = POLAR_EXPRESS_5,
) -> torch.Tensor:
    """Quintic Newton-Schulz / Polar Express orthogonalization on batched matrices."""
    if X.dim() == 2:
        return nsfunc(X[None], steps=steps, coeffs=coeffs)[0]
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT

    if coeffs is None:
        step_coeffs = (MUON_NS,) * steps
    else:
        step_coeffs = coeffs[:steps]
        if len(step_coeffs) < steps:
            step_coeffs = tuple(step_coeffs) + (coeffs[-1],) * (steps - len(step_coeffs))

    for a, b, c in step_coeffs:
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)  # b*A + c*A^2, fused
        del A
        X = torch.baddbmm(X, B, X, beta=a)           # a*X + B@X, fused
        del B
    return X.mT if transpose else X


def _cast_in(expr: str, dt: str) -> str:
    return f"f32({expr})" if dt != "f32" else expr


def _cast_out(expr: str, dt: str) -> str:
    return f"{dt}({expr})" if dt != "f32" else expr


def _torch_to_bean_dt(dt: torch.dtype) -> Optional[str]:
    return {
        torch.bfloat16: "bf16",
        torch.float16: "f16",
        torch.float32: "f32",
    }.get(dt)


# =============================================================================
# Pure-Bean Pre-NS Megakernel Specs
# =============================================================================

def _pre_row_bean(pdt: str, mdt: str) -> str:
    """Stage 0a: Coalesced row stats (<m,g>, ||m||^2, ||g||^2), VR EMA, M update, D_tmp Nesterov."""
    g_in = _cast_in("G[r, c]", pdt)
    m_in = _cast_in("M[r, c]", mdt)
    m_out = _cast_out("m_new", mdt)
    return f"""
bean sm_pre_row_{pdt}_{mdt}(
    G: {pdt}[R, C], M: {mdt}[R, C], VR: f32[R], H: f32[HL]
) -> (
    M_out: {mdt}[R, C], D_tmp: f32[R, C], VR_out: f32[R],
    RD: f32[R], RM: f32[R], RG: f32[R]
) {{
  par r in 0..R {{
    let b1      = H[clamp_idx(0, HL)]
    let b2      = H[clamp_idx(1, HL)]
    let na      = H[clamp_idx(2, HL)]
    let a_m     = H[clamp_idx(3, HL)]
    let needs_v = H[clamp_idx(12, HL)]
    let (s_g2, s_mg, s_m2) = tile_fold c in 0..C using Product(Sum, Product(Sum, Sum)) {{
      let g = {g_in}
      let m = {m_in}
      (g * g, m * g, m * m)
    }}
    let vr_cur = VR[r]
    VR_out[r] := mask(needs_v > 0.5, b2 * vr_cur + (1.0 - b2) * (s_g2 / f32(C)), vr_cur)
    RD[r] := s_mg
    RM[r] := s_m2
    RG[r] := s_g2
    par c in 0..C {{
      let g = {g_in}
      let m = {m_in}
      let m_new = b1 * m + (1.0 - b1) * g
      M_out[r, c] := {m_out}
      D_tmp[r, c] := a_m * m_new + na * g
    }}
  }}
}}
"""


def _pre_row_nov_bean(pdt: str, mdt: str) -> str:
    """Stage 0 (NorMuon / use_v=False): Fuses RowDN2 directly into Stage 0 (eliminates extra D_tmp pass!)."""
    g_in = _cast_in("G[r, c]", pdt)
    m_in = _cast_in("M[r, c]", mdt)
    m_out = _cast_out("m_new", mdt)
    return f"""
bean sm_pre_row_nov_{pdt}_{mdt}(
    G: {pdt}[R, C], M: {mdt}[R, C], H: f32[HL]
) -> (
    M_out: {mdt}[R, C], D_tmp: f32[R, C], RowDN2: f32[R],
    RD: f32[R], RM: f32[R], RG: f32[R]
) {{
  par r in 0..R {{
    let b1  = H[clamp_idx(0, HL)]
    let na  = H[clamp_idx(2, HL)]
    let a_m = H[clamp_idx(3, HL)]
    let (s_d2, s_mg, s_m2, s_g2) = tile_fold c in 0..C using Product(Sum, Product(Sum, Product(Sum, Sum))) {{
      let g = {g_in}
      let m = {m_in}
      let m_new = b1 * m + (1.0 - b1) * g
      let d = a_m * m_new + na * g
      (d * d, m * g, m * m, g * g)
    }}
    RowDN2[r] := s_d2
    RD[r] := s_mg
    RM[r] := s_m2
    RG[r] := s_g2
    par c in 0..C {{
      let g = {g_in}
      let m = {m_in}
      let m_new = b1 * m + (1.0 - b1) * g
      M_out[r, c] := {m_out}
      D_tmp[r, c] := a_m * m_new + na * g
    }}
  }}
}}
"""


def _pre_col_bean(pdt: str) -> str:
    """Stage 0b: Column g^2 mean EMA into VC[c]."""
    g_in = _cast_in("G[r, c]", pdt)
    return f"""
bean sm_pre_col_{pdt}(G: {pdt}[R, C], VC: f32[C], H: f32[HL]) -> (VC_out: f32[C]) {{
  par c in 0..C {{
    let b2 = H[clamp_idx(1, HL)]
    let s_g2 = tile_fold r in 0..R using Sum {{
      let g = {g_in}
      g * g
    }}
    VC_out[c] := b2 * VC[c] + (1.0 - b2) * (s_g2 / f32(R))
  }}
}}
"""


_PRE_HOMEO_BEAN = """
bean sm_pre_homeo(
    RD: f32[R], RM: f32[R], RG: f32[R], C_st: f32[ONE], H: f32[HL]
) -> (C_st_out: f32[ONE], S_homeo: f32[ONE]) {
  par u in 0..ONE {
    let homeo_k    = H[clamp_idx(8, HL)]
    let homeo_cap  = H[clamp_idx(9, HL)]
    let homeo_beta = H[clamp_idx(10, HL)]
    let use_now    = H[clamp_idx(11, HL)]
    let eps        = H[clamp_idx(13, HL)]
    let (tot_mg, tot_m2, tot_g2) = tile_fold r in 0..R using Product(Sum, Product(Sum, Sum)) {
      (RD[r], RM[r], RG[r])
    }
    let cos_val = tot_mg / (sqrt(tot_m2) * sqrt(tot_g2) + eps)
    let c_prev = C_st[u]
    let c_new = mask(use_now > 0.5, c_prev + (1.0 - homeo_beta) * (cos_val - c_prev), c_prev)
    C_st_out[u] := c_new
    let s_h = mask(use_now > 0.5, exp(clamp(c_new * homeo_k, 0.0 - homeo_cap, homeo_cap)), 1.0)
    S_homeo[u] := s_h
  }
}
"""


def _pre_scale_1d_bean(tag: str) -> str:
    """Stage 1: Compute RMS-floored reciprocal 1-D pre & post whitening scales (O(L), 1 CTA)."""
    return f"""
bean sm_pre_scale_{tag}(
    V: f32[L], U: f32[ONE], H: f32[HL]
) -> (INV_PRE: f32[L], INV_POST: f32[L]) {{
  par u in 0..ONE {{
    let inv_bc2 = H[clamp_idx(4, HL)]
    let p_pre   = H[clamp_idx(5, HL)]
    let p_post  = H[clamp_idx(6, HL)]
    let fl_1d   = H[clamp_idx(7, HL)]
    let eps     = H[clamp_idx(13, HL)]
    let ms_pre = tile_fold i in 0..L using Sum {{
      let x = max(V[i] * inv_bc2, 0.0)
      let v_p = mask(p_pre == 0.0, 1.0,
                mask(p_pre == 0.25, sqrt(sqrt(x)),
                mask(p_pre == 0.5, sqrt(x),
                mask(x > 0.0, pow(x, p_pre), 0.0))))
      v_p * v_p
    }}
    let floor_pre = fl_1d * sqrt(ms_pre / f32(L))
    let ms_post = tile_fold i in 0..L using Sum {{
      let x = max(V[i] * inv_bc2, 0.0)
      let v_p = mask(p_post == 0.0, 1.0,
                mask(p_post == 0.25, sqrt(sqrt(x)),
                mask(p_post == 0.5, sqrt(x),
                mask(x > 0.0, pow(x, p_post), 0.0))))
      v_p * v_p
    }}
    let floor_post = fl_1d * sqrt(ms_post / f32(L))
    par i in 0..L {{
      let x = max(V[i] * inv_bc2, 0.0)
      let vp_pre = mask(p_pre == 0.0, 1.0,
                   mask(p_pre == 0.25, sqrt(sqrt(x)),
                   mask(p_pre == 0.5, sqrt(x),
                   mask(x > 0.0, pow(x, p_pre), 0.0))))
      let s_pre = mask(p_pre == 0.0, 1.0, max(vp_pre, floor_pre) + eps)
      INV_PRE[i] := 1.0 / s_pre
      let vp_post = mask(p_post == 0.0, 1.0,
                    mask(p_post == 0.25, sqrt(sqrt(x)),
                    mask(p_post == 0.5, sqrt(x),
                    mask(x > 0.0, pow(x, p_post), 0.0))))
      let s_post = mask(p_post == 0.0, 1.0, max(vp_post, floor_post) + eps)
      INV_POST[i] := 1.0 / s_post
    }}
  }}
}}
"""


_PRE_DNORM_ROW_V_BEAN = """
bean sm_pre_dnorm_row_v(
    D_tmp: f32[R, C], INV_SR: f32[R], INV_SC: f32[C]
) -> (RowDN2: f32[R]) {
  par r in 0..R {
    let inv_sr = INV_SR[r]
    let s2 = tile_fold c in 0..C using Sum {
      let d = D_tmp[r, c] * inv_sr * INV_SC[c]
      d * d
    }
    RowDN2[r] := s2
  }
}
"""

_PRE_DNORM_ROW_NOV_BEAN = """
bean sm_pre_dnorm_row_nov(D_tmp: f32[R, C]) -> (RowDN2: f32[R]) {
  par r in 0..R {
    let s2 = tile_fold c in 0..C using Sum {
      let d = D_tmp[r, c]
      d * d
    }
    RowDN2[r] := s2
  }
}
"""

_PRE_INV_DN_BEAN = """
bean sm_pre_inv_dn(RowDN2: f32[R], H: f32[HL]) -> (InvDN: f32[ONE]) {
  par u in 0..ONE {
    let eps = H[clamp_idx(13, HL)]
    let tot = tile_fold r in 0..R using Sum { RowDN2[r] }
    InvDN[u] := 1.0 / max(sqrt(tot), eps)
  }
}
"""


def _pre_write_x_bean(nsdt: str, use_v: bool) -> str:
    x_out = _cast_out("val", nsdt)
    if use_v:
        return f"""
bean sm_pre_write_x_v_{nsdt}(
    D_tmp: f32[R, C], INV_SR: f32[R], INV_SC: f32[C], InvDN: f32[ONE]
) -> (X_ns: {nsdt}[R, C]) {{
  par r in 0..R {{
    let scale_r = INV_SR[r] * InvDN[clamp_idx(0, ONE)]
    par c in 0..C {{
      let val = D_tmp[r, c] * scale_r * INV_SC[c]
      X_ns[r, c] := {x_out}
    }}
  }}
}}
"""
    return f"""
bean sm_pre_write_x_nov_{nsdt}(
    D_tmp: f32[R, C], InvDN: f32[ONE]
) -> (X_ns: {nsdt}[R, C]) {{
  par r in 0..R {{
    let inv_dn = InvDN[clamp_idx(0, ONE)]
    par c in 0..C {{
      let val = D_tmp[r, c] * inv_dn
      X_ns[r, c] := {x_out}
    }}
  }}
}}
"""


# =============================================================================
# Pure-Bean Post-NS Megakernel Specs (Exact Algebraic Folding!)
# =============================================================================

def _post_sq_row_bean(nsdt: str, use_v: bool) -> str:
    """Stage 0 (R >= C): Coalesced row sum-of-squares of post-unwhitened O."""
    o_in = _cast_in("O[r, c]", nsdt)
    if use_v:
        return f"""
bean sm_post_sq_row_v_{nsdt}(
    O: {nsdt}[R, C], INV_SR: f32[R], INV_SC: f32[C]
) -> (AxisSq: f32[R]) {{
  par r in 0..R {{
    let inv_sr = INV_SR[r]
    let s2 = tile_fold c in 0..C using Sum {{
      let o = {o_in} * inv_sr * INV_SC[c]
      o * o
    }}
    AxisSq[r] := s2
  }}
}}
"""
    return f"""
bean sm_post_sq_row_nov_{nsdt}(O: {nsdt}[R, C]) -> (AxisSq: f32[R]) {{
  par r in 0..R {{
    let s2 = tile_fold c in 0..C using Sum {{
      let o = {o_in}
      o * o
    }}
    AxisSq[r] := s2
  }}
}}
"""


def _post_sq_col_bean(nsdt: str, use_v: bool) -> str:
    """Stage 0 (R < C): Column sum-of-squares of post-unwhitened O."""
    o_in = _cast_in("O[r, c]", nsdt)
    if use_v:
        return f"""
bean sm_post_sq_col_v_{nsdt}(
    O: {nsdt}[R, C], INV_SR: f32[R], INV_SC: f32[C]
) -> (AxisSq: f32[C]) {{
  par c in 0..C {{
    let inv_sc = INV_SC[c]
    let s2 = tile_fold r in 0..R using Sum {{
      let o = {o_in} * INV_SR[r] * inv_sc
      o * o
    }}
    AxisSq[c] := s2
  }}
}}
"""
    return f"""
bean sm_post_sq_col_nov_{nsdt}(O: {nsdt}[R, C]) -> (AxisSq: f32[C]) {{
  par c in 0..C {{
    let s2 = tile_fold r in 0..R using Sum {{
      let o = {o_in}
      o * o
    }}
    AxisSq[c] := s2
  }}
}}
"""


_POST_NORMUON_PN_BEAN = """
bean sm_post_normuon_pn(
    AxisSq: f32[L], VO: f32[L], S_homeo: f32[ONE], WR: f32[ONE], H: f32[HL]
) -> (VO_out: f32[L], InvAxis: f32[L], StepMult: f32[ONE]) {
  par u in 0..ONE {
    let b2_row     = H[clamp_idx(2, HL)]
    let inv_bc_r   = H[clamp_idx(3, HL)]
    let use_rn     = H[clamp_idx(4, HL)]
    let base_scale = H[clamp_idx(5, HL)]
    let is_trust   = H[clamp_idx(6, HL)]
    let trust_min  = H[clamp_idx(7, HL)]
    let eps        = H[clamp_idx(8, HL)]
    let other_dim  = H[clamp_idx(9, HL)]
    let norm_sq = tile_fold i in 0..L using Sum { AxisSq[i] }
    let o_norm = max(sqrt(norm_sq), eps)
    let inv_denom = 1.0 / (other_dim * o_norm * o_norm)
    let pn_sq = tile_fold i in 0..L using Sum {
      let vo_old = VO[i]
      let mean_u2 = AxisSq[i] * inv_denom
      let vo_new = mask(use_rn > 0.5, b2_row * vo_old + (1.0 - b2_row) * mean_u2, vo_old)
      let inv_i = mask(use_rn > 0.5, rsqrt(vo_new * inv_bc_r + 1e-10), 1.0)
      inv_i * inv_i * AxisSq[i]
    }
    let pn = max(sqrt(pn_sq), eps)
    let wr_eff = mask(is_trust > 0.5, max(WR[u], trust_min), 1.0)
    StepMult[u] := (base_scale * wr_eff * S_homeo[u]) / pn
    par i in 0..L {
      let vo_old = VO[i]
      let mean_u2 = AxisSq[i] * inv_denom
      let vo_new = mask(use_rn > 0.5, b2_row * vo_old + (1.0 - b2_row) * mean_u2, vo_old)
      VO_out[i] := vo_new
      InvAxis[i] := mask(use_rn > 0.5, rsqrt(vo_new * inv_bc_r + 1e-10), 1.0)
    }
  }
}
"""


def _post_apply_row_bean(pdt: str, nsdt: str, use_v: bool) -> str:
    """Stage 2 (R >= C): Fused unwhiten * NorMuon * step_mult + decoupled WD + P.add_."""
    o_in = _cast_in("O[r, c]", nsdt)
    p_in = _cast_in("P[r, c]", pdt)
    p_out = _cast_out("p_new", pdt)
    if use_v:
        return f"""
bean sm_post_apply_row_v_{pdt}_{nsdt}(
    P: {pdt}[R, C], O: {nsdt}[R, C], INV_SR: f32[R], INV_SC: f32[C],
    InvAxis: f32[R], StepMult: f32[ONE], H: f32[HL]
) -> (P_out: {pdt}[R, C]) {{
  par r in 0..R {{
    let wd_keep = H[clamp_idx(1, HL)]
    let mult_r = StepMult[clamp_idx(0, ONE)] * INV_SR[r] * InvAxis[r]
    par c in 0..C {{
      let dw = {o_in} * mult_r * INV_SC[c]
      let p_new = {p_in} * wd_keep + dw
      P_out[r, c] := {p_out}
    }}
  }}
}}
"""
    return f"""
bean sm_post_apply_row_nov_{pdt}_{nsdt}(
    P: {pdt}[R, C], O: {nsdt}[R, C], InvAxis: f32[R], StepMult: f32[ONE], H: f32[HL]
) -> (P_out: {pdt}[R, C]) {{
  par r in 0..R {{
    let wd_keep = H[clamp_idx(1, HL)]
    let mult_r = StepMult[clamp_idx(0, ONE)] * InvAxis[r]
    par c in 0..C {{
      let dw = {o_in} * mult_r
      let p_new = {p_in} * wd_keep + dw
      P_out[r, c] := {p_out}
    }}
  }}
}}
"""


def _post_apply_col_bean(pdt: str, nsdt: str, use_v: bool) -> str:
    """Stage 2 (R < C): Fused unwhiten * NorMuon(col) * step_mult + decoupled WD + P.add_."""
    o_in = _cast_in("O[r, c]", nsdt)
    p_in = _cast_in("P[r, c]", pdt)
    p_out = _cast_out("p_new", pdt)
    if use_v:
        return f"""
bean sm_post_apply_col_v_{pdt}_{nsdt}(
    P: {pdt}[R, C], O: {nsdt}[R, C], INV_SR: f32[R], INV_SC: f32[C],
    InvAxis: f32[C], StepMult: f32[ONE], H: f32[HL]
) -> (P_out: {pdt}[R, C]) {{
  par r in 0..R {{
    let wd_keep = H[clamp_idx(1, HL)]
    let mult_r = StepMult[clamp_idx(0, ONE)] * INV_SR[r]
    par c in 0..C {{
      let dw = {o_in} * mult_r * INV_SC[c] * InvAxis[c]
      let p_new = {p_in} * wd_keep + dw
      P_out[r, c] := {p_out}
    }}
  }}
}}
"""
    return f"""
bean sm_post_apply_col_nov_{pdt}_{nsdt}(
    P: {pdt}[R, C], O: {nsdt}[R, C], InvAxis: f32[C], StepMult: f32[ONE], H: f32[HL]
) -> (P_out: {pdt}[R, C]) {{
  par r in 0..R {{
    let wd_keep = H[clamp_idx(1, HL)]
    let mult_r = StepMult[clamp_idx(0, ONE)]
    par c in 0..C {{
      let dw = {o_in} * mult_r * InvAxis[c]
      let p_new = {p_in} * wd_keep + dw
      P_out[r, c] := {p_out}
    }}
  }}
}}
"""


# =============================================================================
# MegaGraph Builders & Disk-Cached Compilation
# =============================================================================

def build_splitmuon_pre_megagraph(
    *,
    pdt: str = "bf16",
    mdt: str = "bf16",
    nsdt: str = "bf16",
    use_v: bool = True,
) -> Any:
    """Build the 1-launch Pre-NS `MegaGraph` + `MegaParamTableLoop` for a `(R, C)` bucket."""
    ensure_bean_on_path()
    from bean_mega_ir import (
        BufferBinding,
        MegaBuffer,
        MegaEdge,
        MegaGraph,
        MegaNode,
        MegaParamTableLoop,
    )

    # FP32 normalizes D_tmp in place. A second table for the same allocation
    # would fail Bean's cross-table disjointness check before any update.
    if nsdt == "f32":
        ns_buffers = [MegaBuffer("D_tmp", "f32", ("R", "C"), kind="output", access_mode="read_write", is_param_table=True)]
        x_output = BufferBinding("D_tmp", 2)
    else:
        ns_buffers = [
            MegaBuffer("D_tmp", "f32", ("R", "C"), kind="scratch", is_param_table=True),
            MegaBuffer("X_ns", nsdt, ("R", "C"), kind="output", is_param_table=True),
        ]
        x_output = BufferBinding("X_ns", 1)
    ns_names = [b.name for b in ns_buffers]
    vtag = "v" if use_v else "nov"
    gname = f"mega_sm_pre_{pdt}_{mdt}_{nsdt}_{vtag}"
    if use_v:
        buffers = [
            MegaBuffer("G", pdt, ("R", "C"), kind="input", is_param_table=True),
            MegaBuffer("M", mdt, ("R", "C"), kind="weight", access_mode="read_write", is_param_table=True),
            *ns_buffers,
            MegaBuffer("VR", "f32", ("R",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("VC", "f32", ("C",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("RD", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("RM", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("RG", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("RowDN2", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("C_st", "f32", (1,), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("S_homeo", "f32", (1,), kind="output", is_param_table=True),
            MegaBuffer("InvDN", "f32", (1,), kind="scratch", is_param_table=True),
            MegaBuffer("INV_SR_pre", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("INV_SR_post", "f32", ("R",), kind="output", is_param_table=True),
            MegaBuffer("INV_SC_pre", "f32", ("C",), kind="scratch", is_param_table=True),
            MegaBuffer("INV_SC_post", "f32", ("C",), kind="output", is_param_table=True),
            MegaBuffer("U", "f32", (1,), kind="input"),
            MegaBuffer("H", "f32", (16,), kind="input"),
            MegaBuffer("param_lengths", "i32", ("K",), kind="input"),
        ]
        table_bufs = [
            "G", "M", *ns_names, "VR", "VC", "RD", "RM", "RG",
            "RowDN2", "C_st", "S_homeo", "InvDN",
            "INV_SR_pre", "INV_SR_post", "INV_SC_pre", "INV_SC_post",
        ]
        nodes = [
            MegaNode(
                node_id="n_pre_row",
                op_name=f"sm_pre_row_{pdt}_{mdt}",
                bean_source=_pre_row_bean(pdt, mdt),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"G": BufferBinding("G", 0), "M": BufferBinding("M", 0),
                                "VR": BufferBinding("VR", 0), "H": BufferBinding("H", 0)},
                output_bindings={"M_out": BufferBinding("M", 1), "D_tmp": BufferBinding("D_tmp", 1),
                                 "VR_out": BufferBinding("VR", 1), "RD": BufferBinding("RD", 1),
                                 "RM": BufferBinding("RM", 1), "RG": BufferBinding("RG", 1)},
                dim_bindings={"R": "R", "C": "C", "HL": 16},
                stage=0,
            ),
            MegaNode(
                node_id="n_pre_col",
                op_name=f"sm_pre_col_{pdt}",
                bean_source=_pre_col_bean(pdt),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"G": BufferBinding("G", 0), "VC": BufferBinding("VC", 0), "H": BufferBinding("H", 0)},
                output_bindings={"VC_out": BufferBinding("VC", 1)},
                dim_bindings={"R": "R", "C": "C", "HL": 16},
                stage=0,
            ),
            MegaNode(
                node_id="n_homeo",
                op_name="sm_pre_homeo",
                bean_source=_PRE_HOMEO_BEAN,
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"RD": BufferBinding("RD", 1), "RM": BufferBinding("RM", 1),
                                "RG": BufferBinding("RG", 1), "C_st": BufferBinding("C_st", 0),
                                "H": BufferBinding("H", 0)},
                output_bindings={"C_st_out": BufferBinding("C_st", 1), "S_homeo": BufferBinding("S_homeo", 1)},
                dim_bindings={"R": "R", "ONE": 1, "HL": 16},
                stage=1,
            ),
            MegaNode(
                node_id="n_scale_r",
                op_name="sm_pre_scale_r",
                bean_source=_pre_scale_1d_bean("r"),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"V": BufferBinding("VR", 1), "U": BufferBinding("U", 0), "H": BufferBinding("H", 0)},
                output_bindings={"INV_PRE": BufferBinding("INV_SR_pre", 1), "INV_POST": BufferBinding("INV_SR_post", 1)},
                dim_bindings={"L": "R", "ONE": 1, "HL": 16},
                stage=1,
            ),
            MegaNode(
                node_id="n_scale_c",
                op_name="sm_pre_scale_c",
                bean_source=_pre_scale_1d_bean("c"),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"V": BufferBinding("VC", 1), "U": BufferBinding("U", 0), "H": BufferBinding("H", 0)},
                output_bindings={"INV_PRE": BufferBinding("INV_SC_pre", 1), "INV_POST": BufferBinding("INV_SC_post", 1)},
                dim_bindings={"L": "C", "ONE": 1, "HL": 16},
                stage=1,
            ),
            MegaNode(
                node_id="n_dnorm_row",
                op_name="sm_pre_dnorm_row_v",
                bean_source=_PRE_DNORM_ROW_V_BEAN,
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"D_tmp": BufferBinding("D_tmp", 1),
                                "INV_SR": BufferBinding("INV_SR_pre", 1),
                                "INV_SC": BufferBinding("INV_SC_pre", 1)},
                output_bindings={"RowDN2": BufferBinding("RowDN2", 1)},
                dim_bindings={"R": "R", "C": "C"},
                stage=2,
            ),
            MegaNode(
                node_id="n_inv_dn",
                op_name="sm_pre_inv_dn",
                bean_source=_PRE_INV_DN_BEAN,
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"RowDN2": BufferBinding("RowDN2", 1), "H": BufferBinding("H", 0)},
                output_bindings={"InvDN": BufferBinding("InvDN", 1)},
                dim_bindings={"R": "R", "ONE": 1, "HL": 16},
                stage=3,
            ),
            MegaNode(
                node_id="n_write_x",
                op_name=f"sm_pre_write_x_v_{nsdt}",
                bean_source=_pre_write_x_bean(nsdt, True),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"D_tmp": BufferBinding("D_tmp", 1),
                                "INV_SR": BufferBinding("INV_SR_pre", 1),
                                "INV_SC": BufferBinding("INV_SC_pre", 1),
                                "InvDN": BufferBinding("InvDN", 1)},
                output_bindings={"X_ns": x_output},
                dim_bindings={"R": "R", "C": "C", "ONE": 1},
                stage=4,
            ),
        ]
        edges = [
            MegaEdge("e_row_homeo", "n_pre_row", "n_homeo", "tile_dep", "RD", 1),
            MegaEdge("e_row_sr", "n_pre_row", "n_scale_r", "tile_dep", "VR", 1),
            MegaEdge("e_col_sc", "n_pre_col", "n_scale_c", "tile_dep", "VC", 1),
            MegaEdge("e_sr_dn", "n_scale_r", "n_dnorm_row", "tile_dep", "INV_SR_pre", 1),
            MegaEdge("e_sc_dn", "n_scale_c", "n_dnorm_row", "tile_dep", "INV_SC_pre", 1),
            MegaEdge("e_dn_inv", "n_dnorm_row", "n_inv_dn", "tile_dep", "RowDN2", 1),
            MegaEdge("e_inv_wx", "n_inv_dn", "n_write_x", "tile_dep", "InvDN", 1),
        ]
    else:
        # Ultra-fast NorMuon / no-whitening path: RowDN2 fused directly into Stage 0 (only 2 matrix passes!)
        buffers = [
            MegaBuffer("G", pdt, ("R", "C"), kind="input", is_param_table=True),
            MegaBuffer("M", mdt, ("R", "C"), kind="weight", access_mode="read_write", is_param_table=True),
            *ns_buffers,
            MegaBuffer("RD", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("RM", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("RG", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("RowDN2", "f32", ("R",), kind="scratch", is_param_table=True),
            MegaBuffer("C_st", "f32", (1,), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("S_homeo", "f32", (1,), kind="output", is_param_table=True),
            MegaBuffer("InvDN", "f32", (1,), kind="scratch", is_param_table=True),
            MegaBuffer("H", "f32", (16,), kind="input"),
            MegaBuffer("param_lengths", "i32", ("K",), kind="input"),
        ]
        table_bufs = [
            "G", "M", *ns_names, "RD", "RM", "RG",
            "RowDN2", "C_st", "S_homeo", "InvDN",
        ]
        nodes = [
            MegaNode(
                node_id="n_pre_row",
                op_name=f"sm_pre_row_nov_{pdt}_{mdt}",
                bean_source=_pre_row_nov_bean(pdt, mdt),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"G": BufferBinding("G", 0), "M": BufferBinding("M", 0), "H": BufferBinding("H", 0)},
                output_bindings={"M_out": BufferBinding("M", 1), "D_tmp": BufferBinding("D_tmp", 1),
                                 "RowDN2": BufferBinding("RowDN2", 1), "RD": BufferBinding("RD", 1),
                                 "RM": BufferBinding("RM", 1), "RG": BufferBinding("RG", 1)},
                dim_bindings={"R": "R", "C": "C", "HL": 16},
                stage=0,
            ),
            MegaNode(
                node_id="n_homeo",
                op_name="sm_pre_homeo",
                bean_source=_PRE_HOMEO_BEAN,
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"RD": BufferBinding("RD", 1), "RM": BufferBinding("RM", 1),
                                "RG": BufferBinding("RG", 1), "C_st": BufferBinding("C_st", 0),
                                "H": BufferBinding("H", 0)},
                output_bindings={"C_st_out": BufferBinding("C_st", 1), "S_homeo": BufferBinding("S_homeo", 1)},
                dim_bindings={"R": "R", "ONE": 1, "HL": 16},
                stage=1,
            ),
            MegaNode(
                node_id="n_inv_dn",
                op_name="sm_pre_inv_dn",
                bean_source=_PRE_INV_DN_BEAN,
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"RowDN2": BufferBinding("RowDN2", 1), "H": BufferBinding("H", 0)},
                output_bindings={"InvDN": BufferBinding("InvDN", 1)},
                dim_bindings={"R": "R", "ONE": 1, "HL": 16},
                stage=1,
            ),
            MegaNode(
                node_id="n_write_x",
                op_name=f"sm_pre_write_x_nov_{nsdt}",
                bean_source=_pre_write_x_bean(nsdt, False),
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"D_tmp": BufferBinding("D_tmp", 1), "InvDN": BufferBinding("InvDN", 1)},
                output_bindings={"X_ns": x_output},
                dim_bindings={"R": "R", "C": "C", "ONE": 1},
                stage=2,
            ),
        ]
        edges = [
            MegaEdge("e_row_homeo", "n_pre_row", "n_homeo", "tile_dep", "RD", 1),
            MegaEdge("e_row_inv", "n_pre_row", "n_inv_dn", "tile_dep", "RowDN2", 1),
            MegaEdge("e_inv_wx", "n_inv_dn", "n_write_x", "tile_dep", "InvDN", 1),
        ]

    pt_loops = [
        MegaParamTableLoop(
            loop_id="pt_pre_bucket",
            num_params_dim="K",
            lengths_buffer="param_lengths",
            body_node_ids=tuple(n.node_id for n in nodes),
            length_dim_name="Entry",
            param_var="p_idx",
            table_buffers=tuple(table_bufs),
            require_disjoint_entries=True,
        )
    ]
    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=nodes,
        edges=edges,
        dim_args=("K", "R", "C"),
        param_table_loops=pt_loops,
        metadata={"architecture": "mega_splitmuon_pre", "pdt": pdt, "mdt": mdt, "nsdt": nsdt, "use_v": use_v},
    )
    graph.validate()
    return graph


def build_splitmuon_post_megagraph(
    *,
    pdt: str = "bf16",
    nsdt: str = "bf16",
    axis_mode: str = "row",  # "row" when R >= C, "col" when R < C
    use_v: bool = True,
) -> Any:
    """Build the 1-launch Post-NS `MegaGraph` + `MegaParamTableLoop` with exact algebraic folding."""
    ensure_bean_on_path()
    from bean_mega_ir import (
        BufferBinding,
        MegaBuffer,
        MegaEdge,
        MegaGraph,
        MegaNode,
        MegaParamTableLoop,
    )

    assert axis_mode in ("row", "col")
    vtag = "v" if use_v else "nov"
    gname = f"mega_sm_post_{pdt}_{nsdt}_{axis_mode}_{vtag}"
    l_dim = "R" if axis_mode == "row" else "C"

    buffers = [
        MegaBuffer("P", pdt, ("R", "C"), kind="weight", mutable=True, is_param_table=True),
        MegaBuffer("O", nsdt, ("R", "C"), kind="input", is_param_table=True),
        MegaBuffer("AxisSq", "f32", (l_dim,), kind="scratch", is_param_table=True),
        MegaBuffer("VO", "f32", (l_dim,), kind="weight", access_mode="read_write", is_param_table=True),
        MegaBuffer("InvAxis", "f32", (l_dim,), kind="scratch", is_param_table=True),
        MegaBuffer("S_homeo", "f32", (1,), kind="input", is_param_table=True),
        MegaBuffer("WR", "f32", (1,), kind="input", is_param_table=True),
        MegaBuffer("StepMult", "f32", (1,), kind="scratch", is_param_table=True),
        MegaBuffer("H", "f32", (16,), kind="input"),
        MegaBuffer("param_lengths", "i32", ("K",), kind="input"),
    ]
    table_bufs = ["P", "O", "AxisSq", "VO", "InvAxis", "S_homeo", "WR", "StepMult"]
    if use_v:
        buffers.extend([
            MegaBuffer("INV_SR", "f32", ("R",), kind="input", is_param_table=True),
            MegaBuffer("INV_SC", "f32", ("C",), kind="input", is_param_table=True),
        ])
        table_bufs.extend(["INV_SR", "INV_SC"])

    sq_in = {"O": BufferBinding("O", 0)}
    apply_in = {
        "P": BufferBinding("P", 0),
        "O": BufferBinding("O", 0),
        "InvAxis": BufferBinding("InvAxis", 1),
        "StepMult": BufferBinding("StepMult", 1),
        "H": BufferBinding("H", 0),
    }
    if use_v:
        sq_in["INV_SR"] = BufferBinding("INV_SR", 0)
        sq_in["INV_SC"] = BufferBinding("INV_SC", 0)
        apply_in["INV_SR"] = BufferBinding("INV_SR", 0)
        apply_in["INV_SC"] = BufferBinding("INV_SC", 0)

    sq_src = _post_sq_row_bean(nsdt, use_v) if axis_mode == "row" else _post_sq_col_bean(nsdt, use_v)
    sq_op = f"sm_post_sq_{axis_mode}_{vtag}_{nsdt}"
    apply_src = (
        _post_apply_row_bean(pdt, nsdt, use_v)
        if axis_mode == "row"
        else _post_apply_col_bean(pdt, nsdt, use_v)
    )
    apply_op = f"sm_post_apply_{axis_mode}_{vtag}_{pdt}_{nsdt}"

    nodes = [
        MegaNode(
            node_id="n_post_sq",
            op_name=sq_op,
            bean_source=sq_src,
            grid_dims=("auto", "auto", "auto"),
            input_bindings=sq_in,
            output_bindings={"AxisSq": BufferBinding("AxisSq", 1)},
            dim_bindings={"R": "R", "C": "C"},
            stage=0,
        ),
        MegaNode(
            node_id="n_post_normuon",
            op_name="sm_post_normuon_pn",
            bean_source=_POST_NORMUON_PN_BEAN,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={
                "AxisSq": BufferBinding("AxisSq", 1),
                "VO": BufferBinding("VO", 0),
                "S_homeo": BufferBinding("S_homeo", 0),
                "WR": BufferBinding("WR", 0),
                "H": BufferBinding("H", 0),
            },
            output_bindings={
                "VO_out": BufferBinding("VO", 1),
                "InvAxis": BufferBinding("InvAxis", 1),
                "StepMult": BufferBinding("StepMult", 1),
            },
            dim_bindings={"L": l_dim, "ONE": 1, "HL": 16},
            stage=1,
        ),
        MegaNode(
            node_id="n_post_apply",
            op_name=apply_op,
            bean_source=apply_src,
            grid_dims=("auto", "auto", "auto"),
            input_bindings=apply_in,
            output_bindings={"P_out": BufferBinding("P", 1)},
            dim_bindings={"R": "R", "C": "C", "ONE": 1, "HL": 16},
            stage=2,
        ),
    ]
    edges = [
        MegaEdge("e_sq_nm", "n_post_sq", "n_post_normuon", "tile_dep", "AxisSq", 1),
        MegaEdge("e_nm_apply", "n_post_normuon", "n_post_apply", "tile_dep", "StepMult", 1),
    ]
    pt_loops = [
        MegaParamTableLoop(
            loop_id="pt_post_bucket",
            num_params_dim="K",
            lengths_buffer="param_lengths",
            body_node_ids=("n_post_sq", "n_post_normuon", "n_post_apply"),
            length_dim_name="Entry",
            param_var="p_idx",
            table_buffers=tuple(table_bufs),
            require_disjoint_entries=True,
        )
    ]
    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=nodes,
        edges=edges,
        dim_args=("K", "R", "C"),
        param_table_loops=pt_loops,
        metadata={"architecture": "mega_splitmuon_post", "pdt": pdt, "nsdt": nsdt,
                  "axis_mode": axis_mode, "use_v": use_v},
    )
    graph.validate()
    return graph


_SM_MEGA_CACHE: Dict[Tuple[Any, ...], Tuple[Any, Any, Any, int]] = {}


def _compile_cached_sm_mega(
    cache_key: Tuple[Any, ...],
    graph_fn,
    sample_dims: Dict[str, int],
    *,
    block_threads: int = 128,
    num_ctas: Optional[int] = None,
) -> Tuple[Any, Any, Any, int]:
    hw = get_hardware_summary()
    full_key = (hw.arch, *cache_key)
    if full_key in _SM_MEGA_CACHE:
        return _SM_MEGA_CACHE[full_key]

    ensure_bean_on_path()
    from bean_mega_emit import emit_mega_cuda
    from bean_sched import MegaEnvelope

    sm_count = max(1, int(hw.sm_count or 64))
    eff_ctas = int(num_ctas or (sm_count * 2))

    g = graph_fn()
    env = MegaEnvelope.for_arch(
        hw.arch, block_threads=block_threads, max_regs=64, max_smem_bytes=49152, zero_spill=True
    )
    em = emit_mega_cuda(
        g, sample_dims, envelope=env, scheduling_mode="static", num_ctas=eff_ctas, allow_fallback=False
    )

    cache = get_default_cache()
    bver = get_bean_version()
    h = hashlib.sha256(f"{bver}:{hw.arch}:{em.cu_sha256}".encode("utf-8")).hexdigest()[:16]
    so_dir = cache.root / "mega" / bver / hw.arch
    so_dir.mkdir(parents=True, exist_ok=True)
    so_p = so_dir / f"{g.name}_{h}.so"
    if not so_p.exists():
        cu_p = so_dir / f"{g.name}_{h}.cu"
        cu_p.write_text(em.cu_source, encoding="utf-8")
        r = subprocess.run(
            [
                hw.nvcc_path, "-std=c++17", "-O3", "--use_fast_math",
                f"-arch={hw.arch}", "-shared", "-Xcompiler", "-fPIC",
                str(cu_p), "-o", str(so_p),
            ],
            capture_output=True, text=True, timeout=90,
        )
        if r.returncode != 0:
            raise RuntimeError(f"nvcc failed compiling {g.name}:\n{r.stderr[-600:]}")

    lib = ct.CDLL(str(so_p))
    launch = getattr(lib, em.launcher_name)
    launch.argtypes = (
        [ct.c_void_p] * len(em.abi_buffer_order)
        + [ct.c_int] * len(em.abi_dim_order)
        + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    )
    launch.restype = ct.c_int
    out = (lib, launch, em, eff_ctas)
    _SM_MEGA_CACHE[full_key] = out
    return out


def compile_splitmuon_pre_megakernel(
    *, pdt: str = "bf16", mdt: str = "bf16", nsdt: str = "bf16", use_v: bool = True
) -> Tuple[Any, Any, Any, int]:
    return _compile_cached_sm_mega(
        ("pre", pdt, mdt, nsdt, bool(use_v)),
        lambda: build_splitmuon_pre_megagraph(pdt=pdt, mdt=mdt, nsdt=nsdt, use_v=use_v),
        {"K": 4, "R": 2048, "C": 2048},
    )


def compile_splitmuon_post_megakernel(
    *, pdt: str = "bf16", nsdt: str = "bf16", axis_mode: str = "row", use_v: bool = True
) -> Tuple[Any, Any, Any, int]:
    return _compile_cached_sm_mega(
        ("post", pdt, nsdt, axis_mode, bool(use_v)),
        lambda: build_splitmuon_post_megagraph(pdt=pdt, nsdt=nsdt, axis_mode=axis_mode, use_v=use_v),
        {"K": 4, "R": 2048 if axis_mode == "row" else 1024, "C": 1024 if axis_mode == "row" else 2048},
    )


# =============================================================================
# Drop-in Fused SplitMuon Base + MegaSplitMuonD + MegaSplitMuonP Optimizers
# =============================================================================

def _vpow_1d(x: torch.Tensor, power: float) -> torch.Tensor:
    if power == 0.25:
        return x.sqrt().sqrt_()
    if power == 0.5:
        return x.sqrt()
    return x.pow(power)


class _MegaSplitMuonBase(Optimizer):
    """Fused pure-Bean megakernel SplitMuon optimizer base (shared by MegaSplitMuonD & MegaSplitMuonP)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        beta1: float = 0.90,
        beta2: float = 0.95,
        nesterov_alpha: Optional[float] = 0.20,
        adam_betas: Tuple[float, float] = (0.9, 0.99),
        whiten_pre: float = 0.25,
        whiten_post: float = 0.25,
        s_floor: float = 0.10,
        factored_v: bool = True,
        rownorm: bool = True,
        beta2_row: float = 0.90,
        homeostat_k: float = 1.5,
        homeostat_cap: float = 0.35,
        homeostat_beta: float = 0.95,
        step: str = "rms",
        mup_pow: float = 0.50,
        wr_floor: float = WR_FLOOR,
        polar_express: bool = True,
        ns_steps: int = 5,
        ns_batch: int = 4,
        ns_dtype: Optional[torch.dtype] = None,
        state_dtype: Optional[torch.dtype] = None,
    ) -> None:
        if step not in ("mup", "rms", "trust"):
            raise ValueError(f"step must be 'mup', 'rms', or 'trust', got {step!r}")
        defaults = dict(
            lr=lr,
            lr_adam=lr_adam,
            wd=wd,
            wr_floor=wr_floor,
            use_splitmuon=True,
        )
        super().__init__(params, defaults)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.nesterov_alpha = float((1.0 - beta1) if nesterov_alpha is None else nesterov_alpha)
        self.adam_betas = (float(adam_betas[0]), float(adam_betas[1]))
        self.whiten_pre = float(whiten_pre)
        self.whiten_post = float(whiten_post)
        self.s_floor = float(s_floor)
        self.s_floor_1d = math.sqrt(s_floor) if s_floor > 0.0 else 0.0
        self.factored_v = bool(factored_v)
        self.rownorm = bool(rownorm)
        self.beta2_row = float(beta2_row)
        self.homeostat_k = float(homeostat_k)
        self.homeostat_cap = float(homeostat_cap)
        self.homeostat_beta = float(homeostat_beta)
        self.step_mode = step
        self.mup_pow = float(mup_pow)
        self.ns_coeffs = POLAR_EXPRESS_5 if polar_express else None
        self.ns_steps = int(ns_steps)
        self.ns_batch = int(ns_batch)
        self.ns_dtype = ns_dtype
        self.state_dtype = state_dtype

        # Reusable device scratch & pointer-table caches keyed by (device, ...)
        self._adam_pt_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._bucket_ws_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._shared_dev_bufs: Dict[torch.device, Dict[str, torch.Tensor]] = {}

    def _needs_v(self) -> bool:
        return (self.whiten_pre != 0.0) or (self.whiten_post != 0.0)

    def _get_shared_bufs(self, dev: torch.device) -> Dict[str, torch.Tensor]:
        bufs = self._shared_dev_bufs.get(dev)
        if bufs is None:
            bufs = {
                "h_pre": torch.zeros(16, device=dev, dtype=torch.float32),
                "h_pre_pin": torch.zeros(16, dtype=torch.float32, pin_memory=True),
                "h_post": torch.zeros(16, device=dev, dtype=torch.float32),
                "h_post_pin": torch.zeros(16, dtype=torch.float32, pin_memory=True),
                "h_adam": torch.zeros(8, device=dev, dtype=torch.float32),
                "h_adam_pin": torch.zeros(8, dtype=torch.float32, pin_memory=True),
                "u_one": torch.ones(1, device=dev, dtype=torch.float32),
                "counters": torch.zeros(2048, device=dev, dtype=torch.int32),
                "cursors": torch.zeros(4096, device=dev, dtype=torch.int32),
            }
            self._shared_dev_bufs[dev] = bufs
        return bufs

    def _init_state(self, p: torch.Tensor, use_splitmuon: bool) -> None:
        st = self.state[p]
        dt = self.state_dtype or p.dtype
        st["t"] = 0
        if use_splitmuon and p.dim() >= 2:
            st["m"] = torch.zeros_like(p, dtype=dt)
            r = p.shape[0]
            c = p.numel() // r
            if self._needs_v():
                if self.factored_v:
                    st["vr"] = torch.zeros(r, dtype=torch.float32, device=p.device)
                    st["vc"] = torch.zeros(c, dtype=torch.float32, device=p.device)
                else:
                    st["v"] = torch.zeros_like(p, dtype=dt)
            if self.rownorm:
                st["vo"] = torch.zeros(max(r, c), dtype=torch.float32, device=p.device)
            if self.homeostat_k > 0.0:
                st["C"] = torch.zeros((), dtype=torch.float32, device=p.device)
        else:
            # FP32 master moments for AdamW group (matches MegaClipAdamW P2-12 + exact reference!)
            st["m"] = torch.zeros_like(p, dtype=torch.float32)
            st["v"] = torch.zeros_like(p, dtype=torch.float32)

    # ---- Fused P2-12 AdamW Group Step ----------------------------------
    def _step_adamw_fused(
        self, adam_ps: List[torch.Tensor], a_lr: float, wd: float
    ) -> None:
        ab1, ab2 = self.adam_betas
        # Reference SplitMuon applies WD ONLY to AdamW params with dim >= 2 (embeddings, lm_head),
        # and wd=0.0 to 1-D params (norms, biases). Split cleanly into <=2 P2-12 launches!
        subgroups = [
            ([p for p in adam_ps if p.dim() >= 2], wd if wd > 0.0 else 0.0),
            ([p for p in adam_ps if p.dim() < 2], 0.0),
        ]
        for sub_ps, sub_wd in subgroups:
            if not sub_ps:
                continue
            # Bucket by (device, dtype, step_t)
            by_key: Dict[Tuple[torch.device, torch.dtype, int], List[torch.Tensor]] = defaultdict(list)
            for p in sub_ps:
                by_key[(p.device, p.dtype, int(self.state[p]["t"]))].append(p)
            for (dev, dt, t_step), ps in by_key.items():
                bdt = _torch_to_bean_dt(dt)
                can_mega = (
                    dev.type == "cuda"
                    and bdt is not None
                    and all(p.is_contiguous() for p in ps)
                )
                if not can_mega:
                    if sub_wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - a_lr * sub_wd)
                    for p in ps:
                        st = self.state[p]
                        g = p.grad.float()
                        m = st["m"]
                        v = st["v"]
                        m.mul_(ab1).add_(g, alpha=1.0 - ab1)
                        v.mul_(ab2).addcmul_(g, g, value=1.0 - ab2)
                        bc1 = 1.0 - ab1 ** t_step
                        bc2 = 1.0 - ab2 ** t_step
                        denom = (v / bc2).sqrt().add_(EPS)
                        p.add_((m / denom).to(p.dtype), alpha=-(a_lr / bc1))
                    continue

                # Ensure contiguous grads & FP32 master moments
                for p in ps:
                    if not p.grad.is_contiguous():
                        p.grad = p.grad.contiguous()

                pkey = (dev, bdt, tuple(id(p) for p in ps))
                entry = self._adam_pt_cache.get(pkey)
                if entry is None:
                    lens = [int(p.numel()) for p in ps]
                    _lib, launch, em, num_ctas = compile_optimizer_megakernel(
                        dtype=bdt,
                        sample_num_params=len(ps),
                        sample_N=max(lens, default=256),
                        include_norm_stage=False,
                    )
                    entry = {
                        "launch": launch,
                        "em": em,
                        "num_ctas": num_ctas,
                        "n_params": len(ps),
                        "p_ptrs": torch.tensor([p.data_ptr() for p in ps], device=dev, dtype=torch.int64),
                        "g_ptrs": torch.tensor([p.grad.data_ptr() for p in ps], device=dev, dtype=torch.int64),
                        "g_ptrs_host": [p.grad.data_ptr() for p in ps],
                        "m_ptrs": torch.tensor([self.state[p]["m"].data_ptr() for p in ps], device=dev, dtype=torch.int64),
                        "v_ptrs": torch.tensor([self.state[p]["v"].data_ptr() for p in ps], device=dev, dtype=torch.int64),
                        "lens": torch.tensor(lens, device=dev, dtype=torch.int32),
                    }
                    self._adam_pt_cache[pkey] = entry
                else:
                    cur_g = [p.grad.data_ptr() for p in ps]
                    if cur_g != entry["g_ptrs_host"]:
                        entry["g_ptrs_host"] = cur_g
                        entry["g_ptrs"].copy_(torch.tensor(cur_g, dtype=torch.int64), non_blocking=True)

                bufs = self._get_shared_bufs(dev)
                hp = bufs["h_adam_pin"]
                hp[0] = a_lr
                hp[1] = ab1
                hp[2] = ab2
                hp[3] = EPS
                hp[4] = sub_wd
                hp[5] = 1.0 / (1.0 - ab1 ** t_step)
                hp[6] = 1.0 / (1.0 - ab2 ** t_step)
                hp[7] = 1.0
                bufs["h_adam"].copy_(hp, non_blocking=True)

                em = entry["em"]
                bptrs = {
                    "P": entry["p_ptrs"].data_ptr(),
                    "G": entry["g_ptrs"].data_ptr(),
                    "M": entry["m_ptrs"].data_ptr(),
                    "V": entry["v_ptrs"].data_ptr(),
                    "H_in": bufs["h_adam"].data_ptr(),
                    "param_lengths": entry["lens"].data_ptr(),
                }
                dims_map = {"NUM_PARAMS": entry["n_params"]}
                args = (
                    [bptrs[b] for b in em.abi_buffer_order]
                    + [dims_map[d] for d in em.abi_dim_order]
                    + [
                        bufs["counters"].data_ptr(),
                        bufs["cursors"].data_ptr(),
                        0,
                        0,
                        entry["num_ctas"],
                        torch.cuda.current_stream().cuda_stream,
                    ]
                )
                rc = entry["launch"](*args)
                if rc != 0:
                    raise RuntimeError(f"SplitMuon P2-12 AdamW kernel failed with code {rc}")

    # ---- Bucket Scratch & Pointer-Table Cache --------------------------
    def _get_bucket_ws(
        self,
        bps: List[torch.Tensor],
        r: int,
        c: int,
        pdt: str,
        mdt: str,
        nsdt: str,
        use_v: bool,
    ) -> Dict[str, Any]:
        dev = bps[0].device
        k = len(bps)
        l_dim = max(r, c)
        axis_mode = "row" if r >= c else "col"
        key = (dev, r, c, k, pdt, mdt, nsdt, use_v, tuple(id(p) for p in bps))
        ws = self._bucket_ws_cache.get(key)
        if ws is None:
            ns_torch_dt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[nsdt]
            # Scratch arrays (reused across every optimizer step — zero per-step malloc!)
            d_tmp = torch.empty((k, r, c), device=dev, dtype=torch.float32)
            x_ns = d_tmp if nsdt == "f32" else torch.empty((k, r, c), device=dev, dtype=ns_torch_dt)
            rd = torch.empty((k, r), device=dev, dtype=torch.float32)
            rm = torch.empty((k, r), device=dev, dtype=torch.float32)
            rg = torch.empty((k, r), device=dev, dtype=torch.float32)
            row_dn2 = torch.empty((k, r), device=dev, dtype=torch.float32)
            s_homeo = torch.ones((k, 1), device=dev, dtype=torch.float32)
            inv_dn = torch.empty((k, 1), device=dev, dtype=torch.float32)
            axis_sq = torch.empty((k, l_dim), device=dev, dtype=torch.float32)
            inv_axis = torch.empty((k, l_dim), device=dev, dtype=torch.float32)
            step_mult = torch.empty((k, 1), device=dev, dtype=torch.float32)
            wr_buf = torch.ones((k, 1), device=dev, dtype=torch.float32)

            # Dummy buffers when optional states (vr/vc/vo/C) are disabled
            dummy_vr = torch.zeros((k, r), device=dev, dtype=torch.float32) if not use_v else None
            dummy_vo = torch.zeros((k, l_dim), device=dev, dtype=torch.float32) if not self.rownorm else None
            dummy_c = torch.zeros((k, 1), device=dev, dtype=torch.float32) if self.homeostat_k <= 0.0 else None

            inv_sr_pre = torch.empty((k, r), device=dev, dtype=torch.float32) if use_v else None
            inv_sr_post = torch.empty((k, r), device=dev, dtype=torch.float32) if use_v else None
            inv_sc_pre = torch.empty((k, c), device=dev, dtype=torch.float32) if use_v else None
            inv_sc_post = torch.empty((k, c), device=dev, dtype=torch.float32) if use_v else None

            def _slice_ptrs(t: torch.Tensor) -> torch.Tensor:
                base = t.data_ptr()
                stride_b = t.stride(0) * t.element_size()
                return torch.tensor([base + j * stride_b for j in range(k)], device=dev, dtype=torch.int64)

            p_ptrs = torch.tensor([p.data_ptr() for p in bps], device=dev, dtype=torch.int64)
            g_ptrs_host = [p.grad.data_ptr() for p in bps]
            g_ptrs = torch.tensor(g_ptrs_host, device=dev, dtype=torch.int64)
            m_ptrs = torch.tensor([self.state[p]["m"].data_ptr() for p in bps], device=dev, dtype=torch.int64)
            vr_ptrs = (
                torch.tensor([self.state[p]["vr"].data_ptr() for p in bps], device=dev, dtype=torch.int64)
                if use_v
                else _slice_ptrs(dummy_vr)
            )
            vc_ptrs = (
                torch.tensor([self.state[p]["vc"].data_ptr() for p in bps], device=dev, dtype=torch.int64)
                if use_v
                else None
            )
            vo_ptrs = (
                torch.tensor([self.state[p]["vo"].data_ptr() for p in bps], device=dev, dtype=torch.int64)
                if self.rownorm
                else _slice_ptrs(dummy_vo)
            )
            c_ptrs = (
                torch.tensor([self.state[p]["C"].data_ptr() for p in bps], device=dev, dtype=torch.int64)
                if self.homeostat_k > 0.0
                else _slice_ptrs(dummy_c)
            )

            _l1, pre_launch, pre_em, pre_ctas = compile_splitmuon_pre_megakernel(
                pdt=pdt, mdt=mdt, nsdt=nsdt, use_v=use_v
            )
            _l2, post_launch, post_em, post_ctas = compile_splitmuon_post_megakernel(
                pdt=pdt, nsdt=nsdt, axis_mode=axis_mode, use_v=use_v
            )

            ws = {
                "d_tmp": d_tmp, "x_ns": x_ns, "rd": rd, "rm": rm, "rg": rg,
                "row_dn2": row_dn2, "s_homeo": s_homeo, "inv_dn": inv_dn,
                "axis_sq": axis_sq, "inv_axis": inv_axis, "step_mult": step_mult, "wr_buf": wr_buf,
                "dummy_vr": dummy_vr, "dummy_vo": dummy_vo, "dummy_c": dummy_c,
                "inv_sr_pre": inv_sr_pre, "inv_sr_post": inv_sr_post,
                "inv_sc_pre": inv_sc_pre, "inv_sc_post": inv_sc_post,
                "p_ptrs": p_ptrs, "g_ptrs": g_ptrs, "g_ptrs_host": g_ptrs_host,
                "m_ptrs": m_ptrs, "vr_ptrs": vr_ptrs, "vc_ptrs": vc_ptrs,
                "vo_ptrs": vo_ptrs, "c_ptrs": c_ptrs,
                "d_tmp_ptrs": _slice_ptrs(d_tmp), "x_ns_ptrs": _slice_ptrs(x_ns),
                "rd_ptrs": _slice_ptrs(rd), "rm_ptrs": _slice_ptrs(rm), "rg_ptrs": _slice_ptrs(rg),
                "row_dn2_ptrs": _slice_ptrs(row_dn2), "s_homeo_ptrs": _slice_ptrs(s_homeo),
                "inv_dn_ptrs": _slice_ptrs(inv_dn), "axis_sq_ptrs": _slice_ptrs(axis_sq),
                "inv_axis_ptrs": _slice_ptrs(inv_axis), "step_mult_ptrs": _slice_ptrs(step_mult),
                "wr_ptrs": _slice_ptrs(wr_buf),
                "o_ptrs": torch.empty(k, device=dev, dtype=torch.int64),
                "o_ptrs_pin": torch.empty(k, dtype=torch.int64, pin_memory=True),
                "o_base_cache": -1,
                "inv_sr_pre_ptrs": _slice_ptrs(inv_sr_pre) if use_v else None,
                "inv_sr_post_ptrs": _slice_ptrs(inv_sr_post) if use_v else None,
                "inv_sc_pre_ptrs": _slice_ptrs(inv_sc_pre) if use_v else None,
                "inv_sc_post_ptrs": _slice_ptrs(inv_sc_post) if use_v else None,
                # One record per matrix. R and C are uniform bucket dimensions.
                # Using R as the length also assigns R elements to scalar tables
                # such as StepMult, making adjacent records appear to overlap.
                "entry_counts": torch.ones(k, device=dev, dtype=torch.int32),
                "pre_launch": pre_launch, "pre_em": pre_em, "pre_ctas": pre_ctas,
                "post_launch": post_launch, "post_em": post_em, "post_ctas": post_ctas,
            }
            self._bucket_ws_cache[key] = ws
        else:
            cur_g = [p.grad.data_ptr() for p in bps]
            if cur_g != ws["g_ptrs_host"]:
                ws["g_ptrs_host"] = cur_g
                ws["g_ptrs"].copy_(torch.tensor(cur_g, dtype=torch.int64), non_blocking=True)
        return ws

    # ---- Reference Fallback (CPU / factored_v=False / non-contiguous) ---
    def _scale_vec_1d_ref(self, v_vec: torch.Tensor, power: float) -> Optional[torch.Tensor]:
        if power == 0.0:
            return None
        s = _vpow_1d(v_vec, power)
        if self.s_floor_1d > 0.0:
            s.clamp_min_(self.s_floor_1d * s.square().mean().sqrt())
        return s.add_(EPS)

    def _scale_full_2d_ref(self, vsqrt: torch.Tensor, power: float) -> Optional[torch.Tensor]:
        if power == 0.0:
            return None
        s = vsqrt.clone() if power == 0.5 else (vsqrt.sqrt() if power == 0.25 else vsqrt.pow(2.0 * power))
        if self.s_floor > 0.0:
            s.clamp_min_(self.s_floor * s.square().mean().sqrt())
        return s.add_(EPS)

    def _step_bucket_fallback(
        self,
        bps: List[torch.Tensor],
        r: int,
        c: int,
        lr: float,
        wd: float,
        floor: float,
        wr_of: Dict[int, torch.Tensor],
    ) -> None:
        dev = bps[0].device
        b1, b2, na = self.beta1, self.beta2, self.nesterov_alpha
        needs_v = self._needs_v()
        use_homeo = self.homeostat_k > 0.0
        if wd > 0.0:
            torch._foreach_mul_(bps, 1.0 - lr * wd)
        D = torch.empty(len(bps), r, c, dtype=torch.float32, device=dev)
        s_homeo = torch.ones(len(bps), 1, 1, dtype=torch.float32, device=dev) if use_homeo else None
        cached_post_1d = [None] * len(bps) if (needs_v and self.factored_v) else None
        cached_post_2d = [None] * len(bps) if (needs_v and not self.factored_v) else None

        for j, p in enumerate(bps):
            st = self.state[p]
            t = st["t"]
            g_2d = p.grad.reshape(r, c)
            if use_homeo and t > 1:
                m_prev = st["m"].float().reshape(r, c)
                g_fp32 = g_2d.float()
                cos = (m_prev * g_fp32).sum() / (m_prev.norm() * g_fp32.norm() + EPS)
                st["C"].lerp_(cos, 1.0 - self.homeostat_beta)
                s_homeo[j, 0, 0] = torch.exp((st["C"] * self.homeostat_k).clamp(-self.homeostat_cap, self.homeostat_cap))
            m_buf = st["m"]
            m = m_buf.float()
            m.mul_(b1).add_(p.grad, alpha=1.0 - b1)
            if m_buf.dtype != torch.float32:
                m_buf.copy_(m)
            bc1 = 1.0 - b1 ** t
            Dj = D[j]
            Dj.copy_(m.reshape(r, c)).mul_((1.0 - na) / bc1).add_(g_2d, alpha=na)
            if needs_v:
                bc2 = 1.0 - b2 ** t
                if self.factored_v:
                    g2 = g_2d.float().square()
                    st["vr"].mul_(b2).add_(g2.mean(dim=1), alpha=1.0 - b2)
                    st["vc"].mul_(b2).add_(g2.mean(dim=0), alpha=1.0 - b2)
                    vr = st["vr"] / bc2
                    vc = st["vc"] / bc2
                    sr_pre = self._scale_vec_1d_ref(vr, self.whiten_pre)
                    sc_pre = self._scale_vec_1d_ref(vc, self.whiten_pre)
                    if sr_pre is not None:
                        Dj.div_(sr_pre[:, None]).div_(sc_pre[None, :])
                    if self.whiten_post == self.whiten_pre:
                        cached_post_1d[j] = (sr_pre, sc_pre)
                    elif self.whiten_post != 0.0:
                        cached_post_1d[j] = (
                            self._scale_vec_1d_ref(vr, self.whiten_post),
                            self._scale_vec_1d_ref(vc, self.whiten_post),
                        )
                else:
                    v_buf = st["v"]
                    v = v_buf.float()
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                    if v_buf.dtype != torch.float32:
                        v_buf.copy_(v)
                    vsqrt = (v / bc2).reshape(r, c).sqrt_()
                    s_pre = self._scale_full_2d_ref(vsqrt, self.whiten_pre)
                    if s_pre is not None:
                        Dj.div_(s_pre)
                    if self.whiten_post == self.whiten_pre:
                        cached_post_2d[j] = s_pre
                    elif self.whiten_post != 0.0:
                        cached_post_2d[j] = self._scale_full_2d_ref(vsqrt, self.whiten_post)

        dn = D.norm(dim=(-2, -1), keepdim=True).clamp_min(EPS)
        D.div_(dn)
        Xin = D if self.ns_dtype is None else D.to(self.ns_dtype)
        O = nsfunc(Xin, steps=self.ns_steps, coeffs=self.ns_coeffs).float()

        if cached_post_1d is not None:
            for j in range(len(bps)):
                pair = cached_post_1d[j]
                if pair is not None and pair[0] is not None:
                    O[j].div_(pair[0][:, None]).div_(pair[1][None, :])
        elif cached_post_2d is not None:
            for j in range(len(bps)):
                s_post = cached_post_2d[j]
                if s_post is not None:
                    O[j].div_(s_post)

        if self.rownorm:
            axis = -1 if r >= c else -2
            for j, p in enumerate(bps):
                st = self.state[p]
                O_u = O[j] / O[j].norm().clamp_min(EPS)
                st["vo"].lerp_(O_u.square().mean(dim=axis), 1.0 - self.beta2_row)
                bc_r = 1.0 - self.beta2_row ** st["t"]
                inv = (st["vo"] / bc_r).add(1e-10).rsqrt()
                O[j].mul_(inv[:, None] if r >= c else inv[None, :])

        pn = O.norm(dim=(-2, -1), keepdim=True).clamp_min(EPS)
        if self.step_mode == "mup":
            scale = -lr * math.sqrt(min(r, c)) * ((r / c) ** self.mup_pow)
            step_mult = (scale * s_homeo / pn) if s_homeo is not None else (scale / pn)
            O.mul_(step_mult)
        elif self.step_mode == "rms":
            scale = -lr * 0.2 * math.sqrt(r * c) * ((r / c) ** self.mup_pow)
            step_mult = (scale * s_homeo / pn) if s_homeo is not None else (scale / pn)
            O.mul_(step_mult)
        else:
            wr = torch.stack([wr_of[id(p)] for p in bps]).view(-1, 1, 1)
            wr = wr.float().clamp_min(floor * math.sqrt(r * c))
            step_mult = (wr * (-lr) * s_homeo / pn) if s_homeo is not None else (wr * (-lr) / pn)
            O.mul_(step_mult)

        for j, p in enumerate(bps):
            p.add_(O[j].reshape(p.shape).to(p.dtype))

    # ---- Main Fused Step -----------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        b1 = self.beta1
        b2 = self.beta2
        na = self.nesterov_alpha
        needs_v = self._needs_v()
        use_homeo = self.homeostat_k > 0.0

        for group in self.param_groups:
            lr = float(group["lr"])
            lr_adam = float(group.get("lr_adam", lr))
            wd = float(group["wd"])
            floor = float(group["wr_floor"])
            use_splitmuon_group = group.get("use_splitmuon", True)

            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                continue

            splitmuon_ps, adam_ps = [], []
            for p in ps:
                if p.grad.is_sparse:
                    raise RuntimeError(f"{self.__class__.__name__} does not support sparse gradients.")
                is_splitmuon = use_splitmuon_group and (p.dim() >= 2)
                if "t" not in self.state[p]:
                    self._init_state(p, use_splitmuon=is_splitmuon)
                self.state[p]["t"] += 1
                (splitmuon_ps if is_splitmuon else adam_ps).append(p)

            # ---- Stage 1: Fused P2-12 AdamW for 1-D / embed / lm_head --
            if adam_ps:
                a_lr = lr if not use_splitmuon_group else lr_adam
                self._step_adamw_fused(adam_ps, a_lr, wd)

            if not splitmuon_ps:
                continue

            # ---- Stage 2-4: Fused SplitMuon Megakernel Buckets ---------
            wr_of: Dict[int, torch.Tensor] = {}
            if self.step_mode == "trust":
                wrs = torch._foreach_norm(splitmuon_ps)
                wr_of = {id(p): w for p, w in zip(splitmuon_ps, wrs)}

            # Group by (device, dtype, r, c, step_t) so all bucket params share exact ABI & bias corrections
            groups: Dict[Tuple[Any, ...], List[torch.Tensor]] = defaultdict(list)
            for p in splitmuon_ps:
                r = int(p.shape[0])
                c = int(p.numel() // r)
                groups[(p.device, p.dtype, r, c, int(self.state[p]["t"]))].append(p)

            k_max = self.ns_batch
            buckets = [
                (gkey, bp[s : s + k_max])
                for gkey, bp in groups.items()
                for s in range(0, len(bp), k_max)
            ]

            for (dev, p_torch_dt, r, c, t_step), bps in buckets:
                pdt = _torch_to_bean_dt(p_torch_dt)
                m_torch_dt = self.state[bps[0]]["m"].dtype
                mdt = _torch_to_bean_dt(m_torch_dt)
                ns_torch_dt = self.ns_dtype if self.ns_dtype is not None else torch.float32
                nsdt = _torch_to_bean_dt(ns_torch_dt)

                can_mega = (
                    dev.type == "cuda"
                    and self.factored_v
                    and pdt is not None
                    and mdt is not None
                    and nsdt is not None
                    and all(p.is_contiguous() for p in bps)
                )
                if not can_mega:
                    self._step_bucket_fallback(bps, r, c, lr, wd, floor, wr_of)
                    continue

                for p in bps:
                    if not p.grad.is_contiguous():
                        p.grad = p.grad.contiguous()

                use_v = needs_v
                ws = self._get_bucket_ws(bps, r, c, pdt, mdt, nsdt, use_v)
                bufs = self._get_shared_bufs(dev)
                stream_ptr = torch.cuda.current_stream().cuda_stream
                k = len(bps)

                # ---- Stage 2: 1-Launch Pre-NS Bean Megakernel ----------
                bc1 = 1.0 - (b1 ** t_step)
                bc2 = 1.0 - (b2 ** t_step)
                hp = bufs["h_pre_pin"]
                hp[0] = b1
                hp[1] = b2
                hp[2] = na
                hp[3] = (1.0 - na) / bc1
                hp[4] = 1.0 / bc2
                hp[5] = self.whiten_pre
                hp[6] = self.whiten_post
                hp[7] = self.s_floor_1d
                hp[8] = self.homeostat_k
                hp[9] = self.homeostat_cap
                hp[10] = self.homeostat_beta
                hp[11] = 1.0 if (use_homeo and t_step > 1) else 0.0
                hp[12] = 1.0 if use_v else 0.0
                hp[13] = EPS
                bufs["h_pre"].copy_(hp, non_blocking=True)

                pre_em = ws["pre_em"]
                pre_ptrs: Dict[str, int] = {
                    "G": ws["g_ptrs"].data_ptr(),
                    "M": ws["m_ptrs"].data_ptr(),
                    "D_tmp": ws["d_tmp_ptrs"].data_ptr(),
                    "X_ns": ws["x_ns_ptrs"].data_ptr(),
                    "VR": ws["vr_ptrs"].data_ptr(),
                    "RD": ws["rd_ptrs"].data_ptr(),
                    "RM": ws["rm_ptrs"].data_ptr(),
                    "RG": ws["rg_ptrs"].data_ptr(),
                    "RowDN2": ws["row_dn2_ptrs"].data_ptr(),
                    "C_st": ws["c_ptrs"].data_ptr(),
                    "S_homeo": ws["s_homeo_ptrs"].data_ptr(),
                    "InvDN": ws["inv_dn_ptrs"].data_ptr(),
                    "H": bufs["h_pre"].data_ptr(),
                    "param_lengths": ws["entry_counts"].data_ptr(),
                }
                if use_v:
                    pre_ptrs.update({
                        "VC": ws["vc_ptrs"].data_ptr(),
                        "INV_SR_pre": ws["inv_sr_pre_ptrs"].data_ptr(),
                        "INV_SR_post": ws["inv_sr_post_ptrs"].data_ptr(),
                        "INV_SC_pre": ws["inv_sc_pre_ptrs"].data_ptr(),
                        "INV_SC_post": ws["inv_sc_post_ptrs"].data_ptr(),
                        "U": bufs["u_one"].data_ptr(),
                    })
                pre_dims = {"K": k, "R": r, "C": c}
                pre_args = (
                    [pre_ptrs[b] for b in pre_em.abi_buffer_order]
                    + [pre_dims[d] for d in pre_em.abi_dim_order]
                    + [
                        bufs["counters"].data_ptr(),
                        bufs["cursors"].data_ptr(),
                        0,
                        0,
                        ws["pre_ctas"],
                        stream_ptr,
                    ]
                )
                rc = ws["pre_launch"](*pre_args)
                if rc != 0:
                    raise RuntimeError(f"SplitMuon Pre-NS megakernel failed with code {rc}")

                # ---- Stage 3: Batched Polar Express NS (Tensor Cores) --
                O = nsfunc(ws["x_ns"], steps=self.ns_steps, coeffs=self.ns_coeffs)
                if not O.is_contiguous():
                    O = O.contiguous()

                # Update O pointer table (only if O storage base changed; pinned H2D)
                o_base = O.data_ptr()
                if o_base != ws["o_base_cache"]:
                    ws["o_base_cache"] = o_base
                    stride_b = O.stride(0) * O.element_size()
                    opin = ws["o_ptrs_pin"]
                    for j in range(k):
                        opin[j] = o_base + j * stride_b
                    ws["o_ptrs"].copy_(opin, non_blocking=True)

                # ---- Stage 4: 1-Launch Post-NS Bean Megakernel ---------
                if self.step_mode == "trust":
                    ws["wr_buf"].copy_(
                        torch.stack([wr_of[id(p)] for p in bps]).view(k, 1).float(),
                        non_blocking=True,
                    )
                    base_scale = -lr
                elif self.step_mode == "mup":
                    base_scale = -lr * math.sqrt(min(r, c)) * ((r / c) ** self.mup_pow)
                else:  # "rms"
                    base_scale = -lr * 0.2 * math.sqrt(r * c) * ((r / c) ** self.mup_pow)

                bc_r = 1.0 - (self.beta2_row ** t_step)
                other_dim = float(c if r >= c else r)
                hpo = bufs["h_post_pin"]
                hpo[0] = lr
                hpo[1] = 1.0 - lr * wd
                hpo[2] = self.beta2_row
                hpo[3] = 1.0 / bc_r
                hpo[4] = 1.0 if self.rownorm else 0.0
                hpo[5] = base_scale
                hpo[6] = 1.0 if self.step_mode == "trust" else 0.0
                hpo[7] = floor * math.sqrt(r * c)
                hpo[8] = EPS
                hpo[9] = other_dim
                bufs["h_post"].copy_(hpo, non_blocking=True)

                post_em = ws["post_em"]
                post_ptrs: Dict[str, int] = {
                    "P": ws["p_ptrs"].data_ptr(),
                    "O": ws["o_ptrs"].data_ptr(),
                    "AxisSq": ws["axis_sq_ptrs"].data_ptr(),
                    "VO": ws["vo_ptrs"].data_ptr(),
                    "InvAxis": ws["inv_axis_ptrs"].data_ptr(),
                    "S_homeo": ws["s_homeo_ptrs"].data_ptr(),
                    "WR": ws["wr_ptrs"].data_ptr(),
                    "StepMult": ws["step_mult_ptrs"].data_ptr(),
                    "H": bufs["h_post"].data_ptr(),
                    "param_lengths": ws["entry_counts"].data_ptr(),
                }
                if use_v:
                    post_ptrs["INV_SR"] = ws["inv_sr_post_ptrs"].data_ptr()
                    post_ptrs["INV_SC"] = ws["inv_sc_post_ptrs"].data_ptr()

                post_dims = {"K": k, "R": r, "C": c}
                post_args = (
                    [post_ptrs[b] for b in post_em.abi_buffer_order]
                    + [post_dims[d] for d in post_em.abi_dim_order]
                    + [
                        bufs["counters"].data_ptr(),
                        bufs["cursors"].data_ptr(),
                        0,
                        0,
                        ws["post_ctas"],
                        stream_ptr,
                    ]
                )
                rc = ws["post_launch"](*post_args)
                if rc != 0:
                    raise RuntimeError(f"SplitMuon Post-NS megakernel failed with code {rc}")

        return loss


class MegaSplitMuonD(_MegaSplitMuonBase):
    """Fused CuBeans Megakernel `SplitMuon-D` (aspect-ratio RMS step + Proportional Drift Homeostat)."""

    DEFAULT = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.25, whiten_post=0.25, s_floor=0.10, factored_v=True,
        rownorm=True, beta2_row=0.90,
        homeostat_k=1.5, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    NO_HOMEOSTAT = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.25, whiten_post=0.25, s_floor=0.10, factored_v=True,
        rownorm=True, beta2_row=0.90,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    NORMUON_V2 = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.0, whiten_post=0.0, s_floor=0.0, factored_v=True,
        rownorm=True, beta2_row=0.90,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    NORMUON_V2_HOMEOSTAT = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.0, whiten_post=0.0, s_floor=0.0, factored_v=True,
        rownorm=True, beta2_row=0.90,
        homeostat_k=1.5, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    NORMUON_STD = dict(
        beta1=0.95, beta2=0.95, nesterov_alpha=0.05,
        whiten_pre=0.0, whiten_post=0.0, s_floor=0.0, factored_v=True,
        rownorm=True, beta2_row=0.95,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.0, polar_express=True,
    )

    def __init__(self, params, lr: float = 0.02, step: str = "rms", **kwargs) -> None:
        if step not in ("rms", "trust"):
            raise ValueError(f"MegaSplitMuonD step must be 'rms' or 'trust', got {step!r}")
        super().__init__(params, lr=lr, step=step, **kwargs)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        lr: float = 0.02,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        exclude_name_substrings: Iterable[str] = ("embed", "wte", "wpe", "lm_head", "head"),
        **kwargs,
    ) -> "MegaSplitMuonD":
        return _from_model_common(cls, model, lr=lr, lr_adam=lr_adam, wd=wd,
                                  exclude_name_substrings=exclude_name_substrings, **kwargs)


class MegaSplitMuonP(_MegaSplitMuonBase):
    """Fused CuBeans Megakernel `SplitMuon-P` (intrinsic spectral µP step + Proportional Drift Homeostat)."""

    DEFAULT = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.25, whiten_post=0.25, s_floor=0.10, factored_v=True,
        rownorm=True, beta2_row=0.90,
        homeostat_k=1.5, homeostat_cap=0.35, homeostat_beta=0.95,
        step="mup", mup_pow=0.50, polar_express=True,
    )
    NO_HOMEOSTAT = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.25, whiten_post=0.25, s_floor=0.10, factored_v=True,
        rownorm=True, beta2_row=0.90,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="mup", mup_pow=0.50, polar_express=True,
    )
    NORMUON_MUP = dict(
        beta1=0.95, beta2=0.95, nesterov_alpha=0.05,
        whiten_pre=0.0, whiten_post=0.0, s_floor=0.0, factored_v=True,
        rownorm=True, beta2_row=0.95,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="mup", mup_pow=0.50, polar_express=True,
    )

    def __init__(self, params, lr: float = 0.04, step: str = "mup", **kwargs) -> None:
        if step not in ("mup", "rms", "trust"):
            raise ValueError(f"MegaSplitMuonP step must be 'mup', 'rms', or 'trust', got {step!r}")
        super().__init__(params, lr=lr, step=step, **kwargs)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        lr: float = 0.04,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        exclude_name_substrings: Iterable[str] = ("embed", "wte", "wpe", "lm_head", "head"),
        **kwargs,
    ) -> "MegaSplitMuonP":
        return _from_model_common(cls, model, lr=lr, lr_adam=lr_adam, wd=wd,
                                  exclude_name_substrings=exclude_name_substrings, **kwargs)


class MegaNorMuon(_MegaSplitMuonBase):
    """Fused CuBeans Megakernel `NorMuon` (Neuron-Normalized Muon + fused P2-12 AdamW fallback).

    Uses the ultra-fast zero-whitening (`use_v=False`) pure-Bean Pre-NS & Post-NS megakernels:
      - Pre-NS fuses momentum EMA, decoupled Nesterov lookahead, and `||D||_F` norm into 2 passes
        (1 persistent launch per `(R, C)` bucket, zero `vr`/`vc` allocations or column reductions).
      - Post-NS uses exact algebraic folding (`||O||_F^2 = sum_i S_i` and `pn^2 = sum_i inv_i^2 * S_i`),
        updating `vo` along `max(R, C)` and fusing decoupled weight decay + `p.add_` in 1 launch.
      - AdamW group (embeddings, `lm_head`, 1-D norms/biases) runs in 1 persistent P2-12 launch.
    """

    STD = dict(
        beta1=0.95, nesterov_alpha=0.05,
        beta2_row=0.95, homeostat_k=0.0,
        step="rms", mup_pow=0.0, polar_express=True,
    )
    V2 = dict(
        beta1=0.90, nesterov_alpha=0.20,
        beta2_row=0.90, homeostat_k=0.0,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    MUP = dict(
        beta1=0.95, nesterov_alpha=0.05,
        beta2_row=0.95, homeostat_k=0.0,
        step="mup", mup_pow=0.50, polar_express=True,
    )
    HOMEOSTAT = dict(
        beta1=0.90, nesterov_alpha=0.20,
        beta2_row=0.90, homeostat_k=1.5, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )

    def __init__(
        self,
        params,
        lr: float = 0.02,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        beta1: float = 0.95,
        nesterov_alpha: Optional[float] = 0.05,
        adam_betas: Tuple[float, float] = (0.9, 0.99),
        beta2_row: float = 0.95,
        homeostat_k: float = 0.0,
        homeostat_cap: float = 0.35,
        homeostat_beta: float = 0.95,
        step: str = "rms",
        mup_pow: float = 0.0,
        wr_floor: float = WR_FLOOR,
        polar_express: bool = True,
        ns_steps: int = 5,
        ns_batch: int = 4,
        ns_dtype: Optional[torch.dtype] = None,
        state_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            lr_adam=lr_adam,
            wd=wd,
            beta1=beta1,
            beta2=0.95,
            nesterov_alpha=nesterov_alpha,
            adam_betas=adam_betas,
            whiten_pre=0.0,
            whiten_post=0.0,
            s_floor=0.0,
            factored_v=True,
            rownorm=True,
            beta2_row=beta2_row,
            homeostat_k=homeostat_k,
            homeostat_cap=homeostat_cap,
            homeostat_beta=homeostat_beta,
            step=step,
            mup_pow=mup_pow,
            wr_floor=wr_floor,
            polar_express=polar_express,
            ns_steps=ns_steps,
            ns_batch=ns_batch,
            ns_dtype=ns_dtype,
            state_dtype=state_dtype,
        )

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        lr: float = 0.02,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        exclude_name_substrings: Iterable[str] = ("embed", "wte", "wpe", "lm_head", "head"),
        **kwargs,
    ) -> "MegaNorMuon":
        return _from_model_common(cls, model, lr=lr, lr_adam=lr_adam, wd=wd,
                                  exclude_name_substrings=exclude_name_substrings, **kwargs)


def _from_model_common(
    cls,
    model: torch.nn.Module,
    *,
    lr: float,
    lr_adam: float,
    wd: float,
    exclude_name_substrings: Iterable[str],
    **kwargs,
):
    splitmuon_params, adam_decay, adam_nodecay = [], [], []
    seen = set()
    excl = tuple(s.lower() for s in exclude_name_substrings)
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        is_excluded = any(sub in lname for sub in excl)
        if p.dim() >= 2 and not is_excluded:
            splitmuon_params.append(p)
        elif p.dim() >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    groups = []
    if splitmuon_params:
        groups.append({"params": splitmuon_params, "use_splitmuon": True, "lr": lr, "wd": wd})
    if adam_decay:
        groups.append({"params": adam_decay, "use_splitmuon": False, "lr": lr_adam, "wd": wd})
    if adam_nodecay:
        groups.append({"params": adam_nodecay, "use_splitmuon": False, "lr": lr_adam, "wd": 0.0})
    return cls(groups, lr=lr, lr_adam=lr_adam, wd=wd, **kwargs)


__all__ = [
    "MUON_NS",
    "POLAR_EXPRESS_5",
    "MegaNorMuon",
    "MegaSplitMuonD",
    "MegaSplitMuonP",
    "build_splitmuon_post_megagraph",
    "build_splitmuon_pre_megagraph",
    "compile_splitmuon_post_megakernel",
    "compile_splitmuon_pre_megakernel",
    "nsfunc",
]
