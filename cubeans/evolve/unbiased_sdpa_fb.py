"""100% Pure-Bean Universal Unbiased Exact-Fwd + Rotating-Bwd SDPA `.cbean` DAG Evolver.

Network-agnostic, corpus-free evolution of complete `cbean 1` capsules containing BOTH
`fwd_dag` AND `bwd_dag` where EVERY single stage is a pure-Bean `.gbean v2` GPU kernel:
  - `fwd_dag`: 100% EXACT dense causal softmax (`bf16` OR per-head dynamically scaled `f8e4m3`
    with `1e-12` scale floor — zero token dropping, zero local-window blur!).
  - `bwd_dag`: 100% pure-Bean unbiased stratified rotating `(dQ || dK || dV)` across 3 concurrent
    CUDA streams (`R_dq, R_dkv in {1, 2, 4, 8, 16}` -> `full`, `U50`, `U25`, `U12`, `U06`), with
    fused pure-Bean strided gather-pack kernels (`pack_kv`, `pack_q`) — ZERO PyTorch slicing,
    ZERO `.clone()`, ZERO handwritten CUDA!

Universal 3-regime zero-corpus evaluation (`S = max(R_dq, R_dkv)` rotating phase cycle):
  1. `iso`: isotropic Gaussian `Q, K, V, dO` (high-entropy global attention)
  2. `sharp_needle`: sharp local `q-1` bigram + sink (`kv=0`) + sparse distant needle (kills blurred fwd!)
  3. `high_logit_tiny_grad`: `3x` high-logit softmax saturation + tiny `1e-5` `dO` (tests stability & underflow!)

Tracks empirically validated universal metrics:
  - `speedup_fb`: L2-flushed end-to-end `fwd + bwd` speedup vs FlashAttention-2
  - `pers_bias`: worst-case cycle-averaged relative error across `(O, dQ, dK, dV)` x 3 regimes
  - `mean_log_norm`: worst-case `|log(||mean(Y)|| / ||Y_ref||)|` across `(O, dQ, dK, dV)` x 3 regimes
  - `fwd_err`: worst-case exact forward `O` relative error across 3 regimes
  - `adam_cycle`: worst-case cycle-averaged EMA/Adam cosine error across `(dQ, dK, dV)` x 3 regimes
  - `step_var`: worst-case single-step RMS variance ratio across `(dQ, dK, dV)` x 3 regimes
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from cubeans.evolve.cbean_dag import (
    _encode_v2_cached,
    _get_sched_schema_cached,
    _mutate_stage_schedule_only,
    _seed_sdpa_tc_sched,
    _topo_sort_stages,
)
from cubeans.evolve.global_sdpa_fb import _seed_sdpa_bwd_tc_sched
from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    _TORCH_DTYPE,
    _compile_single_gbean,
    gbean_bytecode_features,
)
from gemm.sparse_evo.stage1_pareto import (
    _bench_l2_flushed_ms,
    _make_l2_flush_buffer,
)

ensure_bean_on_path()
from bean_ast import Param
from bean_cbean import (
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    CBeanCapsule,
    format_cbean,
    parse_cbean_text,
    tile_control_noop,
    tile_control_smem,
)
from bean_mega_ir import MegaBuffer


# ============================================================================
# 1. Pure-Bean Unbiased SDPA Stage & Capsule Builders (`fwd_dag` + `bwd_dag`)
# ============================================================================

_SRC_FWD_BF16 = """bean usdpa_fwd_bf16(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D], scale: f32
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {
  par b in 0..B { par h in 0..H { par q in 0..T {
    let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {
      let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
      mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
    }
    LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
    par d in 0..D { O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }
  } } }
}"""

_SRC_TOK_AMAX3 = """bean usdpa_tok_amax3(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D]
) -> (TMQ: f32[B, H, T], TMK: f32[B, H, T], TMV: f32[B, H, T]) {
  par b in 0..B { par h in 0..H { par t in 0..T {
    let mq = tile_fold d in 0..D using Max { abs(f32(Q[b, h, t, d])) }
    let mk = tile_fold d in 0..D using Max { abs(f32(K[b, h, t, d])) }
    let mv = tile_fold d in 0..D using Max { abs(f32(V[b, h, t, d])) }
    TMQ[b, h, t] := mq
    TMK[b, h, t] := mk
    TMV[b, h, t] := mv
  } } }
}"""

_SRC_HEAD_SCALE3 = """bean usdpa_head_scale3(
    TMQ: f32[B, H, T], TMK: f32[B, H, T], TMV: f32[B, H, T]
) -> (SQ: f32[B, H], SK: f32[B, H], SV: f32[B, H]) {
  par b in 0..B { par h in 0..H {
    let aq = tile_fold t in 0..T using Max { TMQ[b, h, t] }
    let ak = tile_fold t in 0..T using Max { TMK[b, h, t] }
    let av = tile_fold t in 0..T using Max { TMV[b, h, t] }
    SQ[b, h] := max(aq / 448.0, 1e-12)
    SK[b, h] := max(ak / 448.0, 1e-12)
    SV[b, h] := max(av / 448.0, 1e-12)
  } }
}"""

_SRC_HEAD_QUANT3 = """bean usdpa_head_quant3(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D],
    SQ: f32[B, H], SK: f32[B, H], SV: f32[B, H]
) -> (Q8: f8e4m3[B, H, T, D], K8: f8e4m3[B, H, T, D], V8: f8e4m3[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par t in 0..T {
    let iq = 1.0 / SQ[b, h]
    let ik = 1.0 / SK[b, h]
    let iv = 1.0 / SV[b, h]
    par d in 0..D {
      Q8[b, h, t, d] := f8e4m3(clamp(f32(Q[b, h, t, d]) * iq, -448.0, 448.0))
      K8[b, h, t, d] := f8e4m3(clamp(f32(K[b, h, t, d]) * ik, -448.0, 448.0))
      V8[b, h, t, d] := f8e4m3(clamp(f32(V[b, h, t, d]) * iv, -448.0, 448.0))
    }
  } } }
}"""

_SRC_FWD_F8H = """bean usdpa_fwd_f8h(
    Q: f8e4m3[B, H, T, D], K: f8e4m3[B, H, T, D], V: f8e4m3[B, H, T, D],
    SQ: f32[B, H], SK: f32[B, H], SV: f32[B, H], scale: f32
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {
  par b in 0..B { par h in 0..H { par q in 0..T {
    let eff_scale = scale * SQ[b, h] * SK[b, h]
    let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {
      let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * eff_scale
      mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
    }
    LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
    let sv_bh = SV[b, h]
    par d in 0..D { O[b, h, q, d] := bf16(mask(l > 0.0, (o_vec[d] / l) * sv_bh, 0.0)) }
  } } }
}"""

_SRC_BWD_PRE = """bean usdpa_bwd_pre(O: bf16[B, H, T, D], dO: bf16[B, H, T, D]) -> (Delta: f32[B, H, T]) {
  par b in 0..B { par h in 0..H { par q in 0..T {
    Delta[b, h, q] := contract(O[b, h, q, :], dO[b, h, q, :]^T)
  } } }
}"""

_SRC_PACK_KV = """bean usdpa_pack_kv(
    K: bf16[B, H, T, D], V: bf16[B, H, T, D], stride_k: i32, phase_k: i32
) -> (Ks: bf16[B, H, TK, D], Vs: bf16[B, H, TK, D]) {
  par b in 0..B { par h in 0..H { par tk in 0..TK {
    let idx = clamp_idx(tk * stride_k + phase_k, T)
    par d in 0..D {
      Ks[b, h, tk, d] := K[b, h, idx, d]
      Vs[b, h, tk, d] := V[b, h, idx, d]
    }
  } } }
}"""

_SRC_PACK_Q = """bean usdpa_pack_q(
    Q: bf16[B, H, T, D], dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T],
    stride_q: i32, phase_q: i32
) -> (Qs: bf16[B, H, TQ, D], dOs: bf16[B, H, TQ, D], LSEs: f32[B, H, TQ], Dels: f32[B, H, TQ]) {
  par b in 0..B { par h in 0..H { par tq in 0..TQ {
    let idx = clamp_idx(tq * stride_q + phase_q, T)
    LSEs[b, h, tq] := LSE[b, h, idx]
    Dels[b, h, tq] := Delta[b, h, idx]
    par d in 0..D {
      Qs[b, h, tq, d] := Q[b, h, idx, d]
      dOs[b, h, tq, d] := dO[b, h, idx, d]
    }
  } } }
}"""

_SRC_DQ_FULL = """bean usdpa_dq_full(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D],
    dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dQ: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par q in 0..T {
    let dq_vec = tile_fold kv in 0..T using SumVec(D) {
      let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
      let dp = contract(dO[b, h, q, :], V[b, h, kv, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale
      mask(kv <= q, ds * K[b, h, kv, :], absent)
    }
    par d in 0..D { dQ[b, h, q, d] := bf16(dq_vec[d]) }
  } } }
}"""

_SRC_DK_FULL = """bean usdpa_dk_full(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D],
    dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dK: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par kv in 0..T {
    let dk_vec = tile_fold q in 0..T using SumVec(D) {
      let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale
      let dp = contract(V[b, h, kv, :], dO[b, h, q, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale
      mask(q >= kv, ds * Q[b, h, q, :], absent)
    }
    par d in 0..D { dK[b, h, kv, d] := bf16(dk_vec[d]) }
  } } }
}"""

_SRC_DV_FULL = """bean usdpa_dv_full(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], dO: bf16[B, H, T, D],
    LSE: f32[B, H, T], scale: f32
) -> (dV: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par kv in 0..T {
    let dv_vec = tile_fold q in 0..T using SumVec(D) {
      let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale
      let p = exp(s - LSE[b, h, q])
      mask(q >= kv, p * dO[b, h, q, :], absent)
    }
    par d in 0..D { dV[b, h, kv, d] := bf16(dv_vec[d]) }
  } } }
}"""

_SRC_DQ_ROT = """bean usdpa_dq_rot(
    Q: bf16[B, H, T, D], Ks: bf16[B, H, TK, D], Vs: bf16[B, H, TK, D],
    dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T],
    scale: f32, stride_k: i32, phase_k: i32, gain_k: f32
) -> (dQ: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par q in 0..T {
    let dq_vec = tile_fold kr in 0..TK using SumVec(D) {
      let s = contract(Q[b, h, q, :], Ks[b, h, kr, :]^T) * scale
      let dp = contract(dO[b, h, q, :], Vs[b, h, kr, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale * gain_k
      mask(kr * stride_k + phase_k <= q, ds * Ks[b, h, kr, :], absent)
    }
    par d in 0..D { dQ[b, h, q, d] := bf16(dq_vec[d]) }
  } } }
}"""

_SRC_DK_ROT = """bean usdpa_dk_rot(
    Qs: bf16[B, H, TQ, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D],
    dOs: bf16[B, H, TQ, D], LSEs: f32[B, H, TQ], Dels: f32[B, H, TQ],
    scale: f32, stride_q: i32, phase_q: i32, gain_q: f32
) -> (dK: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par kv in 0..T {
    let dk_vec = tile_fold qr in 0..TQ using SumVec(D) {
      let s = contract(K[b, h, kv, :], Qs[b, h, qr, :]^T) * scale
      let dp = contract(V[b, h, kv, :], dOs[b, h, qr, :]^T)
      let p = exp(s - LSEs[b, h, qr])
      let ds = p * (dp - Dels[b, h, qr]) * scale * gain_q
      mask(qr * stride_q + phase_q >= kv, ds * Qs[b, h, qr, :], absent)
    }
    par d in 0..D { dK[b, h, kv, d] := bf16(dk_vec[d]) }
  } } }
}"""

_SRC_DV_ROT = """bean usdpa_dv_rot(
    Qs: bf16[B, H, TQ, D], K: bf16[B, H, T, D], dOs: bf16[B, H, TQ, D],
    LSEs: f32[B, H, TQ], scale: f32, stride_q: i32, phase_q: i32, gain_q: f32
) -> (dV: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par kv in 0..T {
    let dv_vec = tile_fold qr in 0..TQ using SumVec(D) {
      let s = contract(K[b, h, kv, :], Qs[b, h, qr, :]^T) * scale
      let p = exp(s - LSEs[b, h, qr]) * gain_q
      mask(qr * stride_q + phase_q >= kv, p * dOs[b, h, qr, :], absent)
    }
    par d in 0..D { dV[b, h, kv, d] := bf16(dv_vec[d]) }
  } } }
}"""


def _rot_tag(r: int) -> str:
    return {1: "Full", 2: "U50", 4: "U25", 8: "U12", 16: "U06"}.get(int(r), f"U1/{r}")


def make_unbiased_sdpa_fb_cbean(
    *,
    fwd_dt: str = "bf16",  # "bf16" | "f8e4m3"
    r_dq: int = 1,         # 1, 2, 4, 8, 16
    r_dkv: int = 1,        # 1, 2, 4, 8, 16
    sched_seed: Optional[Dict[str, Dict[str, Any]]] = None,
) -> CBeanCapsule:
    """Build a complete 100% pure-Bean `cbean 1` capsule for Unbiased Exact-Fwd + Rotating-Bwd SDPA."""
    fwd_dt = str(fwd_dt)
    r_dq = int(r_dq)
    r_dkv = int(r_dkv)

    io_sig = CapsuleIOSig(
        inputs=(
            Param("Q", "bf16", ["B", "H", "T", "D"], is_output=False),
            Param("K", "bf16", ["B", "H", "T", "D"], is_output=False),
            Param("V", "bf16", ["B", "H", "T", "D"], is_output=False),
            Param("scale", "f32", [], is_output=False),
        ),
        outputs=(
            Param("O", "bf16", ["B", "H", "T", "D"], is_output=True),
            Param("LSE", "f32", ["B", "H", "T"], is_output=True),
        ),
    )

    def _apply_sched(gf, overrides: Optional[Dict[str, Any]]):
        if not overrides:
            return gf
        try:
            sc = _get_sched_schema_cached(gf)
            sd = dict(sc.unpack(list(gf.schedules.get("cuda") or sc.default_vector())))
            for k in sc.knobs:
                if k.field in overrides and overrides[k.field] in k.values:
                    sd[k.key] = overrides[k.field]
            return replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
        except Exception:
            return gf

    # --- Forward DAG ---
    fwd_stages: List[CapsuleStage] = []
    fwd_inters: List[MegaBuffer] = []
    if fwd_dt == "f8e4m3":
        fwd_inters.extend([
            MegaBuffer("TMQ", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),
            MegaBuffer("TMK", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),
            MegaBuffer("TMV", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),
            MegaBuffer("SQ", "f32", ("B", "H"), kind="activation", owner="megakernel"),
            MegaBuffer("SK", "f32", ("B", "H"), kind="activation", owner="megakernel"),
            MegaBuffer("SV", "f32", ("B", "H"), kind="activation", owner="megakernel"),
            MegaBuffer("Q8", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("K8", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("V8", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
        ])
        fwd_stages.append(CapsuleStage(
            "fwd_amax3", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V"},
            {"TMQ": "TMQ", "TMK": "TMK", "TMV": "TMV"},
            gbean_v2=_encode_v2_cached(_SRC_TOK_AMAX3, prefer_fast_tc=False, full_isa=True),
            control=tile_control_noop(),
        ))
        fwd_stages.append(CapsuleStage(
            "fwd_scale3", "gbean_v2",
            {"TMQ": "TMQ", "TMK": "TMK", "TMV": "TMV"},
            {"SQ": "SQ", "SK": "SK", "SV": "SV"},
            gbean_v2=_encode_v2_cached(_SRC_HEAD_SCALE3, prefer_fast_tc=False, full_isa=True),
            control=tile_control_noop(),
        ))
        fwd_stages.append(CapsuleStage(
            "fwd_quant3", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "SQ": "SQ", "SK": "SK", "SV": "SV"},
            {"Q8": "Q8", "K8": "K8", "V8": "V8"},
            gbean_v2=_encode_v2_cached(_SRC_HEAD_QUANT3, prefer_fast_tc=False, full_isa=True),
            control=tile_control_noop(),
        ))
        gf_fwd = _seed_sdpa_tc_sched(_encode_v2_cached(_SRC_FWD_F8H, prefer_fast_tc=True, full_isa=True))
        gf_fwd = _apply_sched(gf_fwd, (sched_seed or {}).get("fwd_mm"))
        fwd_stages.append(CapsuleStage(
            "fwd_mm", "gbean_v2",
            {"Q": "Q8", "K": "K8", "V": "V8", "SQ": "SQ", "SK": "SK", "SV": "SV", "scale": "scale"},
            {"O": "O", "LSE": "LSE"},
            gbean_v2=gf_fwd,
            control=tile_control_smem(32768),
        ))
    else:
        gf_fwd = _seed_sdpa_tc_sched(_encode_v2_cached(_SRC_FWD_BF16, prefer_fast_tc=True, full_isa=True))
        gf_fwd = _apply_sched(gf_fwd, (sched_seed or {}).get("fwd_mm"))
        fwd_stages.append(CapsuleStage(
            "fwd_mm", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "scale": "scale"},
            {"O": "O", "LSE": "LSE"},
            gbean_v2=gf_fwd,
            control=tile_control_smem(32768),
        ))

    fwd_dag = CapsuleDagSpec(
        name="usdpa_fwd",
        stages=tuple(fwd_stages),
        intermediates=tuple(fwd_inters),
    )

    # --- Backward DAG ---
    bwd_stages: List[CapsuleStage] = []
    bwd_inters: List[MegaBuffer] = [
        MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),
    ]
    bwd_derived: Dict[str, Any] = {}

    bwd_stages.append(CapsuleStage(
        "bwd_pre", "gbean_v2",
        {"O": "O", "dO": "dO"},
        {"Delta": "Delta"},
        gbean_v2=_encode_v2_cached(_SRC_BWD_PRE, prefer_fast_tc=False, full_isa=True),
        control=tile_control_noop(),
    ))

    if r_dq > 1:
        bwd_derived["TK"] = {"base": "T", "num": 1, "den": r_dq, "align": 16}
        bwd_inters.extend([
            MegaBuffer("Ks", "bf16", ("B", "H", "TK", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("Vs", "bf16", ("B", "H", "TK", "D"), kind="activation", owner="megakernel"),
        ])
        bwd_stages.append(CapsuleStage(
            "bwd_pack_kv", "gbean_v2",
            {"K": "K", "V": "V", "stride_k": "stride_k", "phase_k": "phase_k"},
            {"Ks": "Ks", "Vs": "Vs"},
            gbean_v2=_encode_v2_cached(_SRC_PACK_KV, prefer_fast_tc=False, full_isa=True),
            control=tile_control_noop(),
        ))
        gf_dq = _seed_sdpa_bwd_tc_sched(_encode_v2_cached(_SRC_DQ_ROT, prefer_fast_tc=True, full_isa=True))
        gf_dq = _apply_sched(gf_dq, (sched_seed or {}).get("bwd_dq"))
        bwd_stages.append(CapsuleStage(
            "bwd_dq", "gbean_v2",
            {
                "Q": "Q", "Ks": "Ks", "Vs": "Vs", "dO": "dO", "LSE": "LSE", "Delta": "Delta",
                "scale": "scale", "stride_k": "stride_k", "phase_k": "phase_k", "gain_k": "gain_k",
            },
            {"dQ": "dQ"},
            gbean_v2=gf_dq,
            control=tile_control_smem(32768),
        ))
    else:
        gf_dq = _seed_sdpa_bwd_tc_sched(_encode_v2_cached(_SRC_DQ_FULL, prefer_fast_tc=True, full_isa=True))
        gf_dq = _apply_sched(gf_dq, (sched_seed or {}).get("bwd_dq"))
        bwd_stages.append(CapsuleStage(
            "bwd_dq", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "dO": "dO", "LSE": "LSE", "Delta": "Delta", "scale": "scale"},
            {"dQ": "dQ"},
            gbean_v2=gf_dq,
            control=tile_control_smem(32768),
        ))

    if r_dkv > 1:
        bwd_derived["TQ"] = {"base": "T", "num": 1, "den": r_dkv, "align": 16}
        bwd_inters.extend([
            MegaBuffer("Qs", "bf16", ("B", "H", "TQ", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("dOs", "bf16", ("B", "H", "TQ", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("LSEs", "f32", ("B", "H", "TQ"), kind="activation", owner="megakernel"),
            MegaBuffer("Dels", "f32", ("B", "H", "TQ"), kind="activation", owner="megakernel"),
        ])
        bwd_stages.append(CapsuleStage(
            "bwd_pack_q", "gbean_v2",
            {"Q": "Q", "dO": "dO", "LSE": "LSE", "Delta": "Delta", "stride_q": "stride_q", "phase_q": "phase_q"},
            {"Qs": "Qs", "dOs": "dOs", "LSEs": "LSEs", "Dels": "Dels"},
            gbean_v2=_encode_v2_cached(_SRC_PACK_Q, prefer_fast_tc=False, full_isa=True),
            control=tile_control_noop(),
        ))
        gf_dk = _seed_sdpa_bwd_tc_sched(_encode_v2_cached(_SRC_DK_ROT, prefer_fast_tc=True, full_isa=True))
        gf_dk = _apply_sched(gf_dk, (sched_seed or {}).get("bwd_dk"))
        bwd_stages.append(CapsuleStage(
            "bwd_dk", "gbean_v2",
            {
                "Qs": "Qs", "K": "K", "V": "V", "dOs": "dOs", "LSEs": "LSEs", "Dels": "Dels",
                "scale": "scale", "stride_q": "stride_q", "phase_q": "phase_q", "gain_q": "gain_q",
            },
            {"dK": "dK"},
            gbean_v2=gf_dk,
            control=tile_control_smem(32768),
        ))
        gf_dv = _seed_sdpa_bwd_tc_sched(_encode_v2_cached(_SRC_DV_ROT, prefer_fast_tc=True, full_isa=True))
        gf_dv = _apply_sched(gf_dv, (sched_seed or {}).get("bwd_dv"))
        bwd_stages.append(CapsuleStage(
            "bwd_dv", "gbean_v2",
            {
                "Qs": "Qs", "K": "K", "dOs": "dOs", "LSEs": "LSEs",
                "scale": "scale", "stride_q": "stride_q", "phase_q": "phase_q", "gain_q": "gain_q",
            },
            {"dV": "dV"},
            gbean_v2=gf_dv,
            control=tile_control_smem(32768),
        ))
    else:
        gf_dk = _seed_sdpa_bwd_tc_sched(_encode_v2_cached(_SRC_DK_FULL, prefer_fast_tc=True, full_isa=True))
        gf_dk = _apply_sched(gf_dk, (sched_seed or {}).get("bwd_dk"))
        bwd_stages.append(CapsuleStage(
            "bwd_dk", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "dO": "dO", "LSE": "LSE", "Delta": "Delta", "scale": "scale"},
            {"dK": "dK"},
            gbean_v2=gf_dk,
            control=tile_control_smem(32768),
        ))
        gf_dv = _seed_sdpa_bwd_tc_sched(_encode_v2_cached(_SRC_DV_FULL, prefer_fast_tc=True, full_isa=True))
        gf_dv = _apply_sched(gf_dv, (sched_seed or {}).get("bwd_dv"))
        bwd_stages.append(CapsuleStage(
            "bwd_dv", "gbean_v2",
            {"Q": "Q", "K": "K", "dO": "dO", "LSE": "LSE", "scale": "scale"},
            {"dV": "dV"},
            gbean_v2=gf_dv,
            control=tile_control_smem(32768),
        ))

    bwd_inputs = [
        Param("Q", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("K", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("V", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("O", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("LSE", "f32", ["B", "H", "T"], is_output=False),
        Param("dO", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("scale", "f32", [], is_output=False),
    ]
    if r_dq > 1:
        bwd_inputs.extend([
            Param("stride_k", "i32", [], is_output=False),
            Param("phase_k", "i32", [], is_output=False),
            Param("gain_k", "f32", [], is_output=False),
        ])
    if r_dkv > 1:
        bwd_inputs.extend([
            Param("stride_q", "i32", [], is_output=False),
            Param("phase_q", "i32", [], is_output=False),
            Param("gain_q", "f32", [], is_output=False),
        ])
    bwd_outputs = (
        Param("dQ", "bf16", ["B", "H", "T", "D"], is_output=True),
        Param("dK", "bf16", ["B", "H", "T", "D"], is_output=True),
        Param("dV", "bf16", ["B", "H", "T", "D"], is_output=True),
    )

    bwd_dag = CapsuleDagSpec(
        name="usdpa_bwd",
        stages=tuple(bwd_stages),
        intermediates=tuple(bwd_inters),
        extra_io_inputs=tuple(bwd_inputs),
        extra_io_outputs=bwd_outputs,
    )

    dag_tag = f"F={fwd_dt}|dQ={_rot_tag(r_dq)}|dKV={_rot_tag(r_dkv)}"
    return CBeanCapsule(
        name=f"usdpa_{fwd_dt}_dq{r_dq}_dkv{r_dkv}",
        io_sig=io_sig,
        state_sig=(),
        fwd_dag=fwd_dag,
        bwd_dag=bwd_dag,
        metadata={
            "op_family": "unbiased_bf16_sdpa_fb",
            "dag_tag": dag_tag,
            "fwd_dt": fwd_dt,
            "r_dq": r_dq,
            "r_dkv": r_dkv,
            "derived_dims": bwd_derived,
        },
    )


def make_seed_unbiased_sdpa_capsules() -> List[CBeanCapsule]:
    """Diverse pure-BF16 exact-fwd seeds spanning full/U50/U25/U12/U06 symmetric & asymmetric rotating backward."""
    seeds: List[CBeanCapsule] = []
    configs = [
        ("bf16", 1, 1),
        ("bf16", 2, 2),
        ("bf16", 4, 4),
        ("bf16", 4, 8),
        ("bf16", 8, 8),
        ("bf16", 8, 16),
        ("bf16", 16, 16),
    ]
    for fwd_dt, rq, rkv in configs:
        seeds.append(make_unbiased_sdpa_fb_cbean(fwd_dt=fwd_dt, r_dq=rq, r_dkv=rkv))
    return seeds


# ============================================================================
# 2. Zero-Copy Multi-Stream Compiled Runtime (`CompiledUnbiasedSDPAFB`)
# ============================================================================

class CompiledUnbiasedSDPAFB:
    """Zero-clone, zero-PyTorch-slice, 3-stream concurrent (`dQ || dK || dV`) Pure-Bean SDPA runtime."""

    def __init__(self, capsule: CBeanCapsule, kernels: Dict[str, Any], io_specs: Dict[str, Any]):
        self.capsule = capsule
        self.kernels = kernels
        self.io_specs = io_specs
        self.meta = dict(capsule.metadata or {})
        self.fwd_dt = str(self.meta.get("fwd_dt", "bf16"))
        self.r_dq = int(self.meta.get("r_dq", 1))
        self.r_dkv = int(self.meta.get("r_dkv", 1))
        self.fwd_order = _topo_sort_stages(capsule.fwd_dag)
        self.bwd_order = _topo_sort_stages(capsule.bwd_dag)
        self._buf_cache: Dict[Tuple[int, int, int, int, int], Dict[str, torch.Tensor]] = {}
        self._streams: Dict[int, Tuple[torch.cuda.Stream, torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = {}

    def _get_streams(self, dev: torch.device):
        idx = int(dev.index or 0)
        st = self._streams.get(idx)
        if st is None:
            st = (
                torch.cuda.Stream(dev),
                torch.cuda.Stream(dev),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
            self._streams[idx] = st
        return st

    def _get_scratch(self, B: int, H: int, T: int, D: int, dev: torch.device) -> Dict[str, torch.Tensor]:
        key = (B, H, T, D, int(dev.index or 0))
        bufs = self._buf_cache.get(key)
        if bufs is not None:
            return bufs
        dims = {"B": B, "H": H, "T": T, "D": D}
        if self.r_dq > 1:
            dims["TK"] = T // self.r_dq
        if self.r_dkv > 1:
            dims["TQ"] = T // self.r_dkv
        bufs = {}
        for dag in (self.capsule.fwd_dag, self.capsule.bwd_dag):
            for mb in dag.intermediates:
                shape = tuple(int(dims[d]) for d in mb.shape)
                bufs[mb.name] = torch.empty(shape, device=dev, dtype=_TORCH_DTYPE[mb.dtype])
        self._buf_cache[key] = bufs
        return bufs

    def _launch_stage(self, st: CapsuleStage, env: Dict[str, Any], dims: Dict[str, int], stream_ptr: int) -> None:
        k = self.kernels[st.stage_id]
        in_spec, out_spec = self.io_specs[st.stage_id]
        args: List[Any] = []
        for buf_name, dt_s in in_spec:
            v = env[buf_name]
            if isinstance(v, torch.Tensor):
                args.append(v.data_ptr())
            else:
                args.append(float(v) if dt_s in ("f32", "bf16", "f16") else int(v))
        for buf_name in out_spec:
            args.append(env[buf_name].data_ptr())
        dv = tuple(int(dims[d]) for d in k.dim_names)
        gr = tuple(int(f(*dv)) for f in k._grid_fns)
        rc = k._fn(*args, *dv, *gr, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"cbean usdpa stage {st.stage_id} failed rc={rc}")

    def forward(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, scale: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        Qc = Q if Q.is_contiguous() else Q.contiguous()
        Kc = K if K.is_contiguous() else K.contiguous()
        Vc = V if V.is_contiguous() else V.contiguous()
        B, H, T, D = (int(x) for x in Qc.shape)
        sc = float(scale if scale is not None else (1.0 / math.sqrt(float(D))))
        dev = Qc.device
        scratch = self._get_scratch(B, H, T, D, dev)
        O = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)
        LSE = torch.empty((B, H, T), device=dev, dtype=torch.float32)
        env: Dict[str, Any] = {**scratch, "Q": Qc, "K": Kc, "V": Vc, "scale": sc, "O": O, "LSE": LSE}
        dims = {"B": B, "H": H, "T": T, "D": D}
        s0_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        for st in self.fwd_order:
            self._launch_stage(st, env, dims, s0_ptr)
        return O, LSE

    def backward(
        self,
        dO: torch.Tensor,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        O: torch.Tensor,
        LSE: torch.Tensor,
        *,
        scale: Optional[float] = None,
        phase: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dOc = dO if dO.is_contiguous() else dO.contiguous()
        Qc = Q if Q.is_contiguous() else Q.contiguous()
        Kc = K if K.is_contiguous() else K.contiguous()
        Vc = V if V.is_contiguous() else V.contiguous()
        Oc = O if O.is_contiguous() else O.contiguous()
        LSEc = LSE if LSE.is_contiguous() else LSE.contiguous()
        B, H, T, D = (int(x) for x in Qc.shape)
        sc = float(scale if scale is not None else (1.0 / math.sqrt(float(D))))
        dev = Qc.device
        scratch = self._get_scratch(B, H, T, D, dev)

        dQ = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)
        dK = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)
        dV = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)

        dims = {"B": B, "H": H, "T": T, "D": D}
        env: Dict[str, Any] = {
            **scratch,
            "Q": Qc, "K": Kc, "V": Vc, "O": Oc, "LSE": LSEc, "dO": dOc,
            "scale": sc, "dQ": dQ, "dK": dK, "dV": dV,
        }
        if self.r_dq > 1:
            dims["TK"] = T // self.r_dq
            env["stride_k"] = int(self.r_dq)
            env["phase_k"] = int(phase % self.r_dq)
            env["gain_k"] = float(self.r_dq)
        if self.r_dkv > 1:
            dims["TQ"] = T // self.r_dkv
            env["stride_q"] = int(self.r_dkv)
            env["phase_q"] = int(phase % self.r_dkv)
            env["gain_q"] = float(self.r_dkv)

        s0 = torch.cuda.current_stream(dev)
        s_dk, s_dv, ev_in, ev_prep, ev_k, ev_v = self._get_streams(dev)
        st_map = {st.stage_id: st for st in self.bwd_order}

        # Run bwd_pre (on s0) concurrently with bwd_pack_kv (on s_dk) since pack_kv doesn't depend on Delta!
        ev_in.record(s0)
        if "bwd_pack_kv" in st_map:
            s_dk.wait_event(ev_in)
            self._launch_stage(st_map["bwd_pack_kv"], env, dims, int(s_dk.cuda_stream))
            ev_k.record(s_dk)

        self._launch_stage(st_map["bwd_pre"], env, dims, int(s0.cuda_stream))
        if "bwd_pack_q" in st_map:
            self._launch_stage(st_map["bwd_pack_q"], env, dims, int(s0.cuda_stream))
        ev_prep.record(s0)

        # Wait for pack_kv before launching dQ on s0; wait for pack_q/pre before dK (s_dk) and dV (s_dv)
        if "bwd_pack_kv" in st_map:
            s0.wait_event(ev_k)
        s_dk.wait_event(ev_prep)
        s_dv.wait_event(ev_prep)

        # Launch dQ || dK || dV concurrently across 3 streams!
        self._launch_stage(st_map["bwd_dq"], env, dims, int(s0.cuda_stream))
        self._launch_stage(st_map["bwd_dk"], env, dims, int(s_dk.cuda_stream))
        ev_k.record(s_dk)
        self._launch_stage(st_map["bwd_dv"], env, dims, int(s_dv.cuda_stream))
        ev_v.record(s_dv)

        s0.wait_event(ev_k)
        s0.wait_event(ev_v)
        return dQ, dK, dV


def compile_unbiased_sdpa_fb(cap: CBeanCapsule, *, require_zero_spill: bool = False) -> CompiledUnbiasedSDPAFB:
    kernels: Dict[str, Any] = {}
    io_specs: Dict[str, Any] = {}
    for dag in (cap.fwd_dag, cap.bwd_dag):
        for st in dag.stages:
            kernels[st.stage_id] = _compile_single_gbean(st.gbean_v2, require_zero_spill=require_zero_spill)
            prog = st.gbean_v2.program
            in_spec = tuple((st.inputs[p.name], str(p.dtype)) for p in prog.inputs)
            out_spec = tuple(st.outputs[p.name] for p in prog.outputs)
            io_specs[st.stage_id] = (in_spec, out_spec)
    return CompiledUnbiasedSDPAFB(cap, kernels, io_specs)


# ============================================================================
# 3. Fingerprint, Features, Mutation & Crossover (Zero-IMA Schedule + Topology Evo)
# ============================================================================

def usdpa_fp(cap: CBeanCapsule) -> str:
    h = hashlib.sha256()
    h.update(str((cap.metadata or {}).get("dag_tag", "")).encode())
    for dag in (cap.fwd_dag, cap.bwd_dag):
        for st in dag.stages:
            h.update(st.stage_id.encode())
            h.update(str(st.gbean_v2.schedules.get("cuda", [])).encode())
    return h.hexdigest()[:16]


def usdpa_features(cap: CBeanCapsule) -> Dict[str, float]:
    meta = dict(cap.metadata or {})
    r_dq = float(meta.get("r_dq", 1))
    r_dkv = float(meta.get("r_dkv", 1))
    fwd_fp8 = 1.0 if str(meta.get("fwd_dt", "bf16")) == "f8e4m3" else 0.0
    feats = {
        "fwd_fp8": fwd_fp8,
        "log_rdq": math.log2(max(r_dq, 1.0)),
        "log_rdkv": math.log2(max(r_dkv, 1.0)),
    }
    for sid in ("fwd_mm", "bwd_dq", "bwd_dk", "bwd_dv"):
        for dag in (cap.fwd_dag, cap.bwd_dag):
            for st in dag.stages:
                if st.stage_id == sid:
                    sc = list(st.gbean_v2.schedules.get("cuda", []))
                    feats[f"{sid}_s0"] = float(sc[0]) if len(sc) > 0 else 0.0
                    feats[f"{sid}_s1"] = float(sc[1]) if len(sc) > 1 else 0.0
                    feats[f"{sid}_s3"] = float(sc[3]) if len(sc) > 3 else 0.0
    return feats


_HOT_STAGES = {"fwd_mm", "bwd_dq", "bwd_dk", "bwd_dv"}
_VALID_R = (1, 2, 4, 8, 16)
_VALID_FWD_DT = ("bf16",)


def _extract_hot_scheds(cap: CBeanCapsule) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for dag in (cap.fwd_dag, cap.bwd_dag):
        for st in dag.stages:
            if st.stage_id in _HOT_STAGES:
                try:
                    sc = _get_sched_schema_cached(st.gbean_v2)
                    vec = list(st.gbean_v2.schedules.get("cuda") or sc.default_vector())
                    sd = sc.unpack(vec)
                    out[st.stage_id] = {k.field: sd[k.key] for k in sc.knobs}
                except Exception:
                    pass
    return out


def _mutate_hot_stage_sched(st: CapsuleStage, rng: random.Random) -> CapsuleStage:
    """Mutate 1-2 CUDA schedule knobs on an SDPA TC stage while keeping TC MMA enabled & safe."""
    gf = st.gbean_v2
    try:
        sc = _get_sched_schema_cached(gf)
        vec = list(gf.schedules.get("cuda") or sc.default_vector())
        sd = dict(sc.unpack(vec))
        # Prefer mutating high-leverage TC knobs; never drop mma_mode to scalar 'fma' or tile_q to 1
        mutable = []
        for k in sc.knobs:
            if k.field == "mma_mode":
                continue
            vals = list(k.values)
            if k.field == "tile_q":
                vals = [v for v in vals if int(v) >= 16]
            elif k.field == "head_dim_tile":
                vals = [v for v in vals if int(v) >= 64]
            elif k.field == "math_mode":
                vals = ["fast"]
            elif k.field == "smem_prec":
                vals = ["native"]
            if len(vals) > 1:
                mutable.append((k, vals))
        if not mutable:
            return _mutate_stage_schedule_only(st, rng)
        n_mut = 1 if rng.random() < 0.65 else 2
        for k, vals in rng.sample(mutable, min(n_mut, len(mutable))):
            cur = sd.get(k.key)
            others = [v for v in vals if v != cur]
            if others:
                sd[k.key] = rng.choice(others)
        new_gf = replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
        return replace(st, gbean_v2=new_gf)
    except Exception:
        return _mutate_stage_schedule_only(st, rng)


def mutate_unbiased_sdpa_fb_sched(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """Pure schedule mutation on 1-2 hot TC stages (`fwd_mm`, `bwd_dq`, `bwd_dk`, `bwd_dv`) or helper pack stages."""
    fwd_stages = list(cap.fwd_dag.stages)
    bwd_stages = list(cap.bwd_dag.stages)
    targets = []
    helper_targets = []
    for i, st in enumerate(fwd_stages):
        if st.stage_id in _HOT_STAGES:
            targets.append(("fwd", i))
        else:
            helper_targets.append(("fwd", i))
    for i, st in enumerate(bwd_stages):
        if st.stage_id in _HOT_STAGES:
            targets.append(("bwd", i))
        else:
            helper_targets.append(("bwd", i))
    if not targets:
        return cap
    if helper_targets and rng.random() < 0.15:
        which, idx = rng.choice(helper_targets)
        if which == "fwd":
            fwd_stages[idx] = _mutate_stage_schedule_only(fwd_stages[idx], rng)
        else:
            bwd_stages[idx] = _mutate_stage_schedule_only(bwd_stages[idx], rng)
    else:
        n_pick = 1 if rng.random() < 0.50 else min(2, len(targets))
        for which, idx in rng.sample(targets, n_pick):
            if which == "fwd":
                fwd_stages[idx] = _mutate_hot_stage_sched(fwd_stages[idx], rng)
            else:
                bwd_stages[idx] = _mutate_hot_stage_sched(bwd_stages[idx], rng)
    return replace(
        cap,
        fwd_dag=replace(cap.fwd_dag, stages=tuple(fwd_stages)),
        bwd_dag=replace(cap.bwd_dag, stages=tuple(bwd_stages)),
    )


def mutate_unbiased_sdpa_fb(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """Joint topology (`r_dq`, `r_dkv`) + schedule mutation (pure-BF16 exact forward)."""
    meta = dict(cap.metadata or {})
    fwd_dt = "bf16"
    r_dq = int(meta.get("r_dq", 1))
    r_dkv = int(meta.get("r_dkv", 1))

    if rng.random() < 0.72:
        return mutate_unbiased_sdpa_fb_sched(cap, rng)

    scheds = _extract_hot_scheds(cap)
    r = rng.random()
    if r < 0.40:
        r_dq = rng.choice([v for v in _VALID_R if v != r_dq])
    elif r < 0.80:
        r_dkv = rng.choice([v for v in _VALID_R if v != r_dkv])
    else:
        rv = rng.choice(_VALID_R)
        r_dq, r_dkv = rv, rv

    new_cap = make_unbiased_sdpa_fb_cbean(fwd_dt=fwd_dt, r_dq=r_dq, r_dkv=r_dkv, sched_seed=scheds)
    if rng.random() < 0.5:
        new_cap = mutate_unbiased_sdpa_fb_sched(new_cap, rng)
    return new_cap


def crossover_unbiased_sdpa_fb(a: CBeanCapsule, b: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    ma, mb = dict(a.metadata or {}), dict(b.metadata or {})
    fwd_dt = str(ma.get("fwd_dt", "bf16") if rng.random() < 0.5 else mb.get("fwd_dt", "bf16"))
    r_dq = int(ma.get("r_dq", 1) if rng.random() < 0.5 else mb.get("r_dq", 1))
    r_dkv = int(ma.get("r_dkv", 1) if rng.random() < 0.5 else mb.get("r_dkv", 1))
    sa, sb = _extract_hot_scheds(a), _extract_hot_scheds(b)
    merged: Dict[str, Dict[str, Any]] = {}
    for k in _HOT_STAGES:
        if k in sa and k in sb:
            merged[k] = sa[k] if rng.random() < 0.5 else sb[k]
        elif k in sa:
            merged[k] = sa[k]
        elif k in sb:
            merged[k] = sb[k]
    return make_unbiased_sdpa_fb_cbean(fwd_dt=fwd_dt, r_dq=r_dq, r_dkv=r_dkv, sched_seed=merged)


# ============================================================================
# 4. Universal 3-Regime Zero-Corpus Accuracy & Persistent-Bias Evaluator
# ============================================================================

def _build_universal_sdpa_suite(dev: torch.device, *, B: int = 1, H: int = 4, T: int = 512, D: int = 128, seed: int = 20261249) -> List[Dict[str, Any]]:
    """Build 3 universal adversarial causal attention regimes (ZERO corpus, ZERO per-network tuning)."""
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    sc = 1.0 / math.sqrt(float(D))

    def _mk_ref(name: str, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dO: torch.Tensor) -> Dict[str, Any]:
        Qf = Q.float().detach().requires_grad_(True)
        Kf = K.float().detach().requires_grad_(True)
        Vf = V.float().detach().requires_grad_(True)
        # Exact FP32 reference causal attention
        S = torch.matmul(Qf, Kf.transpose(-2, -1)) * sc
        mask = torch.triu(torch.ones((T, T), device=dev, dtype=torch.bool), diagonal=1)
        S = S.masked_fill(mask, float("-inf"))
        P = torch.softmax(S, dim=-1)
        O = torch.matmul(P, Vf)
        O.backward(dO.float())
        return {
            "name": name,
            "Q": Q.contiguous(),
            "K": K.contiguous(),
            "V": V.contiguous(),
            "dO": dO.contiguous(),
            "scale": sc,
            "O_ref": O.detach(),
            "dQ_ref": Qf.grad.detach(),
            "dK_ref": Kf.grad.detach(),
            "dV_ref": Vf.grad.detach(),
        }

    # Regime 1: Isotropic Gaussian (standard high-entropy attention)
    Q1 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16)
    K1 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16)
    V1 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16)
    dO1 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 0.1

    # Regime 2: Sharp Local (q-1 bigram) + Attention Sink (kv=0) + Sparse Distant Needle!
    # Built by injecting aligned orthogonal key/query codes for sink, local diagonal, and sparse needles.
    Q2 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 0.5
    K2 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 0.5
    V2 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16)
    dO2 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 0.1
    # Sink token kv=0 matches all queries on dims 0..16
    K2[:, :, 0, :16] = 2.5
    Q2[:, :, :, :16] = 2.5
    # Local sharp bigram (kv = q - 1) via rotating phase vectors on dims 16..48
    pos = torch.arange(T, device=dev, dtype=torch.float32)
    freqs = torch.linspace(0.5, 4.0, 16, device=dev, dtype=torch.float32)
    ang_k = pos[:, None] * freqs[None, :]
    ang_q = (pos - 1.0).clamp(min=0.0)[:, None] * freqs[None, :]
    K2[:, :, :, 16:32] += (torch.cos(ang_k) * 2.2).to(torch.bfloat16)
    K2[:, :, :, 32:48] += (torch.sin(ang_k) * 2.2).to(torch.bfloat16)
    Q2[:, :, :, 16:32] += (torch.cos(ang_q) * 2.2).to(torch.bfloat16)
    Q2[:, :, :, 32:48] += (torch.sin(ang_q) * 2.2).to(torch.bfloat16)
    # Sparse distant needles: queries 384..512 retrieve exact keys at 37, 113, 211
    for nid, (kpos, q0, q1) in enumerate([(37, 300, 360), (113, 360, 440), (211, 440, 512)]):
        c0 = 48 + nid * 16
        K2[:, :, kpos, c0:c0 + 16] = 3.5
        Q2[:, :, q0:q1, c0:c0 + 16] = 3.5

    # Regime 3: 3x High-Logit Saturation + Tiny 1e-5 Gradient (catches exp/FP8 overflow & dO underflow!)
    Q3 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 2.5
    K3 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 2.5
    V3 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16)
    # Give head 0 an extreme 10x value scale and head 1 a tiny 1e-3 scale to stress per-head scaling
    V3[:, 0] *= 10.0
    V3[:, 1] *= 1e-3
    dO3 = torch.randn((B, H, T, D), device=dev, generator=g, dtype=torch.bfloat16) * 1e-5

    return [
        _mk_ref("iso", Q1, K1, V1, dO1),
        _mk_ref("sharp_needle", Q2, K2, V2, dO2),
        _mk_ref("high_logit_tiny", Q3, K3, V3, dO3),
    ]


def _rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.float() - ref.float()).norm() / (ref.float().norm() + 1e-12))


def _log_norm_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    nx = float(x.float().norm())
    nr = float(ref.float().norm())
    if nx <= 1e-20 or nr <= 1e-20:
        return 10.0
    return abs(math.log(nx / nr))


def _cos_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    c = float(F.cosine_similarity(x.float().flatten(), ref.float().flatten(), dim=0))
    return max(0.0, 1.0 - c)


def _eval_universal_sdpa_metrics(comp: CompiledUnbiasedSDPAFB, suite: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate exact forward + full rotating-cycle `(dQ, dK, dV)` universal metrics across all 3 regimes."""
    S = max(int(comp.r_dq), int(comp.r_dkv))
    max_fwd_err = 0.0
    max_pers_bias = 0.0
    max_mean_log_norm = 0.0
    max_adam_cycle = 0.0
    max_step_var = 0.0

    for item in suite:
        Q, K, V, dO, sc = item["Q"], item["K"], item["V"], item["dO"], item["scale"]
        O, LSE = comp.forward(Q, K, V, sc)
        if not (torch.isfinite(O).all() and torch.isfinite(LSE).all()):
            return {"finite": False}
        fwd_err = _rel_err(O, item["O_ref"])
        fwd_ln = _log_norm_err(O, item["O_ref"])
        max_fwd_err = max(max_fwd_err, fwd_err)
        max_pers_bias = max(max_pers_bias, fwd_err)
        max_mean_log_norm = max(max_mean_log_norm, fwd_ln)

        sum_dq = torch.zeros_like(item["dQ_ref"])
        sum_dk = torch.zeros_like(item["dK_ref"])
        sum_dv = torch.zeros_like(item["dV_ref"])
        var_dq = 0.0
        var_dk = 0.0
        var_dv = 0.0
        for ph in range(S):
            dQ, dK, dV = comp.backward(dO, Q, K, V, O, LSE, scale=sc, phase=ph)
            if not (torch.isfinite(dQ).all() and torch.isfinite(dK).all() and torch.isfinite(dV).all()):
                return {"finite": False}
            sum_dq.add_(dQ.float())
            sum_dk.add_(dK.float())
            sum_dv.add_(dV.float())
            var_dq += _rel_err(dQ, item["dQ_ref"])
            var_dk += _rel_err(dK, item["dK_ref"])
            var_dv += _rel_err(dV, item["dV_ref"])

        m_dq = sum_dq / float(S)
        m_dk = sum_dk / float(S)
        m_dv = sum_dv / float(S)
        for m_g, ref_g in ((m_dq, item["dQ_ref"]), (m_dk, item["dK_ref"]), (m_dv, item["dV_ref"])):
            max_pers_bias = max(max_pers_bias, _rel_err(m_g, ref_g))
            max_mean_log_norm = max(max_mean_log_norm, _log_norm_err(m_g, ref_g))
            max_adam_cycle = max(max_adam_cycle, _cos_err(m_g, ref_g))

        # Mean single-step variance across phases (worst of dQ, dK, dV)
        step_v = max(var_dq, var_dk, var_dv) / float(S)
        max_step_var = max(max_step_var, step_v)

    # Smooth Pareto error combining persistent bias (primary) + small tie-breaker on step variance
    pareto_err = float(max_pers_bias + 0.03 * max_step_var + 0.25 * max_fwd_err)
    return {
        "finite": True,
        "fwd_err": float(max_fwd_err),
        "pers_bias": float(max_pers_bias),
        "mean_log_norm": float(max_mean_log_norm),
        "adam_cycle": float(max_adam_cycle),
        "step_var": float(max_step_var),
        "pareto_err": pareto_err,
    }


# ============================================================================
# 5. Workloads, Benchmarking & Evolution Loop
# ============================================================================

def build_sdpa_workloads(dev: torch.device, *, shapes: Sequence[Tuple[str, int, int, int, int]], bench_iters: int = 8) -> List[Dict[str, Any]]:
    flush_buf = _make_l2_flush_buffer(dev, size_mb=64)
    wls: List[Dict[str, Any]] = []
    for name, B, H, T, D in shapes:
        Q = torch.randn((B, H, T, D), device=dev, dtype=torch.bfloat16)
        K = torch.randn((B, H, T, D), device=dev, dtype=torch.bfloat16)
        V = torch.randn((B, H, T, D), device=dev, dtype=torch.bfloat16)
        dO = torch.randn((B, H, T, D), device=dev, dtype=torch.bfloat16)
        sc = 1.0 / math.sqrt(float(D))

        base_f_ms = _bench_l2_flushed_ms(
            lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True),
            flush_buf=flush_buf,
            warmup=3,
            iters=bench_iters,
        )
        Qr = Q.detach().requires_grad_(True)
        Kr = K.detach().requires_grad_(True)
        Vr = V.detach().requires_grad_(True)

        def _fa_fb():
            with torch.enable_grad():
                Qr.grad = Kr.grad = Vr.grad = None
                o = F.scaled_dot_product_attention(Qr, Kr, Vr, is_causal=True)
                o.backward(dO)

        base_fb_ms = _bench_l2_flushed_ms(_fa_fb, flush_buf=flush_buf, warmup=3, iters=bench_iters)
        wls.append({
            "name": name, "B": B, "H": H, "T": T, "D": D, "scale": sc,
            "Q": Q, "K": K, "V": V, "dO": dO,
            "base_f_ms": float(base_f_ms),
            "base_fb_ms": float(base_fb_ms),
        })
    return wls


@dataclass
class UnbiasedSDPAFBRecord:
    fingerprint: str
    desc: str
    fwd_dt: str
    r_dq: int
    r_dkv: int
    cbean_text: str
    speedup_fb: float
    speedup_f: float
    speedup_b: float
    fwd_err: float
    pers_bias: float
    mean_log_norm: float
    adam_cycle: float
    step_var: float
    pareto_err: float
    feasible: bool
    trainable: bool
    mean_bean_f_ms: float
    mean_bean_fb_ms: float
    mean_base_f_ms: float
    mean_base_fb_ms: float
    compile_s: float
    tag: str = ""


def _compute_pareto(records: Sequence[UnbiasedSDPAFBRecord]) -> List[UnbiasedSDPAFBRecord]:
    pool = [r for r in records if r.trainable] or [r for r in records if r.feasible] or list(records)
    # Keep fastest per unique (desc, fingerprint)
    by_fp: Dict[str, UnbiasedSDPAFBRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.speedup_fb > prev.speedup_fb:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[UnbiasedSDPAFBRecord] = []
    for a in uniq:
        dom = False
        for b in uniq:
            if b.fingerprint == a.fingerprint:
                continue
            if b.speedup_fb >= a.speedup_fb and b.pareto_err <= a.pareto_err and (b.speedup_fb > a.speedup_fb or b.pareto_err < a.pareto_err):
                dom = True
                break
        if not dom:
            front.append(a)
    front.sort(key=lambda r: (r.pareto_err, -r.speedup_fb))
    return front


def evolve_unbiased_sdpa_fb(
    *,
    workloads: Sequence[Dict[str, Any]],
    max_fwd_err: float = 0.08,
    max_pers_bias: float = 0.08,
    max_mean_log_norm: float = 0.15,
    max_adam_cycle: float = 0.05,
    max_step_var: Optional[float] = None,
    time_budget_s: float = 600.0,
    max_evals: Optional[int] = None,
    require_zero_spill: bool = False,
    optimizer: Any = None,
    compile_workers: int = 6,
    device: str = "cuda:0",
    seed: int = 20261251,
    bench_iters: int = 5,
    out_json: Optional[Path] = None,
    out_cbean_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    dev = torch.device(device)
    from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

    with torch.cuda.device(dev):
        cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cc[0]}{cc[1]}"
        gpu_name = torch.cuda.get_device_name(dev)
        flush_buf = _make_l2_flush_buffer(dev, size_mb=64)
        u_suite = _build_universal_sdpa_suite(dev, B=1, H=4, T=512, D=128, seed=seed + 17)

        if verbose:
            print(
                f"[unbiased-sdpa-fb] GPU={gpu_name} ({arch}) | 100% pure-Bean Exact-Fwd + Rotating-Bwd SDPA | budget={time_budget_s:.0f}s\n"
                f"[unbiased-sdpa-fb] Universal 3-regime gates (iso + sharp_needle + high_logit_tiny): "
                f"fwd_err<={max_fwd_err}, pers_bias<={max_pers_bias}, log_norm<={max_mean_log_norm}, adam_cycle<={max_adam_cycle} (ZERO corpus!)",
                flush=True,
            )
            for wl in workloads:
                print(
                    f"[unbiased-sdpa-fb]   {wl['name']:14s}: FA2 fwd={wl['base_f_ms']:.2f}ms, "
                    f"bwd={wl['base_fb_ms']-wl['base_f_ms']:.2f}ms, total={wl['base_fb_ms']:.2f}ms",
                    flush=True,
                )

        seeds = make_seed_unbiased_sdpa_capsules()
        records: List[UnbiasedSDPAFBRecord] = []
        n_failed = 0
        best_train: Optional[UnbiasedSDPAFBRecord] = None
        best_by_mech: Dict[str, UnbiasedSDPAFBRecord] = {}

        space = EvolutionSpace(
            seeds=seeds,
            fingerprint_fn=usdpa_fp,
            mutate_fn=mutate_unbiased_sdpa_fb,
            crossover_fn=crossover_unbiased_sdpa_fb,
            schedule_mutate_fn=mutate_unbiased_sdpa_fb_sched,
            mechanism_fn=lambda c: str((c.metadata or {}).get("dag_tag", "bf16")),
            features_fn=usdpa_features,
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)

        def _save_ckpt() -> Dict[str, Any]:
            pf = _compute_pareto(records)
            # Also save best-per-mechanism so we always have the fastest schedule for every (fwd_dt, r_dq, r_dkv) tier!
            mech_best = sorted(best_by_mech.values(), key=lambda r: (r.pareto_err, -r.speedup_fb))
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "unbiased_bf16_sdpa_fb_cbean_dag",
                "cbean_version": 1,
                "optimizer_stats": opt.stats(),
                "n_evaluated": len(records),
                "n_feasible": sum(1 for r in records if r.feasible),
                "n_trainable": sum(1 for r in records if r.trainable),
                "n_failed": n_failed,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "best_trainable": asdict(best_train) if best_train is not None else None,
                "pareto_front": [asdict(r) for r in pf],
                "best_by_mechanism": [asdict(r) for r in mech_best],
                "all_records": [asdict(r) for r in records],
            }
            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_json.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                tmp.replace(out_json)
            if out_cbean_dir is not None and pf:
                out_cbean_dir.mkdir(parents=True, exist_ok=True)
                for i, r in enumerate(pf[:12]):
                    parse_cbean_text(r.cbean_text)
                    (out_cbean_dir / f"pareto_{i:02d}_{r.fingerprint[:8]}.cbean").write_text(r.cbean_text, encoding="utf-8")
            return payload

        def _compile_one(cand: CBeanCapsule):
            try:
                t0 = time.perf_counter()
                comp = compile_unbiased_sdpa_fb(cand, require_zero_spill=require_zero_spill)
                return comp, time.perf_counter() - t0, None
            except Exception as exc:
                return None, 0.0, exc

        n_workers = max(1, int(compile_workers))

        def _within_budget() -> bool:
            if (time.perf_counter() - t_start) >= time_budget_s:
                return False
            if max_evals is not None and (len(records) + n_failed) >= int(max_evals):
                return False
            return True

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            def _submit(k: int):
                if max_evals is not None:
                    rem = int(max_evals) - (len(records) + n_failed)
                    k = max(0, min(k, rem))
                if k <= 0:
                    return [], []
                b = opt.ask_batch(k)
                return b, [pool.submit(_compile_one, it[0]) for it in b]

            cur_b, cur_f = _submit(n_workers)
            while _within_budget() and cur_b:
                comp_res = [f.result() for f in cur_f]
                nxt_b, nxt_f = ([], [])
                if _within_budget() and (max_evals is None or (len(records) + n_failed + len(cur_b)) < int(max_evals)):
                    nxt_b, nxt_f = _submit(n_workers)

                for (cand, tag), (comp, c_s, c_err) in zip(cur_b, comp_res):
                    if not _within_budget():
                        break
                    fp = usdpa_fp(cand)
                    mech = str((cand.metadata or {}).get("dag_tag", "bf16"))
                    if c_err is not None or comp is None:
                        n_failed += 1
                        if verbose and (n_failed <= 5 or n_failed % 25 == 0):
                            print(f"[unbiased-sdpa-fb] compile err #{n_failed} ({mech}): {type(c_err).__name__}: {c_err}", flush=True)
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    try:
                        # Step 1: Universal 3-regime zero-corpus accuracy & persistent-bias check
                        um = _eval_universal_sdpa_metrics(comp, u_suite)
                        if not um.get("finite", False):
                            n_failed += 1
                            opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                            continue

                        feas = bool(
                            um["fwd_err"] <= max_fwd_err
                            and um["pers_bias"] <= max_pers_bias
                            and um["mean_log_norm"] <= max_mean_log_norm
                            and um["adam_cycle"] <= max_adam_cycle
                            and (max_step_var is None or um["step_var"] <= max_step_var)
                        )
                        trainable = feas

                        # Step 2: L2-flushed real long-context fwd + bwd timing vs FA2
                        sp_f_list, sp_b_list, sp_fb_list = [], [], []
                        bean_f_list, bean_fb_list, base_f_list, base_fb_list = [], [], [], []
                        for wl in workloads:
                            Q, K, V, dO, sc = wl["Q"], wl["K"], wl["V"], wl["dO"], wl["scale"]
                            f_ms = _bench_l2_flushed_ms(
                                lambda: comp.forward(Q, K, V, sc),
                                flush_buf=flush_buf,
                                warmup=2,
                                iters=bench_iters,
                            )
                            O_w, LSE_w = comp.forward(Q, K, V, sc)
                            ph_box = [0]

                            def _run_fb():
                                ph = ph_box[0]
                                ph_box[0] += 1
                                o, lse = comp.forward(Q, K, V, sc)
                                comp.backward(dO, Q, K, V, o, lse, scale=sc, phase=ph)

                            fb_ms = _bench_l2_flushed_ms(_run_fb, flush_buf=flush_buf, warmup=2, iters=bench_iters)
                            b_ms = max(fb_ms - f_ms, 0.01)
                            base_b_ms = max(wl["base_fb_ms"] - wl["base_f_ms"], 0.01)

                            sp_f_list.append(wl["base_f_ms"] / max(f_ms, 1e-4))
                            sp_b_list.append(base_b_ms / b_ms)
                            sp_fb_list.append(wl["base_fb_ms"] / max(fb_ms, 1e-4))
                            bean_f_list.append(float(f_ms))
                            bean_fb_list.append(float(fb_ms))
                            base_f_list.append(float(wl["base_f_ms"]))
                            base_fb_list.append(float(wl["base_fb_ms"]))

                        # Geometric mean across workloads
                        sp_f = math.exp(sum(math.log(max(x, 1e-6)) for x in sp_f_list) / len(sp_f_list))
                        sp_b = math.exp(sum(math.log(max(x, 1e-6)) for x in sp_b_list) / len(sp_b_list))
                        sp_fb = math.exp(sum(math.log(max(x, 1e-6)) for x in sp_fb_list) / len(sp_fb_list))

                        rec = UnbiasedSDPAFBRecord(
                            fingerprint=fp,
                            desc=mech,
                            fwd_dt=comp.fwd_dt,
                            r_dq=comp.r_dq,
                            r_dkv=comp.r_dkv,
                            cbean_text=format_cbean(cand),
                            speedup_fb=float(sp_fb),
                            speedup_f=float(sp_f),
                            speedup_b=float(sp_b),
                            fwd_err=float(um["fwd_err"]),
                            pers_bias=float(um["pers_bias"]),
                            mean_log_norm=float(um["mean_log_norm"]),
                            adam_cycle=float(um["adam_cycle"]),
                            step_var=float(um["step_var"]),
                            pareto_err=float(um["pareto_err"]),
                            feasible=feas,
                            trainable=trainable,
                            mean_bean_f_ms=float(sum(bean_f_list) / len(bean_f_list)),
                            mean_bean_fb_ms=float(sum(bean_fb_list) / len(bean_fb_list)),
                            mean_base_f_ms=float(sum(base_f_list) / len(base_f_list)),
                            mean_base_fb_ms=float(sum(base_fb_list) / len(base_fb_list)),
                            compile_s=float(c_s),
                            tag=str(tag),
                        )
                        records.append(rec)

                        is_new_best = False
                        if trainable:
                            prev_m = best_by_mech.get(mech)
                            if prev_m is None or rec.speedup_fb > prev_m.speedup_fb:
                                best_by_mech[mech] = rec
                            if best_train is None or rec.speedup_fb > best_train.speedup_fb:
                                best_train = rec
                                is_new_best = True

                        opt.tell(
                            cand,
                            CandidateOutcome(
                                fingerprint=fp,
                                fitness=float(sp_fb) if trainable else float(sp_fb) * 0.1,
                                error=float(um["pareto_err"]),
                                cosine=max(0.0, 1.0 - float(um["adam_cycle"])),
                                feasible=feas,
                                trainable=trainable,
                                mechanism=mech,
                                failed=False,
                            ),
                        )

                        if verbose and (is_new_best or len(records) <= 12 or len(records) % 20 == 0):
                            flag = "NEW_BEST" if is_new_best else ("PASS" if trainable else "FAIL")
                            print(
                                f"[unbiased-sdpa-fb] #{len(records):03d} ({time.perf_counter()-t_start:5.1f}s) "
                                f"{flag:8s} {mech:24s} | sp_fb={sp_fb:.2f}x (F={sp_f:.2f}x B={sp_b:.2f}x) | "
                                f"fwd_e={um['fwd_err']:.4f} pb={um['pers_bias']:.4f} ln={um['mean_log_norm']:.4f} "
                                f"adam={um['adam_cycle']:.4f} var={um['step_var']:.2f}",
                                flush=True,
                            )

                        if is_new_best or len(records) % 20 == 0:
                            _save_ckpt()

                    except Exception as exc:
                        n_failed += 1
                        msg = f"{type(exc).__name__}: {exc}"
                        if verbose and (n_failed <= 5 or n_failed % 20 == 0):
                            print(f"[unbiased-sdpa-fb] runtime err #{n_failed} ({mech}): {msg}", flush=True)
                        if any(k in msg.lower() for k in ("illegal memory", "unspecified launch failure", "device-side assert")):
                            print(f"[unbiased-sdpa-fb] FATAL sticky CUDA error detected; saving checkpoint and aborting!", flush=True)
                            _save_ckpt()
                            raise
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))

                cur_b, cur_f = nxt_b, nxt_f

        payload = _save_ckpt()
        if verbose:
            pf = _compute_pareto(records)
            print(
                f"\n[unbiased-sdpa-fb] DONE in {payload['elapsed_s']:.1f}s | "
                f"eval={payload['n_evaluated']} pass={payload['n_trainable']} fail={payload['n_failed']} | "
                f"Pareto={len(pf)} points",
                flush=True,
            )
            for i, r in enumerate(pf):
                print(
                    f"  P{i:02d}: {r.desc:24s} | sp_fb={r.speedup_fb:.2f}x (F={r.speedup_f:.2f}x B={r.speedup_b:.2f}x) | "
                    f"fwd_e={r.fwd_err:.4f} pb={r.pers_bias:.4f} var={r.step_var:.2f} | "
                    f"bean={r.mean_bean_fb_ms:.2f}ms vs FA2={r.mean_base_fb_ms:.2f}ms",
                    flush=True,
                )
        return payload
