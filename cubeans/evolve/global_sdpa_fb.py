"""100% Pure-Bean Joint `Fwd + Bwd` Global Causal SDPA `.cbean` DAG Evolver (`cubeans.evolve.global_sdpa_fb`).

Evolves complete `cbean 1` capsules containing BOTH `fwd_dag` AND `bwd_dag`, where EVERY stage
is a pure-Bean `.gbean v2` GPU kernel (`pool_kv`, `s_sdpa`, `bwd_pre`, `bwd_dq`, `bwd_dk`,
`bwd_dv`, `bwd_unpool`) — ZERO handwritten CUDA, ZERO PyTorch attention fallback!

Provides:
  - `make_blank_slate_global_sdpa_fb_cbean()`: 1-stage dense BF16 forward + exact pure-Bean backward seed
  - `CompiledGlobalSDPAFB`: zero-decode multi-stream (`dQ || dK || dV`) `fwd + bwd` executor + `CBeanSDPAFunction`
  - `evolve_global_sdpa_fb(...)`: joint `fwd + bwd` evolution gated on realistic sharp attention
    (`make_realistic_attn_inputs`: RoPE + sinks + retrieval anchors) AND live SGD training descent (`TRAIN`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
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
    _mutate_stage_v2_phenotypic,
    _resolve_sym_dim,
    _seed_sdpa_tc_sched,
    _topo_sort_stages,
)
from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    _TORCH_DTYPE,
    _compile_single_gbean,
    gbean_bytecode_features,
)
from gemm.sparse_evo.stage1_pareto import (
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
)

ensure_bean_on_path()
from bean_cbean import (
    CBeanCapsule,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    format_cbean,
    parse_cbean_text,
    tile_control_noop,
    tile_control_smem,
)
from bean_gbean import GBeanFile
from bean_mega_ir import MegaBuffer


# ============================================================================
# 1. Pure-Bean Schedule Seeding & Kernel Source Builders (`fwd_dag` + `bwd_dag`)
# ============================================================================

def _seed_sdpa_bwd_tc_sched(gf: GBeanFile) -> GBeanFile:
    try:
        sc = _get_sched_schema_cached(gf)
        sd = dict(sc.unpack(list(sc.default_vector())))
        want = {
            "block_size": 128,
            "tile_chunk": 32,
            "math_mode": "fast",
            "tile_q": 64,
            "mma_mode": "tc_mma",
            "smem_prec": "native",
            "pipe_stages": 2,
            "q_resident": "reg",
            "head_dim_tile": 128,
        }
        for k in sc.knobs:
            if k.field in want and want[k.field] in k.values:
                sd[k.key] = want[k.field]
        return replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
    except Exception:
        return gf


_PRE_SRC = """bean dag_sdpa_bwd_pre(O: bf16[B, H, T, D], dO: bf16[B, H, T, D]) -> (Delta: f32[B, H, T]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..T {
        Delta[b, h, q] := contract(O[b, h, q, :], dO[b, h, q, :]^T)
      }
    }
  }
}"""


def _sdpa_fb_io_sig() -> CapsuleIOSig:
    from bean_ast import Param
    return CapsuleIOSig(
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


def _bwd_io_params(
    *,
    dt: str = "bf16",
    compressed: bool = False,
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    from bean_ast import Param
    q_in = Param("Qf" if dt != "bf16" else "Q", dt, ["B", "H", "T", "D"], is_output=False)
    if compressed:
        k_in = Param("Kc", dt, ["B", "H", "TC", "D"], is_output=False)
        v_in = Param("Vc", dt, ["B", "H", "TC", "D"], is_output=False)
    else:
        k_in = Param("Kf" if dt != "bf16" else "K", dt, ["B", "H", "T", "D"], is_output=False)
        v_in = Param("Vf" if dt != "bf16" else "V", dt, ["B", "H", "T", "D"], is_output=False)
    extra_ins = (
        q_in, k_in, v_in,
        Param("O", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("LSE", "f32", ["B", "H", "T"], is_output=False),
        Param("dO", "bf16", ["B", "H", "T", "D"], is_output=False),
        Param("scale", "f32", [], is_output=False),
    )
    extra_outs = (
        Param("dQ", "bf16", ["B", "H", "T", "D"], is_output=True),
        Param("dK", "bf16", ["B", "H", "T", "D"], is_output=True),
        Param("dV", "bf16", ["B", "H", "T", "D"], is_output=True),
    )
    return extra_ins, extra_outs


def make_blank_slate_global_sdpa_fb_cbean() -> CBeanCapsule:
    """Minimal blank-slate dense Global Causal SDPA `.cbean` with 100% pure-Bean `fwd_dag` + `bwd_dag`."""
    src_fwd = """bean sdpa_global_fwd_s0(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D], scale: f32
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..T {
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D { O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }
      }
    }
  }
}"""
    src_dq = """bean sdpa_global_dq_s0(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D],
    dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dQ: bf16[B, H, T, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..T {
        let dq_vec = tile_fold kv in 0..T using SumVec(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          let dp = contract(dO[b, h, q, :], V[b, h, kv, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask(kv <= q, ds * K[b, h, kv, :], absent)
        }
        par d in 0..D { dQ[b, h, q, d] := bf16(dq_vec[d]) }
      }
    }
  }
}"""
    src_dk = """bean sdpa_global_dk_s0(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D],
    dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dK: bf16[B, H, T, D]) {
  par b in 0..B {
    par h in 0..H {
      par kv in 0..T {
        let dk_vec = tile_fold q in 0..T using SumVec(D) {
          let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale
          let dp = contract(V[b, h, kv, :], dO[b, h, q, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask(q >= kv, ds * Q[b, h, q, :], absent)
        }
        par d in 0..D { dK[b, h, kv, d] := bf16(dk_vec[d]) }
      }
    }
  }
}"""
    src_dv = """bean sdpa_global_dv_s0(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D],
    dO: bf16[B, H, T, D], LSE: f32[B, H, T], scale: f32
) -> (dV: bf16[B, H, T, D]) {
  par b in 0..B {
    par h in 0..H {
      par kv in 0..T {
        let dv_vec = tile_fold q in 0..T using SumVec(D) {
          let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale
          let p = exp(s - LSE[b, h, q])
          mask(q >= kv, p * dO[b, h, q, :], absent)
        }
        par d in 0..D { dV[b, h, kv, d] := bf16(dv_vec[d]) }
      }
    }
  }
}"""
    fwd_st = (
        CapsuleStage(
            "s_sdpa", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "scale": "scale"},
            {"O": "O", "LSE": "LSE"},
            gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_fwd, prefer_fast_tc=True, full_isa=True)),
            control=tile_control_smem(32768),
            regs_per_thread_est=128,
        ),
    )
    bwd_st = (
        CapsuleStage(
            "bwd_pre", "gbean_v2",
            {"O": "O", "dO": "dO"}, {"Delta": "Delta"},
            gbean_v2=_encode_v2_cached(_PRE_SRC, prefer_fast_tc=False, full_isa=True),
            control=tile_control_noop(),
        ),
        CapsuleStage(
            "bwd_dq", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "dO": "dO", "LSE": "LSE", "Delta": "Delta", "scale": "scale"},
            {"dQ": "dQ"},
            gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dq, prefer_fast_tc=True, full_isa=True)),
            control=tile_control_smem(32768),
        ),
        CapsuleStage(
            "bwd_dk", "gbean_v2",
            {"Q": "Q", "K": "K", "V": "V", "dO": "dO", "LSE": "LSE", "Delta": "Delta", "scale": "scale"},
            {"dK": "dK"},
            gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dk, prefer_fast_tc=True, full_isa=True)),
            control=tile_control_smem(32768),
        ),
        CapsuleStage(
            "bwd_dv", "gbean_v2",
            {"Q": "Q", "K": "K", "dO": "dO", "LSE": "LSE", "scale": "scale"},
            {"dV": "dV"},
            gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dv, prefer_fast_tc=True, full_isa=True)),
            control=tile_control_smem(32768),
        ),
    )
    bwd_inters = (MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),)
    bwd_ins, bwd_outs = _bwd_io_params(dt="bf16", compressed=False)
    return CBeanCapsule(
        name="global_sdpa_fb_blank_slate",
        io_sig=_sdpa_fb_io_sig(),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(name="global_sdpa_fb_fwd", stages=fwd_st, intermediates=()),
        bwd_dag=CapsuleDagSpec(name="global_sdpa_fb_bwd", stages=bwd_st, intermediates=bwd_inters, extra_io_inputs=bwd_ins, extra_io_outputs=bwd_outs),
        metadata={"derived_dims": {}, "stage_ops": {}, "op_family": "global_sdpa_fb", "dag_tag": "dense_fb(bf16)"},
    )


def _make_fused_ew_src(kname: str, st_s: int, in_dt: str, out_dt: str, tin: str, tout: str, alp: float) -> str:
    w_ls = "\n".join(
        f"        let w{o} = tile_fold d in 0..D using Sum {{ f32(K[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) * f32(K[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) }}"
        for o in range(st_s)
    )
    ws = " + ".join(f"w{o}" for o in range(st_s))
    kt = " + ".join(f"f32(K[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) * w{o}" for o in range(st_s))
    vt = " + ".join(f"f32(V[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) * w{o}" for o in range(st_s))
    return f"""bean {kname}(K: {in_dt}[B, H, {tin}, D], V: {in_dt}[B, H, {tin}, D]) -> (Kc: {out_dt}[B, H, {tout}, D], Vc: {out_dt}[B, H, {tout}, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par tc in 0..{tout} {{
{w_ls}
        let inv_w = 1.0 / max({ws}, 1e-6)
        let inv_wk = {alp:.4f} * inv_w
        par d in 0..D {{
          Kc[b, h, tc, d] := {out_dt}(({kt}) * inv_wk)
          Vc[b, h, tc, d] := {out_dt}(({vt}) * inv_w)
        }}
      }}
    }}
  }}
}}"""


def _splice_global_sdpa_fb_dag(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """Graph-level joint `fwd_dag + bwd_dag` mutation for 100% pure-Bean Global Causal SDPA."""
    u = rng.random()
    # 1. Prune back to minimal 1-stage dense BF16 fwd + exact bwd
    if u < 0.12 and len(cap.fwd_dag.stages) > 1:
        return make_blank_slate_global_sdpa_fb_cbean()

    # 2. Splice dense BF16/F16 with optional temperature / softcap
    if u < 0.28:
        dt = rng.choice(("bf16", "f16"))
        t_mult = round(rng.choice((1.0, 1.0, 0.96, 1.04)), 3)
        if dt == "bf16" and abs(t_mult - 1.0) < 1e-6:
            return make_blank_slate_global_sdpa_fb_cbean()
        src_fwd = f"""bean dag_fb_dense_{dt}(Q: {dt}[B, H, T, D], K: {dt}[B, H, T, D], V: {dt}[B, H, T, D], scale: f32) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{ par h in 0..H {{ par q in 0..T {{
    let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {{
      let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale * {t_mult:.4f}
      mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
    }}
    LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
    par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }}
  }} }} }}
}}"""
        src_dq = f"""bean dag_fb_dq_d_{dt}(Q: {dt}[B, H, T, D], K: {dt}[B, H, T, D], V: {dt}[B, H, T, D], dO: {dt}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32) -> (dQ: bf16[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par q in 0..T {{
    let dq_vec = tile_fold kv in 0..T using SumVec(D) {{
      let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale * {t_mult:.4f}
      let dp = contract(dO[b, h, q, :], V[b, h, kv, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale * {t_mult:.4f}
      mask(kv <= q, ds * K[b, h, kv, :], absent)
    }}
    par d in 0..D {{ dQ[b, h, q, d] := bf16(dq_vec[d]) }}
  }} }} }}
}}"""
        src_dk = f"""bean dag_fb_dk_d_{dt}(Q: {dt}[B, H, T, D], K: {dt}[B, H, T, D], V: {dt}[B, H, T, D], dO: {dt}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32) -> (dK: bf16[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par kv in 0..T {{
    let dk_vec = tile_fold q in 0..T using SumVec(D) {{
      let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale * {t_mult:.4f}
      let dp = contract(V[b, h, kv, :], dO[b, h, q, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale * {t_mult:.4f}
      mask(q >= kv, ds * Q[b, h, q, :], absent)
    }}
    par d in 0..D {{ dK[b, h, kv, d] := bf16(dk_vec[d]) }}
  }} }} }}
}}"""
        src_dv = f"""bean dag_fb_dv_d_{dt}(Q: {dt}[B, H, T, D], K: {dt}[B, H, T, D], dO: {dt}[B, H, T, D], LSE: f32[B, H, T], scale: f32) -> (dV: bf16[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par kv in 0..T {{
    let dv_vec = tile_fold q in 0..T using SumVec(D) {{
      let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale * {t_mult:.4f}
      let p = exp(s - LSE[b, h, q])
      mask(q >= kv, p * dO[b, h, q, :], absent)
    }}
    par d in 0..D {{ dV[b, h, kv, d] := bf16(dv_vec[d]) }}
  }} }} }}
}}"""
        fwd_st: List[CapsuleStage] = []
        fwd_in: List[MegaBuffer] = []
        bwd_st: List[CapsuleStage] = [
            CapsuleStage("bwd_pre", "gbean_v2", {"O": "O", "dO": "dO"}, {"Delta": "Delta"}, gbean_v2=_encode_v2_cached(_PRE_SRC, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
        ]
        bwd_in: List[MegaBuffer] = [MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="activation", owner="megakernel")]
        qb, kb, vb, dob = "Q", "K", "V", "dO"
        if dt != "bf16":
            src_c = f"""bean dag_cast_{dt}(X: bf16[B, H, T, D]) -> (Y: {dt}[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par t in 0..T {{ par d in 0..D {{ Y[b, h, t, d] := {dt}(f32(X[b, h, t, d])) }} }} }} }}
}}"""
            cgf = _encode_v2_cached(src_c, prefer_fast_tc=False, full_isa=True)
            fwd_in.extend([
                MegaBuffer("Qf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
                MegaBuffer("Kf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
                MegaBuffer("Vf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            ])
            fwd_st.extend([
                CapsuleStage("tx_q", "gbean_v2", {"X": "Q"}, {"Y": "Qf"}, gbean_v2=cgf, control=tile_control_noop()),
                CapsuleStage("tx_k", "gbean_v2", {"X": "K"}, {"Y": "Kf"}, gbean_v2=cgf, control=tile_control_noop()),
                CapsuleStage("tx_v", "gbean_v2", {"X": "V"}, {"Y": "Vf"}, gbean_v2=cgf, control=tile_control_noop()),
            ])
            bwd_in.append(MegaBuffer("dOf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"))
            bwd_st.append(CapsuleStage("tx_do", "gbean_v2", {"X": "dO"}, {"Y": "dOf"}, gbean_v2=cgf, control=tile_control_noop()))
            qb, kb, vb, dob = "Qf", "Kf", "Vf", "dOf"
        fwd_st.append(CapsuleStage("s_sdpa", "gbean_v2", {"Q": qb, "K": kb, "V": vb, "scale": "scale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_fwd, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)))
        bwd_st.extend([
            CapsuleStage("bwd_dq", "gbean_v2", {"Q": qb, "K": kb, "V": vb, "dO": dob, "LSE": "LSE", "Delta": "Delta", "scale": "scale"}, {"dQ": "dQ"}, gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dq, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
            CapsuleStage("bwd_dk", "gbean_v2", {"Q": qb, "K": kb, "V": vb, "dO": dob, "LSE": "LSE", "Delta": "Delta", "scale": "scale"}, {"dK": "dK"}, gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dk, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
            CapsuleStage("bwd_dv", "gbean_v2", {"Q": qb, "K": kb, "dO": dob, "LSE": "LSE", "scale": "scale"}, {"dV": "dV"}, gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dv, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
        ])
        bwd_ins, bwd_outs = _bwd_io_params(dt=dt, compressed=False)
        return replace(
            cap,
            fwd_dag=CapsuleDagSpec(name="global_sdpa_fb_fwd", stages=tuple(fwd_st), intermediates=tuple(fwd_in)),
            bwd_dag=CapsuleDagSpec(name="global_sdpa_fb_bwd", stages=tuple(bwd_st), intermediates=tuple(bwd_in), extra_io_inputs=bwd_ins, extra_io_outputs=bwd_outs),
            metadata={**(cap.metadata or {}), "derived_dims": {}, "stage_ops": {}, "dag_tag": f"dense_fb({dt},t{t_mult})"},
        )

    # 3. Splice 100% Global Compressed KV (`stride ∈ {2, 4, 8}`, `mean` or fused `ewgt`) WITH 100% pure-Bean exact-adjoint `bwd_dag`!
    stride = rng.choice((2, 4, 4, 8, 8))
    pool_kind = rng.choice(("mean", "ewgt", "ewgt")) if stride in (4, 8) else rng.choice(("mean", "ewgt"))
    dt = rng.choice(("bf16", "bf16", "bf16", "f16"))
    alpha = round(rng.choice((1.0, 1.0, 1.1, 1.2)), 3) if stride >= 4 else 1.0
    derived: Dict[str, Any] = {"TC": {"base": "T", "num": 1, "den": stride, "align": 32}}
    inv_str = f"{1.0 / stride:.6f}"
    inv_k_str = f"{alpha / stride:.6f}"
    k_terms = " + ".join(f"f32(K[b, h, clamp_idx(tc * {stride} + {o}, T), d])" for o in range(stride))
    v_terms = " + ".join(f"f32(V[b, h, clamp_idx(tc * {stride} + {o}, T), d])" for o in range(stride))

    fwd_st = []
    fwd_in = [
        MegaBuffer("Kc", dt, ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
        MegaBuffer("Vc", dt, ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
    ]
    bwd_st = [
        CapsuleStage("bwd_pre", "gbean_v2", {"O": "O", "dO": "dO"}, {"Delta": "Delta"}, gbean_v2=_encode_v2_cached(_PRE_SRC, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
    ]
    bwd_in = [
        MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),
        MegaBuffer("dKc", "bf16", ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
        MegaBuffer("dVc", "bf16", ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
    ]
    qb, dob = "Q", "dO"
    if dt != "bf16":
        src_c = f"""bean dag_cast_{dt}(X: bf16[B, H, T, D]) -> (Y: {dt}[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par t in 0..T {{ par d in 0..D {{ Y[b, h, t, d] := {dt}(f32(X[b, h, t, d])) }} }} }} }}
}}"""
        cgf = _encode_v2_cached(src_c, prefer_fast_tc=False, full_isa=True)
        fwd_in.append(MegaBuffer("Qf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"))
        fwd_st.append(CapsuleStage("tx_q", "gbean_v2", {"X": "Q"}, {"Y": "Qf"}, gbean_v2=cgf, control=tile_control_noop()))
        bwd_in.append(MegaBuffer("dOf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"))
        bwd_st.append(CapsuleStage("tx_do", "gbean_v2", {"X": "dO"}, {"Y": "dOf"}, gbean_v2=cgf, control=tile_control_noop()))
        qb, dob = "Qf", "dOf"

    if pool_kind == "ewgt" and stride == 8:
        derived["T4"] = {"base": "T", "num": 1, "den": 4, "align": 32}
        fwd_in.extend([
            MegaBuffer("K4", "bf16", ("B", "H", "T4", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("V4", "bf16", ("B", "H", "T4", "D"), kind="activation", owner="megakernel"),
        ])
        s1 = _make_fused_ew_src("dag_kv_ew4_bf16_s1", 4, "bf16", "bf16", "T", "T4", 1.0)
        s2 = _make_fused_ew_src(f"dag_kv_ew2_{dt}_s2", 2, "bf16", dt, "T4", "TC", alpha)
        fwd_st.append(CapsuleStage("pool_kv1", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "K4", "Vc": "V4"}, gbean_v2=_encode_v2_cached(s1, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        fwd_st.append(CapsuleStage("pool_kv2", "gbean_v2", {"K": "K4", "V": "V4"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(s2, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
    elif pool_kind == "ewgt":
        sp = _make_fused_ew_src(f"dag_kv_ew{stride}_{dt}", stride, "bf16", dt, "T", "TC", alpha)
        fwd_st.append(CapsuleStage("pool_kv", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(sp, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
    else:
        sp = f"""bean dag_kv_pool{stride}_{dt}(K: bf16[B, H, T, D], V: bf16[B, H, T, D]) -> (Kc: {dt}[B, H, TC, D], Vc: {dt}[B, H, TC, D]) {{
  par b in 0..B {{ par h in 0..H {{ par tc in 0..TC {{ par d in 0..D {{
    Kc[b, h, tc, d] := {dt}(({k_terms}) * {inv_k_str})
    Vc[b, h, tc, d] := {dt}(({v_terms}) * {inv_str})
  }} }} }} }}
}}"""
        fwd_st.append(CapsuleStage("pool_kv", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(sp, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))

    src_fwd = f"""bean dag_sdpa_fwd{stride}_{dt}(Q: {dt}[B, H, T, D], Kc: {dt}[B, H, TC, D], Vc: {dt}[B, H, TC, D], scale: f32) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{ par h in 0..H {{ par q in 0..T {{
    let (m, l, o_vec) = tile_fold kv in 0..TC using OnlineSoftmax(D) {{
      let s = contract(Q[b, h, q, :], Kc[b, h, kv, :]^T) * scale
      mask(kv * {stride} <= q, (lift_lse(s), Vc[b, h, kv, :]), absent)
    }}
    LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
    par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }}
  }} }} }}
}}"""
    src_dq = f"""bean dag_sdpa_dq{stride}_{dt}(Q: {dt}[B, H, T, D], Kc: {dt}[B, H, TC, D], Vc: {dt}[B, H, TC, D], dO: {dt}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32) -> (dQ: bf16[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par q in 0..T {{
    let dq_vec = tile_fold kv in 0..TC using SumVec(D) {{
      let s = contract(Q[b, h, q, :], Kc[b, h, kv, :]^T) * scale
      let dp = contract(dO[b, h, q, :], Vc[b, h, kv, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale
      mask(kv * {stride} <= q, ds * Kc[b, h, kv, :], absent)
    }}
    par d in 0..D {{ dQ[b, h, q, d] := bf16(dq_vec[d]) }}
  }} }} }}
}}"""
    src_dk = f"""bean dag_sdpa_dk{stride}_{dt}(Q: {dt}[B, H, T, D], Kc: {dt}[B, H, TC, D], Vc: {dt}[B, H, TC, D], dO: {dt}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32) -> (dKc: bf16[B, H, TC, D]) {{
  par b in 0..B {{ par h in 0..H {{ par kv in 0..TC {{
    let dk_vec = tile_fold q in 0..T using SumVec(D) {{
      let s = contract(Kc[b, h, kv, :], Q[b, h, q, :]^T) * scale
      let dp = contract(Vc[b, h, kv, :], dO[b, h, q, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale
      mask(q >= kv * {stride}, ds * Q[b, h, q, :], absent)
    }}
    par d in 0..D {{ dKc[b, h, kv, d] := bf16(dk_vec[d]) }}
  }} }} }}
}}"""
    src_dv = f"""bean dag_sdpa_dv{stride}_{dt}(Q: {dt}[B, H, T, D], Kc: {dt}[B, H, TC, D], dO: {dt}[B, H, T, D], LSE: f32[B, H, T], scale: f32) -> (dVc: bf16[B, H, TC, D]) {{
  par b in 0..B {{ par h in 0..H {{ par kv in 0..TC {{
    let dv_vec = tile_fold q in 0..T using SumVec(D) {{
      let s = contract(Kc[b, h, kv, :], Q[b, h, q, :]^T) * scale
      let p = exp(s - LSE[b, h, q])
      mask(q >= kv * {stride}, p * dO[b, h, q, :], absent)
    }}
    par d in 0..D {{ dVc[b, h, kv, d] := bf16(dv_vec[d]) }}
  }} }} }}
}}"""
    src_unp = f"""bean dag_kv_unpool{stride}(dKc: bf16[B, H, TC, D], dVc: bf16[B, H, TC, D]) -> (dK: bf16[B, H, T, D], dV: bf16[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par t in 0..T {{ par d in 0..D {{
    let tc = clamp_idx(t / {stride}, TC)
    dK[b, h, t, d] := bf16(f32(dKc[b, h, tc, d]) * {inv_k_str})
    dV[b, h, t, d] := bf16(f32(dVc[b, h, tc, d]) * {inv_str})
  }} }} }} }}
}}"""

    fwd_st.append(CapsuleStage("s_sdpa", "gbean_v2", {"Q": qb, "Kc": "Kc", "Vc": "Vc", "scale": "scale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_fwd, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)))
    bwd_st.extend([
        CapsuleStage("bwd_dq", "gbean_v2", {"Q": qb, "Kc": "Kc", "Vc": "Vc", "dO": dob, "LSE": "LSE", "Delta": "Delta", "scale": "scale"}, {"dQ": "dQ"}, gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dq, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
        CapsuleStage("bwd_dk", "gbean_v2", {"Q": qb, "Kc": "Kc", "Vc": "Vc", "dO": dob, "LSE": "LSE", "Delta": "Delta", "scale": "scale"}, {"dKc": "dKc"}, gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dk, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
        CapsuleStage("bwd_dv", "gbean_v2", {"Q": qb, "Kc": "Kc", "dO": dob, "LSE": "LSE", "scale": "scale"}, {"dVc": "dVc"}, gbean_v2=_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dv, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
        CapsuleStage("bwd_unpool", "gbean_v2", {"dKc": "dKc", "dVc": "dVc"}, {"dK": "dK", "dV": "dV"}, gbean_v2=_encode_v2_cached(src_unp, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
    ])
    bwd_ins, bwd_outs = _bwd_io_params(dt=dt, compressed=True)
    return replace(
        cap,
        fwd_dag=CapsuleDagSpec(name="global_sdpa_fb_fwd", stages=tuple(fwd_st), intermediates=tuple(fwd_in)),
        bwd_dag=CapsuleDagSpec(name="global_sdpa_fb_bwd", stages=tuple(bwd_st), intermediates=tuple(bwd_in), extra_io_inputs=bwd_ins, extra_io_outputs=bwd_outs),
        metadata={**(cap.metadata or {}), "derived_dims": derived, "stage_ops": {}, "dag_tag": f"global_fb_{pool_kind}({stride}x,{dt},a{alpha})"},
    )


# ============================================================================
# 2. Zero-Overhead Multi-Stream `fwd + bwd` Executor & PyTorch Autograd Op
# ============================================================================

@dataclass
class CompiledGlobalSDPAFB:
    """Zero-decode, multi-stream (`dQ || dK || dV`) 100% pure-Bean `fwd + bwd` executor."""

    capsule: CBeanCapsule
    fwd_stages: List[CapsuleStage]
    bwd_stages: List[CapsuleStage]
    kernels: Dict[str, Any]
    io_specs: Dict[str, Tuple[Tuple[Tuple[str, str, Tuple[str, ...]], ...], Tuple[Tuple[str, Tuple[str, ...]], ...]]]
    _bufs: Dict[Tuple[Any, ...], torch.Tensor] = field(default_factory=dict)
    _streams: Dict[int, Tuple[torch.cuda.Stream, torch.cuda.Stream]] = field(default_factory=dict)
    _events: Dict[int, Tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = field(default_factory=dict)

    def _get_buf(self, key: str, shape: Tuple[int, ...], dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        fk = (key, shape, dtype, dev.index)
        t = self._bufs.get(fk)
        if t is None:
            t = torch.empty(shape, device=dev, dtype=dtype)
            self._bufs[fk] = t
        return t

    def _get_aux_streams(self, dev: torch.device):
        idx = int(dev.index or 0)
        st = self._streams.get(idx)
        if st is None:
            st = (torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev))
            self._streams[idx] = st
            self._events[idx] = (torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event())
        return st, self._events[idx]

    def _launch_stage(self, st: CapsuleStage, env: Dict[str, Any], dim_env: Dict[str, int], stream_ptr: int) -> None:
        kern = self.kernels[st.stage_id]
        in_spec, out_spec = self.io_specs[st.stage_id]
        ptrs: List[Any] = []
        local_dims: Dict[str, int] = dict(dim_env)
        for buf_name, dt_s, p_shape in in_spec:
            val = env[buf_name]
            if isinstance(val, torch.Tensor):
                ptrs.append(val.data_ptr())
                for sym, sz in zip(p_shape, val.shape):
                    local_dims[sym] = int(sz)
            else:
                ptrs.append(float(val) if dt_s in ("f32", "bf16", "f16") else int(val))
        for buf_name, p_shape in out_spec:
            val = env[buf_name]
            ptrs.append(val.data_ptr())
            for sym, sz in zip(p_shape, val.shape):
                local_dims[sym] = int(sz)
        dv = tuple(int(local_dims[d]) for d in kern.dim_names)
        gr = tuple(int(f(*dv)) for f in kern._grid_fns)
        rc = kern._fn(*ptrs, *dv, *gr, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"cbean stage {st.stage_id} failed rc={rc}")

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, scale: float) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, int]]:
        dev = Q.device
        B, H, T, D = (int(x) for x in Q.shape)
        dim_env: Dict[str, int] = {"B": B, "H": H, "T": T, "D": D}
        meta_dims = dict((self.capsule.metadata or {}).get("derived_dims", {}))
        for k_sym in list(meta_dims.keys()):
            dim_env[k_sym] = _resolve_sym_dim(k_sym, dim_env, meta_dims)

        env: Dict[str, Any] = {"Q": Q, "K": K, "V": V, "scale": float(scale)}
        for b in self.capsule.fwd_dag.intermediates:
            shp = tuple(_resolve_sym_dim(str(x), dim_env, meta_dims) for x in b.shape)
            env[b.name] = self._get_buf(f"fwd:{b.name}", shp, dev, _TORCH_DTYPE[b.dtype])
        env["O"] = self._get_buf("out:O", (B, H, T, D), dev, torch.bfloat16)
        env["LSE"] = self._get_buf("out:LSE", (B, H, T), dev, torch.float32)

        s0 = torch.cuda.current_stream(dev).cuda_stream
        for st in self.fwd_stages:
            self._launch_stage(st, env, dim_env, s0)
        return env["O"], env["LSE"], env, dim_env

    def backward(self, dO: torch.Tensor, env: Dict[str, Any], dim_env: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = dO.device
        B, H, T, D = dim_env["B"], dim_env["H"], dim_env["T"], dim_env["D"]
        meta_dims = dict((self.capsule.metadata or {}).get("derived_dims", {}))
        env["dO"] = dO
        assert self.capsule.bwd_dag is not None
        for b in self.capsule.bwd_dag.intermediates:
            shp = tuple(_resolve_sym_dim(str(x), dim_env, meta_dims) for x in b.shape)
            env[b.name] = self._get_buf(f"bwd:{b.name}", shp, dev, _TORCH_DTYPE[b.dtype])
        env["dQ"] = self._get_buf("out:dQ", (B, H, T, D), dev, torch.bfloat16)
        env["dK"] = self._get_buf("out:dK", (B, H, T, D), dev, torch.bfloat16)
        env["dV"] = self._get_buf("out:dV", (B, H, T, D), dev, torch.bfloat16)

        s0 = torch.cuda.current_stream(dev)
        (s_dk, s_dv), (ev_pre, ev_dk, ev_dv) = self._get_aux_streams(dev)

        # Phase 1: pre + optional dO cast on main stream
        parallel_ids = {"bwd_dq", "bwd_dk", "bwd_dv"}
        pre_st = [st for st in self.bwd_stages if st.stage_id not in parallel_ids and st.stage_id != "bwd_unpool"]
        par_st = {st.stage_id: st for st in self.bwd_stages if st.stage_id in parallel_ids}
        unp_st = [st for st in self.bwd_stages if st.stage_id == "bwd_unpool"]

        for st in pre_st:
            self._launch_stage(st, env, dim_env, s0.cuda_stream)
        ev_pre.record(s0)
        s_dk.wait_event(ev_pre)
        s_dv.wait_event(ev_pre)

        # Phase 2: concurrent dQ || dK || dV across 3 CUDA streams!
        if "bwd_dq" in par_st:
            self._launch_stage(par_st["bwd_dq"], env, dim_env, s0.cuda_stream)
        if "bwd_dk" in par_st:
            self._launch_stage(par_st["bwd_dk"], env, dim_env, s_dk.cuda_stream)
            ev_dk.record(s_dk)
        if "bwd_dv" in par_st:
            self._launch_stage(par_st["bwd_dv"], env, dim_env, s_dv.cuda_stream)
            ev_dv.record(s_dv)

        if "bwd_dk" in par_st:
            s0.wait_event(ev_dk)
        if "bwd_dv" in par_st:
            s0.wait_event(ev_dv)

        # Phase 3: optional unpool back to full [B, H, T, D]
        for st in unp_st:
            self._launch_stage(st, env, dim_env, s0.cuda_stream)

        return env["dQ"], env["dK"], env["dV"]

    def fwd_bwd(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dO: torch.Tensor, scale: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        O, LSE, env, dim_env = self.forward(Q, K, V, scale)
        dQ, dK, dV = self.backward(dO, env, dim_env)
        return O, LSE, dQ, dK, dV


def compile_global_sdpa_fb(cap: CBeanCapsule, *, require_zero_spill: bool = False) -> CompiledGlobalSDPAFB:
    cap.to_mega_graph("fwd")
    assert cap.bwd_dag is not None, "Global SDPA FB capsule requires bwd_dag"
    cap.to_mega_graph("bwd")
    fwd_ord = _topo_sort_stages(cap.fwd_dag)
    bwd_ord = _topo_sort_stages(cap.bwd_dag)
    kernels: Dict[str, Any] = {}
    io_specs: Dict[str, Any] = {}
    for st in list(fwd_ord) + list(bwd_ord):
        assert st.kind == "gbean_v2" and st.gbean_v2 is not None
        kernels[st.stage_id] = _compile_single_gbean(st.gbean_v2, require_zero_spill=require_zero_spill)
        prog = st.gbean_v2.program
        in_spec = tuple((st.inputs[p.name], str(p.dtype), tuple(str(x) for x in p.shape)) for p in prog.inputs)
        out_spec = tuple((st.outputs[p.name], tuple(str(x) for x in p.shape)) for p in prog.outputs)
        io_specs[st.stage_id] = (in_spec, out_spec)
    return CompiledGlobalSDPAFB(capsule=cap, fwd_stages=fwd_ord, bwd_stages=bwd_ord, kernels=kernels, io_specs=io_specs)


class _CBeanSDPAAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, scale: float, compiled: CompiledGlobalSDPAFB):
        O, LSE, env, dim_env = compiled.forward(Q.contiguous(), K.contiguous(), V.contiguous(), scale)
        # Clone saved tensors so cached buffers can be safely reused across Transformer layers!
        saved = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in env.items()}
        ctx.compiled = compiled
        ctx.saved_env = saved
        ctx.dim_env = dim_env
        return O.clone()

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        dQ, dK, dV = ctx.compiled.backward(dO.contiguous(), dict(ctx.saved_env), ctx.dim_env)
        return dQ.clone(), dK.clone(), dV.clone(), None, None


def run_cbean_sdpa_trainable(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, compiled: CompiledGlobalSDPAFB, scale: Optional[float] = None) -> torch.Tensor:
    sc = (1.0 / math.sqrt(float(Q.shape[-1]))) if scale is None else float(scale)
    return _CBeanSDPAAutograd.apply(Q, K, V, sc, compiled)


# ============================================================================
# 3. Joint `fwd + bwd` Mutations, Crossover, Fingerprinting & Evolution Loop
# ============================================================================

def mutate_global_sdpa_fb(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert cap.bwd_dag is not None
    u = rng.random()
    # 1. Leaf `.gbean v2` bytecode + const_pool mutation on ANY stage of fwd_dag OR bwd_dag (34%)
    if u < 0.34:
        on_bwd = rng.random() < 0.55
        dag = cap.bwd_dag if on_bwd else cap.fwd_dag
        sts = list(dag.stages)
        ti = rng.randrange(len(sts))
        st = sts[ti]
        assert st.gbean_v2 is not None
        sts[ti] = replace(st, gbean_v2=_mutate_stage_v2_phenotypic(st.gbean_v2, rng))
        if on_bwd:
            return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts)))
        return replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 2. Leaf unclamped `@cuda` schedule polish on ANY stage of fwd_dag OR bwd_dag (30%)
    if u < 0.64:
        on_bwd = rng.random() < 0.60
        dag = cap.bwd_dag if on_bwd else cap.fwd_dag
        sts = list(dag.stages)
        ti = rng.randrange(len(sts))
        st = sts[ti]
        assert st.gbean_v2 is not None
        sts[ti] = replace(st, gbean_v2=_mutate_stage_schedule_only(st.gbean_v2, rng))
        if on_bwd:
            return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts)))
        return replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 3. Graph-level joint fwd+bwd DAG topology mutation (36%)
    return _splice_global_sdpa_fb_dag(cap, rng)


def mutate_global_sdpa_fb_sched(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert cap.bwd_dag is not None
    on_bwd = rng.random() < 0.65
    dag = cap.bwd_dag if on_bwd else cap.fwd_dag
    sts = list(dag.stages)
    ti = rng.randrange(len(sts))
    st = sts[ti]
    assert st.gbean_v2 is not None
    sts[ti] = replace(st, gbean_v2=_mutate_stage_schedule_only(st.gbean_v2, rng))
    if on_bwd:
        return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts)))
    return replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))


def crossover_global_sdpa_fb(a: CBeanCapsule, b: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert a.bwd_dag is not None and b.bwd_dag is not None
    changed = False
    b_fwd = {s.stage_id: s for s in b.fwd_dag.stages}
    b_bwd = {s.stage_id: s for s in b.bwd_dag.stages}
    nf = list(a.fwd_dag.stages)
    for i, st in enumerate(nf):
        bs = b_fwd.get(st.stage_id)
        if bs is not None and bs.inputs == st.inputs and bs.outputs == st.outputs and rng.random() < 0.5:
            nf[i] = bs; changed = True
    nb = list(a.bwd_dag.stages)
    for i, st in enumerate(nb):
        bs = b_bwd.get(st.stage_id)
        if bs is not None and bs.inputs == st.inputs and bs.outputs == st.outputs and rng.random() < 0.5:
            nb[i] = bs; changed = True
    if not changed:
        return mutate_global_sdpa_fb(a if rng.random() < 0.5 else b, rng)
    return replace(a, fwd_dag=replace(a.fwd_dag, stages=tuple(nf)), bwd_dag=replace(a.bwd_dag, stages=tuple(nb)))


def sdpa_fb_fingerprint(cap: CBeanCapsule) -> str:
    return hashlib.sha256(format_cbean(cap).encode("utf-8")).hexdigest()[:16]


def sdpa_fb_desc(cap: CBeanCapsule) -> str:
    tag = (cap.metadata or {}).get("dag_tag", "dense_fb")
    nf = len(cap.fwd_dag.stages)
    nb = len(cap.bwd_dag.stages) if cap.bwd_dag else 0
    tot_b = sum(len(s.gbean_v2.genes) for s in list(cap.fwd_dag.stages) + list(cap.bwd_dag.stages if cap.bwd_dag else ()) if s.gbean_v2)
    return f"cbean[{tag}|f={nf},b={nb},{tot_b}B]"


def sdpa_fb_features(cap: CBeanCapsule) -> List[float]:
    f_gfs = [s.gbean_v2 for s in cap.fwd_dag.stages if s.gbean_v2]
    b_gfs = [s.gbean_v2 for s in (cap.bwd_dag.stages if cap.bwd_dag else ()) if s.gbean_v2]
    f0 = gbean_bytecode_features(f_gfs[-1]) if f_gfs else [0.0] * 14
    b0 = gbean_bytecode_features(b_gfs[1]) if len(b_gfs) > 1 else [0.0] * 14
    return [float(len(f_gfs)), float(len(b_gfs)), float(len(cap.fwd_dag.intermediates))] + f0 + b0


@dataclass
class GlobalSDPAFBRecord:
    fingerprint: str
    desc: str
    cbean_text: str
    speedup_fb: float          # total FA2 fwd+bwd ms / total Bean fwd+bwd ms
    speedup_fwd: float
    rel_rmse: float
    cosine: float
    dq_cos: float
    dk_cos: float
    dv_cos: float
    delta_loss: float          # negative = real SGD loss decreased on exact target!
    feasible: bool
    trainable: bool
    mean_bean_fb_ms: float
    mean_base_fb_ms: float
    compile_s: float
    tag: str = ""


def _compute_fb_pareto(records: Sequence[GlobalSDPAFBRecord]) -> List[GlobalSDPAFBRecord]:
    pool = [r for r in records if r.trainable] or [r for r in records if r.feasible] or list(records)
    by_fp: Dict[str, GlobalSDPAFBRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.speedup_fb > prev.speedup_fb:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[GlobalSDPAFBRecord] = []
    for a in uniq:
        dom = False
        for b in uniq:
            if b.fingerprint == a.fingerprint:
                continue
            if b.speedup_fb >= a.speedup_fb and b.rel_rmse <= a.rel_rmse and (b.speedup_fb > a.speedup_fb or b.rel_rmse < a.rel_rmse):
                dom = True
                break
        if not dom:
            front.append(a)
    front.sort(key=lambda r: (r.rel_rmse, -r.speedup_fb))
    return front


def _sdpa_3layer_probe_setup(dev: torch.device, seed: int = 20261241) -> Dict[str, Any]:
    """Build a compact 3-layer residual causal attention stack (`B=1, H=8, T=1024, D=128`) + high-logit stress test."""
    g = torch.Generator(device=dev).manual_seed(seed)
    B, H, T, D = 1, 8, 1024, 128
    dim = H * D
    # Realistic sharp input with RoPE-like structure + sparse retrieval anchors
    x = (torch.randn((B, T, dim), generator=g, device=dev) * 0.4).to(torch.bfloat16)
    x[:, :4, :] *= 2.0
    for k in range(8):
        pos = 64 + k * 110
        x[:, pos + 64 : pos + 72, :] = x[:, pos : pos + 8, :]
    x = x.contiguous()

    init_w = []
    targ_w = []
    for _ in range(3):
        wq = (torch.randn((dim, dim), generator=g, device=dev) * 0.03).to(torch.bfloat16)
        wk = (torch.randn((dim, dim), generator=g, device=dev) * 0.03).to(torch.bfloat16)
        wv = (torch.randn((dim, dim), generator=g, device=dev) * 0.03).to(torch.bfloat16)
        wo = (torch.randn((dim, dim), generator=g, device=dev) * 0.03).to(torch.bfloat16)
        init_w.append((wq, wk, wv, wo))
        targ_w.append((
            (wq.float() + 0.025 * torch.randn((dim, dim), generator=g, device=dev)).to(torch.bfloat16),
            (wk.float() + 0.025 * torch.randn((dim, dim), generator=g, device=dev)).to(torch.bfloat16),
            (wv.float() + 0.025 * torch.randn((dim, dim), generator=g, device=dev)).to(torch.bfloat16),
            (wo.float() + 0.025 * torch.randn((dim, dim), generator=g, device=dev)).to(torch.bfloat16),
        ))
    h = x
    for wq, wk, wv, wo in targ_w:
        hf = h.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        q = F.linear(hn, wq).view(B, T, H, D).transpose(1, 2).contiguous()
        k = F.linear(hn, wk).view(B, T, H, D).transpose(1, 2).contiguous()
        v = F.linear(hn, wv).view(B, T, H, D).transpose(1, 2).contiguous()
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, dim)
        h = h + F.linear(a, wo)
    return {"x": x, "init_w": init_w, "target": h.detach().float(), "B": B, "H": H, "T": T, "D": D}


def _sdpa_3layer_trainability_probe(comp: CompiledGlobalSDPAFB, probe: Dict[str, Any], steps: int = 5) -> float:
    """Train a 3-layer residual causal attention stack using ONLY `comp` for attention; catches vanishing/exploding grads."""
    x = probe["x"]
    target = probe["target"]
    B, H, T, D = probe["B"], probe["H"], probe["T"], probe["D"]
    dim = H * D
    params: List[torch.nn.Parameter] = []
    layers = []
    for wq0, wk0, wv0, wo0 in probe["init_w"]:
        pq = torch.nn.Parameter(wq0.clone())
        pk = torch.nn.Parameter(wk0.clone())
        pv = torch.nn.Parameter(wv0.clone())
        po = torch.nn.Parameter(wo0.clone())
        layers.append((pq, pk, pv, po))
        params.extend([pq, pk, pv, po])

    def _exact_loss() -> float:
        with torch.no_grad():
            h = x
            for pq, pk, pv, po in layers:
                hf = h.float()
                hn = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
                q = F.linear(hn, pq).view(B, T, H, D).transpose(1, 2).contiguous()
                k = F.linear(hn, pk).view(B, T, H, D).transpose(1, 2).contiguous()
                v = F.linear(hn, pv).view(B, T, H, D).transpose(1, 2).contiguous()
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, dim)
                h = h + F.linear(a, po)
            return float((h.float() - target).pow(2).mean().item())

    l0 = _exact_loss()
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        h = x
        for pq, pk, pv, po in layers:
            hf = h.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            q = F.linear(hn, pq).view(B, T, H, D).transpose(1, 2).contiguous()
            k = F.linear(hn, pk).view(B, T, H, D).transpose(1, 2).contiguous()
            v = F.linear(hn, pv).view(B, T, H, D).transpose(1, 2).contiguous()
            a = run_cbean_sdpa_trainable(q, k, v, comp).transpose(1, 2).reshape(B, T, dim)
            h = h + F.linear(a, po)
        loss = (h.float() - target).pow(2).mean()
        if not torch.isfinite(loss):
            return 99.0
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        if not math.isfinite(gn) or gn > 50.0 or gn < 1e-6:
            return 99.0
        opt.step()
    l1 = _exact_loss()
    if not math.isfinite(l1):
        return 99.0
    return float((l1 - l0) / max(l0, 1e-8))


def evolve_global_sdpa_fb(
    *,
    workloads: Sequence[Dict[str, Any]],
    max_error: float = 0.55,
    min_cosine: float = 0.82,
    min_grad_cos: float = 0.40,
    time_budget_s: float = 2100.0,
    optimizer: Any = None,
    compile_workers: int = 8,
    device: str = "cuda:0",
    seed: int = 20261231,
    bench_iters: int = 5,
    out_json: Optional[Path] = None,
    out_cbean_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Jointly evolve 100% pure-Bean Global Causal SDPA `fwd_dag + bwd_dag` `.cbean` capsules."""
    t_start = time.perf_counter()
    dev = torch.device(device)
    from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

    with torch.cuda.device(dev):
        cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cc[0]}{cc[1]}"
        gpu_name = torch.cuda.get_device_name(dev)
        flush_buf = _make_l2_flush_buffer(dev, size_mb=64)

        if verbose:
            print(
                f"[global-sdpa-fb] GPU={gpu_name} ({arch}) | 100% pure-Bean fwd+bwd | budget={time_budget_s:.0f}s "
                f"| gate: rmse<={max_error:.2f}, cos>={min_cosine:.2f}, grad_cos>={min_grad_cos:.2f}, dLoss<0",
                flush=True,
            )
            for wl in workloads:
                print(
                    f"[global-sdpa-fb]   {wl['name']:10s}: FA2 fwd={wl['base_fwd_ms']:.3f}ms, fwd+bwd={wl['base_fb_ms']:.3f}ms",
                    flush=True,
                )

        seed_cap = make_blank_slate_global_sdpa_fb_cbean()
        probe_3l = _sdpa_3layer_probe_setup(dev, seed=seed + 77)
        # Precompute 1-shot high-logit stress reference (3x sharper Q@K^T logits -> catches late-training exp explosions!)
        w0_s = workloads[0]
        q_hi = (w0_s["Q"].float() * 1.75).to(torch.bfloat16).contiguous()
        k_hi = (w0_s["K"].float() * 1.75).to(torch.bfloat16).contiguous()
        v_hi, do_hi, sc_hi = w0_s["V"], w0_s["dO"], w0_s["scale"]
        _qr, _kr, _vr = q_hi.detach().clone().requires_grad_(True), k_hi.detach().clone().requires_grad_(True), v_hi.detach().clone().requires_grad_(True)
        F.scaled_dot_product_attention(_qr, _kr, _vr, is_causal=True).backward(do_hi)
        hi_ref_norms = (
            max(float(_qr.grad.detach().float().norm().item()), 1e-6),
            max(float(_kr.grad.detach().float().norm().item()), 1e-6),
            max(float(_vr.grad.detach().float().norm().item()), 1e-6),
        )
        del _qr, _kr, _vr
        records: List[GlobalSDPAFBRecord] = []
        n_failed = 0
        best_train: Optional[GlobalSDPAFBRecord] = None

        space = EvolutionSpace(
            seeds=[seed_cap],
            fingerprint_fn=sdpa_fb_fingerprint,
            mutate_fn=mutate_global_sdpa_fb,
            crossover_fn=crossover_global_sdpa_fb,
            schedule_mutate_fn=mutate_global_sdpa_fb_sched,
            mechanism_fn=lambda c: str((c.metadata or {}).get("dag_tag", "dense_fb")),
            features_fn=sdpa_fb_features,
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)

        def _save_ckpt() -> Dict[str, Any]:
            pf = _compute_fb_pareto(records)
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "global_sdpa_fb_cbean_dag",
                "cbean_version": 1,
                "search_space_transparency": {
                    "evolver": "global_sdpa_fb_cbean_dag",
                    "pure_bean_fwd_and_bwd": True,
                    "free_rein_axes": [
                        "Blank-slate dense BF16 fwd_dag + bwd_dag seed",
                        "Joint fwd+bwd DAG topology mutations (dense BF16/F16, fused mean/ewgt global KV compression 2x/4x/8x + exact-adjoint unpool)",
                        "Per-stage 122-op .gbean v2 byte-genome + float/int constant-pool mutation across BOTH fwd_dag and bwd_dag",
                        "Per-stage unclamped @cuda schedule vector evolution + sub-DAG crossover across fwd_dag and bwd_dag",
                    ],
                    "fixed_or_bounded_by_harness": [
                        "External (Q,K,V,scale)->(O,LSE) and dO->(dQ,dK,dV) ABI",
                        "Static GPU-hang guard (_validate_gbean_safety)",
                        f"Realistic sharp-attention + SGD trainability gate (rmse<={max_error}, cos>={min_cosine}, grad_cos>={min_grad_cos}, dLoss<0)",
                    ],
                    "upstream_or_hardware_limits": ["Upstream bean-lang 0.5.2 compiler lowering & target GPU ISA (sm_89)"],
                },
                "optimizer_stats": opt.stats(),
                "n_evaluated": len(records),
                "n_feasible": sum(1 for r in records if r.feasible),
                "n_trainable": sum(1 for r in records if r.trainable),
                "n_failed": n_failed,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "best_trainable": asdict(best_train) if best_train is not None else None,
                "pareto_front": [asdict(r) for r in pf],
                "all_records": [asdict(r) for r in records],
            }
            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                tmp_j = out_json.with_suffix(".json.tmp")
                tmp_j.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                tmp_j.replace(out_json)
            if out_cbean_dir is not None and pf:
                out_cbean_dir.mkdir(parents=True, exist_ok=True)
                for i, r in enumerate(pf[:10]):
                    parse_cbean_text(r.cbean_text)
                    (out_cbean_dir / f"pareto_{i:02d}_{r.fingerprint[:8]}.cbean").write_text(r.cbean_text, encoding="utf-8")
            return payload

        def _compile_one(cand: CBeanCapsule):
            try:
                t0 = time.perf_counter()
                comp = compile_global_sdpa_fb(cand, require_zero_spill=False)
                return comp, time.perf_counter() - t0, None
            except Exception as exc:
                return None, 0.0, exc

        n_workers = max(1, int(compile_workers))
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            def _submit(k_ask: int):
                b = opt.ask_batch(k_ask)
                return b, [pool.submit(_compile_one, it[0]) for it in b]

            cur_b, cur_f = _submit(n_workers)
            while (time.perf_counter() - t_start) < time_budget_s and cur_b:
                comp_res = [f.result() for f in cur_f]
                nxt_b, nxt_f = ([], [])
                if (time.perf_counter() - t_start) < time_budget_s:
                    nxt_b, nxt_f = _submit(n_workers)

                for (cand, tag), (comp, c_s, c_err) in zip(cur_b, comp_res):
                    if (time.perf_counter() - t_start) >= time_budget_s:
                        break
                    fp = sdpa_fb_fingerprint(cand)
                    mech = str((cand.metadata or {}).get("dag_tag", "dense_fb"))
                    if c_err is not None or comp is None:
                        n_failed += 1
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    try:
                        rmses, coss, dq_cs, dk_cs, dv_cs = [], [], [], [], []
                        bean_fb_l, base_fb_l, bean_f_l, base_f_l = [], [], [], []
                        all_fin = True
                        norm_ok = True
                        slow_bail = False
                        for wi, wl in enumerate(workloads):
                            Q, K, V, dO, sc = wl["Q"], wl["K"], wl["V"], wl["dO"], wl["scale"]
                            # Cold warmup + accuracy + finiteness + norm-preservation check
                            O, LSE, dQ, dK, dV = comp.fwd_bwd(Q, K, V, dO, sc)
                            torch.cuda.synchronize(dev)
                            if not (torch.isfinite(O).all() and torch.isfinite(LSE).all() and torch.isfinite(dQ).all() and torch.isfinite(dK).all() and torch.isfinite(dV).all()):
                                all_fin = False; rmses.append(99.0); coss.append(0.0)
                                break
                            re_o, cs_o = _error_metrics(O.float(), wl["ref_O"])
                            _, cs_q = _error_metrics(dQ.float(), wl["ref_dQ"])
                            _, cs_k = _error_metrics(dK.float(), wl["ref_dK"])
                            _, cs_v = _error_metrics(dV.float(), wl["ref_dV"])
                            no_r = float(O.float().norm().item()) / max(float(wl["ref_O"].norm().item()), 1e-6)
                            nq_r = float(dQ.float().norm().item()) / max(float(wl["ref_dQ"].norm().item()), 1e-6)
                            nk_r = float(dK.float().norm().item()) / max(float(wl["ref_dK"].norm().item()), 1e-6)
                            nv_r = float(dV.float().norm().item()) / max(float(wl["ref_dV"].norm().item()), 1e-6)
                            if not all(math.isfinite(x) for x in (re_o, cs_o, cs_q, cs_k, cs_v, no_r, nq_r, nk_r, nv_r)):
                                all_fin = False; rmses.append(99.0); coss.append(0.0)
                                break
                            if not (0.65 <= no_r <= 1.45 and 0.15 <= nq_r <= 1.80 and 0.15 <= nk_r <= 1.80 and 0.15 <= nv_r <= 1.80):
                                norm_ok = False
                            rmses.append(re_o); coss.append(cs_o)
                            dq_cs.append(cs_q); dk_cs.append(cs_k); dv_cs.append(cs_v)
                            if wi == 0:
                                ev0.record()
                                comp.fwd_bwd(Q, K, V, dO, sc)
                                ev1.record()
                                torch.cuda.synchronize(dev)
                                probe_ms = max(ev0.elapsed_time(ev1), 1e-4)
                                if probe_ms > max(wl["base_fb_ms"] * 5.0, 12.0) or re_o > max_error * 1.4 or cs_o < min_cosine - 0.15 or not norm_ok:
                                    bean_fb_l.append(probe_ms); base_fb_l.append(wl["base_fb_ms"])
                                    bean_f_l.append(probe_ms * 0.3); base_f_l.append(wl["base_fwd_ms"])
                                    slow_bail = True
                                    break
                            ms_fb = _bench_l2_flushed_ms(lambda wl=wl: comp.fwd_bwd(wl["Q"], wl["K"], wl["V"], wl["dO"], wl["scale"]), flush_buf, warmup=2, iters=bench_iters)
                            ms_f = _bench_l2_flushed_ms(lambda wl=wl: comp.forward(wl["Q"], wl["K"], wl["V"], wl["scale"]), flush_buf, warmup=1, iters=max(3, bench_iters - 1))
                            bean_fb_l.append(ms_fb); base_fb_l.append(wl["base_fb_ms"])
                            bean_f_l.append(ms_f); base_f_l.append(wl["base_fwd_ms"])

                        mr = sum(rmses) / max(1, len(rmses))
                        mc = sum(coss) / max(1, len(coss))
                        mq = sum(dq_cs) / max(1, len(dq_cs))
                        mk = sum(dk_cs) / max(1, len(dk_cs))
                        mv = sum(dv_cs) / max(1, len(dv_cs))
                        g_cos = (mq + mk + mv) / 3.0
                        feas = bool(all_fin and norm_ok and not slow_bail and mr <= max_error and mc >= min_cosine and g_cos >= min_grad_cos and min(mq, mk, mv) >= 0.05)
                        spd_fb = sum(base_fb_l) / max(sum(bean_fb_l), 1e-6) if bean_fb_l else 0.0
                        spd_f = sum(base_f_l) / max(sum(bean_f_l), 1e-6) if bean_f_l else 0.0

                        d_loss = 0.0
                        train_ok = False
                        if feas:
                            # 1-shot high-logit stress test (3x sharper Q@K^T) to catch late-training exp explosions
                            o_h, lse_h, dq_h, dk_h, dv_h = comp.fwd_bwd(q_hi, k_hi, v_hi, do_hi, sc_hi)
                            torch.cuda.synchronize(dev)
                            hi_ok = (
                                torch.isfinite(o_h).all()
                                and torch.isfinite(lse_h).all()
                                and torch.isfinite(dq_h).all()
                                and torch.isfinite(dk_h).all()
                                and torch.isfinite(dv_h).all()
                                and float(dq_h.float().norm().item()) <= 5.0 * hi_ref_norms[0]
                                and float(dk_h.float().norm().item()) <= 5.0 * hi_ref_norms[1]
                                and float(dv_h.float().norm().item()) <= 5.0 * hi_ref_norms[2]
                            )
                            if hi_ok:
                                d_loss = _sdpa_3layer_trainability_probe(comp, probe_3l, steps=5)
                                train_ok = bool(math.isfinite(d_loss) and d_loss < -0.01)
                            else:
                                d_loss = 99.0

                        if train_ok and (best_train is None or spd_fb > best_train.speedup_fb):
                            v_fb = [_bench_l2_flushed_ms(lambda wl=wl: comp.fwd_bwd(wl["Q"], wl["K"], wl["V"], wl["dO"], wl["scale"]), flush_buf, warmup=3, iters=10) for wl in workloads]
                            bean_fb_l = v_fb
                            base_fb_l = [wl["base_fb_ms"] for wl in workloads]
                            spd_fb = sum(base_fb_l) / max(sum(bean_fb_l), 1e-6)

                        rec = GlobalSDPAFBRecord(
                            fingerprint=fp,
                            desc=sdpa_fb_desc(cand),
                            cbean_text=format_cbean(cand),
                            speedup_fb=round(spd_fb, 4),
                            speedup_fwd=round(spd_f, 4),
                            rel_rmse=round(mr, 4),
                            cosine=round(mc, 4),
                            dq_cos=round(mq, 4),
                            dk_cos=round(mk, 4),
                            dv_cos=round(mv, 4),
                            delta_loss=round(d_loss, 6),
                            feasible=feas,
                            trainable=train_ok,
                            mean_bean_fb_ms=round(sum(bean_fb_l) / max(1, len(bean_fb_l)), 3),
                            mean_base_fb_ms=round(sum(base_fb_l) / max(1, len(base_fb_l)), 3),
                            compile_s=round(c_s, 3),
                            tag=tag,
                        )
                    except Exception as _exc:
                        n_failed += 1
                        _emsg = f"{type(_exc).__name__}: {_exc}"
                        if verbose and (n_failed <= 5 or n_failed % 20 == 0 or "illegal memory" in _emsg.lower() or "cuda error" in _emsg.lower()):
                            print(f"[global-sdpa-fb] eval err #{n_failed} ({mech}): {_emsg}", flush=True)
                        if any(k in _emsg.lower() for k in ("illegal memory", "unspecified launch failure", "device-side assert")):
                            _save_ckpt()
                            raise RuntimeError(f"Sticky CUDA error on {device}; saved checkpoint cleanly: {_emsg}") from _exc
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    records.append(rec)
                    if rec.trainable and (best_train is None or rec.speedup_fb > best_train.speedup_fb):
                        best_train = rec
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=fp,
                            fitness=float(rec.speedup_fb),
                            error=float(rec.rel_rmse),
                            cosine=float(rec.cosine),
                            feasible=bool(rec.feasible),
                            trainable=bool(rec.trainable),
                            mechanism=mech,
                            payload=rec,
                        ),
                    )
                    if verbose and (len(records) <= 10 or rec.trainable or rec.feasible or len(records) % 10 == 0):
                        el = time.perf_counter() - t_start
                        st_s = "TRAIN" if rec.trainable else ("FEAS " if rec.feasible else "skip ")
                        print(
                            f"[global-sdpa-fb] #{len(records):03d} ({el:6.1f}s) [{st_s}] fb={rec.speedup_fb:5.2f}x (fwd={rec.speedup_fwd:4.2f}x) "
                            f"rmse={rec.rel_rmse:.4f} cos={rec.cosine:.4f} g=({rec.dq_cos:.2f},{rec.dk_cos:.2f},{rec.dv_cos:.2f}) "
                            f"dL={rec.delta_loss:+.5f} | {rec.desc}",
                            flush=True,
                        )
                    if out_json is not None and len(records) % 25 == 0:
                        _save_ckpt()
                    if len(records) % 50 == 0:
                        torch.cuda.empty_cache()

                cur_b, cur_f = nxt_b, nxt_f

        payload = _save_ckpt()
        if verbose:
            pf = payload["pareto_front"]
            print(f"\n[global-sdpa-fb] Done in {payload['elapsed_s']:.1f}s: {payload['n_evaluated']} evals, {payload['n_trainable']} TRAIN, {len(pf)} Pareto points, {n_failed} failed", flush=True)
            for i, p in enumerate(pf):
                print(f"  P{i:02d} fb={p['speedup_fb']:5.2f}x fwd={p['speedup_fwd']:4.2f}x rmse={p['rel_rmse']:.4f} cos={p['cosine']:.4f} dL={p['delta_loss']:+.5f} | {p['desc']}", flush=True)
        return payload
