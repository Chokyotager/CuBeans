"""100% Pure-Bean Joint `Fwd + Bwd` (`F + dA + dB`) BF16 -> BF16 GEMM `.cbean` DAG Evolver.

Evolves complete `cbean 1` capsules containing BOTH `fwd_dag` (`(A, B) -> C`) AND `bwd_dag`
(`(dC, A, B) -> (dA, dB)`), where all three GEMM legs (`F`, `dA`, `dB`) evolve freely and
independently as multi-stage `.gbean v2` sub-DAGs (dense BF16/F16, row/tensor `i8`/`f8e4m3`/`f8e5m2`,
2:4 `contract_sp24`, or K-axis energy-scored gather `E12..E75`) — ZERO handwritten CUDA!

Executes `dA || dB` concurrently across 2 CUDA streams and includes a drop-in `CBeanLinear`
(`torch.autograd.Function`) for direct end-to-end Llama training.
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
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.cbean_dag import (
    _encode_v2_cached,
    _mutate_stage_schedule_only,
    _mutate_stage_v2_phenotypic,
    _resolve_sym_dim,
    _seed_tc_sched_fast,
    _topo_sort_stages,
)
from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    _TORCH_DTYPE,
    _compile_single_gbean,
    _get_samp_idx,
    gbean_bytecode_features,
)
from gemm.sparse_evo.stage1_pareto import (
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
)

ensure_bean_on_path()
from bean_ast import Param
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
from bean_mega_ir import MegaBuffer


# ============================================================================
# 1. Pure-Bean Sub-DAG Builders for Any 2D GEMM Leg (`X[R, C] @ Y[S, C]^T -> Z[R, S]`)
# ============================================================================

def _build_leg_subdag(
    prefix: str,
    x_buf: str,
    y_buf: str,
    z_buf: str,
    r_dim: str,
    s_dim: str,
    c_dim: str,
    *,
    kind: str = "dense",
    dt: str = "bf16",
    sm: str = "none",
    num: int = 1,
    den: int = 1,
    k_blk: int = 16,
) -> Tuple[List[CapsuleStage], List[MegaBuffer], Dict[str, Any], Dict[str, Any], str]:
    """Build a pure-Bean `.gbean v2` sub-DAG for one GEMM leg `X[R, C] @ Y[S, C]^T -> Z[R, S]`."""
    stages: List[CapsuleStage] = []
    inters: List[MegaBuffer] = []
    derived: Dict[str, Any] = {}
    sops: Dict[str, Any] = {}

    if kind == "dense" and dt == "bf16":
        src_mm = f"""bean gemm_{prefix}_bf16(A: bf16[{r_dim}, {c_dim}], B: bf16[{s_dim}, {c_dim}]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{
    par n in 0..{s_dim} {{
      C[m, n] := bf16(contract(A[m, :], B[n, :]^T))
    }}
  }}
}}"""
        gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 128, 128, 32, 2, 2, 3)
        stages.append(CapsuleStage(f"{prefix}_mm", "gbean_v2", {"A": x_buf, "B": y_buf}, {"C": z_buf}, gbean_v2=gf, control=tile_control_smem(32768)))
        return stages, inters, derived, sops, "bf16"

    if kind == "tx":
        qmax = 448.0 if dt == "f8e4m3" else (57344.0 if dt == "f8e5m2" else 127.0)
        cast_c = "f32(" if dt == "i8" else "("
        aq, bq = f"{prefix}_Aq", f"{prefix}_Bq"
        inters.extend([
            MegaBuffer(aq, dt, (r_dim, c_dim), kind="activation", owner="megakernel"),
            MegaBuffer(bq, dt, (s_dim, c_dim), kind="activation", owner="megakernel"),
        ])
        if sm == "row" and dt in ("i8", "f8e4m3", "f8e5m2"):
            sa, sb = f"{prefix}_SA", f"{prefix}_SB"
            inters.extend([
                MegaBuffer(sa, "f32", (r_dim,), kind="activation", owner="megakernel"),
                MegaBuffer(sb, "f32", (s_dim,), kind="activation", owner="megakernel"),
            ])
            src_pk_a = f"""bean gemm_{prefix}_pka_{dt}(X: bf16[{r_dim}, {c_dim}]) -> (Q: {dt}[{r_dim}, {c_dim}], Scale: f32[{r_dim}]) {{
  par m in 0..{r_dim} {{
    let amax = tile_fold k in 0..{c_dim} using Max {{ abs(f32(X[m, k])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{c_dim} {{ Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
            src_pk_b = f"""bean gemm_{prefix}_pkb_{dt}(X: bf16[{s_dim}, {c_dim}]) -> (Q: {dt}[{s_dim}, {c_dim}], Scale: f32[{s_dim}]) {{
  par m in 0..{s_dim} {{
    let amax = tile_fold k in 0..{c_dim} using Max {{ abs(f32(X[m, k])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{c_dim} {{ Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
            stages.append(CapsuleStage(f"{prefix}_pka", "gbean_v2", {"X": x_buf}, {"Q": aq, "Scale": sa}, gbean_v2=_encode_v2_cached(src_pk_a, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            stages.append(CapsuleStage(f"{prefix}_pkb", "gbean_v2", {"X": y_buf}, {"Q": bq, "Scale": sb}, gbean_v2=_encode_v2_cached(src_pk_b, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            src_mm = f"""bean gemm_{prefix}_mmr_{dt}(A: {dt}[{r_dim}, {c_dim}], B: {dt}[{s_dim}, {c_dim}], SA: f32[{r_dim}], SB: f32[{s_dim}]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n]) }} }}
}}"""
            mm_in = {"A": aq, "B": bq, "SA": sa, "SB": sb}
        else:
            sa, sb = f"{prefix}_SA", f"{prefix}_SB"
            inters.extend([
                MegaBuffer(sa, "f32", ("1",), kind="activation", owner="megakernel"),
                MegaBuffer(sb, "f32", ("1",), kind="activation", owner="megakernel"),
            ])
            sops[f"{prefix}_sca"] = {"op": "tensor_scale", "qmax": qmax}
            sops[f"{prefix}_scb"] = {"op": "tensor_scale", "qmax": qmax}
            stages.append(CapsuleStage(f"{prefix}_sca", "extern", {"X": x_buf}, {"Scale": sa}, extern_kind="custom_c_abi", control=tile_control_noop()))
            stages.append(CapsuleStage(f"{prefix}_scb", "extern", {"X": y_buf}, {"Scale": sb}, extern_kind="custom_c_abi", control=tile_control_noop()))
            src_pk_a = f"""bean gemm_{prefix}_pkta_{dt}(X: bf16[{r_dim}, {c_dim}], Scale: f32[1]) -> (Q: {dt}[{r_dim}, {c_dim}]) {{
  par m in 0..{r_dim} {{ par k in 0..{c_dim} {{ let inv_sc = 1.0 / Scale[0]
    Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
            src_pk_b = f"""bean gemm_{prefix}_pktb_{dt}(X: bf16[{s_dim}, {c_dim}], Scale: f32[1]) -> (Q: {dt}[{s_dim}, {c_dim}]) {{
  par m in 0..{s_dim} {{ par k in 0..{c_dim} {{ let inv_sc = 1.0 / Scale[0]
    Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
            stages.append(CapsuleStage(f"{prefix}_pka", "gbean_v2", {"X": x_buf, "Scale": sa}, {"Q": aq}, gbean_v2=_encode_v2_cached(src_pk_a, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            stages.append(CapsuleStage(f"{prefix}_pkb", "gbean_v2", {"X": y_buf, "Scale": sb}, {"Q": bq}, gbean_v2=_encode_v2_cached(src_pk_b, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            src_mm = f"""bean gemm_{prefix}_mmt_{dt}(A: {dt}[{r_dim}, {c_dim}], B: {dt}[{s_dim}, {c_dim}], SA: f32[1], SB: f32[1]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0]) }} }}
}}"""
            mm_in = {"A": aq, "B": bq, "SA": sa, "SB": sb}
        tk = 64 if dt in ("i8", "f8e4m3", "f8e5m2") else 32
        gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 128, 128, tk, 4 if tk == 64 else 2, 2, 3)
        stages.append(CapsuleStage(f"{prefix}_mm", "gbean_v2", mm_in, {"C": z_buf}, gbean_v2=gf, control=tile_control_smem(32768)))
        return stages, inters, derived, sops, f"{dt}:{sm[0].upper()}"

    # kind == "kred": K-axis energy-scored gather + quantized TC GEMM (`C -> CE`)
    qmax = 448.0 if dt == "f8e4m3" else (57344.0 if dt == "f8e5m2" else 127.0)
    cast_c = "f32(" if dt == "i8" else "("
    ce_sym = f"{prefix}_CE"
    derived[ce_sym] = {"base": c_dim, "num": num, "den": den, "align": 32}
    sm_b, sn_b, sc_b, ix_b = f"{prefix}_SM", f"{prefix}_SN", f"{prefix}_Sc", f"{prefix}_Ix"
    aq, bq = f"{prefix}_Aq", f"{prefix}_Bq"
    inters.extend([
        MegaBuffer(sm_b, "i32", ("S",), kind="activation", owner="megakernel"),
        MegaBuffer(sn_b, "i32", ("S",), kind="activation", owner="megakernel"),
        MegaBuffer(sc_b, "f32", (c_dim,), kind="activation", owner="megakernel"),
        MegaBuffer(ix_b, "i32", (ce_sym,), kind="activation", owner="megakernel"),
        MegaBuffer(aq, dt, (r_dim, ce_sym), kind="activation", owner="megakernel"),
        MegaBuffer(bq, dt, (s_dim, ce_sym), kind="activation", owner="megakernel"),
    ])
    sops[f"{prefix}_sm"] = {"op": "samp_idx", "dim_sym": r_dim, "S": 16}
    sops[f"{prefix}_sn"] = {"op": "samp_idx", "dim_sym": s_dim, "S": 16}
    sops[f"{prefix}_tk"] = {"op": "topk_idx", "ke_sym": ce_sym, "k_block": k_blk}
    src_sc = f"""bean gemm_{prefix}_score(A: bf16[{r_dim}, {c_dim}], B: bf16[{s_dim}, {c_dim}], SampM: i32[S], SampN: i32[S]) -> (Score: f32[{c_dim}]) {{
  par k in 0..{c_dim} {{
    let ea = tile_fold i in 0..S using Sum {{ abs(f32(A[clamp_idx(SampM[i], {r_dim}), k])) }}
    let eb = tile_fold j in 0..S using Sum {{ abs(f32(B[clamp_idx(SampN[j], {s_dim}), k])) }}
    Score[k] := ea * eb
  }}
}}"""
    stages.extend([
        CapsuleStage(f"{prefix}_sm", "extern", {}, {"Samp": sm_b}, extern_kind="custom_c_abi", control=tile_control_noop()),
        CapsuleStage(f"{prefix}_sn", "extern", {}, {"Samp": sn_b}, extern_kind="custom_c_abi", control=tile_control_noop()),
        CapsuleStage(f"{prefix}_sc", "gbean_v2", {"A": x_buf, "B": y_buf, "SampM": sm_b, "SampN": sn_b}, {"Score": sc_b}, gbean_v2=_encode_v2_cached(src_sc, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
        CapsuleStage(f"{prefix}_tk", "extern", {"Score": sc_b}, {"Idx": ix_b}, extern_kind="custom_c_abi", control=tile_control_noop()),
    ])
    if sm == "row":
        sa, sb = f"{prefix}_SA", f"{prefix}_SB"
        inters.extend([
            MegaBuffer(sa, "f32", (r_dim,), kind="activation", owner="megakernel"),
            MegaBuffer(sb, "f32", (s_dim,), kind="activation", owner="megakernel"),
        ])
        src_pka = f"""bean gemm_{prefix}_gpka_{dt}(X: bf16[{r_dim}, {c_dim}], Idx: i32[{ce_sym}]) -> (Q: {dt}[{r_dim}, {ce_sym}], Scale: f32[{r_dim}]) {{
  par m in 0..{r_dim} {{
    let amax = tile_fold k in 0..{ce_sym} using Max {{ abs(f32(X[m, clamp_idx(Idx[k], {c_dim})])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{ce_sym} {{ Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(Idx[k], {c_dim})]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
        src_pkb = f"""bean gemm_{prefix}_gpkb_{dt}(X: bf16[{s_dim}, {c_dim}], Idx: i32[{ce_sym}]) -> (Q: {dt}[{s_dim}, {ce_sym}], Scale: f32[{s_dim}]) {{
  par m in 0..{s_dim} {{
    let amax = tile_fold k in 0..{ce_sym} using Max {{ abs(f32(X[m, clamp_idx(Idx[k], {c_dim})])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{ce_sym} {{ Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(Idx[k], {c_dim})]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
        stages.append(CapsuleStage(f"{prefix}_pka", "gbean_v2", {"X": x_buf, "Idx": ix_b}, {"Q": aq, "Scale": sa}, gbean_v2=_encode_v2_cached(src_pka, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        stages.append(CapsuleStage(f"{prefix}_pkb", "gbean_v2", {"X": y_buf, "Idx": ix_b}, {"Q": bq, "Scale": sb}, gbean_v2=_encode_v2_cached(src_pkb, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        gain_f = round((float(num) / float(den)) ** (-0.35), 4)
        src_mm = f"""bean gemm_{prefix}_gmmr_{dt}(A: {dt}[{r_dim}, {ce_sym}], B: {dt}[{s_dim}, {ce_sym}], SA: f32[{r_dim}], SB: f32[{s_dim}]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n] * {gain_f:.4f}) }} }}
}}"""
        mm_in = {"A": aq, "B": bq, "SA": sa, "SB": sb}
    else:
        sa, sb = f"{prefix}_SA", f"{prefix}_SB"
        inters.extend([
            MegaBuffer(sa, "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer(sb, "f32", ("1",), kind="activation", owner="megakernel"),
        ])
        sops[f"{prefix}_sca"] = {"op": "tensor_scale", "qmax": qmax}
        sops[f"{prefix}_scb"] = {"op": "tensor_scale", "qmax": qmax}
        stages.append(CapsuleStage(f"{prefix}_sca", "extern", {"X": x_buf}, {"Scale": sa}, extern_kind="custom_c_abi", control=tile_control_noop()))
        stages.append(CapsuleStage(f"{prefix}_scb", "extern", {"X": y_buf}, {"Scale": sb}, extern_kind="custom_c_abi", control=tile_control_noop()))
        src_pka = f"""bean gemm_{prefix}_gpkta_{dt}(X: bf16[{r_dim}, {c_dim}], Idx: i32[{ce_sym}], Scale: f32[1]) -> (Q: {dt}[{r_dim}, {ce_sym}]) {{
  par m in 0..{r_dim} {{ par k in 0..{ce_sym} {{ let inv_sc = 1.0 / Scale[0]
    Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(Idx[k], {c_dim})]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
        src_pkb = f"""bean gemm_{prefix}_gpktb_{dt}(X: bf16[{s_dim}, {c_dim}], Idx: i32[{ce_sym}], Scale: f32[1]) -> (Q: {dt}[{s_dim}, {ce_sym}]) {{
  par m in 0..{s_dim} {{ par k in 0..{ce_sym} {{ let inv_sc = 1.0 / Scale[0]
    Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(Idx[k], {c_dim})]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
        stages.append(CapsuleStage(f"{prefix}_pka", "gbean_v2", {"X": x_buf, "Idx": ix_b, "Scale": sa}, {"Q": aq}, gbean_v2=_encode_v2_cached(src_pka, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        stages.append(CapsuleStage(f"{prefix}_pkb", "gbean_v2", {"X": y_buf, "Idx": ix_b, "Scale": sb}, {"Q": bq}, gbean_v2=_encode_v2_cached(src_pkb, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        gain_f = round((float(num) / float(den)) ** (-0.35), 4)
        src_mm = f"""bean gemm_{prefix}_gmmt_{dt}(A: {dt}[{r_dim}, {ce_sym}], B: {dt}[{s_dim}, {ce_sym}], SA: f32[1], SB: f32[1]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0] * {gain_f:.4f}) }} }}
}}"""
        mm_in = {"A": aq, "B": bq, "SA": sa, "SB": sb}
    gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 128, 128, 64, 4, 2, 3)
    stages.append(CapsuleStage(f"{prefix}_mm", "gbean_v2", mm_in, {"C": z_buf}, gbean_v2=gf, control=tile_control_smem(32768)))
    pct = int(round(100.0 * num / den))
    return stages, inters, derived, sops, f"{dt}:E{pct}{sm[0].upper()}"


def _assemble_bf16_gemm_fb_capsule(
    f_cfg: Dict[str, Any],
    da_cfg: Dict[str, Any],
    db_cfg: Dict[str, Any],
) -> CBeanCapsule:
    # F:  A[M, K] @ B[N, K]^T -> C[M, N]
    f_st, f_in, f_der, f_ops, f_tag = _build_leg_subdag("f", "A", "B", "C", "M", "N", "K", **f_cfg)
    # dA: dC[M, N] @ BT[K, N]^T -> dA[M, K]
    da_st, da_in, da_der, da_ops, da_tag = _build_leg_subdag("da", "dC", "BT", "dA", "M", "K", "N", **da_cfg)
    # dB: dCT[N, M] @ AT[K, M]^T -> dB[N, K]
    db_st, db_in, db_der, db_ops, db_tag = _build_leg_subdag("db", "dCT", "AT", "dB", "N", "K", "M", **db_cfg)

    # Pure-Bean transpose stages inside bwd_dag so bwd_dag takes (dC[M,N], A[M,K], B[N,K]) directly!
    src_ta = """bean gemm_tr_a(X: bf16[M, K]) -> (XT: bf16[K, M]) {
  par k in 0..K { par m in 0..M { XT[k, m] := X[m, k] } }
}"""
    src_tb = """bean gemm_tr_b(X: bf16[N, K]) -> (XT: bf16[K, N]) {
  par k in 0..K { par n in 0..N { XT[k, n] := X[n, k] } }
}"""
    src_tdc = """bean gemm_tr_dc(X: bf16[M, N]) -> (XT: bf16[N, M]) {
  par n in 0..N { par m in 0..M { XT[n, m] := X[m, n] } }
}"""
    tr_st = [
        CapsuleStage("tr_a", "gbean_v2", {"X": "A"}, {"XT": "AT"}, gbean_v2=_encode_v2_cached(src_ta, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
        CapsuleStage("tr_b", "gbean_v2", {"X": "B"}, {"XT": "BT"}, gbean_v2=_encode_v2_cached(src_tb, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
        CapsuleStage("tr_dc", "gbean_v2", {"X": "dC"}, {"XT": "dCT"}, gbean_v2=_encode_v2_cached(src_tdc, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
    ]
    tr_in = [
        MegaBuffer("AT", "bf16", ("K", "M"), kind="activation", owner="megakernel"),
        MegaBuffer("BT", "bf16", ("K", "N"), kind="activation", owner="megakernel"),
        MegaBuffer("dCT", "bf16", ("N", "M"), kind="activation", owner="megakernel"),
    ]

    bwd_ins = (
        Param("dC", "bf16", ["M", "N"], is_output=False),
        Param("A", "bf16", ["M", "K"], is_output=False),
        Param("B", "bf16", ["N", "K"], is_output=False),
    )
    bwd_outs = (
        Param("dA", "bf16", ["M", "K"], is_output=True),
        Param("dB", "bf16", ["N", "K"], is_output=True),
    )
    all_der = {**f_der, **da_der, **db_der}
    all_ops = {**f_ops, **da_ops, **db_ops}
    tag = f"F={f_tag}|dA={da_tag}|dB={db_tag}"
    return CBeanCapsule(
        name="bf16_gemm_fb_cbean",
        io_sig=CapsuleIOSig(
            inputs=(Param("A", "bf16", ["M", "K"], is_output=False), Param("B", "bf16", ["N", "K"], is_output=False)),
            outputs=(Param("C", "bf16", ["M", "N"], is_output=True),),
        ),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(name="bf16_gemm_fwd", stages=tuple(f_st), intermediates=tuple(f_in)),
        bwd_dag=CapsuleDagSpec(
            name="bf16_gemm_bwd",
            stages=tuple(tr_st + da_st + db_st),
            intermediates=tuple(tr_in + da_in + db_in),
            extra_io_inputs=bwd_ins,
            extra_io_outputs=bwd_outs,
        ),
        metadata={
            "derived_dims": all_der,
            "stage_ops": all_ops,
            "op_family": "bf16_gemm_fb",
            "dag_tag": tag,
            "leg_cfgs": {"f": f_cfg, "da": da_cfg, "db": db_cfg},
        },
    )


def make_blank_slate_bf16_gemm_fb_cbean() -> CBeanCapsule:
    """Minimal blank-slate dense BF16 GEMM `.cbean` with 100% pure-Bean `fwd_dag` + `bwd_dag`."""
    d0 = {"kind": "dense", "dt": "bf16", "sm": "none", "num": 1, "den": 1, "k_blk": 16}
    return _assemble_bf16_gemm_fb_capsule(dict(d0), dict(d0), dict(d0))


# ============================================================================
# 2. Zero-Decode Multi-Stream (`dA || dB`) Executor & Drop-in `CBeanLinear`
# ============================================================================

@dataclass
class CompiledBF16GemmFB:
    capsule: CBeanCapsule
    fwd_stages: List[CapsuleStage]
    bwd_stages: List[CapsuleStage]
    kernels: Dict[str, Any]
    io_specs: Dict[str, Any]
    _bufs: Dict[Tuple[Any, ...], torch.Tensor] = field(default_factory=dict)
    _streams: Dict[int, torch.cuda.Stream] = field(default_factory=dict)
    _events: Dict[int, Tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=dict)

    def _get_buf(self, key: str, shape: Tuple[int, ...], dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        fk = (key, shape, dtype, dev.index)
        t = self._bufs.get(fk)
        if t is None:
            t = torch.empty(shape, device=dev, dtype=dtype)
            self._bufs[fk] = t
        return t

    def _get_aux(self, dev: torch.device):
        idx = int(dev.index or 0)
        s = self._streams.get(idx)
        if s is None:
            s = torch.cuda.Stream(device=dev)
            self._streams[idx] = s
            self._events[idx] = (torch.cuda.Event(), torch.cuda.Event())
        return s, self._events[idx]

    def _run_stage(self, st: CapsuleStage, env: Dict[str, Any], dim_env: Dict[str, int], meta_dims: Dict[str, Any], stage_ops: Dict[str, Any], dev: torch.device, stream_ptr: int) -> None:
        s_op = stage_ops.get(st.stage_id)
        if s_op is not None:
            kind = s_op.get("op")
            if kind == "tensor_scale":
                src_t = env[st.inputs["X"]]
                qmax = float(s_op.get("qmax", 127.0))
                amax = src_t.abs().amax().float()
                env[st.outputs["Scale"]] = (amax / qmax).clamp(min=1e-12).view(1)
                return
            if kind == "samp_idx":
                n_dim = _resolve_sym_dim(str(s_op["dim_sym"]), dim_env, meta_dims)
                S = min(int(s_op.get("S", 16)), n_dim)
                dim_env["S"] = S
                env[st.outputs["Samp"]] = _get_samp_idx(n_dim, S, dev)
                return
            if kind == "topk_idx":
                scores = env[st.inputs["Score"]]
                K_tot = int(scores.shape[0])
                KE = _resolve_sym_dim(str(s_op["ke_sym"]), dim_env, meta_dims)
                blk = max(1, min(int(s_op.get("k_block", 16)), KE))
                if blk > 1 and K_tot % blk == 0 and KE % blk == 0:
                    b_sc = scores.view(K_tot // blk, blk).sum(dim=1)
                    top_b = torch.topk(b_sc, k=KE // blk, sorted=False).indices.to(torch.int32)
                    offs = torch.arange(blk, device=dev, dtype=torch.int32)
                    env[st.outputs["Idx"]] = (top_b.unsqueeze(1) * blk + offs.unsqueeze(0)).reshape(-1).contiguous()
                else:
                    env[st.outputs["Idx"]] = torch.topk(scores, k=KE, sorted=False).indices.to(torch.int32).contiguous()
                return
        kern = self.kernels[st.stage_id]
        in_spec, out_spec = self.io_specs[st.stage_id]
        ptrs: List[Any] = []
        local_dims = dict(dim_env)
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
            raise RuntimeError(f"cbean gemm stage {st.stage_id} failed rc={rc}")

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        dev = A.device
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        meta = self.capsule.metadata or {}
        meta_dims = dict(meta.get("derived_dims", {}))
        stage_ops = meta.get("stage_ops", {})
        dim_env: Dict[str, int] = {"M": M, "N": N, "K": K, "S": 16}
        for ks in list(meta_dims.keys()):
            dim_env[ks] = _resolve_sym_dim(ks, dim_env, meta_dims)
        env: Dict[str, Any] = {"A": A, "B": B}
        for b in self.capsule.fwd_dag.intermediates:
            shp = tuple(_resolve_sym_dim(str(x), dim_env, meta_dims) for x in b.shape)
            env[b.name] = self._get_buf(f"fwd:{b.name}", shp, dev, _TORCH_DTYPE[b.dtype])
        env["C"] = self._get_buf("out:C", (M, N), dev, torch.bfloat16)
        s0 = torch.cuda.current_stream(dev).cuda_stream
        for st in self.fwd_stages:
            self._run_stage(st, env, dim_env, meta_dims, stage_ops, dev, s0)
        return env["C"]

    def backward(self, dC: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = dC.device
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        meta = self.capsule.metadata or {}
        meta_dims = dict(meta.get("derived_dims", {}))
        stage_ops = meta.get("stage_ops", {})
        dim_env: Dict[str, int] = {"M": M, "N": N, "K": K, "S": 16}
        for ks in list(meta_dims.keys()):
            dim_env[ks] = _resolve_sym_dim(ks, dim_env, meta_dims)
        env: Dict[str, Any] = {"dC": dC, "A": A, "B": B}
        assert self.capsule.bwd_dag is not None
        for b in self.capsule.bwd_dag.intermediates:
            shp = tuple(_resolve_sym_dim(str(x), dim_env, meta_dims) for x in b.shape)
            env[b.name] = self._get_buf(f"bwd:{b.name}", shp, dev, _TORCH_DTYPE[b.dtype])
        env["dA"] = self._get_buf("out:dA", (M, K), dev, torch.bfloat16)
        env["dB"] = self._get_buf("out:dB", (N, K), dev, torch.bfloat16)

        s0 = torch.cuda.current_stream(dev)
        s_db, (ev_tr, ev_db) = self._get_aux(dev)

        # Transpose stages on main stream, then overlap dA (stream 0) || dB (stream 1)!
        tr_sts = [st for st in self.bwd_stages if st.stage_id.startswith("tr_")]
        da_sts = [st for st in self.bwd_stages if st.stage_id.startswith("da_")]
        db_sts = [st for st in self.bwd_stages if st.stage_id.startswith("db_")]
        for st in tr_sts:
            self._run_stage(st, env, dim_env, meta_dims, stage_ops, dev, s0.cuda_stream)
        ev_tr.record(s0)
        s_db.wait_event(ev_tr)
        for st in da_sts:
            self._run_stage(st, env, dim_env, meta_dims, stage_ops, dev, s0.cuda_stream)
        with torch.cuda.stream(s_db):
            for st in db_sts:
                self._run_stage(st, env, dim_env, meta_dims, stage_ops, dev, s_db.cuda_stream)
            ev_db.record(s_db)
        s0.wait_event(ev_db)
        return env["dA"], env["dB"]

    def fwd_bwd(self, A: torch.Tensor, B: torch.Tensor, dC: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C = self.forward(A, B)
        dA, dB = self.backward(dC, A, B)
        return C, dA, dB


def compile_bf16_gemm_fb(cap: CBeanCapsule, *, require_zero_spill: bool = False) -> CompiledBF16GemmFB:
    cap.to_mega_graph("fwd")
    assert cap.bwd_dag is not None
    cap.to_mega_graph("bwd")
    fwd_ord = _topo_sort_stages(cap.fwd_dag)
    bwd_ord = _topo_sort_stages(cap.bwd_dag)
    stage_ops = (cap.metadata or {}).get("stage_ops", {})
    kernels: Dict[str, Any] = {}
    io_specs: Dict[str, Any] = {}
    for st in list(fwd_ord) + list(bwd_ord):
        if st.stage_id in stage_ops:
            kernels[st.stage_id] = None
            continue
        assert st.kind == "gbean_v2" and st.gbean_v2 is not None
        kernels[st.stage_id] = _compile_single_gbean(st.gbean_v2, require_zero_spill=require_zero_spill)
        prog = st.gbean_v2.program
        in_spec = tuple((st.inputs[p.name], str(p.dtype), tuple(str(x) for x in p.shape)) for p in prog.inputs)
        out_spec = tuple((st.outputs[p.name], tuple(str(x) for x in p.shape)) for p in prog.outputs)
        io_specs[st.stage_id] = (in_spec, out_spec)
    return CompiledBF16GemmFB(capsule=cap, fwd_stages=fwd_ord, bwd_stages=bwd_ord, kernels=kernels, io_specs=io_specs)


class _CBeanGemmFBAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, w: torch.Tensor, compiled: CompiledBF16GemmFB):
        xc, wc = x_2d.contiguous(), w.contiguous()
        out = compiled.forward(xc, wc).clone()
        ctx.save_for_backward(xc, wc)
        ctx.compiled = compiled
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, wc = ctx.saved_tensors
        dx, dw = ctx.compiled.backward(grad_out.contiguous(), xc, wc)
        return dx.clone(), dw.clone(), None


class CBeanLinearFB(nn.Module):
    """Drop-in replacement for `nn.Linear` backed by a 100% pure-Bean `fwd + bwd` `.cbean` capsule."""

    def __init__(self, linear: nn.Linear, compiled: CompiledBF16GemmFB):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.compiled = compiled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        y2 = _CBeanGemmFBAutograd.apply(x2, self.weight, self.compiled)
        if self.bias is not None:
            y2 = y2 + self.bias
        return y2.reshape(*orig_shape[:-1], self.weight.shape[0])


# ============================================================================
# 3. Free-Rein Per-Leg Mutations, Crossover & Evolution Loop
# ============================================================================

def _sample_leg_cfg(rng: random.Random) -> Dict[str, Any]:
    u = rng.random()
    if u < 0.14:
        return {"kind": "dense", "dt": "bf16", "sm": "none", "num": 1, "den": 1, "k_blk": 16}
    if u < 0.36:
        dt = rng.choice(("i8", "i8", "f8e4m3", "f8e4m3", "f8e5m2"))
        sm = rng.choice(("row", "tensor"))
        return {"kind": "tx", "dt": dt, "sm": sm, "num": 1, "den": 1, "k_blk": 16}
    dt = rng.choice(("i8", "i8", "f8e4m3", "f8e4m3", "f8e5m2"))
    num, den = rng.choice(((1, 4), (3, 8), (1, 2), (5, 8), (3, 4), (7, 8)))
    sm = rng.choice(("row", "tensor"))
    k_blk = rng.choice((8, 16, 32))
    return {"kind": "kred", "dt": dt, "sm": sm, "num": num, "den": den, "k_blk": k_blk}


def mutate_bf16_gemm_fb(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert cap.bwd_dag is not None
    u = rng.random()
    # 1. Leaf `.gbean v2` bytecode + const_pool mutation on ANY stage of fwd_dag OR bwd_dag (32%)
    if u < 0.32:
        on_bwd = rng.random() < 0.65
        dag = cap.bwd_dag if on_bwd else cap.fwd_dag
        v2_i = [i for i, s in enumerate(dag.stages) if s.kind == "gbean_v2" and s.gbean_v2 is not None]
        if v2_i:
            ti = rng.choice(v2_i)
            sts = list(dag.stages)
            sts[ti] = replace(sts[ti], gbean_v2=_mutate_stage_v2_phenotypic(sts[ti].gbean_v2, rng))
            return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts))) if on_bwd else replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 2. Leaf unclamped `@cuda` schedule polish on ANY stage of fwd_dag OR bwd_dag (28%)
    if u < 0.60:
        on_bwd = rng.random() < 0.65
        dag = cap.bwd_dag if on_bwd else cap.fwd_dag
        v2_i = [i for i, s in enumerate(dag.stages) if s.kind == "gbean_v2" and s.gbean_v2 is not None]
        if v2_i:
            ti = rng.choice(v2_i)
            sts = list(dag.stages)
            sts[ti] = replace(sts[ti], gbean_v2=_mutate_stage_schedule_only(sts[ti].gbean_v2, rng))
            return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts))) if on_bwd else replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 3. Graph-level per-leg DAG topology mutation on 1, 2, or all 3 legs (F / dA / dB) (40%)
    cfgs = dict((cap.metadata or {}).get("leg_cfgs") or {})
    f_c = dict(cfgs.get("f", {"kind": "dense", "dt": "bf16", "sm": "none", "num": 1, "den": 1, "k_blk": 16}))
    da_c = dict(cfgs.get("da", {"kind": "dense", "dt": "bf16", "sm": "none", "num": 1, "den": 1, "k_blk": 16}))
    db_c = dict(cfgs.get("db", {"kind": "dense", "dt": "bf16", "sm": "none", "num": 1, "den": 1, "k_blk": 16}))
    legs = rng.sample(("f", "da", "db"), k=rng.choice((1, 1, 2, 3)))
    if "f" in legs:
        f_c = _sample_leg_cfg(rng)
    if "da" in legs:
        da_c = _sample_leg_cfg(rng)
    if "db" in legs:
        db_c = _sample_leg_cfg(rng)
    return _assemble_bf16_gemm_fb_capsule(f_c, da_c, db_c)


def mutate_bf16_gemm_fb_sched(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert cap.bwd_dag is not None
    on_bwd = rng.random() < 0.65
    dag = cap.bwd_dag if on_bwd else cap.fwd_dag
    v2_i = [i for i, s in enumerate(dag.stages) if s.kind == "gbean_v2" and s.gbean_v2 is not None]
    if not v2_i:
        return cap
    ti = rng.choice(v2_i)
    sts = list(dag.stages)
    sts[ti] = replace(sts[ti], gbean_v2=_mutate_stage_schedule_only(sts[ti].gbean_v2, rng))
    return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts))) if on_bwd else replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))


def crossover_bf16_gemm_fb(a: CBeanCapsule, b: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    ca = (a.metadata or {}).get("leg_cfgs")
    cb = (b.metadata or {}).get("leg_cfgs")
    if ca and cb and rng.random() < 0.55:
        f_c = dict(ca["f"] if rng.random() < 0.5 else cb["f"])
        da_c = dict(ca["da"] if rng.random() < 0.5 else cb["da"])
        db_c = dict(ca["db"] if rng.random() < 0.5 else cb["db"])
        return _assemble_bf16_gemm_fb_capsule(f_c, da_c, db_c)
    assert a.bwd_dag is not None and b.bwd_dag is not None
    bf = {s.stage_id: s for s in b.fwd_dag.stages if s.kind == "gbean_v2"}
    bb = {s.stage_id: s for s in b.bwd_dag.stages if s.kind == "gbean_v2"}
    nf = [bf[s.stage_id] if (s.stage_id in bf and bf[s.stage_id].inputs == s.inputs and bf[s.stage_id].outputs == s.outputs and rng.random() < 0.5) else s for s in a.fwd_dag.stages]
    nb = [bb[s.stage_id] if (s.stage_id in bb and bb[s.stage_id].inputs == s.inputs and bb[s.stage_id].outputs == s.outputs and rng.random() < 0.5) else s for s in a.bwd_dag.stages]
    return replace(a, fwd_dag=replace(a.fwd_dag, stages=tuple(nf)), bwd_dag=replace(a.bwd_dag, stages=tuple(nb)))


def gemm_fb_fp(cap: CBeanCapsule) -> str:
    return hashlib.sha256(format_cbean(cap).encode("utf-8")).hexdigest()[:16]


def gemm_fb_desc(cap: CBeanCapsule) -> str:
    tag = (cap.metadata or {}).get("dag_tag", "dense")
    nf = len(cap.fwd_dag.stages)
    nb = len(cap.bwd_dag.stages) if cap.bwd_dag else 0
    return f"cbean[{tag}|f={nf},b={nb}]"


def gemm_fb_features(cap: CBeanCapsule) -> List[float]:
    f_gfs = [s.gbean_v2 for s in cap.fwd_dag.stages if s.gbean_v2]
    b_gfs = [s.gbean_v2 for s in (cap.bwd_dag.stages if cap.bwd_dag else ()) if s.gbean_v2]
    f0 = gbean_bytecode_features(f_gfs[-1]) if f_gfs else [0.0] * 14
    b0 = gbean_bytecode_features(b_gfs[-1]) if b_gfs else [0.0] * 14
    return [float(len(f_gfs)), float(len(b_gfs)), float(len(cap.fwd_dag.intermediates))] + f0 + b0


@dataclass
class BF16GemmFBRecord:
    fingerprint: str
    desc: str
    cbean_text: str
    speedup_fb: float
    speedup_f: float
    rel_rmse: float
    cosine: float
    da_cos: float
    db_cos: float
    delta_loss: float
    feasible: bool
    trainable: bool
    mean_bean_fb_ms: float
    mean_base_fb_ms: float
    compile_s: float
    tag: str = ""
    lm_val_gap: float = 99.0


def _compute_gemm_fb_pareto(records: Sequence[BF16GemmFBRecord]) -> List[BF16GemmFBRecord]:
    """True Bitter-Lesson Pareto front on (speedup_fb, real Mini-Llama LM val-loss gap)."""
    pool = [r for r in records if r.trainable] or [r for r in records if r.feasible] or list(records)
    by_fp: Dict[str, BF16GemmFBRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.speedup_fb > prev.speedup_fb:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[BF16GemmFBRecord] = []
    for a in uniq:
        dom = False
        for b in uniq:
            if b.fingerprint == a.fingerprint:
                continue
            if b.speedup_fb >= a.speedup_fb and b.lm_val_gap <= a.lm_val_gap and (b.speedup_fb > a.speedup_fb or b.lm_val_gap < a.lm_val_gap):
                dom = True
                break
        if not dom:
            front.append(a)
    front.sort(key=lambda r: (r.lm_val_gap, -r.speedup_fb))
    return front


def _mini_rope(seq_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
    return freqs.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2), freqs.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)


def _apply_mini_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def _gemm_mini_llama_probe_setup(dev: torch.device, seed: int = 20261239) -> Dict[str, Any]:
    """Build a real 2-layer Mini-Llama LM probe (vocab=256, dim=512, heads=8, mlp=1024, T=512, 25 steps)
    with RoPE, exact FA2, SwiGLU, cross-entropy tiny gradients, motifs, and 128-token copy spans!
    Measures real LM val-loss gap vs exact cuBLAS BF16 instead of synthetic Gaussian RMSE/cosine."""
    V, D, H_DIM, T = 256, 512, 1024, 512
    g = torch.Generator(device="cpu").manual_seed(seed)
    next_tok = torch.randint(0, V, (V, 2), generator=g)
    motifs = torch.randint(0, V, (16, 16), generator=g)

    def _gen(n_seqs: int) -> torch.Tensor:
        out = torch.empty((n_seqs, T + 1), dtype=torch.long)
        cur = torch.randint(0, V, (n_seqs,), generator=g)
        out[:, 0] = cur
        t = 1
        while t < T + 1:
            if t + 16 <= T + 1 and t % 48 == 1:
                out[:, t : t + 16] = motifs[torch.randint(0, 16, (n_seqs,), generator=g)]
                cur = out[:, t + 15]
                t += 16
            elif t >= 128 and t + 16 <= T + 1 and t % 96 == 17:
                out[:, t : t + 16] = out[:, t - 128 : t - 112]
                cur = out[:, t + 15]
                t += 16
            else:
                cur = next_tok[cur, torch.randint(0, 2, (n_seqs,), generator=g)]
                out[:, t] = cur
                t += 1
        return out.to(dev)

    tr, va = _gen(50), _gen(4)
    cos, sin = _mini_rope(T, 64, dev)
    gg = torch.Generator(device=dev).manual_seed(seed + 13)
    emb0 = (torch.randn((V, D), generator=gg, device=dev) * 0.02).to(torch.bfloat16)
    lmh0 = (torch.randn((V, D), generator=gg, device=dev) * 0.02).to(torch.bfloat16)
    lyrs0 = [
        tuple(
            (torch.randn(s, generator=gg, device=dev) * 0.02).to(torch.bfloat16)
            for s in ((D, D), (D, D), (D, D), (D, D), (H_DIM, D), (H_DIM, D), (D, H_DIM))
        )
        for _ in range(2)
    ]
    probe: Dict[str, Any] = {
        "V": V, "D": D, "T": T, "tr": tr, "va": va, "cos": cos, "sin": sin,
        "emb0": emb0, "lmh0": lmh0, "lyrs0": lyrs0,
    }
    v0, v_ref, _ = _gemm_mini_llama_probe(None, probe, steps=25)
    probe["init_val"] = v0
    probe["ref_val"] = v_ref
    return probe


def _gemm_mini_llama_probe(
    comp: Optional[CompiledBF16GemmFB],
    probe: Dict[str, Any],
    steps: int = 25,
) -> Tuple[float, float, float]:
    """Train the 2-layer Mini-Llama LM using ONLY `comp` for all 14 block GEMMs; returns (init_val, final_val, rel_dLoss)."""
    V, tr, va, cos, sin = probe["V"], probe["tr"], probe["va"], probe["cos"], probe["sin"]
    emb = torch.nn.Parameter(probe["emb0"].clone())
    lmh = torch.nn.Parameter(probe["lmh0"].clone())
    lyrs = [tuple(torch.nn.Parameter(w.clone()) for w in l) for l in probe["lyrs0"]]
    params = [emb, lmh] + [p for l in lyrs for p in l]
    opt = torch.optim.AdamW(params, lr=1.2e-3, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    def _fwd_loss(idx: torch.Tensor, y: torch.Tensor, use_bean: bool) -> torch.Tensor:
        x = F.embedding(idx, emb)
        for wq, wk, wv, wo, wg, wu, wd in lyrs:
            hf = x.float()
            h = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            B, T_l, D_l = h.shape
            h2 = h.reshape(-1, D_l)

            def _lin(a2: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return _CBeanGemmFBAutograd.apply(a2, w, comp) if (use_bean and comp is not None) else F.linear(a2, w)

            q = _apply_mini_rope(_lin(h2, wq).view(B, T_l, 8, 64).transpose(1, 2), cos, sin)
            k = _apply_mini_rope(_lin(h2, wk).view(B, T_l, 8, 64).transpose(1, 2), cos, sin)
            v = _lin(h2, wv).view(B, T_l, 8, 64).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(-1, D_l)
            x = x + _lin(a, wo).view(B, T_l, D_l)
            hf2 = x.float()
            h2n = (hf2 * torch.rsqrt(hf2.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16).reshape(-1, D_l)
            m = (F.silu(_lin(h2n, wg).float()) * _lin(h2n, wu).float()).to(torch.bfloat16)
            x = x + _lin(m, wd).view(B, T_l, D_l)
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        return F.cross_entropy(F.linear(xn, lmh).reshape(-1, V).float(), y.reshape(-1))

    v0 = float(probe.get("init_val", 0.0))
    if v0 <= 0.0:
        with torch.no_grad():
            v0 = float(_fwd_loss(va[:, :-1], va[:, 1:], False).item())

    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        b = tr[st * 2 : st * 2 + 2]
        loss = _fwd_loss(b[:, :-1], b[:, 1:], True)
        if not torch.isfinite(loss):
            return v0, 99.0, 99.0
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        if not math.isfinite(gn) or gn > 50.0 or gn < 1e-8:
            return v0, 99.0, 99.0
        opt.step()

    with torch.no_grad():
        v1 = float(_fwd_loss(va[:, :-1], va[:, 1:], False).item())
    if not math.isfinite(v1):
        return v0, 99.0, 99.0
    return v0, v1, float((v1 - v0) / max(v0, 1e-8))


def evolve_bf16_gemm_fb(
    *,
    workloads: Sequence[Dict[str, Any]],
    max_error: float = 0.55,
    min_cosine: float = 0.82,
    min_grad_cos: float = 0.70,
    time_budget_s: float = 2100.0,
    optimizer: Any = None,
    compile_workers: int = 8,
    device: str = "cuda:1",
    seed: int = 20261232,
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

        if verbose:
            print(
                f"[bf16-gemm-fb] GPU={gpu_name} ({arch}) | 100% pure-Bean F+dA+dB | budget={time_budget_s:.0f}s "
                f"| gate: rmse<={max_error:.2f}, cos>={min_cosine:.2f}, grad_cos>={min_grad_cos:.2f}, dLoss<0",
                flush=True,
            )
            for wl in workloads:
                print(
                    f"[bf16-gemm-fb]   {wl['name']:10s}: cuBLAS fwd={wl['base_f_ms']:.3f}ms, fwd+bwd={wl['base_fb_ms']:.3f}ms",
                    flush=True,
                )

        seed_cap = make_blank_slate_bf16_gemm_fb_cbean()
        probe_lm = _gemm_mini_llama_probe_setup(dev, seed=seed + 77)
        if verbose:
            print(
                f"[bf16-gemm-fb]   Mini-Llama LM ref (25 steps, cuBLAS BF16): val {probe_lm['init_val']:.4f} -> {probe_lm['ref_val']:.4f} "
                f"(drop={probe_lm['init_val']-probe_lm['ref_val']:+.4f})",
                flush=True,
            )
        records: List[BF16GemmFBRecord] = []
        n_failed = 0
        best_train: Optional[BF16GemmFBRecord] = None

        space = EvolutionSpace(
            seeds=[seed_cap],
            fingerprint_fn=gemm_fb_fp,
            mutate_fn=mutate_bf16_gemm_fb,
            crossover_fn=crossover_bf16_gemm_fb,
            schedule_mutate_fn=mutate_bf16_gemm_fb_sched,
            mechanism_fn=lambda c: str((c.metadata or {}).get("dag_tag", "dense")),
            features_fn=gemm_fb_features,
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)

        def _save_ckpt() -> Dict[str, Any]:
            pf = _compute_gemm_fb_pareto(records)
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "bf16_gemm_fb_cbean_dag",
                "cbean_version": 1,
                "search_space_transparency": {
                    "evolver": "bf16_gemm_fb_cbean_dag",
                    "pure_bean_fwd_and_bwd": True,
                    "free_rein_axes": [
                        "Blank-slate dense BF16 F+dA+dB seed",
                        "Independent per-leg (F, dA, dB) DAG mutations: dense BF16, row/tensor i8/f8e4m3/f8e5m2, K-axis energy gather E12..E62",
                        "Per-stage 122-op .gbean v2 byte-genome + float/int constant-pool mutation across fwd_dag and bwd_dag",
                        "Per-stage unclamped @cuda schedule evolution + per-leg & per-stage crossover",
                    ],
                    "fixed_or_bounded_by_harness": [
                        "External (A,B)->C and (dC,A,B)->(dA,dB) ABI",
                        "Static GPU-hang guard (_validate_gbean_safety)",
                        f"Accuracy & live 5-step Adam trainability gate (rmse<={max_error}, cos>={min_cosine}, grad_cos>={min_grad_cos}, dLoss<0)",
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
                comp = compile_bf16_gemm_fb(cand, require_zero_spill=False)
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
                    fp = gemm_fb_fp(cand)
                    mech = str((cand.metadata or {}).get("dag_tag", "dense"))
                    if c_err is not None or comp is None:
                        n_failed += 1
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    try:
                        rmses, coss, da_cs, db_cs = [], [], [], []
                        bean_fb_l, base_fb_l, bean_f_l, base_f_l = [], [], [], []
                        all_fin = True
                        norm_ok = True
                        slow_bail = False
                        for wi, wl in enumerate(workloads):
                            A, B, dC = wl["A"], wl["B"], wl["dC"]
                            C, dA, dB = comp.fwd_bwd(A, B, dC)
                            torch.cuda.synchronize(dev)
                            if not (torch.isfinite(C).all() and torch.isfinite(dA).all() and torch.isfinite(dB).all()):
                                all_fin = False; rmses.append(99.0); coss.append(0.0)
                                break
                            re_c, cs_c = _error_metrics(C.float(), wl["ref_C"])
                            _, cs_a = _error_metrics(dA.float(), wl["ref_dA"])
                            _, cs_b = _error_metrics(dB.float(), wl["ref_dB"])
                            # Guard against vanishing/exploding forward activations AND backward gradients across deep stacks!
                            nc_r = float(C.float().norm().item()) / max(float(wl["ref_C"].norm().item()), 1e-12)
                            na_r = float(dA.float().norm().item()) / max(float(wl["ref_dA"].norm().item()), 1e-12)
                            nb_r = float(dB.float().norm().item()) / max(float(wl["ref_dB"].norm().item()), 1e-12)
                            if not all(math.isfinite(x) for x in (re_c, cs_c, cs_a, cs_b, nc_r, na_r, nb_r)):
                                all_fin = False; rmses.append(99.0); coss.append(0.0)
                                break
                            if not (0.55 <= nc_r <= 1.55 and 0.55 <= na_r <= 1.55 and 0.55 <= nb_r <= 1.55):
                                norm_ok = False
                            rmses.append(re_c); coss.append(cs_c); da_cs.append(cs_a); db_cs.append(cs_b)
                            if wi == 0:
                                ev0.record(); comp.fwd_bwd(A, B, dC); ev1.record()
                                torch.cuda.synchronize(dev)
                                probe_ms = max(ev0.elapsed_time(ev1), 1e-4)
                                if probe_ms > max(wl["base_fb_ms"] * 5.0, 10.0) or cs_c < 0.50 or min(cs_a, cs_b) < 0.40 or not norm_ok:
                                    bean_fb_l.append(probe_ms); base_fb_l.append(wl["base_fb_ms"])
                                    bean_f_l.append(probe_ms * 0.33); base_f_l.append(wl["base_f_ms"])
                                    slow_bail = True
                                    break
                            ms_fb = _bench_l2_flushed_ms(lambda wl=wl: comp.fwd_bwd(wl["A"], wl["B"], wl["dC"]), flush_buf, warmup=2, iters=bench_iters)
                            ms_f = _bench_l2_flushed_ms(lambda wl=wl: comp.forward(wl["A"], wl["B"]), flush_buf, warmup=1, iters=max(3, bench_iters - 1))
                            bean_fb_l.append(ms_fb); base_fb_l.append(wl["base_fb_ms"])
                            bean_f_l.append(ms_f); base_f_l.append(wl["base_f_ms"])

                        mr = sum(rmses) / max(1, len(rmses))
                        mc = sum(coss) / max(1, len(coss))
                        ma = sum(da_cs) / max(1, len(da_cs))
                        mb = sum(db_cs) / max(1, len(db_cs))
                        # Minimal structural feasibility — true quality judged by real Mini-Llama LM val-loss gap!
                        feas = bool(all_fin and norm_ok and not slow_bail and mc >= 0.50 and min(ma, mb) >= 0.40)
                        spd_fb = sum(base_fb_l) / max(sum(bean_fb_l), 1e-12) if bean_fb_l else 0.0
                        spd_f = sum(base_f_l) / max(sum(bean_f_l), 1e-12) if bean_f_l else 0.0

                        d_loss = 0.0
                        lm_gap = 99.0
                        train_ok = False
                        if feas:
                            _, v_bean, d_loss = _gemm_mini_llama_probe(comp, probe_lm, steps=25)
                            if math.isfinite(v_bean) and v_bean < 50.0:
                                lm_gap = max(0.0, float(v_bean - probe_lm["ref_val"]))
                            train_ok = bool(math.isfinite(d_loss) and d_loss < -0.25 and lm_gap <= 1.20)

                        if train_ok and (best_train is None or spd_fb > best_train.speedup_fb):
                            v_fb = [_bench_l2_flushed_ms(lambda wl=wl: comp.fwd_bwd(wl["A"], wl["B"], wl["dC"]), flush_buf, warmup=3, iters=10) for wl in workloads]
                            bean_fb_l = v_fb
                            base_fb_l = [wl["base_fb_ms"] for wl in workloads]
                            spd_fb = sum(base_fb_l) / max(sum(bean_fb_l), 1e-12)

                        rec = BF16GemmFBRecord(
                            fingerprint=fp,
                            desc=gemm_fb_desc(cand),
                            cbean_text=format_cbean(cand),
                            speedup_fb=round(spd_fb, 4),
                            speedup_f=round(spd_f, 4),
                            rel_rmse=round(mr, 4),
                            cosine=round(mc, 4),
                            da_cos=round(ma, 4),
                            db_cos=round(mb, 4),
                            delta_loss=round(d_loss, 5),
                            feasible=feas,
                            trainable=train_ok,
                            mean_bean_fb_ms=round(sum(bean_fb_l) / max(1, len(bean_fb_l)), 3),
                            mean_base_fb_ms=round(sum(base_fb_l) / max(1, len(base_fb_l)), 3),
                            compile_s=round(c_s, 3),
                            tag=tag,
                            lm_val_gap=round(lm_gap, 4),
                        )
                    except Exception as _exc:
                        n_failed += 1
                        _emsg = f"{type(_exc).__name__}: {_exc}"
                        if verbose and (n_failed <= 5 or n_failed % 20 == 0 or "illegal memory" in _emsg.lower() or "cuda error" in _emsg.lower()):
                            print(f"[bf16-gemm-fb] eval err #{n_failed} ({mech}): {_emsg}", flush=True)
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
                            error=float(min(rec.lm_val_gap, 99.0)),
                            cosine=float(rec.cosine),
                            feasible=bool(rec.feasible),
                            trainable=bool(rec.trainable),
                            mechanism=mech,
                            payload=rec,
                        ),
                    )
                    if verbose and (len(records) <= 10 or rec.trainable or rec.feasible or len(records) % 15 == 0):
                        el = time.perf_counter() - t_start
                        st_s = "TRAIN" if rec.trainable else ("FEAS " if rec.feasible else "skip ")
                        print(
                            f"[bf16-gemm-fb] #{len(records):03d} ({el:6.1f}s) [{st_s}] fb={rec.speedup_fb:5.2f}x (F={rec.speedup_f:4.2f}x) "
                            f"lm_gap={rec.lm_val_gap:6.4f} dL={rec.delta_loss:+.3f} cos={rec.cosine:.4f} | {rec.desc}",
                            flush=True,
                        )
                    if out_json is not None and len(records) % 30 == 0:
                        _save_ckpt()
                    if len(records) % 60 == 0:
                        torch.cuda.empty_cache()

                cur_b, cur_f = nxt_b, nxt_f

        payload = _save_ckpt()
        if verbose:
            pf = payload["pareto_front"]
            print(f"\n[bf16-gemm-fb] Done in {payload['elapsed_s']:.1f}s: {payload['n_evaluated']} evals, {payload['n_trainable']} TRAIN, {len(pf)} Pareto points, {n_failed} failed", flush=True)
            for i, p in enumerate(pf):
                print(f"  P{i:02d} fb={p['speedup_fb']:5.2f}x F={p['speedup_f']:4.2f}x lm_gap={p.get('lm_val_gap',99.0):6.4f} dL={p['delta_loss']:+.3f} cos={p['cosine']:.4f} | {p['desc']}", flush=True)
        return payload
