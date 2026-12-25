"""100% Pure-Bean Universal Unbiased Rotating-Block BF16 -> BF16 GEMM (`F + dA + dB`) `.cbean` Evolver.

Network-agnostic, corpus-free evolution targeting our 3 empirically validated universal metrics:
  1. `speedup_fb` (maximize): L2-flushed end-to-end `F + dA + dB` speedup vs cuBLAS BF16.
  2. `pers_bias` (minimize -> 0): multi-step cycle-averaged relative error across `S = 4` rotating phases
     on ALL 3 legs (`F, dA, dB`) x ALL 3 universal adversarial tensor regimes (`iso`, `outlier`, `tiny_1e-6`).
  3. Worst-case 3-regime scale & optimizer fidelity (`log_norm`, `adam_3leg`, `muon_dB`, `step_var`).

Key hardware features (zero Python slicing, zero standalone full-matrix transpose, zero extra `* inv_p` kernel):
  - Native pure-Bean `phase: i32` rotating contiguous K-block slices (`rot_den in {1, 2, 4}` -> `full-K`, `1/2`, `1/4`).
  - Fused `tens-tr-pk` (1 kernel, coalesced reads, zero transpose buffer) for tensor-scaled transposed legs,
    and coalesced `slice-tr` (only `1/rot_den` rows!) + coalesced `row-pk` for row-scaled transposed legs.
  - Zero-FLOP exact unbiased Horvitz-Thompson epilogue scaling (`* 2.0` / `* 4.0`) folded directly into `SA * SB`.
  - Concurrent 2-stream `dA || dB` execution + zero-graph-break `torch.library.custom_op` support!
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


_QMAX: Dict[str, float] = {"i8": 127.0, "f8e4m3": 448.0, "f8e5m2": 57344.0}


# ============================================================================
# 1. Pure-Bean Native Unbiased Rotating-Block Leg Builders (F, dA, dB)
# ============================================================================

def _build_unbiased_leg(
    prefix: str,
    x_buf: str,
    y_buf: str,
    z_buf: str,
    r_dim: str,
    s_dim: str,
    c_dim: str,
    *,
    x_tr: bool,
    y_tr: bool,
    kind: str,     # "dense" | "urot"
    dt: str,       # "bf16" | "i8" | "f8e4m3" | "f8e5m2"
    sm: str,       # "none" | "row" | "tensor"
    rot_den: int,  # 1 (full-K) | 2 (rot 1/2 * 2.0) | 4 (rot 1/4 * 4.0)
) -> Tuple[List[CapsuleStage], List[MegaBuffer], Dict[str, str], Dict[str, Any], str]:
    """Build a pure-Bean sub-DAG for `Z[r_dim, s_dim] = X @ Y^T` with optional fused transpose & rotating slice.

    When `x_tr=False`, `x_buf` has shape `[r_dim, c_dim]` (row-major along reduction axis `c_dim`).
    When `x_tr=True`,  `x_buf` has shape `[c_dim, r_dim]` (needs transpose to `[r_dim, CE]`!).
    Same for `y_buf` (`[s_dim, c_dim]` if `y_tr=False` else `[c_dim, s_dim]`).
    """
    stages: List[CapsuleStage] = []
    inters: List[MegaBuffer] = []
    derived: Dict[str, str] = {}
    sops: Dict[str, Any] = {}

    if kind == "dense" or dt == "bf16":
        # Exact dense BF16 (always full-K, with coalesced transpose only if needed)
        xb, yb = x_buf, y_buf
        if x_tr:
            xb = f"{prefix}_XT"
            inters.append(MegaBuffer(xb, "bf16", (r_dim, c_dim), kind="activation", owner="megakernel"))
            src_tx = f"""bean ugemm_{prefix}_trx(X: bf16[{c_dim}, {r_dim}]) -> (XT: bf16[{r_dim}, {c_dim}]) {{
  par c in 0..{c_dim} {{ par r in 0..{r_dim} {{ XT[r, c] := X[c, r] }} }}
}}"""
            stages.append(CapsuleStage(f"{prefix}_trx", "gbean_v2", {"X": x_buf}, {"XT": xb}, gbean_v2=_encode_v2_cached(src_tx, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        if y_tr:
            yb = f"{prefix}_YT"
            inters.append(MegaBuffer(yb, "bf16", (s_dim, c_dim), kind="activation", owner="megakernel"))
            src_ty = f"""bean ugemm_{prefix}_try(X: bf16[{c_dim}, {s_dim}]) -> (XT: bf16[{s_dim}, {c_dim}]) {{
  par c in 0..{c_dim} {{ par s in 0..{s_dim} {{ XT[s, c] := X[c, s] }} }}
}}"""
            stages.append(CapsuleStage(f"{prefix}_try", "gbean_v2", {"X": y_buf}, {"XT": yb}, gbean_v2=_encode_v2_cached(src_ty, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        src_mm = f"""bean ugemm_{prefix}_bf16(A: bf16[{r_dim}, {c_dim}], B: bf16[{s_dim}, {c_dim}]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16(contract(A[m, :], B[n, :]^T)) }} }}
}}"""
        gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 128, 128, 32, 4, 2, 3)
        stages.append(CapsuleStage(f"{prefix}_mm", "gbean_v2", {"A": xb, "B": yb}, {"C": z_buf}, gbean_v2=gf, control=tile_control_smem(32768)))
        return stages, inters, derived, sops, "bf16"

    qmax = _QMAX[dt]
    cast_c = "f32(" if dt == "i8" else "("
    ce_sym = c_dim if rot_den == 1 else f"CE_{prefix}"
    if rot_den > 1:
        derived[ce_sym] = {"base": c_dim, "num": 1, "den": rot_den, "align": 16}
    off_name = f"off_{prefix}"

    aq, bq = f"{prefix}_AQ", f"{prefix}_BQ"
    inters.extend([
        MegaBuffer(aq, dt, (r_dim, ce_sym), kind="activation", owner="megakernel"),
        MegaBuffer(bq, dt, (s_dim, ce_sym), kind="activation", owner="megakernel"),
    ])

    def _add_pack(side: str, src_b: str, dst_q: str, out_dim: str, is_tr: bool) -> str:
        """Emit optimal pure-Bean pack (or slice-transpose + pack) for one operand; returns scale buffer name."""
        sc_b = f"{prefix}_S{side}"
        if sm == "row":
            inters.append(MegaBuffer(sc_b, "f32", (out_dim,), kind="activation", owner="megakernel"))
            if is_tr:
                # Benchmark-proven fastest for row-scale: coalesced slice-transpose (only CE rows!) + coalesced row-pack!
                xt_b = f"{prefix}_{side}T"
                inters.append(MegaBuffer(xt_b, "bf16", (out_dim, ce_sym), kind="activation", owner="megakernel"))
                if rot_den == 1:
                    src_tr = f"""bean ugemm_{prefix}_tr{side}(X: bf16[{c_dim}, {out_dim}]) -> (XT: bf16[{out_dim}, {ce_sym}]) {{
  par c in 0..{ce_sym} {{ par r in 0..{out_dim} {{ XT[r, c] := X[c, r] }} }}
}}"""
                    tr_in = {"X": src_b}
                else:
                    src_tr = f"""bean ugemm_{prefix}_tr{side}_r{rot_den}(X: bf16[{c_dim}, {out_dim}], off: i32) -> (XT: bf16[{out_dim}, {ce_sym}]) {{
  par c in 0..{ce_sym} {{ par r in 0..{out_dim} {{ XT[r, c] := X[clamp_idx(off + c, {c_dim}), r] }} }}
}}"""
                    tr_in = {"X": src_b, "off": off_name}
                stages.append(CapsuleStage(f"{prefix}_tr{side}", "gbean_v2", tr_in, {"XT": xt_b}, gbean_v2=_encode_v2_cached(src_tr, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
                src_pk = f"""bean ugemm_{prefix}_pk{side}_{dt}(X: bf16[{out_dim}, {ce_sym}]) -> (Q: {dt}[{out_dim}, {ce_sym}], Scale: f32[{out_dim}]) {{
  par m in 0..{out_dim} {{
    let amax = tile_fold k in 0..{ce_sym} using Max {{ abs(f32(X[m, k])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{ce_sym} {{ Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
                stages.append(CapsuleStage(f"{prefix}_pk{side}", "gbean_v2", {"X": xt_b}, {"Q": dst_q, "Scale": sc_b}, gbean_v2=_encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            else:
                if rot_den == 1:
                    src_pk = f"""bean ugemm_{prefix}_pk{side}_{dt}(X: bf16[{out_dim}, {c_dim}]) -> (Q: {dt}[{out_dim}, {ce_sym}], Scale: f32[{out_dim}]) {{
  par m in 0..{out_dim} {{
    let amax = tile_fold k in 0..{ce_sym} using Max {{ abs(f32(X[m, k])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{ce_sym} {{ Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
                    pk_in = {"X": src_b}
                else:
                    src_pk = f"""bean ugemm_{prefix}_pk{side}_{dt}_r{rot_den}(X: bf16[{out_dim}, {c_dim}], off: i32) -> (Q: {dt}[{out_dim}, {ce_sym}], Scale: f32[{out_dim}]) {{
  par m in 0..{out_dim} {{
    let amax = tile_fold k in 0..{ce_sym} using Max {{ abs(f32(X[m, clamp_idx(off + k, {c_dim})])) }}
    let sc = max(amax / {qmax:.1f}, 1e-12)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..{ce_sym} {{ Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(off + k, {c_dim})]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
                    pk_in = {"X": src_b, "off": off_name}
                stages.append(CapsuleStage(f"{prefix}_pk{side}", "gbean_v2", pk_in, {"Q": dst_q, "Scale": sc_b}, gbean_v2=_encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        else:
            # Tensor-scale: 1-kernel fused coalesced transpose-slice-pack (ZERO intermediate transpose buffer!)
            inters.append(MegaBuffer(sc_b, "f32", ("1",), kind="activation", owner="megakernel"))
            sops[f"{prefix}_sc{side}"] = {
                "op": "tensor_scale_slice",
                "qmax": qmax,
                "rot_den": rot_den,
                "is_tr": is_tr,
                "off_key": off_name,
                "c_dim": c_dim,
            }
            stages.append(CapsuleStage(f"{prefix}_sc{side}", "extern", {"X": src_b}, {"Scale": sc_b}, extern_kind="custom_c_abi", control=tile_control_noop()))
            if is_tr:
                if rot_den == 1:
                    src_pk = f"""bean ugemm_{prefix}_ftr{side}_{dt}(X: bf16[{c_dim}, {out_dim}], Scale: f32[1]) -> (Q: {dt}[{out_dim}, {ce_sym}]) {{
  par c in 0..{ce_sym} {{ par r in 0..{out_dim} {{ let inv_sc = 1.0 / Scale[0]
    Q[r, c] := {dt}(clamp(f32(X[c, r]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
                    pk_in = {"X": src_b, "Scale": sc_b}
                else:
                    src_pk = f"""bean ugemm_{prefix}_ftr{side}_{dt}_r{rot_den}(X: bf16[{c_dim}, {out_dim}], Scale: f32[1], off: i32) -> (Q: {dt}[{out_dim}, {ce_sym}]) {{
  par c in 0..{ce_sym} {{ par r in 0..{out_dim} {{ let inv_sc = 1.0 / Scale[0]
    Q[r, c] := {dt}(clamp(f32(X[clamp_idx(off + c, {c_dim}), r]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
                    pk_in = {"X": src_b, "Scale": sc_b, "off": off_name}
            else:
                if rot_den == 1:
                    src_pk = f"""bean ugemm_{prefix}_pkt{side}_{dt}(X: bf16[{out_dim}, {c_dim}], Scale: f32[1]) -> (Q: {dt}[{out_dim}, {ce_sym}]) {{
  par m in 0..{out_dim} {{ par k in 0..{ce_sym} {{ let inv_sc = 1.0 / Scale[0]
    Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
                    pk_in = {"X": src_b, "Scale": sc_b}
                else:
                    src_pk = f"""bean ugemm_{prefix}_pkt{side}_{dt}_r{rot_den}(X: bf16[{out_dim}, {c_dim}], Scale: f32[1], off: i32) -> (Q: {dt}[{out_dim}, {ce_sym}]) {{
  par m in 0..{out_dim} {{ par k in 0..{ce_sym} {{ let inv_sc = 1.0 / Scale[0]
    Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(off + k, {c_dim})]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }} }}
}}"""
                    pk_in = {"X": src_b, "Scale": sc_b, "off": off_name}
            stages.append(CapsuleStage(f"{prefix}_pk{side}", "gbean_v2", pk_in, {"Q": dst_q}, gbean_v2=_encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        return sc_b

    sa = _add_pack("a", x_buf, aq, r_dim, x_tr)
    sb = _add_pack("b", y_buf, bq, s_dim, y_tr)

    # Zero-FLOP exact unbiased Horvitz-Thompson epilogue gain (`* 2.0` / `* 4.0` when rot_den > 1)!
    gain_s = "" if rot_den == 1 else f" * {float(rot_den):.1f}"
    if sm == "row":
        src_mm = f"""bean ugemm_{prefix}_mmr_{dt}_r{rot_den}(A: {dt}[{r_dim}, {ce_sym}], B: {dt}[{s_dim}, {ce_sym}], SA: f32[{r_dim}], SB: f32[{s_dim}]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n]{gain_s}) }} }}
}}"""
    else:
        src_mm = f"""bean ugemm_{prefix}_mmt_{dt}_r{rot_den}(A: {dt}[{r_dim}, {ce_sym}], B: {dt}[{s_dim}, {ce_sym}], SA: f32[1], SB: f32[1]) -> (C: bf16[{r_dim}, {s_dim}]) {{
  par m in 0..{r_dim} {{ par n in 0..{s_dim} {{ C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0]{gain_s}) }} }}
}}"""
    gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 128, 128, 64, 4, 2, 3)
    stages.append(CapsuleStage(f"{prefix}_mm", "gbean_v2", {"A": aq, "B": bq, "SA": sa, "SB": sb}, {"C": z_buf}, gbean_v2=gf, control=tile_control_smem(32768)))
    rot_s = "F" if rot_den == 1 else f"U{100 // rot_den}"
    return stages, inters, derived, sops, f"{dt}:{rot_s}{sm[0].upper()}"


def assemble_unbiased_gemm_fb_capsule(
    f_cfg: Dict[str, Any],
    da_cfg: Dict[str, Any],
    db_cfg: Dict[str, Any],
) -> CBeanCapsule:
    # F:  A[M, K] @ B[N, K]^T -> C[M, N]               (neither transposed!)
    f_st, f_in, f_der, f_ops, f_tag = _build_unbiased_leg("f", "A", "B", "C", "M", "N", "K", x_tr=False, y_tr=False, **f_cfg)
    # dA: dC[M, N] @ B[N, K]  -> dA[M, K]              (B needs transpose from [N, K] -> [K, NE]!)
    da_st, da_in, da_der, da_ops, da_tag = _build_unbiased_leg("da", "dC", "B", "dA", "M", "K", "N", x_tr=False, y_tr=True, **da_cfg)
    # dB: dC[M, N]^T @ A[M, K] -> dB[N, K]             (dC & A both transposed from [M, *] -> [*, ME]!)
    db_st, db_in, db_der, db_ops, db_tag = _build_unbiased_leg("db", "dC", "A", "dB", "N", "K", "M", x_tr=True, y_tr=True, **db_cfg)

    fwd_ins = [Param("A", "bf16", ["M", "K"], is_output=False), Param("B", "bf16", ["N", "K"], is_output=False)]
    if int(f_cfg.get("rot_den", 1)) > 1:
        fwd_ins.append(Param("off_f", "i32", [], is_output=False))

    bwd_ins = [
        Param("dC", "bf16", ["M", "N"], is_output=False),
        Param("A", "bf16", ["M", "K"], is_output=False),
        Param("B", "bf16", ["N", "K"], is_output=False),
    ]
    if int(da_cfg.get("rot_den", 1)) > 1:
        bwd_ins.append(Param("off_da", "i32", [], is_output=False))
    if int(db_cfg.get("rot_den", 1)) > 1:
        bwd_ins.append(Param("off_db", "i32", [], is_output=False))

    bwd_outs = (
        Param("dA", "bf16", ["M", "K"], is_output=True),
        Param("dB", "bf16", ["N", "K"], is_output=True),
    )
    tag = f"F={f_tag}|dA={da_tag}|dB={db_tag}"
    return CBeanCapsule(
        name="unbiased_bf16_gemm_fb_cbean",
        io_sig=CapsuleIOSig(
            inputs=tuple(fwd_ins),
            outputs=(Param("C", "bf16", ["M", "N"], is_output=True),),
        ),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(name="ugemm_fwd", stages=tuple(f_st), intermediates=tuple(f_in)),
        bwd_dag=CapsuleDagSpec(
            name="ugemm_bwd",
            stages=tuple(da_st + db_st),
            intermediates=tuple(da_in + db_in),
            extra_io_inputs=tuple(bwd_ins),
            extra_io_outputs=bwd_outs,
        ),
        metadata={
            "derived_dims": {**f_der, **da_der, **db_der},
            "stage_ops": {**f_ops, **da_ops, **db_ops},
            "op_family": "unbiased_bf16_gemm_fb",
            "dag_tag": tag,
            "leg_cfgs": {"f": f_cfg, "da": da_cfg, "db": db_cfg},
        },
    )


def make_blank_slate_unbiased_gemm_fb_cbean() -> CBeanCapsule:
    d0 = {"kind": "dense", "dt": "bf16", "sm": "none", "rot_den": 1}
    return assemble_unbiased_gemm_fb_capsule(dict(d0), dict(d0), dict(d0))


# ============================================================================
# 2. Zero-Decode Multi-Stream (`dA || dB`) Executor & Custom-Op Support
# ============================================================================

@dataclass
class CompiledUnbiasedGemmFB:
    capsule: CBeanCapsule
    fwd_stages: List[CapsuleStage]
    bwd_stages: List[CapsuleStage]
    kernels: Dict[str, Any]
    io_specs: Dict[str, Any]
    rot_f: int
    rot_da: int
    rot_db: int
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

    def _run_stage(
        self,
        st: CapsuleStage,
        env: Dict[str, Any],
        dim_env: Dict[str, int],
        stage_ops: Dict[str, Any],
        stream_ptr: int,
    ) -> None:
        s_op = stage_ops.get(st.stage_id)
        if s_op is not None:
            if s_op.get("op") == "tensor_scale_slice":
                src_t = env[st.inputs["X"]]
                qmax = float(s_op["qmax"])
                rot_den = int(s_op["rot_den"])
                if rot_den > 1:
                    off = int(env[s_op["off_key"]])
                    c_tot = int(dim_env[s_op["c_dim"]])
                    ce = c_tot // rot_den
                    if s_op["is_tr"]:
                        sl = src_t[off : off + ce, :]
                    else:
                        sl = src_t[:, off : off + ce]
                else:
                    sl = src_t
                amax = sl.abs().amax().float()
                env[st.outputs["Scale"]] = (amax / qmax).clamp(min=1e-12).view(1)
                return
            raise ValueError(f"Unknown stage_op: {s_op}")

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
            raise RuntimeError(f"cbean ugemm stage {st.stage_id} failed rc={rc}")

    def forward(self, A: torch.Tensor, B: torch.Tensor, phase: int = 0) -> torch.Tensor:
        dev = A.device
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        meta = self.capsule.metadata or {}
        meta_dims = dict(meta.get("derived_dims", {}))
        stage_ops = dict(meta.get("stage_ops", {}))
        dim_env: Dict[str, int] = {"M": M, "N": N, "K": K}
        for sym in list(meta_dims.keys()):
            if sym.endswith("_f"):
                dim_env[sym] = _resolve_sym_dim(sym, dim_env, meta_dims)

        env: Dict[str, Any] = {"A": A, "B": B}
        if self.rot_f > 1:
            env["off_f"] = (int(phase) % self.rot_f) * (K // self.rot_f)
        for b in self.capsule.fwd_dag.intermediates:
            if b.name.startswith("f_S") and b.shape == ("1",):
                continue
            shp = tuple(_resolve_sym_dim(str(x), dim_env, meta_dims) for x in b.shape)
            env[b.name] = self._get_buf(f"f:{b.name}", shp, dev, _TORCH_DTYPE[b.dtype])
        env["C"] = torch.empty((M, N), device=dev, dtype=torch.bfloat16)

        s0 = torch.cuda.current_stream(dev).cuda_stream
        for st in self.fwd_stages:
            self._run_stage(st, env, dim_env, stage_ops, s0)
        return env["C"]

    def backward(self, dC: torch.Tensor, A: torch.Tensor, B: torch.Tensor, phase: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = dC.device
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        meta = self.capsule.metadata or {}
        meta_dims = dict(meta.get("derived_dims", {}))
        stage_ops = dict(meta.get("stage_ops", {}))
        dim_env: Dict[str, int] = {"M": M, "N": N, "K": K}
        for sym in list(meta_dims.keys()):
            if not sym.endswith("_f"):
                dim_env[sym] = _resolve_sym_dim(sym, dim_env, meta_dims)

        env: Dict[str, Any] = {"dC": dC, "A": A, "B": B}
        if self.rot_da > 1:
            env["off_da"] = (int(phase) % self.rot_da) * (N // self.rot_da)
        if self.rot_db > 1:
            env["off_db"] = (int(phase) % self.rot_db) * (M // self.rot_db)
        assert self.capsule.bwd_dag is not None
        for b in self.capsule.bwd_dag.intermediates:
            if (b.name.startswith("da_S") or b.name.startswith("db_S")) and b.shape == ("1",):
                continue
            shp = tuple(_resolve_sym_dim(str(x), dim_env, meta_dims) for x in b.shape)
            env[b.name] = self._get_buf(f"b:{b.name}", shp, dev, _TORCH_DTYPE[b.dtype])
        env["dA"] = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        env["dB"] = torch.empty((N, K), device=dev, dtype=torch.bfloat16)

        s0 = torch.cuda.current_stream(dev)
        s_db, (ev_pre, ev_db) = self._get_aux(dev)
        da_st = [st for st in self.bwd_stages if st.stage_id.startswith("da_")]
        db_st = [st for st in self.bwd_stages if st.stage_id.startswith("db_")]

        # Launch dA on main stream s0 and dB concurrently on aux stream s_db!
        ev_pre.record(s0)
        s_db.wait_event(ev_pre)
        with torch.cuda.stream(s_db):
            for st in db_st:
                self._run_stage(st, env, dim_env, stage_ops, s_db.cuda_stream)
            ev_db.record(s_db)
        for st in da_st:
            self._run_stage(st, env, dim_env, stage_ops, s0.cuda_stream)
        s0.wait_event(ev_db)
        return env["dA"], env["dB"]

    def fwd_bwd(self, A: torch.Tensor, B: torch.Tensor, dC: torch.Tensor, phase: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C = self.forward(A, B, phase=phase)
        dA, dB = self.backward(dC, A, B, phase=phase)
        return C, dA, dB


def compile_unbiased_gemm_fb(cap: CBeanCapsule, *, require_zero_spill: bool = False) -> CompiledUnbiasedGemmFB:
    assert cap.bwd_dag is not None
    cap.to_mega_graph("fwd").validate()
    cap.to_mega_graph("bwd").validate()
    fwd_ord = _topo_sort_stages(cap.fwd_dag)
    bwd_ord = _topo_sort_stages(cap.bwd_dag)
    meta = cap.metadata or {}
    stage_ops = dict(meta.get("stage_ops", {}))
    lcfgs = dict(meta.get("leg_cfgs", {}))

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
    return CompiledUnbiasedGemmFB(
        capsule=cap,
        fwd_stages=fwd_ord,
        bwd_stages=bwd_ord,
        kernels=kernels,
        io_specs=io_specs,
        rot_f=int(lcfgs.get("f", {}).get("rot_den", 1)),
        rot_da=int(lcfgs.get("da", {}).get("rot_den", 1)),
        rot_db=int(lcfgs.get("db", {}).get("rot_den", 1)),
    )


# ============================================================================
# 3. Free-Rein Mutations, Crossover & Universal 3-Metric Evaluator (ZERO corpus!)
# ============================================================================

def _sample_unbiased_leg_cfg(rng: random.Random, *, is_fwd: bool = False) -> Dict[str, Any]:
    u = rng.random()
    if u < 0.05:
        return {"kind": "dense", "dt": "bf16", "sm": "none", "rot_den": 1}
    dt = rng.choice(("i8", "i8", "f8e4m3", "f8e4m3", "f8e5m2"))
    sm = rng.choice(("row", "tensor"))
    if is_fwd:
        rot_den = 1 if rng.random() < 0.78 else 2
    else:
        rot_den = rng.choice((1, 2, 2, 4, 4, 4, 8, 8))
    return {"kind": "urot", "dt": dt, "sm": sm, "rot_den": rot_den}


def mutate_unbiased_gemm_fb(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert cap.bwd_dag is not None
    u = rng.random()
    # 1. Leaf `.gbean v2` bytecode + const_pool mutation on matmul stages only (prevents pack-index IMA!) (18%)
    if u < 0.18:
        on_bwd = rng.random() < 0.60
        dag = cap.bwd_dag if on_bwd else cap.fwd_dag
        mm_i = [i for i, s in enumerate(dag.stages) if s.stage_id.endswith("_mm") and s.kind == "gbean_v2" and s.gbean_v2 is not None]
        if mm_i:
            ti = rng.choice(mm_i)
            sts = list(dag.stages)
            sts[ti] = replace(sts[ti], gbean_v2=_mutate_stage_v2_phenotypic(sts[ti].gbean_v2, rng))
            return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts))) if on_bwd else replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 2. Unclamped `@cuda` schedule evolution on ANY matmul/pack/transpose stage (46%)
    if u < 0.64:
        on_bwd = rng.random() < 0.55
        dag = cap.bwd_dag if on_bwd else cap.fwd_dag
        mm_i = [i for i, s in enumerate(dag.stages) if s.stage_id.endswith("_mm") and s.gbean_v2 is not None]
        v2_i = mm_i if (mm_i and rng.random() < 0.75) else [i for i, s in enumerate(dag.stages) if s.kind == "gbean_v2" and s.gbean_v2 is not None]
        if v2_i:
            ti = rng.choice(v2_i)
            sts = list(dag.stages)
            sts[ti] = replace(sts[ti], gbean_v2=_mutate_stage_schedule_only(sts[ti].gbean_v2, rng))
            return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts))) if on_bwd else replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 3. Structural per-leg topology mutation (38%) — preserves tuned stages on untouched legs!
    lcfgs = dict((cap.metadata or {}).get("leg_cfgs", {}))
    f_c = dict(lcfgs.get("f", {"kind": "dense", "dt": "bf16", "sm": "none", "rot_den": 1}))
    da_c = dict(lcfgs.get("da", {"kind": "dense", "dt": "bf16", "sm": "none", "rot_den": 1}))
    db_c = dict(lcfgs.get("db", {"kind": "dense", "dt": "bf16", "sm": "none", "rot_den": 1}))
    which = rng.choice(("f", "da", "db", "both_bwd", "all"))
    if which in ("f", "all"):
        f_c = _sample_unbiased_leg_cfg(rng, is_fwd=True)
    if which in ("da", "both_bwd", "all"):
        da_c = _sample_unbiased_leg_cfg(rng, is_fwd=False)
    if which in ("db", "both_bwd", "all"):
        db_c = _sample_unbiased_leg_cfg(rng, is_fwd=False)
    cand = assemble_unbiased_gemm_fb_capsule(f_c, da_c, db_c)

    # Preserve already-evolved schedules on unchanged legs!
    old_f = {s.stage_id: s for s in cap.fwd_dag.stages}
    old_b = {s.stage_id: s for s in cap.bwd_dag.stages}
    nf = [old_f[s.stage_id] if (s.stage_id in old_f and old_f[s.stage_id].inputs == s.inputs and old_f[s.stage_id].outputs == s.outputs and which not in ("f", "all")) else s for s in cand.fwd_dag.stages]
    nb = []
    for s in cand.bwd_dag.stages:
        keep = (s.stage_id.startswith("da_") and which not in ("da", "both_bwd", "all")) or (s.stage_id.startswith("db_") and which not in ("db", "both_bwd", "all"))
        if keep and s.stage_id in old_b and old_b[s.stage_id].inputs == s.inputs and old_b[s.stage_id].outputs == s.outputs:
            nb.append(old_b[s.stage_id])
        else:
            nb.append(s)
    return replace(cand, fwd_dag=replace(cand.fwd_dag, stages=tuple(nf)), bwd_dag=replace(cand.bwd_dag, stages=tuple(nb)))


def mutate_unbiased_gemm_fb_sched(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    assert cap.bwd_dag is not None
    on_bwd = rng.random() < 0.65
    dag = cap.bwd_dag if on_bwd else cap.fwd_dag
    mm_i = [i for i, s in enumerate(dag.stages) if s.stage_id.endswith("_mm") and s.gbean_v2 is not None]
    v2_i = mm_i if (mm_i and rng.random() < 0.75) else [i for i, s in enumerate(dag.stages) if s.kind == "gbean_v2" and s.gbean_v2 is not None]
    if not v2_i:
        return cap
    ti = rng.choice(v2_i)
    sts = list(dag.stages)
    sts[ti] = replace(sts[ti], gbean_v2=_mutate_stage_schedule_only(sts[ti].gbean_v2, rng))
    return replace(cap, bwd_dag=replace(cap.bwd_dag, stages=tuple(sts))) if on_bwd else replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))


def crossover_unbiased_gemm_fb(a: CBeanCapsule, b: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    la = (a.metadata or {}).get("leg_cfgs", {})
    lb = (b.metadata or {}).get("leg_cfgs", {})
    if la and lb and rng.random() < 0.5:
        f_c = dict(la["f"] if rng.random() < 0.5 else lb["f"])
        da_c = dict(la["da"] if rng.random() < 0.5 else lb["da"])
        db_c = dict(la["db"] if rng.random() < 0.5 else lb["db"])
        return assemble_unbiased_gemm_fb_capsule(f_c, da_c, db_c)
    assert a.bwd_dag is not None and b.bwd_dag is not None
    bf = {s.stage_id: s for s in b.fwd_dag.stages}
    bb = {s.stage_id: s for s in b.bwd_dag.stages}
    changed = False
    nf = []
    for s in a.fwd_dag.stages:
        bs = bf.get(s.stage_id)
        if bs is not None and bs.inputs == s.inputs and bs.outputs == s.outputs and rng.random() < 0.5:
            nf.append(bs); changed = True
        else:
            nf.append(s)
    nb = []
    for s in a.bwd_dag.stages:
        bs = bb.get(s.stage_id)
        if bs is not None and bs.inputs == s.inputs and bs.outputs == s.outputs and rng.random() < 0.5:
            nb.append(bs); changed = True
        else:
            nb.append(s)
    if not changed:
        return mutate_unbiased_gemm_fb(a if rng.random() < 0.5 else b, rng)
    return replace(a, fwd_dag=replace(a.fwd_dag, stages=tuple(nf)), bwd_dag=replace(a.bwd_dag, stages=tuple(nb)))


def ugemm_fp(cap: CBeanCapsule) -> str:
    return hashlib.sha256(format_cbean(cap).encode("utf-8")).hexdigest()[:16]


def ugemm_desc(cap: CBeanCapsule) -> str:
    tag = (cap.metadata or {}).get("dag_tag", "dense")
    nf = len(cap.fwd_dag.stages)
    nb = len(cap.bwd_dag.stages) if cap.bwd_dag else 0
    return f"cbean[{tag}|f={nf},b={nb}]"


def ugemm_features(cap: CBeanCapsule) -> List[float]:
    f_gfs = [s.gbean_v2 for s in cap.fwd_dag.stages if s.gbean_v2]
    b_gfs = [s.gbean_v2 for s in (cap.bwd_dag.stages if cap.bwd_dag else ()) if s.gbean_v2]
    f0 = gbean_bytecode_features(f_gfs[-1]) if f_gfs else [0.0] * 14
    b0 = gbean_bytecode_features(b_gfs[-1]) if b_gfs else [0.0] * 14
    return [float(len(f_gfs)), float(len(b_gfs)), float(len(cap.fwd_dag.intermediates))] + f0 + b0


def _ns5(G: torch.Tensor) -> torch.Tensor:
    X = G.float()
    X = X / (X.norm() + 1e-12)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X


def _soft_sign(X: torch.Tensor) -> torch.Tensor:
    xf = X.float()
    eps = max(xf.pow(2).mean().sqrt().item() * 0.05, 1e-12)
    return xf / torch.sqrt(xf * xf + eps * eps)


def _rel_err(X: torch.Tensor, R: torch.Tensor) -> float:
    return float((X.float() - R.float()).norm().item() / max(R.float().norm().item(), 1e-12))


def _build_universal_3regime_suite(dev: torch.device, N: int = 1024, seed: int = 2026) -> List[Dict[str, Any]]:
    """3 universal network-agnostic adversarial tensor regimes (ZERO corpus!)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    suite: List[Dict[str, Any]] = []

    # Regime 1: Flat Isotropic Gaussian (step-1 init weights)
    A1 = (torch.randn((N, N), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    B1 = (torch.randn((N, N), generator=g, device=dev) * 0.02).to(torch.bfloat16)
    dC1 = (torch.randn((N, N), generator=g, device=dev) * 1e-2).to(torch.bfloat16)

    # Regime 2: Asymmetric post-SiLU + heavy-tailed LLM.int8() outlier channels
    A2 = F.silu(torch.randn((N, N), generator=g, device=dev))
    A2[:, :10] *= 30.0
    B2 = torch.randn((N, N), generator=g, device=dev) * 0.02
    B2[:10, :] *= 10.0
    dC2 = (torch.randn((N, N), generator=g, device=dev) / torch.rand((N, N), generator=g, device=dev).clamp(min=0.05)).clamp(-20.0, 20.0) * 1e-3

    # Regime 3: Tiny low-rank + spiky gradients (long-context T=8192 cross-entropy ~ 1e-6!)
    A3 = (torch.randn((N, N), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    B3 = (torch.randn((N, N), generator=g, device=dev) * 0.02).to(torch.bfloat16)
    U3 = torch.randn((N, 32), generator=g, device=dev)
    V3 = torch.randn((N, 32), generator=g, device=dev)
    dC3 = ((U3 @ V3.T) / math.sqrt(32.0) * 1e-6 + torch.randn((N, N), generator=g, device=dev) * 3e-7).to(torch.bfloat16)

    for name, A, B, dC in (
        ("iso", A1.contiguous(), B1.contiguous(), dC1.contiguous()),
        ("outlier", A2.to(torch.bfloat16).contiguous(), B2.to(torch.bfloat16).contiguous(), dC2.to(torch.bfloat16).contiguous()),
        ("tiny_1e-6", A3.contiguous(), B3.contiguous(), dC3.contiguous()),
    ):
        Cr = A.float() @ B.float().T
        dAr = dC.float() @ B.float()
        dBr = dC.float().T @ A.float()
        suite.append({
            "name": name, "A": A, "B": B, "dC": dC,
            "ref_C": Cr, "ref_dA": dAr, "ref_dB": dBr,
            "ss_dA": _soft_sign(dAr), "ss_dB": _soft_sign(dBr), "ns_dB": _ns5(dBr),
            "n_C": max(Cr.norm().item(), 1e-12),
            "n_dA": max(dAr.norm().item(), 1e-12),
            "n_dB": max(dBr.norm().item(), 1e-12),
        })
    return suite


def _eval_universal_metrics(comp: CompiledUnbiasedGemmFB, suite: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Measure persistent bias (S=8 cycle average covering rot_den in {1,2,4,8}) + worst-case 3-regime metrics."""
    S = 8  # Covers rot_den in {1, 2, 4, 8} cleanly with exact zero bias!
    pers_bias = 0.0
    mean_log_norm = 0.0
    step_log_norm = 0.0
    adam_cycle = 0.0
    muon_cycle = 0.0
    step_var = 0.0
    fwd_step_err = 0.0

    for reg in suite:
        A, B, dC = reg["A"], reg["B"], reg["dC"]
        acc_C = torch.zeros_like(reg["ref_C"])
        acc_dA = torch.zeros_like(reg["ref_dA"])
        acc_dB = torch.zeros_like(reg["ref_dB"])
        C0 = dA0 = dB0 = None
        for ph in range(S):
            C, dA, dB = comp.fwd_bwd(A, B, dC, phase=ph)
            if not (torch.isfinite(C).all() and torch.isfinite(dA).all() and torch.isfinite(dB).all()):
                return {"finite": False}
            Cf, dAf, dBf = C.float(), dA.float(), dB.float()
            if ph == 0:
                C0, dA0, dB0 = Cf, dAf, dBf
            acc_C.add_(Cf)
            acc_dA.add_(dAf)
            acc_dB.add_(dBf)
        mC, mdA, mdB = acc_C / float(S), acc_dA / float(S), acc_dB / float(S)
        assert C0 is not None and dA0 is not None and dB0 is not None

        # 1. Persistent bias across full cycle S=4
        pb_f = _rel_err(mC, reg["ref_C"])
        pb_a = _rel_err(mdA, reg["ref_dA"])
        pb_b = _rel_err(mdB, reg["ref_dB"])
        pers_bias = max(pers_bias, pb_f, pb_a, pb_b)

        # 2. Cycle-mean & single-step log-norm distortion
        for X, rn in ((mC, reg["n_C"]), (mdA, reg["n_dA"]), (mdB, reg["n_dB"])):
            mean_log_norm = max(mean_log_norm, abs(math.log(max(X.norm().item(), 1e-12) / rn)))
        for X, rn in ((C0, reg["n_C"]), (dA0, reg["n_dA"]), (dB0, reg["n_dB"])):
            step_log_norm = max(step_log_norm, abs(math.log(max(X.norm().item(), 1e-12) / rn)))

        # 3. Optimizer direction fidelity (AdamW soft-sign + Muon NS5 polar factor on cycle average!)
        adam_cycle = max(adam_cycle, pb_f, _rel_err(_soft_sign(mdA), reg["ss_dA"]), _rel_err(_soft_sign(mdB), reg["ss_dB"]))
        muon_cycle = max(muon_cycle, _rel_err(_ns5(mdB), reg["ns_dB"]))

        # 4. Single-step variance around unbiased cycle mean (and forward step error)
        fwd_step_err = max(fwd_step_err, _rel_err(C0, reg["ref_C"]))
        step_var = max(
            step_var,
            _rel_err(C0, mC),
            _rel_err(dA0, mdA),
            _rel_err(dB0, mdB),
        )

    # Composite quality error for Pareto front: prioritizes zero persistent bias + forward fidelity + low variance!
    pareto_err = pers_bias + 0.15 * adam_cycle + 0.10 * muon_cycle + 0.12 * step_var + 0.50 * max(0.0, fwd_step_err - 0.10)
    return {
        "finite": True,
        "pers_bias": pers_bias,
        "mean_log_norm": mean_log_norm,
        "step_log_norm": step_log_norm,
        "adam_cycle": adam_cycle,
        "muon_cycle": muon_cycle,
        "step_var": step_var,
        "fwd_step_err": fwd_step_err,
        "pareto_err": pareto_err,
    }


@dataclass
class UnbiasedGemmFBRecord:
    fingerprint: str
    desc: str
    cbean_text: str
    speedup_fb: float
    speedup_f: float
    pers_bias: float
    mean_log_norm: float
    step_log_norm: float
    adam_cycle: float
    muon_cycle: float
    step_var: float
    pareto_err: float
    feasible: bool
    trainable: bool
    mean_bean_fb_ms: float
    mean_base_fb_ms: float
    compile_s: float
    tag: str = ""


def _compute_pareto(records: Sequence[UnbiasedGemmFBRecord]) -> List[UnbiasedGemmFBRecord]:
    pool = [r for r in records if r.trainable] or [r for r in records if r.feasible] or list(records)
    by_fp: Dict[str, UnbiasedGemmFBRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.speedup_fb > prev.speedup_fb:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[UnbiasedGemmFBRecord] = []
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


def evolve_unbiased_gemm_fb(
    *,
    workloads: Sequence[Dict[str, Any]],
    max_pers_bias: float = 0.12,
    max_mean_log_norm: float = 0.08,
    max_step_log_norm: float = 2.20,
    max_adam_cycle: float = 0.28,
    max_muon_cycle: float = 0.28,
    max_step_var: Optional[float] = None,
    time_budget_s: float = 720.0,
    max_evals: Optional[int] = None,
    require_zero_spill: bool = False,
    optimizer: Any = None,
    compile_workers: int = 6,
    device: str = "cuda:0",
    seed: int = 20261245,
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
        u_suite = _build_universal_3regime_suite(dev, N=1024, seed=seed + 11)

        if verbose:
            print(
                f"[unbiased-gemm-fb] GPU={gpu_name} ({arch}) | 100% pure-Bean unbiased F+dA+dB | budget={time_budget_s:.0f}s\n"
                f"[unbiased-gemm-fb] Universal 3-regime gates: pers_bias<={max_pers_bias}, mean_log_norm<={max_mean_log_norm}, "
                f"adam_cycle<={max_adam_cycle}, muon_cycle<={max_muon_cycle} (ZERO corpus!)",
                flush=True,
            )
            for wl in workloads:
                print(f"[unbiased-gemm-fb]   {wl['name']:12s}: cuBLAS fwd={wl['base_f_ms']:.3f}ms, fwd+bwd={wl['base_fb_ms']:.3f}ms", flush=True)

        seed_cap = make_blank_slate_unbiased_gemm_fb_cbean()
        records: List[UnbiasedGemmFBRecord] = []
        n_failed = 0
        best_train: Optional[UnbiasedGemmFBRecord] = None

        space = EvolutionSpace(
            seeds=[seed_cap],
            fingerprint_fn=ugemm_fp,
            mutate_fn=mutate_unbiased_gemm_fb,
            crossover_fn=crossover_unbiased_gemm_fb,
            schedule_mutate_fn=mutate_unbiased_gemm_fb_sched,
            mechanism_fn=lambda c: str((c.metadata or {}).get("dag_tag", "dense")),
            features_fn=ugemm_features,
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)

        def _save_ckpt() -> Dict[str, Any]:
            pf = _compute_pareto(records)
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "unbiased_bf16_gemm_fb_cbean_dag",
                "cbean_version": 1,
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
                tmp = out_json.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                tmp.replace(out_json)
            if out_cbean_dir is not None and pf:
                out_cbean_dir.mkdir(parents=True, exist_ok=True)
                for i, r in enumerate(pf[:10]):
                    parse_cbean_text(r.cbean_text)
                    (out_cbean_dir / f"pareto_{i:02d}_{r.fingerprint[:8]}.cbean").write_text(r.cbean_text, encoding="utf-8")
            return payload

        def _compile_one(cand: CBeanCapsule):
            try:
                t0 = time.perf_counter()
                comp = compile_unbiased_gemm_fb(cand, require_zero_spill=require_zero_spill)
                return comp, time.perf_counter() - t0, None
            except Exception as exc:
                return None, 0.0, exc

        n_workers = max(1, int(compile_workers))
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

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
                    fp = ugemm_fp(cand)
                    mech = str((cand.metadata or {}).get("dag_tag", "dense"))
                    if c_err is not None or comp is None:
                        n_failed += 1
                        if verbose and (n_failed <= 5 or n_failed % 25 == 0):
                            print(f"[unbiased-gemm-fb] compile err #{n_failed} ({mech}): {type(c_err).__name__}: {c_err}", flush=True)
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    try:
                        # Step 1: Universal 3-regime zero-corpus accuracy & persistent-bias check (~3ms!)
                        um = _eval_universal_metrics(comp, u_suite)
                        if not um.get("finite", False):
                            n_failed += 1
                            opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                            continue

                        feas = bool(
                            um["pers_bias"] <= max_pers_bias
                            and um["mean_log_norm"] <= max_mean_log_norm
                            and um["step_log_norm"] <= max_step_log_norm
                            and um["adam_cycle"] <= max_adam_cycle
                            and um["muon_cycle"] <= max_muon_cycle
                            and (max_step_var is None or um["step_var"] <= max_step_var)
                        )

                        # Step 2: Benchmark L2-flushed speed across Llama-7B shapes (warm probe bailout on wl 0!)
                        bean_fb_l, base_fb_l, bean_f_l, base_f_l = [], [], [], []
                        slow_bail = False
                        for wi, wl in enumerate(workloads):
                            if wi == 0:
                                comp.fwd_bwd(wl["A"], wl["B"], wl["dC"], phase=0)
                                torch.cuda.synchronize(dev)
                                ev0.record(); comp.fwd_bwd(wl["A"], wl["B"], wl["dC"], phase=1); ev1.record()
                                torch.cuda.synchronize(dev)
                                p_ms = max(ev0.elapsed_time(ev1), 1e-4)
                                if p_ms > max(wl["base_fb_ms"] * 4.5, 12.0) or not feas:
                                    bean_fb_l.append(p_ms); base_fb_l.append(wl["base_fb_ms"])
                                    bean_f_l.append(p_ms * 0.33); base_f_l.append(wl["base_f_ms"])
                                    slow_bail = not feas or p_ms > max(wl["base_fb_ms"] * 4.5, 12.0)
                                    break
                            ms_fb = _bench_l2_flushed_ms(lambda wl=wl: comp.fwd_bwd(wl["A"], wl["B"], wl["dC"], phase=0), flush_buf, warmup=2, iters=bench_iters)
                            ms_f = _bench_l2_flushed_ms(lambda wl=wl: comp.forward(wl["A"], wl["B"], phase=0), flush_buf, warmup=1, iters=max(3, bench_iters - 1))
                            bean_fb_l.append(ms_fb); base_fb_l.append(wl["base_fb_ms"])
                            bean_f_l.append(ms_f); base_f_l.append(wl["base_f_ms"])

                        spd_fb = sum(base_fb_l) / max(sum(bean_fb_l), 1e-12) if bean_fb_l else 0.0
                        spd_f = sum(base_f_l) / max(sum(bean_f_l), 1e-12) if bean_f_l else 0.0
                        train_ok = bool(feas and not slow_bail and um["fwd_step_err"] <= 1.25)

                        if train_ok and (best_train is None or spd_fb > best_train.speedup_fb):
                            v_fb = [_bench_l2_flushed_ms(lambda wl=wl: comp.fwd_bwd(wl["A"], wl["B"], wl["dC"], phase=0), flush_buf, warmup=3, iters=10) for wl in workloads]
                            bean_fb_l = v_fb
                            base_fb_l = [wl["base_fb_ms"] for wl in workloads]
                            spd_fb = sum(base_fb_l) / max(sum(bean_fb_l), 1e-12)

                        rec = UnbiasedGemmFBRecord(
                            fingerprint=fp,
                            desc=ugemm_desc(cand),
                            cbean_text=format_cbean(cand),
                            speedup_fb=round(spd_fb, 4),
                            speedup_f=round(spd_f, 4),
                            pers_bias=round(um["pers_bias"], 4),
                            mean_log_norm=round(um["mean_log_norm"], 4),
                            step_log_norm=round(um["step_log_norm"], 4),
                            adam_cycle=round(um["adam_cycle"], 4),
                            muon_cycle=round(um["muon_cycle"], 4),
                            step_var=round(um["step_var"], 4),
                            pareto_err=round(um["pareto_err"], 4),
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
                            print(f"[unbiased-gemm-fb] eval err #{n_failed} ({mech}): {_emsg}", flush=True)
                        if any(k in _emsg.lower() for k in ("illegal memory", "unspecified launch failure", "device-side assert")):
                            _save_ckpt()
                            raise RuntimeError(f"Sticky CUDA error on {device}; saved checkpoint: {_emsg}") from _exc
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
                            error=float(min(rec.pareto_err, 99.0)),
                            cosine=float(max(0.0, 1.0 - rec.pers_bias)),
                            feasible=bool(rec.feasible),
                            trainable=bool(rec.trainable),
                            mechanism=mech,
                            payload=rec,
                        ),
                    )
                    if verbose and (len(records) <= 10 or rec.trainable or len(records) % 20 == 0):
                        el = time.perf_counter() - t_start
                        st_s = "PASS " if rec.trainable else ("feas " if rec.feasible else "skip ")
                        print(
                            f"[unbiased-gemm-fb] #{len(records):03d} ({el:5.1f}s) [{st_s}] fb={rec.speedup_fb:5.2f}x (F={rec.speedup_f:4.2f}x) "
                            f"bias={rec.pers_bias:.4f} var={rec.step_var:.3f} adam={rec.adam_cycle:.3f} muon={rec.muon_cycle:.3f} | {rec.desc}",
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
            print(f"\n[unbiased-gemm-fb] Done in {payload['elapsed_s']:.1f}s: {payload['n_evaluated']} evals, {payload['n_trainable']} PASS, {len(pf)} Pareto points, {n_failed} failed", flush=True)
            for i, p in enumerate(pf):
                print(
                    f"  P{i:02d} fb={p['speedup_fb']:5.2f}x F={p['speedup_f']:4.2f}x bias={p['pers_bias']:.4f} "
                    f"var={p['step_var']:.3f} adam={p['adam_cycle']:.3f} muon={p['muon_cycle']:.3f} | {p['desc']}",
                    flush=True,
                )
        return payload
