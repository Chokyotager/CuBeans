"""Joint Trainable `(Fwd, dX, dW)` `.cbean` Free-Rein Evolver (`gemm/sparse_evo/joint_cbean.py`).

Co-evolves complete, trainable pure-Bean linear operators as genuine Bean `v0.5.1` `.cbean`
capsules (`bean_cbean.CBeanCapsule`) whose leaves are 100% pure `.gbean v2` kernels:
  - **External I/O (`io_sig`)**: `(X: bf16[M, K], W: bf16[N, K]) -> (Y: bf16[M, N])`
  - **Backward DAG (`bwd_dag`)**: `dY: bf16[M, N] -> (dX: bf16[M, K], dW: bf16[N, K])`
  - **Zero handwritten CUDA, zero cuBLAS / cuBLASLt / cuSPARSELt inside candidates.**

Key co-evolution mechanisms that unlock BOTH speed AND trainability:
  1. **Three independently & jointly evolved `.gbean v2` legs (`fwd`, `dx`, `dw`)**:
     Each leg evolves its own dtype (`bf16`, `f16`, `i8`, `f8e4m3`, `f8e5m2`), contraction-axis
     sparsity (`dense`, dynamic `topE` energy selection, CountSketch `fold2x`), scale mode
     (`row` dynamic amax vs `tensor`), unbiased variance-compensation scale, raw 120-op
     `.gbean v2` bytecodes, multi-scale `consts`/`iconsts`, and full unclamped `@cuda` schedules.
  2. **Cross-pass `Fwd -> Bwd` quantization reuse (`reuse_fwd_q`)**:
     When `Fwd` quantizes `X`/`W` with tensor scale in 8-bit, `Bwd` saves `(Xq, Sx, Wq, Sw)` and
     uses pure-Bean 1-byte transpose (`tr_q`, `~0.035 ms`) or gathered 1-byte transpose (`tr_q_g`,
     `~0.013 ms`) directly — avoiding BF16 transposes AND redundant re-quantization!
  3. **Fused token-sparse `dW` & channel-sparse `dX` (`pack_tg` + `score_m`)**:
     For `dW = dY^T @ X`, pure-Bean `score_m` (`0.010 ms`) selects top-gradient-energy tokens `M`
     and fused `pack_tg` (`0.057 ms`) gathers+transposes+quantizes ONLY those `ME` rows directly
     into `[N, ME]` / `[K, ME]` — zero full-matrix transpose of `dY` or `X`!
  4. **Concurrent `dX || dW` stream overlap (`bwd_stream_overlap`)**:
     Since `dX = dY @ W` and `dW = dY^T @ X` are data-independent, launches them concurrently.
  5. **Strict Dual Accuracy Gate + Live Micro-Training Trainability Probe**:
     Gates every candidate on ALL THREE legs (`Y`, `dX`, `dW`) simultaneously:
       `max(rel_rmse_Y, rel_rmse_dX, rel_rmse_dW) <= max_error` (default `0.50`)
       AND `min(cos_Y, cos_dX, cos_dW) >= min_cosine` (default `0.90`)
     Every feasible candidate then runs a fast live 20-step 2-layer Transformer training probe
     against `cuBLAS BF16` so evolution directly optimizes trainable wall-clock speed!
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
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    GBeanV2Pair,
    K_BLOCK_CHOICES,
    _TORCH_DTYPE,
    _compile_single_gbean,
    _encode_gbean_v2,
    _enforce_gbean_cores,
    _get_samp_idx,
    _gpu_tensor_scale,
    compile_gbean_v2_pair,
    crossover_gbean_v2_pairs,
    make_gbean_v2_pair,
    mutate_gbean_v2,
    mutate_gbean_v2_pair,
)
from gemm.sparse_evo.stage1_pareto import (
    PORTFOLIOS_DIR,
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
    make_realistic_training_pair,
)
from gemm.sparse_evo.synthesizer import _launch_bean

ensure_bean_on_path()
from bean_ast import Param
from bean_cbean import (
    CBeanCapsule,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    CapsuleStateParam,
    format_cbean,
    parse_cbean_text,
    tile_control_noop,
    tile_control_smem,
)
from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_source
from bean_mega_ir import MegaBuffer


DEFAULT_JOINT_SHAPES: Tuple[Tuple[str, int, int, int], ...] = (
    ("mlp_up", 2048, 4096, 1536),
    ("sq_2k", 2048, 2048, 2048),
    ("mlp_down", 2048, 1536, 2048),
)

_HELPER_GBEAN_CACHE: Dict[str, GBeanFile] = {}
_HELPER_KERN_CACHE: Dict[str, Any] = {}


def _get_helper_gbean(kind: str, dtype: str = "bf16") -> GBeanFile:
    key = f"{kind}:{dtype}"
    gf = _HELPER_GBEAN_CACHE.get(key)
    if gf is not None:
        return gf

    if kind == "tr":
        src = (
            f"bean jt_tr_{dtype}(X: {dtype}[R, C]) -> (Y: {dtype}[C, R]) {{\n"
            f"  par c in 0..C {{\n"
            f"    par r in 0..R {{\n"
            f"      Y[c, r] := X[r, c]\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    elif kind == "tr_g":
        src = (
            f"bean jt_tr_g_{dtype}(X: {dtype}[R, C], Idx: i32[RE]) -> (Y: {dtype}[C, RE]) {{\n"
            f"  par c in 0..C {{\n"
            f"    par ri in 0..RE {{\n"
            f"      Y[c, ri] := X[clamp_idx(Idx[ri], R), c]\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    elif kind == "score_m":
        src = (
            "bean jt_score_m(A: bf16[M, N], B: bf16[M, K], SampA: i32[S], SampB: i32[S]) -> (Score: f32[M]) {\n"
            "  par m in 0..M {\n"
            "    let ea = tile_fold j in 0..S using Sum { abs(f32(A[m, clamp_idx(SampA[j], N)])) }\n"
            "    let eb = tile_fold k in 0..S using Sum { abs(f32(B[m, clamp_idx(SampB[k], K)])) }\n"
            "    Score[m] := ea * eb\n"
            "  }\n"
            "}\n"
        )
    elif kind == "score_c":
        src = (
            "bean jt_score_c(dY: bf16[M, N], W: bf16[N, K], SampM: i32[S], SampK: i32[S]) -> (Score: f32[N]) {\n"
            "  par n in 0..N {\n"
            "    let ea = tile_fold i in 0..S using Sum { abs(f32(dY[clamp_idx(SampM[i], M), n])) }\n"
            "    let eb = tile_fold j in 0..S using Sum { abs(f32(W[n, clamp_idx(SampK[j], K)])) }\n"
            "    Score[n] := ea * eb\n"
            "  }\n"
            "}\n"
        )
    elif kind == "pack_tg_row":
        qmax = 448.0 if dtype == "f8e4m3" else (57344.0 if dtype == "f8e5m2" else 127.0)
        src = (
            f"bean jt_pack_tg_r_{dtype}(X: bf16[R, C], Idx: i32[RE]) -> (Q: {dtype}[C, RE], S: f32[C]) {{\n"
            f"  par c in 0..C {{\n"
            f"    let amax = tile_fold ri in 0..RE using Max {{ abs(f32(X[clamp_idx(Idx[ri], R), c])) }}\n"
            f"    let sc = max(amax / {qmax:.1f}, 1e-6)\n"
            f"    let inv = 1.0 / sc\n"
            f"    S[c] := sc\n"
            f"    par ri in 0..RE {{\n"
            f"      Q[c, ri] := {dtype}(clamp(f32(X[clamp_idx(Idx[ri], R), c]) * inv, -{qmax:.1f}, {qmax:.1f}))\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    elif kind == "pack_tg_tensor":
        qmax = 448.0 if dtype == "f8e4m3" else (57344.0 if dtype == "f8e5m2" else 127.0)
        src = (
            f"bean jt_pack_tg_t_{dtype}(X: bf16[R, C], Idx: i32[RE], Scale: f32[1]) -> (Q: {dtype}[C, RE]) {{\n"
            f"  par ri in 0..RE {{\n"
            f"    let inv = 1.0 / Scale[0]\n"
            f"    par c in 0..C {{\n"
            f"      Q[c, ri] := {dtype}(clamp(f32(X[clamp_idx(Idx[ri], R), c]) * inv, -{qmax:.1f}, {qmax:.1f}))\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    elif kind == "pack_tg_flt":
        cast_e = "f16" if dtype == "f16" else "bf16"
        src = (
            f"bean jt_pack_tg_f_{dtype}(X: bf16[R, C], Idx: i32[RE]) -> (Q: {dtype}[C, RE]) {{\n"
            f"  par c in 0..C {{\n"
            f"    par ri in 0..RE {{\n"
            f"      Q[c, ri] := {cast_e}(f32(X[clamp_idx(Idx[ri], R), c]))\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    else:
        raise ValueError(f"Unknown helper kind: {kind}")

    gf = _encode_gbean_v2(src, prefer_fast_tc=False)
    _HELPER_GBEAN_CACHE[key] = gf
    return gf


def _get_helper_kernel(kind: str, dtype: str = "bf16") -> Any:
    key = f"{kind}:{dtype}"
    kern = _HELPER_KERN_CACHE.get(key)
    if kern is None:
        kern = _compile_single_gbean(_get_helper_gbean(kind, dtype))
        _HELPER_KERN_CACHE[key] = kern
    return kern


def _pure_bean_transpose(X: torch.Tensor, dtype: str) -> torch.Tensor:
    Xc = X.contiguous()
    R, C = int(Xc.shape[0]), int(Xc.shape[1])
    Y = torch.empty((C, R), device=Xc.device, dtype=_TORCH_DTYPE[dtype])
    _launch_bean(_get_helper_kernel("tr", dtype), (Xc.data_ptr(), Y.data_ptr()), {"R": R, "C": C})
    return Y


def _pure_bean_transpose_gather(X: torch.Tensor, Idx: torch.Tensor, dtype: str) -> torch.Tensor:
    Xc = X.contiguous()
    R, C = int(Xc.shape[0]), int(Xc.shape[1])
    RE = int(Idx.shape[0])
    Y = torch.empty((C, RE), device=Xc.device, dtype=_TORCH_DTYPE[dtype])
    _launch_bean(
        _get_helper_kernel("tr_g", dtype),
        (Xc.data_ptr(), Idx.data_ptr(), Y.data_ptr()),
        {"R": R, "C": C, "RE": RE},
    )
    return Y


def _select_topk_indices(scores: torch.Tensor, keep: int, block: int) -> torch.Tensor:
    L = int(scores.shape[0])
    keep = max(32, min(L, (keep // 32) * 32))
    if keep >= L:
        return torch.arange(L, device=scores.device, dtype=torch.int32)
    b = max(1, min(int(block), keep))
    while b > 1 and (L % b != 0 or keep % b != 0):
        b //= 2
    if b <= 1:
        idx = torch.topk(scores, keep, largest=True, sorted=False).indices
        return idx.sort().values.to(torch.int32).contiguous()
    nb = L // b
    kb = keep // b
    b_scores = scores.view(nb, b).sum(dim=1)
    top_b = torch.topk(b_scores, kb, largest=True, sorted=False).indices.sort().values
    offs = torch.arange(b, device=scores.device, dtype=torch.int64)
    return (top_b.unsqueeze(1) * b + offs.unsqueeze(0)).reshape(-1).to(torch.int32).contiguous()


# ============================================================================
# 1. Joint Trainable `.cbean` Genome (`JointTrainableCBean`)
# ============================================================================

@dataclass(frozen=True)
class JointTrainableCBean:
    """Co-evolved trainable `(Fwd, dX, dW)` operator backed by `.cbean` + `.gbean v2` leaves."""

    fwd: GBeanV2Pair
    dx: GBeanV2Pair
    dw: GBeanV2Pair
    reuse_fwd_q: bool = True            # Reuse Fwd's 8-bit Xq/Wq in Bwd when compatible (tensor scale, dense)
    bwd_stream_overlap: bool = True     # Overlap dX and dW on concurrent CUDA streams
    fused_bwd_gather: bool = True       # Use fused pack_tg / tr_g + score_m for sparse dW/dX (0 full transpose!)
    fwd_scale: float = 1.0              # Evolvable variance/unbiased compensation scale for Fwd
    dx_scale: float = 1.0               # Evolvable variance/unbiased compensation scale for dX
    dw_scale: float = 1.0               # Evolvable variance/unbiased compensation scale for dW
    score_m_gbean: Optional[GBeanFile] = None  # Evolvable pure-Bean token-energy scorer for dW

    def fingerprint(self) -> str:
        raw = json.dumps({
            "fwd": self.fwd.fingerprint(),
            "dx": self.dx.fingerprint(),
            "dw": self.dw.fingerprint(),
            "reuse_fwd_q": self.reuse_fwd_q,
            "bwd_stream_overlap": self.bwd_stream_overlap,
            "fused_bwd_gather": self.fused_bwd_gather,
            "scales": [round(self.fwd_scale, 4), round(self.dx_scale, 4), round(self.dw_scale, 4)],
            "score_m": format_gbean_file(self.score_m_gbean) if self.score_m_gbean is not None else None,
        }, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def short_desc(self) -> str:
        def _leg_tag(p: GBeanV2Pair, sc: float) -> str:
            if p.k_selector in ("sp24", "mixed_mc"):
                scs = f"*{sc:.2f}" if abs(sc - 1.0) > 0.02 else ""
                return f"{p.dtype}:{p.k_selector}{scs}"
            if p.pack_gbean is None:
                return f"{p.dtype}"
            kf = (
                f"f{p.fold_k}x" if p.fold_k > 1
                else (f"E{int(round(p.k_frac * 100))}" if p.k_selector == "energy" else f"k{int(round(p.k_frac * 100))}")
            )
            sm = "T" if p.scale_mode == "tensor" else ("R" if p.scale_mode == "row" else "")
            scs = f"*{sc:.2f}" if abs(sc - 1.0) > 0.02 else ""
            return f"{p.dtype}:{kf}{sm}{scs}"
        flags = []
        if self.reuse_fwd_q:
            flags.append("rq")
        if self.bwd_stream_overlap:
            flags.append("ovl")
        if self.fused_bwd_gather:
            flags.append("fg")
        fl = ",".join(flags)
        return (
            f"cbean[F={_leg_tag(self.fwd, self.fwd_scale)}|"
            f"dX={_leg_tag(self.dx, self.dx_scale)}|"
            f"dW={_leg_tag(self.dw, self.dw_scale)}]({fl})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "joint_trainable_cbean": True,
            "fwd": self.fwd.to_dict(),
            "dx": self.dx.to_dict(),
            "dw": self.dw.to_dict(),
            "reuse_fwd_q": bool(self.reuse_fwd_q),
            "bwd_stream_overlap": bool(self.bwd_stream_overlap),
            "fused_bwd_gather": bool(self.fused_bwd_gather),
            "fwd_scale": float(self.fwd_scale),
            "dx_scale": float(self.dx_scale),
            "dw_scale": float(self.dw_scale),
            "score_m_gbean_v2_text": (
                format_gbean_file(self.score_m_gbean) if self.score_m_gbean is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "JointTrainableCBean":
        sm_txt = d.get("score_m_gbean_v2_text")
        return cls(
            fwd=GBeanV2Pair.from_dict(d["fwd"]),
            dx=GBeanV2Pair.from_dict(d["dx"]),
            dw=GBeanV2Pair.from_dict(d["dw"]),
            reuse_fwd_q=bool(d.get("reuse_fwd_q", True)),
            bwd_stream_overlap=bool(d.get("bwd_stream_overlap", True)),
            fused_bwd_gather=bool(d.get("fused_bwd_gather", True)),
            fwd_scale=float(d.get("fwd_scale", 1.0)),
            dx_scale=float(d.get("dx_scale", 1.0)),
            dw_scale=float(d.get("dw_scale", 1.0)),
            score_m_gbean=parse_gbean_source(sm_txt) if sm_txt else None,
        )

    def to_cbean_capsule(self, name: str = "joint_trainable_linear") -> CBeanCapsule:
        """Materialize this joint operator as a genuine Bean v0.5.1 `CBeanCapsule` (`cbean 1`)."""
        io_sig = CapsuleIOSig(
            inputs=(
                Param("X", "bf16", ["M", "K"], is_output=False),
                Param("W", "bf16", ["N", "K"], is_output=False),
            ),
            outputs=(Param("Y", "bf16", ["M", "N"], is_output=True),),
        )
        state_params: List[CapsuleStateParam] = []

        # --- Forward DAG ---
        fwd_stages: List[CapsuleStage] = []
        fwd_inter: List[MegaBuffer] = []
        if self.fwd.pack_gbean is None:
            fwd_stages.append(
                CapsuleStage(
                    stage_id="fwd_mm",
                    kind="gbean_v2",
                    inputs={"A": "X", "B": "W"},
                    outputs={"C": "Y"},
                    gbean_v2=self.fwd.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )
        else:
            f_dt = self.fwd.dtype
            f_ksym = "KF" if self.fwd.k_frac < 0.999 else "K"
            if self.fwd.score_gbean is not None:
                fwd_inter.append(MegaBuffer("FwdScoreK", "f32", ("K",), kind="activation", owner="megakernel"))
                state_params.append(CapsuleStateParam("SampFwd", "i32", ("SF",), init_kind="custom"))
                fwd_stages.append(
                    CapsuleStage(
                        stage_id="fwd_score_k",
                        kind="gbean_v2",
                        inputs={"A": "X", "B": "W", "SampM": "SampFwd", "SampN": "SampFwd"},
                        outputs={"Score": "FwdScoreK"},
                        gbean_v2=self.fwd.score_gbean,
                        control=tile_control_noop(),
                        regs_per_thread_est=24,
                    )
                )
            fwd_inter.append(MegaBuffer("Xq", f_dt, ("M", f_ksym), kind="activation", owner="megakernel"))
            fwd_inter.append(MegaBuffer("Wq", f_dt, ("N", f_ksym), kind="activation", owner="megakernel"))
            if self.fwd.scale_mode == "row":
                fwd_inter.append(MegaBuffer("Sx", "f32", ("M",), kind="activation", owner="megakernel"))
                fwd_inter.append(MegaBuffer("Sw", "f32", ("N",), kind="activation", owner="megakernel"))
                px_out = {"Q": "Xq", "Scale": "Sx"}
                pw_out = {"Q": "Wq", "Scale": "Sw"}
                mm_in = {"A": "Xq", "B": "Wq", "SA": "Sx", "SB": "Sw"}
            elif self.fwd.scale_mode == "tensor":
                state_params.append(CapsuleStateParam("SxT", "f32", ("1",), init_kind="ones"))
                state_params.append(CapsuleStateParam("SwT", "f32", ("1",), init_kind="ones"))
                px_out = {"Q": "Xq"}
                pw_out = {"Q": "Wq"}
                mm_in = {"A": "Xq", "B": "Wq", "SA": "SxT", "SB": "SwT"}
            else:
                px_out = {"Q": "Xq"}
                pw_out = {"Q": "Wq"}
                mm_in = {"A": "Xq", "B": "Wq"}
            fwd_stages.append(
                CapsuleStage(
                    stage_id="fwd_pack_x",
                    kind="gbean_v2",
                    inputs={"X": "X"},
                    outputs=px_out,
                    gbean_v2=self.fwd.pack_gbean,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
            fwd_stages.append(
                CapsuleStage(
                    stage_id="fwd_pack_w",
                    kind="gbean_v2",
                    inputs={"X": "W"},
                    outputs=pw_out,
                    gbean_v2=self.fwd.pack_gbean,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
            fwd_stages.append(
                CapsuleStage(
                    stage_id="fwd_mm",
                    kind="gbean_v2",
                    inputs=mm_in,
                    outputs={"C": "Y"},
                    gbean_v2=self.fwd.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )

        fwd_dag = CapsuleDagSpec(
            name=f"{name}_fwd",
            stages=tuple(fwd_stages),
            intermediates=tuple(fwd_inter),
        )

        # --- Backward DAG (`dX` + `dW`) ---
        bwd_stages: List[CapsuleStage] = []
        bwd_inter: List[MegaBuffer] = []

        # dX stages
        dx_dt = self.dx.dtype
        dx_nsym = "NX" if self.dx.k_frac < 0.999 else "N"
        if self.dx.pack_gbean is None:
            bwd_inter.append(MegaBuffer("WT", "bf16", ("K", "N"), kind="activation", owner="megakernel"))
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dx_tr_w",
                    kind="gbean_v2",
                    inputs={"X": "W"},
                    outputs={"Y": "WT"},
                    gbean_v2=_get_helper_gbean("tr", "bf16"),
                    control=tile_control_noop(),
                    regs_per_thread_est=24,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dx_mm",
                    kind="gbean_v2",
                    inputs={"A": "dY", "B": "WT"},
                    outputs={"C": "dX"},
                    gbean_v2=self.dx.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )
        else:
            bwd_inter.append(MegaBuffer("dYq", dx_dt, ("M", dx_nsym), kind="activation", owner="megakernel"))
            bwd_inter.append(MegaBuffer("WTq", dx_dt, ("K", dx_nsym), kind="activation", owner="megakernel"))
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dx_pack_dy",
                    kind="gbean_v2",
                    inputs={"X": "dY"},
                    outputs={"Q": "dYq"},
                    gbean_v2=self.dx.pack_gbean,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dx_tr_w",
                    kind="gbean_v2",
                    inputs={"X": "W"},
                    outputs={"Y": "WTq"},
                    gbean_v2=_get_helper_gbean("tr", dx_dt if self.reuse_fwd_q else "bf16"),
                    control=tile_control_noop(),
                    regs_per_thread_est=24,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dx_mm",
                    kind="gbean_v2",
                    inputs={"A": "dYq", "B": "WTq"},
                    outputs={"C": "dX"},
                    gbean_v2=self.dx.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )

        # dW stages
        dw_dt = self.dw.dtype
        dw_msym = "MW" if self.dw.k_frac < 0.999 else "M"
        if self.dw.pack_gbean is None:
            bwd_inter.append(MegaBuffer("dYT", "bf16", ("N", "M"), kind="activation", owner="megakernel"))
            bwd_inter.append(MegaBuffer("XT", "bf16", ("K", "M"), kind="activation", owner="megakernel"))
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dw_tr_dy",
                    kind="gbean_v2",
                    inputs={"X": "dY"},
                    outputs={"Y": "dYT"},
                    gbean_v2=_get_helper_gbean("tr", "bf16"),
                    control=tile_control_noop(),
                    regs_per_thread_est=24,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dw_tr_x",
                    kind="gbean_v2",
                    inputs={"X": "X"},
                    outputs={"Y": "XT"},
                    gbean_v2=_get_helper_gbean("tr", "bf16"),
                    control=tile_control_noop(),
                    regs_per_thread_est=24,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dw_mm",
                    kind="gbean_v2",
                    inputs={"A": "dYT", "B": "XT"},
                    outputs={"C": "dW"},
                    gbean_v2=self.dw.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )
        else:
            if self.dw.k_selector == "energy" and self.fused_bwd_gather:
                bwd_inter.append(MegaBuffer("DwScoreM", "f32", ("M",), kind="activation", owner="megakernel"))
                state_params.append(CapsuleStateParam("SampDw", "i32", ("SW",), init_kind="custom"))
                bwd_stages.append(
                    CapsuleStage(
                        stage_id="dw_score_m",
                        kind="gbean_v2",
                        inputs={"A": "dY", "B": "X", "SampA": "SampDw", "SampB": "SampDw"},
                        outputs={"Score": "DwScoreM"},
                        gbean_v2=self.score_m_gbean or _get_helper_gbean("score_m"),
                        control=tile_control_noop(),
                        regs_per_thread_est=24,
                    )
                )
            bwd_inter.append(MegaBuffer("dYTq", dw_dt, ("N", dw_msym), kind="activation", owner="megakernel"))
            bwd_inter.append(MegaBuffer("XTq", dw_dt, ("K", dw_msym), kind="activation", owner="megakernel"))
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dw_pack_dyt",
                    kind="gbean_v2",
                    inputs={"X": "dY"},
                    outputs={"Q": "dYTq"},
                    gbean_v2=self.dw.pack_gbean,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dw_pack_xt",
                    kind="gbean_v2",
                    inputs={"X": "X"},
                    outputs={"Q": "XTq"},
                    gbean_v2=self.dw.pack_gbean,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
            bwd_stages.append(
                CapsuleStage(
                    stage_id="dw_mm",
                    kind="gbean_v2",
                    inputs={"A": "dYTq", "B": "XTq"},
                    outputs={"C": "dW"},
                    gbean_v2=self.dw.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )

        bwd_dag = CapsuleDagSpec(
            name=f"{name}_bwd",
            stages=tuple(bwd_stages),
            intermediates=tuple(bwd_inter),
            extra_io_inputs=(
                Param("dY", "bf16", ["M", "N"], is_output=False),
                Param("X", "bf16", ["M", "K"], is_output=False),
                Param("W", "bf16", ["N", "K"], is_output=False),
            ),
            extra_io_outputs=(
                Param("dX", "bf16", ["M", "K"], is_output=True),
                Param("dW", "bf16", ["N", "K"], is_output=True),
            ),
        )

        return CBeanCapsule(
            name=name,
            io_sig=io_sig,
            state_sig=tuple(state_params),
            fwd_dag=fwd_dag,
            bwd_dag=bwd_dag,
            metadata={
                "source": "cubeans_joint_trainable_cbean",
                "desc": self.short_desc(),
                "fingerprint": self.fingerprint(),
                "reuse_fwd_q": self.reuse_fwd_q,
                "bwd_stream_overlap": self.bwd_stream_overlap,
                "fused_bwd_gather": self.fused_bwd_gather,
                "scales": [self.fwd_scale, self.dx_scale, self.dw_scale],
            },
        )


def make_joint_cbean(
    fwd_spec: Tuple[str, float, str, str] = ("i8", 1.0, "tensor", "slice"),
    dx_spec: Tuple[str, float, str, str] = ("i8", 1.0, "tensor", "slice"),
    dw_spec: Tuple[str, float, str, str] = ("i8", 0.5, "row", "energy"),
    *,
    reuse_fwd_q: bool = True,
    bwd_stream_overlap: bool = True,
    fused_bwd_gather: bool = True,
    fwd_scale: float = 1.0,
    dx_scale: float = 1.0,
    dw_scale: float = 1.0,
    full_isa: bool = False,
) -> JointTrainableCBean:
    def _mk(spec: Tuple[str, float, str, str]) -> GBeanV2Pair:
        dt, kf, sm, sel = spec
        fold = 2 if sel == "fold2" else 1
        real_sel = "slice" if sel == "fold2" else sel
        return make_gbean_v2_pair(
            dt,
            k_frac=kf,
            scale_mode=sm if dt in ("i8", "f8e4m3", "f8e5m2") else "none",
            fold_k=fold,
            k_selector=real_sel,
            k_block=1,
            sample_rows=32,
            full_isa=full_isa,
        )

    return JointTrainableCBean(
        fwd=_mk(fwd_spec),
        dx=_mk(dx_spec),
        dw=_mk(dw_spec),
        reuse_fwd_q=reuse_fwd_q,
        bwd_stream_overlap=bwd_stream_overlap,
        fused_bwd_gather=fused_bwd_gather,
        fwd_scale=fwd_scale,
        dx_scale=dx_scale,
        dw_scale=dw_scale,
        score_m_gbean=_get_helper_gbean("score_m"),
    )


def _seed_joint_population(*, full_isa: bool = False, constraints: Any = None) -> List[JointTrainableCBean]:
    """Diverse starting `.cbean` population spanning dense 8-bit, reuse, and asymmetric sparse legs."""
    raw = [
        # 1. All-dense INT8 tensor-scaled + Fwd->Bwd 8-bit quant reuse (super fast & near-exact!)
        make_joint_cbean(
            ("i8", 1.0, "tensor", "slice"),
            ("i8", 1.0, "tensor", "slice"),
            ("i8", 1.0, "tensor", "slice"),
            reuse_fwd_q=True, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 2. All-dense INT8 row-scaled (ultra-high accuracy, beat cuBLAS val_loss!)
        make_joint_cbean(
            ("i8", 1.0, "row", "slice"),
            ("i8", 1.0, "row", "slice"),
            ("i8", 1.0, "row", "slice"),
            reuse_fwd_q=False, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 3. All-dense FP8 E4M3 tensor-scaled + Fwd->Bwd quant reuse
        make_joint_cbean(
            ("f8e4m3", 1.0, "tensor", "slice"),
            ("f8e4m3", 1.0, "tensor", "slice"),
            ("f8e4m3", 1.0, "tensor", "slice"),
            reuse_fwd_q=True, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 4. Dense INT8 Fwd/dX + 50% top-energy token-sparse dW (fused gather-transpose!)
        make_joint_cbean(
            ("i8", 1.0, "tensor", "slice"),
            ("i8", 1.0, "tensor", "slice"),
            ("i8", 0.5, "row", "energy"),
            reuse_fwd_q=True, bwd_stream_overlap=True, fused_bwd_gather=True, full_isa=full_isa,
        ),
        # 5. Dense INT8 Fwd/dX + 25% top-energy token-sparse dW (fused gather-transpose!)
        make_joint_cbean(
            ("i8", 1.0, "row", "slice"),
            ("i8", 1.0, "row", "slice"),
            ("i8", 0.25, "row", "energy"),
            reuse_fwd_q=False, bwd_stream_overlap=True, fused_bwd_gather=True, full_isa=full_isa,
        ),
        # 6. Dense FP8 E4M3 Fwd + 50% top-energy dX + 31.25% top-energy dW
        make_joint_cbean(
            ("f8e4m3", 1.0, "row", "slice"),
            ("f8e4m3", 0.5, "row", "energy"),
            ("i8", 0.3125, "row", "energy"),
            reuse_fwd_q=False, bwd_stream_overlap=True, fused_bwd_gather=True, full_isa=full_isa,
        ),
        # 7. Asymmetric sparse tri-leg INT8 (50% Fwd, 50% dX, 25% dW)
        make_joint_cbean(
            ("i8", 0.5, "row", "energy"),
            ("i8", 0.5, "row", "energy"),
            ("i8", 0.25, "row", "energy"),
            reuse_fwd_q=False, bwd_stream_overlap=True, fused_bwd_gather=True, full_isa=full_isa,
        ),
        # 8. Aggressive tri-leg INT8 (37.5% Fwd, 37.5% dX, 25% dW)
        make_joint_cbean(
            ("i8", 0.375, "row", "energy"),
            ("i8", 0.375, "row", "energy"),
            ("i8", 0.25, "row", "energy"),
            reuse_fwd_q=False, bwd_stream_overlap=True, fused_bwd_gather=True, full_isa=full_isa,
        ),
        # 9. Mixed FP8 E5M2 Bwd + INT8 Fwd (classic FP8 training recipe: E4M3/I8 Fwd, E5M2 Bwd!)
        make_joint_cbean(
            ("i8", 1.0, "tensor", "slice"),
            ("f8e5m2", 0.5, "row", "energy"),
            ("f8e5m2", 0.375, "row", "energy"),
            reuse_fwd_q=False, bwd_stream_overlap=True, fused_bwd_gather=True, full_isa=full_isa,
        ),
        # 10. All-BF16 pure-Bean baseline (reference anchor)
        make_joint_cbean(
            ("bf16", 1.0, "none", "slice"),
            ("bf16", 1.0, "none", "slice"),
            ("bf16", 1.0, "none", "slice"),
            reuse_fwd_q=False, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 11. Bean 0.5.2 native 2:4 structured-sparse INT8 across all 3 legs (mma.sp!)
        make_joint_cbean(
            ("i8", 0.5, "tensor", "sp24"),
            ("i8", 0.5, "tensor", "sp24"),
            ("i8", 0.5, "tensor", "sp24"),
            reuse_fwd_q=False, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 12. Bean 0.5.2 native 2:4 structured-sparse FP8 E4M3 across all 3 legs (mma.sp!)
        make_joint_cbean(
            ("f8e4m3", 0.5, "tensor", "sp24"),
            ("f8e4m3", 0.5, "tensor", "sp24"),
            ("f8e4m3", 0.5, "tensor", "sp24"),
            reuse_fwd_q=False, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 13. Bean 0.5.2 hybrid: dense INT8 Fwd + 2:4 sparse INT8 dX/dW
        make_joint_cbean(
            ("i8", 1.0, "tensor", "slice"),
            ("i8", 0.5, "tensor", "sp24"),
            ("i8", 0.5, "tensor", "sp24"),
            reuse_fwd_q=False, bwd_stream_overlap=True, full_isa=full_isa,
        ),
        # 14. Bean 0.5.2 Mixed-Dtype Multi-Contract (INT8 + BF16 outlier channels in ONE kernel!)
        make_joint_cbean(
            ("i8", 1.0, "tensor", "mixed_mc"),
            ("i8", 1.0, "tensor", "mixed_mc"),
            ("i8", 1.0, "tensor", "mixed_mc"),
            reuse_fwd_q=False, bwd_stream_overlap=True, full_isa=full_isa,
        ),
    ]
    if constraints is None:
        return raw

    ad = getattr(constraints, "allowed_dtypes", None)
    ac = getattr(constraints, "allowed_cores", None)
    asp = getattr(constraints, "allowed_sparsity", None)
    allow_asym = bool(getattr(constraints, "allow_asymmetric_bwd", True))
    sp_set = {s.lower() for s in asp} if asp else None

    def _leg_ok(p: GBeanV2Pair) -> bool:
        if ad and p.dtype not in ad:
            return False
        if sp_set is not None:
            if p.k_selector == "sp24":
                return bool(sp_set & {"sp24", "2:4", "sparse_24", "mma_sp"})
            if p.k_selector == "mixed_mc":
                return bool(sp_set & {"mixed_mc", "mixed", "multi_contract"})
            if p.k_frac >= 0.999 and p.fold_k == 1 and "dense" not in sp_set:
                return False
            if p.k_selector == "energy" and not (sp_set & {"top_energy", "energy", "tope", "k_energy"}):
                return False
            if p.fold_k > 1 and not (sp_set & {"fold", "k_fold", "countsketch"}):
                return False
        return True

    def _apply_cores(g: JointTrainableCBean) -> JointTrainableCBean:
        if not ac:
            return g
        return replace(
            g,
            fwd=replace(g.fwd, mm_gbean=_enforce_gbean_cores(g.fwd.mm_gbean, ac)),
            dx=replace(g.dx, mm_gbean=_enforce_gbean_cores(g.dx.mm_gbean, ac)),
            dw=replace(g.dw, mm_gbean=_enforce_gbean_cores(g.dw.mm_gbean, ac)),
        )

    filt = [
        _apply_cores(g) for g in raw
        if _leg_ok(g.fwd) and _leg_ok(g.dx) and _leg_ok(g.dw)
        and (allow_asym or (g.fwd.dtype == g.dx.dtype == g.dw.dtype and g.fwd.k_selector == g.dx.k_selector == g.dw.k_selector and abs(g.fwd.k_frac - g.dx.k_frac) < 1e-4 and abs(g.fwd.k_frac - g.dw.k_frac) < 1e-4))
    ]
    if not filt:
        dt0 = ad[0] if ad else "i8"
        if sp_set is not None and (sp_set & {"sp24", "2:4", "sparse_24", "mma_sp"}):
            spec0 = (dt0, 0.5, "tensor" if dt0 in ("i8", "f8e4m3") else "none", "sp24")
        elif sp_set is not None and (sp_set & {"mixed_mc", "mixed", "multi_contract"}):
            spec0 = (dt0, 1.0, "tensor", "mixed_mc")
        else:
            sm0 = "row" if dt0 in ("i8", "f8e4m3", "f8e5m2") else "none"
            kf0 = 0.5 if (sp_set is not None and "dense" not in sp_set) else 1.0
            sel0 = "energy" if kf0 < 0.999 else "slice"
            spec0 = (dt0, kf0, sm0, sel0)
        filt = [_apply_cores(make_joint_cbean(spec0, spec0, spec0, reuse_fwd_q=False, full_isa=full_isa))]
    return filt


# ============================================================================
# 2. Joint Free-Rein Mutation & Crossover
# ============================================================================

def mutate_joint_cbean(
    g: JointTrainableCBean,
    rng: random.Random,
    *,
    full_isa: bool = False,
    constraints: Any = None,
) -> JointTrainableCBean:
    """Mutate one or more legs, raw `.gbean v2` bytecodes/consts/schedules, or cross-leg coupling."""
    ad = getattr(constraints, "allowed_dtypes", None) if constraints is not None else None
    ac = getattr(constraints, "allowed_cores", None) if constraints is not None else None
    asp = getattr(constraints, "allowed_sparsity", None) if constraints is not None else None
    allow_asym = bool(getattr(constraints, "allow_asymmetric_bwd", True)) if constraints is not None else True
    allow_bc = bool(getattr(constraints, "allow_bytecode_mutation", True)) if constraints is not None else True
    allow_cm = bool(getattr(constraints, "allow_const_mutation", True)) if constraints is not None else True
    p_kw = dict(
        full_isa=full_isa,
        allowed_dtypes=ad,
        allowed_cores=ac,
        allowed_sparsity=asp,
        allow_bytecode_mutation=allow_bc,
        allow_const_mutation=allow_cm,
    )
    u = rng.random()

    # If symmetric backward is required, mirror fwd mutations across all 3 legs
    if not allow_asym:
        mut_leg = mutate_gbean_v2_pair(g.fwd, rng, **p_kw)
        return replace(g, fwd=mut_leg, dx=mut_leg, dw=mut_leg)

    # 1. Mutate a single leg (Fwd, dX, or dW) via full free-rein `.gbean v2` pair mutation
    if u < 0.52:
        leg = rng.choice(("fwd", "dx", "dw"))
        mut_leg = mutate_gbean_v2_pair(getattr(g, leg), rng, **p_kw)
        return replace(g, **{leg: mut_leg})

    # 2. Coordinated co-mutation across 2 or all 3 legs!
    if u < 0.72:
        which = rng.choice((("fwd", "dx"), ("dx", "dw"), ("fwd", "dw"), ("fwd", "dx", "dw")))
        updates: Dict[str, Any] = {}
        for leg in which:
            updates[leg] = mutate_gbean_v2_pair(getattr(g, leg), rng, **p_kw)
        return replace(g, **updates)

    # 3. Synchronized cross-leg structural move (e.g. switch all 3 to tensor-scale reuse or share mm schedule)
    if u < 0.84:
        sub = rng.random()
        if sub < 0.35:
            src_leg = rng.choice(("fwd", "dx", "dw"))
            dst_leg = rng.choice([x for x in ("fwd", "dx", "dw") if x != src_leg])
            sp: GBeanV2Pair = getattr(g, src_leg)
            dp: GBeanV2Pair = getattr(g, dst_leg)
            if sp.dtype == dp.dtype and sp.scale_mode == dp.scale_mode:
                return replace(g, **{dst_leg: replace(dp, mm_gbean=sp.mm_gbean)})
            return replace(g, **{dst_leg: sp})
        if sub < 0.65:
            flag = rng.choice(("reuse_fwd_q", "bwd_stream_overlap", "fused_bwd_gather"))
            return replace(g, **{flag: not getattr(g, flag)})
        dt_opts = tuple(d for d in ("i8", "f8e4m3", "f8e5m2") if (not ad or d in ad)) or (g.fwd.dtype,)
        dt = rng.choice(dt_opts)
        sp_set = {s.lower() for s in asp} if asp else None
        allow_energy = sp_set is None or bool(sp_set & {"top_energy", "energy", "tope", "k_energy"})
        dw_kf = rng.choice((0.25, 0.3125, 0.375, 0.5, 0.75, 1.0)) if allow_energy else 1.0
        dx_kf = rng.choice((0.375, 0.5, 0.75, 1.0, 1.0)) if allow_energy else 1.0
        sm_d = "tensor" if dt in ("i8", "f8e4m3", "f8e5m2") else "none"
        sm_s = "row" if dt in ("i8", "f8e4m3", "f8e5m2") else "none"
        child = make_joint_cbean(
            (dt, 1.0, sm_d, "slice"),
            (dt, dx_kf, sm_d if dx_kf >= 0.999 else sm_s, "slice" if dx_kf >= 0.999 else "energy"),
            (dt, dw_kf, sm_d if dw_kf >= 0.999 else sm_s, "slice" if dw_kf >= 0.999 else "energy"),
            reuse_fwd_q=(sm_d == "tensor"),
            bwd_stream_overlap=True,
            fused_bwd_gather=True,
            full_isa=full_isa,
        )
        if ac:
            child = replace(
                child,
                fwd=replace(child.fwd, mm_gbean=_enforce_gbean_cores(child.fwd.mm_gbean, ac)),
                dx=replace(child.dx, mm_gbean=_enforce_gbean_cores(child.dx.mm_gbean, ac)),
                dw=replace(child.dw, mm_gbean=_enforce_gbean_cores(child.dw.mm_gbean, ac)),
            )
        return child

    # 4. Mutate unbiased variance compensation scales (`fwd_scale`, `dx_scale`, `dw_scale`)
    if u < 0.94 and allow_cm:
        leg_sc = rng.choice(("fwd_scale", "dx_scale", "dw_scale"))
        cur = float(getattr(g, leg_sc))
        if rng.random() < 0.45:
            nxt = rng.choice((1.0, 1.05, 1.1, 1.15, 1.25, 1.35))
        else:
            nxt = max(0.5, min(2.5, cur * math.exp(rng.gauss(0.0, 0.12))))
        return replace(g, **{leg_sc: round(nxt, 4)})

    # 5. Mutate `score_m_gbean` raw `.gbean v2` bytecode / schedule
    sm = g.score_m_gbean or _get_helper_gbean("score_m")
    return replace(g, score_m_gbean=mutate_gbean_v2(sm, rng, allowed_cores=ac, allow_bytecode_mutation=allow_bc, allow_const_mutation=allow_cm))


def crossover_joint_cbean(
    a: JointTrainableCBean,
    b: JointTrainableCBean,
    rng: random.Random,
) -> JointTrainableCBean:
    """Recombine two joint `.cbean` elites: mix legs (`fwd`, `dx`, `dw`) or splice their `.gbean v2` leaves."""
    def _mix_leg(la: GBeanV2Pair, lb: GBeanV2Pair) -> GBeanV2Pair:
        r = rng.random()
        if r < 0.40:
            return la
        if r < 0.80:
            return lb
        return crossover_gbean_v2_pairs(la, lb, rng)

    return JointTrainableCBean(
        fwd=_mix_leg(a.fwd, b.fwd),
        dx=_mix_leg(a.dx, b.dx),
        dw=_mix_leg(a.dw, b.dw),
        reuse_fwd_q=rng.choice((a.reuse_fwd_q, b.reuse_fwd_q)),
        bwd_stream_overlap=rng.choice((a.bwd_stream_overlap, b.bwd_stream_overlap)),
        fused_bwd_gather=rng.choice((a.fused_bwd_gather, b.fused_bwd_gather)),
        fwd_scale=rng.choice((a.fwd_scale, b.fwd_scale)),
        dx_scale=rng.choice((a.dx_scale, b.dx_scale)),
        dw_scale=rng.choice((a.dw_scale, b.dw_scale)),
        score_m_gbean=rng.choice((a.score_m_gbean, b.score_m_gbean)),
    )


# ============================================================================
# 3. Compiled Joint Executor (`CompiledJointCBean`) + Autograd Linear Layer
# ============================================================================

@dataclass
class CompiledJointCBean:
    genome: JointTrainableCBean
    fwd_prog: Any
    dx_prog: Any
    dw_prog: Any
    score_m_kernel: Optional[Any] = None

    def _can_reuse_q(self, leg: GBeanV2Pair) -> bool:
        """True iff `Fwd`'s quantized 8-bit `(Xq/Wq, Sx/Sw)` can feed `leg` directly without re-quantizing."""
        fp = self.genome.fwd
        return (
            self.genome.reuse_fwd_q
            and fp.pack_gbean is not None
            and fp.k_selector == "slice"
            and fp.scale_mode == "tensor"
            and fp.fold_k == 1
            and fp.k_frac >= 0.999
            and leg.pack_gbean is not None
            and leg.k_selector == "slice"
            and leg.dtype == fp.dtype
            and leg.scale_mode == "tensor"
            and leg.fold_k == 1
        )

    def _run_mm_pair(
        self,
        prog: Any,
        Aq: torch.Tensor,
        Bq: torch.Tensor,
        SA: Optional[torch.Tensor],
        SB: Optional[torch.Tensor],
        out_scale: float,
    ) -> torch.Tensor:
        M, KE = int(Aq.shape[0]), int(Aq.shape[1])
        N = int(Bq.shape[0])
        C = torch.empty((M, N), device=Aq.device, dtype=torch.bfloat16)
        p = prog.pair
        if p.scale_mode == "none":
            args = (Aq.data_ptr(), Bq.data_ptr(), float(out_scale), C.data_ptr())
        else:
            assert SA is not None and SB is not None
            args = (Aq.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), float(out_scale), C.data_ptr())
        _launch_bean(prog.mm_kernel, args, {"M": M, "N": N, "KE": KE})
        return C

    def forward_with_ctx(
        self,
        X: torch.Tensor,
        W: torch.Tensor,
        *,
        step: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Execute pure-Bean `Fwd`: `(X: [M, K], W: [N, K]) -> (Y: [M, N], saved_ctx)`."""
        fp = self.genome.fwd
        saved: Dict[str, Any] = {}
        can_save = (
            self.genome.reuse_fwd_q
            and fp.pack_gbean is not None
            and fp.k_selector == "slice"
            and fp.scale_mode == "tensor"
            and fp.fold_k == 1
            and fp.k_frac >= 0.999
        )
        if not can_save:
            Y = self.fwd_prog(X, W, step=step)
            if abs(self.genome.fwd_scale - 1.0) > 1e-4:
                Y = (Y.float() * self.genome.fwd_scale).to(torch.bfloat16)
            return Y, saved

        # Fwd dense tensor-scale 8-bit: pack X and W concurrently AND save `(Xq, Sx, Wq, Sw)` for Bwd!
        M, K = int(X.shape[0]), int(X.shape[1])
        N = int(W.shape[0])
        dev = X.device
        q_dt = _TORCH_DTYPE[fp.dtype]
        qmax = 448.0 if fp.dtype == "f8e4m3" else (57344.0 if fp.dtype == "f8e5m2" else 127.0)
        Sx = _gpu_tensor_scale(X, qmax)
        Sw = _gpu_tensor_scale(W, qmax)
        Xq = torch.empty((M, K), device=dev, dtype=q_dt)
        Wq = torch.empty((N, K), device=dev, dtype=q_dt)

        if fp.concurrent_pack:
            s0 = torch.cuda.current_stream(dev)
            if not hasattr(self, "_fwd_stream") or self._fwd_stream is None or self._fwd_stream.device != dev:
                self._fwd_stream = torch.cuda.Stream(device=dev)
            s1 = self._fwd_stream
            s1.wait_stream(s0)
            _launch_bean(self.fwd_prog.pack_kernel, (X.data_ptr(), Sx.data_ptr(), Xq.data_ptr()), {"M": M, "K": K, "KE": K})
            with torch.cuda.stream(s1):
                _launch_bean(self.fwd_prog.pack_kernel, (W.data_ptr(), Sw.data_ptr(), Wq.data_ptr()), {"M": N, "K": K, "KE": K})
            s0.wait_stream(s1)
        else:
            _launch_bean(self.fwd_prog.pack_kernel, (X.data_ptr(), Sx.data_ptr(), Xq.data_ptr()), {"M": M, "K": K, "KE": K})
            _launch_bean(self.fwd_prog.pack_kernel, (W.data_ptr(), Sw.data_ptr(), Wq.data_ptr()), {"M": N, "K": K, "KE": K})

        Y = self._run_mm_pair(self.fwd_prog, Xq, Wq, Sx, Sw, self.genome.fwd_scale)
        saved = {"Xq": Xq, "Sx": Sx, "Wq": Wq, "Sw": Sw}
        return Y, saved

    def _run_dx(
        self,
        dY: torch.Tensor,
        W: torch.Tensor,
        saved: Dict[str, Any],
        *,
        step: int = 0,
    ) -> torch.Tensor:
        """Pure-Bean `dX = dY @ W` (`[M, N] @ [K, N]^T -> [M, K]`)."""
        dp = self.genome.dx
        M, N = int(dY.shape[0]), int(dY.shape[1])
        K = int(W.shape[1])
        dev = dY.device

        # Fast path A: Reuse Fwd's 8-bit tensor-scaled `Wq` (`[N, K]`) -> 1-byte `tr_q(Wq)` (`[K, N]`)!
        if self._can_reuse_q(dp) and "Wq" in saved and dp.k_frac >= 0.999:
            q_dt = _TORCH_DTYPE[dp.dtype]
            qmax = 448.0 if dp.dtype == "f8e4m3" else (57344.0 if dp.dtype == "f8e5m2" else 127.0)
            Sdy = _gpu_tensor_scale(dY, qmax)
            dYq = torch.empty((M, N), device=dev, dtype=q_dt)
            _launch_bean(self.dx_prog.pack_kernel, (dY.data_ptr(), Sdy.data_ptr(), dYq.data_ptr()), {"M": M, "K": N, "KE": N})
            WqT = _pure_bean_transpose(saved["Wq"], dp.dtype)
            return self._run_mm_pair(self.dx_prog, dYq, WqT, Sdy, saved["Sw"], self.genome.dx_scale)

        # Fast path B: Fused channel-sparse `topE` on `N` (`dX = dY[:, Idx_n] @ W[Idx_n, :]`) — NO full W transpose!
        if (
            self.genome.fused_bwd_gather
            and dp.pack_gbean is not None
            and dp.k_selector == "energy"
            and dp.fold_k == 1
            and dp.k_frac < 0.999
        ):
            NE = max(32, min(N, (int(round(N * dp.k_frac)) // 32) * 32))
            if NE < N:
                S_sz = max(1, min(dp.sample_rows, M, K))
                samp_m = _get_samp_idx(M, S_sz, dev)
                samp_k = _get_samp_idx(K, S_sz, dev)
                sc_n = torch.empty((N,), device=dev, dtype=torch.float32)
                _launch_bean(
                    _get_helper_kernel("score_c"),
                    (dY.data_ptr(), W.data_ptr(), samp_m.data_ptr(), samp_k.data_ptr(), sc_n.data_ptr()),
                    {"M": M, "N": N, "K": K, "S": S_sz},
                )
                idx_n = _select_topk_indices(sc_n, NE, dp.k_block)

                q_dt = _TORCH_DTYPE[dp.dtype]
                dYq = torch.empty((M, NE), device=dev, dtype=q_dt)
                WTq = torch.empty((K, NE), device=dev, dtype=q_dt)
                if dp.scale_mode == "row":
                    Sdy = torch.empty((M,), device=dev, dtype=torch.float32)
                    Swt = torch.empty((K,), device=dev, dtype=torch.float32)
                    _launch_bean(
                        self.dx_prog.pack_kernel,
                        (dY.data_ptr(), idx_n.data_ptr(), dYq.data_ptr(), Sdy.data_ptr()),
                        {"M": M, "K": N, "KE": NE},
                    )
                    _launch_bean(
                        _get_helper_kernel("pack_tg_row", dp.dtype),
                        (W.data_ptr(), idx_n.data_ptr(), WTq.data_ptr(), Swt.data_ptr()),
                        {"R": N, "C": K, "RE": NE},
                    )
                    return self._run_mm_pair(self.dx_prog, dYq, WTq, Sdy, Swt, self.genome.dx_scale)
                elif dp.scale_mode == "tensor":
                    qmax = 448.0 if dp.dtype == "f8e4m3" else (57344.0 if dp.dtype == "f8e5m2" else 127.0)
                    Sdy = _gpu_tensor_scale(dY, qmax)
                    _launch_bean(
                        self.dx_prog.pack_kernel,
                        (dY.data_ptr(), idx_n.data_ptr(), Sdy.data_ptr(), dYq.data_ptr()),
                        {"M": M, "K": N, "KE": NE},
                    )
                    if self._can_reuse_q(dp) and "Wq" in saved:
                        WTq = _pure_bean_transpose_gather(saved["Wq"], idx_n, dp.dtype)
                        Swt = saved["Sw"]
                    else:
                        Swt = _gpu_tensor_scale(W, qmax)
                        _launch_bean(
                            _get_helper_kernel("pack_tg_tensor", dp.dtype),
                            (W.data_ptr(), idx_n.data_ptr(), Swt.data_ptr(), WTq.data_ptr()),
                            {"R": N, "C": K, "RE": NE},
                        )
                    return self._run_mm_pair(self.dx_prog, dYq, WTq, Sdy, Swt, self.genome.dx_scale)
                else:
                    _launch_bean(
                        self.dx_prog.pack_kernel,
                        (dY.data_ptr(), idx_n.data_ptr(), dYq.data_ptr()),
                        {"M": M, "K": N, "KE": NE},
                    )
                    _launch_bean(
                        _get_helper_kernel("pack_tg_flt", dp.dtype),
                        (W.data_ptr(), idx_n.data_ptr(), WTq.data_ptr()),
                        {"R": N, "C": K, "RE": NE},
                    )
                    return self._run_mm_pair(self.dx_prog, dYq, WTq, None, None, self.genome.dx_scale)

        # General pure-Bean fallback: pure-Bean BF16 transpose `W -> W_T` then `dx_prog(dY, W_T)`
        WT = _pure_bean_transpose(W, "bf16")
        dX = self.dx_prog(dY, WT, step=step + 1)
        if abs(self.genome.dx_scale - 1.0) > 1e-4:
            dX = (dX.float() * self.genome.dx_scale).to(torch.bfloat16)
        return dX

    def _run_dw(
        self,
        dY: torch.Tensor,
        X: torch.Tensor,
        saved: Dict[str, Any],
        *,
        step: int = 0,
    ) -> torch.Tensor:
        """Pure-Bean `dW = dY^T @ X` (`[N, M] @ [K, M]^T -> [N, K]`)."""
        wp = self.genome.dw
        M, N = int(dY.shape[0]), int(dY.shape[1])
        K = int(X.shape[1])
        dev = dY.device

        # Fast path A: Reuse Fwd's 8-bit `Xq` (`[M, K]`) -> 1-byte `tr_q(Xq)` (`[K, M]`)!
        if self._can_reuse_q(wp) and "Xq" in saved and wp.k_frac >= 0.999:
            q_dt = _TORCH_DTYPE[wp.dtype]
            qmax = 448.0 if wp.dtype == "f8e4m3" else (57344.0 if wp.dtype == "f8e5m2" else 127.0)
            Sdy = _gpu_tensor_scale(dY, qmax)
            dYT = _pure_bean_transpose(dY, "bf16")
            dYTq = torch.empty((N, M), device=dev, dtype=q_dt)
            _launch_bean(self.dw_prog.pack_kernel, (dYT.data_ptr(), Sdy.data_ptr(), dYTq.data_ptr()), {"M": N, "K": M, "KE": M})
            XqT = _pure_bean_transpose(saved["Xq"], wp.dtype)
            return self._run_mm_pair(self.dw_prog, dYTq, XqT, Sdy, saved["Sx"], self.genome.dw_scale)

        # Fast path B: Fused token-sparse `topE` on `M` (`dW = dY[Idx_m]^T @ X[Idx_m]`) — ZERO full transpose!
        if (
            self.genome.fused_bwd_gather
            and wp.pack_gbean is not None
            and wp.k_selector == "energy"
            and wp.fold_k == 1
            and wp.k_frac < 0.999
        ):
            ME = max(32, min(M, (int(round(M * wp.k_frac)) // 32) * 32))
            if ME < M:
                S_sz = max(1, min(wp.sample_rows, N, K))
                samp_n = _get_samp_idx(N, S_sz, dev)
                samp_k = _get_samp_idx(K, S_sz, dev)
                sc_m = torch.empty((M,), device=dev, dtype=torch.float32)
                sm_kern = self.score_m_kernel if self.score_m_kernel is not None else _get_helper_kernel("score_m")
                _launch_bean(
                    sm_kern,
                    (dY.data_ptr(), X.data_ptr(), samp_n.data_ptr(), samp_k.data_ptr(), sc_m.data_ptr()),
                    {"M": M, "N": N, "K": K, "S": S_sz},
                )
                idx_m = _select_topk_indices(sc_m, ME, wp.k_block)

                q_dt = _TORCH_DTYPE[wp.dtype]
                dYTq = torch.empty((N, ME), device=dev, dtype=q_dt)
                XTq = torch.empty((K, ME), device=dev, dtype=q_dt)
                if wp.scale_mode == "row":
                    Sdy = torch.empty((N,), device=dev, dtype=torch.float32)
                    Sx = torch.empty((K,), device=dev, dtype=torch.float32)
                    k_ptg = _get_helper_kernel("pack_tg_row", wp.dtype)
                    _launch_bean(k_ptg, (dY.data_ptr(), idx_m.data_ptr(), dYTq.data_ptr(), Sdy.data_ptr()), {"R": M, "C": N, "RE": ME})
                    _launch_bean(k_ptg, (X.data_ptr(), idx_m.data_ptr(), XTq.data_ptr(), Sx.data_ptr()), {"R": M, "C": K, "RE": ME})
                    return self._run_mm_pair(self.dw_prog, dYTq, XTq, Sdy, Sx, self.genome.dw_scale)
                elif wp.scale_mode == "tensor":
                    qmax = 448.0 if wp.dtype == "f8e4m3" else (57344.0 if wp.dtype == "f8e5m2" else 127.0)
                    Sdy = _gpu_tensor_scale(dY, qmax)
                    k_ptg = _get_helper_kernel("pack_tg_tensor", wp.dtype)
                    _launch_bean(k_ptg, (dY.data_ptr(), idx_m.data_ptr(), Sdy.data_ptr(), dYTq.data_ptr()), {"R": M, "C": N, "RE": ME})
                    if self._can_reuse_q(wp) and "Xq" in saved:
                        XTq = _pure_bean_transpose_gather(saved["Xq"], idx_m, wp.dtype)
                        Sx = saved["Sx"]
                    else:
                        Sx = _gpu_tensor_scale(X, qmax)
                        _launch_bean(k_ptg, (X.data_ptr(), idx_m.data_ptr(), Sx.data_ptr(), XTq.data_ptr()), {"R": M, "C": K, "RE": ME})
                    return self._run_mm_pair(self.dw_prog, dYTq, XTq, Sdy, Sx, self.genome.dw_scale)
                else:
                    k_ptg = _get_helper_kernel("pack_tg_flt", wp.dtype)
                    _launch_bean(k_ptg, (dY.data_ptr(), idx_m.data_ptr(), dYTq.data_ptr()), {"R": M, "C": N, "RE": ME})
                    _launch_bean(k_ptg, (X.data_ptr(), idx_m.data_ptr(), XTq.data_ptr()), {"R": M, "C": K, "RE": ME})
                    return self._run_mm_pair(self.dw_prog, dYTq, XTq, None, None, self.genome.dw_scale)

        # General pure-Bean fallback: pure-Bean BF16 transposes `dY -> dYT`, `X -> XT` then `dw_prog`
        dYT = _pure_bean_transpose(dY, "bf16")
        XT = _pure_bean_transpose(X, "bf16")
        dW = self.dw_prog(dYT, XT, step=step + 2)
        if abs(self.genome.dw_scale - 1.0) > 1e-4:
            dW = (dW.float() * self.genome.dw_scale).to(torch.bfloat16)
        return dW

    def backward(
        self,
        X: torch.Tensor,
        W: torch.Tensor,
        dY: torch.Tensor,
        saved: Dict[str, Any],
        *,
        step: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute pure-Bean `Bwd`: `(X, W, dY, saved) -> (dX, dW)` (with optional concurrent streams)."""
        dev = dY.device
        if self.genome.bwd_stream_overlap:
            s0 = torch.cuda.current_stream(dev)
            if not hasattr(self, "_bwd_stream") or self._bwd_stream is None or self._bwd_stream.device != dev:
                self._bwd_stream = torch.cuda.Stream(device=dev)
            s1 = self._bwd_stream
            s1.wait_stream(s0)
            dX = self._run_dx(dY, W, saved, step=step)
            with torch.cuda.stream(s1):
                dW = self._run_dw(dY, X, saved, step=step)
            s0.wait_stream(s1)
            return dX, dW
        dX = self._run_dx(dY, W, saved, step=step)
        dW = self._run_dw(dY, X, saved, step=step)
        return dX, dW


def compile_joint_cbean(
    g: JointTrainableCBean,
    *,
    require_zero_spill: bool = False,
    max_regs_per_thread: Optional[int] = None,
    max_smem_bytes: Optional[int] = None,
) -> CompiledJointCBean:
    rkw = dict(require_zero_spill=require_zero_spill, max_regs_per_thread=max_regs_per_thread, max_smem_bytes=max_smem_bytes)
    fwd_p = compile_gbean_v2_pair(g.fwd, **rkw)
    dx_p = compile_gbean_v2_pair(g.dx, **rkw)
    dw_p = compile_gbean_v2_pair(g.dw, **rkw)
    sm_k = _compile_single_gbean(g.score_m_gbean, require_zero_spill=False) if g.score_m_gbean is not None else None
    return CompiledJointCBean(genome=g, fwd_prog=fwd_p, dx_prog=dx_p, dw_prog=dw_p, score_m_kernel=sm_k)


class JointCBeanTrainingContext:
    def __init__(self, compiled: Optional[CompiledJointCBean]) -> None:
        self.compiled = compiled
        self.step: int = 0


class _JointCBeanLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, jctx: JointCBeanTrainingContext):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        w2 = weight.contiguous()
        ctx.orig_shape = x.shape[:-1]
        ctx.jctx = jctx
        if jctx.compiled is None:
            y2 = torch.mm(x2, w2.t())
            ctx.saved_q = {}
        else:
            y2, saved_q = jctx.compiled.forward_with_ctx(x2, w2, step=jctx.step)
            ctx.saved_q = saved_q
        ctx.save_for_backward(x2, w2)
        return y2.view(*ctx.orig_shape, w2.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w2 = ctx.saved_tensors
        jctx: JointCBeanTrainingContext = ctx.jctx
        dy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        if jctx.compiled is None:
            dx2 = torch.mm(dy2, w2)
            dw = torch.mm(dy2.t(), x2)
        else:
            dx2, dw = jctx.compiled.backward(x2, w2, dy2, ctx.saved_q, step=jctx.step)
        return dx2.view(*ctx.orig_shape, x2.shape[1]), dw, None


class JointCBeanLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, jctx: JointCBeanTrainingContext) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.jctx = jctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _JointCBeanLinearFn.apply(x, self.weight, self.jctx)


# ============================================================================
# 4. Live Micro-Transformer Trainability Probe (runs inside Stage 1!)
# ============================================================================

class _MicroBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, jctx: JointCBeanTrainingContext) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.qkv = JointCBeanLinear(dim, 3 * dim, jctx)
        self.o_proj = JointCBeanLinear(dim, dim, jctx)
        self.gu_proj = JointCBeanLinear(dim, 2 * mlp_dim, jctx)
        self.down_proj = JointCBeanLinear(mlp_dim, dim, jctx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xf = x.float()
        h = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.n1.float()).to(x.dtype)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        ).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(a)
        xf2 = x.float()
        h2 = (xf2 * torch.rsqrt(xf2.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.n2.float()).to(x.dtype)
        g, u = self.gu_proj(h2).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(g) * u)


class _MicroProbeTransformer(nn.Module):
    def __init__(self, jctx: JointCBeanTrainingContext, vocab: int = 512, dim: int = 512, layers: int = 2, mlp: int = 1024) -> None:
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([_MicroBlock(dim, dim // 64, mlp, jctx) for _ in range(layers)])
        self.norm_f = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.lm_head = nn.Linear(dim, vocab, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        xf = x.float()
        x = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_f.float()).to(x.dtype)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.reshape(-1, self.vocab).float(), targets.reshape(-1))


class MicroTrainProbe:
    """Fast (~200 ms) 20-step real Transformer training probe to verify live trainability during evolution."""

    def __init__(self, device: torch.device, *, steps: int = 20, seed: int = 777) -> None:
        self.device = device
        self.steps = steps
        self.vocab = 512
        self.bs = 4
        self.seq = 128

        g = torch.Generator(device="cpu").manual_seed(seed)
        nxt = torch.randint(0, self.vocab, (self.vocab, 8), generator=g)
        motifs = torch.randint(0, self.vocab, (32, 16), generator=g)

        def _gen(n_seq: int) -> torch.Tensor:
            out = torch.empty((n_seq, self.seq + 1), dtype=torch.long)
            cur = torch.randint(0, self.vocab, (n_seq,), generator=g)
            out[:, 0] = cur
            t = 1
            while t < self.seq + 1:
                if t + 16 <= self.seq + 1 and (t % 32 == 1):
                    out[:, t : t + 16] = motifs[torch.randint(0, 32, (n_seq,), generator=g)]
                    cur = out[:, t + 15]
                    t += 16
                else:
                    cur = nxt[cur, torch.randint(0, 8, (n_seq,), generator=g)]
                    out[:, t] = cur
                    t += 1
            return out.to(device)

        self.train_data = _gen(80)
        self.val_data = _gen(16)

        torch.manual_seed(seed)
        base_jctx = JointCBeanTrainingContext(None)
        m = _MicroProbeTransformer(base_jctx, vocab=self.vocab).to(device)
        self.init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}

        # Measure exact cuBLAS BF16 micro-training baseline
        self.init_val_loss, self.base_val_loss, self.base_ms = self._run(None)

    def _run(self, compiled: Optional[CompiledJointCBean]) -> Tuple[float, float, float]:
        jctx = JointCBeanTrainingContext(compiled)
        model = _MicroProbeTransformer(jctx, vocab=self.vocab).to(self.device)
        model.load_state_dict({k: v.clone() for k, v in self.init_sd.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.02, fused=True)

        def _val() -> float:
            saved = jctx.compiled
            jctx.compiled = None
            with torch.no_grad():
                loss = model(self.val_data[:, :-1], self.val_data[:, 1:])
            jctx.compiled = saved
            return float(loss.item())

        v0 = _val()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for s in range(self.steps):
            jctx.step = s
            off = (s * self.bs) % (self.train_data.shape[0] - self.bs + 1)
            xb = self.train_data[off : off + self.bs, :-1]
            yb = self.train_data[off : off + self.bs, 1:]
            opt.zero_grad(set_to_none=True)
            loss = model(xb, yb)
            if not torch.isfinite(loss).item():
                return v0, float("inf"), (time.perf_counter() - t0) * 1000.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        v1 = _val()
        return v0, v1, elapsed_ms

    def probe(self, compiled: CompiledJointCBean) -> Tuple[float, float, bool]:
        """Returns `(micro_val_loss, micro_loss_delta_vs_cublas, trainable)`."""
        v0, v1, _ = self._run(compiled)
        if not math.isfinite(v1):
            return float("inf"), float("inf"), False
        delta = v1 - self.base_val_loss
        # Trainable = meaningfully decreased loss from init AND stayed close to cuBLAS BF16!
        trainable = (v1 < v0 - 0.15) and (delta <= 0.60)
        return round(v1, 4), round(delta, 4), bool(trainable)


# ============================================================================
# 5. Tri-Leg Evaluator & 40-Minute Joint `.cbean` Evolution Loop
# ============================================================================

@dataclass
class JointCBeanRecord:
    fingerprint: str
    desc: str
    genome: Dict[str, Any]
    joint_speedup: float            # Geomean(cuBLAS tri-leg ms / pure-Bean tri-leg ms)
    fwd_speedup: float
    dx_speedup: float
    dw_speedup: float
    effective_tflops: float         # Total 6*M*N*K FLOPs / bean_tri_ms
    max_leg_rel_rmse: float         # Worst of (rmse_Y, rmse_dX, rmse_dW)
    min_leg_cosine: float           # Worst of (cos_Y, cos_dX, cos_dW)
    mean_rel_rmse: float
    mean_cosine_sim: float
    leg_metrics: Dict[str, Dict[str, float]]
    feasible: bool                  # max_leg_rel_rmse <= max_error AND min_leg_cosine >= min_cosine
    micro_val_loss: Optional[float]
    micro_loss_delta: Optional[float]
    trainable: bool
    mean_bean_tri_ms: float
    mean_cublas_tri_ms: float
    compile_s: float
    tag: str = ""


def _make_tri_tensors(
    M: int, N: int, K: int, device: torch.device, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Realistic BF16 `(X, W, dY)` plus exact FP32 references `(Y_ref, dX_ref, dW_ref)`."""
    X, W = make_realistic_training_pair(M, N, K, device=device, seed=seed)
    # Realistic heavy-tailed upstream gradient dY [M, N] (token & channel kurtosis)
    dY, _ = make_realistic_training_pair(M, K, N, role="bwd_dy", device=device, seed=seed + 503)
    with torch.no_grad():
        Y_ref = torch.mm(X.float(), W.float().t())
        dX_ref = torch.mm(dY.float(), W.float())
        dW_ref = torch.mm(dY.float().t(), X.float())
    return X, W, dY, Y_ref, dX_ref, dW_ref


def evaluate_joint_cbean(
    g: JointTrainableCBean,
    *,
    shape_data: Dict[str, Tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float, float, float]],
    flush_buf: torch.Tensor,
    max_error: float = 0.50,
    min_cosine: float = 0.90,
    probe: Optional[MicroTrainProbe] = None,
    bench_iters: int = 8,
    require_zero_spill: bool = False,
    constraints: Any = None,
    precompiled: Optional[Tuple[CompiledJointCBean, float]] = None,
    multi_fidelity: bool = True,
    screen_cutoff_spd: Optional[float] = None,
    tag: str = "",
) -> JointCBeanRecord:
    if precompiled is not None:
        compiled, compile_s = precompiled
    else:
        t0 = time.perf_counter()
        compiled = compile_joint_cbean(
            g,
            require_zero_spill=require_zero_spill,
            max_regs_per_thread=getattr(constraints, "max_regs_per_thread", None) if constraints is not None else None,
            max_smem_bytes=getattr(constraints, "max_smem_bytes", None) if constraints is not None else None,
        )
        compile_s = time.perf_counter() - t0

    tri_spds: List[float] = []
    fwd_spds: List[float] = []
    dx_spds: List[float] = []
    dw_spds: List[float] = []
    eff_tfs: List[float] = []
    bean_ms_l: List[float] = []
    cublas_ms_l: List[float] = []

    y_rmses: List[float] = []
    dx_rmses: List[float] = []
    dw_rmses: List[float] = []
    y_coss: List[float] = []
    dx_coss: List[float] = []
    dw_coss: List[float] = []
    all_finite = True

    for s_idx, (role, (M, N, K, X, W, dY, Y_ref, dX_ref, dW_ref, cb_tri, cb_fwd, cb_dx, cb_dw)) in enumerate(shape_data.items()):
        Y, saved = compiled.forward_with_ctx(X, W, step=0)
        dX, dW = compiled.backward(X, W, dY, saved, step=0)
        torch.cuda.synchronize(X.device)

        if not (torch.isfinite(Y).all().item() and torch.isfinite(dX).all().item() and torch.isfinite(dW).all().item()):
            all_finite = False
            y_rmses.append(99.0); dx_rmses.append(99.0); dw_rmses.append(99.0)
            y_coss.append(0.0); dx_coss.append(0.0); dw_coss.append(0.0)
            break

        ry, cy = _error_metrics(Y, Y_ref)
        rdx, cdx = _error_metrics(dX, dX_ref)
        rdw, cdw = _error_metrics(dW, dW_ref)
        y_rmses.append(ry); y_coss.append(cy)
        dx_rmses.append(rdx); dx_coss.append(cdx)
        dw_rmses.append(rdw); dw_coss.append(cdw)

        def _tri_call() -> None:
            _, sv = compiled.forward_with_ctx(X, W, step=0)
            compiled.backward(X, W, dY, sv, step=0)

        # Tier-1 Multi-Fidelity ASHA early screen on first shape: skip full L2-flushed multi-shape
        # timing when accuracy is far outside gate or speed is clearly dominated!
        leg_rmse_0 = max(ry, rdx, rdw)
        leg_cos_0 = min(cy, cdx, cdw)
        if multi_fidelity and s_idx == 0 and (leg_rmse_0 > max_error * 1.45 or leg_cos_0 < min_cosine - 0.15):
            # Fast 3-iter timing without L2 flush just to feed the surrogate cleanly
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            _tri_call()
            ev0.record()
            for _ in range(3):
                _tri_call()
            ev1.record()
            torch.cuda.synchronize(X.device)
            b_tri = max(ev0.elapsed_time(ev1) / 3.0, 1e-4)
            tri_spds.append(cb_tri / b_tri)
            fwd_spds.append(cb_tri / b_tri); dx_spds.append(cb_tri / b_tri); dw_spds.append(cb_tri / b_tri)
            eff_tfs.append((6.0 * M * N * K) / (b_tri * 1e9))
            bean_ms_l.append(b_tri); cublas_ms_l.append(cb_tri)
            break

        b_tri = _bench_l2_flushed_ms(_tri_call, flush_buf, warmup=2, iters=bench_iters)
        if multi_fidelity and s_idx == 0 and screen_cutoff_spd is not None and (cb_tri / max(b_tri, 1e-6)) < screen_cutoff_spd:
            tri_spds.append(cb_tri / max(b_tri, 1e-6))
            fwd_spds.append(cb_tri / max(b_tri, 1e-6)); dx_spds.append(cb_tri / max(b_tri, 1e-6)); dw_spds.append(cb_tri / max(b_tri, 1e-6))
            eff_tfs.append((6.0 * M * N * K) / (max(b_tri, 1e-6) * 1e9))
            bean_ms_l.append(b_tri); cublas_ms_l.append(cb_tri)
            break

        # Lightweight per-leg attribution (3 iters each)
        b_fwd = _bench_l2_flushed_ms(lambda: compiled.forward_with_ctx(X, W, step=0), flush_buf, warmup=1, iters=3)
        _, sv0 = compiled.forward_with_ctx(X, W, step=0)
        b_dx = _bench_l2_flushed_ms(lambda: compiled._run_dx(dY, W, sv0, step=0), flush_buf, warmup=1, iters=3)
        b_dw = _bench_l2_flushed_ms(lambda: compiled._run_dw(dY, X, sv0, step=0), flush_buf, warmup=1, iters=3)

        tri_spds.append(cb_tri / max(b_tri, 1e-6))
        fwd_spds.append(cb_fwd / max(b_fwd, 1e-6))
        dx_spds.append(cb_dx / max(b_dx, 1e-6))
        dw_spds.append(cb_dw / max(b_dw, 1e-6))
        eff_tfs.append((6.0 * M * N * K) / (b_tri * 1e9))
        bean_ms_l.append(b_tri)
        cublas_ms_l.append(cb_tri)

    mean_ry, mean_cy = float(sum(y_rmses) / len(y_rmses)), float(sum(y_coss) / len(y_coss))
    mean_rdx, mean_cdx = float(sum(dx_rmses) / len(dx_rmses)), float(sum(dx_coss) / len(dx_coss))
    mean_rdw, mean_cdw = float(sum(dw_rmses) / len(dw_rmses)), float(sum(dw_coss) / len(dw_coss))

    max_rmse = max(mean_ry, mean_rdx, mean_rdw)
    min_cos = min(mean_cy, mean_cdx, mean_cdw)
    feasible = bool(all_finite and (max_rmse <= max_error) and (min_cos >= min_cosine))

    def _gm(xs: List[float]) -> float:
        return math.exp(sum(math.log(max(x, 1e-6)) for x in xs) / max(1, len(xs))) if xs else 0.0

    joint_spd = _gm(tri_spds)
    micro_vl: Optional[float] = None
    micro_delta: Optional[float] = None
    trainable = False
    if feasible and probe is not None:
        try:
            micro_vl, micro_delta, trainable = probe.probe(compiled)
        except Exception:
            micro_vl, micro_delta, trainable = float("inf"), float("inf"), False

    return JointCBeanRecord(
        fingerprint=g.fingerprint(),
        desc=g.short_desc(),
        genome=g.to_dict(),
        joint_speedup=round(joint_spd, 4),
        fwd_speedup=round(_gm(fwd_spds), 4),
        dx_speedup=round(_gm(dx_spds), 4),
        dw_speedup=round(_gm(dw_spds), 4),
        effective_tflops=round(sum(eff_tfs) / max(1, len(eff_tfs)), 2),
        max_leg_rel_rmse=round(max_rmse, 4),
        min_leg_cosine=round(min_cos, 4),
        mean_rel_rmse=round((mean_ry + mean_rdx + mean_rdw) / 3.0, 4),
        mean_cosine_sim=round((mean_cy + mean_cdx + mean_cdw) / 3.0, 4),
        leg_metrics={
            "Y": {"rel_rmse": round(mean_ry, 4), "cosine": round(mean_cy, 4)},
            "dX": {"rel_rmse": round(mean_rdx, 4), "cosine": round(mean_cdx, 4)},
            "dW": {"rel_rmse": round(mean_rdw, 4), "cosine": round(mean_cdw, 4)},
        },
        feasible=feasible,
        micro_val_loss=micro_vl,
        micro_loss_delta=micro_delta,
        trainable=trainable,
        mean_bean_tri_ms=round(sum(bean_ms_l) / max(1, len(bean_ms_l)), 3),
        mean_cublas_tri_ms=round(sum(cublas_ms_l) / max(1, len(cublas_ms_l)), 3),
        compile_s=round(compile_s, 3),
        tag=tag,
    )


def compute_joint_pareto(records: Sequence[JointCBeanRecord]) -> List[JointCBeanRecord]:
    """2D Pareto front maximizing `joint_speedup` and minimizing `max_leg_rel_rmse` (preferring feasible+trainable)."""
    pool = [r for r in records if r.feasible]
    if not pool:
        pool = list(records)
    # Deduplicate by fingerprint keeping best
    by_fp: Dict[str, JointCBeanRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.joint_speedup > prev.joint_speedup:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[JointCBeanRecord] = []
    for a in uniq:
        dominated = False
        for b in uniq:
            if b.fingerprint == a.fingerprint:
                continue
            # Prefer trainable over non-trainable at similar or better speed & error
            b_better_spd = b.joint_speedup >= a.joint_speedup
            b_better_err = b.max_leg_rel_rmse <= a.max_leg_rel_rmse
            b_strict = (b.joint_speedup > a.joint_speedup) or (b.max_leg_rel_rmse < a.max_leg_rel_rmse)
            if b_better_spd and b_better_err and b_strict and (b.trainable or not a.trainable):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda r: (r.max_leg_rel_rmse, -r.joint_speedup))
    return front


def export_joint_cbean_winners(
    records: Sequence[JointCBeanRecord],
    out_dir: Path,
) -> List[Path]:
    """Export top joint `.cbean` winners as verified `cbean 1` `.cbean` files on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []
    for i, r in enumerate(records[:8]):
        g = JointTrainableCBean.from_dict(r.genome)
        cap = g.to_cbean_capsule(name=f"joint_pareto_{i:02d}_{r.fingerprint[:8]}")
        txt = format_cbean(cap)
        # Round-trip parse verification!
        parse_cbean_text(txt)
        p = out_dir / f"pareto_{i:02d}_{r.fingerprint[:8]}.cbean"
        p.write_text(txt, encoding="utf-8")
        exported.append(p)
    return exported


def _joint_mechanism(g: JointTrainableCBean) -> str:
    from gemm.sparse_evo.free_rein import _pair_mechanism
    return f"{_pair_mechanism(g.fwd)}|{_pair_mechanism(g.dx)}|{_pair_mechanism(g.dw)}"


def _joint_features(g: JointTrainableCBean) -> List[float]:
    from gemm.sparse_evo.free_rein import _pair_features
    return (
        _pair_features(g.fwd)
        + _pair_features(g.dx)
        + _pair_features(g.dw)
        + [
            1.0 if g.reuse_fwd_q else 0.0,
            1.0 if g.bwd_stream_overlap else 0.0,
            1.0 if g.fused_bwd_gather else 0.0,
            float(g.fwd_scale),
            float(g.dx_scale),
            float(g.dw_scale),
        ]
    )


def _mutate_joint_schedule_only(
    g: JointTrainableCBean,
    rng: random.Random,
    *,
    constraints: Any = None,
) -> JointTrainableCBean:
    from gemm.sparse_evo.free_rein import _mutate_pair_schedule_only
    ac = getattr(constraints, "allowed_cores", None) if constraints is not None else None
    allow_asym = bool(getattr(constraints, "allow_asymmetric_bwd", True)) if constraints is not None else True
    if not allow_asym:
        m = _mutate_pair_schedule_only(g.fwd, rng, allowed_cores=ac)
        return replace(g, fwd=m, dx=m, dw=m)
    leg = rng.choice(("fwd", "dx", "dw"))
    return replace(g, **{leg: _mutate_pair_schedule_only(getattr(g, leg), rng, allowed_cores=ac)})


def run_joint_cbean_evolution(
    *,
    budget: int = 80,
    time_budget_s: Optional[float] = None,
    max_error: float = 0.50,
    min_cosine: float = 0.90,
    full_isa: bool = False,
    constraints: Any = None,
    optimizer: Any = None,
    compile_workers: int = 4,
    multi_fidelity: bool = True,
    shapes: Sequence[Tuple[str, int, int, int]] = DEFAULT_JOINT_SHAPES,
    device: str = "cuda:0",
    seed: int = 20261223,
    require_zero_spill: bool = False,
    bench_iters: int = 8,
    run_micro_probe: bool = True,
    out_json: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Co-evolve joint trainable `(Fwd, dX, dW)` `.cbean` capsules gated by `rmse <= max_error` & `cos >= min_cosine`."""
    t_start = time.perf_counter()
    dev = torch.device(device)
    rng = random.Random(seed)

    with torch.cuda.device(dev):
        cap_cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cap_cc[0]}{cap_cc[1]}"
        gpu_name = torch.cuda.get_device_name(dev)
        flush_buf = _make_l2_flush_buffer(dev, size_mb=64)

        shape_data: Dict[str, Any] = {}
        for idx_s, (role, M, N, K) in enumerate(shapes):
            X, W, dY, Y_ref, dX_ref, dW_ref = _make_tri_tensors(M, N, K, dev, seed + idx_s * 97)

            def _cb_tri(X=X, W=W, dY=dY) -> None:
                _ = torch.mm(X, W.t())
                _ = torch.mm(dY, W)
                _ = torch.mm(dY.t(), X)

            cb_tri = _bench_l2_flushed_ms(_cb_tri, flush_buf, warmup=3, iters=max(bench_iters, 10))
            cb_fwd = _bench_l2_flushed_ms(lambda X=X, W=W: torch.mm(X, W.t()), flush_buf, warmup=2, iters=6)
            cb_dx = _bench_l2_flushed_ms(lambda dY=dY, W=W: torch.mm(dY, W), flush_buf, warmup=2, iters=6)
            cb_dw = _bench_l2_flushed_ms(lambda dY=dY, X=X: torch.mm(dY.t(), X), flush_buf, warmup=2, iters=6)
            shape_data[role] = (M, N, K, X, W, dY, Y_ref, dX_ref, dW_ref, cb_tri, cb_fwd, cb_dx, cb_dw)

        probe = MicroTrainProbe(dev, steps=20, seed=seed + 11) if run_micro_probe else None

        if verbose:
            lim_s = f"{time_budget_s:.0f}s wall-clock" if time_budget_s is not None else f"{budget} evals"
            print(f"[joint-cbean] GPU={gpu_name} ({arch}) | budget={lim_s} | gate: max_rmse<={max_error:.2f} & min_cos>={min_cosine:.2f}")
            for role, tup in shape_data.items():
                M, N, K = tup[0], tup[1], tup[2]
                cb_tri = tup[9]
                cb_tf = (6.0 * M * N * K) / (cb_tri * 1e9)
                print(f"[joint-cbean]   {role:10s} ({M}x{N}x{K}): cuBLAS BF16 tri-leg={cb_tri:.3f} ms ({cb_tf:.1f} TF)")
            if probe is not None:
                print(
                    f"[joint-cbean]   Micro-train probe (20 steps): init={probe.init_val_loss:.4f} -> "
                    f"cuBLAS BF16={probe.base_val_loss:.4f} ({probe.base_ms:.0f} ms)"
                )

        # Resume from checkpoint if present
        records: List[JointCBeanRecord] = []
        archive: Dict[Tuple[int, int, int], Tuple[JointTrainableCBean, JointCBeanRecord]] = {}
        seen: set[str] = set()
        n_failed = 0
        best_feasible: Optional[JointCBeanRecord] = None
        best_trainable: Optional[JointCBeanRecord] = None

        def _niche_key(rec: JointCBeanRecord) -> Tuple[int, int, int]:
            c_bin = min(20, max(0, int(round(rec.min_leg_cosine * 20.0))))
            r_bin = min(10, max(0, int(rec.max_leg_rel_rmse / 0.05)))
            t_bin = 2 if rec.trainable else (1 if rec.feasible else 0)
            return (t_bin, c_bin, r_bin)

        def _register(cand: JointTrainableCBean, rec: JointCBeanRecord) -> None:
            nonlocal best_feasible, best_trainable
            records.append(rec)
            nk = _niche_key(rec)
            prev = archive.get(nk)
            if prev is None or rec.joint_speedup > prev[1].joint_speedup:
                archive[nk] = (cand, rec)
            if rec.feasible and (best_feasible is None or rec.joint_speedup > best_feasible.joint_speedup):
                best_feasible = rec
            if rec.trainable and (best_trainable is None or rec.joint_speedup > best_trainable.joint_speedup):
                best_trainable = rec

        if out_json is not None and out_json.exists():
            try:
                prev_data = json.loads(out_json.read_text(encoding="utf-8"))
                for rd in prev_data.get("all_records", []):
                    cand_r = JointTrainableCBean.from_dict(rd["genome"])
                    rec_r = JointCBeanRecord(**rd)
                    seen.add(rec_r.fingerprint)
                    _register(cand_r, rec_r)
                n_failed = int(prev_data.get("n_failed", 0))
                if verbose and records:
                    print(f"[joint-cbean] Resumed {len(records)} prior evals ({len(archive)} niches) from {out_json}")
            except Exception as e:
                if verbose:
                    print(f"[joint-cbean] Resume skipped ({e}); starting fresh.")

        seeds = _seed_joint_population(full_isa=full_isa, constraints=constraints)
        eff_zero_spill = bool(require_zero_spill or (getattr(constraints, "require_zero_spill", False) if constraints is not None else False))
        allow_asym_c = bool(getattr(constraints, "allow_asymmetric_bwd", True)) if constraints is not None else True
        allow_cm_c = bool(getattr(constraints, "allow_const_mutation", True)) if constraints is not None else True

        from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

        def _joint_cget(g: JointTrainableCBean) -> List[float]:
            return [float(g.fwd_scale), float(g.dx_scale), float(g.dw_scale)]

        def _joint_cset(g: JointTrainableCBean, v: Sequence[float]) -> JointTrainableCBean:
            if not allow_asym_c:
                s0 = round(max(0.5, min(2.5, float(v[0]))), 4)
                return replace(g, fwd_scale=s0, dx_scale=s0, dw_scale=s0)
            return replace(
                g,
                fwd_scale=round(max(0.5, min(2.5, float(v[0]))), 4),
                dx_scale=round(max(0.5, min(2.5, float(v[1]))), 4),
                dw_scale=round(max(0.5, min(2.5, float(v[2]))), 4),
            )

        space = EvolutionSpace(
            seeds=seeds,
            fingerprint_fn=lambda g: g.fingerprint(),
            mutate_fn=lambda g, r: mutate_joint_cbean(g, r, full_isa=full_isa, constraints=constraints),
            crossover_fn=(crossover_joint_cbean if allow_asym_c else None),
            schedule_mutate_fn=lambda g, r: _mutate_joint_schedule_only(g, r, constraints=constraints),
            mechanism_fn=_joint_mechanism,
            features_fn=_joint_features,
            continuous_get_fn=(_joint_cget if allow_cm_c else None),
            continuous_set_fn=(_joint_cset if allow_cm_c else None),
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)
        for cand_r, rec_r in archive.values():
            opt.seed_existing(
                cand_r,
                CandidateOutcome(
                    fingerprint=rec_r.fingerprint,
                    fitness=float(rec_r.joint_speedup),
                    error=float(rec_r.max_leg_rel_rmse),
                    cosine=float(rec_r.min_leg_cosine),
                    feasible=bool(rec_r.feasible),
                    trainable=bool(rec_r.trainable),
                    mechanism=_joint_mechanism(cand_r),
                    payload=rec_r,
                ),
            )

        def _save_ckpt() -> Dict[str, Any]:
            from cubeans.evolve.api import describe_evolution_boundaries
            pareto = compute_joint_pareto(records)
            feas_sorted = sorted([r for r in records if r.feasible], key=lambda x: (-int(x.trainable), -x.joint_speedup))
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "joint_trainable_cbean",
                "cbean_version": 1,
                "search_space_transparency": describe_evolution_boundaries(
                    "bf16_gemm_joint", full_isa=full_isa, max_error=max_error,
                    min_cosine=min_cosine, require_zero_spill=eff_zero_spill, constraints=constraints,
                ),
                "optimizer_stats": opt.stats(),
                "max_error": max_error,
                "min_cosine": min_cosine,
                "time_budget_s": time_budget_s,
                "shapes": [list(s) for s in shapes],
                "n_evaluated": len(records),
                "n_feasible": len(feas_sorted),
                "n_trainable": sum(1 for r in feas_sorted if r.trainable),
                "n_failed": n_failed,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "micro_baseline_val_loss": probe.base_val_loss if probe is not None else None,
                "best_trainable": asdict(best_trainable) if best_trainable is not None else None,
                "best_feasible": asdict(best_feasible) if best_feasible is not None else None,
                "pareto_front": [asdict(r) for r in pareto],
                "all_records": [asdict(r) for r in records],
            }
            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                cbean_dir = out_json.parent / f"joint_cbean_winners_{arch}"
                try:
                    export_joint_cbean_winners(pareto, cbean_dir)
                except Exception:
                    pass
            return payload

        def _budget_ok() -> bool:
            if time_budget_s is not None:
                return (time.perf_counter() - t_start) < time_budget_s
            return len(records) < budget

        max_regs_c = getattr(constraints, "max_regs_per_thread", None) if constraints is not None else None
        max_smem_c = getattr(constraints, "max_smem_bytes", None) if constraints is not None else None

        def _compile_joint_task(cand: JointTrainableCBean) -> Tuple[Optional[CompiledJointCBean], float, Optional[Exception]]:
            try:
                t0 = time.perf_counter()
                comp = compile_joint_cbean(
                    cand,
                    require_zero_spill=eff_zero_spill,
                    max_regs_per_thread=max_regs_c,
                    max_smem_bytes=max_smem_c,
                )
                return comp, time.perf_counter() - t0, None
            except Exception as exc:
                return None, 0.0, exc

        n_workers = max(1, int(compile_workers))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            while _budget_ok():
                rem = n_workers if time_budget_s is not None else max(1, min(n_workers, budget - len(records)))
                batch = opt.ask_batch(rem)
                if not batch:
                    break
                if len(batch) > 1 and n_workers > 1:
                    comp_res = list(pool.map(lambda it: _compile_joint_task(it[0]), batch))
                else:
                    comp_res = [_compile_joint_task(it[0]) for it in batch]

                for (cand, tag), (comp, c_s, c_err) in zip(batch, comp_res):
                    if not _budget_ok():
                        break
                    fp = cand.fingerprint()
                    seen.add(fp)
                    if c_err is not None or comp is None:
                        n_failed += 1
                        opt.tell(
                            cand,
                            CandidateOutcome(
                                fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0,
                                feasible=False, trainable=False, mechanism=_joint_mechanism(cand), failed=True,
                            ),
                        )
                        continue

                    try:
                        # Accuracy-only Tier-1 early screen (no speed cutoff on small shape 0, so sp24/mixed_mc/f8e4m3
                        # always get measured on large shapes like mlp_4k 4096^3 before scoring!)
                        sc_cut = None
                        rec = evaluate_joint_cbean(
                            cand,
                            shape_data=shape_data,
                            flush_buf=flush_buf,
                            max_error=max_error,
                            min_cosine=min_cosine,
                            probe=probe,
                            bench_iters=bench_iters,
                            require_zero_spill=eff_zero_spill,
                            constraints=constraints,
                            precompiled=(comp, c_s),
                            multi_fidelity=multi_fidelity,
                            screen_cutoff_spd=sc_cut,
                            tag=tag,
                        )
                    except Exception:
                        n_failed += 1
                        opt.tell(
                            cand,
                            CandidateOutcome(
                                fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0,
                                feasible=False, trainable=False, mechanism=_joint_mechanism(cand), failed=True,
                            ),
                        )
                        continue

                    _register(cand, rec)
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=rec.fingerprint,
                            fitness=float(rec.joint_speedup),
                            error=float(rec.max_leg_rel_rmse),
                            cosine=float(rec.min_leg_cosine),
                            feasible=bool(rec.feasible),
                            trainable=bool(rec.trainable),
                            mechanism=_joint_mechanism(cand),
                            payload=rec,
                        ),
                    )

                    if verbose and (
                        len(records) <= 10
                        or rec.trainable
                        or (rec.feasible and rec.joint_speedup >= 1.30)
                        or len(records) % 15 == 0
                    ):
                        elapsed = time.perf_counter() - t_start
                        flag = "TRAIN" if rec.trainable else ("FEAS " if rec.feasible else "skip ")
                        ml = f"dLoss={rec.micro_loss_delta:+.3f}" if rec.micro_loss_delta is not None else "dLoss=--"
                        print(
                            f"[joint-cbean] #{len(records):03d} ({elapsed:6.1f}s) [{flag}] "
                            f"tri={rec.joint_speedup:5.2f}x (F:{rec.fwd_speedup:.2f} dX:{rec.dx_speedup:.2f} dW:{rec.dw_speedup:.2f}) "
                            f"rmse={rec.max_leg_rel_rmse:.3f} cos={rec.min_leg_cosine:.4f} {ml} | {rec.desc}",
                            flush=True,
                        )

                    if out_json is not None and len(records) % 20 == 0:
                        _save_ckpt()
                    if len(records) % 40 == 0:
                        torch.cuda.empty_cache()

        payload = _save_ckpt()
        if verbose:
            pf = payload["pareto_front"]
            print(
                f"\n[joint-cbean] Done in {payload['elapsed_s']:.1f}s: "
                f"{payload['n_evaluated']} evals, {payload['n_feasible']} feasible, "
                f"{payload['n_trainable']} trainable, {len(pf)} Pareto points, {n_failed} failed"
            )
            for i, p in enumerate(pf):
                ml = f"dLoss={p['micro_loss_delta']:+.3f}" if p["micro_loss_delta"] is not None else ""
                tr = "TRAIN" if p["trainable"] else "FEAS"
                print(
                    f"  P{i:02d} [{tr}] tri={p['joint_speedup']:5.2f}x ({p['effective_tflops']:5.1f} eff-TF) "
                    f"max_rmse={p['max_leg_rel_rmse']:.4f} min_cos={p['min_leg_cosine']:.4f} {ml:12s} | {p['desc']}"
                )
        return payload
