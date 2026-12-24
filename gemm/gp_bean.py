"""Bitter-Lesson Genetic Programming over `.bean` Programs (`gemm/gp_bean.py`).

Evolves open, compositional **`.bean` program trees + full Bean CUDA schedules + quantization
schemes** from scratch (zero hand-crafted human recipes) directly on GPU to minimize
`(latency_ms, rel_l2_error)`:
  - Multi-branch additive residual programs: `Y = sum_i Branch_i(A, B)` where Branch 1+ is
    automatically fitted to the exact mathematical residual of earlier branches!
  - Per-stage `.bean` AST synthesis (`Contract1`, 2-stage mixed-precision `Chain2`, 2-stage
    `BlockDiag2` Monarch) with independent per-stage precisions (`bf16`, `f16`, `f8e4m3`, `i8`,
    `sp24_bf16`, `sp24_f16`), quantization modes (`dynamic_row` 2-pass vs `static_tensor` 1-pass),
    clip percentiles, K-domain transforms (`identity`, `importance`, `block64`, `stride`), fused
    pure-Bean gather+quantization prep kernels, and open co-evolved Bean TC-MMA CUDA schedules!
  - Strictly end-to-end from raw BF16 `A`: every gather, cast, transpose, and activation
    quantization runs inside the timed closure, and `(rel_l2_error, cosine_sim)` is computed from
    the exact same end-to-end callable that is benchmarked.
  - Compiles synthesized `.bean` programs directly with `bean-lang`, executes them on GPU,
    and exports Pareto-optimal programs as `.bean` + `.gbean` v2 artifacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

PORTFOLIOS_DIR = Path(__file__).resolve().parent / "portfolios"

# Pure-Bean single-pass and 2-pass input preparation & fused gather+quant kernels
_PREP_BEAN_SOURCES: Dict[str, str] = {
    "gp_row_quant_f8": (
        "bean gp_row_quant_f8(X: bf16[M, K], q_eps: f32) -> (Q: f8e4m3[M, K], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let amax = tile_fold k in 0..K using Max { abs(f32(X[m, k])) }\n"
        "    let sc = max(amax / 448.0, q_eps)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par k in 0..K {\n"
        "      Q[m, k] := f8e4m3(f32(X[m, k]) * inv_sc)\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_row_quant_i8": (
        "bean gp_row_quant_i8(X: bf16[M, K], q_eps: f32) -> (Q: i8[M, K], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let amax = tile_fold k in 0..K using Max { abs(f32(X[m, k])) }\n"
        "    let sc = max(amax / 127.0, q_eps)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par k in 0..K {\n"
        "      Q[m, k] := i8(clamp(f32(X[m, k]) * inv_sc, -127.0, 127.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_static_quant_f8_1d": (
        "bean gp_static_quant_f8_1d(X: bf16[L], inv_sc: f32) -> (Q: f8e4m3[L]) {\n"
        "  par i in 0..L {\n"
        "    Q[i] := f8e4m3(clamp(f32(X[i]) * inv_sc, -448.0, 448.0))\n"
        "  }\n"
        "}\n"
    ),
    "gp_static_quant_i8_1d": (
        "bean gp_static_quant_i8_1d(X: bf16[L], inv_sc: f32) -> (Q: i8[L]) {\n"
        "  par i in 0..L {\n"
        "    Q[i] := i8(clamp(f32(X[i]) * inv_sc, -127.0, 127.0))\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_k_bf16": (
        "bean gp_gather_k_bf16(X: bf16[M, K], Idx: i32[KE]) -> (Out: bf16[M, KE]) {\n"
        "  par m in 0..M {\n"
        "    par k in 0..KE {\n"
        "      Out[m, k] := X[m, clamp_idx(Idx[k], K)]\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_k_f16": (
        "bean gp_gather_k_f16(X: bf16[M, K], Idx: i32[KE]) -> (Out: f16[M, KE]) {\n"
        "  par m in 0..M {\n"
        "    par k in 0..KE {\n"
        "      Out[m, k] := f16(f32(X[m, clamp_idx(Idx[k], K)]))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_kblk64_bf16": (
        "bean gp_gather_kblk64_bf16(X: bf16[M, NB, BS], Idx: i32[NBE]) -> (Out: bf16[M, NBE, BS]) {\n"
        "  par m in 0..M {\n"
        "    par b in 0..NBE {\n"
        "      par s in 0..BS {\n"
        "        Out[m, b, s] := X[m, clamp_idx(Idx[b], NB), s]\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_kblk64_f16": (
        "bean gp_gather_kblk64_f16(X: bf16[M, NB, BS], Idx: i32[NBE]) -> (Out: f16[M, NBE, BS]) {\n"
        "  par m in 0..M {\n"
        "    par b in 0..NBE {\n"
        "      par s in 0..BS {\n"
        "        Out[m, b, s] := f16(f32(X[m, clamp_idx(Idx[b], NB), s]))\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_k_quant_f8": (
        "bean gp_gather_k_quant_f8(X: bf16[M, K], Idx: i32[KE], q_eps: f32) -> (Q: f8e4m3[M, KE], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let amax = tile_fold k in 0..KE using Max { abs(f32(X[m, clamp_idx(Idx[k], K)])) }\n"
        "    let sc = max(amax / 448.0, q_eps)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par k in 0..KE {\n"
        "      Q[m, k] := f8e4m3(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc)\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_k_quant_i8": (
        "bean gp_gather_k_quant_i8(X: bf16[M, K], Idx: i32[KE], q_eps: f32) -> (Q: i8[M, KE], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let amax = tile_fold k in 0..KE using Max { abs(f32(X[m, clamp_idx(Idx[k], K)])) }\n"
        "    let sc = max(amax / 127.0, q_eps)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par k in 0..KE {\n"
        "      Q[m, k] := i8(clamp(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc, -127.0, 127.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_static_quant_f8": (
        "bean gp_gather_static_quant_f8(X: bf16[M, K], Idx: i32[KE], inv_sc: f32) -> (Q: f8e4m3[M, KE]) {\n"
        "  par m in 0..M {\n"
        "    par k in 0..KE {\n"
        "      Q[m, k] := f8e4m3(clamp(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc, -448.0, 448.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_gather_static_quant_i8": (
        "bean gp_gather_static_quant_i8(X: bf16[M, K], Idx: i32[KE], inv_sc: f32) -> (Q: i8[M, KE]) {\n"
        "  par m in 0..M {\n"
        "    par k in 0..KE {\n"
        "      Q[m, k] := i8(clamp(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc, -127.0, 127.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "gp_u32_bfe_1d_lut_f8": (
        "bean gp_u32_bfe_1d_lut_f8(W_pack: u32[NW], Codebook: f32[C]) -> (W_q: f8e4m3[L]) {\n"
        "  par i in 0..L {\n"
        "    let raw = W_pack[clamp_idx(floordiv(i, 8), NW)]\n"
        "    let nib = bfe(raw, mod(i, 8) * 4, 4)\n"
        "    W_q[i] := f8e4m3(Codebook[clamp_idx(i32(nib), C)])\n"
        "  }\n"
        "}\n"
    ),
    "gp_u32_bfe_1d_lut_i8": (
        "bean gp_u32_bfe_1d_lut_i8(W_pack: u32[NW], Codebook: f32[C]) -> (W_q: i8[L]) {\n"
        "  par i in 0..L {\n"
        "    let raw = W_pack[clamp_idx(floordiv(i, 8), NW)]\n"
        "    let nib = bfe(raw, mod(i, 8) * 4, 4)\n"
        "    W_q[i] := i8(clamp(Codebook[clamp_idx(i32(nib), C)], -127.0, 127.0))\n"
        "  }\n"
        "}\n"
    ),
}


@dataclass
class BeanScheduleGene:
    """Open, freely mutatable Bean TC-MMA CUDA schedule gene (no hardcoded schedule tables!)."""

    tile_m: int = 64
    tile_n: int = 128
    tile_k: int = 64
    warps_m: int = 2
    warps_n: int = 2
    pipe_stages: int = 2
    swz_B: int = 5
    unroll: int = 2
    frag_reuse: str = "nm"
    cta_order: str = "swizzle2"
    epilogue_mode: str = "smem_vec"
    split_k: int = 1
    split_k_mode: str = "workspace"  # "workspace" | "atomic"

    def signature(self) -> Tuple[Any, ...]:
        return (
            self.tile_m, self.tile_n, self.tile_k,
            self.warps_m, self.warps_n, self.pipe_stages,
            self.swz_B, self.unroll, self.frag_reuse,
            self.cta_order, self.epilogue_mode, self.split_k,
            self.split_k_mode if self.split_k > 1 else "none",
        )

    def to_overrides(self, dtype: str) -> Dict[str, Any]:
        tk = self.tile_k
        base_dt = dtype[5:] if dtype.startswith("sp24_") else dtype
        if dtype.startswith("sp24_"):
            if base_dt in ("bf16", "f16"):
                tk = 32 if tk < 64 else 64
            elif base_dt == "i8":
                tk = 32 if tk <= 32 else 64
            else:
                tk = 64
        elif base_dt in ("bf16", "f16") and tk > 64:
            tk = 64
        elif base_dt in ("f8e4m3", "f8e5m2", "i8") and tk < 64:
            tk = 64
        elem_b = 1 if base_dt in ("f8e4m3", "f8e5m2", "i8") else 2
        ps = int(self.pipe_stages)
        while ps > 1 and ps * (self.tile_m + self.tile_n) * tk * elem_b > 92 * 1024:
            ps -= 1
        ov: Dict[str, Any] = {
            "p0.tile_m": self.tile_m,
            "p1.tile_n": self.tile_n,
            "c0.mma_mode": "tc_mma",
            "c0.tile_k": tk,
            "c0.swz_B": self.swz_B,
            "c0.unroll": self.unroll,
            "p0.warps_m": self.warps_m,
            "p1.warps_n": self.warps_n,
            "c0.pipe_stages": ps,
            "c0.frag_reuse": self.frag_reuse,
            "p0.cta_order": self.cta_order,
            "p1.epilogue_mode": self.epilogue_mode,
            "c0.split_k": self.split_k,
            "c0.skinny_gemv": 0,
        }
        if self.split_k > 1:
            ov["c0.split_k_mode"] = self.split_k_mode
        if base_dt in ("bf16", "f16"):
            ov["c0.smem_prec"] = "native"
        return ov

    def short_id(self) -> str:
        raw = repr(self.signature()).encode("utf-8")
        return hashlib.sha1(raw).hexdigest()[:6]

    @staticmethod
    def random(rng: random.Random, dtype: str, *, min_tile: int = 32) -> "BeanScheduleGene":
        base_dt = dtype[5:] if dtype.startswith("sp24_") else dtype
        t_choices = [64, 128] if min_tile >= 64 else [32, 64, 128]
        tm = rng.choice(t_choices)
        tn = rng.choice(t_choices)
        if dtype == "sp24_i8":
            tk = rng.choice([32, 64])
        elif base_dt in ("f8e4m3", "f8e5m2", "i8"):
            tk = rng.choice([64, 128] if not dtype.startswith("sp24_") else [64])
        else:
            tk = rng.choice([32, 64])
        wm, wn = rng.choice([(2, 2), (2, 4), (4, 2)] if min_tile >= 64 else [(1, 2), (2, 1), (2, 2), (2, 4), (4, 2)])
        if tm < wm * 16:
            wm = max(1, tm // 16)
        if tn < wn * 16:
            wn = max(1, tn // 16)
        return BeanScheduleGene(
            tile_m=tm,
            tile_n=tn,
            tile_k=tk,
            warps_m=wm,
            warps_n=wn,
            pipe_stages=rng.choice([2, 3, 4]),
            swz_B=rng.choice([4, 5]),
            unroll=rng.choice([1, 2, 4]),
            frag_reuse=rng.choice(["mn", "nm"]),
            cta_order=rng.choice(["linear", "swizzle2", "swizzle4"]),
            epilogue_mode=rng.choice(["direct", "smem_vec", "reg_pack"]),
            split_k=rng.choice([1, 1, 1, 2]),
            split_k_mode=rng.choice(["workspace", "atomic"]),
        )

    def mutate(self, rng: random.Random, dtype: str) -> "BeanScheduleGene":
        base_dt = dtype[5:] if dtype.startswith("sp24_") else dtype
        g = BeanScheduleGene(**asdict(self))
        for _ in range(rng.randint(1, 2)):
            k = rng.randrange(11)
            if k == 0:
                g.tile_m = rng.choice([32, 64, 128])
            elif k == 1:
                g.tile_n = rng.choice([32, 64, 128])
            elif k == 2:
                if dtype == "sp24_i8":
                    g.tile_k = rng.choice([32, 64])
                elif base_dt in ("f8e4m3", "f8e5m2", "i8"):
                    g.tile_k = rng.choice([64, 128] if not dtype.startswith("sp24_") else [64])
                else:
                    g.tile_k = rng.choice([32, 64])
            elif k == 3:
                g.warps_m, g.warps_n = rng.choice([(1, 2), (2, 1), (2, 2), (2, 4), (4, 2)])
            elif k == 4:
                g.pipe_stages = rng.choice([2, 3, 4])
            elif k == 5:
                g.swz_B = rng.choice([4, 5])
            elif k == 6:
                g.unroll = rng.choice([1, 2, 4])
            elif k == 7:
                g.frag_reuse = rng.choice(["mn", "nm"])
            elif k == 8:
                g.cta_order = rng.choice(["linear", "swizzle2", "swizzle4"])
            elif k == 9:
                g.epilogue_mode = rng.choice(["direct", "smem_vec", "reg_pack"])
            else:
                g.split_k = rng.choice([1, 2, 4])
                g.split_k_mode = rng.choice(["workspace", "atomic"])
        if g.tile_m < g.warps_m * 16:
            g.warps_m = max(1, g.tile_m // 16)
        if g.tile_n < g.warps_n * 16:
            g.warps_n = max(1, g.tile_n // 16)
        return g


@dataclass
class BeanStageGene:
    """One tensor-contraction stage in a synthesized `.bean` program."""

    dtype: str = "bf16"                 # "bf16" | "f16" | "f8e4m3" | "f8e5m2" | "i8" | "w4lut_*" | "sp24_{bf16,f16,i8,f8e4m3,f8e5m2}"
    use_bean: bool = True
    quant_mode: str = "fused_view"      # "fused_view" | "fused_block_scale" | "fused_kfold" | "static_tensor" | "dynamic_row"
    clip_pct: float = 1.0               # calibration percentile for static/fused scaling (0.999, 0.9999, 1.0)
    block_k: int = 64                   # block size for 1xBK block_scale operand view
    kfold_op: str = "+"                 # "+" | "-" for linear K-fold operand view (`0..K:2 ± 1..K:2`)
    sched: BeanScheduleGene = field(default_factory=BeanScheduleGene)

    def signature(self) -> Tuple[Any, ...]:
        qpart = (
            (self.quant_mode, self.clip_pct, self.block_k if self.quant_mode == "fused_block_scale" else 0, self.kfold_op if self.quant_mode == "fused_kfold" else "")
            if self.dtype in ("f8e4m3", "f8e5m2", "i8", "w4lut_f8", "w4lut_i8", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2")
            else ()
        )
        spart = self.sched.signature() if self.use_bean else ()
        return (self.dtype, self.use_bean, qpart, spart)


@dataclass
class BeanBranchGene:
    """One additive branch of a synthesized approximate GEMM `.bean` program."""

    topology: str = "contract1"    # "contract1" | "chain2" | "monarch2"
    k_transform: str = "identity"  # "identity" | "importance" | "block64" | "stride"
    k_frac: float = 1.0            # fraction of K retained [0.05 .. 1.0]
    rank_frac: float = 0.25        # FLOP fraction for chain2 [0.04 .. 0.75]
    monarch_g: int = 4             # groups for monarch2
    monarch_s: int = 32            # sub-rank for monarch2
    stage1: BeanStageGene = field(default_factory=BeanStageGene)
    stage2: BeanStageGene = field(default_factory=BeanStageGene)

    def signature(self) -> Tuple[Any, ...]:
        return (
            self.topology, self.k_transform, round(self.k_frac, 4), round(self.rank_frac, 4),
            self.monarch_g, self.monarch_s,
            self.stage1.signature(),
            self.stage2.signature() if self.topology == "chain2" else (),
        )


@dataclass
class BeanProgramGenome:
    """Open multi-branch `.bean` GP genome: `Y = opt_scale * sum_i Branch_i(A, B_residual_i)`."""

    branches: List[BeanBranchGene]
    opt_scale: bool = True

    def signature(self) -> Tuple[Any, ...]:
        return (tuple(b.signature() for b in self.branches), self.opt_scale)

    def short_name(self) -> str:
        parts = []
        for br in self.branches:
            def _st(s: BeanStageGene) -> str:
                qtag = ""
                if s.dtype in ("f8e4m3", "f8e5m2", "i8"):
                    if s.quant_mode == "fused_view":
                        qtag = ":fv"
                    elif s.quant_mode == "fused_block_scale":
                        qtag = f":bs{s.block_k}"
                    elif s.quant_mode == "fused_kfold":
                        qtag = f":kf{s.kfold_op}"
                    elif s.quant_mode == "static_tensor":
                        qtag = ":st"
                btag = "" if s.use_bean else "(cb)"
                return f"{s.dtype}{qtag}{btag}"

            s1 = _st(br.stage1)
            kt = "" if br.k_transform == "identity" or br.k_frac >= 0.99 else f"_{br.k_transform[:3]}{int(round(br.k_frac * 100))}"
            if br.topology == "contract1":
                parts.append(f"C1[{s1}{kt}]")
            elif br.topology == "chain2":
                s2 = _st(br.stage2)
                parts.append(f"Ch2[{s1}->{s2}_r{int(round(br.rank_frac * 100))}{kt}]")
            else:
                parts.append(f"Mon[{br.monarch_g}x{br.monarch_s}{kt}]")
        return " + ".join(parts)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "BeanProgramGenome":
        def _st(sd: Dict[str, Any]) -> BeanStageGene:
            sc = sd.get("sched", {})
            return BeanStageGene(
                dtype=sd["dtype"],
                use_bean=bool(sd.get("use_bean", True)),
                quant_mode=sd.get("quant_mode", "dynamic_row"),
                clip_pct=float(sd.get("clip_pct", 1.0)),
                block_k=int(sd.get("block_k", 64)),
                kfold_op=str(sd.get("kfold_op", "+")),
                sched=BeanScheduleGene(**sc) if isinstance(sc, dict) and sc else BeanScheduleGene(),
            )

        brs = [
            BeanBranchGene(
                topology=b["topology"],
                k_transform=b.get("k_transform", "identity"),
                k_frac=float(b.get("k_frac", 1.0)),
                rank_frac=float(b.get("rank_frac", 0.25)),
                monarch_g=int(b.get("monarch_g", 4)),
                monarch_s=int(b.get("monarch_s", 32)),
                stage1=_st(b["stage1"]),
                stage2=_st(b["stage2"]),
            )
            for b in d["branches"]
        ]
        return BeanProgramGenome(branches=brs, opt_scale=bool(d.get("opt_scale", True)))


def _quant_bounds(dtype: str) -> float:
    if dtype == "f8e4m3":
        return 448.0
    if dtype == "f8e5m2":
        return 57344.0
    if dtype == "i8":
        return 127.0
    return 1.0


def synthesize_fused_view_stage_source(
    op_name: str,
    dtype: str,
    *,
    view_mode: str = "static",  # "static" | "block_scale" | "kfold" | "kgather_flt"
    block_k: int = 64,
    kfold_op: str = "+",
    use_kgather: bool = False,
    clip_bound: Optional[float] = None,
) -> str:
    """Synthesize a single-stage Bean v0.5.2 fused Global->SMEM operand-view GEMM kernel.

    Eliminates separate HBM round-trip prep kernels (`gp_static_quant_*`, `gp_gather_k_*`)
    by fusing quantization (`f8e4m3`/`f8e5m2`/`i8`), symmetric outlier clipping (`clamp`),
    `k_gather` (`clamp_idx(Idx[:], KS)`), linear K-folds (`0..K:2 ± 1..K:2`), or `1xBK`
    `block_scale` directly into the Tensor Core MMA Global->SMEM tile load.
    """
    if view_mode == "kgather_flt":
        dt = "f16" if dtype == "f16" else "bf16"
        a_expr = (
            "f16(A[m, clamp_idx(Idx[:], KS)])"
            if dt == "f16"
            else "A[m, clamp_idx(Idx[:], KS)]"
        )
        return (
            f"bean {op_name}(\n"
            f"    A: bf16[M, KS], Idx: i32[K], B: {dt}[N, K], out_scale: f32\n"
            f") -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      C[m, n] := bf16(contract({a_expr}, B[n, :]^T) * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )

    c_lim = float(clip_bound) if clip_bound is not None else _quant_bounds(dtype)
    acc_expr = "f32(acc)" if dtype == "i8" else "acc"

    if view_mode == "block_scale":
        return (
            f"bean {op_name}(\n"
            f"    A: bf16[M, K], B: {dtype}[N, K],\n"
            f"    SA: f32[M, KB], SB: f32[N, KB],\n"
            f"    inv_a_sc: f32, out_scale: f32\n"
            f") -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(\n"
            f"        block_scale({dtype}(clamp(A[m, :] * inv_a_sc, -{c_lim}, {c_lim})), SA[m, :], {int(block_k)}),\n"
            f"        block_scale(B[n, :], SB[n, :], {int(block_k)})^T\n"
            f"      )\n"
            f"      C[m, n] := bf16(acc * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )

    if view_mode == "kfold":
        op_s = "-" if kfold_op == "-" else "+"
        return (
            f"bean {op_name}(\n"
            f"    A: bf16[M, K], B: {dtype}[N, K],\n"
            f"    ScaleB: f32[N], inv_a_sc: f32, out_scale: f32\n"
            f") -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(\n"
            f"        {dtype}(clamp((A[m, 0..K:2] {op_s} A[m, 1..K:2]) * inv_a_sc, -{c_lim}, {c_lim})),\n"
            f"        B[n, 0..K:2]^T\n"
            f"      )\n"
            f"      C[m, n] := bf16({acc_expr} * ScaleB[n] * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )

    if use_kgather:
        return (
            f"bean {op_name}(\n"
            f"    A: bf16[M, KS], Idx: i32[K], B: {dtype}[N, K],\n"
            f"    ScaleB: f32[N], inv_a_sc: f32, out_scale: f32\n"
            f") -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(\n"
            f"        {dtype}(clamp(A[m, clamp_idx(Idx[:], KS)] * inv_a_sc, -{c_lim}, {c_lim})),\n"
            f"        B[n, :]^T\n"
            f"      )\n"
            f"      C[m, n] := bf16({acc_expr} * ScaleB[n] * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )

    return (
        f"bean {op_name}(\n"
        f"    A: bf16[M, K], B: {dtype}[N, K],\n"
        f"    ScaleB: f32[N], inv_a_sc: f32, out_scale: f32\n"
        f") -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      let acc = contract({dtype}(clamp(A[m, :] * inv_a_sc, -{c_lim}, {c_lim})), B[n, :]^T)\n"
        f"      C[m, n] := bf16({acc_expr} * ScaleB[n] * out_scale)\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synthesize_fused_multibranch_source(
    op_name: str,
    bulk_dtype: str,
    *,
    outlier_dtype: str = "bf16",
    bulk_use_kgather: bool = False,
    outlier_use_kgather: bool = True,
) -> str:
    """Synthesize a single-CTA Bean v0.5.2 mixed-dtype / mixed-K multi-contract GEMM kernel.

    Fuses a bulk quantized contraction (`i8` IMMA.16832 or `f8e4m3`/`f8e5m2` QMMA.16832 over `K`
    or gathered `KB`) with a `bf16`/`f16` (`HMMA.16816`) rank-`R` outlier contraction using
    sequential dynamic SMEM aliasing (`+ 0` offset reuse) — zero extra launches or HBM intermediates.
    """
    c_lim = _quant_bounds(bulk_dtype)
    bulk_acc = "f32(c_bulk)" if bulk_dtype == "i8" else "c_bulk"
    odt = "f16" if outlier_dtype == "f16" else "bf16"

    if bulk_use_kgather:
        bulk_params = f"A: bf16[M, K], IdxBulk: i32[KB], B_q: {bulk_dtype}[N, KB], ScaleB: f32[N], inv_a_sc: f32, bulk_scale: f32"
        bulk_lhs = f"{bulk_dtype}(clamp(A[m, clamp_idx(IdxBulk[:], K)] * inv_a_sc, -{c_lim}, {c_lim}))"
    else:
        bulk_params = f"A: bf16[M, K], B_q: {bulk_dtype}[N, K], ScaleB: f32[N], inv_a_sc: f32, bulk_scale: f32"
        bulk_lhs = f"{bulk_dtype}(clamp(A[m, :] * inv_a_sc, -{c_lim}, {c_lim}))"

    if outlier_use_kgather:
        out_params = f"IdxOut: i32[R], B_out: {odt}[N, R], out_scale: f32"
        out_lhs = f"f16(A[m, clamp_idx(IdxOut[:], K)])" if odt == "f16" else "A[m, clamp_idx(IdxOut[:], K)]"
    else:
        out_params = f"A_out: {odt}[M, R], B_out: {odt}[N, R], out_scale: f32"
        out_lhs = "A_out[m, :]"

    return (
        f"bean {op_name}(\n"
        f"    {bulk_params},\n"
        f"    {out_params}\n"
        f") -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      let c_bulk = contract({bulk_lhs}, B_q[n, :]^T)\n"
        f"      let c_out = contract({out_lhs}, B_out[n, :]^T)\n"
        f"      C[m, n] := bf16(({bulk_acc} * ScaleB[n] * bulk_scale + c_out) * out_scale)\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synthesize_bean_stage_source(
    op_name: str,
    dtype: str,
    *,
    with_scale: bool = True,
    static_a_scale: bool = False,
) -> str:
    """Dynamically synthesize a valid `.bean` kernel source for a GP contraction stage."""
    if dtype.startswith("sp24_"):
        from cubeans.nn.sparse import build_bean_sp24_source

        base_dt = dtype[5:]
        return build_bean_sp24_source(
            op_name,
            base_dt,
            with_scale=bool(with_scale and base_dt in ("i8", "f8e4m3", "f8e5m2")),
            static_a_scale=static_a_scale,
        )
    if dtype in ("f8e4m3", "f8e5m2"):
        if static_a_scale:
            return (
                f"bean {op_name}(\n"
                f"    A: {dtype}[M, K], B: {dtype}[N, K],\n"
                f"    ScaleB: f32[N], out_scale: f32\n"
                f") -> (C: bf16[M, N]) {{\n"
                f"  par m in 0..M {{\n"
                f"    par n in 0..N {{\n"
                f"      let acc = contract(A[m, :], B[n, :]^T)\n"
                f"      C[m, n] := bf16(acc * ScaleB[n] * out_scale)\n"
                f"    }}\n"
                f"  }}\n"
                f"}}\n"
            )
        return (
            f"bean {op_name}(\n"
            f"    A: {dtype}[M, K], B: {dtype}[N, K],\n"
            f"    ScaleA: f32[M], ScaleB: f32[N], out_scale: f32\n"
            f") -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(A[m, :], B[n, :]^T)\n"
            f"      C[m, n] := bf16(acc * ScaleA[m] * ScaleB[n] * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    if dtype == "i8":
        if static_a_scale:
            return (
                f"bean {op_name}(\n"
                f"    A: i8[M, K], B: i8[N, K],\n"
                f"    ScaleB: f32[N], out_scale: f32\n"
                f") -> (C: bf16[M, N]) {{\n"
                f"  par m in 0..M {{\n"
                f"    par n in 0..N {{\n"
                f"      let acc = contract(A[m, :], B[n, :]^T)\n"
                f"      C[m, n] := bf16(f32(acc) * ScaleB[n] * out_scale)\n"
                f"    }}\n"
                f"  }}\n"
                f"}}\n"
            )
        return (
            f"bean {op_name}(\n"
            f"    A: i8[M, K], B: i8[N, K],\n"
            f"    ScaleA: f32[M], ScaleB: f32[N], out_scale: f32\n"
            f") -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(A[m, :], B[n, :]^T)\n"
            f"      C[m, n] := bf16(f32(acc) * ScaleA[m] * ScaleB[n] * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    dt = "f16" if dtype == "f16" else "bf16"
    if with_scale:
        return (
            f"bean {op_name}(A: {dt}[M, K], B: {dt}[N, K], out_scale: f32) -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      C[m, n] := bf16(contract(A[m, :], B[n, :]^T) * out_scale)\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    return (
        f"bean {op_name}(A: {dt}[M, K], B: {dt}[N, K]) -> (C: {dt}[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      C[m, n] := {dt}(contract(A[m, :], B[n, :]^T))\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


class _BeanStageCompilerCache:
    """Compiles and caches open-schedule synthesized `.bean` stage and fused prep kernels on GPU."""

    def __init__(self, *, max_compiles: int = 44) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix="cubeans_gp_bean_"))
        self._cache: Dict[Tuple[str, bool, Tuple[Any, ...]], Any] = {}
        self._sources: Dict[Tuple[str, bool, Tuple[Any, ...]], Tuple[str, str]] = {}
        self._compiled_scheds_by_dt: Dict[Tuple[str, bool], List[BeanScheduleGene]] = {}
        self._prep_cache: Dict[str, Any] = {}
        self._max_compiles = max_compiles
        self._compile_count = 0

    def has_compile_budget(self) -> bool:
        return self._compile_count < self._max_compiles

    def known_scheds(self, dtype: str, static_a: bool) -> List[BeanScheduleGene]:
        return self._compiled_scheds_by_dt.get((dtype, static_a), [])

    def get_kernel(self, dtype: str, sched: BeanScheduleGene, *, static_a: bool = False) -> Optional[Any]:
        sa = bool(static_a) and dtype in ("f8e4m3", "f8e5m2", "i8", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2")
        key = (dtype, sa, sched.signature())
        if key in self._cache:
            return self._cache[key]
        if self._compile_count >= self._max_compiles:
            existing = self._compiled_scheds_by_dt.get((dtype, sa))
            if existing:
                return self._cache.get((dtype, sa, existing[0].signature()))
            return None

        from cubeans.runtime.jit import compile_kernel

        sid = sched.short_id()
        op_name = f"gp_mm_{dtype}_{'st' if sa else 'dy'}_{sid}"
        src = synthesize_bean_stage_source(op_name, dtype, with_scale=True, static_a_scale=sa)
        sp = self._dir / f"{op_name}.bean"
        sp.write_text(src, encoding="utf-8")
        self._sources[key] = (op_name, src)
        self._compile_count += 1

        ov = sched.to_overrides(dtype)
        try:
            kern = compile_kernel(
                sp,
                dtype="native",
                schedule_overrides=ov,
                fp_contract="fast_math",
                require_zero_spill=False,
            )
        except Exception:
            try:
                kern = compile_kernel(
                    sp,
                    dtype="native",
                    schedule_overrides=None,
                    fp_contract="fast_math",
                    require_zero_spill=False,
                )
            except Exception:
                kern = None
        self._cache[key] = kern
        if kern is not None:
            self._compiled_scheds_by_dt.setdefault((dtype, sa), []).append(sched)
        return kern

    def get_custom_kernel(
        self,
        cache_tag: str,
        op_name: str,
        src: str,
        dtype: str,
        sched: BeanScheduleGene,
    ) -> Optional[Any]:
        """Compile and cache any synthesized v0.5.2 fused-view or multi-branch `.bean` kernel."""
        key = (cache_tag, True, sched.signature())
        if key in self._cache:
            return self._cache[key]
        if self._compile_count >= self._max_compiles:
            existing = self._compiled_scheds_by_dt.get((cache_tag, True))
            if existing:
                return self._cache.get((cache_tag, True, existing[0].signature()))
            return None

        from cubeans.runtime.jit import compile_kernel

        sp = self._dir / f"{op_name}.bean"
        sp.write_text(src, encoding="utf-8")
        self._sources[key] = (op_name, src)
        self._compile_count += 1

        ov = sched.to_overrides(dtype)
        try:
            kern = compile_kernel(
                sp,
                dtype="native",
                schedule_overrides=ov,
                fp_contract="fast_math",
                require_zero_spill=False,
            )
        except Exception:
            try:
                kern = compile_kernel(
                    sp,
                    dtype="native",
                    schedule_overrides=None,
                    fp_contract="fast_math",
                    require_zero_spill=False,
                )
            except Exception:
                kern = None
        self._cache[key] = kern
        if kern is not None:
            self._compiled_scheds_by_dt.setdefault((cache_tag, True), []).append(sched)
        return kern

    def get_prep_kernel(self, name: str) -> Optional[Any]:
        if name in self._prep_cache:
            return self._prep_cache[name]
        src = _PREP_BEAN_SOURCES.get(name)
        if src is None:
            return None
        from cubeans.runtime.jit import compile_kernel

        sp = self._dir / f"{name}.bean"
        sp.write_text(src, encoding="utf-8")
        try:
            kern = compile_kernel(sp, dtype="native", fp_contract="fast_math", require_zero_spill=False)
        except Exception:
            kern = None
        self._prep_cache[name] = kern
        return kern

    def get_source(self, dtype: str, sched: BeanScheduleGene, *, static_a: bool = False) -> Optional[Tuple[str, str]]:
        sa = bool(static_a) and dtype in ("f8e4m3", "i8")
        return self._sources.get((dtype, sa, sched.signature()))

    def get_prep_source(self, name: str) -> Optional[str]:
        return _PREP_BEAN_SOURCES.get(name)


def _quant_fp8_row(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sc = X.float().abs().amax(dim=-1).clamp_min(1e-6) / 448.0
    q = (X.float() / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.contiguous(), sc.contiguous()


def _quant_fp8_e5m2_row(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sc = X.float().abs().amax(dim=-1).clamp_min(1e-6) / 57344.0
    q = (X.float() / sc.unsqueeze(-1)).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    return q.contiguous(), sc.contiguous()


def _quant_i8_row(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sc = X.float().abs().amax(dim=-1).clamp_min(1e-6) / 127.0
    q = (X.float() / sc.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), sc.contiguous()


def bench_cuda_graph_us(
    fn: Callable[[], Any],
    *,
    warmup: int = 8,
    iters: int = 40,
    graph_replays: int = 10,
) -> float:
    """Measure steady-state end-to-end execution latency in **microseconds** inside a CUDA Graph.

    Captures `fn()` into a `torch.cuda.CUDAGraph` after warmup (so all allocations, quant/gather
    metadata traffic, and scale reads are timed end-to-end with ~3 us Python overhead removed).
    Gracefully falls back to CUDA-event eager timing if an external op rejects graph capture.
    """
    with torch.no_grad():
        for _ in range(max(3, warmup)):
            fn()
        torch.cuda.synchronize()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            n_rep = max(1, int(iters))
            s.record()
            for _ in range(n_rep):
                g.replay()
            e.record()
            torch.cuda.synchronize()
            return (s.elapsed_time(e) * 1000.0) / n_rep
        except Exception:
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            n_rep = max(1, int(iters))
            s.record()
            for _ in range(n_rep):
                fn()
            e.record()
            torch.cuda.synchronize()
            return (s.elapsed_time(e) * 1000.0) / n_rep


def _calibrate_static_scale(X: torch.Tensor, qmax: float, clip_pct: float) -> float:
    with torch.no_grad():
        xa = X.detach().float().abs().reshape(-1)
        if clip_pct >= 0.99999 or xa.numel() < 1024:
            amax = float(xa.amax().item())
        else:
            # Fast subsampled quantile for large activation matrices
            if xa.numel() > 262_144:
                step = xa.numel() // 262_144
                xa = xa[::step]
            amax = float(torch.quantile(xa, clip_pct).item())
        return max(amax / qmax, 1e-6)


def _make_bf16_gather_prep(
    K_in: int,
    k_eff: int,
    device: torch.device,
    kcache: _BeanStageCompilerCache,
    idx_k_i32: torch.Tensor,
    idx_blk_i32: Optional[torch.Tensor],
    *,
    out_f16: bool = False,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], List[str]]:
    """Build a dynamic-M pure-Bean gather (optional BF16->FP16 cast) closure on raw BF16 `xin`."""
    if idx_blk_i32 is not None and K_in % 64 == 0 and k_eff % 64 == 0:
        pname = "gp_gather_kblk64_f16" if out_f16 else "gp_gather_kblk64_bf16"
        pk = kcache.get_prep_kernel(pname)
        if pk is not None:
            nb, nbe, bs = K_in // 64, k_eff // 64, 64
            tdt = torch.float16 if out_f16 else torch.bfloat16
            buf_state: List[Any] = [0, None, None, None]

            def _run_blk(xin: torch.Tensor, _k=pk, _idx=idx_blk_i32, _nb=nb, _nbe=nbe, _bs=bs, _ke=k_eff, _tdt=tdt, _st=buf_state):
                m = int(xin.shape[0])
                if _st[0] != m:
                    ob = torch.empty((m, _nbe, _bs), device=xin.device, dtype=_tdt)
                    dv = tuple({"M": m, "NB": _nb, "BS": _bs, "NBE": _nbe}[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, ob, dv, gr]
                ob, dv, gr = _st[1], _st[2], _st[3]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(xin.data_ptr(), _idx.data_ptr(), ob.data_ptr(), *dv, *gr, sp)
                if rc != 0:
                    raise RuntimeError(f"Bean prep {pname} failed rc={rc}")
                return ob.view(m, _ke)

            return _run_blk, [pname]

    pname = "gp_gather_k_f16" if out_f16 else "gp_gather_k_bf16"
    pk = kcache.get_prep_kernel(pname)
    if pk is not None:
        tdt = torch.float16 if out_f16 else torch.bfloat16
        buf_state = [0, None, None, None]

        def _run_col(xin: torch.Tensor, _k=pk, _idx=idx_k_i32, _ki=K_in, _ke=k_eff, _tdt=tdt, _st=buf_state):
            m = int(xin.shape[0])
            if _st[0] != m:
                ob = torch.empty((m, _ke), device=xin.device, dtype=_tdt)
                dv = tuple({"M": m, "K": _ki, "KE": _ke}[d] for d in _k.dim_names)
                gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                _st[:] = [m, ob, dv, gr]
            ob, dv, gr = _st[1], _st[2], _st[3]
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(xin.data_ptr(), _idx.data_ptr(), ob.data_ptr(), *dv, *gr, sp)
            if rc != 0:
                raise RuntimeError(f"Bean prep {pname} failed rc={rc}")
            return ob

        return _run_col, [pname]

    idx_l = idx_k_i32.long()
    if out_f16:
        return (lambda xin, _i=idx_l: xin.index_select(1, _i).to(torch.float16).contiguous()), []
    return (lambda xin, _i=idx_l: xin.index_select(1, _i).contiguous()), []


def _make_quant_prep(
    dt: str,
    quant_mode: str,
    K_in: int,
    k_eff: int,
    kcache: _BeanStageCompilerCache,
    idx_k_i32: Optional[torch.Tensor],
    *,
    static_scale: float = 1.0,
) -> Tuple[Callable[[torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]], List[str]]:
    """Build a dynamic-M pure-Bean quantization (or fused gather+quant) closure on raw BF16 `xin`.

    Returns `(fn, prep_names)` where `fn(xin) -> (Q, Scale_or_None)`.
    When `quant_mode == 'static_tensor'`, `Scale` is `None` (single-pass static scale!).
    """
    is_fp8 = dt == "f8e4m3"
    q_tdt = torch.float8_e4m3fn if is_fp8 else torch.int8
    inv_sc = 1.0 / max(static_scale, 1e-6)

    if quant_mode == "static_tensor":
        if idx_k_i32 is not None:
            pname = "gp_gather_static_quant_f8" if is_fp8 else "gp_gather_static_quant_i8"
            pk = kcache.get_prep_kernel(pname)
            if pk is not None:
                st: List[Any] = [0, None, None, None]

                def _run_gsq(xin: torch.Tensor, _k=pk, _idx=idx_k_i32, _inv=inv_sc, _ki=K_in, _ke=k_eff, _tdt=q_tdt, _st=st):
                    m = int(xin.shape[0])
                    if _st[0] != m:
                        qb = torch.empty((m, _ke), device=xin.device, dtype=_tdt)
                        dv = tuple({"M": m, "K": _ki, "KE": _ke}[d] for d in _k.dim_names)
                        gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                        _st[:] = [m, qb, dv, gr]
                    qb, dv, gr = _st[1], _st[2], _st[3]
                    sp = torch.cuda.current_stream().cuda_stream
                    rc = _k._fn(xin.data_ptr(), _idx.data_ptr(), float(_inv), qb.data_ptr(), *dv, *gr, sp)
                    if rc != 0:
                        raise RuntimeError(f"Bean prep {pname} failed rc={rc}")
                    return qb, None

                return _run_gsq, [pname]

        else:
            pname = "gp_static_quant_f8_1d" if is_fp8 else "gp_static_quant_i8_1d"
            pk = kcache.get_prep_kernel(pname)
            if pk is not None:
                st = [0, None, None, None]

                def _run_sq1d(xin: torch.Tensor, _k=pk, _inv=inv_sc, _ki=K_in, _tdt=q_tdt, _st=st):
                    m = int(xin.shape[0])
                    if _st[0] != m:
                        qb = torch.empty((m, _ki), device=xin.device, dtype=_tdt)
                        dv = (m * _ki,)
                        gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                        _st[:] = [m, qb, dv, gr]
                    qb, dv, gr = _st[1], _st[2], _st[3]
                    sp = torch.cuda.current_stream().cuda_stream
                    rc = _k._fn(xin.data_ptr(), float(_inv), qb.data_ptr(), *dv, *gr, sp)
                    if rc != 0:
                        raise RuntimeError(f"Bean prep {pname} failed rc={rc}")
                    return qb, None

                return _run_sq1d, [pname]

        # PyTorch fallback if prep kernel failed to compile
        qmax = 448.0 if is_fp8 else 127.0
        idx_l = idx_k_i32.long() if idx_k_i32 is not None else None

        def _fb_static(xin: torch.Tensor, _i=idx_l, _inv=inv_sc, _qm=qmax, _tdt=q_tdt):
            x = xin if _i is None else xin.index_select(1, _i)
            return (x.float() * _inv).clamp(-_qm, _qm).to(_tdt).contiguous(), None

        return _fb_static, []

    # Dynamic per-row absmax path
    if idx_k_i32 is not None:
        pname = "gp_gather_k_quant_f8" if is_fp8 else "gp_gather_k_quant_i8"
        pk = kcache.get_prep_kernel(pname)
        if pk is not None:
            st = [0, None, None, None, None]

            def _run_gq(xin: torch.Tensor, _k=pk, _idx=idx_k_i32, _ki=K_in, _ke=k_eff, _tdt=q_tdt, _st=st):
                m = int(xin.shape[0])
                if _st[0] != m:
                    qb = torch.empty((m, _ke), device=xin.device, dtype=_tdt)
                    scb = torch.empty((m,), device=xin.device, dtype=torch.float32)
                    dv = tuple({"M": m, "K": _ki, "KE": _ke}[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, qb, scb, dv, gr]
                qb, scb, dv, gr = _st[1], _st[2], _st[3], _st[4]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(xin.data_ptr(), _idx.data_ptr(), 1e-6, qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp)
                if rc != 0:
                    raise RuntimeError(f"Bean prep {pname} failed rc={rc}")
                return qb, scb

            return _run_gq, [pname]
        idx_l = idx_k_i32.long()
        qfn = _quant_fp8_row if is_fp8 else _quant_i8_row
        return (lambda xin, _i=idx_l, _qfn=qfn: _qfn(xin.index_select(1, _i))), []

    pname = "gp_row_quant_f8" if is_fp8 else "gp_row_quant_i8"
    pk = kcache.get_prep_kernel(pname)
    if pk is not None:
        st = [0, None, None, None, None]

        def _run_rq(xin: torch.Tensor, _k=pk, _ki=K_in, _tdt=q_tdt, _st=st):
            m = int(xin.shape[0])
            if _st[0] != m:
                qb = torch.empty((m, _ki), device=xin.device, dtype=_tdt)
                scb = torch.empty((m,), device=xin.device, dtype=torch.float32)
                dv = tuple({"M": m, "K": _ki}[d] for d in _k.dim_names)
                gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                _st[:] = [m, qb, scb, dv, gr]
            qb, scb, dv, gr = _st[1], _st[2], _st[3], _st[4]
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(xin.data_ptr(), 1e-6, qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp)
            if rc != 0:
                raise RuntimeError(f"Bean prep {pname} failed rc={rc}")
            return qb, scb

        return _run_rq, [pname]

    return (_quant_fp8_row if is_fp8 else _quant_i8_row), []


def _make_stage_runner(
    stage: BeanStageGene,
    X_raw_sample: torch.Tensor,
    W: torch.Tensor,
    col_rms: Optional[torch.Tensor],
    kcache: _BeanStageCompilerCache,
    *,
    idx_k_i32: Optional[torch.Tensor] = None,
    idx_blk_i32: Optional[torch.Tensor] = None,
    shared_quant_cache: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[Callable[[torch.Tensor], torch.Tensor], torch.Tensor, Optional[Callable[[float], None]], List[str]]]:
    """Compile one GP stage gene into a dynamic-M, strictly end-to-end runnable closure from raw BF16 `xin`."""
    from cubeans.nn.sparse import _to_sparse_24_cutlass

    M, K_in = int(X_raw_sample.shape[0]), int(X_raw_sample.shape[1])
    N, K = int(W.shape[0]), int(W.shape[1])
    dt = stage.dtype
    device = X_raw_sample.device

    if dt in ("i8", "w4lut_i8", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2", "f8e5m2") and not stage.use_bean:
        return None

    # 0. Bean v0.5 `.gbean v3` Bit-Packed 4-bit u32 (`bfe.u32`) + 16-entry LUT Codebook path!
    if dt in ("w4lut_f8", "w4lut_i8"):
        if (N * K) % 8 != 0:
            return None
        from gemm.capsule_v3 import pack_w4_lut_u32

        mm_dt = "f8e4m3" if dt == "w4lut_f8" else "i8"
        qmax = 448.0 if mm_dt == "f8e4m3" else 127.0
        lut_kname = "gp_u32_bfe_1d_lut_f8" if mm_dt == "f8e4m3" else "gp_u32_bfe_1d_lut_i8"
        lut_k = kcache.get_prep_kernel(lut_kname)
        if lut_k is None:
            return None
        W_pack, cb_sc, Wsc = pack_w4_lut_u32(W, target_qmax=qmax)
        L_w = N * K
        NW_w = L_w // 8
        C_w = int(cb_sc.numel())
        q_tdt = torch.float8_e4m3fn if mm_dt == "f8e4m3" else torch.int8
        w_deq_buf = torch.empty((L_w,), device=device, dtype=q_tdt)
        w_deq_2d = w_deq_buf.view(N, K)
        lut_dv = tuple({"NW": NW_w, "C": C_w, "L": L_w}[d] for d in lut_k.dim_names)
        lut_gr = tuple(int(f(*lut_dv)) for f in lut_k._grid_fns)

        def _dequant_w(_k=lut_k, _wp=W_pack, _cb=cb_sc, _wb=w_deq_buf, _w2=w_deq_2d, _dv=lut_dv, _gr=lut_gr):
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(_wp.data_ptr(), _cb.data_ptr(), _wb.data_ptr(), *_dv, *_gr, sp)
            if rc != 0:
                raise RuntimeError(f"Bean v3 {lut_kname} failed rc={rc}")
            return _w2

        static_a = stage.quant_mode == "static_tensor"
        a_sc = _calibrate_static_scale(X_raw_sample, qmax, stage.clip_pct) if static_a else 1.0
        qprep, prep_names = _make_quant_prep(mm_dt, stage.quant_mode, K_in, K, kcache, idx_k_i32, static_scale=a_sc)
        prep_names = [lut_kname] + prep_names

        if not stage.use_bean:
            if (
                mm_dt != "f8e4m3"
                or not (M >= 16 and M % 16 == 0 and N % 16 == 0 and K % 16 == 0)
                or torch.cuda.get_device_capability(device) < (8, 9)
            ):
                return None
            Wsc_r = Wsc.unsqueeze(0).clone()
            if static_a:
                Wsc_r.mul_(a_sc)
                ones_st: List[Any] = [0, None]

                def _run_w4_lt_st(xin: torch.Tensor, _dw=_dequant_w, _qp=qprep, _os=ones_st, _wsc=Wsc_r):
                    wq2 = _dw()
                    xq, _ = _qp(xin)
                    m = int(xq.shape[0])
                    if _os[0] != m:
                        _os[:] = [m, torch.ones((m, 1), device=xin.device, dtype=torch.float32)]
                    return torch._scaled_mm(xq, wq2.t(), scale_a=_os[1], scale_b=_wsc, out_dtype=torch.bfloat16)

                run_w4 = _run_w4_lt_st
            else:
                def _run_w4_lt_dy(xin: torch.Tensor, _dw=_dequant_w, _qp=qprep, _wsc=Wsc_r):
                    wq2 = _dw()
                    xq, xsc = _qp(xin)
                    return torch._scaled_mm(xq, wq2.t(), scale_a=xsc.unsqueeze(1), scale_b=_wsc, out_dtype=torch.bfloat16)

                run_w4 = _run_w4_lt_dy

            def _bake_w4_lt(alpha: float, _wsc=Wsc_r) -> None:
                _wsc.mul_(alpha)

            with torch.no_grad():
                return run_w4, run_w4(X_raw_sample), _bake_w4_lt, prep_names

        kern = kcache.get_kernel(mm_dt, stage.sched, static_a=static_a)
        if kern is None:
            return None
        scale_box = [a_sc if static_a else 1.0]
        out_state: List[Any] = [0, None, None, None]

        def _bake_w4_b(alpha: float, _sb=scale_box) -> None:
            _sb[0] *= alpha

        if static_a:
            def _run_w4_b_st(xin: torch.Tensor, _dw=_dequant_w, _k=kern, _qp=qprep, _wsc=Wsc, _sb=scale_box, _N=N, _K=K, _st=out_state):
                wq2 = _dw()
                xq, _ = _qp(xin)
                m = int(xq.shape[0])
                if _st[0] != m:
                    ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                    dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, ob, dv, gr]
                ob, dv, gr = _st[1], _st[2], _st[3]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(xq.data_ptr(), wq2.data_ptr(), _wsc.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
                if rc != 0:
                    raise RuntimeError(f"Bean v3 {dt} launch failed rc={rc}")
                return ob

            with torch.no_grad():
                return _run_w4_b_st, _run_w4_b_st(X_raw_sample).clone(), _bake_w4_b, prep_names

        def _run_w4_b_dy(xin: torch.Tensor, _dw=_dequant_w, _k=kern, _qp=qprep, _wsc=Wsc, _sb=scale_box, _N=N, _K=K, _st=out_state):
            wq2 = _dw()
            xq, xsc = _qp(xin)
            m = int(xq.shape[0])
            if _st[0] != m:
                ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
                gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                _st[:] = [m, ob, dv, gr]
            ob, dv, gr = _st[1], _st[2], _st[3]
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(xq.data_ptr(), wq2.data_ptr(), xsc.data_ptr(), _wsc.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
            if rc != 0:
                raise RuntimeError(f"Bean v3 {dt} launch failed rc={rc}")
            return ob

        with torch.no_grad():
            return _run_w4_b_dy, _run_w4_b_dy(X_raw_sample).clone(), _bake_w4_b, prep_names

    # 1. Hardware 2:4 semi-structured sparse paths (pure-Bean v0.5.2 `contract_sp24` OR CUTLASS/cuSPARSELt)
    if dt.startswith("sp24_"):
        base_dt = dt[len("sp24_"):]
        if stage.use_bean:
            from cubeans.nn.sparse import pack_sp24_weight

            if K < 32 or K % 4 != 0:
                return None
            uses_q = base_dt in ("i8", "f8e4m3", "f8e5m2")
            static_a = uses_q and (stage.quant_mode in ("static_tensor", "fused_view", "fused_block_scale", "fused_kfold"))
            kern = kcache.get_kernel(dt, stage.sched, static_a=static_a)
            if kern is None:
                return None
            w_nz, w_meta, w_sc = pack_sp24_weight(W, col_rms, dtype=base_dt)
            KH, KM = int(w_nz.shape[1]), int(w_meta.shape[1])
            scale_box = [1.0]
            out_state: List[Any] = [0, None, None, None]

            def _bake_sp24(alpha: float, _sb=scale_box) -> None:
                _sb[0] *= alpha

            prep_names: List[str] = []
            if uses_q:
                qmax = _quant_bounds(base_dt)
                a_sc = _calibrate_static_scale(X_raw_sample, qmax, stage.clip_pct) if static_a else 1.0
                if static_a:
                    scale_box[0] = a_sc
                if base_dt == "f8e5m2":
                    inv_sc = 1.0 / max(a_sc, 1e-6)
                    if static_a:
                        def _q_e5m2_st(xin: torch.Tensor, _i=idx_k_i32, _inv=inv_sc):
                            x = xin if _i is None else xin.index_select(1, _i.long())
                            return (x.float() * _inv).clamp(-57344.0, 57344.0).to(torch.float8_e5m2).contiguous(), None
                        qprep = _q_e5m2_st
                    else:
                        def _q_e5m2_dy(xin: torch.Tensor, _i=idx_k_i32):
                            x = xin if _i is None else xin.index_select(1, _i.long())
                            return _quant_fp8_e5m2_row(x)
                        qprep = _q_e5m2_dy
                else:
                    eff_qm = "static_tensor" if static_a else "dynamic_row"
                    qprep, prep_names = _make_quant_prep(base_dt, eff_qm, K_in, K, kcache, idx_k_i32, static_scale=a_sc)

                if static_a:
                    def _run_sp24_q_st(
                        xin: torch.Tensor, _k=kern, _qp=qprep, _wnz=w_nz, _wm=w_meta,
                        _wsc=w_sc, _sb=scale_box, _N=N, _K=K, _KH=KH, _KM=KM, _st=out_state,
                    ):
                        xq, _ = _qp(xin)
                        m = int(xq.shape[0])
                        if _st[0] != m:
                            ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                            dmap = {"M": m, "N": _N, "K": _K, "KH": _KH, "KM": _KM}
                            dv = tuple(dmap[d] for d in _k.dim_names)
                            gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                            _st[:] = [m, ob, dv, gr]
                        ob, dv, gr = _st[1], _st[2], _st[3]
                        sp = torch.cuda.current_stream().cuda_stream
                        rc = _k._fn(xq.data_ptr(), _wnz.data_ptr(), _wm.data_ptr(), _wsc.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
                        if rc != 0:
                            raise RuntimeError(f"Bean sp24 {dt} static launch failed rc={rc}")
                        return ob

                    with torch.no_grad():
                        return _run_sp24_q_st, _run_sp24_q_st(X_raw_sample).clone(), _bake_sp24, prep_names

                def _run_sp24_q_dy(
                    xin: torch.Tensor, _k=kern, _qp=qprep, _wnz=w_nz, _wm=w_meta,
                    _wsc=w_sc, _sb=scale_box, _N=N, _K=K, _KH=KH, _KM=KM, _st=out_state,
                ):
                    xq, xsc = _qp(xin)
                    m = int(xq.shape[0])
                    if _st[0] != m:
                        ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                        dmap = {"M": m, "N": _N, "K": _K, "KH": _KH, "KM": _KM}
                        dv = tuple(dmap[d] for d in _k.dim_names)
                        gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                        _st[:] = [m, ob, dv, gr]
                    ob, dv, gr = _st[1], _st[2], _st[3]
                    sp = torch.cuda.current_stream().cuda_stream
                    rc = _k._fn(xq.data_ptr(), _wnz.data_ptr(), _wm.data_ptr(), xsc.data_ptr(), _wsc.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
                    if rc != 0:
                        raise RuntimeError(f"Bean sp24 {dt} launch failed rc={rc}")
                    return ob

                with torch.no_grad():
                    return _run_sp24_q_dy, _run_sp24_q_dy(X_raw_sample).clone(), _bake_sp24, prep_names

            # Pure-Bean bf16 / f16 contract_sp24
            if idx_k_i32 is not None:
                gfn, prep_names = _make_bf16_gather_prep(
                    K_in, K, device, kcache, idx_k_i32, idx_blk_i32, out_f16=(base_dt == "f16")
                )
            elif base_dt == "f16":
                gfn = lambda xin: xin.to(torch.float16).contiguous()
            else:
                gfn = lambda xin: xin

            def _run_sp24_flt(
                xin: torch.Tensor, _k=kern, _g=gfn, _wnz=w_nz, _wm=w_meta,
                _sb=scale_box, _N=N, _K=K, _KH=KH, _KM=KM, _st=out_state,
            ):
                xc = _g(xin)
                m = int(xc.shape[0])
                if _st[0] != m:
                    ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                    dmap = {"M": m, "N": _N, "K": _K, "KH": _KH, "KM": _KM}
                    dv = tuple(dmap[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, ob, dv, gr]
                ob, dv, gr = _st[1], _st[2], _st[3]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(xc.data_ptr(), _wnz.data_ptr(), _wm.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
                if rc != 0:
                    raise RuntimeError(f"Bean sp24 {dt} launch failed rc={rc}")
                return ob

            with torch.no_grad():
                return _run_sp24_flt, _run_sp24_flt(X_raw_sample).clone(), _bake_sp24, prep_names

        # Vendor CUTLASS / cuSPARSELt 2:4 path (`use_bean=False`)
        if dt not in ("sp24_bf16", "sp24_f16") or M % 64 != 0:
            return None
        tdt = torch.float16 if dt == "sp24_f16" else torch.bfloat16
        Wt = W.to(tdt).contiguous()
        w_sp = _to_sparse_24_cutlass(Wt, col_rms)
        if w_sp is None:
            return None
        prep_names = []
        if idx_k_i32 is not None:
            gfn, prep_names = _make_bf16_gather_prep(
                K_in, K, device, kcache, idx_k_i32, idx_blk_i32, out_f16=(dt == "sp24_f16")
            )
            if dt == "sp24_f16":
                fn = lambda xin, _g=gfn, _w=w_sp: F.linear(_g(xin), _w).to(torch.bfloat16)
            else:
                fn = lambda xin, _g=gfn, _w=w_sp: F.linear(_g(xin), _w)
        elif dt == "sp24_f16":
            fn = lambda xin, _w=w_sp: F.linear(xin.to(torch.float16), _w).to(torch.bfloat16)
        else:
            fn = lambda xin, _w=w_sp: F.linear(xin, _w)
        with torch.no_grad():
            return fn, fn(X_raw_sample), None, prep_names

    # Helper for optional shared-input quantization memoization (full-K dynamic_row or static_tensor!)
    def _wrap_qprep(qfn, qtag: str):
        if shared_quant_cache is None or idx_k_i32 is not None:
            return qfn

        def _cached_q(xin: torch.Tensor, _qfn=qfn, _tag=qtag, _cache=shared_quant_cache):
            # Hold a strong reference to `xin.untyped_storage()` in the 1-slot cache so PyTorch's
            # CUDA caching allocator can NEVER recycle `data_ptr()` while cached!
            st = xin.untyped_storage()
            key = (_tag, st.data_ptr(), xin.storage_offset(), xin._version, tuple(xin.shape))
            hit = _cache.get("last")
            if hit is not None and hit[0] == key:
                return hit[2]
            res = _qfn(xin)
            _cache["last"] = (key, st, res)
            return res

        return _cached_q

    # 2. Vendor cuBLAS / cuBLASLt stage path (strictly live prep on `xin`!)
    if not stage.use_bean:
        if dt == "f8e4m3":
            if (
                not (M >= 16 and M % 16 == 0 and N % 16 == 0 and K % 16 == 0)
                or torch.cuda.get_device_capability(device) < (8, 9)
            ):
                return None
            Wq, Wsc = _quant_fp8_row(W)
            WqT = Wq.t()
            Wsc_r = Wsc.unsqueeze(0).clone()
            static_a = stage.quant_mode == "static_tensor"
            a_sc = _calibrate_static_scale(X_raw_sample, 448.0, stage.clip_pct) if static_a else 1.0
            qprep, prep_names = _make_quant_prep("f8e4m3", stage.quant_mode, K_in, K, kcache, idx_k_i32, static_scale=a_sc)
            qprep = _wrap_qprep(qprep, f"f8e4m3_st_{a_sc:.6g}" if static_a else "f8e4m3_dy")
            if static_a:
                # Fold static activation scale straight into Wsc_r and pass cached ones((m, 1)) for RowWise _scaled_mm!
                Wsc_r.mul_(a_sc)
                ones_state: List[Any] = [0, None]

                def _run_lt_st(xin: torch.Tensor, _qp=qprep, _wqT=WqT, _os=ones_state, _wsc=Wsc_r):
                    xq, _ = _qp(xin)
                    m = int(xq.shape[0])
                    if _os[0] != m:
                        _os[:] = [m, torch.ones((m, 1), device=xin.device, dtype=torch.float32)]
                    return torch._scaled_mm(xq, _wqT, scale_a=_os[1], scale_b=_wsc, out_dtype=torch.bfloat16)

                run_lt = _run_lt_st
            else:
                def _run_lt_dy(xin: torch.Tensor, _qp=qprep, _wqT=WqT, _wsc=Wsc_r):
                    xq, xsc = _qp(xin)
                    return torch._scaled_mm(xq, _wqT, scale_a=xsc.unsqueeze(1), scale_b=_wsc, out_dtype=torch.bfloat16)

                run_lt = _run_lt_dy

            def _bake_lt(alpha: float, _wsc=Wsc_r) -> None:
                _wsc.mul_(alpha)

            with torch.no_grad():
                return run_lt, run_lt(X_raw_sample), _bake_lt, prep_names

        if dt == "f16":
            W16 = W.to(torch.float16).contiguous().clone()
            prep_names = []
            if idx_k_i32 is not None:
                gfn, prep_names = _make_bf16_gather_prep(K_in, K, device, kcache, idx_k_i32, idx_blk_i32, out_f16=True)
                fn = lambda xin, _g=gfn, _w=W16: F.linear(_g(xin), _w).to(torch.bfloat16)
            else:
                fn = lambda xin, _w=W16: F.linear(xin.to(torch.float16), _w).to(torch.bfloat16)

            def _bake_f16(alpha: float, _w=W16) -> None:
                _w.mul_(alpha)

            with torch.no_grad():
                return fn, fn(X_raw_sample), _bake_f16, prep_names

        if dt == "bf16":
            Wc = W.to(torch.bfloat16).contiguous().clone()
            prep_names = []
            if idx_k_i32 is not None:
                gfn, prep_names = _make_bf16_gather_prep(K_in, K, device, kcache, idx_k_i32, idx_blk_i32, out_f16=False)
                fn = lambda xin, _g=gfn, _w=Wc: F.linear(_g(xin), _w)
            else:
                fn = lambda xin, _w=Wc: F.linear(xin, _w)

            def _bake_bf16(alpha: float, _w=Wc) -> None:
                _w.mul_(alpha)

            with torch.no_grad():
                return fn, fn(X_raw_sample), _bake_bf16, prep_names

        return None

    # 3. Pure synthesized Bean v0.5.2 kernel path (fused Global->SMEM operand views, fused k_gather, or dynamic-row!)
    scale_box = [1.0]
    out_state: List[Any] = [0, None, None, None]

    def _bake_bean(alpha: float, _sb=scale_box) -> None:
        _sb[0] *= alpha

    if dt in ("f8e4m3", "f8e5m2", "i8"):
        qmax = _quant_bounds(dt)
        # 3a. Single-stage fused Global->SMEM operand views (ZERO HBM round-trip prep kernels!)
        if stage.quant_mode in ("fused_view", "fused_block_scale", "fused_kfold"):
            sid = stage.sched.short_id()
            # 1xBK block_scale fused view
            if stage.quant_mode == "fused_block_scale" and idx_k_i32 is None and K % max(16, int(stage.block_k)) == 0:
                from gemm.capsule_v3 import _quantize_weight_blockwise

                blk_k = int(stage.block_k)
                KB = K // blk_k
                Wq, SB = _quantize_weight_blockwise(W, dt, block_k=blk_k)
                a_sc = _calibrate_static_scale(X_raw_sample, qmax, stage.clip_pct)
                inv_a_sc = 1.0 / max(a_sc, 1e-6)
                scale_box[0] = a_sc
                op_name = f"gp_fv_{dt}_bs{blk_k}_{sid}"
                src = synthesize_fused_view_stage_source(op_name, dt, view_mode="block_scale", block_k=blk_k)
                kern = kcache.get_custom_kernel(f"fv_{dt}_bs{blk_k}", op_name, src, dt, stage.sched)
                if kern is None:
                    return None
                sa_state: List[Any] = [0, None]

                def _run_fv_blk(
                    xin: torch.Tensor, _k=kern, _wq=Wq, _sb_t=SB, _inv=inv_a_sc,
                    _sb=scale_box, _N=N, _K=K, _KB=KB, _st=out_state, _sas=sa_state,
                ):
                    m = int(xin.shape[0])
                    if _sas[0] != m:
                        _sas[:] = [m, torch.ones((m, _KB), device=xin.device, dtype=torch.float32)]
                    if _st[0] != m:
                        ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                        dmap = {"M": m, "N": _N, "K": _K, "KB": _KB}
                        dv = tuple(dmap[d] for d in _k.dim_names)
                        gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                        _st[:] = [m, ob, dv, gr]
                    ob, dv, gr = _st[1], _st[2], _st[3]
                    sp = torch.cuda.current_stream().cuda_stream
                    rc = _k._fn(
                        xin.data_ptr(), _wq.data_ptr(), _sas[1].data_ptr(), _sb_t.data_ptr(),
                        float(_inv), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Bean GP fused block_scale {dt} launch failed rc={rc}")
                    return ob

                with torch.no_grad():
                    return _run_fv_blk, _run_fv_blk(X_raw_sample).clone(), _bake_bean, []

            # Linear K-fold fused view (`A[m, 0..K:2] ± A[m, 1..K:2]`, 2x K reduction!)
            if stage.quant_mode == "fused_kfold" and idx_k_i32 is None and K >= 64 and K % 2 == 0:
                op_s = "-" if stage.kfold_op == "-" else "+"
                with torch.no_grad():
                    w_even = W.float()[:, 0::2]
                    w_odd = W.float()[:, 1::2]
                    w_half = 0.5 * (w_even - w_odd) if op_s == "-" else 0.5 * (w_even + w_odd)
                    w_packed_k = torch.zeros((N, K), device=device, dtype=torch.float32)
                    w_packed_k[:, 0::2] = w_half
                Wq, Wsc = (
                    _quant_fp8_row(w_packed_k)
                    if dt == "f8e4m3"
                    else (_quant_fp8_e5m2_row(w_packed_k) if dt == "f8e5m2" else _quant_i8_row(w_packed_k))
                )
                with torch.no_grad():
                    a_folded = (
                        X_raw_sample.float()[:, 0::2] - X_raw_sample.float()[:, 1::2]
                        if op_s == "-"
                        else X_raw_sample.float()[:, 0::2] + X_raw_sample.float()[:, 1::2]
                    )
                a_sc = _calibrate_static_scale(a_folded, qmax, stage.clip_pct)
                inv_a_sc = 1.0 / max(a_sc, 1e-6)
                scale_box[0] = a_sc
                op_tag = "sub" if op_s == "-" else "add"
                op_name = f"gp_fv_{dt}_kf_{op_tag}_{sid}"
                src = synthesize_fused_view_stage_source(op_name, dt, view_mode="kfold", kfold_op=op_s)
                kern = kcache.get_custom_kernel(f"fv_{dt}_kf_{op_tag}", op_name, src, dt, stage.sched)
                if kern is None:
                    return None

                def _run_fv_kf(
                    xin: torch.Tensor, _k=kern, _wq=Wq, _wsc=Wsc, _inv=inv_a_sc,
                    _sb=scale_box, _N=N, _K=K, _st=out_state,
                ):
                    m = int(xin.shape[0])
                    if _st[0] != m:
                        ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                        dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
                        gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                        _st[:] = [m, ob, dv, gr]
                    ob, dv, gr = _st[1], _st[2], _st[3]
                    sp = torch.cuda.current_stream().cuda_stream
                    rc = _k._fn(
                        xin.data_ptr(), _wq.data_ptr(), _wsc.data_ptr(),
                        float(_inv), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Bean GP fused kfold {dt} launch failed rc={rc}")
                    return ob

                with torch.no_grad():
                    return _run_fv_kf, _run_fv_kf(X_raw_sample).clone(), _bake_bean, []

            # Standard single-pass fused operand view (with optional fused `k_gather` `sIdx_k`!)
            Wq, Wsc = (
                _quant_fp8_row(W)
                if dt == "f8e4m3"
                else (_quant_fp8_e5m2_row(W) if dt == "f8e5m2" else _quant_i8_row(W))
            )
            a_cal_eff = X_raw_sample if idx_k_i32 is None else X_raw_sample.index_select(1, idx_k_i32.long())
            a_sc = _calibrate_static_scale(a_cal_eff, qmax, stage.clip_pct)
            inv_a_sc = 1.0 / max(a_sc, 1e-6)
            scale_box[0] = a_sc
            use_kg = idx_k_i32 is not None
            op_name = f"gp_fv_{dt}_{'kg' if use_kg else 'st'}_{sid}"
            src = synthesize_fused_view_stage_source(op_name, dt, view_mode="static", use_kgather=use_kg)
            kern = kcache.get_custom_kernel(f"fv_{dt}_{'kg' if use_kg else 'st'}", op_name, src, dt, stage.sched)
            if kern is None:
                return None

            if use_kg:
                def _run_fv_kg(
                    xin: torch.Tensor, _k=kern, _idx=idx_k_i32, _wq=Wq, _wsc=Wsc,
                    _inv=inv_a_sc, _sb=scale_box, _N=N, _K=K, _KS=K_in, _st=out_state,
                ):
                    m = int(xin.shape[0])
                    if _st[0] != m:
                        ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                        dmap = {"M": m, "N": _N, "K": _K, "KS": _KS}
                        dv = tuple(dmap[d] for d in _k.dim_names)
                        gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                        _st[:] = [m, ob, dv, gr]
                    ob, dv, gr = _st[1], _st[2], _st[3]
                    sp = torch.cuda.current_stream().cuda_stream
                    rc = _k._fn(
                        xin.data_ptr(), _idx.data_ptr(), _wq.data_ptr(), _wsc.data_ptr(),
                        float(_inv), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Bean GP fused kgather view {dt} launch failed rc={rc}")
                    return ob

                with torch.no_grad():
                    return _run_fv_kg, _run_fv_kg(X_raw_sample).clone(), _bake_bean, []

            def _run_fv_st(
                xin: torch.Tensor, _k=kern, _wq=Wq, _wsc=Wsc,
                _inv=inv_a_sc, _sb=scale_box, _N=N, _K=K, _st=out_state,
            ):
                m = int(xin.shape[0])
                if _st[0] != m:
                    ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                    dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, ob, dv, gr]
                ob, dv, gr = _st[1], _st[2], _st[3]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(
                    xin.data_ptr(), _wq.data_ptr(), _wsc.data_ptr(),
                    float(_inv), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"Bean GP fused view {dt} launch failed rc={rc}")
                return ob

            with torch.no_grad():
                return _run_fv_st, _run_fv_st(X_raw_sample).clone(), _bake_bean, []

        # 3b. Dynamic per-row absmax OR 1-pass static pre-quant path (128-bit cp.async on BOTH A and B!)
        static_a = stage.quant_mode == "static_tensor"
        kern = kcache.get_kernel(dt, stage.sched, static_a=static_a)
        if kern is None:
            return None
        Wq, Wsc = (
            _quant_fp8_row(W)
            if dt == "f8e4m3"
            else (_quant_fp8_e5m2_row(W) if dt == "f8e5m2" else _quant_i8_row(W))
        )
        a_sc = _calibrate_static_scale(X_raw_sample, qmax, stage.clip_pct) if static_a else 1.0
        if static_a:
            scale_box[0] = a_sc
        if dt == "f8e5m2":
            prep_names = []
            if static_a:
                inv_sc = 1.0 / max(a_sc, 1e-6)
                qprep = lambda xin, _i=idx_k_i32, _inv=inv_sc: (
                    ((xin if _i is None else xin.index_select(1, _i.long())).float() * _inv).clamp(-57344.0, 57344.0).to(torch.float8_e5m2).contiguous(),
                    None,
                )
            else:
                qprep = (
                    (lambda xin, _i=idx_k_i32.long(): _quant_fp8_e5m2_row(xin.index_select(1, _i)))
                    if idx_k_i32 is not None
                    else _quant_fp8_e5m2_row
                )
        else:
            qprep, prep_names = _make_quant_prep(
                dt, "static_tensor" if static_a else "dynamic_row", K_in, K, kcache, idx_k_i32, static_scale=a_sc
            )
        qprep = _wrap_qprep(qprep, f"{dt}_st_{a_sc:.6g}" if static_a else f"{dt}_dy")

        if static_a:
            def _run_b_q_st(xin: torch.Tensor, _k=kern, _qp=qprep, _wq=Wq, _wsc=Wsc, _sb=scale_box, _N=N, _K=K, _st=out_state):
                xq, _ = _qp(xin)
                m = int(xq.shape[0])
                if _st[0] != m:
                    ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                    dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, ob, dv, gr]
                ob, dv, gr = _st[1], _st[2], _st[3]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(xq.data_ptr(), _wq.data_ptr(), _wsc.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
                if rc != 0:
                    raise RuntimeError(f"Bean GP {dt} static launch failed rc={rc}")
                return ob

            with torch.no_grad():
                return _run_b_q_st, _run_b_q_st(X_raw_sample).clone(), _bake_bean, prep_names

        def _run_b_q_dy(xin: torch.Tensor, _k=kern, _qp=qprep, _wq=Wq, _wsc=Wsc, _sb=scale_box, _N=N, _K=K, _st=out_state):
            xq, xsc = _qp(xin)
            m = int(xq.shape[0])
            if _st[0] != m:
                ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
                gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                _st[:] = [m, ob, dv, gr]
            ob, dv, gr = _st[1], _st[2], _st[3]
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(xq.data_ptr(), _wq.data_ptr(), xsc.data_ptr(), _wsc.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
            if rc != 0:
                raise RuntimeError(f"Bean GP {dt} launch failed rc={rc}")
            return ob

        with torch.no_grad():
            return _run_b_q_dy, _run_b_q_dy(X_raw_sample).clone(), _bake_bean, prep_names

    # 3c. bf16 or f16 pure Bean kernel (uses fused v0.5.2 `sIdx_k` `k_gather` when `idx_k_i32` is active!)
    tdt = torch.float16 if dt == "f16" else torch.bfloat16
    Wc = W.to(tdt).contiguous()
    if idx_k_i32 is not None:
        sid = stage.sched.short_id()
        op_name = f"gp_kg_{dt}_{sid}"
        src = synthesize_fused_view_stage_source(op_name, dt, view_mode="kgather_flt", use_kgather=True)
        kern = kcache.get_custom_kernel(f"kg_{dt}", op_name, src, dt, stage.sched)
        if kern is not None:
            def _run_b_flt_kg(
                xin: torch.Tensor, _k=kern, _idx=idx_k_i32, _w=Wc,
                _sb=scale_box, _N=N, _K=K, _KS=K_in, _st=out_state,
            ):
                m = int(xin.shape[0])
                if _st[0] != m:
                    ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                    dmap = {"M": m, "N": _N, "K": _K, "KS": _KS}
                    dv = tuple(dmap[d] for d in _k.dim_names)
                    gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                    _st[:] = [m, ob, dv, gr]
                ob, dv, gr = _st[1], _st[2], _st[3]
                sp = torch.cuda.current_stream().cuda_stream
                rc = _k._fn(xin.data_ptr(), _idx.data_ptr(), _w.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
                if rc != 0:
                    raise RuntimeError(f"Bean GP kgather {dt} launch failed rc={rc}")
                return ob

            with torch.no_grad():
                return _run_b_flt_kg, _run_b_flt_kg(X_raw_sample).clone(), _bake_bean, []

    kern = kcache.get_kernel(dt, stage.sched, static_a=False)
    if kern is None:
        return None
    prep_names = []
    if idx_k_i32 is not None:
        gfn, prep_names = _make_bf16_gather_prep(K_in, K, device, kcache, idx_k_i32, idx_blk_i32, out_f16=(dt == "f16"))
    elif dt == "f16":
        gfn = lambda xin: xin.to(torch.float16).contiguous()
    else:
        gfn = lambda xin: xin

    def _run_b_flt(xin: torch.Tensor, _k=kern, _g=gfn, _w=Wc, _sb=scale_box, _N=N, _K=K, _st=out_state):
        xc = _g(xin)
        m = int(xc.shape[0])
        if _st[0] != m:
            ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
            dv = tuple({"M": m, "N": _N, "K": _K}[d] for d in _k.dim_names)
            gr = tuple(int(f(*dv)) for f in _k._grid_fns)
            _st[:] = [m, ob, dv, gr]
        ob, dv, gr = _st[1], _st[2], _st[3]
        sp = torch.cuda.current_stream().cuda_stream
        rc = _k._fn(xc.data_ptr(), _w.data_ptr(), float(_sb[0]), ob.data_ptr(), *dv, *gr, sp)
        if rc != 0:
            raise RuntimeError(f"Bean GP {dt} launch failed rc={rc}")
        return ob

    with torch.no_grad():
        return _run_b_flt, _run_b_flt(X_raw_sample).clone(), _bake_bean, prep_names


def _build_branch_on_residual(
    branch: BeanBranchGene,
    A: torch.Tensor,
    B_target: torch.Tensor,
    col_rms: torch.Tensor,
    kcache: _BeanStageCompilerCache,
    *,
    shared_quant_cache: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[Callable[[torch.Tensor], torch.Tensor], torch.Tensor, torch.Tensor, Optional[Callable[[float], None]], List[str]]]:
    """Materialize one dynamic-M, strictly end-to-end GP branch fitted to `B_target`."""
    from gemm.approx import _fit_asvd, _fit_monarch_2stage

    K = int(A.shape[1])
    N = int(B_target.shape[0])

    k_eff = K
    if branch.k_transform != "identity" and branch.k_frac < 0.99:
        k_eff = max(64, (int(K * branch.k_frac) // 64) * 64)
        k_eff = min(k_eff, K)

    idx_k: Optional[torch.Tensor] = None
    idx_k_i32: Optional[torch.Tensor] = None
    idx_blk_i32: Optional[torch.Tensor] = None
    if k_eff < K:
        if branch.k_transform == "stride":
            stride = max(1, K // k_eff)
            idx_k = torch.arange(0, K, stride, device=A.device)[:k_eff]
        elif branch.k_transform == "block64" and K % 64 == 0 and k_eff % 64 == 0:
            nb, nbe = K // 64, k_eff // 64
            imp = (A.float().norm(dim=0) * B_target.float().norm(dim=0)).view(nb, 64).sum(dim=1)
            blk_idx = imp.argsort(descending=True)[:nbe].sort().values
            idx_blk_i32 = blk_idx.to(torch.int32).contiguous()
            idx_k = (blk_idx.unsqueeze(1) * 64 + torch.arange(64, device=A.device).unsqueeze(0)).reshape(-1)
        else:
            imp = A.float().norm(dim=0) * B_target.float().norm(dim=0)
            idx_k = imp.argsort(descending=True)[:k_eff].sort().values
        idx_k_i32 = idx_k.to(torch.int32).contiguous()
        A_fit = A.index_select(1, idx_k).contiguous()
        B_w = B_target.index_select(1, idx_k).contiguous()
        rms_w = col_rms.index_select(0, idx_k)
    else:
        A_fit, B_w, rms_w = A, B_target, col_rms

    if branch.topology == "contract1":
        st = _make_stage_runner(
            branch.stage1, A, B_w, rms_w, kcache,
            idx_k_i32=idx_k_i32, idx_blk_i32=idx_blk_i32, shared_quant_cache=shared_quant_cache,
        )
        if st is None:
            return None
        fn1, y1, bake1, pnames1 = st
        if idx_k is None:
            B_eff = B_w
        else:
            B_eff = torch.zeros_like(B_target)
            B_eff.index_copy_(1, idx_k, B_w)
        return fn1, y1, B_eff, bake1, pnames1

    if branch.topology == "chain2":
        raw_r = int(round((N * k_eff * branch.rank_frac) / max(1, N + k_eff)))
        r = max(32, (raw_r // 32) * 32)
        if r >= min(N, k_eff) - 32:
            return None
        V, U = _fit_asvd(A_fit, B_w, r)
        st1 = _make_stage_runner(
            branch.stage1, A, V, rms_w, kcache,
            idx_k_i32=idx_k_i32, idx_blk_i32=idx_blk_i32, shared_quant_cache=shared_quant_cache,
        )
        if st1 is None:
            return None
        fn1, H1, _, pnames1 = st1
        rms_h = H1.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
        st2 = _make_stage_runner(branch.stage2, H1, U, rms_h, kcache)
        if st2 is None:
            return None
        fn2, y2, bake2, pnames2 = st2
        with torch.no_grad():
            B_lr = (U.float() @ V.float()).to(B_target.dtype)
            if idx_k is None:
                B_eff = B_lr
            else:
                B_eff = torch.zeros_like(B_target)
                B_eff.index_copy_(1, idx_k, B_lr)
        return (lambda xin, _f1=fn1, _f2=fn2: _f2(_f1(xin))), y2, B_eff, bake2, (pnames1 + pnames2)

    if branch.topology == "monarch2":
        fit = _fit_monarch_2stage(B_w, branch.monarch_g, inner_block=branch.monarch_s)
        if fit is None:
            return None
        W1, W2, g_val, s_val, _ = fit
        P, Q = k_eff // g_val, N // g_val
        W1_b = W1.transpose(1, 2).contiguous()
        W2_b = W2.transpose(1, 2).contiguous().clone()

        prep_names: List[str] = []
        if idx_k_i32 is not None:
            gfn, prep_names = _make_bf16_gather_prep(K, k_eff, A.device, kcache, idx_k_i32, idx_blk_i32, out_f16=False)
        else:
            gfn = lambda xin: xin

        def _run_m(xin: torch.Tensor, _gfn=gfn, _W1=W1_b, _W2=W2_b, _g=g_val, _s=s_val, _P=P, _Q=Q):
            Xw = _gfn(xin)
            m = int(Xw.shape[0])
            X3 = Xw.view(m, _g, _P).transpose(0, 1).contiguous()
            return (
                torch.bmm(torch.bmm(X3, _W1).view(_g, m, _g, _s).permute(2, 1, 0, 3).reshape(_g, m, _g * _s), _W2)
                .transpose(0, 1)
                .reshape(m, _g * _Q)
            )

        def _bake_m(alpha: float, _W2=W2_b) -> None:
            _W2.mul_(alpha)

        with torch.no_grad():
            y = _run_m(A)
            W1_4 = W1.float().view(g_val, g_val, s_val, P)
            W2_4 = W2.float().view(g_val, Q, g_val, s_val)
            B_mon = torch.empty((g_val, Q, g_val, P), device=B_target.device, dtype=torch.float32)
            for go in range(g_val):
                for gi in range(g_val):
                    B_mon[go, :, gi, :] = W2_4[go, :, gi, :] @ W1_4[gi, go, :, :]
            B_mon_2d = B_mon.reshape(N, k_eff).to(B_target.dtype)
            if idx_k is None:
                B_eff = B_mon_2d
            else:
                B_eff = torch.zeros_like(B_target)
                B_eff.index_copy_(1, idx_k, B_mon_2d)
        return _run_m, y, B_eff, _bake_m, prep_names

    return None


def _try_materialize_fused_multibranch(
    genome: BeanProgramGenome,
    A_cal: torch.Tensor,
    B: torch.Tensor,
    kcache: _BeanStageCompilerCache,
    *,
    ref: torch.Tensor,
) -> Optional[Tuple[Callable[[torch.Tensor], torch.Tensor], torch.Tensor, List[str]]]:
    """Fuse a 2-branch bulk (`i8`/`f8e4m3`/`f8e5m2`) + outlier (`bf16`/`f16` rank-`R` `k_gather`)
    genome into ONE single-CTA Bean v0.5.2 mixed-dtype / mixed-K kernel with sequential SMEM aliasing."""
    if len(genome.branches) != 2:
        return None
    b0, b1 = genome.branches[0], genome.branches[1]
    if b0.topology != "contract1" or b1.topology != "contract1":
        return None
    s0, s1 = b0.stage1, b1.stage1
    if not (s0.use_bean and s1.use_bean):
        return None
    if s0.dtype not in ("i8", "f8e4m3", "f8e5m2"):
        return None
    if s0.quant_mode not in ("fused_view", "static_tensor"):
        return None
    if s1.dtype not in ("bf16", "f16"):
        return None

    K = int(A_cal.shape[1])
    N = int(B.shape[0])
    dev = A_cal.device

    # Bulk branch K-subset (full K or Top-K k_gather)
    kb_eff = K
    idx_bulk: Optional[torch.Tensor] = None
    idx_bulk_i32: Optional[torch.Tensor] = None
    if b0.k_transform != "identity" and b0.k_frac < 0.99:
        kb_eff = min(K, max(64, (int(K * b0.k_frac) // 64) * 64))
    if kb_eff < K:
        imp0 = A_cal.float().norm(dim=0) * B.float().norm(dim=0)
        idx_bulk = imp0.argsort(descending=True)[:kb_eff].sort().values
        idx_bulk_i32 = idx_bulk.to(torch.int32).contiguous()
        B_bulk = B.index_select(1, idx_bulk).contiguous()
        A_bulk = A_cal.index_select(1, idx_bulk)
    else:
        B_bulk = B
        A_bulk = A_cal

    qmax = _quant_bounds(s0.dtype)
    Wq, Wsc = (
        _quant_fp8_row(B_bulk)
        if s0.dtype == "f8e4m3"
        else (_quant_fp8_e5m2_row(B_bulk) if s0.dtype == "f8e5m2" else _quant_i8_row(B_bulk))
    )
    a_sc = _calibrate_static_scale(A_bulk, qmax, s0.clip_pct)
    inv_a_sc = 1.0 / max(a_sc, 1e-6)

    # Exact dequantized bulk weight residual for Branch 1 outlier selection!
    with torch.no_grad():
        B_bulk_hat = (Wq.float() * Wsc.unsqueeze(-1)).to(B.dtype)
        if idx_bulk is None:
            B_rem = B - B_bulk_hat
        else:
            B_eff_bulk = torch.zeros_like(B)
            B_eff_bulk.index_copy_(1, idx_bulk, B_bulk_hat)
            B_rem = B - B_eff_bulk

    # Outlier branch rank-R K-columns via k_gather
    r_frac = b1.k_frac if (b1.k_transform != "identity" and b1.k_frac < 0.99) else min(0.25, max(0.05, b1.rank_frac))
    R = min(K, max(32, (int(K * r_frac) // 32) * 32))
    if R >= K:
        R = max(32, (K // 4 // 32) * 32)
    if R < 32 or R >= K:
        return None
    with torch.no_grad():
        imp1 = A_cal.float().norm(dim=0) * B_rem.float().norm(dim=0)
        idx_out = imp1.argsort(descending=True)[:R].sort().values
        idx_out_i32 = idx_out.to(torch.int32).contiguous()
        odt_t = torch.float16 if s1.dtype == "f16" else torch.bfloat16
        B_out = B_rem.index_select(1, idx_out).to(odt_t).contiguous()

    use_bulk_kg = idx_bulk_i32 is not None
    sid = s0.sched.short_id()
    op_name = f"gp_mb_{s0.dtype}_{'kg' if use_bulk_kg else 'fk'}_{s1.dtype}_{sid}"
    src = synthesize_fused_multibranch_source(
        op_name,
        s0.dtype,
        outlier_dtype=s1.dtype,
        bulk_use_kgather=use_bulk_kg,
        outlier_use_kgather=True,
    )
    kern = kcache.get_custom_kernel(f"mb_{s0.dtype}_{use_bulk_kg}_{s1.dtype}", op_name, src, s0.dtype, s0.sched)
    if kern is None:
        return None

    out_scale_box = [1.0]
    out_state: List[Any] = [0, None, None, None]

    if use_bulk_kg:
        def _run_mb(
            xin: torch.Tensor, _k=kern, _ib=idx_bulk_i32, _wq=Wq, _wsc=Wsc,
            _inv=inv_a_sc, _bsc=a_sc, _io=idx_out_i32, _bo=B_out, _os=out_scale_box,
            _N=N, _K=K, _KB=kb_eff, _R=R, _st=out_state,
        ):
            m = int(xin.shape[0])
            if _st[0] != m:
                ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                dmap = {"M": m, "N": _N, "K": _K, "KB": _KB, "R": _R}
                dv = tuple(dmap[d] for d in _k.dim_names)
                gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                _st[:] = [m, ob, dv, gr]
            ob, dv, gr = _st[1], _st[2], _st[3]
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(
                xin.data_ptr(), _ib.data_ptr(), _wq.data_ptr(), _wsc.data_ptr(),
                float(_inv), float(_bsc), _io.data_ptr(), _bo.data_ptr(),
                float(_os[0]), ob.data_ptr(), *dv, *gr, sp,
            )
            if rc != 0:
                raise RuntimeError(f"Bean fused multibranch {op_name} launch failed rc={rc}")
            return ob
    else:
        def _run_mb(
            xin: torch.Tensor, _k=kern, _wq=Wq, _wsc=Wsc,
            _inv=inv_a_sc, _bsc=a_sc, _io=idx_out_i32, _bo=B_out, _os=out_scale_box,
            _N=N, _K=K, _R=R, _st=out_state,
        ):
            m = int(xin.shape[0])
            if _st[0] != m:
                ob = torch.empty((m, _N), device=xin.device, dtype=torch.bfloat16)
                dmap = {"M": m, "N": _N, "K": _K, "R": _R}
                dv = tuple(dmap[d] for d in _k.dim_names)
                gr = tuple(int(f(*dv)) for f in _k._grid_fns)
                _st[:] = [m, ob, dv, gr]
            ob, dv, gr = _st[1], _st[2], _st[3]
            sp = torch.cuda.current_stream().cuda_stream
            rc = _k._fn(
                xin.data_ptr(), _wq.data_ptr(), _wsc.data_ptr(),
                float(_inv), float(_bsc), _io.data_ptr(), _bo.data_ptr(),
                float(_os[0]), ob.data_ptr(), *dv, *gr, sp,
            )
            if rc != 0:
                raise RuntimeError(f"Bean fused multibranch {op_name} launch failed rc={rc}")
            return ob

    with torch.no_grad():
        y0 = _run_mb(A_cal).clone()
        if not torch.isfinite(y0).all():
            return None
        if genome.opt_scale:
            denom = float(y0.float().pow(2).sum().item())
            if denom > 1e-8:
                alpha = float((y0.float() * ref.float()).sum().item() / denom)
                if math.isfinite(alpha) and abs(alpha - 1.0) > 1e-3 and 0.05 <= alpha <= 20.0:
                    out_scale_box[0] = alpha
                    y0 = _run_mb(A_cal).clone()
    return _run_mb, y0, [f"fused_multibranch:{op_name}"]


def materialize_genome_runner(
    genome: BeanProgramGenome,
    A_cal: torch.Tensor,
    B: torch.Tensor,
    kcache: _BeanStageCompilerCache,
    *,
    ref_cal: Optional[torch.Tensor] = None,
    shared_quant_cache: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[Callable[[torch.Tensor], torch.Tensor], torch.Tensor, List[str]]]:
    """Materialize any `BeanProgramGenome` for `(A_cal, B)` into a dynamic-M callable `fn(xin)`.

    Returns `(run_all, y_cal, used_prep_names)` or `None` if infeasible for this shape.
    """
    with torch.no_grad():
        col_rms = A_cal.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
        ref = ref_cal if ref_cal is not None else F.linear(A_cal, B)

    # Fast single-CTA Bean v0.5.2 fusion for 2-branch bulk (i8/f8) + outlier (bf16/f16) genomes!
    fused_mb = _try_materialize_fused_multibranch(genome, A_cal, B, kcache, ref=ref)
    if fused_mb is not None:
        return fused_mb

    B_rem = B
    branch_fns: List[Callable[[torch.Tensor], torch.Tensor]] = []
    bake_hooks: List[Optional[Callable[[float], None]]] = []
    used_preps: List[str] = []
    y_accum: Optional[torch.Tensor] = None

    for br in genome.branches:
        built = _build_branch_on_residual(
            br, A_cal, B_rem, col_rms, kcache, shared_quant_cache=shared_quant_cache
        )
        if built is None:
            return None
        bfn, by, B_eff, bhook, pnames = built
        branch_fns.append(bfn)
        bake_hooks.append(bhook)
        used_preps.extend(pnames)
        with torch.no_grad():
            y_accum = by if y_accum is None else (y_accum + by)
            B_rem = B_rem - B_eff

    if y_accum is None or not torch.isfinite(y_accum).all():
        return None

    if len(branch_fns) == 1:
        run_all = branch_fns[0]
    else:
        def _run_multi(xin: torch.Tensor, _fns=branch_fns):
            acc = _fns[0](xin)
            for f in _fns[1:]:
                acc = acc + f(xin)
            return acc
        run_all = _run_multi

    if genome.opt_scale:
        with torch.no_grad():
            denom = float(y_accum.float().pow(2).sum().item())
            if denom > 1e-8:
                alpha = float((y_accum.float() * ref.float()).sum().item() / denom)
                if math.isfinite(alpha) and abs(alpha - 1.0) > 1e-3 and 0.05 <= alpha <= 20.0:
                    if all(h is not None for h in bake_hooks):
                        for h in bake_hooks:
                            h(alpha)  # type: ignore[misc]
                    else:
                        prev_run = run_all
                        run_all = lambda xin, _r=prev_run, _a=alpha: _r(xin).mul(_a)

    with torch.no_grad():
        y_actual = run_all(A_cal)
    return run_all, y_actual, used_preps


@dataclass
class GPBeanIndividual:
    name: str
    latency_ms: float
    speedup_vs_bf16: float
    rel_l2_error: float
    cosine_sim: float
    effective_tflops: float
    genome: Dict[str, Any]
    bean_sources: Dict[str, str]
    latency_us: float = 0.0
    timing_mode: str = "cuda_graph"


@dataclass
class GPBeanResult:
    shape: Tuple[int, int, int]
    baseline_ms: float
    evaluated: int
    wall_s: float
    pareto_front: List[GPBeanIndividual]
    best_within_budget: GPBeanIndividual
    export_dir: str
    baseline_us: float = 0.0
    torch_compile_us: Optional[float] = None


def evolve_bean_gp_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    budget: int = 120,
    max_branches: int = 2,
    max_rel_l2: float = 0.15,
    allow_sparsity: bool = True,
    allow_w4lut: bool = True,
    allow_emulated_fp8: bool = False,
    export_v3_capsules: bool = True,
    verify_v3_lean: bool = True,
    use_cuda_graph: bool = True,
    benchmark_torch_compile: bool = False,
    max_compiles: int = 44,
    seed: int = 20261223,
    warmup: int = 10,
    iters: int = 35,
    export_dir: Optional[Path] = None,
    kcache: Optional[_BeanStageCompilerCache] = None,
) -> GPBeanResult:
    """True Bitter-Lesson Genetic Programming over synthesized `.bean` v0.5.2 programs + full CUDA schedules.

    Starts from 100% uniform random `.bean` program trees with open TC-MMA schedule mutation
    (`pipe_stages in {2,3,4}`, `atomic`/`workspace` Split-K), fused Global->SMEM operand views
    (`f8e4m3`/`f8e5m2`/`i8`, `clamp`, `block_scale`, linear K-folds, `k_gather`), pure-Bean
    `contract_sp24` across all 5 dtypes (`bf16`/`f16`/`i8`/`f8e4m3`/`f8e5m2`), single-CTA fused
    multi-branch bulk+outlier contractions, CUDA-Graph end-to-end microsecond scoring, and `.cbean`
    Lean 4 capsule export.
    """
    from cubean.bean_engine import compile_bean_cuda, encode_to_gbean_v2, load_bean_program
    from cubeans.runtime.dispatch import get_hardware_summary
    from gemm.approx import _bench_ms, _error_metrics

    t0 = time.perf_counter()
    rng = random.Random(seed)
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[0])
    flops = 2.0 * M * N * K

    for _ in range(25):
        F.linear(A, B)
    torch.cuda.synchronize()
    with torch.no_grad():
        ref = F.linear(A, B)

    def _measure_us(fn: Callable[[], Any]) -> float:
        if use_cuda_graph:
            return bench_cuda_graph_us(fn, warmup=warmup, iters=iters)
        return _bench_ms(fn, warmup=warmup, iters=iters) * 1000.0

    t_ref_us = _measure_us(lambda: F.linear(A, B))
    t_ref = t_ref_us / 1000.0

    t_compile_us: Optional[float] = None
    if benchmark_torch_compile and hasattr(torch, "compile"):
        try:
            _comp_lin = torch.compile(lambda x, w: F.linear(x, w), mode="default")
            t_compile_us = _measure_us(lambda: _comp_lin(A, B))
        except Exception:
            t_compile_us = None

    has_native_fp8 = allow_emulated_fp8 or (torch.cuda.get_device_capability(A.device) >= (8, 9))
    dtypes = (
        (["bf16", "f16", "f8e4m3", "f8e5m2", "i8"] if has_native_fp8 else ["bf16", "f16", "i8"])
        + ((["w4lut_f8", "w4lut_i8"] if has_native_fp8 else ["w4lut_i8"]) if allow_w4lut else [])
        + ((["sp24_bf16", "sp24_f16", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2"] if has_native_fp8 else ["sp24_bf16", "sp24_f16", "sp24_i8"]) if allow_sparsity else [])
    )
    topologies = ["contract1", "chain2", "monarch2"]
    k_transforms = ["identity", "importance", "block64", "stride"]
    quant_modes = ["fused_view", "fused_block_scale", "fused_kfold", "dynamic_row", "static_tensor"]
    clip_pcts = [0.999, 0.9999, 1.0]
    block_ks = [32, 64]
    mon_gs = [2, 4, 8]
    mon_ss = [16, 24, 32, 48, 64, 96]

    kcache = kcache if kcache is not None else _BeanStageCompilerCache(max_compiles=max_compiles)

    def _valid_use_bean(dt: str, want_bean: bool) -> bool:
        if dt in ("i8", "w4lut_i8", "f8e5m2", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2"):
            return True
        return want_bean

    def _base_mm_dt(dt: str) -> str:
        if dt == "w4lut_f8":
            return "f8e4m3"
        if dt == "w4lut_i8":
            return "i8"
        return dt

    min_tile_init = 64 if (M >= 256 and N >= 256) else 32

    def _pick_sched(dt: str, static_a: bool) -> BeanScheduleGene:
        bdt = _base_mm_dt(dt)
        known = kcache.known_scheds(bdt, static_a)
        if not kcache.has_compile_budget() and known:
            return BeanScheduleGene(**asdict(rng.choice(known)))
        if known and rng.random() < 0.45:
            return BeanScheduleGene(**asdict(rng.choice(known)))
        return BeanScheduleGene.random(rng, bdt, min_tile=min_tile_init)

    def _rand_stage() -> BeanStageGene:
        dt = rng.choice(dtypes)
        use_b = _valid_use_bean(dt, rng.random() < 0.75)
        is_q = dt in ("f8e4m3", "f8e5m2", "i8", "w4lut_f8", "w4lut_i8", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2")
        if is_q:
            if use_b and dt in ("f8e4m3", "f8e5m2", "i8"):
                # Explore both zero-prep fused views AND 128-bit cp.async static/dynamic quant freely
                qm = rng.choice(["static_tensor", "dynamic_row", "fused_view", "fused_block_scale", "fused_kfold"])
            else:
                qm = rng.choice(["static_tensor", "dynamic_row"])
        else:
            qm = "dynamic_row"
        cp = rng.choice(clip_pcts) if qm != "dynamic_row" else 1.0
        bk = rng.choice(block_ks) if qm == "fused_block_scale" else 64
        kop = rng.choice(["+", "-"]) if qm == "fused_kfold" else "+"
        sched = _pick_sched(dt, qm != "dynamic_row") if use_b else BeanScheduleGene()
        return BeanStageGene(dtype=dt, use_bean=use_b, quant_mode=qm, clip_pct=cp, block_k=bk, kfold_op=kop, sched=sched)

    def _rand_branch() -> BeanBranchGene:
        kf = 1.0 if rng.random() < 0.55 else round(math.exp(rng.uniform(math.log(0.05), math.log(0.95))), 3)
        rf = round(math.exp(rng.uniform(math.log(0.04), math.log(0.75))), 3)
        return BeanBranchGene(
            topology=rng.choice(["contract1", "contract1", "chain2", "monarch2"]),
            k_transform=rng.choice(k_transforms),
            k_frac=kf,
            rank_frac=rf,
            monarch_g=rng.choice(mon_gs),
            monarch_s=rng.choice(mon_ss),
            stage1=_rand_stage(),
            stage2=_rand_stage(),
        )

    def _rand_genome() -> BeanProgramGenome:
        nb = rng.randint(1, max_branches)
        return BeanProgramGenome(branches=[_rand_branch() for _ in range(nb)], opt_scale=rng.choice([False, True]))

    def _clone_stage(s: BeanStageGene) -> BeanStageGene:
        return BeanStageGene(
            dtype=s.dtype, use_bean=s.use_bean, quant_mode=s.quant_mode,
            clip_pct=s.clip_pct, block_k=s.block_k, kfold_op=s.kfold_op,
            sched=BeanScheduleGene(**asdict(s.sched)),
        )

    def _clone_branch(b: BeanBranchGene) -> BeanBranchGene:
        return BeanBranchGene(
            topology=b.topology, k_transform=b.k_transform, k_frac=b.k_frac,
            rank_frac=b.rank_frac, monarch_g=b.monarch_g, monarch_s=b.monarch_s,
            stage1=_clone_stage(b.stage1), stage2=_clone_stage(b.stage2),
        )

    def _mutate_stage(s: BeanStageGene) -> BeanStageGene:
        ns = _clone_stage(s)
        choice = rng.randrange(5)
        if choice == 0:
            ns.dtype = rng.choice(dtypes)
            ns.use_bean = _valid_use_bean(ns.dtype, ns.use_bean)
            if ns.use_bean:
                ns.sched = _pick_sched(ns.dtype, ns.quant_mode != "dynamic_row")
        elif choice == 1:
            ns.use_bean = _valid_use_bean(ns.dtype, not ns.use_bean)
        elif choice == 2:
            if ns.dtype in ("f8e4m3", "f8e5m2", "i8"):
                ns.quant_mode = rng.choice(quant_modes if ns.use_bean else ["static_tensor", "dynamic_row"])
                ns.clip_pct = rng.choice(clip_pcts) if ns.quant_mode != "dynamic_row" else 1.0
                ns.block_k = rng.choice(block_ks) if ns.quant_mode == "fused_block_scale" else 64
                ns.kfold_op = rng.choice(["+", "-"]) if ns.quant_mode == "fused_kfold" else "+"
            elif ns.dtype in ("sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2"):
                ns.quant_mode = "static_tensor" if ns.quant_mode == "dynamic_row" else "dynamic_row"
                ns.clip_pct = rng.choice(clip_pcts) if ns.quant_mode == "static_tensor" else 1.0
        elif choice == 3:
            if ns.quant_mode != "dynamic_row":
                ns.clip_pct = rng.choice(clip_pcts)
            elif ns.use_bean:
                if kcache.has_compile_budget():
                    ns.sched = ns.sched.mutate(rng, ns.dtype)
                else:
                    ns.sched = _pick_sched(ns.dtype, ns.quant_mode != "dynamic_row")
        else:
            if ns.use_bean:
                if kcache.has_compile_budget():
                    ns.sched = ns.sched.mutate(rng, ns.dtype)
                else:
                    ns.sched = _pick_sched(ns.dtype, ns.quant_mode != "dynamic_row")
        return ns

    def _mutate_branch(b: BeanBranchGene) -> BeanBranchGene:
        nb = _clone_branch(b)
        for _ in range(rng.randint(1, 2)):
            which = rng.randrange(7)
            if which == 0:
                nb.topology = rng.choice(topologies)
            elif which == 1:
                nb.k_transform = rng.choice(k_transforms)
            elif which == 2:
                if rng.random() < 0.15:
                    nb.k_frac = 1.0
                else:
                    nb.k_frac = round(max(0.04, min(1.0, nb.k_frac * math.exp(rng.gauss(0.0, 0.30)))), 3)
            elif which == 3:
                nb.rank_frac = round(max(0.03, min(0.80, nb.rank_frac * math.exp(rng.gauss(0.0, 0.30)))), 3)
            elif which == 4:
                nb.monarch_g = rng.choice(mon_gs)
                nb.monarch_s = rng.choice(mon_ss)
            elif which == 5:
                nb.stage1 = _mutate_stage(nb.stage1)
            else:
                nb.stage2 = _mutate_stage(nb.stage2)
        return nb

    def _mutate_genome(g: BeanProgramGenome) -> BeanProgramGenome:
        brs = [_clone_branch(b) for b in g.branches]
        op = rng.random()
        if op < 0.18 and len(brs) < max_branches:
            brs.append(_rand_branch())
        elif op < 0.30 and len(brs) > 1:
            brs.pop(rng.randrange(len(brs)))
        else:
            bi = rng.randrange(len(brs))
            brs[bi] = _mutate_branch(brs[bi])
        opt_s = (not g.opt_scale) if rng.random() < 0.15 else g.opt_scale
        return BeanProgramGenome(branches=brs, opt_scale=opt_s)

    def _crossover(g1: BeanProgramGenome, g2: BeanProgramGenome) -> BeanProgramGenome:
        if rng.random() < 0.5 and max_branches >= 2:
            b0 = _clone_branch(g1.branches[0])
            b1 = _clone_branch(g2.branches[-1])
            return BeanProgramGenome(branches=[b0, b1], opt_scale=rng.choice([g1.opt_scale, g2.opt_scale]))
        b1 = _clone_branch(g1.branches[0])
        b2 = _clone_branch(g2.branches[0])
        child = BeanBranchGene(
            topology=rng.choice([b1.topology, b2.topology]),
            k_transform=rng.choice([b1.k_transform, b2.k_transform]),
            k_frac=rng.choice([b1.k_frac, b2.k_frac]),
            rank_frac=rng.choice([b1.rank_frac, b2.rank_frac]),
            monarch_g=rng.choice([b1.monarch_g, b2.monarch_g]),
            monarch_s=rng.choice([b1.monarch_s, b2.monarch_s]),
            stage1=_clone_stage(b1.stage1 if rng.random() < 0.5 else b2.stage1),
            stage2=_clone_stage(b1.stage2 if rng.random() < 0.5 else b2.stage2),
        )
        return BeanProgramGenome(branches=[child], opt_scale=rng.choice([g1.opt_scale, g2.opt_scale]))

    err_edges = (0.005, 0.015, 0.03, 0.05, 0.08, 0.12, 0.17, 0.23, 0.30, 0.40, 0.52, 0.68, 0.85)

    def _niche(err: float) -> int:
        for i, th in enumerate(err_edges):
            if err <= th:
                return i
        return len(err_edges)

    archive: Dict[int, Tuple[GPBeanIndividual, BeanProgramGenome]] = {}
    all_inds: List[GPBeanIndividual] = [
        GPBeanIndividual(
            name="cublas_bf16_exact",
            latency_ms=round(t_ref, 4),
            latency_us=round(t_ref_us, 2),
            timing_mode="cuda_graph" if use_cuda_graph else "cuda_event",
            speedup_vs_bf16=1.0,
            rel_l2_error=0.0,
            cosine_sim=1.0,
            effective_tflops=round(flops / (t_ref * 1e9), 1),
            genome={"reference": "cublas_bf16"},
            bean_sources={},
        )
    ]

    seen = set()
    n_init = min(max(16, budget // 3), max(6, budget // 2))
    evals = 0
    attempts = 0

    while evals < budget and attempts < budget * 6:
        attempts += 1
        if evals < n_init or not archive:
            genome = _rand_genome()
        else:
            elites = [v[1] for v in archive.values()]
            r = rng.random()
            if len(elites) >= 2 and r < 0.45:
                p1, p2 = rng.sample(elites, 2)
                genome = _mutate_genome(_crossover(p1, p2))
            elif r < 0.85:
                genome = _mutate_genome(rng.choice(elites))
            else:
                genome = _rand_genome()

        sig = genome.signature()
        if sig in seen:
            continue
        seen.add(sig)

        try:
            mat = materialize_genome_runner(genome, A, B, kcache, ref_cal=ref)
        except Exception:
            continue
        if mat is None:
            continue
        run_all, y_actual, used_preps = mat

        rl2, cos = _error_metrics(y_actual, ref)
        if not math.isfinite(rl2):
            continue

        t_us = _measure_us(lambda _r=run_all, _A=A: _r(_A))
        t_ms = t_us / 1000.0
        evals += 1

        b_srcs: Dict[str, str] = {}
        for br in genome.branches:
            for st in (br.stage1, br.stage2):
                if st.use_bean:
                    sa = (st.quant_mode != "dynamic_row") and (
                        st.dtype in ("f8e4m3", "f8e5m2", "i8", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2")
                    )
                    s_item = kcache.get_source(st.dtype, st.sched, static_a=sa)
                    if s_item is not None:
                        b_srcs[s_item[0]] = s_item[1]
        for pname in used_preps:
            psrc = kcache.get_prep_source(pname)
            if psrc:
                b_srcs[pname] = psrc

        ind = GPBeanIndividual(
            name=genome.short_name(),
            latency_ms=round(t_ms, 4),
            latency_us=round(t_us, 2),
            timing_mode="cuda_graph" if use_cuda_graph else "cuda_event",
            speedup_vs_bf16=round(t_ref_us / max(t_us, 1e-3), 3),
            rel_l2_error=round(rl2, 5),
            cosine_sim=round(cos, 5),
            effective_tflops=round(flops / (t_ms * 1e9), 1),
            genome=asdict(genome),
            bean_sources=b_srcs,
        )
        all_inds.append(ind)
        nk = _niche(rl2)
        if nk not in archive or t_us < archive[nk][0].latency_us:
            archive[nk] = (ind, genome)

    # Extract strict 2D Pareto frontier
    ordered = sorted(all_inds, key=lambda c: (c.latency_us, c.rel_l2_error))
    front: List[GPBeanIndividual] = []
    best_err = float("inf")
    for c in ordered:
        if c.rel_l2_error < best_err - 1e-9:
            front.append(c)
            best_err = c.rel_l2_error

    eligible = [c for c in front if c.rel_l2_error <= max_rel_l2]
    best = min(eligible, key=lambda c: c.latency_us) if eligible else front[-1]

    # Export Pareto front synthesized `.bean` + `.gbean` v2 + Lean-verified `.cbean` Operator Capsules!
    hw = get_hardware_summary()
    out_dir = Path(export_dir) if export_dir is not None else (PORTFOLIOS_DIR / f"gp_bean_{hw.arch}")
    out_dir.mkdir(parents=True, exist_ok=True)
    exported_gbeans: Dict[str, str] = {}
    exported_cbeans: Dict[str, Dict[str, Any]] = {}
    for ind in front:
        for kname, bsrc in ind.bean_sources.items():
            if kname in exported_gbeans:
                continue
            bp = out_dir / f"{kname}.bean"
            bp.write_text(bsrc, encoding="utf-8")
            try:
                prog, _, _ = load_bean_program(bp)
                cv = compile_bean_cuda(prog, dtype=None, optimize=True, verify_strict=False)
                gp = out_dir / f"{kname}.gbean"
                gp.write_text(encode_to_gbean_v2(cv.orig_prog, schedules={"cuda": cv.q_vec}), encoding="utf-8")
                exported_gbeans[kname] = str(gp)
            except Exception:
                pass

    if export_v3_capsules:
        try:
            from gemm.capsule_v3 import build_gemm_cbean, export_and_verify_cbean

            # Export the best-within-budget champion + top distinct Pareto winners as `.cbean` capsules
            cbean_targets = [best] + [c for c in front if c is not best and "branches" in c.genome][:3]
            for ci, c_ind in enumerate(cbean_targets):
                if "branches" not in c_ind.genome:
                    continue
                g_obj = BeanProgramGenome.from_dict(c_ind.genome)
                cname = f"gemm_cbean_{M}x{N}x{K}_c{ci}"
                cap = build_gemm_cbean(g_obj, (M, N, K), name=cname, kcache=kcache)
                ke_val = int(cap.metadata.get("k_eff", K))
                summ = export_and_verify_cbean(
                    cap, out_dir / f"{cname}.cbean", shape=(M, N, K), k_eff=ke_val, verify_lean=verify_v3_lean
                )
                exported_cbeans[cname] = asdict(summ)
        except Exception:
            pass

    (out_dir / "pareto_report.json").write_text(
        json.dumps(
            {
                "shape": [M, N, K],
                "arch": hw.arch,
                "evaluated": evals,
                "wall_s": round(time.perf_counter() - t0, 2),
                "baseline_ms": round(t_ref, 4),
                "baseline_us": round(t_ref_us, 2),
                "torch_compile_us": round(t_compile_us, 2) if t_compile_us is not None else None,
                "timing_mode": "cuda_graph" if use_cuda_graph else "cuda_event",
                "max_rel_l2": max_rel_l2,
                "end_to_end_from_raw_bf16": True,
                "best_within_budget": {k: v for k, v in asdict(best).items() if k != "bean_sources"},
                "pareto_front": [{k: v for k, v in asdict(c).items() if k != "bean_sources"} for c in front],
                "exported_gbeans": exported_gbeans,
                "exported_cbeans": exported_cbeans,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return GPBeanResult(
        shape=(M, N, K),
        baseline_ms=t_ref,
        baseline_us=t_ref_us,
        torch_compile_us=t_compile_us,
        evaluated=evals,
        wall_s=round(time.perf_counter() - t0, 2),
        pareto_front=front,
        best_within_budget=best,
        export_dir=str(out_dir),
    )
