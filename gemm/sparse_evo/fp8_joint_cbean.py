"""Joint Trainable FP8 -> FP8 GEMM `.cbean` Evolver (`gemm/sparse_evo/fp8_joint_cbean.py`).

Powered directly by PyPI `bean-lang>=0.5.2` (`.gbean v2` inside `cbean 1` capsules).
ZERO handwritten CUDA, ZERO cuBLAS/cuBLASLt inside candidate execution.

External Contract (Native FP8 E4M3 -> FP8 E4M3 across all 3 training legs):
  - Fwd: `(X: f8e4m3[M, K],   W: f8e4m3[N, K])   -> Y: f8e4m3[M, N]`   (scaled by `1/sqrt(K)`)
  - dX:  `(dY: f8e4m3[M, N],  Wt: f8e4m3[K, N])  -> dX: f8e4m3[M, K]`  (scaled by `1/sqrt(N)`)
  - dW:  `(dYt: f8e4m3[N, M], Xt: f8e4m3[K, M])  -> dW: f8e4m3[N, K]`  (scaled by `1/sqrt(M)`)

Baseline: Native cuBLAS FP8 -> FP8 via `torch._scaled_mm(..., out_dtype=torch.float8_e4m3fn)`.

SEARCH-SPACE TRANSPARENCY (recorded in every JSON portfolio under `search_space_transparency`):
  FREE-REIN AXES (unrestricted inside each leg & kernel):
    - Full 122-op `.gbean v2` byte-genome mutation + float/int constant pools + unclamped `@cuda` schedules
    - Asymmetric `Fwd != dX != dW` across all 5 dtypes (`f8e4m3`, `i8`, `f8e5m2`, `bf16`, `f16`)
    - Sparsity mechanisms (`dense`, `sp24` 2:4, `energy` top-K, `slice`, `fold_k`, `mixed_mc`) with `k_frac in [0.125..1.0]`
    - Dynamic scaling modes (`none`, `tensor`, `row`) per leg, `reuse_cross_leg`, `bwd_stream_overlap`, output scales
  FIXED / BOUNDED BY HARNESS OR UPSTREAM (NOT free-rein):
    - Capsule DAG topology is chosen from fixed Python stage families (not arbitrary DAG graph synthesis)
    - External FP8 I/O uses per-tensor `1/sqrt(K_leg)` base scaling + `[-448, 448]` clamp; leg scales in `[0.1, 10.0]`
    - Static GPU-hang guard (`_validate_gbean_safety`) rejects `par_depth > out_rank`, `while_tile`, `for`-over-`contract`, `M*N`-grid untiled launches
    - Upstream `bean-lang 0.5.2` scalar load fallback on single-kernel `sub_k` (`0.21x`) & `k_gather` launch err 1; Ada `sm_89` has no FP4 TCs
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    GBeanV2Pair,
    _TORCH_DTYPE,
    _compile_single_gbean,
    _encode_gbean_v2,
    _get_samp_idx,
    _get_signs,
    _gpu_tensor_scale,
    mutate_gbean_v2,
    _mutate_pair_schedule_only,
    _pair_features,
    _pair_mechanism,
)
from gemm.sparse_evo.joint_cbean import (
    DEFAULT_JOINT_SHAPES,
    JointCBeanRecord,
    compute_joint_pareto,
)
from gemm.sparse_evo.stage1_pareto import (
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
    make_realistic_training_pair,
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
from bean_gbean import GBeanFile
from bean_mega_ir import MegaBuffer
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


# ============================================================================
# 1. Pure-Bean Direct FP8 -> (Nz, Meta) 2:4 Compressor Cache
# ============================================================================

_FP8_SP24_LOCK = threading.Lock()
_FP8_SP24_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _get_fp8_sp24_pack_kernels(compute_dtype: str) -> Tuple[Any, Any]:
    """Cached 2-stage compact 100% pure-Bean 2:4 compressor taking native `f8e4m3[M, K]` input."""
    with _FP8_SP24_LOCK:
        got = _FP8_SP24_CACHE.get(compute_dtype)
    if got is not None:
        return got

    if compute_dtype == "f8e4m3":
        # Direct FP8 -> FP8 2:4 compression (no re-quantization scale needed!)
        sig_s = ""
        inv_l = "    let _d = 0"
        q_lo = "f8e4m3(vlo)"
        q_hi = "f8e4m3(vhi)"
    elif compute_dtype == "i8":
        sig_s = ", Scale: f32[1]"
        inv_l = "    let inv_sc = 1.0 / Scale[0]"
        q_lo = "i8(clamp(vlo * inv_sc, -127.0, 127.0))"
        q_hi = "i8(clamp(vhi * inv_sc, -127.0, 127.0))"
    else:
        sig_s = ""
        inv_l = "    let _d = 0"
        q_lo = "bf16(vlo)"
        q_hi = "bf16(vhi)"

    src_a = f"""bean fp8_pk24a_{compute_dtype}(X: f8e4m3[M, K]{sig_s}) -> (Nz: {compute_dtype}[M, KH], Nib: u8[M, KG]) {{
  par m in 0..M {{
{inv_l}
    par g in 0..KG {{
      let x0 = f32(X[m, clamp_idx(g * 4, K)])
      let x1 = f32(X[m, clamp_idx(g * 4 + 1, K)])
      let x2 = f32(X[m, clamp_idx(g * 4 + 2, K)])
      let x3 = f32(X[m, clamp_idx(g * 4 + 3, K)])
      let a0 = abs(x0)
      let a1 = abs(x1)
      let a2 = abs(x2)
      let a3 = abs(x3)
      let p0a = mask(a1 > a0, 1, 0)
      let b0a = max(a0, a1)
      let p0b = mask(a2 > b0a, 2, p0a)
      let b0b = max(b0a, a2)
      let p0 = mask(a3 > b0b, 3, p0b)
      let u0 = mask(p0 == 0, -1.0, a0)
      let u1 = mask(p0 == 1, -1.0, a1)
      let u2 = mask(p0 == 2, -1.0, a2)
      let u3 = mask(p0 == 3, -1.0, a3)
      let p1a = mask(u1 > u0, 1, 0)
      let c0a = max(u0, u1)
      let p1b = mask(u2 > c0a, 2, p1a)
      let c0b = max(c0a, u2)
      let p1 = mask(u3 > c0b, 3, p1b)
      let lo = min(p0, p1)
      let hi = max(p0, p1)
      let vlo = mask(lo == 0, x0, mask(lo == 1, x1, x2))
      let vhi = mask(hi == 1, x1, mask(hi == 2, x2, x3))
      Nz[m, clamp_idx(g * 2, KH)] := {q_lo}
      Nz[m, clamp_idx(g * 2 + 1, KH)] := {q_hi}
      Nib[m, g] := u8(lo + hi * 4)
    }}
  }}
}}"""
    src_b = """bean fp8_pk24b_meta(Nib: u8[M, KG]) -> (Meta: u32[M, KM]) {
  par m in 0..M {
    par g in 0..KM {
      let n0 = u32(Nib[m, clamp_idx(g * 8, KG)])
      let n1 = shl(u32(Nib[m, clamp_idx(g * 8 + 1, KG)]), u32(4))
      let n2 = shl(u32(Nib[m, clamp_idx(g * 8 + 2, KG)]), u32(8))
      let n3 = shl(u32(Nib[m, clamp_idx(g * 8 + 3, KG)]), u32(12))
      let n4 = shl(u32(Nib[m, clamp_idx(g * 8 + 4, KG)]), u32(16))
      let n5 = shl(u32(Nib[m, clamp_idx(g * 8 + 5, KG)]), u32(20))
      let n6 = shl(u32(Nib[m, clamp_idx(g * 8 + 6, KG)]), u32(24))
      let n7 = shl(u32(Nib[m, clamp_idx(g * 8 + 7, KG)]), u32(28))
      Meta[m, g] := bit_or(bit_or(bit_or(n0, n1), bit_or(n2, n3)), bit_or(bit_or(n4, n5), bit_or(n6, n7)))
    }
  }
}"""
    ka = _compile_single_gbean(_encode_gbean_v2(src_a, prefer_fast_tc=False))
    kb = _compile_single_gbean(_encode_gbean_v2(src_b, prefer_fast_tc=False))
    with _FP8_SP24_LOCK:
        _FP8_SP24_CACHE[compute_dtype] = (ka, kb)
    return ka, kb


def _seed_tc_schedule(gf: GBeanFile, tm: int, tn: int, tk: int, wm: int, wn: int, st: int) -> GBeanFile:
    try:
        tp = typecheck_program(gf.program)
        sc = derive_schedule_schema(tp, "cuda")
        sd = dict(sc.unpack(list(sc.default_vector())))
        for k in sc.knobs:
            if k.field == "tile_m" and tm in k.values:
                sd[k.key] = tm
            elif k.field == "tile_n" and tn in k.values:
                sd[k.key] = tn
            elif k.field == "tile_k" and tk in k.values:
                sd[k.key] = tk
            elif k.field == "warps_m" and wm in k.values:
                sd[k.key] = wm
            elif k.field == "warps_n" and wn in k.values:
                sd[k.key] = wn
            elif k.field == "pipe_stages" and st in k.values:
                sd[k.key] = st
            elif k.field == "cta_order" and "swizzle8" in k.values:
                sd[k.key] = "swizzle8"
        return replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
    except Exception:
        return gf


# ============================================================================
# 2. Native FP8 -> FP8 `.gbean v2` Pair Builder & Executor
# ============================================================================

def make_fp8_gbean_v2_pair(
    dtype: str = "f8e4m3",
    k_frac: float = 1.0,
    scale_mode: Optional[str] = None,
    fold_k: int = 1,
    k_selector: str = "slice",
    k_block: int = 16,
    sample_rows: int = 16,
    full_isa: bool = True,
) -> GBeanV2Pair:
    """Build a native `(f8e4m3[M, K], f8e4m3[N, K]) -> f8e4m3[M, N]` `.gbean v2` pair."""
    if k_selector not in ("sp24", "mixed_mc"):
        if fold_k > 1:
            k_frac = 1.0 / float(fold_k)
            k_selector = "slice"
        if k_frac >= 0.999:
            k_selector = "slice"

    # Let evolution freely choose none / per-tensor / per-row dynamic scaling for ALL 8-bit dtypes (including f8e4m3!)
    if dtype in ("i8", "f8e5m2"):
        eff_scale = scale_mode if scale_mode in ("row", "tensor") else "tensor"
    elif dtype == "f8e4m3":
        if fold_k > 1:
            eff_scale = scale_mode if scale_mode in ("row", "tensor") else "tensor"
        else:
            eff_scale = scale_mode if scale_mode in ("none", "tensor", "row") else "none"
    else:
        eff_scale = "none"

    # A. Native 2:4 Structured-Sparse `contract_sp24` (mma.sp.sync)
    if k_selector == "sp24":
        sp_dt = dtype if dtype in ("f8e4m3", "i8", "bf16") else "f8e4m3"
        sp_sm = "tensor" if sp_dt == "i8" else "none"
        cast_c = "f32(" if sp_dt == "i8" else "("
        if sp_dt == "f8e4m3":
            # ZERO B-pack kernel! Direct f8e4m3 -> (Nz, Meta) + contract_sp24 -> f8e4m3!
            src_mm = """bean fp8_sp24_f8(A_nz: f8e4m3[M, KH], A_meta: u32[M, KM], B: f8e4m3[N, K], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := f8e4m3(clamp(contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) * out_scale, -448.0, 448.0))
    }
  }
}"""
            pk_gf = None
        elif sp_dt == "i8":
            src_pk = """bean fp8_pk1_i8(X: f8e4m3[M, K], Scale: f32[1]) -> (Q: i8[M, K]) {
  par m in 0..M {
    let inv_sc = 1.0 / Scale[0]
    par k in 0..K {
      Q[m, k] := i8(clamp(f32(X[m, k]) * inv_sc, -127.0, 127.0))
    }
  }
}"""
            src_mm = """bean fp8_sp24_i8(A_nz: i8[M, KH], A_meta: u32[M, KM], B: i8[N, K], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := f8e4m3(clamp(f32(contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale, -448.0, 448.0))
    }
  }
}"""
            pk_gf = _encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa)
        else:
            src_pk = """bean fp8_pk_bf16(X: f8e4m3[M, K]) -> (Q: bf16[M, K]) {
  par m in 0..M {
    par k in 0..K {
      Q[m, k] := bf16(f32(X[m, k]))
    }
  }
}"""
            src_mm = """bean fp8_sp24_bf16(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := f8e4m3(clamp(contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) * out_scale, -448.0, 448.0))
    }
  }
}"""
            pk_gf = _encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa)
        mm_gf = _encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa)
        want_tk = 64 if sp_dt in ("f8e4m3", "i8") else 32
        mm_gf = _seed_tc_schedule(mm_gf, 128, 128, want_tk, 4, 2, 3)
        return GBeanV2Pair(
            dtype=sp_dt, k_frac=0.5, scale_mode=sp_sm, fold_k=1,
            pack_gbean=pk_gf, mm_gbean=mm_gf, k_selector="sp24",
        )

    # B. Mixed-Dtype Multi-Contract (`f8e4m3`/`i8` main + `bf16` residual in ONE kernel -> f8e4m3)
    if k_selector == "mixed_mc":
        mc_dt = dtype if dtype in ("i8", "f8e4m3") else "i8"
        if mc_dt == "i8":
            src_pk = """bean fp8_pk1_i8(X: f8e4m3[M, K], Scale: f32[1]) -> (Q: i8[M, K]) {
  par m in 0..M {
    let inv_sc = 1.0 / Scale[0]
    par k in 0..K {
      Q[m, k] := i8(clamp(f32(X[m, k]) * inv_sc, -127.0, 127.0))
    }
  }
}"""
            src_mm = """bean fp8_mc_i8(A8: i8[M, KM], B8: i8[N, KM], Ah: bf16[M, R], Bh: bf16[N, R], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let c_main = f32(contract(A8[m, :], B8[n, :]^T)) * SA[0] * SB[0]
      let c_hi = contract(Ah[m, :], Bh[n, :]^T)
      C[m, n] := f8e4m3(clamp((c_main + c_hi) * out_scale, -448.0, 448.0))
    }
  }
}"""
            pk_gf = _encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa)
            sm_mc = "tensor"
        else:
            # Direct FP8 main + BF16 high-precision tail -> no scale needed!
            src_mm = """bean fp8_mc_f8(A8: f8e4m3[M, KM], B8: f8e4m3[N, KM], Ah: bf16[M, R], Bh: bf16[N, R], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let c_main = contract(A8[m, :], B8[n, :]^T)
      let c_hi = contract(Ah[m, :], Bh[n, :]^T)
      C[m, n] := f8e4m3(clamp((c_main + c_hi) * out_scale, -448.0, 448.0))
    }
  }
}"""
            pk_gf = None
            sm_mc = "none"
        mm_gf = _seed_tc_schedule(_encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa), 64, 128, 64, 2, 2, 2)
        return GBeanV2Pair(
            dtype=mc_dt, k_frac=1.0, scale_mode=sm_mc, fold_k=1,
            pack_gbean=pk_gf, mm_gbean=mm_gf, k_selector="mixed_mc",
        )

    # C. Single-kernel ZERO-PACK dense `f8e4m3 -> f8e4m3` (1 kernel, zero extra HBM! Only when scale_mode == "none")
    if dtype == "f8e4m3" and eff_scale == "none" and k_frac >= 0.999 and fold_k == 1 and k_selector == "slice":
        src_mm = """bean fp8_mm_dense(A: f8e4m3[M, K], B: f8e4m3[N, K], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := f8e4m3(clamp(contract(A[m, :], B[n, :]^T) * out_scale, -448.0, 448.0))
    }
  }
}"""
        mm_gf = _seed_tc_schedule(_encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa), 128, 128, 64, 4, 2, 3)
        return GBeanV2Pair(
            dtype="f8e4m3", k_frac=1.0, scale_mode="none", fold_k=1,
            pack_gbean=None, mm_gbean=mm_gf, k_selector="slice",
        )

    # D. General K-sparse / folded / cross-dtype FP8 -> FP8 pair
    score_gf: Optional[GBeanFile] = None
    if k_selector == "energy":
        src_sc = """bean fp8_score_k(A: f8e4m3[M, K], B: f8e4m3[N, K], SampM: i32[S], SampN: i32[S]) -> (Score: f32[K]) {
  par k in 0..K {
    let ea = tile_fold i in 0..S using Sum { abs(f32(A[clamp_idx(SampM[i], M), k])) }
    let eb = tile_fold j in 0..S using Sum { abs(f32(B[clamp_idx(SampN[j], N), k])) }
    Score[k] := ea * eb
  }
}"""
        score_gf = _encode_gbean_v2(src_sc, full_isa=full_isa)
        val_expr = "f32(X[m, clamp_idx(Idx[k], K)])"
        extra_sig = ", Idx: i32[KE]"
    elif fold_k > 1:
        terms = [
            f"f32(X[m, clamp_idx(k + {f} * KE, K)]) * f32(Signs[clamp_idx(k + {f} * KE, K)])"
            if f > 0 else "f32(X[m, clamp_idx(k, K)]) * f32(Signs[clamp_idx(k, K)])"
            for f in range(fold_k)
        ]
        val_expr = " + ".join(terms)
        extra_sig = ", Signs: bf16[K]"
    else:
        val_expr = "f32(X[m, clamp_idx(k, K)])"
        extra_sig = ""

    if eff_scale == "none":
        if dtype == "f8e4m3" and fold_k == 1:
            # Direct 1-byte FP8 gather/slice copy (zero f32->clamp->f8e4m3 overhead!)
            cast_e = "X[m, clamp_idx(Idx[k], K)]" if k_selector == "energy" else "X[m, clamp_idx(k, K)]"
        else:
            cast_e = (
                f"f8e4m3(clamp({val_expr}, -448.0, 448.0))"
                if dtype == "f8e4m3"
                else (f"f16({val_expr})" if dtype == "f16" else f"bf16({val_expr})")
            )
        src_pk = f"""bean fp8_pk_{dtype}(X: f8e4m3[M, K]{extra_sig}) -> (Q: {dtype}[M, KE]) {{
  par m in 0..M {{
    par k in 0..KE {{
      Q[m, k] := {cast_e}
    }}
  }}
}}"""
        src_mm = f"""bean fp8_mm_{dtype}(A: {dtype}[M, KE], B: {dtype}[N, KE], out_scale: f32) -> (C: f8e4m3[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := f8e4m3(clamp(contract(A[m, :], B[n, :]^T) * out_scale, -448.0, 448.0))
    }}
  }}
}}"""
        mm_gf = _encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa)
        if dtype == "f8e4m3":
            mm_gf = _seed_tc_schedule(mm_gf, 128, 128, 64, 4, 2, 3)
        return GBeanV2Pair(
            dtype=dtype, k_frac=k_frac, scale_mode="none", fold_k=fold_k,
            pack_gbean=_encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa),
            mm_gbean=mm_gf, k_selector=k_selector, k_block=k_block, sample_rows=sample_rows,
            score_gbean=score_gf,
        )

    qmax = 448.0 if dtype == "f8e4m3" else (57344.0 if dtype == "f8e5m2" else 127.0)
    cast_c = "f32(" if dtype == "i8" else "("
    if eff_scale == "tensor":
        src_pk = f"""bean fp8_pk1_{dtype}(X: f8e4m3[M, K]{extra_sig}, Scale: f32[1]) -> (Q: {dtype}[M, KE]) {{
  par m in 0..M {{
    let inv_sc = 1.0 / Scale[0]
    par k in 0..KE {{
      Q[m, k] := {dtype}(clamp(({val_expr}) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
        src_mm = f"""bean fp8_mm1_{dtype}(A: {dtype}[M, KE], B: {dtype}[N, KE], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: f8e4m3[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := f8e4m3(clamp({cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale, -448.0, 448.0))
    }}
  }}
}}"""
    else:
        src_pk = f"""bean fp8_pkr_{dtype}(X: f8e4m3[M, K]{extra_sig}) -> (Q: {dtype}[M, KE], Scale: f32[M]) {{
  par m in 0..M {{
    let amax = tile_fold k in 0..KE using Max {{ abs({val_expr}) }}
    let sc = max(amax / {qmax:.1f}, 1e-6)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..KE {{
      Q[m, k] := {dtype}(clamp(({val_expr}) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
        src_mm = f"""bean fp8_mmr_{dtype}(A: {dtype}[M, KE], B: {dtype}[N, KE], SA: f32[M], SB: f32[N], out_scale: f32) -> (C: f8e4m3[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := f8e4m3(clamp({cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n] * out_scale, -448.0, 448.0))
    }}
  }}
}}"""
    mm_gf = _seed_tc_schedule(_encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa), 128, 128, 64, 4, 2, 3)
    return GBeanV2Pair(
        dtype=dtype, k_frac=k_frac, scale_mode=eff_scale, fold_k=fold_k,
        pack_gbean=_encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa),
        mm_gbean=mm_gf, k_selector=k_selector, k_block=k_block, sample_rows=sample_rows,
        score_gbean=score_gf,
    )


def mutate_fp8_pair(
    pair: GBeanV2Pair,
    rng: random.Random,
    *,
    full_isa: bool = True,
) -> GBeanV2Pair:
    """Free-rein mutation of an FP8 -> FP8 `.gbean v2` pair across ISA, constants, schedules, and structure."""
    u = rng.random()
    if u < 0.30:
        # Mutate mm_gbean (raw v2 byte genome + consts/iconsts + @cuda schedule)
        return replace(pair, mm_gbean=mutate_gbean_v2(pair.mm_gbean, rng))
    if u < 0.45 and pair.pack_gbean is not None:
        return replace(pair, pack_gbean=mutate_gbean_v2(pair.pack_gbean, rng))
    if u < 0.62:
        # Pure @cuda schedule polish on mm_gbean
        return _mutate_pair_schedule_only(pair, rng)
    if u < 0.72:
        return replace(pair, concurrent_pack=not pair.concurrent_pack)

    # Structural interface jump (full Bitter-Lesson free rein!)
    new_dt = rng.choice(("f8e4m3", "f8e4m3", "f8e4m3", "i8", "i8", "f8e5m2", "bf16", "f16"))
    sel_roll = rng.random()
    if sel_roll < 0.28:
        sp_dt = rng.choice(("f8e4m3", "f8e4m3", "i8", "bf16"))
        return make_fp8_gbean_v2_pair(sp_dt, k_selector="sp24", full_isa=full_isa)
    if sel_roll < 0.38:
        mc_dt = rng.choice(("f8e4m3", "i8"))
        return make_fp8_gbean_v2_pair(mc_dt, k_selector="mixed_mc", full_isa=full_isa)
    if sel_roll < 0.50:
        kf = rng.choice((1.0, 0.875, 0.75, 0.625, 0.50, 0.375, 0.25))
        sm = rng.choice(("none", "none", "tensor", "row")) if new_dt == "f8e4m3" else (rng.choice(("tensor", "row")) if new_dt in ("i8", "f8e5m2") else "none")
        return make_fp8_gbean_v2_pair(new_dt, k_frac=kf, scale_mode=sm, k_selector="slice", full_isa=full_isa)
    if sel_roll < 0.86:
        kf = rng.choice((0.75, 0.625, 0.50, 0.375, 0.3125, 0.25, 0.1875, 0.125))
        kb = rng.choice((8, 16, 32, 64))
        sr = rng.choice((8, 16, 32))
        sm = rng.choice(("none", "none", "tensor", "row")) if new_dt == "f8e4m3" else (rng.choice(("tensor", "row")) if new_dt in ("i8", "f8e5m2") else "none")
        return make_fp8_gbean_v2_pair(
            new_dt, k_frac=kf, scale_mode=sm, k_selector="energy", k_block=kb, sample_rows=sr, full_isa=full_isa
        )
    fk = rng.choice((2, 4))
    sm = rng.choice(("tensor", "row")) if new_dt in ("f8e4m3", "i8", "f8e5m2") else "none"
    return make_fp8_gbean_v2_pair(new_dt, fold_k=fk, scale_mode=sm, k_selector="slice", full_isa=full_isa)


@dataclass
class CompiledFP8Pair:
    pair: GBeanV2Pair
    score_kernel: Optional[Any]
    pack_kernel: Optional[Any]
    mm_kernel: Any
    aux_stream: Optional[torch.cuda.Stream] = None
    _bufs: Optional[Dict[Tuple[Any, ...], torch.Tensor]] = None

    def _get_buf(self, key: Tuple[Any, ...], shape: Tuple[int, ...], dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._bufs is None:
            self._bufs = {}
        full_k = (key, shape, dtype, dev.index)
        t = self._bufs.get(full_k)
        if t is None:
            t = torch.empty(shape, device=dev, dtype=dtype)
            self._bufs[full_k] = t
        return t

    def __call__(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        base_scale: float = 1.0,
        step: int = 0,
        pre_sa: Optional[torch.Tensor] = None,
        pre_sb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute `(A: f8e4m3[M, K], B: f8e4m3[N, K]) -> C: f8e4m3[M, N]` scaled by `base_scale`."""
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        dev = A.device
        main_s = torch.cuda.current_stream(dev)
        C = self._get_buf(("C",), (M, N), dev, torch.float8_e4m3fn)
        pr = self.pair

        # Fast path A: Native 2:4 Structured-Sparse `contract_sp24`
        if pr.k_selector == "sp24":
            if K % 32 != 0:
                raise RuntimeError(f"sp24 requires K % 32 == 0, got K={K}")
            ka, kb = _get_fp8_sp24_pack_kernels(pr.dtype)
            tdt = _TORCH_DTYPE[pr.dtype]
            KH, KG, KM = K // 2, K // 4, K // 32
            A_nz = torch.empty((M, KH), device=dev, dtype=tdt)
            A_nib = torch.empty((M, KG), device=dev, dtype=torch.uint8)
            A_meta = torch.empty((M, KM), device=dev, dtype=torch.int32)
            SA = SB = None
            if pr.dtype == "i8":
                SA = _gpu_tensor_scale(A.float(), 127.0)
                SB = _gpu_tensor_scale(B.float(), 127.0)
                Bq = torch.empty((N, K), device=dev, dtype=tdt)
            elif pr.dtype == "bf16":
                Bq = torch.empty((N, K), device=dev, dtype=torch.bfloat16)
            else:
                Bq = B

            if pr.concurrent_pack and self.pack_kernel is not None:
                if self.aux_stream is None:
                    self.aux_stream = torch.cuda.Stream(device=dev)
                aux_s = self.aux_stream
                ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()
                ev_fork.record(main_s)
                aux_s.wait_event(ev_fork)
            else:
                aux_s = main_s
                ev_join = None

            da = {"M": M, "K": K, "KH": KH, "KG": KG}
            dva = tuple(int(da[d]) for d in ka.dim_names)
            gra = tuple(int(f(*dva)) for f in ka._grid_fns)
            if pr.dtype == "i8":
                assert SA is not None
                rc_a = ka._fn(A.data_ptr(), SA.data_ptr(), A_nz.data_ptr(), A_nib.data_ptr(), *dva, *gra, main_s.cuda_stream)
            else:
                rc_a = ka._fn(A.data_ptr(), A_nz.data_ptr(), A_nib.data_ptr(), *dva, *gra, main_s.cuda_stream)
            if rc_a != 0:
                raise RuntimeError(f"fp8 sp24 packA failed rc={rc_a}")

            db = {"M": M, "KG": KG, "KM": KM}
            dvb = tuple(int(db[d]) for d in kb.dim_names)
            grb = tuple(int(f(*dvb)) for f in kb._grid_fns)
            rc_b = kb._fn(A_nib.data_ptr(), A_meta.data_ptr(), *dvb, *grb, main_s.cuda_stream)
            if rc_b != 0:
                raise RuntimeError(f"fp8 sp24 meta failed rc={rc_b}")

            if self.pack_kernel is not None:
                dp = {"M": N, "K": K, "KE": K}
                dvp = tuple(int(dp[d]) for d in self.pack_kernel.dim_names)
                grp = tuple(int(f(*dvp)) for f in self.pack_kernel._grid_fns)
                if pr.dtype == "i8":
                    assert SB is not None
                    rc_p = self.pack_kernel._fn(B.data_ptr(), SB.data_ptr(), Bq.data_ptr(), *dvp, *grp, aux_s.cuda_stream)
                else:
                    rc_p = self.pack_kernel._fn(B.data_ptr(), Bq.data_ptr(), *dvp, *grp, aux_s.cuda_stream)
                if rc_p != 0:
                    raise RuntimeError(f"fp8 sp24 packB failed rc={rc_p}")
                if ev_join is not None:
                    ev_join.record(aux_s)
                    main_s.wait_event(ev_join)

            dims_m = {"M": M, "N": N, "K": K, "KH": KH, "KM": KM}
            dv_m = tuple(int(dims_m[d]) for d in self.mm_kernel.dim_names)
            gr_m = tuple(int(f(*dv_m)) for f in self.mm_kernel._grid_fns)
            if pr.dtype == "i8":
                assert SA is not None and SB is not None
                ptrs = (A_nz.data_ptr(), A_meta.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), float(base_scale), C.data_ptr())
            else:
                ptrs = (A_nz.data_ptr(), A_meta.data_ptr(), Bq.data_ptr(), float(base_scale), C.data_ptr())
            rc_m = self.mm_kernel._fn(*ptrs, *dv_m, *gr_m, main_s.cuda_stream)
            if rc_m != 0:
                raise RuntimeError(f"fp8 sp24 mm failed rc={rc_m}")
            return C

        # Fast path B: Mixed-Dtype Multi-Contract (`f8e4m3`/`i8` main + `bf16` tail in ONE kernel)
        if pr.k_selector == "mixed_mc":
            R = min(64, max(32, ((K // 8) // 32) * 32))
            KM = K - R
            if KM < 32:
                raise RuntimeError(f"mixed_mc requires K >= 96, got K={K}")
            A_hi = A[:, KM:].to(torch.bfloat16).contiguous()
            B_hi = B[:, KM:].to(torch.bfloat16).contiguous()
            A_main = A[:, :KM].contiguous()
            B_main = B[:, :KM].contiguous()
            dims_m = {"M": M, "N": N, "KM": KM, "R": R}
            dv_m = tuple(int(dims_m[d]) for d in self.mm_kernel.dim_names)
            gr_m = tuple(int(f(*dv_m)) for f in self.mm_kernel._grid_fns)
            if pr.dtype == "i8" and self.pack_kernel is not None:
                SA = _gpu_tensor_scale(A_main.float(), 127.0)
                SB = _gpu_tensor_scale(B_main.float(), 127.0)
                Aq = torch.empty((M, KM), device=dev, dtype=torch.int8)
                Bq = torch.empty((N, KM), device=dev, dtype=torch.int8)
                dp_a = {"M": M, "K": KM, "KE": KM}
                dp_b = {"M": N, "K": KM, "KE": KM}
                dva = tuple(int(dp_a[d]) for d in self.pack_kernel.dim_names)
                gra = tuple(int(f(*dva)) for f in self.pack_kernel._grid_fns)
                dvb = tuple(int(dp_b[d]) for d in self.pack_kernel.dim_names)
                grb = tuple(int(f(*dvb)) for f in self.pack_kernel._grid_fns)
                self.pack_kernel._fn(A_main.data_ptr(), SA.data_ptr(), Aq.data_ptr(), *dva, *gra, main_s.cuda_stream)
                self.pack_kernel._fn(B_main.data_ptr(), SB.data_ptr(), Bq.data_ptr(), *dvb, *grb, main_s.cuda_stream)
                rc_m = self.mm_kernel._fn(
                    Aq.data_ptr(), Bq.data_ptr(), A_hi.data_ptr(), B_hi.data_ptr(),
                    SA.data_ptr(), SB.data_ptr(), float(base_scale), C.data_ptr(), *dv_m, *gr_m, main_s.cuda_stream,
                )
            else:
                rc_m = self.mm_kernel._fn(
                    A_main.data_ptr(), B_main.data_ptr(), A_hi.data_ptr(), B_hi.data_ptr(),
                    float(base_scale), C.data_ptr(), *dv_m, *gr_m, main_s.cuda_stream,
                )
            if rc_m != 0:
                raise RuntimeError(f"fp8 mixed_mc mm failed rc={rc_m}")
            return C

        # Fast path C: Single-kernel ZERO-PACK dense `f8e4m3 -> f8e4m3`
        if self.pack_kernel is None:
            dims = {"M": M, "N": N, "K": K}
            dv = tuple(int(dims[d]) for d in self.mm_kernel.dim_names)
            gr = tuple(int(f(*dv)) for f in self.mm_kernel._grid_fns)
            rc = self.mm_kernel._fn(A.data_ptr(), B.data_ptr(), float(base_scale), C.data_ptr(), *dv, *gr, main_s.cuda_stream)
            if rc != 0:
                raise RuntimeError(f"fp8 dense mm failed rc={rc}")
            return C

        # General K-sparse / folded / cross-dtype path
        idx_k: Optional[torch.Tensor] = None
        if pr.fold_k > 1:
            KE = max(32, ((K // pr.fold_k) // 32) * 32)
            out_scale = float(base_scale) * float(K) / float(max(1, pr.fold_k * KE))
        elif pr.k_selector == "energy" and self.score_kernel is not None:
            KE = max(32, min(K, int(round(K * pr.k_frac / 32.0)) * 32))
            S = max(8, min(pr.sample_rows, M, N))
            sm = _get_samp_idx(M, S, dev)
            sn = _get_samp_idx(N, S, dev)
            scores = torch.empty((K,), device=dev, dtype=torch.float32)
            dims_s = {"M": M, "N": N, "K": K, "S": S}
            dv_s = tuple(int(dims_s[d]) for d in self.score_kernel.dim_names)
            gr_s = tuple(int(f(*dv_s)) for f in self.score_kernel._grid_fns)
            rc_s = self.score_kernel._fn(A.data_ptr(), B.data_ptr(), sm.data_ptr(), sn.data_ptr(), scores.data_ptr(), *dv_s, *gr_s, main_s.cuda_stream)
            if rc_s != 0:
                raise RuntimeError(f"fp8 score failed rc={rc_s}")
            blk = max(1, min(pr.k_block, KE))
            if blk > 1 and K % blk == 0 and KE % blk == 0:
                b_sc = scores.view(K // blk, blk).sum(dim=1)
                top_b = torch.topk(b_sc, k=KE // blk, sorted=False).indices.to(torch.int32)
                offs = torch.arange(blk, device=dev, dtype=torch.int32)
                idx_k = (top_b.unsqueeze(1) * blk + offs.unsqueeze(0)).reshape(-1).contiguous()
            else:
                idx_k = torch.topk(scores, k=KE, sorted=False).indices.to(torch.int32).contiguous()
            out_scale = float(base_scale)
        else:
            KE = max(32, min(K, int(round(K * pr.k_frac / 32.0)) * 32))
            out_scale = float(base_scale) * float(K) / float(max(1, KE))

        tdt = _TORCH_DTYPE[pr.dtype]
        Aq = self._get_buf(("Aq",), (M, KE), dev, tdt)
        Bq = self._get_buf(("Bq",), (N, KE), dev, tdt)
        signs = _get_signs(K, step, dev) if pr.fold_k > 1 else None

        qmax = 448.0 if pr.dtype == "f8e4m3" else (57344.0 if pr.dtype == "f8e5m2" else 127.0)
        fold_scale_est = math.sqrt(float(pr.fold_k)) if pr.fold_k > 1 else 1.0
        SA = SB = None
        if pr.scale_mode == "tensor":
            SA = pre_sa if pre_sa is not None else _gpu_tensor_scale(A.float(), qmax / fold_scale_est)
            SB = pre_sb if pre_sb is not None else _gpu_tensor_scale(B.float(), qmax / fold_scale_est)
        elif pr.scale_mode == "row":
            SA = self._get_buf(("SA",), (M,), dev, torch.float32)
            SB = self._get_buf(("SB",), (N,), dev, torch.float32)

        if pr.concurrent_pack:
            if self.aux_stream is None:
                self.aux_stream = torch.cuda.Stream(device=dev)
            aux_s = self.aux_stream
            ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()
            ev_fork.record(main_s)
            aux_s.wait_event(ev_fork)
        else:
            aux_s = main_s
            ev_join = None

        def _launch_pack(X: torch.Tensor, Q: torch.Tensor, S_t: Optional[torch.Tensor], rows: int, stream_obj: torch.cuda.Stream) -> None:
            ptrs: List[Any] = [X.data_ptr()]
            if idx_k is not None:
                ptrs.append(idx_k.data_ptr())
            elif signs is not None:
                ptrs.append(signs.data_ptr())
            if pr.scale_mode == "tensor":
                assert S_t is not None
                ptrs.append(S_t.data_ptr())
            ptrs.append(Q.data_ptr())
            if pr.scale_mode == "row":
                assert S_t is not None
                ptrs.append(S_t.data_ptr())
            dims_p = {"M": rows, "K": K, "KE": KE}
            dv = tuple(int(dims_p[d]) for d in self.pack_kernel.dim_names)
            gr = tuple(int(f(*dv)) for f in self.pack_kernel._grid_fns)
            rc = self.pack_kernel._fn(*ptrs, *dv, *gr, stream_obj.cuda_stream)
            if rc != 0:
                raise RuntimeError(f"fp8 pack failed rc={rc}")

        _launch_pack(A, Aq, SA, M, main_s)
        _launch_pack(B, Bq, SB, N, aux_s)
        if ev_join is not None:
            ev_join.record(aux_s)
            main_s.wait_event(ev_join)

        dims_m = {"M": M, "N": N, "KE": KE}
        dv_m = tuple(int(dims_m[d]) for d in self.mm_kernel.dim_names)
        gr_m = tuple(int(f(*dv_m)) for f in self.mm_kernel._grid_fns)
        if pr.scale_mode in ("tensor", "row"):
            assert SA is not None and SB is not None
            rc_m = self.mm_kernel._fn(Aq.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), out_scale, C.data_ptr(), *dv_m, *gr_m, main_s.cuda_stream)
        else:
            rc_m = self.mm_kernel._fn(Aq.data_ptr(), Bq.data_ptr(), out_scale, C.data_ptr(), *dv_m, *gr_m, main_s.cuda_stream)
        if rc_m != 0:
            raise RuntimeError(f"fp8 mm failed rc={rc_m}")
        return C


def compile_fp8_pair(
    pair: GBeanV2Pair,
    *,
    require_zero_spill: bool = False,
) -> CompiledFP8Pair:
    sk = _compile_single_gbean(pair.score_gbean, require_zero_spill=False) if pair.score_gbean is not None else None
    pk = _compile_single_gbean(pair.pack_gbean, require_zero_spill=False) if pair.pack_gbean is not None else None
    mk = _compile_single_gbean(pair.mm_gbean, require_zero_spill=require_zero_spill)
    return CompiledFP8Pair(pair=pair, score_kernel=sk, pack_kernel=pk, mm_kernel=mk)


# ============================================================================
# 3. Joint Trainable FP8 -> FP8 `.cbean` Genome & Compiled Executor
# ============================================================================

@dataclass
class FP8JointCBean:
    fwd: GBeanV2Pair
    dx: GBeanV2Pair
    dw: GBeanV2Pair
    bwd_stream_overlap: bool = True
    reuse_cross_leg: bool = True
    fwd_scale: float = 1.0
    dx_scale: float = 1.0
    dw_scale: float = 1.0

    def fingerprint(self) -> str:
        raw = (
            f"fp8joint|{self.fwd.fingerprint()}|{self.dx.fingerprint()}|{self.dw.fingerprint()}|"
            f"ovl={int(self.bwd_stream_overlap)}|rx={int(self.reuse_cross_leg)}|"
            f"sc={self.fwd_scale:.3f},{self.dx_scale:.3f},{self.dw_scale:.3f}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def short_desc(self) -> str:
        def _ld(p: GBeanV2Pair, s: float) -> str:
            sc = f"*{s:.2f}" if abs(s - 1.0) > 1e-3 else ""
            sm = "R" if p.scale_mode == "row" else ("T" if p.scale_mode == "tensor" else "")
            if p.k_selector == "sp24":
                return f"{p.dtype}:sp24{sm}{sc}"
            if p.k_selector == "mixed_mc":
                return f"{p.dtype}:mc{sm}{sc}"
            if p.fold_k > 1:
                return f"{p.dtype}:F{p.fold_k}{sm}{sc}"
            if p.k_frac < 0.999:
                tag = "E" if p.k_selector == "energy" else "k"
                return f"{p.dtype}:{tag}{int(round(p.k_frac * 100))}{sm}{sc}"
            return f"{p.dtype}:dense{sm}{sc}"
        fl = ",".join(x for x in ("ovl" if self.bwd_stream_overlap else "seq", "rx" if self.reuse_cross_leg else "") if x)
        return f"fp8cbean[F={_ld(self.fwd, self.fwd_scale)}|dX={_ld(self.dx, self.dx_scale)}|dW={_ld(self.dw, self.dw_scale)}]({fl})"

    def to_cbean_capsule(self, name: str = "fp8_joint_gemm") -> CBeanCapsule:
        io_sig = CapsuleIOSig(
            inputs=(
                Param("X", "f8e4m3", ["M", "K"], is_output=False),
                Param("W", "f8e4m3", ["N", "K"], is_output=False),
            ),
            outputs=(Param("Y", "f8e4m3", ["M", "N"], is_output=True),),
        )

        def _leg_stages(leg_name: str, p: GBeanV2Pair, in_a: str, in_b: str, out_c: str, d0: str, d1: str, dk: str) -> Tuple[List[CapsuleStage], List[MegaBuffer]]:
            stgs: List[CapsuleStage] = []
            inter: List[MegaBuffer] = []
            if p.score_gbean is not None:
                sc_n = f"{leg_name}_Score"
                inter.append(MegaBuffer(sc_n, "f32", (dk,), kind="activation", owner="megakernel"))
                stgs.append(CapsuleStage(f"{leg_name}_score", "gbean_v2", {"A": in_a, "B": in_b}, {"Score": sc_n}, gbean_v2=p.score_gbean, control=tile_control_noop(), regs_per_thread_est=24))
            if p.pack_gbean is not None:
                aq, bq = f"{leg_name}_Aq", f"{leg_name}_Bq"
                ke_s = f"{leg_name}_KE" if p.k_frac < 0.999 else dk
                inter.append(MegaBuffer(aq, p.dtype, (d0, ke_s), kind="activation", owner="megakernel"))
                inter.append(MegaBuffer(bq, p.dtype, (d1, ke_s), kind="activation", owner="megakernel"))
                stgs.append(CapsuleStage(f"{leg_name}_pack_a", "gbean_v2", {"X": in_a}, {"Q": aq}, gbean_v2=p.pack_gbean, control=tile_control_noop(), regs_per_thread_est=32))
                stgs.append(CapsuleStage(f"{leg_name}_pack_b", "gbean_v2", {"X": in_b}, {"Q": bq}, gbean_v2=p.pack_gbean, control=tile_control_noop(), regs_per_thread_est=32))
                mm_in = {"A": aq, "B": bq}
            else:
                mm_in = {"A": in_a, "B": in_b}
            stgs.append(CapsuleStage(f"{leg_name}_mm", "gbean_v2", mm_in, {"C": out_c}, gbean_v2=p.mm_gbean, control=tile_control_smem(32768), regs_per_thread_est=96))
            return stgs, inter

        f_stgs, f_inter = _leg_stages("fwd", self.fwd, "X", "W", "Y", "M", "N", "K")
        fwd_dag = CapsuleDagSpec(name=f"{name}_fwd", stages=tuple(f_stgs), intermediates=tuple(f_inter))
        dx_stgs, dx_inter = _leg_stages("dx", self.dx, "dY", "Wt", "dX", "M", "K", "N")
        dw_stgs, dw_inter = _leg_stages("dw", self.dw, "dYt", "Xt", "dW", "N", "K", "M")
        bwd_dag = CapsuleDagSpec(
            name=f"{name}_bwd",
            stages=tuple(dx_stgs + dw_stgs),
            intermediates=tuple(dx_inter + dw_inter),
            extra_io_inputs=(
                Param("dY", "f8e4m3", ["M", "N"], is_output=False),
                Param("Wt", "f8e4m3", ["K", "N"], is_output=False),
                Param("dYt", "f8e4m3", ["N", "M"], is_output=False),
                Param("Xt", "f8e4m3", ["K", "M"], is_output=False),
            ),
            extra_io_outputs=(
                Param("dX", "f8e4m3", ["M", "K"], is_output=True),
                Param("dW", "f8e4m3", ["N", "K"], is_output=True),
            ),
        )
        return CBeanCapsule(
            name=name,
            io_sig=io_sig,
            state_sig=(),
            fwd_dag=fwd_dag,
            bwd_dag=bwd_dag,
            metadata={
                "source": "cubeans_fp8_joint_trainable_cbean",
                "io_dtype": "f8e4m3",
                "desc": self.short_desc(),
                "fingerprint": self.fingerprint(),
                "bwd_stream_overlap": self.bwd_stream_overlap,
                "fwd_scale": self.fwd_scale,
                "dx_scale": self.dx_scale,
                "dw_scale": self.dw_scale,
            },
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "io_dtype": "f8e4m3",
            "fwd": self.fwd.to_dict(),
            "dx": self.dx.to_dict(),
            "dw": self.dw.to_dict(),
            "bwd_stream_overlap": self.bwd_stream_overlap,
            "reuse_cross_leg": self.reuse_cross_leg,
            "fwd_scale": self.fwd_scale,
            "dx_scale": self.dx_scale,
            "dw_scale": self.dw_scale,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "FP8JointCBean":
        return FP8JointCBean(
            fwd=GBeanV2Pair.from_dict(d["fwd"]),
            dx=GBeanV2Pair.from_dict(d["dx"]),
            dw=GBeanV2Pair.from_dict(d["dw"]),
            bwd_stream_overlap=bool(d.get("bwd_stream_overlap", True)),
            reuse_cross_leg=bool(d.get("reuse_cross_leg", True)),
            fwd_scale=float(d.get("fwd_scale", 1.0)),
            dx_scale=float(d.get("dx_scale", 1.0)),
            dw_scale=float(d.get("dw_scale", 1.0)),
        )


@dataclass
class CompiledFP8JointCBean:
    genome: FP8JointCBean
    fwd: CompiledFP8Pair
    dx: CompiledFP8Pair
    dw: CompiledFP8Pair
    bwd_stream: Optional[torch.cuda.Stream] = None

    def run_fwd(self, X_q: torch.Tensor, W_q: torch.Tensor, base_scale: float, step: int = 0) -> torch.Tensor:
        return self.fwd(X_q, W_q, base_scale=base_scale * self.genome.fwd_scale, step=step)

    def run_dx(self, dY_q: torch.Tensor, Wt_q: torch.Tensor, base_scale: float, step: int = 0) -> torch.Tensor:
        return self.dx(dY_q, Wt_q, base_scale=base_scale * self.genome.dx_scale, step=step)

    def run_dw(self, dYt_q: torch.Tensor, Xt_q: torch.Tensor, base_scale: float, step: int = 0) -> torch.Tensor:
        return self.dw(dYt_q, Xt_q, base_scale=base_scale * self.genome.dw_scale, step=step)

    def run_tri(
        self,
        X_q: torch.Tensor,
        W_q: torch.Tensor,
        dY_q: torch.Tensor,
        Wt_q: torch.Tensor,
        dYt_q: torch.Tensor,
        Xt_q: torch.Tensor,
        sc_fwd: float,
        sc_dx: float,
        sc_dw: float,
        step: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Cross-leg tensor-scale reuse when enabled (compute X/W/dY scales ONCE instead of 2x!)
        sx = sw = sdy = None
        if self.genome.reuse_cross_leg:
            def _need_t(p: GBeanV2Pair) -> Optional[float]:
                if p.scale_mode == "tensor":
                    qm = 448.0 if p.dtype == "f8e4m3" else (57344.0 if p.dtype == "f8e5m2" else 127.0)
                    return qm / (math.sqrt(float(p.fold_k)) if p.fold_k > 1 else 1.0)
                return None
            qf, qx, qw = _need_t(self.genome.fwd), _need_t(self.genome.dx), _need_t(self.genome.dw)
            if qf is not None and qw == qf:
                sx = _gpu_tensor_scale(X_q.float(), qf)
            if qf is not None and qx == qf:
                sw = _gpu_tensor_scale(W_q.float(), qf)
            if qx is not None and qw == qx:
                sdy = _gpu_tensor_scale(dY_q.float(), qx)

        Y_q = self.fwd(X_q, W_q, base_scale=sc_fwd * self.genome.fwd_scale, step=step, pre_sa=sx, pre_sb=sw)
        dev = X_q.device
        main_s = torch.cuda.current_stream(dev)
        if self.genome.bwd_stream_overlap:
            if self.bwd_stream is None:
                self.bwd_stream = torch.cuda.Stream(device=dev)
            ev_f, ev_j = torch.cuda.Event(), torch.cuda.Event()
            ev_f.record(main_s)
            self.bwd_stream.wait_event(ev_f)
            dX_q = self.dx(dY_q, Wt_q, base_scale=sc_dx * self.genome.dx_scale, step=step, pre_sa=sdy, pre_sb=sw)
            with torch.cuda.stream(self.bwd_stream):
                dW_q = self.dw(dYt_q, Xt_q, base_scale=sc_dw * self.genome.dw_scale, step=step, pre_sa=sdy, pre_sb=sx)
            ev_j.record(self.bwd_stream)
            main_s.wait_event(ev_j)
        else:
            dX_q = self.dx(dY_q, Wt_q, base_scale=sc_dx * self.genome.dx_scale, step=step, pre_sa=sdy, pre_sb=sw)
            dW_q = self.dw(dYt_q, Xt_q, base_scale=sc_dw * self.genome.dw_scale, step=step, pre_sa=sdy, pre_sb=sx)
        return Y_q, dX_q, dW_q


def compile_fp8_joint_cbean(
    g: FP8JointCBean,
    *,
    require_zero_spill: bool = False,
) -> CompiledFP8JointCBean:
    return CompiledFP8JointCBean(
        genome=g,
        fwd=compile_fp8_pair(g.fwd, require_zero_spill=require_zero_spill),
        dx=compile_fp8_pair(g.dx, require_zero_spill=require_zero_spill),
        dw=compile_fp8_pair(g.dw, require_zero_spill=require_zero_spill),
    )


# ============================================================================
# 4. Seed Population & Mutation / Crossover (100% Bitter-Lesson Free Rein)
# ============================================================================

def _seed_fp8_joint_population(full_isa: bool = True) -> List[FP8JointCBean]:
    specs = [
        # 0. Single-kernel zero-pack dense FP8 -> FP8 (exact accuracy anchor!)
        (("f8e4m3", 1.0, "none", 1, "slice"), ("f8e4m3", 1.0, "none", 1, "slice"), ("f8e4m3", 1.0, "none", 1, "slice")),
        # 1. Native FP8 2:4 structured-sparse on all 3 legs!
        (("f8e4m3", 0.5, "none", 1, "sp24"), ("f8e4m3", 0.5, "none", 1, "sp24"), ("f8e4m3", 0.5, "none", 1, "sp24")),
        # 2. Asymmetric: dense FP8 Fwd + 2:4 FP8 backward!
        (("f8e4m3", 1.0, "none", 1, "slice"), ("f8e4m3", 0.5, "none", 1, "sp24"), ("f8e4m3", 0.5, "none", 1, "sp24")),
        # 3. Native INT8 2:4 structured-sparse (`IMMA.16832` sp24)!
        (("i8", 0.5, "tensor", 1, "sp24"), ("i8", 0.5, "tensor", 1, "sp24"), ("i8", 0.5, "tensor", 1, "sp24")),
        # 4. FP8 Energy Top-K 50% / 50% / 37.5%
        (("f8e4m3", 0.50, "none", 1, "energy"), ("f8e4m3", 0.50, "none", 1, "energy"), ("f8e4m3", 0.375, "none", 1, "energy")),
        # 5. FP8 Energy Top-K 37.5% / 31.25% / 25%
        (("f8e4m3", 0.375, "none", 1, "energy"), ("f8e4m3", 0.3125, "none", 1, "energy"), ("f8e4m3", 0.25, "none", 1, "energy")),
        # 6. FP8 Energy Top-K 25% / 25% / 18.75% (2x+ cuBLAS FP8!)
        (("f8e4m3", 0.25, "none", 1, "energy"), ("f8e4m3", 0.25, "none", 1, "energy"), ("f8e4m3", 0.1875, "none", 1, "energy")),
        # 7. FP8 Energy Top-K 18.75% / 18.75% / 12.5% (2.5-3.0x cuBLAS FP8!)
        (("f8e4m3", 0.1875, "none", 1, "energy"), ("f8e4m3", 0.1875, "none", 1, "energy"), ("f8e4m3", 0.125, "none", 1, "energy")),
        # 8. Asymmetric: FP8 dense Fwd + E25 backward!
        (("f8e4m3", 1.0, "none", 1, "slice"), ("f8e4m3", 0.25, "none", 1, "energy"), ("f8e4m3", 0.25, "none", 1, "energy")),
        # 9. FP8 2x K-fold
        (("f8e4m3", 0.50, "tensor", 2, "slice"), ("f8e4m3", 0.50, "tensor", 2, "slice"), ("f8e4m3", 0.50, "tensor", 2, "slice")),
        # 10. Mixed-core: FP8 E38 Fwd + F8E5M2 E31 backward (wider gradient dynamic range!)
        (("f8e4m3", 0.375, "none", 1, "energy"), ("f8e5m2", 0.3125, "tensor", 1, "energy"), ("f8e5m2", 0.25, "tensor", 1, "energy")),
        # 11. Mixed-dtype multi-contract (`f8e4m3` + `bf16` tail in ONE kernel!)
        (("f8e4m3", 1.0, "none", 1, "mixed_mc"), ("f8e4m3", 1.0, "none", 1, "mixed_mc"), ("f8e4m3", 1.0, "none", 1, "mixed_mc")),
        # 12. INT8 Energy Top-K 37.5% / 25% / 25%
        (("i8", 0.375, "tensor", 1, "energy"), ("i8", 0.25, "tensor", 1, "energy"), ("i8", 0.25, "tensor", 1, "energy")),
        # 13. BF16 sp24 accuracy/hybrid anchor
        (("bf16", 0.5, "none", 1, "sp24"), ("f8e4m3", 0.375, "none", 1, "energy"), ("f8e4m3", 0.25, "none", 1, "energy")),
        # 14. Dynamic per-row scaled FP8 Energy Top-K 37.5% / 25% / 25% (outlier-safe dynamic FP8!)
        (("f8e4m3", 0.375, "row", 1, "energy"), ("f8e4m3", 0.25, "row", 1, "energy"), ("f8e4m3", 0.25, "row", 1, "energy")),
        # 15. Dynamic per-row scaled FP8 Energy Top-K 25% / 25% / 18.75% (2x+ outlier-safe!)
        (("f8e4m3", 0.25, "row", 1, "energy"), ("f8e4m3", 0.25, "row", 1, "energy"), ("f8e4m3", 0.1875, "row", 1, "energy")),
    ]
    out: List[FP8JointCBean] = []
    for sf, sdx, sdw in specs:
        out.append(
            FP8JointCBean(
                fwd=make_fp8_gbean_v2_pair(sf[0], k_frac=sf[1], scale_mode=sf[2], fold_k=sf[3], k_selector=sf[4], full_isa=full_isa),
                dx=make_fp8_gbean_v2_pair(sdx[0], k_frac=sdx[1], scale_mode=sdx[2], fold_k=sdx[3], k_selector=sdx[4], full_isa=full_isa),
                dw=make_fp8_gbean_v2_pair(sdw[0], k_frac=sdw[1], scale_mode=sdw[2], fold_k=sdw[3], k_selector=sdw[4], full_isa=full_isa),
            )
        )
    return out


def mutate_fp8_joint_cbean(g: FP8JointCBean, rng: random.Random, *, full_isa: bool = True) -> FP8JointCBean:
    u = rng.random()
    if u < 0.72:
        # Mutate 1 or 2 legs independently
        n_mut = 1 if rng.random() < 0.75 else 2
        legs = rng.sample(("fwd", "dx", "dw"), n_mut)
        kw = {}
        for lg in legs:
            kw[lg] = mutate_fp8_pair(getattr(g, lg), rng, full_isa=full_isa)
        return replace(g, **kw)
    if u < 0.84:
        # Copy best/random leg genome across another leg (structural sharing)
        src, dst = rng.sample(("fwd", "dx", "dw"), 2)
        return replace(g, **{dst: getattr(g, src)})
    if u < 0.94:
        # Unclamped multi-scale output perturbation (wide [0.1, 10.0] range!)
        lg = rng.choice(("fwd_scale", "dx_scale", "dw_scale"))
        cur = float(getattr(g, lg))
        nxt = round(max(0.1, min(10.0, cur * math.exp(rng.gauss(0.0, 0.12)))), 4)
        return replace(g, **{lg: nxt})
    if u < 0.97:
        return replace(g, reuse_cross_leg=not g.reuse_cross_leg)
    return replace(g, bwd_stream_overlap=not g.bwd_stream_overlap)


def crossover_fp8_joint_cbean(a: FP8JointCBean, b: FP8JointCBean, rng: random.Random) -> FP8JointCBean:
    return FP8JointCBean(
        fwd=a.fwd if rng.random() < 0.5 else b.fwd,
        dx=a.dx if rng.random() < 0.5 else b.dx,
        dw=a.dw if rng.random() < 0.5 else b.dw,
        bwd_stream_overlap=a.bwd_stream_overlap if rng.random() < 0.5 else b.bwd_stream_overlap,
        reuse_cross_leg=a.reuse_cross_leg if rng.random() < 0.5 else b.reuse_cross_leg,
        fwd_scale=a.fwd_scale if rng.random() < 0.5 else b.fwd_scale,
        dx_scale=a.dx_scale if rng.random() < 0.5 else b.dx_scale,
        dw_scale=a.dw_scale if rng.random() < 0.5 else b.dw_scale,
    )


# ============================================================================
# 5. Live 20-Step FP8 Micro-Transformer Training Probe
# ============================================================================

class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, compiled: CompiledFP8JointCBean, step: int) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1]).contiguous()
        M, K = int(x2.shape[0]), int(x2.shape[1])
        N = int(w.shape[0])
        sx = float((x2.float().abs().amax() / 8.0).clamp(min=1e-6).item())
        sw = float((w.float().abs().amax() / 8.0).clamp(min=1e-6).item())
        xq = (x2.float() / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        wq = (w.float() / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sc_fwd = 1.0 / math.sqrt(float(K))
        yq = compiled.run_fwd(xq, wq, base_scale=sc_fwd, step=step)
        y = (yq.float() * (sx * sw / sc_fwd)).to(x.dtype)
        ctx.save_for_backward(xq, wq)
        ctx.meta = (sx, sw, orig_shape, compiled, step)
        return y.reshape(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, None, None]:
        xq, wq = ctx.saved_tensors
        sx, sw, orig_shape, compiled, step = ctx.meta
        dy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        M, N = int(dy2.shape[0]), int(dy2.shape[1])
        K = int(xq.shape[1])
        sdy = float((dy2.float().abs().amax() / 8.0).clamp(min=1e-6).item())
        dyq = (dy2.float() / sdy).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        wtq = wq.t().contiguous()
        dytq = dyq.t().contiguous()
        xtq = xq.t().contiguous()
        sc_dx = 1.0 / math.sqrt(float(N))
        sc_dw = 1.0 / math.sqrt(float(M))
        dxq = compiled.run_dx(dyq, wtq, base_scale=sc_dx, step=step)
        dwq = compiled.run_dw(dytq, xtq, base_scale=sc_dw, step=step)
        dx = (dxq.float() * (sdy * sw / sc_dx)).to(grad_out.dtype).reshape(orig_shape)
        dw = (dwq.float() * (sdy * sx / sc_dw)).to(grad_out.dtype)
        return dx, dw, None, None


class _FP8ProbeCtx:
    def __init__(self, compiled: Optional[CompiledFP8JointCBean]) -> None:
        self.compiled = compiled
        self.step = 0


class _FP8Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int, fctx: _FP8ProbeCtx) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.fctx = fctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fctx.compiled is None:
            return F.linear(x, self.weight)
        return _FP8LinearFn.apply(x, self.weight, self.fctx.compiled, self.fctx.step)


class _FP8ProbeBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp: int, fctx: _FP8ProbeCtx) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.qkv = _FP8Linear(dim, 3 * dim, fctx)
        self.o_proj = _FP8Linear(dim, dim, fctx)
        self.gu_proj = _FP8Linear(dim, 2 * mlp, fctx)
        self.down_proj = _FP8Linear(mlp, dim, fctx)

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


class _FP8ProbeTransformer(nn.Module):
    def __init__(self, fctx: _FP8ProbeCtx, vocab: int = 512, dim: int = 512, layers: int = 2, mlp: int = 1024) -> None:
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([_FP8ProbeBlock(dim, dim // 64, mlp, fctx) for _ in range(layers)])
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


class FP8MicroTrainProbe:
    """Fast 20-step Transformer training probe verifying live FP8->FP8 trainability."""

    def __init__(self, device: torch.device, *, steps: int = 20, seed: int = 888) -> None:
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
        m = _FP8ProbeTransformer(_FP8ProbeCtx(None), vocab=self.vocab).to(device)
        self.init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        self.init_val_loss, self.base_val_loss, self.base_ms = self._run(None)

    def _run(self, compiled: Optional[CompiledFP8JointCBean]) -> Tuple[float, float, float]:
        fctx = _FP8ProbeCtx(compiled)
        model = _FP8ProbeTransformer(fctx, vocab=self.vocab).to(self.device)
        model.load_state_dict({k: v.clone() for k, v in self.init_sd.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.02, fused=True)

        def _val() -> float:
            saved = fctx.compiled
            fctx.compiled = None
            with torch.no_grad():
                loss = model(self.val_data[:, :-1], self.val_data[:, 1:])
            fctx.compiled = saved
            return float(loss.item())

        v0 = _val()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for s in range(self.steps):
            fctx.step = s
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

    def probe(self, compiled: CompiledFP8JointCBean) -> Tuple[float, float, bool]:
        v0, v1, _ = self._run(compiled)
        if not math.isfinite(v1):
            return float("inf"), float("inf"), False
        delta = v1 - self.base_val_loss
        trainable = (v1 < v0 - 0.15) and (delta <= 0.60)
        return round(v1, 4), round(delta, 4), bool(trainable)


# ============================================================================
# 6. FP8 -> FP8 Tri-Leg Evaluator, Export & Evolution Loop
# ============================================================================

def _make_fp8_tri_tensors(
    M: int, N: int, K: int, device: torch.device, seed: int
) -> Tuple[Any, ...]:
    """Realistic FP8 E4M3 `(X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q)` + scales + exact FP32 refs."""
    X_bf, W_bf = make_realistic_training_pair(M, N, K, device=device, seed=seed)
    dY_bf, _ = make_realistic_training_pair(M, K, N, role="bwd_dy", device=device, seed=seed + 503)

    def _to_fp8(t: torch.Tensor) -> torch.Tensor:
        s = (t.float().abs().amax() / 8.0).clamp(min=1e-6)
        return (t.float() / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    X_q = _to_fp8(X_bf)
    W_q = _to_fp8(W_bf)
    dY_q = _to_fp8(dY_bf)
    Wt_q = W_q.t().contiguous()
    dYt_q = dY_q.t().contiguous()
    Xt_q = X_q.t().contiguous()

    sc_fwd = 1.0 / math.sqrt(float(K))
    sc_dx = 1.0 / math.sqrt(float(N))
    sc_dw = 1.0 / math.sqrt(float(M))
    with torch.no_grad():
        Y_ref = torch.mm(X_q.float(), W_q.float().t()) * sc_fwd
        dX_ref = torch.mm(dY_q.float(), Wt_q.float().t()) * sc_dx
        dW_ref = torch.mm(dYt_q.float(), Xt_q.float().t()) * sc_dw
    return X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q, sc_fwd, sc_dx, sc_dw, Y_ref, dX_ref, dW_ref


def evaluate_fp8_joint_cbean(
    g: FP8JointCBean,
    *,
    shape_data: Dict[str, Tuple[Any, ...]],
    flush_buf: torch.Tensor,
    max_error: float = 0.50,
    min_cosine: float = 0.90,
    probe: Optional[FP8MicroTrainProbe] = None,
    bench_iters: int = 8,
    require_zero_spill: bool = False,
    precompiled: Optional[Tuple[CompiledFP8JointCBean, float]] = None,
    multi_fidelity: bool = True,
    tag: str = "",
) -> JointCBeanRecord:
    if precompiled is not None:
        compiled, compile_s = precompiled
    else:
        t0 = time.perf_counter()
        compiled = compile_fp8_joint_cbean(g, require_zero_spill=require_zero_spill)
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

    for s_idx, (role, tup) in enumerate(shape_data.items()):
        (
            M, N, K, X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q,
            sc_fwd, sc_dx, sc_dw, Y_ref, dX_ref, dW_ref,
            cb_tri, cb_fwd, cb_dx, cb_dw,
        ) = tup
        Y_q, dX_q, dW_q = compiled.run_tri(X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q, sc_fwd, sc_dx, sc_dw, step=0)
        torch.cuda.synchronize(X_q.device)

        Yf, dXf, dWf = Y_q.float(), dX_q.float(), dW_q.float()
        if not (torch.isfinite(Yf).all().item() and torch.isfinite(dXf).all().item() and torch.isfinite(dWf).all().item()):
            all_finite = False
            y_rmses.append(99.0); dx_rmses.append(99.0); dw_rmses.append(99.0)
            y_coss.append(0.0); dx_coss.append(0.0); dw_coss.append(0.0)
            break

        ry, cy = _error_metrics(Yf, Y_ref)
        rdx, cdx = _error_metrics(dXf, dX_ref)
        rdw, cdw = _error_metrics(dWf, dW_ref)
        y_rmses.append(ry); y_coss.append(cy)
        dx_rmses.append(rdx); dx_coss.append(cdx)
        dw_rmses.append(rdw); dw_coss.append(cdw)

        def _tri_call() -> None:
            compiled.run_tri(X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q, sc_fwd, sc_dx, sc_dw, step=0)

        # Accuracy-only Tier-1 Multi-Fidelity screen (no false speed kills on small shape 0!)
        leg_rmse_0 = max(ry, rdx, rdw)
        leg_cos_0 = min(cy, cdx, cdw)
        if multi_fidelity and s_idx == 0 and (leg_rmse_0 > max_error * 1.45 or leg_cos_0 < min_cosine - 0.15):
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            _tri_call()
            ev0.record()
            for _ in range(3):
                _tri_call()
            ev1.record()
            torch.cuda.synchronize(X_q.device)
            b_tri = max(ev0.elapsed_time(ev1) / 3.0, 1e-4)
            tri_spds.append(cb_tri / b_tri)
            fwd_spds.append(cb_tri / b_tri); dx_spds.append(cb_tri / b_tri); dw_spds.append(cb_tri / b_tri)
            eff_tfs.append((6.0 * M * N * K) / (b_tri * 1e9))
            bean_ms_l.append(b_tri); cublas_ms_l.append(cb_tri)
            break

        b_tri = _bench_l2_flushed_ms(_tri_call, flush_buf, warmup=2, iters=bench_iters)
        b_fwd = _bench_l2_flushed_ms(lambda: compiled.run_fwd(X_q, W_q, sc_fwd, step=0), flush_buf, warmup=1, iters=3)
        b_dx = _bench_l2_flushed_ms(lambda: compiled.run_dx(dY_q, Wt_q, sc_dx, step=0), flush_buf, warmup=1, iters=3)
        b_dw = _bench_l2_flushed_ms(lambda: compiled.run_dw(dYt_q, Xt_q, sc_dw, step=0), flush_buf, warmup=1, iters=3)

        tri_spds.append(cb_tri / max(b_tri, 1e-6))
        fwd_spds.append(cb_fwd / max(b_fwd, 1e-6))
        dx_spds.append(cb_dx / max(b_dx, 1e-6))
        dw_spds.append(cb_dw / max(b_dw, 1e-6))
        eff_tfs.append((6.0 * M * N * K) / (b_tri * 1e9))
        bean_ms_l.append(b_tri); cublas_ms_l.append(cb_tri)

    mean_ry, mean_cy = float(sum(y_rmses) / len(y_rmses)), float(sum(y_coss) / len(y_coss))
    mean_rdx, mean_cdx = float(sum(dx_rmses) / len(dx_rmses)), float(sum(dx_coss) / len(dx_coss))
    mean_rdw, mean_cdw = float(sum(dw_rmses) / len(dw_rmses)), float(sum(dw_coss) / len(dw_coss))
    max_rmse = max(mean_ry, mean_rdx, mean_rdw)
    min_cos = min(mean_cy, mean_cdx, mean_cdw)
    feasible = bool(all_finite and (max_rmse <= max_error) and (min_cos >= min_cosine))

    def _gm(xs: List[float]) -> float:
        return math.exp(sum(math.log(max(x, 1e-6)) for x in xs) / max(1, len(xs))) if xs else 0.0

    # FLOP-weighted total wall-time speedup across all shapes (matches real LLM training bandwidth!)
    joint_spd = (sum(cublas_ms_l) / max(sum(bean_ms_l), 1e-6)) if (bean_ms_l and cublas_ms_l) else _gm(tri_spds)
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


def export_fp8_joint_cbean_winners(
    records: Sequence[JointCBeanRecord],
    out_dir: Path,
) -> List[Path]:
    """Export top FP8 -> FP8 `.cbean` winners as verified `cbean 1` files on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []
    for i, r in enumerate(records[:8]):
        g = FP8JointCBean.from_dict(r.genome)
        cap = g.to_cbean_capsule(name=f"fp8_joint_pareto_{i:02d}_{r.fingerprint[:8]}")
        txt = format_cbean(cap)
        parse_cbean_text(txt)
        p = out_dir / f"pareto_{i:02d}_{r.fingerprint[:8]}.cbean"
        p.write_text(txt, encoding="utf-8")
        exported.append(p)
    return exported


def _fp8_mechanism(g: FP8JointCBean) -> str:
    return f"{_pair_mechanism(g.fwd)}|{_pair_mechanism(g.dx)}|{_pair_mechanism(g.dw)}"


def _fp8_features(g: FP8JointCBean) -> List[float]:
    return (
        _pair_features(g.fwd)
        + _pair_features(g.dx)
        + _pair_features(g.dw)
        + [
            1.0 if g.bwd_stream_overlap else 0.0,
            1.0 if g.reuse_cross_leg else 0.0,
            float(g.fwd_scale),
            float(g.dx_scale),
            float(g.dw_scale),
        ]
    )


def _mutate_fp8_schedule_only(g: FP8JointCBean, rng: random.Random) -> FP8JointCBean:
    leg = rng.choice(("fwd", "dx", "dw"))
    return replace(g, **{leg: _mutate_pair_schedule_only(getattr(g, leg), rng)})


def run_fp8_joint_cbean_evolution(
    *,
    budget: int = 80,
    time_budget_s: Optional[float] = None,
    max_error: float = 0.50,
    min_cosine: float = 0.90,
    full_isa: bool = True,
    optimizer: Any = None,
    compile_workers: int = 4,
    multi_fidelity: bool = True,
    shapes: Sequence[Tuple[str, int, int, int]] = DEFAULT_JOINT_SHAPES,
    device: str = "cuda:0",
    seed: int = 20261226,
    require_zero_spill: bool = False,
    bench_iters: int = 8,
    run_micro_probe: bool = True,
    out_json: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Co-evolve native FP8 -> FP8 `(Fwd, dX, dW)` `.cbean` capsules vs cuBLAS FP8 (`torch._scaled_mm`)."""
    t_start = time.perf_counter()
    dev = torch.device(device)

    with torch.cuda.device(dev):
        cap_cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cap_cc[0]}{cap_cc[1]}"
        gpu_name = torch.cuda.get_device_name(dev)
        flush_buf = _make_l2_flush_buffer(dev, size_mb=64)
        one_s = torch.tensor(1.0, device=dev, dtype=torch.float32)

        shape_data: Dict[str, Tuple[Any, ...]] = {}
        for idx_s, (role, M, N, K) in enumerate(shapes):
            X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q, sc_fwd, sc_dx, sc_dw, Y_ref, dX_ref, dW_ref = _make_fp8_tri_tensors(
                M, N, K, dev, seed + idx_s * 97
            )
            t_sf = torch.tensor(sc_fwd, device=dev, dtype=torch.float32)
            t_sdx = torch.tensor(sc_dx, device=dev, dtype=torch.float32)
            t_sdw = torch.tensor(sc_dw, device=dev, dtype=torch.float32)

            def _cb_fwd(X_q=X_q, W_q=W_q, t_sf=t_sf) -> None:
                torch._scaled_mm(X_q, W_q.t(), scale_a=one_s, scale_b=one_s, scale_result=t_sf, out_dtype=torch.float8_e4m3fn)

            def _cb_dx(dY_q=dY_q, Wt_q=Wt_q, t_sdx=t_sdx) -> None:
                torch._scaled_mm(dY_q, Wt_q.t(), scale_a=one_s, scale_b=one_s, scale_result=t_sdx, out_dtype=torch.float8_e4m3fn)

            def _cb_dw(dYt_q=dYt_q, Xt_q=Xt_q, t_sdw=t_sdw) -> None:
                torch._scaled_mm(dYt_q, Xt_q.t(), scale_a=one_s, scale_b=one_s, scale_result=t_sdw, out_dtype=torch.float8_e4m3fn)

            def _cb_tri(_f=_cb_fwd, _x=_cb_dx, _w=_cb_dw) -> None:
                _f(); _x(); _w()

            cb_tri = _bench_l2_flushed_ms(_cb_tri, flush_buf, warmup=3, iters=max(bench_iters, 10))
            cb_fwd = _bench_l2_flushed_ms(_cb_fwd, flush_buf, warmup=2, iters=6)
            cb_dx = _bench_l2_flushed_ms(_cb_dx, flush_buf, warmup=2, iters=6)
            cb_dw = _bench_l2_flushed_ms(_cb_dw, flush_buf, warmup=2, iters=6)
            shape_data[role] = (
                M, N, K, X_q, W_q, dY_q, Wt_q, dYt_q, Xt_q,
                sc_fwd, sc_dx, sc_dw, Y_ref, dX_ref, dW_ref,
                cb_tri, cb_fwd, cb_dx, cb_dw,
            )

        probe = FP8MicroTrainProbe(dev, steps=20, seed=seed + 11) if run_micro_probe else None

        if verbose:
            lim_s = f"{time_budget_s:.0f}s wall-clock" if time_budget_s is not None else f"{budget} evals"
            print(
                f"[fp8-joint-cbean] GPU={gpu_name} ({arch}) | budget={lim_s} | "
                f"baseline=cuBLAS FP8->FP8 | gate: max_rmse<={max_error:.2f} & min_cos>={min_cosine:.2f}",
                flush=True,
            )
            for role, tup in shape_data.items():
                M, N, K, cb_tri = tup[0], tup[1], tup[2], tup[15]
                cb_tf = (6.0 * M * N * K) / (cb_tri * 1e9)
                print(f"[fp8-joint-cbean]   {role:10s} ({M}x{N}x{K}): cuBLAS FP8 tri-leg={cb_tri:.3f} ms ({cb_tf:.1f} TF)", flush=True)
            if probe is not None:
                print(
                    f"[fp8-joint-cbean]   Micro-train probe (20 steps): init={probe.init_val_loss:.4f} -> "
                    f"BF16 ref={probe.base_val_loss:.4f} ({probe.base_ms:.0f} ms)",
                    flush=True,
                )

        records: List[JointCBeanRecord] = []
        archive: Dict[Tuple[int, int, int], Tuple[FP8JointCBean, JointCBeanRecord]] = {}
        seen: set[str] = set()
        n_failed = 0
        best_feasible: Optional[JointCBeanRecord] = None
        best_trainable: Optional[JointCBeanRecord] = None

        def _niche_key(rec: JointCBeanRecord) -> Tuple[int, int, int]:
            c_bin = min(20, max(0, int(round(rec.min_leg_cosine * 20.0))))
            r_bin = min(10, max(0, int(rec.max_leg_rel_rmse / 0.05)))
            t_bin = 2 if rec.trainable else (1 if rec.feasible else 0)
            return (t_bin, c_bin, r_bin)

        def _register(cand: FP8JointCBean, rec: JointCBeanRecord) -> None:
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
                    cand_r = FP8JointCBean.from_dict(rd["genome"])
                    rec_r = JointCBeanRecord(**rd)
                    seen.add(rec_r.fingerprint)
                    _register(cand_r, rec_r)
                n_failed = int(prev_data.get("n_failed", 0))
                if verbose and records:
                    print(f"[fp8-joint-cbean] Resumed {len(records)} prior evals ({len(archive)} niches) from {out_json}", flush=True)
            except Exception as e:
                if verbose:
                    print(f"[fp8-joint-cbean] Resume skipped ({e}); starting fresh.", flush=True)

        seeds = _seed_fp8_joint_population(full_isa=full_isa)
        from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

        def _cget(g: FP8JointCBean) -> List[float]:
            return [float(g.fwd_scale), float(g.dx_scale), float(g.dw_scale)]

        def _cset(g: FP8JointCBean, v: Sequence[float]) -> FP8JointCBean:
            return replace(
                g,
                fwd_scale=round(max(0.1, min(10.0, float(v[0]))), 4),
                dx_scale=round(max(0.1, min(10.0, float(v[1]))), 4),
                dw_scale=round(max(0.1, min(10.0, float(v[2]))), 4),
            )

        space = EvolutionSpace(
            seeds=seeds,
            fingerprint_fn=lambda g: g.fingerprint(),
            mutate_fn=lambda g, r: mutate_fp8_joint_cbean(g, r, full_isa=full_isa),
            crossover_fn=crossover_fp8_joint_cbean,
            schedule_mutate_fn=_mutate_fp8_schedule_only,
            mechanism_fn=_fp8_mechanism,
            features_fn=_fp8_features,
            continuous_get_fn=_cget,
            continuous_set_fn=_cset,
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
                    mechanism=_fp8_mechanism(cand_r),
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
                "mode": "fp8_joint_trainable_cbean",
                "io_dtype": "f8e4m3",
                "baseline": "cublas_fp8_scaled_mm",
                "cbean_version": 1,
                "search_space_transparency": describe_evolution_boundaries(
                    "fp8_gemm_joint", full_isa=full_isa, max_error=max_error,
                    min_cosine=min_cosine, require_zero_spill=require_zero_spill,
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
                cbean_dir = out_json.parent / f"fp8_joint_cbean_winners_{arch}"
                try:
                    export_fp8_joint_cbean_winners(pareto, cbean_dir)
                except Exception:
                    pass
            return payload

        def _budget_ok() -> bool:
            if time_budget_s is not None:
                return (time.perf_counter() - t_start) < time_budget_s
            return len(records) < budget

        def _compile_task(cand: FP8JointCBean) -> Tuple[Optional[CompiledFP8JointCBean], float, Optional[Exception]]:
            try:
                t0 = time.perf_counter()
                comp = compile_fp8_joint_cbean(cand, require_zero_spill=require_zero_spill)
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
                    comp_res = list(pool.map(lambda it: _compile_task(it[0]), batch))
                else:
                    comp_res = [_compile_task(it[0]) for it in batch]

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
                                feasible=False, trainable=False, mechanism=_fp8_mechanism(cand), failed=True,
                            ),
                        )
                        continue
                    try:
                        rec = evaluate_fp8_joint_cbean(
                            cand,
                            shape_data=shape_data,
                            flush_buf=flush_buf,
                            max_error=max_error,
                            min_cosine=min_cosine,
                            probe=probe,
                            bench_iters=bench_iters,
                            require_zero_spill=require_zero_spill,
                            precompiled=(comp, c_s),
                            multi_fidelity=multi_fidelity,
                            tag=tag,
                        )
                    except Exception:
                        n_failed += 1
                        opt.tell(
                            cand,
                            CandidateOutcome(
                                fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0,
                                feasible=False, trainable=False, mechanism=_fp8_mechanism(cand), failed=True,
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
                            mechanism=_fp8_mechanism(cand),
                            payload=rec,
                        ),
                    )

                    if verbose and (
                        len(records) <= 12
                        or rec.trainable
                        or (rec.feasible and rec.joint_speedup >= 1.00)
                        or len(records) % 15 == 0
                    ):
                        elapsed = time.perf_counter() - t_start
                        flag = "TRAIN" if rec.trainable else ("FEAS " if rec.feasible else "skip ")
                        ml = f"dLoss={rec.micro_loss_delta:+.3f}" if rec.micro_loss_delta is not None else "dLoss=--"
                        print(
                            f"[fp8-joint-cbean] #{len(records):03d} ({elapsed:6.1f}s) [{flag}] "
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
                f"\n[fp8-joint-cbean] Done in {payload['elapsed_s']:.1f}s: "
                f"{payload['n_evaluated']} evals, {payload['n_feasible']} feasible, "
                f"{payload['n_trainable']} trainable, {len(pf)} Pareto points, {n_failed} failed",
                flush=True,
            )
            for i, p in enumerate(pf):
                ml = f"dLoss={p['micro_loss_delta']:+.3f}" if p["micro_loss_delta"] is not None else ""
                tr = "TRAIN" if p["trainable"] else "FEAS"
                print(
                    f"  P{i:02d} [{tr}] tri={p['joint_speedup']:5.2f}x ({p['effective_tflops']:5.1f} eff-TF) "
                    f"max_rmse={p['max_leg_rel_rmse']:.4f} min_cos={p['min_leg_cosine']:.4f} {ml:12s} | {p['desc']}",
                    flush=True,
                )
        return payload
