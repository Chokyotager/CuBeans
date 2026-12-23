"""Bean v0.5.2 Sparse / View / Tile-Skip / Sub-K-Skip `.bean` Templates (`gemm/sparse_evo/templates.py`).

Generates pure-Bean v0.5.2 programs exploiting:
  1. Hoisted output-tile `if` skipping:
     - Affine bands (`m >= n`, `m <= n`, `m - n <= band && n - m <= band`)
     - Row-energy CTA `__syncthreads_or` ballot skipping (`let e_m = RowE[m]; if e_m > thresh`)
     - 2D tile block-mask CTA ballot skipping (`BM[clamp_idx(m / 16, MB), clamp_idx(n / 16, NB)] != 0`)
  2. Explicit sub-K skipping:
     - Strided/bounded `SliceRange` (`lo..hi:stride`)
     - Explicit `mask(KMask[:] != 0, A[m, :], absent)` K-tile skipping
  3. Fused Global->SMEM operand views (`f8e4m3`/`f8e5m2`/`i8`, `clamp`, linear K-folds, `1xBK` `block_scale`)
  4. Single-CTA fused multi-branch bulk (`i8`/`f8e4m3`/`f8e5m2`) + rank-`R` `bf16` outlier contractions
  5. Native `contract_sp24` across `bf16`, `f16`, `i8`, `f8e4m3`, `f8e5m2`
"""

from __future__ import annotations

from typing import Optional

from gemm.gp_bean import (
    synthesize_fused_multibranch_source,
    synthesize_fused_view_stage_source,
)
from cubeans.nn.sparse import build_bean_sp24_source


def make_hoisted_affine_band_gemm(
    op_name: str = "evo_affine_band_gemm",
    *,
    dtype: str = "bf16",
    mode: str = "lower_tri",  # "lower_tri" (m >= n) | "upper_tri" (m <= n) | "band"
    band: int = 128,
    fill_val: float = 0.0,
) -> str:
    """Emit a GEMM with a CTA-hoisted affine output-tile predicate (`IntervalSkip.lean`)."""
    if mode == "upper_tri":
        cond = "m <= n"
    elif mode == "band":
        cond = f"m - n <= {int(band)} && n - m <= {int(band)}"
    else:
        cond = "m >= n"
    return (
        f"bean {op_name}(A: {dtype}[M, K], B: {dtype}[N, K]) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      if {cond} {{\n"
        f"        C[m, n] := bf16(contract(A[m, :], B[n, :]^T))\n"
        f"      }} else {{\n"
        f"        C[m, n] := bf16({float(fill_val)})\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def make_hoisted_row_energy_ballot_gemm(
    op_name: str = "evo_row_energy_ballot_gemm",
    *,
    dtype: str = "bf16",
    thresh: float = 0.05,
    fill_val: float = 0.0,
) -> str:
    """Emit a GEMM with pre-contract `let e_m = RowE[m]; if e_m > thresh` CTA `__syncthreads_or` ballot skipping."""
    return (
        f"bean {op_name}(A: {dtype}[M, K], B: {dtype}[N, K], RowE: f32[M]) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      let e_m = RowE[m]\n"
        f"      if e_m > {float(thresh)} {{\n"
        f"        C[m, n] := bf16(contract(A[m, :], B[n, :]^T))\n"
        f"      }} else {{\n"
        f"        C[m, n] := bf16({float(fill_val)})\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def make_hoisted_block_mask_gemm(
    op_name: str = "evo_block_mask_gemm",
    *,
    dtype: str = "bf16",
    tile_div: int = 16,
    fill_val: float = 0.0,
) -> str:
    """Emit a GEMM with 2D tile-mask CTA `__syncthreads_or` ballot skipping."""
    td = max(1, int(tile_div))
    return (
        f"bean {op_name}(A: {dtype}[M, K], B: {dtype}[N, K], BM: i32[MB, NB]) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      if BM[clamp_idx(m / {td}, MB), clamp_idx(n / {td}, NB)] != 0 {{\n"
        f"        C[m, n] := bf16(contract(A[m, :], B[n, :]^T))\n"
        f"      }} else {{\n"
        f"        C[m, n] := bf16({float(fill_val)})\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def make_subk_slice_gemm(
    op_name: str = "evo_subk_slice_gemm",
    *,
    dtype: str = "bf16",
    lo: int = 0,
    hi: Optional[int] = None,
    stride: int = 2,
    out_scale: float = 1.0,
) -> str:
    """Emit a GEMM with explicit `SliceRange` `lo..hi:stride` sub-K skipping."""
    lo_s = str(max(0, int(lo)))
    hi_s = "K" if hi is None else str(int(hi))
    st_s = str(max(1, int(stride)))
    sl = f"{lo_s}..{hi_s}:{st_s}"
    return (
        f"bean {op_name}(A: {dtype}[M, K], B: {dtype}[N, K]) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      C[m, n] := bf16(contract(A[m, {sl}], B[n, {sl}]^T) * {float(out_scale)})\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def make_kmask_skip_gemm(
    op_name: str = "evo_kmask_skip_gemm",
    *,
    dtype: str = "bf16",
    out_scale: float = 1.0,
) -> str:
    """Emit a GEMM with explicit `mask(KMask[:] != 0, A[m, :], absent)` K-tile skipping."""
    return (
        f"bean {op_name}(A: {dtype}[M, K], B: {dtype}[N, K], KMask: i32[K]) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      C[m, n] := bf16(contract(mask(KMask[:] != 0, A[m, :], absent), B[n, :]^T) * {float(out_scale)})\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


__all__ = [
    "build_bean_sp24_source",
    "make_hoisted_affine_band_gemm",
    "make_hoisted_block_mask_gemm",
    "make_hoisted_row_energy_ballot_gemm",
    "make_kmask_skip_gemm",
    "make_subk_slice_gemm",
    "synthesize_fused_multibranch_source",
    "synthesize_fused_view_stage_source",
]
