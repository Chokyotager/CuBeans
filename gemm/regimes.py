"""Canonical GEMM shape regimes and O(1) shape router covering all `(M, N, K)` shapes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class GEMMRegime:
    """One shape regime in the generalized GEMM portfolio."""

    name: str
    description: str
    bench_shapes: Tuple[Dict[str, int], ...]
    warm_start_tags: Tuple[str, ...] = ("tc_large", "tc_med")


# Seven canonical regimes spanning the full (M, N, K) space:
# decode (M<=8), small_batch (8<M<=64), small_gemm (M,N,K<=512),
# wide_proj (N>=2K), deep_k (K>=2N), large_square (balanced large), irregular (unaligned tails).
GEMM_REGIMES: Tuple[GEMMRegime, ...] = (
    GEMMRegime(
        name="decode",
        description="Autoregressive decode / skinny M <= 8 (memory-bandwidth bound)",
        bench_shapes=(
            {"M": 1, "N": 4096, "K": 4096},
            {"M": 4, "N": 8960, "K": 1536},
            {"M": 8, "N": 1536, "K": 8960},
        ),
        warm_start_tags=("decode", "tc_small"),
    ),
    GEMMRegime(
        name="small_batch",
        description="Small batch / speculative decode 8 < M <= 64",
        bench_shapes=(
            {"M": 16, "N": 4096, "K": 4096},
            {"M": 32, "N": 8960, "K": 1536},
            {"M": 64, "N": 1536, "K": 8960},
        ),
        warm_start_tags=("tc_small", "tc_med", "decode"),
    ),
    GEMMRegime(
        name="small_gemm",
        description="Small-to-medium matrices M, N, K <= 512 (wave-quantization sensitive)",
        bench_shapes=(
            {"M": 128, "N": 256, "K": 256},
            {"M": 256, "N": 512, "K": 512},
            {"M": 512, "N": 512, "K": 512},
        ),
        warm_start_tags=("tc_small", "tc_med"),
    ),
    GEMMRegime(
        name="wide_proj",
        description="Large prefill wide projections (QKV, gate/up, LM head; N >= 2K)",
        bench_shapes=(
            {"M": 1024, "N": 8960, "K": 1536},
            {"M": 2048, "N": 8960, "K": 1536},
        ),
        warm_start_tags=("tc_large", "tc_wide"),
    ),
    GEMMRegime(
        name="deep_k",
        description="Large prefill deep-K reductions (MLP down_proj; K >= 2N)",
        bench_shapes=(
            {"M": 1024, "N": 1536, "K": 8960},
            {"M": 2048, "N": 1536, "K": 8960},
        ),
        warm_start_tags=("tc_large", "tc_deep_k"),
    ),
    GEMMRegime(
        name="large_square",
        description="Balanced large compute-bound GEMMs (M > 64, large N and K)",
        bench_shapes=(
            {"M": 1024, "N": 2048, "K": 2048},
            {"M": 2048, "N": 4096, "K": 4096},
        ),
        warm_start_tags=("tc_large", "tc_wide", "tc_med"),
    ),
    GEMMRegime(
        name="irregular",
        description="Unaligned / non-multiple-of-64 arbitrary (M, N, K) shapes",
        bench_shapes=(
            {"M": 137, "N": 509, "K": 311},
            {"M": 317, "N": 1021, "K": 773},
            {"M": 769, "N": 2053, "K": 1019},
        ),
        warm_start_tags=("tc_med", "tc_small", "irregular"),
    ),
)

REGIME_BY_NAME: Dict[str, GEMMRegime] = {r.name: r for r in GEMM_REGIMES}


def classify_shape(M: int, N: int, K: int) -> str:
    """O(1) deterministic shape router mapping ANY positive `(M, N, K)` to a canonical regime."""
    if M <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"GEMM dimensions must be positive, got M={M}, N={N}, K={K}")
    if M <= 8:
        return "decode"
    if (K & 63) != 0 or (N & 63) != 0:
        # Non-multiple-of-64 K or N routes to the irregular tail-safe champion.
        return "irregular"
    if M <= 64:
        return "small_batch"
    if M <= 512 and N <= 512 and K <= 512:
        return "small_gemm"
    if N >= 2 * K:
        return "wide_proj"
    if K >= 2 * N:
        return "deep_k"
    return "large_square"


def default_gemm_warm_starts(tags: Sequence[str] = ("tc_large", "tc_med", "tc_small", "decode")) -> List[Dict[str, Any]]:
    """Structured multi-basin GEMM warm-start schedules for PT-EMC (unknown keys/values ignored per spec)."""
    tag_set = set(tags)
    cands: List[Dict[str, Any]] = []

    if "tc_large" in tag_set or "tc_wide" in tag_set:
        cands.extend([
            # Proven 64x128 2x2-warp double-buffered swizzled TC-MMA basin
            {
                "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle2",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            # 128x128 2x4-warp high-arithmetic-intensity TC-MMA basin
            {
                "p0.tile_m": 128, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 4, "c0.pipe_stages": 2,
                "c0.frag_reuse": "mn", "p0.cta_order": "swizzle4",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            # 128x64 2x2-warp tall-tile TC-MMA basin
            {
                "p0.tile_m": 128, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3,
                "c0.frag_reuse": "mn", "p0.cta_order": "swizzle2",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            # 64x128 3-stage pipeline with tile_k=32 (great for BF16 TC-MMA)
            {
                "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 32, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle2",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
        ])

    if "tc_deep_k" in tag_set:
        cands.extend([
            {
                "p0.tile_m": 64, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3,
                "c0.frag_reuse": "mn", "p0.cta_order": "swizzle2",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 2, "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 128, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle4",
                "p1.epilogue_mode": "direct", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
        ])

    if "tc_med" in tag_set or "irregular" in tag_set:
        cands.extend([
            {
                "p0.tile_m": 64, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 32, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "mn", "p0.cta_order": "swizzle2",
                "p1.epilogue_mode": "direct", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 32, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 32, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "mn", "p0.cta_order": "row",
                "p1.epilogue_mode": "direct", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
        ])

    if "tc_small" in tag_set:
        cands.extend([
            {
                "p0.tile_m": 32, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "mn", "p0.cta_order": "row",
                "p1.epilogue_mode": "direct", "c0.split_k": 2, "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 16, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "mn", "p0.cta_order": "row",
                "p1.epilogue_mode": "direct", "c0.split_k": 4, "c0.skinny_gemv": 0,
            },
        ])

    if "decode" in tag_set:
        cands.extend([
            {
                "p0.tile_m": 16, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.split_k": 4, "c0.skinny_gemv": 1,
            },
            {
                "p0.tile_m": 16, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 4, "c0.pipe_stages": 2,
                "c0.split_k": 2, "c0.skinny_gemv": 1,
            },
            {
                "p0.tile_m": 32, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 32, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.split_k": 4, "c0.skinny_gemv": 1,
            },
        ])

    return cands
