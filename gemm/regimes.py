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


# Nine canonical regimes spanning the full (M, N, K) space:
# decode_m1 (M==1), decode (1<M<=8), small_batch (8<M<=64), small_gemm (M,N,K<=512),
# tall_skinny (M>=1024, N<=1024), wide_proj (N>=2K), deep_k (K>=2N),
# large_square (balanced large), irregular (unaligned tails).
GEMM_REGIMES: Tuple[GEMMRegime, ...] = (
    GEMMRegime(
        name="decode_m1",
        description="Single-token autoregressive decode M == 1 (pure HBM-bandwidth bound)",
        bench_shapes=(
            {"M": 1, "N": 4096, "K": 4096},
            {"M": 1, "N": 8960, "K": 1536},
            {"M": 1, "N": 1536, "K": 8960},
        ),
        warm_start_tags=("decode", "tc_small"),
    ),
    GEMMRegime(
        name="decode",
        description="Speculative / small-beam decode 2 <= M <= 8",
        bench_shapes=(
            {"M": 4, "N": 4096, "K": 4096},
            {"M": 4, "N": 8960, "K": 1536},
            {"M": 8, "N": 1536, "K": 8960},
        ),
        warm_start_tags=("decode", "tc_small"),
    ),
    GEMMRegime(
        name="small_batch",
        description="Small batch / medium decode 8 < M <= 64",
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
        name="tall_skinny",
        description="Tall-skinny matrices M >= 1024, N <= 1024 (e.g. GQA k/v projections)",
        bench_shapes=(
            {"M": 2048, "N": 256, "K": 1536},
            {"M": 2048, "N": 512, "K": 512},
            {"M": 4096, "N": 512, "K": 512},
        ),
        warm_start_tags=("tc_med", "tc_small", "tc_large"),
    ),
    GEMMRegime(
        name="wide_proj",
        description="Large prefill wide projections (QKV, gate/up, LM head; N >= 2K)",
        bench_shapes=(
            {"M": 1024, "N": 8960, "K": 1536},
            {"M": 2048, "N": 8960, "K": 1536},
            {"M": 1024, "N": 18944, "K": 3584},
        ),
        warm_start_tags=("tc_large", "tc_wide"),
    ),
    GEMMRegime(
        name="deep_k",
        description="Large prefill deep-K reductions (MLP down_proj; K >= 2N)",
        bench_shapes=(
            {"M": 1024, "N": 1536, "K": 8960},
            {"M": 2048, "N": 1536, "K": 8960},
            {"M": 1024, "N": 4096, "K": 14336},
        ),
        warm_start_tags=("tc_large", "tc_deep_k"),
    ),
    GEMMRegime(
        name="large_square",
        description="Balanced large compute-bound GEMMs (M > 64, large N and K)",
        bench_shapes=(
            {"M": 1024, "N": 2048, "K": 2048},
            {"M": 2048, "N": 2048, "K": 2048},
            {"M": 1024, "N": 6144, "K": 4096},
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
    if M == 1:
        return "decode_m1"
    if M <= 8:
        return "decode"
    if (K & 63) != 0 or (N & 63) != 0:
        # Non-multiple-of-64 K or N routes to the irregular tail-safe champion.
        return "irregular"
    if M <= 64:
        return "small_batch"
    if M <= 512 and N <= 512 and K <= 512:
        return "small_gemm"
    if M >= 1024 and N <= 1024:
        return "tall_skinny"
    if N >= 2 * K:
        return "wide_proj"
    if K >= 2 * N:
        return "deep_k"
    return "large_square"


ROUTER_FEATURE_NAMES: Tuple[str, ...] = (
    "M",
    "N",
    "K",
    "M_x_N",
    "N_over_K",
    "K_over_N",
    "K_mod64_zero",
    "N_mod64_zero",
    "M_x_N_x_K",
)


def extract_shape_features(M: int, N: int, K: int) -> Tuple[float, ...]:
    """Fast pure-Python feature vector for regret-minimizing shape router tree."""
    return (
        float(M),
        float(N),
        float(K),
        float(M * N),
        float(N) / float(max(1, K)),
        float(K) / float(max(1, N)),
        1.0 if (K & 63) == 0 else 0.0,
        1.0 if (N & 63) == 0 else 0.0,
        float(M * N * K),
    )


def fit_router_tree(
    samples: Sequence[Tuple[int, int, int, Dict[str, float]]],
    *,
    max_depth: int = 4,
    min_leaf: int = 1,
) -> Dict[str, Any]:
    """Fit a zero-dependency regret-minimizing binary decision tree over `(M, N, K)` -> `kernel_id`.

    Each sample is `(M, N, K, {kernel_id: latency_ms})`. Every split chooses `(feature, threshold)`
    directly minimizing total GPU latency regret `sum(ms[chosen] - min(ms))` across all shapes!
    """
    if not samples:
        raise ValueError("Cannot fit router tree on empty samples")

    kernel_ids = sorted(samples[0][3].keys())
    rows = [(extract_shape_features(m, n, k), timings) for m, n, k, timings in samples]

    def _best_leaf(subset: List[Tuple[Tuple[float, ...], Dict[str, float]]]) -> Tuple[str, float]:
        best_kid = kernel_ids[0]
        best_cost = float("inf")
        for kid in kernel_ids:
            # Relative + absolute latency objective so both small (0.02ms) and large (1.5ms) GEMMs matter!
            cost = 0.0
            for _feats, tm in subset:
                mn = min(tm.values())
                v = tm.get(kid, float("inf"))
                cost += (v - mn) + 0.05 * ((v / max(mn, 1e-6)) - 1.0)
            if cost < best_cost:
                best_cost = cost
                best_kid = kid
        return best_kid, best_cost

    def _build(subset: List[Tuple[Tuple[float, ...], Dict[str, float]]], depth: int) -> Dict[str, Any]:
        leaf_kid, leaf_cost = _best_leaf(subset)
        if depth >= max_depth or len(subset) < 2 * min_leaf or leaf_cost <= 1e-9:
            return {"leaf": leaf_kid}

        best_gain = 1e-7
        best_split: Optional[Tuple[int, float, List, List]] = None
        n_feat = len(ROUTER_FEATURE_NAMES)

        for fi in range(n_feat):
            vals = sorted({r[0][fi] for r in subset})
            if len(vals) < 2:
                continue
            for vi in range(len(vals) - 1):
                thr = 0.5 * (vals[vi] + vals[vi + 1])
                left = [r for r in subset if r[0][fi] <= thr]
                right = [r for r in subset if r[0][fi] > thr]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                _, lc = _best_leaf(left)
                _, rc = _best_leaf(right)
                gain = leaf_cost - (lc + rc)
                if gain > best_gain:
                    best_gain = gain
                    best_split = (fi, thr, left, right)

        if best_split is None:
            return {"leaf": leaf_kid}

        fi, thr, left, right = best_split
        l_node = _build(left, depth + 1)
        r_node = _build(right, depth + 1)
        if l_node == r_node:
            return l_node
        return {
            "feature_idx": fi,
            "feature": ROUTER_FEATURE_NAMES[fi],
            "threshold": round(float(thr), 6),
            "left": l_node,
            "right": r_node,
        }

    return _build(rows, 0)


def eval_router_tree(tree: Dict[str, Any], M: int, N: int, K: int) -> str:
    """Evaluate a serialized router decision tree in O(depth) pure Python (<0.4us)."""
    feats = extract_shape_features(M, N, K)
    node = tree
    while "leaf" not in node:
        if feats[int(node["feature_idx"])] <= float(node["threshold"]):
            node = node["left"]
        else:
            node = node["right"]
    return str(node["leaf"])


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
            # 128x128 2x4-warp high-arithmetic-intensity TC-MMA basin (persistent + reg_pack + pipe_stages=3!)
            {
                "p0.tile_m": 128, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 4, "c0.pipe_stages": 3,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle4",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 128, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 4, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "mn", "p0.cta_order": "persistent",
                "p1.epilogue_mode": "reg_pack", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            # 64x128 3-stage pipeline with tile_k=128 (high K-reuse for FP8) + persistent
            {
                "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 128, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle4",
                "p1.epilogue_mode": "reg_pack", "c0.split_k": 1, "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 4,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3,
                "c0.frag_reuse": "nm", "p0.cta_order": "persistent",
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
                "c0.tile_k": 128, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle2",
                "p1.epilogue_mode": "smem_vec", "c0.split_k": 2, "c0.split_k_mode": "workspace", "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 128, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.frag_reuse": "nm", "p0.cta_order": "swizzle4",
                "p1.epilogue_mode": "reg_pack", "c0.split_k": 2, "c0.split_k_mode": "workspace", "c0.skinny_gemv": 0,
            },
            {
                "p0.tile_m": 128, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 4,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3,
                "c0.frag_reuse": "nm", "p0.cta_order": "persistent",
                "p1.epilogue_mode": "reg_pack", "c0.split_k": 1, "c0.skinny_gemv": 0,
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
                "p0.tile_m": 8, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 128, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.split_k": 8, "c0.split_k_mode": "workspace", "c0.skinny_gemv": 1,
            },
            {
                "p0.tile_m": 16, "p1.tile_n": 64, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 2, "c0.pipe_stages": 2,
                "c0.split_k": 4, "c0.split_k_mode": "workspace", "c0.skinny_gemv": 1,
            },
            {
                "p0.tile_m": 16, "p1.tile_n": 128, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 2,
                "p0.warps_m": 1, "p1.warps_n": 4, "c0.pipe_stages": 2,
                "c0.split_k": 2, "c0.split_k_mode": "workspace", "c0.skinny_gemv": 1,
            },
            {
                "p0.tile_m": 32, "p1.tile_n": 32, "c0.mma_mode": "tc_mma",
                "c0.tile_k": 64, "c0.swz_B": 5, "c0.unroll": 1,
                "p0.warps_m": 1, "p1.warps_n": 4, "c0.pipe_stages": 2,
                "c0.split_k": 4, "c0.split_k_mode": "workspace", "c0.skinny_gemv": 0,
            },
        ])

    return cands
