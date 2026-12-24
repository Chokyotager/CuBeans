"""Evolvable Pure-Bean Sparse GEMM Genomes (`gemm/sparse_evo/genome.py`).

Defines an open-ended, compositional genome representation for **dynamic BF16 -> BF16
sparse / compute-packed GEMM kernels** compiled 100% through upstream Bean (zero
handwritten CUDA):
  - `BeanScheduleGene`: Open co-evolved Bean TC-MMA CUDA schedule parameters
    (`mma_mode`, `mma_shape`, `smem_prec`, `tile_m/n/k`, `warps_m/n`, `pipe_stages`,
    `swz_B`, `cta_order`, `epilogue_mode`, `split_k`, `unroll`, `frag_reuse`).
  - `SparseBranchGene`: A single pure-Bean computational branch specifying:
      * sparsity / FLOP-packing mechanism (`k_fold`, `k_energy`, `k_stride`,
        `block_diag`, `m_gather`, `dense_pack`),
      * internal precision (`bf16`, `f8e4m3`, `i8`),
      * dynamic quantization clipping & variance-bias shrinkage scaling,
      * AST epilogue nonlinearity (`linear`, `soft_shrink`),
      * co-evolved `BeanScheduleGene`.
  - `SparseGEMMGenome`: Multi-branch additive `.bean` program (`1` or `2` branches,
    e.g. a fast folded/block-sparse base branch + a dynamic top-K heavy-hitter
    branch) combined with pure-Bean residual epilogue kernels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import random
from typing import Any, Dict, List, Optional, Tuple


MECHANISMS = (
    "k_fold",       # CountSketch / sign-hash K-folding: packs F logical K-ops per physical FLOP
    "k_energy",     # Dynamic A*B column/block energy Top-K selection + fused gather+quant+TC-MMA
    "k_stride",     # Zero-overhead rotating/strided unbiased K-subset + fused gather+quant+TC-MMA
    "block_diag",   # 3D batched block-diagonal group packing (G groups -> Gx FLOP reduction)
    "m_gather",     # Bean P1-5 gather-indexed + predicated scatter-write row/token sparsity
    "dense_pack",   # Full-K pure-Bean dynamic precision packing (BF16 -> F8/I8/BF16 -> BF16)
)

COMPUTE_DTYPES = ("bf16", "f8e4m3", "i8")
K_KEEP_CHOICES = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75)
M_KEEP_CHOICES = (0.25, 0.5, 0.75)
FOLD_FACTORS = (2, 4)
GROUP_CHOICES = (2, 4, 8)
K_BLOCK_CHOICES = (1, 8, 16, 32, 64)
SAMPLE_ROW_CHOICES = (16, 32, 64)
QUANT_CLIP_CHOICES = (0.75, 0.85, 0.95, 1.0)
SCALE_MODES = ("unbiased", "damped_09", "damped_08", "damped_07", "boost_105")
EPILOGUE_MODES = ("linear", "soft_shrink")
SHRINK_THRESH_CHOICES = (0.0, 1e-4, 5e-4, 2e-3, 1e-2)
M_SELECTORS = ("energy_topk", "rotating")


def scale_mode_multiplier(mode: str) -> float:
    return {
        "unbiased": 1.0,
        "damped_09": 0.90,
        "damped_08": 0.80,
        "damped_07": 0.70,
        "boost_105": 1.05,
    }.get(mode, 1.0)


@dataclass(frozen=True)
class BeanScheduleGene:
    """Open Bean CUDA TC-MMA schedule gene."""

    mma_mode: str = "tc_mma"           # "tc_mma" | "fma"
    mma_shape: str = "m16n8k16"        # "m16n8k16" | "m16n8k8" (BF16 only)
    smem_prec: str = "native"          # "native" | "f32" (BF16 only)
    tile_m: int = 128                  # 32 | 64 | 128
    tile_n: int = 128                  # 32 | 64 | 128
    tile_k: int = 32                   # 16 | 32 | 64
    warps_m: int = 2                   # 1 | 2 | 4
    warps_n: int = 2                   # 1 | 2 | 4
    pipe_stages: int = 2               # 1 | 2 | 3
    swz_B: int = 3                     # 0 | 2 | 3 | 4 | 5
    cta_order: str = "swizzle8"        # "row" | "swizzle2" | "swizzle4" | "swizzle8" | "persistent"
    epilogue_mode: str = "direct"      # "direct" | "smem_vec" | "reg_pack"
    split_k: int = 1                   # 1 | 2 | 4 | 8
    unroll: int = 1                    # 1 | 2 | 4
    frag_reuse: str = "mn"             # "mn" | "nm"

    @classmethod
    def default_for(cls, dtype: str, *, gathered: bool = False) -> "BeanScheduleGene":
        if dtype in ("f8e4m3", "i8"):
            return cls(
                mma_mode="tc_mma",
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warps_m=2,
                warps_n=2,
                pipe_stages=2 if gathered else 3,
                swz_B=3,
                cta_order="swizzle8",
            )
        return cls(
            mma_mode="tc_mma",
            mma_shape="m16n8k16",
            smem_prec="native",
            tile_m=128,
            tile_n=128,
            tile_k=32,
            warps_m=2,
            warps_n=2,
            pipe_stages=2 if gathered else 3,
            swz_B=3,
            cta_order="swizzle8",
        )

    @classmethod
    def random(cls, rng: random.Random, dtype: str, *, gathered: bool = False) -> "BeanScheduleGene":
        is_8b = dtype in ("f8e4m3", "i8")
        tile_m = rng.choice((64, 128))
        tile_n = rng.choice((64, 128))
        tile_k = rng.choice((32, 64)) if is_8b else rng.choice((16, 32))
        warps_m, warps_n = rng.choice(((2, 2), (4, 2), (2, 4), (1, 4), (4, 1)))
        max_stages = 2 if (gathered or (tile_m == 128 and tile_n == 128 and tile_k == 64 and not is_8b)) else 3
        pipe_stages = rng.choice(tuple(range(1, max_stages + 1)))
        return cls(
            mma_mode="tc_mma" if rng.random() < 0.95 else "fma",
            mma_shape="m16n8k16" if rng.random() < 0.9 else "m16n8k8",
            smem_prec="native",
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warps_m=warps_m,
            warps_n=warps_n,
            pipe_stages=pipe_stages,
            swz_B=rng.choice((0, 2, 3, 4, 5)),
            cta_order=rng.choice(("row", "swizzle2", "swizzle4", "swizzle8", "persistent")),
            epilogue_mode=rng.choice(("direct", "smem_vec", "reg_pack")),
            split_k=1 if gathered else rng.choice((1, 1, 1, 2)),
            unroll=rng.choice((1, 2)),
            frag_reuse=rng.choice(("mn", "nm")),
        )

    def mutate(self, rng: random.Random, dtype: str, *, gathered: bool = False) -> "BeanScheduleGene":
        d = asdict(self)
        is_8b = dtype in ("f8e4m3", "i8")
        k = rng.choice([
            "tile_m", "tile_n", "tile_k", "warps", "pipe_stages",
            "swz_B", "cta_order", "epilogue_mode", "split_k", "unroll", "frag_reuse",
        ])
        if k == "tile_m":
            d["tile_m"] = rng.choice((32, 64, 128))
        elif k == "tile_n":
            d["tile_n"] = rng.choice((32, 64, 128))
        elif k == "tile_k":
            d["tile_k"] = rng.choice((32, 64)) if is_8b else rng.choice((16, 32))
        elif k == "warps":
            d["warps_m"], d["warps_n"] = rng.choice(((2, 2), (4, 2), (2, 4), (1, 4), (4, 1), (2, 1), (1, 2)))
        elif k == "pipe_stages":
            d["pipe_stages"] = rng.choice((1, 2) if gathered else (1, 2, 3))
        elif k == "swz_B":
            d["swz_B"] = rng.choice((0, 2, 3, 4, 5))
        elif k == "cta_order":
            d["cta_order"] = rng.choice(("row", "swizzle2", "swizzle4", "swizzle8", "persistent"))
        elif k == "epilogue_mode":
            d["epilogue_mode"] = rng.choice(("direct", "smem_vec", "reg_pack"))
        elif k == "split_k":
            d["split_k"] = 1 if gathered else rng.choice((1, 1, 2, 4))
        elif k == "unroll":
            d["unroll"] = rng.choice((1, 2, 4))
        elif k == "frag_reuse":
            d["frag_reuse"] = rng.choice(("mn", "nm"))
        return BeanScheduleGene(**d)

    def to_overrides(self, dtype: str, *, gathered: bool = False) -> Dict[str, Any]:
        """Convert to Bean `schedule_overrides` dict compatible with `compile_kernel`."""
        is_8b = dtype in ("f8e4m3", "i8")
        tk = self.tile_k
        if is_8b and tk < 32:
            tk = 32
        if (not is_8b) and tk > 32:
            tk = 32
        stages = min(self.pipe_stages, 2) if gathered else self.pipe_stages
        # Keep SMEM within Ada 99 KiB opt-in limit for safety
        elem_b = 1 if is_8b else 2
        est_smem = (self.tile_m + self.tile_n) * tk * elem_b * stages
        while est_smem > 90000 and stages > 1:
            stages -= 1
            est_smem = (self.tile_m + self.tile_n) * tk * elem_b * stages
        ov: Dict[str, Any] = {
            "mma_mode": self.mma_mode,
            "tile_m": self.tile_m,
            "tile_n": self.tile_n,
            "tile_k": tk,
            "warps_m": self.warps_m,
            "warps_n": self.warps_n,
            "pipe_stages": stages,
            "swz_B": self.swz_B,
            "cta_order": self.cta_order,
            "unroll": self.unroll,
            "frag_reuse": self.frag_reuse,
        }
        if not gathered:
            ov["epilogue_mode"] = self.epilogue_mode
            if self.split_k > 1:
                ov["split_k"] = self.split_k
        if not is_8b:
            ov["mma_shape"] = self.mma_shape
            ov["smem_prec"] = self.smem_prec
        return ov


@dataclass(frozen=True)
class SparseBranchGene:
    """Single pure-Bean sparse / compute-packing branch."""

    mechanism: str = "k_fold"
    compute_dtype: str = "f8e4m3"
    fold_factor: int = 2                # Used by k_fold (2 | 4) and block_diag (1 | 2)
    k_keep: float = 0.5                 # Used by k_energy / k_stride
    k_block: int = 16                   # Block granularity for k_energy / k_stride
    groups: int = 4                     # Used by block_diag (2 | 4 | 8)
    m_keep: float = 0.5                 # Used by m_gather (0.25 | 0.5 | 0.75)
    m_selector: str = "energy_topk"     # Used by m_gather ("energy_topk" | "rotating")
    sample_rows: int = 32               # Sample count for dynamic pure-Bean energy scoring
    quant_clip: float = 1.0             # Outlier clip multiplier in [0.75 .. 1.0]
    scale_mode: str = "unbiased"        # "unbiased" | "damped_09" | ...
    epilogue_mode: str = "linear"       # "linear" | "soft_shrink"
    shrink_thresh: float = 0.0          # Noise-floor threshold when epilogue_mode == "soft_shrink"
    seed: int = 17                      # Deterministic hash/sign seed for k_fold / block_diag
    schedule: BeanScheduleGene = field(default_factory=BeanScheduleGene)

    def theoretical_flop_ratio(self) -> float:
        """Physical MMA FLOPs relative to dense BF16 (ignoring 8-bit 2x/4x hardware rate)."""
        if self.mechanism == "k_fold":
            return 1.0 / max(1, self.fold_factor)
        if self.mechanism in ("k_energy", "k_stride"):
            return float(self.k_keep)
        if self.mechanism == "block_diag":
            return 1.0 / max(1, self.groups * max(1, self.fold_factor))
        if self.mechanism == "m_gather":
            return float(self.m_keep)
        return 1.0

    def ops_per_bf16_flop(self) -> float:
        """Logical BF16 MACs packed per physical Tensor Core cycle-equivalent op."""
        dt_mult = 2.0 if self.compute_dtype == "f8e4m3" else (4.0 if self.compute_dtype == "i8" else 1.0)
        return dt_mult / max(self.theoretical_flop_ratio(), 1e-6)

    def short_desc(self) -> str:
        dt = self.compute_dtype
        sc = "" if self.scale_mode == "unbiased" else f",{self.scale_mode}"
        cl = "" if self.quant_clip >= 0.999 else f",clip={self.quant_clip:.2f}"
        ep = "" if self.epilogue_mode == "linear" else f",shr={self.shrink_thresh:.0e}"
        tile = f"t{self.schedule.tile_m}x{self.schedule.tile_n}x{self.schedule.tile_k}"
        if self.mechanism == "k_fold":
            return f"kFold{self.fold_factor}x[{dt}]({tile}{cl}{sc}{ep})"
        if self.mechanism == "k_energy":
            return f"kTopE[{dt}](k={self.k_keep*100:.0f}%,b={self.k_block},s={self.sample_rows},{tile}{cl}{sc}{ep})"
        if self.mechanism == "k_stride":
            return f"kStrd[{dt}](k={self.k_keep*100:.0f}%,b={self.k_block},{tile}{cl}{sc}{ep})"
        if self.mechanism == "block_diag":
            ff = f",f={self.fold_factor}x" if self.fold_factor > 1 else ""
            return f"blkDiag[{dt}](G={self.groups}{ff},{tile}{cl}{sc}{ep})"
        if self.mechanism == "m_gather":
            return f"mGath[{dt}](m={self.m_keep*100:.0f}%,{self.m_selector},{tile}{sc})"
        return f"dense[{dt}]({tile}{cl}{sc}{ep})"

    @classmethod
    def random(cls, rng: random.Random, *, allowed_mechanisms: Optional[Tuple[str, ...]] = None) -> "SparseBranchGene":
        mech = rng.choice(allowed_mechanisms or MECHANISMS)
        # Note: Bean P1-5 gather-indexed TC-MMA works natively in bf16 (and f8/i8 via direct gather)
        dt = "bf16" if mech == "m_gather" else rng.choice(COMPUTE_DTYPES)
        fold = rng.choice(FOLD_FACTORS) if mech == "k_fold" else (rng.choice((1, 2)) if mech == "block_diag" else 1)
        ep = rng.choice(EPILOGUE_MODES) if rng.random() < 0.25 else "linear"
        thr = rng.choice(SHRINK_THRESH_CHOICES[1:]) if ep == "soft_shrink" else 0.0
        return cls(
            mechanism=mech,
            compute_dtype=dt,
            fold_factor=fold,
            k_keep=rng.choice(K_KEEP_CHOICES),
            k_block=rng.choice(K_BLOCK_CHOICES),
            groups=rng.choice(GROUP_CHOICES),
            m_keep=rng.choice(M_KEEP_CHOICES),
            m_selector=rng.choice(M_SELECTORS),
            sample_rows=rng.choice(SAMPLE_ROW_CHOICES),
            quant_clip=rng.choice(QUANT_CLIP_CHOICES) if dt != "bf16" else 1.0,
            scale_mode=rng.choice(SCALE_MODES),
            epilogue_mode=ep,
            shrink_thresh=thr,
            seed=rng.randint(1, 9999),
            schedule=BeanScheduleGene.random(rng, dt, gathered=(mech == "m_gather")),
        )

    def mutate(self, rng: random.Random) -> "SparseBranchGene":
        d = asdict(self)
        d.pop("schedule")
        sched = self.schedule
        field_choice = rng.choice([
            "mechanism", "compute_dtype", "fold_factor", "k_keep", "k_block",
            "groups", "m_keep", "m_selector", "sample_rows", "quant_clip",
            "scale_mode", "epilogue", "seed", "schedule", "schedule",
        ])
        if field_choice == "mechanism":
            d["mechanism"] = rng.choice(MECHANISMS)
            if d["mechanism"] == "m_gather":
                d["compute_dtype"] = "bf16"
            if d["mechanism"] == "k_fold" and d["fold_factor"] < 2:
                d["fold_factor"] = rng.choice(FOLD_FACTORS)
        elif field_choice == "compute_dtype":
            d["compute_dtype"] = "bf16" if d["mechanism"] == "m_gather" else rng.choice(COMPUTE_DTYPES)
            sched = BeanScheduleGene.default_for(d["compute_dtype"], gathered=(d["mechanism"] == "m_gather"))
        elif field_choice == "fold_factor":
            d["fold_factor"] = rng.choice(FOLD_FACTORS) if d["mechanism"] == "k_fold" else rng.choice((1, 2))
        elif field_choice == "k_keep":
            d["k_keep"] = rng.choice(K_KEEP_CHOICES)
        elif field_choice == "k_block":
            d["k_block"] = rng.choice(K_BLOCK_CHOICES)
        elif field_choice == "groups":
            d["groups"] = rng.choice(GROUP_CHOICES)
        elif field_choice == "m_keep":
            d["m_keep"] = rng.choice(M_KEEP_CHOICES)
        elif field_choice == "m_selector":
            d["m_selector"] = rng.choice(M_SELECTORS)
        elif field_choice == "sample_rows":
            d["sample_rows"] = rng.choice(SAMPLE_ROW_CHOICES)
        elif field_choice == "quant_clip":
            d["quant_clip"] = rng.choice(QUANT_CLIP_CHOICES)
        elif field_choice == "scale_mode":
            d["scale_mode"] = rng.choice(SCALE_MODES)
        elif field_choice == "epilogue":
            d["epilogue_mode"] = rng.choice(EPILOGUE_MODES)
            d["shrink_thresh"] = rng.choice(SHRINK_THRESH_CHOICES[1:]) if d["epilogue_mode"] == "soft_shrink" else 0.0
        elif field_choice == "seed":
            d["seed"] = rng.randint(1, 9999)
        elif field_choice == "schedule":
            sched = sched.mutate(rng, d["compute_dtype"], gathered=(d["mechanism"] == "m_gather"))
        return SparseBranchGene(**d, schedule=sched)


@dataclass(frozen=True)
class SparseGEMMGenome:
    """Compositional multi-branch pure-Bean sparse BF16 -> BF16 GEMM genome."""

    branches: Tuple[SparseBranchGene, ...]
    branch_weights: Tuple[float, ...] = (1.0,)
    post_shrink: float = 0.0

    def __post_init__(self) -> None:
        if not self.branches:
            raise ValueError("SparseGEMMGenome requires at least 1 branch")
        if len(self.branch_weights) != len(self.branches):
            object.__setattr__(self, "branch_weights", tuple(1.0 / len(self.branches) for _ in self.branches))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branches": [asdict(b) for b in self.branches],
            "branch_weights": list(self.branch_weights),
            "post_shrink": float(self.post_shrink),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SparseGEMMGenome":
        branches = []
        for bd in d["branches"]:
            bd_copy = dict(bd)
            sched_d = bd_copy.pop("schedule", {})
            branches.append(SparseBranchGene(**bd_copy, schedule=BeanScheduleGene(**sched_d)))
        return cls(
            branches=tuple(branches),
            branch_weights=tuple(float(w) for w in d.get("branch_weights", [1.0] * len(branches))),
            post_shrink=float(d.get("post_shrink", 0.0)),
        )

    def canonical_dict(self) -> Dict[str, Any]:
        """Normalized dict for deduplication (strips irrelevant fields per mechanism)."""
        out_b = []
        for b in self.branches:
            item: Dict[str, Any] = {
                "mechanism": b.mechanism,
                "compute_dtype": b.compute_dtype,
                "scale_mode": b.scale_mode,
                "epilogue_mode": b.epilogue_mode,
                "shrink_thresh": round(b.shrink_thresh, 6) if b.epilogue_mode == "soft_shrink" else 0.0,
                "quant_clip": round(b.quant_clip, 2) if b.compute_dtype != "bf16" else 1.0,
                "schedule": asdict(b.schedule),
            }
            if b.mechanism == "k_fold":
                item["fold_factor"] = b.fold_factor
                item["seed"] = b.seed % 16
            elif b.mechanism == "k_energy":
                item["k_keep"] = round(b.k_keep, 3)
                item["k_block"] = b.k_block
                item["sample_rows"] = b.sample_rows
            elif b.mechanism == "k_stride":
                item["k_keep"] = round(b.k_keep, 3)
                item["k_block"] = b.k_block
            elif b.mechanism == "block_diag":
                item["groups"] = b.groups
                item["fold_factor"] = b.fold_factor
            elif b.mechanism == "m_gather":
                item["m_keep"] = round(b.m_keep, 3)
                item["m_selector"] = b.m_selector
                item["sample_rows"] = b.sample_rows
            out_b.append(item)
        return {
            "branches": out_b,
            "branch_weights": [round(w, 2) for w in self.branch_weights],
            "post_shrink": round(self.post_shrink, 6),
        }

    def fingerprint(self) -> str:
        raw = json.dumps(self.canonical_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def short_desc(self) -> str:
        if len(self.branches) == 1:
            return self.branches[0].short_desc()
        parts = [f"{w:.2f}*{b.short_desc()}" for w, b in zip(self.branch_weights, self.branches)]
        ps = f" [shr={self.post_shrink:.0e}]" if self.post_shrink > 0 else ""
        return " + ".join(parts) + ps

    def ops_per_bf16_flop(self) -> float:
        inv = sum(1.0 / max(b.ops_per_bf16_flop(), 1e-6) for b in self.branches)
        return 1.0 / max(inv, 1e-6)

    @classmethod
    def random(cls, rng: random.Random, *, allow_multi_branch: bool = True) -> "SparseGEMMGenome":
        if allow_multi_branch and rng.random() < 0.25:
            b0 = SparseBranchGene.random(rng, allowed_mechanisms=("k_fold", "k_energy", "k_stride", "block_diag"))
            b1 = SparseBranchGene.random(rng, allowed_mechanisms=("k_energy", "k_fold", "k_stride"))
            w0 = rng.choice((0.5, 0.6, 0.7, 0.75, 0.8))
            return cls(
                branches=(b0, b1),
                branch_weights=(w0, round(1.0 - w0, 2)),
                post_shrink=rng.choice((0.0, 0.0, 1e-4, 5e-4)),
            )
        return cls(branches=(SparseBranchGene.random(rng),), branch_weights=(1.0,), post_shrink=0.0)

    def mutate(self, rng: random.Random, *, allow_multi_branch: bool = True) -> "SparseGEMMGenome":
        u = rng.random()
        if allow_multi_branch and len(self.branches) == 1 and u < 0.14:
            # Split/add a complementary sparse branch (e.g. heavy-hitter K-energy or second fold!)
            b1 = SparseBranchGene.random(rng, allowed_mechanisms=("k_energy", "k_fold", "k_stride"))
            w0 = rng.choice((0.5, 0.65, 0.75))
            return SparseGEMMGenome(
                branches=(self.branches[0], b1),
                branch_weights=(w0, round(1.0 - w0, 2)),
                post_shrink=self.post_shrink,
            )
        if len(self.branches) == 2 and u < 0.12:
            # Prune back to single branch
            keep = rng.choice((0, 1))
            return SparseGEMMGenome(branches=(self.branches[keep],), branch_weights=(1.0,), post_shrink=0.0)
        if len(self.branches) == 2 and u < 0.28:
            # Mutate branch blend weights or post_shrink
            w0 = rng.choice((0.25, 0.35, 0.5, 0.65, 0.75, 0.85))
            return SparseGEMMGenome(
                branches=self.branches,
                branch_weights=(w0, round(1.0 - w0, 2)),
                post_shrink=rng.choice((0.0, 0.0, 1e-4, 5e-4, 2e-3)),
            )
        # Mutate one of the branches
        idx = rng.randrange(len(self.branches))
        new_b = list(self.branches)
        new_b[idx] = new_b[idx].mutate(rng)
        return SparseGEMMGenome(
            branches=tuple(new_b),
            branch_weights=self.branch_weights,
            post_shrink=self.post_shrink,
        )

    @classmethod
    def crossover(cls, a: "SparseGEMMGenome", b: "SparseGEMMGenome", rng: random.Random) -> "SparseGEMMGenome":
        if len(a.branches) == 1 and len(b.branches) == 1:
            ba, bb = a.branches[0], b.branches[0]
            if ba.mechanism == bb.mechanism and rng.random() < 0.6:
                da, db = asdict(ba), asdict(bb)
                sa, sb = da.pop("schedule"), db.pop("schedule")
                merged = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in da}
                if merged["mechanism"] == "m_gather":
                    merged["compute_dtype"] = "bf16"
                s_merged = {k: (sa[k] if rng.random() < 0.5 else sb[k]) for k in sa}
                return cls(
                    branches=(SparseBranchGene(**merged, schedule=BeanScheduleGene(**s_merged)),),
                    branch_weights=(1.0,),
                )
            # Compose two distinct single branches into a 2-branch ensemble!
            if rng.random() < 0.5:
                return cls(branches=(ba, bb), branch_weights=(0.5, 0.5))
            return cls(branches=(rng.choice((ba, bb)),), branch_weights=(1.0,))
        # Multi-branch crossover: mix branches from both parents
        pool = list(a.branches) + list(b.branches)
        rng.shuffle(pool)
        n_b = rng.choice((1, 2))
        chosen = tuple(pool[:n_b])
        weights = (1.0,) if n_b == 1 else (0.5, 0.5)
        return cls(branches=chosen, branch_weights=weights)


def seed_population() -> List[SparseGEMMGenome]:
    """Diverse initial seeds spanning all pure-Bean sparsity & packing families."""
    return [
        # 1. Pure-Bean dense baselines (BF16, F8, I8)
        SparseGEMMGenome((SparseBranchGene(mechanism="dense_pack", compute_dtype="bf16", schedule=BeanScheduleGene.default_for("bf16")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="dense_pack", compute_dtype="f8e4m3", schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="dense_pack", compute_dtype="i8", schedule=BeanScheduleGene.default_for("i8")),)),
        # 2. K-Fold CountSketch packing (2x and 4x logical K ops packed into 1 physical MMA FLOP!)
        SparseGEMMGenome((SparseBranchGene(mechanism="k_fold", compute_dtype="bf16", fold_factor=2, schedule=BeanScheduleGene.default_for("bf16")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_fold", compute_dtype="f8e4m3", fold_factor=2, schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_fold", compute_dtype="i8", fold_factor=2, schedule=BeanScheduleGene.default_for("i8")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_fold", compute_dtype="f8e4m3", fold_factor=4, schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_fold", compute_dtype="i8", fold_factor=4, schedule=BeanScheduleGene.default_for("i8")),)),
        # 3. Dynamic A*B Energy Top-K sparsity (keeps highest-energy K channels/blocks on-the-fly!)
        SparseGEMMGenome((SparseBranchGene(mechanism="k_energy", compute_dtype="bf16", k_keep=0.5, k_block=16, sample_rows=32, schedule=BeanScheduleGene.default_for("bf16")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_energy", compute_dtype="f8e4m3", k_keep=0.5, k_block=16, sample_rows=32, schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_energy", compute_dtype="i8", k_keep=0.5, k_block=16, sample_rows=32, schedule=BeanScheduleGene.default_for("i8")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_energy", compute_dtype="f8e4m3", k_keep=0.25, k_block=32, sample_rows=32, schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_energy", compute_dtype="i8", k_keep=0.25, k_block=16, sample_rows=32, schedule=BeanScheduleGene.default_for("i8")),)),
        # 4. Zero-overhead rotating/strided K-sparsity
        SparseGEMMGenome((SparseBranchGene(mechanism="k_stride", compute_dtype="f8e4m3", k_keep=0.5, k_block=32, schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="k_stride", compute_dtype="i8", k_keep=0.25, k_block=32, schedule=BeanScheduleGene.default_for("i8")),)),
        # 5. Block-Diagonal 3D batched packing
        SparseGEMMGenome((SparseBranchGene(mechanism="block_diag", compute_dtype="bf16", groups=2, fold_factor=1, schedule=BeanScheduleGene.default_for("bf16")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="block_diag", compute_dtype="f8e4m3", groups=4, fold_factor=1, schedule=BeanScheduleGene.default_for("f8e4m3")),)),
        SparseGEMMGenome((SparseBranchGene(mechanism="block_diag", compute_dtype="i8", groups=4, fold_factor=1, schedule=BeanScheduleGene.default_for("i8")),)),
        # 6. Bean P1-5 Gather-Indexed + Predicated Scatter-Write row sparsity
        SparseGEMMGenome((SparseBranchGene(mechanism="m_gather", compute_dtype="bf16", m_keep=0.5, m_selector="energy_topk", schedule=BeanScheduleGene.default_for("bf16", gathered=True)),)),
        # 7. Multi-branch hybrid: 2x K-Fold F8 + 25% Top-Energy BF16/I8 stabilizer!
        SparseGEMMGenome(
            branches=(
                SparseBranchGene(mechanism="k_fold", compute_dtype="f8e4m3", fold_factor=2, seed=11, schedule=BeanScheduleGene.default_for("f8e4m3")),
                SparseBranchGene(mechanism="k_fold", compute_dtype="i8", fold_factor=2, seed=29, schedule=BeanScheduleGene.default_for("i8")),
            ),
            branch_weights=(0.5, 0.5),
        ),
    ]
