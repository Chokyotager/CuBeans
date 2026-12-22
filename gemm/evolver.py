"""Multi-regime generalized GEMM portfolio evolver backed by pure-Bean fat-CUBIN PT-EMC."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from gemm.regimes import GEMM_REGIMES, GEMMRegime, REGIME_BY_NAME, default_gemm_warm_starts

PORTFOLIOS_DIR = Path(__file__).resolve().parent / "portfolios"

# Supported generalized GEMM variants and their pure-Bean specs
GEMM_VARIANTS: Dict[str, Dict[str, Any]] = {
    "fp8": {
        "spec_id": "quant/fp8_gemm_fwd",
        "dtype": "native",
        "scalars": {"bias_scale": 0.0},
        "description": "FP8 E4M3 x E4M3 -> BF16 Tensor-Core GEMM with per-row/per-col scales + optional bias",
    },
    "bf16_epilogue": {
        "spec_id": "gemm/dense_gemm_epilogue_fwd",
        "dtype": "bf16",
        "scalars": {"alpha": 1.0, "beta": 1.0, "bias_scale": 1.0, "act_mode": 1},
        "description": "BF16 Dense Tensor-Core GEMM + Bias + SiLU/ReLU/GELU + Residual Epilogue",
    },
}


def default_portfolio_path(variant: str, arch: str) -> Path:
    return PORTFOLIOS_DIR / f"{variant}_{arch}.json"


def save_portfolio(portfolio: Dict[str, Any], path: Optional[Path] = None) -> Path:
    out_path = Path(path) if path is not None else default_portfolio_path(portfolio["variant"], portfolio["arch"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(portfolio, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_portfolio(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evolve_gemm_portfolio(
    variant: str = "fp8",
    *,
    budget_per_regime: int = 64,
    regimes: Optional[Sequence[str]] = None,
    gpu_id: int = 0,
    seed: int = 20261222,
    verify_strict: bool = False,
    allow_fast_math: bool = True,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evolve a multi-regime generalized GEMM portfolio across all canonical `(M, N, K)` regimes.

    Uses Bean's persistent fat-CUBIN GPU worker + global-warm-start `PT_EMC`, verifying every
    winning schedule on aligned, prime/odd irregular, and unseen held-out shapes with zero spills.
    """
    if variant not in GEMM_VARIANTS:
        raise ValueError(f"Unknown GEMM variant {variant!r}; choose from {sorted(GEMM_VARIANTS)}")

    from cubean.evolver import evolve_bean_kernel
    from cubean.gpu_worker import PersistentGpuContext
    from cubeans.library import resolve_spec
    from cubeans.runtime.dispatch import get_hardware_summary

    vcfg = GEMM_VARIANTS[variant]
    spec_info = resolve_spec(vcfg["spec_id"])
    hw = get_hardware_summary()

    selected: List[GEMMRegime] = (
        [REGIME_BY_NAME[name] for name in regimes] if regimes is not None else list(GEMM_REGIMES)
    )

    t0 = time.perf_counter()
    regime_entries: Dict[str, Dict[str, Any]] = {}
    ctx = PersistentGpuContext(gpu_id)
    try:
        for idx, reg in enumerate(selected):
            warm = default_gemm_warm_starts(reg.warm_start_tags)
            rep = evolve_bean_kernel(
                spec_info.abs_path,
                out_prefix=f"gemm_{variant}_{reg.name}",
                dtype=None if vcfg["dtype"] == "native" else vcfg["dtype"],
                verify_dims_aligned={"M": 64, "N": 64, "K": 64},
                verify_dims_irregular={"M": 37, "N": 53, "K": 41},
                verify_dims_unseen={"M": 73, "N": 101, "K": 89},
                bench_shapes=list(reg.bench_shapes),
                scalar_overrides=dict(vcfg["scalars"]),
                budget=budget_per_regime,
                bench_iters=20,
                screen_iters=5,
                gpu_id=gpu_id,
                seed=seed + idx * 1009,
                optimize=True,
                verify_strict=verify_strict,
                allow_fast_math=allow_fast_math,
                batch_size=min(32, max(16, budget_per_regime // 2)),
                run_random_baseline=False,
                sampler="pt_emc",
                persistent_ctx=ctx,
                warm_start_schedules=warm,
            )
            eb = rep["evolved_best"]
            sd = rep["seed"]
            regime_entries[reg.name] = {
                "description": reg.description,
                "bench_shapes": list(reg.bench_shapes),
                "passed": bool(eb["passed"]),
                "schedule_dict": dict(eb["schedule_dict"] or {}),
                "q_vec": list(eb["q_vec"]),
                "seed_ms": round(float(sd["cand_ms"]), 5) if sd.get("passed") else None,
                "best_ms": round(float(eb["cand_ms"]), 5) if eb.get("passed") else None,
                "speedup_vs_seed": round(float(rep.get("speedup_vs_seed", 0.0)), 4),
                "regs": int(eb.get("regs", 0)),
                "spill_bytes": int(eb.get("spill_bytes", 0)),
                "smem_bytes": int(eb.get("smem_bytes", 0)),
                "evals": int(rep.get("tier1_evals", 0)),
                "wall_s": round(float(rep.get("gpu_wall_s", 0.0)), 2),
            }
    finally:
        ctx.close()

    # Deduplicate unique champion schedules across regimes for minimal compiled footprint
    unique_map: Dict[str, Dict[str, Any]] = {}
    for rname, entry in regime_entries.items():
        key = json.dumps(entry["schedule_dict"], sort_keys=True)
        if key not in unique_map:
            unique_map[key] = {
                "kernel_id": f"k{len(unique_map)}",
                "schedule_dict": entry["schedule_dict"],
                "regimes": [rname],
            }
        else:
            unique_map[key]["regimes"].append(rname)
        entry["kernel_id"] = unique_map[key]["kernel_id"]

    portfolio: Dict[str, Any] = {
        "schema_version": 1,
        "variant": variant,
        "spec_id": vcfg["spec_id"],
        "dtype": vcfg["dtype"],
        "description": vcfg["description"],
        "arch": hw.arch,
        "gpu_name": hw.device_name,
        "budget_per_regime": budget_per_regime,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "unique_kernels": len(unique_map),
        "regimes": regime_entries,
    }
    saved = save_portfolio(portfolio, out_path)
    portfolio["portfolio_path"] = str(saved)
    return portfolio
