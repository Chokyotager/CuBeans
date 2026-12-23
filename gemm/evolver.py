"""Multi-regime generalized GEMM portfolio evolver backed by pure-Bean fat-CUBIN PT-EMC."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from gemm.regimes import (
    GEMM_REGIMES,
    GEMMRegime,
    REGIME_BY_NAME,
    classify_shape,
    default_gemm_warm_starts,
    eval_router_tree,
    fit_router_tree,
)

# 24-shape calibration grid spanning decode, small batch, primes/odds, small GEMM, tall, wide, deep-K, large square
ROUTER_CALIB_SHAPES: List[Dict[str, int]] = [
    {"M": 1, "N": 1536, "K": 1536},
    {"M": 1, "N": 4096, "K": 4096},
    {"M": 4, "N": 8960, "K": 1536},
    {"M": 8, "N": 1536, "K": 8960},
    {"M": 7, "N": 1021, "K": 773},
    {"M": 16, "N": 4096, "K": 4096},
    {"M": 32, "N": 8960, "K": 1536},
    {"M": 32, "N": 1536, "K": 8960},
    {"M": 64, "N": 4096, "K": 4096},
    {"M": 64, "N": 8960, "K": 1536},
    {"M": 128, "N": 256, "K": 256},
    {"M": 256, "N": 512, "K": 512},
    {"M": 512, "N": 512, "K": 512},
    {"M": 512, "N": 2048, "K": 2048},
    {"M": 1024, "N": 2048, "K": 2048},
    {"M": 1024, "N": 8960, "K": 1536},
    {"M": 1024, "N": 1536, "K": 8960},
    {"M": 2048, "N": 2048, "K": 2048},
    {"M": 2048, "N": 8960, "K": 1536},
    {"M": 2048, "N": 1536, "K": 8960},
    {"M": 4096, "N": 512, "K": 512},
    {"M": 137, "N": 509, "K": 311},
    {"M": 317, "N": 1021, "K": 773},
    {"M": 769, "N": 2053, "K": 1019},
]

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
    "fp8_fused_view": {
        "spec_id": "__v052_fused_view__",
        "dtype": "f8e4m3",
        "scalars": {},
        "description": "Bean v0.5.2 Single-Stage Fused Global->SMEM FP8 E4M3 Operand-View GEMM (zero prep kernel)",
    },
    "fp8_e5m2_fused_view": {
        "spec_id": "__v052_fused_view__",
        "dtype": "f8e5m2",
        "scalars": {},
        "description": "Bean v0.5.2 Single-Stage Fused Global->SMEM FP8 E5M2 Operand-View GEMM (zero prep kernel)",
    },
    "i8_fused_view": {
        "spec_id": "__v052_fused_view__",
        "dtype": "i8",
        "scalars": {},
        "description": "Bean v0.5.2 Single-Stage Fused Global->SMEM INT8 Operand-View GEMM (zero prep kernel)",
    },
    "sp24_bf16": {
        "spec_id": "__v052_sp24__",
        "dtype": "bf16",
        "scalars": {},
        "description": "Bean v0.5.2 Native 2:4 Structured-Sparse BF16 GEMM (contract_sp24 mma.sp)",
    },
    "sp24_f16": {
        "spec_id": "__v052_sp24__",
        "dtype": "f16",
        "scalars": {},
        "description": "Bean v0.5.2 Native 2:4 Structured-Sparse FP16 GEMM (contract_sp24 mma.sp)",
    },
    "sp24_i8": {
        "spec_id": "__v052_sp24__",
        "dtype": "i8",
        "scalars": {},
        "description": "Bean v0.5.2 Native 2:4 Structured-Sparse INT8 GEMM (contract_sp24 m16n8k64/k32)",
    },
    "sp24_f8e4m3": {
        "spec_id": "__v052_sp24__",
        "dtype": "f8e4m3",
        "scalars": {},
        "description": "Bean v0.5.2 Native 2:4 Structured-Sparse FP8 E4M3 GEMM (contract_sp24 m16n8k64)",
    },
    "sp24_f8e5m2": {
        "spec_id": "__v052_sp24__",
        "dtype": "f8e5m2",
        "scalars": {},
        "description": "Bean v0.5.2 Native 2:4 Structured-Sparse FP8 E5M2 GEMM (contract_sp24 m16n8k64)",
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


def fit_gemm_router(
    portfolio: Dict[str, Any],
    *,
    shapes: Optional[Sequence[Dict[str, int]]] = None,
    max_depth: int = 4,
    warmup: int = 10,
    iters: int = 30,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Benchmark every unique kernel in `portfolio` across `shapes` on GPU and fit a regret-minimizing router tree."""
    import math
    import torch
    from cubeans.ops.torch_ops import _try_get_kernel

    variant = portfolio["variant"]
    vcfg = GEMM_VARIANTS[variant]
    calib_shapes = list(shapes) if shapes is not None else list(ROUTER_CALIB_SHAPES)

    # Gather unique kernels (kernel_id -> schedule_dict) and regime->kernel_id mapping
    unique_scheds: Dict[str, Dict[str, Any]] = {}
    regime_to_kid: Dict[str, str] = {}
    for rname, entry in portfolio.get("regimes", {}).items():
        if entry.get("passed") and entry.get("schedule_dict"):
            kid = entry.get("kernel_id") or rname
            regime_to_kid[rname] = kid
            if kid not in unique_scheds:
                unique_scheds[kid] = dict(entry["schedule_dict"])

    if len(unique_scheds) < 2:
        return portfolio

    compiled = {
        kid: _try_get_kernel(vcfg["spec_id"], dtype=vcfg["dtype"], schedule_overrides=sched, fp_contract="fast_math")
        for kid, sched in unique_scheds.items()
    }
    compiled = {k: v for k, v in compiled.items() if v is not None}

    def _time_kern(kern, args, dims) -> float:
        for _ in range(warmup):
            kern.launch(args, dims)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            kern.launch(args, dims)
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    samples = []
    for sh in calib_shapes:
        M, N, K = int(sh["M"]), int(sh["N"]), int(sh["K"])
        dims = {"M": M, "N": N, "K": K}
        if variant == "fp8":
            A = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
            B = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
            sa = torch.ones((M,), device="cuda", dtype=torch.float32)
            sb = torch.ones((N,), device="cuda", dtype=torch.float32)
            bias = torch.zeros((N,), device="cuda", dtype=torch.float32)
            C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            args = {"A": A, "B": B, "ScaleA": sa, "ScaleB": sb, "Bias": bias, "bias_scale": 0.0, "C": C}
        else:
            A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
            B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
            bias = torch.zeros((N,), device="cuda", dtype=torch.bfloat16)
            res = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
            C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            args = {"A": A, "B": B, "Bias": bias, "Res": res, "alpha": 1.0, "beta": 0.0, "bias_scale": 0.0, "act_mode": 0, "C": C}
        timings = {kid: _time_kern(kern, args, dims) for kid, kern in compiled.items()}
        samples.append((M, N, K, timings))

    tree = fit_router_tree(samples, max_depth=max_depth)

    # Compute geomean speedup of learned router vs static heuristic vs oracle
    heur_ratios, learn_ratios = [], []
    for M, N, K, tm in samples:
        oracle_ms = min(tm.values())
        h_reg = classify_shape(M, N, K)
        h_kid = regime_to_kid.get(h_reg, next(iter(tm)))
        l_kid = eval_router_tree(tree, M, N, K)
        heur_ratios.append(tm[h_kid] / oracle_ms)
        learn_ratios.append(tm[l_kid] / oracle_ms)

    portfolio["learned_router"] = {
        "max_depth": max_depth,
        "num_calib_shapes": len(samples),
        "heuristic_geomean_overhead": round(math.exp(sum(math.log(x) for x in heur_ratios) / len(heur_ratios)), 4),
        "learned_geomean_overhead": round(math.exp(sum(math.log(x) for x in learn_ratios) / len(learn_ratios)), 4),
        "tree": tree,
    }
    saved = save_portfolio(portfolio, out_path or (Path(portfolio["portfolio_path"]) if "portfolio_path" in portfolio else None))
    portfolio["portfolio_path"] = str(saved)
    return portfolio


def evolve_gemm_portfolio(
    variant: str = "fp8",
    *,
    budget_per_regime: int = 64,
    regimes: Optional[Sequence[str]] = None,
    gpu_id: int = 0,
    seed: int = 20261222,
    verify_strict: bool = False,
    allow_fast_math: bool = True,
    fit_router: bool = True,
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
    compile_pool = ProcessPoolExecutor(max_workers=4) if budget_per_regime >= 64 else None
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
                batch_size=min(64, max(24, budget_per_regime // 4)),
                run_random_baseline=False,
                sampler="pt_emc",
                persistent_ctx=ctx,
                compile_pool=compile_pool,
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
        if compile_pool is not None:
            compile_pool.shutdown(wait=True)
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
    if fit_router and len(unique_map) >= 2:
        portfolio = fit_gemm_router(portfolio, out_path=saved)
    return portfolio


def evolve_sparse_gbean_v2(
    A: Any,
    B: Any,
    *,
    seed_sources: Optional[Sequence[str]] = None,
    budget: int = 24,
    max_rel_l2: float = 0.25,
    seed: int = 20261223,
    use_cuda_graph: bool = True,
    benchmark_torch_compile: bool = False,
    **kwargs: Any,
) -> Any:
    """Evolve native `.gbean v2` GEMM genomes with `mutate_v2_genome_full`, `contract_view`/`contract_sp24`,
    and hoisted output-tile / sub-K skipping under CUDA-Graph Pareto evaluation."""
    from gemm.sparse_evo import (
        evolve_gbean_v2_sparse_gemm,
        make_hoisted_affine_band_gemm,
        make_subk_slice_gemm,
    )

    if seed_sources is None:
        seed_sources = [
            make_subk_slice_gemm("evo_subk_s1", stride=1, out_scale=1.0),
            make_subk_slice_gemm("evo_subk_s2", stride=2, out_scale=2.0),
            make_hoisted_affine_band_gemm("evo_affine_lt", mode="lower_tri", fill_val=0.0),
        ]
    return evolve_gbean_v2_sparse_gemm(
        A,
        B,
        seed_sources,
        budget=budget,
        max_rel_l2=max_rel_l2,
        seed=seed,
        use_cuda_graph=use_cuda_graph,
        benchmark_torch_compile=benchmark_torch_compile,
        **kwargs,
    )
