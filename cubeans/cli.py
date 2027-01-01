"""CuBeans command-line interface (`cubeans <command>` / `python -m cubeans <command>`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Dict

import cubeans
from cubeans.library import build_catalog_from_checkpoints, load_catalog
from cubeans.runtime.jit import get_bean_version


def _parse_kv_ints(s: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not s:
        return out
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def cmd_info(_args: argparse.Namespace) -> int:
    hw = cubeans.hardware_info()
    cat = load_catalog()
    evolved_cnt = sum(1 for v in cat.values() if v.schedules)
    info = {
        "cubeans_version": cubeans.__version__,
        "bean_version": get_bean_version(),
        "hardware": {
            "backend": hw.backend,
            "arch": hw.arch,
            "device_name": hw.device_name,
            "sm_count": hw.sm_count,
            "smem_optin_bytes": hw.smem_optin_bytes,
            "has_nvcc": hw.has_nvcc,
            "nvcc_path": hw.nvcc_path,
        },
        "library": {
            "total_specs": len(cat),
            "specs_with_evolved_schedules": evolved_cnt,
            "categories": sorted({v.category for v in cat.values()}),
        },
        "cache": cubeans.cache_stats(),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    cat = load_catalog()
    ids = cubeans.list_kernels(category=args.category)
    for sid in ids:
        info = cat[sid]
        scheds = ",".join(sorted(info.schedules.keys())) or "portable"
        print(f"  {sid:44s} [{scheds}]")
    print(f"\nTotal: {len(ids)} kernel specs")
    return 0


def cmd_autotune(args: argparse.Namespace) -> int:
    shapes = _parse_kv_ints(args.shapes)
    res = cubeans.autotune(
        args.spec,
        shapes=shapes,
        dtype=args.dtype,
        max_candidates=args.candidates,
        iters=args.iters,
        cache=not args.no_cache,
        verify_strict=args.strict,
        objective=args.objective,
        strategy=args.strategy,
        optimizer=args.optimizer,
        max_regs=args.max_regs,
        max_smem_bytes=args.max_smem_bytes,
        compile_workers=args.compile_workers,
        seed=args.seed,
    )
    print(json.dumps(asdict(res), indent=2, allow_nan=False))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    shapes = _parse_kv_ints(args.shapes) if args.shapes else None
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    rep = cubeans.benchmark(
        op=args.op,
        baselines=baselines,
        shapes=shapes,
        dtype=args.dtype,
        iters=args.iters,
    )
    print(rep.summary())
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    if args.rebuild:
        payload = build_catalog_from_checkpoints()
        print(f"Rebuilt catalog.json: {payload['total_specs']} specs ({payload['specs_with_evolved_schedules']} with evolved schedules)")
    else:
        cat = load_catalog()
        print(f"Loaded catalog: {len(cat)} specs")
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    if args.clear:
        cubeans.clear_cache(clear_tuned=args.clear_tuned)
        print("Cache cleared.")
    print(json.dumps(cubeans.cache_stats(), indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cubeans", description="CuBeans — Verified GPU ML Kernel Library & Compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show hardware, Bean backend, catalog, and cache status")

    sp_ls = sub.add_parser("list", help="List prepackaged .bean/.gbean kernel specs")
    sp_ls.add_argument("--category", default=None)

    sp_at = sub.add_parser("autotune", help="Autotune a kernel spec on this host GPU")
    sp_at.add_argument("spec", help="Spec ID (e.g. norm/rmsnorm_fwd) or path")
    sp_at.add_argument("--shapes", required=True, help="e.g. R=4096,D=4096")
    sp_at.add_argument("--dtype", default="bf16")
    sp_at.add_argument("--candidates", type=int, default=12)
    sp_at.add_argument("--iters", type=int, default=15)
    sp_at.add_argument("--objective", choices=("speed", "balanced", "min-memory"), default="speed")
    sp_at.add_argument("--strategy", choices=("auto", "random", "surrogate"), default="auto")
    sp_at.add_argument("--optimizer", help="Override strategy with a named optimizer, e.g. pt_emc or map_elites")
    sp_at.add_argument("--max-regs", type=int)
    sp_at.add_argument("--max-smem-bytes", type=int)
    sp_at.add_argument("--compile-workers", type=int, default=4)
    sp_at.add_argument("--seed", type=int, default=42)
    sp_at.add_argument("--strict", action="store_true")
    sp_at.add_argument("--no-cache", action="store_true")

    sp_bm = sub.add_parser("benchmark", help="Run L2-flushed paired A/B benchmark vs baselines")
    sp_bm.add_argument("op", help="rmsnorm | layernorm | swiglu | geglu | rope | cross_entropy | flash_attention")
    sp_bm.add_argument("--baselines", default="torch_eager,torch_compile,liger,flash_attn")
    sp_bm.add_argument("--shapes", default="")
    sp_bm.add_argument("--dtype", default="bf16")
    sp_bm.add_argument("--iters", type=int, default=31)
    sp_bm.add_argument("--json", action="store_true")

    sp_cat = sub.add_parser("catalog", help="Inspect or rebuild library/catalog.json")
    sp_cat.add_argument("--rebuild", action="store_true")

    sp_ca = sub.add_parser("cache", help="Show or clear ~/.cache/cubeans")
    sp_ca.add_argument("--clear", action="store_true")
    sp_ca.add_argument("--clear-tuned", action="store_true")

    args = ap.parse_args(argv)
    return {
        "info": cmd_info,
        "list": cmd_list,
        "autotune": cmd_autotune,
        "benchmark": cmd_benchmark,
        "catalog": cmd_catalog,
        "cache": cmd_cache,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
