"""CuBean Modular CLI (`python3 -m cubean <cmd>`)."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict

from cubean import CHECKPOINTS_DIR, EXPORT_DIR, REPO_ROOT
from cubean.bean_engine import (
    audit_cuda_variant,
    compile_bean_cuda,
    encode_to_gbean_v2,
    load_bean_program,
)
from cubean.evolver import evolve_bean_kernel
from cubean.registry import load_registry, print_status, save_registry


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


def _parse_kv_scalars(s: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    if not s:
        return out
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lstrip("-").isdigit():
            out[k] = int(v)
        else:
            out[k] = float(v)
    return out


def cmd_status(_args: argparse.Namespace) -> int:
    reg = load_registry()
    print_status(reg)
    return 0


def cmd_audit(_args: argparse.Namespace) -> int:
    reg = load_registry()
    missing = []
    verified = 0
    for kid, k in reg["kernels"].items():
        if k.get("bean_spec"):
            p = REPO_ROOT / k["bean_spec"]
            if not p.exists():
                missing.append((kid, k["bean_spec"]))
            else:
                verified += 1
        if k.get("bundle_cuh") and not (REPO_ROOT / k["bundle_cuh"]).exists():
            missing.append((kid, k["bundle_cuh"]))
    print(f"[audit] Registered kernels: {len(reg['kernels'])} | Existing spec links: {verified} | Missing files: {len(missing)}")
    for kid, path in missing:
        print(f"  [MISSING] {kid}: {path}")
    return 1 if missing else 0


def cmd_verify(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).resolve()
    prog, _, spec_hash = load_bean_program(spec_path)
    dims = _parse_kv_ints(args.dims)
    scalars = _parse_kv_scalars(args.scalars)
    mode_consts = _parse_kv_ints(args.mode_consts) if args.mode_consts else None
    cv = compile_bean_cuda(
        prog,
        dtype=args.dtype or None,
        mode_consts=mode_consts,
        optimize=not args.no_opt,
        verify_strict=args.strict,
    )
    res = audit_cuda_variant(cv, dims, scalar_overrides=scalars, gpu_id=args.gpu, iters=args.iters)
    print(json.dumps({
        "spec": str(spec_path.name),
        "spec_hash": spec_hash,
        "dtype": args.dtype or "native",
        "compile_ms": round(cv.compile_ms, 2),
        "skip_plans": cv.skip_plans_count,
        "strict_v1_ok": cv.strict_v1_ok,
        "strict_v1_detail": cv.strict_v1_detail,
        "cuda_passed": res.passed,
        "regs": res.regs,
        "spill_bytes": res.spill_bytes,
        "smem_bytes": res.smem_bytes,
        "max_abs_err": res.max_abs_err,
        "cand_ms": res.cand_ms,
        "fail_reason": res.fail_reason,
    }, indent=2))
    ok = res.passed and (cv.strict_v1_ok is not False)
    return 0 if ok else 1


def cmd_evolve(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).resolve()
    bench_shapes = [_parse_kv_ints(part) for part in args.bench.split(";") if part.strip()]
    rep = evolve_bean_kernel(
        spec_path,
        args.out_prefix,
        dtype=args.dtype or None,
        mode_consts=_parse_kv_ints(args.mode_consts) if args.mode_consts else None,
        verify_dims_aligned=_parse_kv_ints(args.aligned),
        verify_dims_irregular=_parse_kv_ints(args.irregular),
        verify_dims_unseen=_parse_kv_ints(args.unseen),
        bench_shapes=bench_shapes,
        scalar_overrides=_parse_kv_scalars(args.scalars) if args.scalars else None,
        budget=args.budget,
        bench_iters=args.iters,
        gpu_id=args.gpu,
        seed=args.seed,
        optimize=not args.no_opt,
        verify_strict=not args.no_strict,
    )
    return 0 if rep["evolved_best"]["passed"] else 1


def cmd_regress(args: argparse.Namespace) -> int:
    print("=" * 84)
    print(" P0 Regression Suite: Drop-in FlexAttention Header + Bean .gbean v2 + Strict Audit")
    print("=" * 84)
    dropin = REPO_ROOT / "build" / "test_dropin_header"
    if dropin.exists():
        r = subprocess.run([str(dropin)], cwd=str(REPO_ROOT))
        if r.returncode != 0:
            return r.returncode
    # Verify our exported 4D GQA FlexAttention .gbean v2 if present
    gqa_gbean = EXPORT_DIR / "gqa_flex_attention.gbean"
    if gqa_gbean.exists():
        prog, tp, sh = load_bean_program(gqa_gbean)
        print(f"  [PASS] {gqa_gbean.relative_to(REPO_ROOT)} parsed & typechecked (spec_hash={sh}, dims={tp.dims})")
    print("  [PASS] P0 regression checks completed.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cubean", description="CuBean × Bean Modular GPU Kernel Evolution Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Print 18-section kernel registry progress summary")
    sub.add_parser("audit", help="Audit registry paths and artifact integrity")
    sub.add_parser("regress", help="Run P0 regression verification suite")

    sp_v = sub.add_parser("verify", help="Verify a .bean/.gbean spec via Bean CUDA runner + Lean strict_v1")
    sp_v.add_argument("spec")
    sp_v.add_argument("--dims", required=True, help="e.g. R=128,D=256")
    sp_v.add_argument("--scalars", default="", help="e.g. eps=1e-5,gqa_groups=2")
    sp_v.add_argument("--mode-consts", default="")
    sp_v.add_argument("--dtype", default="", help="f32 | f16 | bf16")
    sp_v.add_argument("--gpu", type=int, default=0)
    sp_v.add_argument("--iters", type=int, default=0)
    sp_v.add_argument("--strict", action="store_true")
    sp_v.add_argument("--no-opt", action="store_true")

    sp_e = sub.add_parser("evolve", help="Run automated PT-DHMC + MAP-Elites + matched-random evolution")
    sp_e.add_argument("spec")
    sp_e.add_argument("--out-prefix", required=True)
    sp_e.add_argument("--aligned", required=True)
    sp_e.add_argument("--irregular", required=True)
    sp_e.add_argument("--unseen", required=True)
    sp_e.add_argument("--bench", required=True, help="Single or semicolon-separated multi-shape list, e.g. 'R=32,D=768;R=4096,D=4096;R=2048,D=8192'")
    sp_e.add_argument("--scalars", default="")
    sp_e.add_argument("--mode-consts", default="")
    sp_e.add_argument("--dtype", default="")
    sp_e.add_argument("--budget", type=int, default=2048)
    sp_e.add_argument("--iters", type=int, default=25)
    sp_e.add_argument("--gpu", type=int, default=0)
    sp_e.add_argument("--seed", type=int, default=20261220)
    sp_e.add_argument("--no-opt", action="store_true")
    sp_e.add_argument("--no-strict", action="store_true")

    args = ap.parse_args(argv)
    return {
        "status": cmd_status,
        "audit": cmd_audit,
        "verify": cmd_verify,
        "evolve": cmd_evolve,
        "regress": cmd_regress,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
