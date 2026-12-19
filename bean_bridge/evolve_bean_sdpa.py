#!/usr/bin/env python3
"""CuBean × Bean Unified FlashAttention Evolutionary Compiler & Formal Certifier.

Folds CuBean's Ada/Ampere Tensor-Core PT-DHMC + MAP-Elites evolver directly onto the
upstream GitHub version of Bean (`external/Bean`):
  1. Parses, type-checks, and SHA-256 freezes the `.bean` spec via `CompilationCampaign`
  2. Structurally detects `OnlineSoftmax(D)` + `f16` `contract` (zero operator-name checks)
  3. Evolves schedules via CuBean's GPU PT-DHMC + MAP-Elites engine (`build/evolve_sdpa_ada`)
     OR certifies an existing CuBean checkpoint against the frozen `.bean` spec
  4. Independently verifies the winning kernel via upstream Bean's:
       - `interpret_bean_safe` (exact FP64 AST oracle on aligned N=128 & non-divisible N=137)
       - `external/Bean/build/bean_run_cuda` (0 B spill, FP16 Poison-NaN + 16 KB canaries)
       - `emit_lean` + `CuBeanAdaCert.lean` via unmodified Lean 4 (`lake env lean`, 0 sorryAx)

Usage:
  # Certify an evolved CuBean checkpoint through upstream Bean (AST oracle + bean_run_cuda + Lean 4):
  python3 bean_bridge/evolve_bean_sdpa.py bean_bridge/flash_attn_causal_f16.bean \
      --certify-json checkpoints/run2h_ada_d64_causal_best.json --D 64 --gpu 0

  # Run fresh CuBean PT-DHMC evolution directly from a .bean spec + full Bean certification:
  python3 bean_bridge/evolve_bean_sdpa.py bean_bridge/flash_attn_causal_f16.bean \
      --BH 16 --N 4096 --D 128 --duration-sec 7200 --gpu 0 --out-prefix bean_ada_d128
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bean_tc_sdpa import (  # noqa: E402
    BEAN_ROOT,
    check_lean_cert,
    derive_ada_sdpa_schema,
    detect_tc_online_softmax_pattern,
    emit_bean_tc_sdpa,
    parse_summary_to_q22,
    verify_with_bean_cuda_runner,
    parse_bean,
    typecheck_program,
    CompilationCampaign,
    HardwareLimits,
    NumericalContract,
)


def certify_checkpoint(bean_path: Path, json_path: Path, D: int, gpu_id: int) -> None:
    prog = parse_bean(bean_path.read_text(encoding="utf-8"))
    tp = typecheck_program(prog)
    spec = detect_tc_online_softmax_pattern(tp)
    if spec is None:
        raise RuntimeError(f"{bean_path} does not match structural Tensor-Core OnlineSoftmax(D) pattern")

    camp = CompilationCampaign(
        prog, target="cuda",
        contract=NumericalContract(max_abs_err=2e-3, require_zero_spill=True),
        hw_limits=HardwareLimits(max_smem_bytes=101376, max_threads_per_cta=1024),
    )
    schema = derive_ada_sdpa_schema(tp, spec)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    q22 = parse_summary_to_q22(meta["genome_summary"])

    print("=" * 84)
    print(f" CuBean × Bean Formal Certification ({bean_path.name}, D={D})")
    print(f"   Bean spec_hash : {camp.spec_hash} (causal={int(spec.causal)}, dtype={spec.dtype})")
    print(f"   ScheduleSchema : {schema.dim} active Ada/Ampere Tensor-Core coordinates")
    print(f"   Checkpoint     : {json_path}")
    print(f"   Genome         : {meta['genome_summary']}")
    print("=" * 84)

    # 1. Verify against upstream Bean FP64 AST oracle via upstream Bean `bean_run_cuda` on N=128 & N=137
    for label, N_val in (("aligned", 128), ("nondiv", 137)):
        rep = verify_with_bean_cuda_runner(bean_path, q22, N=N_val, D=D, gpu_id=gpu_id, tol=2e-3)
        if not rep["passed"]:
            raise RuntimeError(f"Bean CUDA audit FAILED ({label}, N={N_val}):\n{rep['stdout']}\n{rep['stderr']}")
        print(f"  [BEAN CUDA PASS] {label:7s} (N={N_val}, D={D}): {rep['stdout']}")

    # 2. Emit & check derived KernelIR Lean 4 certificate via unmodified Lean 4 (`lake env lean`)
    emitted = emit_bean_tc_sdpa(tp, q22, D, kernel_name=prog.name, bean_single_head_abi=True)
    cert_path = json_path.with_name(json_path.stem.replace("_best", "") + "_bean_cert.lean")
    cert_path.write_text(emitted.lean_cert_src, encoding="utf-8")
    ok_k, out_k = check_lean_cert(emitted.lean_cert_src)
    if not ok_k:
        raise RuntimeError(f"Derived KernelIR Lean 4 proof FAILED:\n{out_k}")
    print(f"  [LEAN 4 PASS   ] Derived KernelIR cert -> {cert_path.relative_to(REPO_ROOT)} (0 sorryAx)")

    # 3. Verify m16n8k16 hardware bijection, 2-shuffle softmax, zero-shuffle S->P, and 3-bit XOR swizzle cert
    ada_cert_path = SCRIPT_DIR / "CuBeanAdaCert.lean"
    ok_a, out_a = check_lean_cert(ada_cert_path.read_text(encoding="utf-8"))
    if not ok_a:
        raise RuntimeError(f"CuBeanAdaCert.lean FAILED:\n{out_a}")
    print(f"  [LEAN 4 PASS   ] Hardware MMA/Swizzle cert -> {ada_cert_path.relative_to(REPO_ROOT)} (0 sorryAx)")
    print("=" * 84)


def main() -> int:
    ap = argparse.ArgumentParser(description="CuBean × Bean Unified FlashAttention Evolver & Certifier")
    ap.add_argument("bean_file", help="Path to .bean FlashAttention specification")
    ap.add_argument("--certify-json", default="", help="Certify an existing CuBean *_best.json checkpoint")
    ap.add_argument("--BH", type=int, default=16)
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--duration-sec", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--fa-ref-tf", type=float, default=0.0)
    ap.add_argument("--out-prefix", default="")
    args = ap.parse_args()

    bean_path = Path(args.bean_file).resolve()
    if args.certify_json:
        certify_checkpoint(bean_path, Path(args.certify_json).resolve(), args.D, args.gpu)
        return 0

    prog = parse_bean(bean_path.read_text(encoding="utf-8"))
    tp = typecheck_program(prog)
    spec = detect_tc_online_softmax_pattern(tp)
    if spec is None:
        raise RuntimeError(f"{bean_path} does not match structural Tensor-Core OnlineSoftmax(D) pattern")

    prefix = args.out_prefix or f"bean_ada_{prog.name}_D{args.D}"
    evolver = REPO_ROOT / "build" / "evolve_sdpa_ada"
    cmd = [
        str(evolver),
        "--BH", str(args.BH),
        "--N", str(args.N),
        "--D", str(args.D),
        "--causal", "1" if spec.causal else "0",
        "--batch", str(args.batch),
        "--t0-gpu", str(args.gpu),
        "--t1-gpu", str(args.gpu),
        "--out-prefix", prefix,
    ]
    if args.duration_sec > 0:
        cmd += ["--duration-sec", str(args.duration_sec)]
    else:
        cmd += ["--rounds", str(args.rounds if args.rounds > 0 else 4)]
    if args.fa_ref_tf > 0:
        cmd += ["--fa-ref-tf", str(args.fa_ref_tf)]

    print(f"[CuBean × Bean] Launching PT-DHMC evolution from frozen .bean spec ({bean_path.name}, causal={int(spec.causal)})...")
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        return res.returncode

    best_json = REPO_ROOT / "checkpoints" / f"{prefix}_best.json"
    certify_checkpoint(bean_path, best_json, args.D, args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
