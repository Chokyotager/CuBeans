#!/usr/bin/env python3
"""Dual-GPU PT-EMC Re-Evolution of All Compute-Bound TC-MMA & Pattern-4 Campaigns on Bean v0.3 (`14532bd`).

Re-evolves the 19 campaigns unlocked by Bean `14532bd` (multi-warp BMxBN tiling up to 128x128,
native bf16/f16 XOR-swizzled SMEM + ldmatrix, 1-4 stage cp.async.cg pipelining, Split-K,
swizzled/persistent CTA ordering, and Pattern-4 multi-query dual-TC FlashAttention):
  - Dense GEMM + Epilogue (bf16, f16)             [6.48M space]
  - Batched GEMM (bf16, f16)                      [6.48M space]
  - LoRA Fused GEMM (bf16, f16)                   [291.6M space]
  - Fused SwiGLU + Dual Linear MLP (bf16, f16)    [291.6M space]
  - Pointwise Conv2D (bf16, f16)                  [6.48M space]
  - Muon Newton-Schulz Gram & Poly (bf16, f16)    [6.48M space each]
  - Fused Linear Cross-Entropy Fwd (bf16, f16)    [9,720 space]
  - 4D GQA FlexAttention / Fwd+LSE / Gated Attn   [864 space, exhaustive!]
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean import CHECKPOINTS_DIR
from cubean.evolver import evolve_campaigns_multi_gpu


def _build_tcmma_v03_campaigns(budget: int) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        # --- Pattern 3 Multi-Warp TC-MMA GEMM / MLP / LoRA / Conv / Muon (14 campaigns) ---
        dict(name="dense_gemm_epilogue_fwd", spec="specs/gemm/dense_gemm_epilogue_fwd.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"M": 32, "K": 64, "N": 32}, ir={"M": 37, "K": 71, "N": 41}, un={"M": 67, "K": 95, "N": 43},
             bsh=[
                 {"M": 512, "K": 1024, "N": 1024},
                 {"M": 1024, "K": 2048, "N": 2048},
                 {"M": 4096, "K": 4096, "N": 4096},
             ],
             sc={"alpha": 1.0, "beta": 1.0, "bias_scale": 1.0, "act_mode": 1}),
        dict(name="batched_gemm_fwd", spec="specs/gemm/batched_gemm_fwd.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"B": 4, "M": 32, "K": 64, "N": 32}, ir={"B": 3, "M": 37, "K": 71, "N": 41}, un={"B": 5, "M": 64, "K": 96, "N": 48},
             bsh=[
                 {"B": 8, "M": 256, "K": 512, "N": 512},
                 {"B": 16, "M": 512, "K": 1024, "N": 1024},
                 {"B": 32, "M": 512, "K": 1024, "N": 1024},
             ],
             sc={"alpha": 1.0, "beta": 0.5}),
        dict(name="lora_fused_fwd", spec="specs/gemm/lora_fused_fwd.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"M": 32, "K": 64, "N": 32, "R": 16}, ir={"M": 37, "K": 71, "N": 41, "R": 16}, un={"M": 64, "K": 96, "N": 48, "R": 32},
             bsh=[
                 {"M": 512, "K": 1024, "N": 1024, "R": 16},
                 {"M": 1024, "K": 2048, "N": 2048, "R": 32},
                 {"M": 2048, "K": 2048, "N": 2048, "R": 64},
             ],
             sc={"lora_scale": 0.5}),
        dict(name="fused_swiglu_linear_fwd", spec="specs/act/fused_swiglu_linear_fwd.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"M": 32, "N": 64, "K": 64}, ir={"M": 37, "N": 67, "K": 71}, un={"M": 64, "N": 96, "K": 96},
             bsh=[
                 {"M": 512, "N": 2048, "K": 1024},
                 {"M": 1024, "N": 4096, "K": 2048},
                 {"M": 2048, "N": 4096, "K": 4096},
             ]),
        dict(name="conv2d_pointwise_fwd", spec="specs/vision/conv2d_pointwise_fwd.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"B": 2, "HW": 64, "Cin": 32, "Cout": 32}, ir={"B": 3, "HW": 71, "Cin": 37, "Cout": 41}, un={"B": 4, "HW": 96, "Cin": 64, "Cout": 64},
             bsh=[
                 {"B": 8, "HW": 256, "Cin": 512, "Cout": 512},
                 {"B": 16, "HW": 256, "Cin": 1024, "Cout": 1024},
                 {"B": 16, "HW": 512, "Cin": 1024, "Cout": 1024},
             ],
             sc={"act_mode": 1}),
        dict(name="newton_schulz_gram", spec="specs/optim/newton_schulz_gram.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"B": 2, "M": 32, "K": 64}, ir={"B": 2, "M": 37, "K": 71}, un={"B": 3, "M": 64, "K": 96},
             bsh=[
                 {"B": 4, "M": 256, "K": 512},
                 {"B": 4, "M": 512, "K": 1024},
                 {"B": 4, "M": 1024, "K": 2048},
             ]),
        dict(name="newton_schulz_poly", spec="specs/optim/newton_schulz_poly.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"B": 2, "M": 32}, ir={"B": 2, "M": 37}, un={"B": 3, "M": 64},
             bsh=[
                 {"B": 4, "M": 256},
                 {"B": 4, "M": 512},
                 {"B": 4, "M": 1024},
             ],
             sc={"coeff_b": -4.775, "coeff_c": 2.0315}),

        # --- Pattern 2 Contracting Fold TC-MMA (FLCE, 2 campaigns) ---
        dict(name="flce_fwd", spec="specs/loss/flce_fwd.bean",
             dtypes=["bf16", "f16"], optimize=True,
             al={"BT": 16, "D": 32, "V": 128}, ir={"BT": 17, "D": 37, "V": 131}, un={"BT": 19, "D": 48, "V": 192},
             bsh=[
                 {"BT": 256, "D": 512, "V": 4096},
                 {"BT": 512, "D": 1024, "V": 8192},
                 {"BT": 1024, "D": 1024, "V": 16384},
             ],
             sc={"z_loss_weight": 1e-4, "softcap": 30.0, "use_softcap": 0}),

        # --- Pattern 4 Multi-Query Dual-TC FlashAttention (3 exhaustive campaigns, 864 space each) ---
        dict(name="gqa_flex_attention", spec="specs/attention/gqa_flex_attention.bean",
             dtypes=[None], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 37, "Nkv": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 41, "Nkv": 47, "D": 64},
             bsh=[
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 512, "Nkv": 512, "D": 64},
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 1024, "Nkv": 1024, "D": 64},
                 {"B": 4, "H": 16, "H_kv": 4, "Nq": 2048, "Nkv": 2048, "D": 64},
             ],
             sc={"scale": 0.125, "softcap": 50.0, "window": 1024, "sinks": 64, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_flex_attn_fwd_lse", spec="specs/attention/gqa_flex_attn_fwd_lse.bean",
             dtypes=[None], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 37, "Nkv": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 41, "Nkv": 47, "D": 64},
             bsh=[
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 512, "Nkv": 512, "D": 64},
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 1024, "Nkv": 1024, "D": 64},
                 {"B": 4, "H": 16, "H_kv": 4, "Nq": 2048, "Nkv": 2048, "D": 64},
             ],
             sc={"scale": 0.125, "softcap": 50.0, "window": 1024, "sinks": 64, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gated_attn_fwd", spec="specs/attention/gated_attn_fwd.bean",
             dtypes=[None], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 37, "Nkv": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 41, "Nkv": 47, "D": 64},
             bsh=[
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 512, "Nkv": 512, "D": 64},
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 1024, "Nkv": 1024, "D": 64},
                 {"B": 4, "H": 16, "H_kv": 4, "Nq": 2048, "Nkv": 2048, "D": 64},
             ],
             sc={"scale": 0.125, "is_causal": 1, "gqa_groups": 4}),
    ]

    campaigns: List[Dict[str, Any]] = []
    for s in specs:
        for dt in s["dtypes"]:
            dt_tag = dt if dt is not None else "native"
            campaigns.append({
                "spec_path": str(REPO_ROOT / s["spec"]),
                "out_prefix": f"tcmma_v03_{s['name']}_{dt_tag}",
                "dtype": dt,
                "verify_dims_aligned": s["al"],
                "verify_dims_irregular": s["ir"],
                "verify_dims_unseen": s["un"],
                "bench_shapes": s["bsh"],
                "scalar_overrides": s.get("sc"),
                "budget": budget,
                "optimize": s.get("optimize", True),
                "verify_strict": True,
                "run_random_baseline": True,
            })
    return campaigns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--nvrtc-threads", type=int, default=8)
    args = ap.parse_args()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    campaigns = _build_tcmma_v03_campaigns(args.budget)
    print(
        f"[tcmma_v03] Launching {len(campaigns)} Bean v0.3 (14532bd) TC-MMA/Pattern-4 campaigns "
        f"across GPUs {gpu_ids} | budget={args.budget} | PT-EMC + high-perf seeding",
        flush=True,
    )
    t0 = time.perf_counter()
    results = evolve_campaigns_multi_gpu(
        campaigns,
        gpu_ids=gpu_ids,
        nvrtc_threads_per_gpu=args.nvrtc_threads,
    )
    wall = time.perf_counter() - t0
    passed = sum(1 for r in results if r.get("evolved_best", {}).get("passed"))
    strict = sum(1 for r in results if r.get("evolved_best", {}).get("strict_v1_ok"))
    tot_evals = sum(int(r.get("tier1_evals", 0)) for r in results)

    summary = {
        "bean_commit": "14532bd",
        "budget": args.budget,
        "gpus": gpu_ids,
        "wall_s": wall,
        "total_campaigns": len(results),
        "passed": passed,
        "strict_v1_passed": strict,
        "total_evals": tot_evals,
        "campaigns": [
            {
                "out_prefix": r["out_prefix"],
                "total_space": r["total_space"],
                "passed": r["evolved_best"]["passed"],
                "strict_v1_ok": r["evolved_best"]["strict_v1_ok"],
                "seed_ms": r["seed"]["cand_ms"],
                "best_ms": r["evolved_best"]["cand_ms"],
                "shape_ms": r["evolved_best"].get("shape_ms"),
                "speedup_vs_seed": r["speedup_vs_seed"],
                "speedup_vs_matched_random": r["speedup_vs_matched_random"],
                "regs": r["evolved_best"]["regs"],
                "spill_bytes": r["evolved_best"]["spill_bytes"],
                "schedule_dict": r["evolved_best"]["schedule_dict"],
            }
            for r in results
        ],
    }
    out_p = CHECKPOINTS_DIR / "tcmma_v03_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[tcmma_v03] COMPLETE in {wall/60:.2f} min | {passed}/{len(results)} passed | "
        f"strict_v1={strict}/{len(results)} | {tot_evals:,} evals -> {out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
