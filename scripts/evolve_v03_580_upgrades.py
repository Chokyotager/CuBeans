#!/usr/bin/env python3
"""Dual-GPU PT-EMC Evolution of All Kernels Directly Upgraded by Bean v0.3 (`580fd93`).

Targets every kernel that was slower before on Bean `6fdafc8`/`14532bd`:
  1. 16x 1D elementwise optimizers & RL/pointwise losses (now unlocked with 1D vec4 + grid-stride)
     - fused_ademamix_step, fused_adamw, fused_lion_step, fused_sgd_momentum,
       fused_adagrad_step, fused_rmsprop_step, grad_unscale_clip_fwd, ema_param_update,
       dpo_loss_{fwd,bwd}, grpo_loss_{fwd,bwd}, ppo_clipped_loss_{fwd,bwd}, focal_loss_{fwd,bwd}
  2. 4x Pattern-4 Attention (now unlocked with `reg_frag`, `q_resident`, `optimize=True`, & `absent` skip)
     - gqa_flex_attention, gqa_flex_attn_fwd_lse, gated_attn_fwd, gqa_flash_attn_absent (causal=1)
  3. 2x Pattern-2 Generalized FLCE (now unlocked with `mma_mode=tc_mma, smem_prec=native`)
     - flce_fwd (bf16, f16)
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


def _build_campaigns(flce_budget: int) -> List[Dict[str, Any]]:
    vec1d_3 = [{"N": 262144}, {"N": 4194304}, {"N": 8388608}]
    attn_3 = [
        {"B": 4, "H": 16, "H_kv": 4, "Nq": 1024, "Nkv": 1024, "D": 64},
        {"B": 4, "H": 16, "H_kv": 4, "Nq": 2048, "Nkv": 2048, "D": 64},
        {"B": 4, "H": 32, "H_kv": 8, "Nq": 2048, "Nkv": 2048, "D": 64},
    ]

    specs: List[Dict[str, Any]] = [
        # --- 16x 1D Elementwise Optimizers & RL/Pointwise Losses (f32, exhaustive <= 288) ---
        dict(name="fused_ademamix_step", spec="specs/optim/fused_ademamix_step.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "beta3": 0.9999, "alpha": 5.0, "wd": 0.01, "eps": 1e-8, "inv_bc1": 1.1, "inv_bc2": 1.01}),
        dict(name="fused_adamw", spec="specs/optim/fused_adamw.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 3e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "wd": 0.1, "inv_bc1": 1.1111, "inv_bc2": 1.001}),
        dict(name="fused_lion_step", spec="specs/optim/fused_lion_step.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 1e-4, "beta1": 0.9, "beta2": 0.99, "wd": 0.01}),
        dict(name="fused_sgd_momentum", spec="specs/optim/fused_sgd_momentum.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 1e-3, "momentum": 0.9, "wd": 0.01, "nesterov": 1}),
        dict(name="fused_adagrad_step", spec="specs/optim/fused_adagrad_step.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 1e-2, "eps": 1e-8, "wd": 0.01}),
        dict(name="fused_rmsprop_step", spec="specs/optim/fused_rmsprop_step.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 1e-3, "alpha": 0.99, "eps": 1e-8, "wd": 0.01, "momentum": 0.9}),
        dict(name="grad_unscale_clip_fwd", spec="specs/optim/grad_unscale_clip_fwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"inv_loss_scale": 0.5, "grad_norm": 2.0, "max_norm": 1.0, "eps": 1e-6}),
        dict(name="ema_param_update", spec="specs/optim/ema_param_update.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"decay": 0.999}),
        dict(name="dpo_loss_fwd", spec="specs/loss/dpo_loss_fwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"beta": 0.2, "margin": 0.0, "label_smoothing": 0.0}),
        dict(name="dpo_loss_bwd", spec="specs/loss/dpo_loss_bwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"beta": 0.2, "margin": 0.0, "label_smoothing": 0.0}),
        dict(name="grpo_loss_fwd", spec="specs/loss/grpo_loss_fwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"eps_low": 0.2, "eps_high": 0.28, "beta": 0.04}),
        dict(name="grpo_loss_bwd", spec="specs/loss/grpo_loss_bwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"eps_low": 0.2, "eps_high": 0.28, "beta": 0.04}),
        dict(name="ppo_clipped_loss_fwd", spec="specs/loss/ppo_clipped_loss_fwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"eps_low": 0.2, "eps_high": 0.2}),
        dict(name="ppo_clipped_loss_bwd", spec="specs/loss/ppo_clipped_loss_bwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"eps_low": 0.2, "eps_high": 0.2}),
        dict(name="focal_loss_fwd", spec="specs/loss/focal_loss_fwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"alpha": 0.25, "gamma": 2.0}),
        dict(name="focal_loss_bwd", spec="specs/loss/focal_loss_bwd.bean", dtypes=["f32"], opt=True,
             al={"N": 256}, ir={"N": 1029}, un={"N": 2053}, bsh=vec1d_3,
             sc={"alpha": 0.25, "gamma": 2.0}),

        # --- 4x Pattern-4 Attention (`reg_frag` + `optimize=True` + `absent` tile-skip) ---
        dict(name="gqa_flex_attention", spec="specs/attention/gqa_flex_attention.bean", dtypes=[None], opt=True,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 37, "Nkv": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 41, "Nkv": 47, "D": 64},
             bsh=attn_3,
             sc={"scale": 0.125, "softcap": 50.0, "window": 1024, "sinks": 64, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_flex_attn_fwd_lse", spec="specs/attention/gqa_flex_attn_fwd_lse.bean", dtypes=[None], opt=True,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 37, "Nkv": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 41, "Nkv": 47, "D": 64},
             bsh=attn_3,
             sc={"scale": 0.125, "softcap": 50.0, "window": 1024, "sinks": 64, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gated_attn_fwd", spec="specs/attention/gated_attn_fwd.bean", dtypes=[None], opt=True,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 37, "Nkv": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 41, "Nkv": 47, "D": 64},
             bsh=attn_3,
             sc={"scale": 0.125, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_flash_attn_absent_causal", spec="external/Bean/examples/gqa_flash_attn_absent.bean",
             dtypes=[None], opt=True, mc={"causal": 1},
             al={"B": 1, "H": 4, "H_kv": 2, "N": 32, "M": 32, "D": 64},
             ir={"B": 1, "H": 4, "H_kv": 2, "N": 37, "M": 53, "D": 64},
             un={"B": 2, "H": 4, "H_kv": 2, "N": 41, "M": 47, "D": 64},
             bsh=[
                 {"B": 4, "H": 16, "H_kv": 4, "N": 1024, "M": 1024, "D": 64},
                 {"B": 4, "H": 16, "H_kv": 4, "N": 2048, "M": 2048, "D": 64},
                 {"B": 4, "H": 32, "H_kv": 8, "N": 2048, "M": 2048, "D": 64},
             ],
             sc={"causal": 1, "gqa_groups": 4}),

        # --- 2x Pattern-2 Generalized TC-MMA FLCE (bf16, f16) ---
        dict(name="flce_fwd", spec="specs/loss/flce_fwd.bean", dtypes=["bf16", "f16"], opt=True,
             budget_override=flce_budget,
             al={"BT": 16, "D": 32, "V": 128}, ir={"BT": 17, "D": 37, "V": 131}, un={"BT": 19, "D": 48, "V": 192},
             bsh=[
                 {"BT": 256, "D": 512, "V": 4096},
                 {"BT": 512, "D": 1024, "V": 8192},
                 {"BT": 1024, "D": 1024, "V": 16384},
             ],
             sc={"z_loss_weight": 1e-4, "softcap": 30.0, "use_softcap": 0}),
    ]

    campaigns: List[Dict[str, Any]] = []
    for s in specs:
        for dt in s["dtypes"]:
            dt_tag = dt if dt is not None else "native"
            campaigns.append({
                "spec_path": str(REPO_ROOT / s["spec"]),
                "out_prefix": f"v03_580_{s['name']}_{dt_tag}",
                "dtype": dt,
                "mode_consts": s.get("mc"),
                "verify_dims_aligned": s["al"],
                "verify_dims_irregular": s["ir"],
                "verify_dims_unseen": s["un"],
                "bench_shapes": s["bsh"],
                "scalar_overrides": s.get("sc"),
                "budget": s.get("budget_override", 4096),
                "optimize": s.get("opt", True),
                "verify_strict": True,
                "run_random_baseline": True,
            })
    return campaigns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flce-budget", type=int, default=2048)
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--nvrtc-threads", type=int, default=8)
    args = ap.parse_args()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    campaigns = _build_campaigns(args.flce_budget)
    print(
        f"[v03_580] Launching {len(campaigns)} upgraded Bean 580fd93 campaigns across GPUs {gpu_ids} "
        f"| 16x 1D vec4 + 4x Pattern-4 reg_frag/absent + 2x Pattern-2 TC-MMA FLCE",
        flush=True,
    )
    t0 = time.perf_counter()
    results = evolve_campaigns_multi_gpu(campaigns, gpu_ids=gpu_ids, nvrtc_threads_per_gpu=args.nvrtc_threads)
    wall = time.perf_counter() - t0
    passed = sum(1 for r in results if r["evolved_best"]["passed"])
    strict = sum(1 for r in results if r["evolved_best"]["strict_v1_ok"])
    tot_evals = sum(int(r.get("tier1_evals", 0)) for r in results)

    summary = {
        "bean_commit": "580fd93",
        "wall_s": wall,
        "total": len(results),
        "passed": passed,
        "strict_v1": strict,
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
    out_p = CHECKPOINTS_DIR / "v03_580_upgrades_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[v03_580] COMPLETE in {wall/60:.2f} min | {passed}/{len(results)} passed | "
        f"strict_v1={strict}/{len(results)} | {tot_evals:,} evals -> {out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
