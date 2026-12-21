#!/usr/bin/env python3
"""Dual-GPU Evolution Campaign for All 26 Lean-Verified Wave-3 Specs
(Saved-Stats LayerNorm/RMSNorm, AdaLN-Zero fwd/bwd, Gated RMSNorm, Bias+Res+LN,
InstanceNorm, QKV-Bias+RoPE, Rotary Freq Cache, Emb+Pos+LN, Selective LogSoftmax,
Vector Norm, Dot/CosSim, Focal fwd/bwd, PPO fwd/bwd, GRPO/RLOO Adv, Schulman KL,
Adagrad, RMSProp, AdEMAMix, Gated 4D GQA FlashAttention, Short Causal Conv1D).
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


def _build_wave3_specs(budget: int) -> List[Dict[str, Any]]:
    norm_3 = [{"R": 512, "D": 1024}, {"R": 2048, "D": 4096}, {"R": 4096, "D": 4096}]
    vec1d_3 = [{"N": 65536}, {"N": 1048576}, {"N": 4194304}]
    rope_3 = [{"BH": 16, "T": 512, "Dh": 64}, {"BH": 32, "T": 1024, "Dh": 64}, {"BH": 64, "T": 2048, "Dh": 64}]

    specs: List[Dict[str, Any]] = [
        # --- SAVED-STATS NORMS & ADALN-ZERO (9) ---
        dict(name="layernorm_fwd_stats", spec="specs/norm/layernorm_fwd_stats.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-5}),
        dict(name="layernorm_bwd_saved", spec="specs/norm/layernorm_bwd_saved.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3),
        dict(name="rmsnorm_fwd_stats", spec="specs/norm/rmsnorm_fwd_stats.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0}),
        dict(name="rmsnorm_bwd_saved", spec="specs/norm/rmsnorm_bwd_saved.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"weight_offset": 0.0}),
        dict(name="adaln_zero_fwd", spec="specs/norm/adaln_zero_fwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-5}),
        dict(name="adaln_zero_bwd", spec="specs/norm/adaln_zero_bwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3),
        dict(name="gated_rmsnorm_fwd", spec="specs/norm/gated_rmsnorm_fwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-5}),
        dict(name="bias_res_layernorm_fwd", spec="specs/norm/bias_res_layernorm_fwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-5}),
        dict(name="instance_norm_fwd", spec="specs/norm/instance_norm_fwd.bean", tier="w3",
             al={"N": 4, "C": 16, "L": 64}, ir={"N": 3, "C": 17, "L": 71}, un={"N": 5, "C": 32, "L": 128},
             bsh=[{"N": 16, "C": 64, "L": 256}, {"N": 32, "C": 128, "L": 1024}, {"N": 32, "C": 256, "L": 1024}],
             sc={"eps": 1e-5}),

        # --- POS / QKV / SOFTMAX / OPS (6) ---
        dict(name="qkv_bias_rope_fwd", spec="specs/pos/qkv_bias_rope_fwd.bean", tier="w3",
             al={"BH": 4, "T": 32, "Dh": 32}, ir={"BH": 5, "T": 29, "Dh": 37}, un={"BH": 3, "T": 41, "Dh": 48}, bsh=rope_3),
        dict(name="rotary_freq_cache_fwd", spec="specs/pos/rotary_freq_cache_fwd.bean", tier="w3",
             al={"T": 64, "Dh": 64}, ir={"T": 71, "Dh": 64}, un={"T": 128, "Dh": 128},
             bsh=[{"T": 2048, "Dh": 64}, {"T": 8192, "Dh": 64}, {"T": 16384, "Dh": 128}], sc={"scale": 1.0}),
        dict(name="embedding_pos_layernorm_fwd", spec="specs/pos/embedding_pos_layernorm_fwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3,
             sc={"pos_scale": 1.0, "eps": 1e-5}),
        dict(name="selective_log_softmax_fwd", spec="specs/softmax/selective_log_softmax_fwd.bean", tier="w3",
             al={"R": 32, "V": 128}, ir={"R": 37, "V": 131}, un={"R": 41, "V": 256},
             bsh=[{"R": 256, "V": 8192}, {"R": 1024, "V": 32768}, {"R": 2048, "V": 32768}], sc={"inv_temp": 1.0}),
        dict(name="vector_norm_reduce_fwd", spec="specs/ops/vector_norm_reduce_fwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-6}),
        dict(name="dot_product_reduce_fwd", spec="specs/ops/dot_product_reduce_fwd.bean", tier="w3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-6}),

        # --- LOSSES & RL ALIGNMENT (6) ---
        dict(name="focal_loss_fwd", spec="specs/loss/focal_loss_fwd.bean", tier="w3",
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"alpha": 0.25, "gamma": 2.0}),
        dict(name="focal_loss_bwd", spec="specs/loss/focal_loss_bwd.bean", tier="w3",
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"alpha": 0.25, "gamma": 2.0}),
        dict(name="ppo_clipped_loss_fwd", spec="specs/loss/ppo_clipped_loss_fwd.bean", tier="w3",
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"eps_clip": 0.2, "ent_coef": 0.01}),
        dict(name="ppo_clipped_loss_bwd", spec="specs/loss/ppo_clipped_loss_bwd.bean", tier="w3",
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"eps_clip": 0.2}),
        dict(name="group_advantage_norm_fwd", spec="specs/loss/group_advantage_norm_fwd.bean", tier="w3",
             al={"B": 16, "G": 16}, ir={"B": 19, "G": 17}, un={"B": 24, "G": 32},
             bsh=[{"B": 256, "G": 16}, {"B": 1024, "G": 64}, {"B": 2048, "G": 64}], sc={"eps": 1e-6, "use_rloo": 0}),
        dict(name="kl_penalty_estimators_fwd", spec="specs/loss/kl_penalty_estimators_fwd.bean", tier="w3",
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"beta": 0.05, "mode": 2}),

        # --- OPTIMISERS (3) ---
        dict(name="fused_adagrad_step", spec="specs/optim/fused_adagrad_step.bean", tier="w3",
             dtypes=["f32"], al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"lr": 1e-2, "wd": 0.01, "eps": 1e-6}),
        dict(name="fused_rmsprop_step", spec="specs/optim/fused_rmsprop_step.bean", tier="w3",
             dtypes=["f32"], al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"lr": 1e-3, "alpha": 0.99, "momentum": 0.9, "wd": 0.01, "eps": 1e-6}),
        dict(name="fused_ademamix_step", spec="specs/optim/fused_ademamix_step.bean", tier="w3",
             dtypes=["f32"], al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "beta3": 0.9999, "alpha": 5.0, "wd": 0.01, "eps": 1e-8, "inv_bc1": 1.1, "inv_bc2": 1.01}),

        # --- ATTENTION & SSM CONV1D (2) ---
        dict(name="gated_attn_fwd", spec="specs/attention/gated_attn_fwd.bean", tier="w3",
             dtypes=[None], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 32},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 29, "Nkv": 31, "D": 37},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 48, "Nkv": 48, "D": 64},
             bsh=[
                 {"B": 2, "H": 8, "H_kv": 2, "Nq": 256, "Nkv": 256, "D": 64},
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 512, "Nkv": 512, "D": 64},
                 {"B": 2, "H": 16, "H_kv": 4, "Nq": 1024, "Nkv": 1024, "D": 64},
             ],
             sc={"scale": 0.125, "is_causal": 1, "gqa_groups": 4}),
        dict(name="short_causal_conv1d_fwd", spec="specs/ssm/short_causal_conv1d_fwd.bean", tier="w3",
             optimize=False,
             al={"B": 2, "C": 32, "LP": 35, "L": 32, "K": 4},
             ir={"B": 2, "C": 37, "LP": 34, "L": 31, "K": 4},
             un={"B": 3, "C": 64, "LP": 51, "L": 48, "K": 4},
             bsh=[
                 {"B": 4, "C": 256, "LP": 515, "L": 512, "K": 4},
                 {"B": 4, "C": 512, "LP": 1027, "L": 1024, "K": 4},
                 {"B": 8, "C": 1024, "LP": 1027, "L": 1024, "K": 4},
             ],
             sc={"use_silu": 1}),
    ]

    campaigns: List[Dict[str, Any]] = []
    for s in specs:
        dtypes = s.get("dtypes", ["bf16", "f16", "f32"])
        for dt in dtypes:
            dt_tag = dt if dt is not None else "native"
            campaigns.append({
                "spec_path": str(REPO_ROOT / s["spec"]),
                "out_prefix": f"wave3_{s['tier']}_{s['name']}_{dt_tag}",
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
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_campaigns = _build_wave3_specs(args.budget)
    cached_results: List[Dict[str, Any]] = []
    campaigns: List[Dict[str, Any]] = []
    for c in all_campaigns:
        rp = CHECKPOINTS_DIR / f"{c['out_prefix']}_report.json"
        if args.resume and rp.exists():
            try:
                rep = json.loads(rp.read_text())
                if rep.get("evolved_best", {}).get("passed"):
                    cached_results.append(rep)
                    continue
            except Exception:
                pass
        campaigns.append(c)

    print(
        f"[wave3] Launching {len(campaigns)} campaigns ({len(cached_results)} resumed) "
        f"across GPUs {gpu_ids} | budget={args.budget} | 3 multi-shape regimes",
        flush=True,
    )
    t0 = time.perf_counter()
    new_results = evolve_campaigns_multi_gpu(
        campaigns,
        gpu_ids=gpu_ids,
        nvrtc_threads_per_gpu=args.nvrtc_threads,
    ) if campaigns else []
    results = cached_results + new_results
    wall = time.perf_counter() - t0
    passed = sum(1 for r in results if r["evolved_best"]["passed"])
    strict_ok = sum(1 for r in results if r["evolved_best"].get("strict_v1_ok") is True)
    tot_evals = sum(r["tier1_evals"] for r in results)
    summary = {
        "campaigns": len(results),
        "passed": passed,
        "strict_v1_ok": strict_ok,
        "total_tier1_evals": tot_evals,
        "wall_s": round(wall, 2),
        "agg_evals_per_sec": round(tot_evals / max(wall, 1e-6), 2),
        "results": [
            {
                "out_prefix": r["out_prefix"],
                "total_space": r["total_space"],
                "exhaustive": r["exhaustive_global_opt"],
                "seed_ms": r["seed"]["cand_ms"],
                "rand_ms": r["matched_random_best"]["cand_ms"],
                "best_ms": r["evolved_best"]["cand_ms"],
                "speedup_vs_seed": r["speedup_vs_seed"],
                "speedup_vs_rand": r["speedup_vs_matched_random"],
                "strict_v1_ok": r["evolved_best"].get("strict_v1_ok"),
                "tier1_evals": r["tier1_evals"],
            }
            for r in results
        ],
    }
    out_path = CHECKPOINTS_DIR / "wave3_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("=" * 96, flush=True)
    print(
        f"[wave3] COMPLETE in {wall/60:.2f} min | {passed}/{len(results)} passed | "
        f"strict_v1={strict_ok}/{len(results)} | {tot_evals:,} evals ({tot_evals/max(wall,1e-6):.1f} evals/s)",
        flush=True,
    )
    print(f"[wave3] Report written to {out_path}", flush=True)
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
