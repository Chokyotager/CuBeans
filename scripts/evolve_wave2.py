#!/usr/bin/env python3
"""Dual-GPU Evolution Campaign for All 35 Lean-Verified Wave-2 Specs
(P3 SSM/DeltaNet/Mamba/Sinkhorn/MoE/GRN-bwd + P4 Inference/Sampling + P5 GEMM/LoRA/Quant/Vision/Optim/Ops).

Runs `evolve_campaigns_multi_gpu` across GPUs (0, 1) with:
  - Fixed budget = 4,096 PT-DHMC + 4,096 matched-random (= 8,192 evals on large spaces)
  - Automatic single-pass exhaustive global optimum whenever `total_space <= 4,096`
  - 3 multi-shape regimes (`bench_shapes`: small / medium / large) for geometric-mean fitness
  - Strict Lean 4 `strict_v1` verification on every evolved champion + summary JSON report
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


def _build_wave2_specs(budget: int) -> List[Dict[str, Any]]:
    norm_3 = [{"R": 512, "D": 1024}, {"R": 2048, "D": 4096}, {"R": 4096, "D": 4096}]
    vec1d_3 = [{"N": 65536}, {"N": 1048576}, {"N": 4194304}]
    gemm_3 = [
        {"M": 256, "K": 512, "N": 512},
        {"M": 512, "K": 1024, "N": 1024},
        {"M": 1024, "K": 1024, "N": 1024},
    ]

    specs: List[Dict[str, Any]] = [
        # --- P3 SSM / DELTANET / MAMBA / SINKHORN (4) ---
        dict(name="gated_deltanet_step_fwd", spec="specs/ssm/gated_deltanet_step_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 16, "Ev": 32, "Ek": 32}, ir={"BH": 19, "Ev": 37, "Ek": 37}, un={"BH": 24, "Ev": 64, "Ek": 64},
             bsh=[{"BH": 64, "Ev": 64, "Ek": 64}, {"BH": 256, "Ev": 64, "Ek": 64}, {"BH": 512, "Ev": 128, "Ek": 128}],
             sc={"use_delta": 1}),
        dict(name="mamba_selective_state_step", spec="specs/ssm/mamba_selective_state_step.bean", tier="p3",
             dtypes=["f32"],
             al={"B": 8, "D": 64, "Ns": 16}, ir={"B": 7, "D": 71, "Ns": 19}, un={"B": 12, "D": 128, "Ns": 32},
             bsh=[{"B": 32, "D": 1024, "Ns": 16}, {"B": 64, "D": 2048, "Ns": 16}, {"B": 128, "D": 2048, "Ns": 32}]),
        dict(name="retnet_ssd_chunk_fwd", spec="specs/ssm/retnet_ssd_chunk_fwd.bean", tier="p3",
             dtypes=["f32"], optimize=False,
             al={"BH": 8, "M": 4, "Cq": 16, "Ck": 16, "E": 32}, ir={"BH": 7, "M": 3, "Cq": 19, "Ck": 19, "E": 37}, un={"BH": 8, "M": 5, "Cq": 32, "Ck": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 64, "M": 32, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 128, "M": 32, "Cq": 64, "Ck": 64, "E": 64}],
             sc={"is_causal": 1}),
        dict(name="sinkhorn_log_row_norm", spec="specs/ssm/sinkhorn_log_row_norm.bean", tier="p3",
             al={"B": 4, "R": 16, "C": 32}, ir={"B": 3, "R": 19, "C": 37}, un={"B": 5, "R": 24, "C": 64},
             bsh=[{"B": 16, "R": 64, "C": 64}, {"B": 32, "R": 128, "C": 128}, {"B": 64, "R": 256, "C": 256}]),

        # --- P3 GRN-v3 CHUNK BWD dW / dKw (2) ---
        dict(name="grn_chunk_output_bwd_dw", spec="specs/grn/grn_chunk_output_bwd_dw.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "Cq": 16, "Ck": 16, "E": 32}, ir={"BH": 7, "M": 3, "Cq": 19, "Ck": 19, "E": 37}, un={"BH": 8, "M": 5, "Cq": 32, "Ck": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 64, "M": 32, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 128, "M": 32, "Cq": 64, "Ck": 64, "E": 64}]),
        dict(name="grn_chunk_output_bwd_dkw", spec="specs/grn/grn_chunk_output_bwd_dkw.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "Cq": 16, "Ck": 16, "E": 32}, ir={"BH": 7, "M": 3, "Cq": 19, "Ck": 19, "E": 37}, un={"BH": 8, "M": 5, "Cq": 32, "Ck": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 64, "M": 32, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 128, "M": 32, "Cq": 64, "Ck": 64, "E": 64}]),

        # --- P3 MIXTURE OF EXPERTS (3) ---
        dict(name="moe_router_probs_zloss_fwd", spec="specs/moe/moe_router_probs_zloss_fwd.bean", tier="p3",
             al={"T": 32, "E": 16}, ir={"T": 37, "E": 19}, un={"T": 41, "E": 32},
             bsh=[{"T": 1024, "E": 8}, {"T": 4096, "E": 64}, {"T": 8192, "E": 128}],
             sc={"use_sigmoid": 0}),
        dict(name="moe_weighted_combine_fwd", spec="specs/moe/moe_weighted_combine_fwd.bean", tier="p3",
             al={"T": 32, "K": 4, "D": 64}, ir={"T": 37, "K": 3, "D": 71}, un={"T": 41, "K": 6, "D": 128},
             bsh=[{"T": 512, "K": 2, "D": 2048}, {"T": 2048, "K": 4, "D": 4096}, {"T": 4096, "K": 8, "D": 4096}]),
        dict(name="moe_weighted_combine_bwd", spec="specs/moe/moe_weighted_combine_bwd.bean", tier="p3",
             al={"T": 32, "K": 4, "D": 64}, ir={"T": 37, "K": 3, "D": 71}, un={"T": 41, "K": 6, "D": 128},
             bsh=[{"T": 512, "K": 2, "D": 2048}, {"T": 2048, "K": 4, "D": 4096}, {"T": 4096, "K": 8, "D": 4096}]),

        # --- P1/P2 ACTIVATIONS, NORMS, POINTWISE LOSSES (7) ---
        dict(name="unary_activations_fwd", spec="specs/act/unary_activations_fwd.bean", tier="p3",
             optimize=False,
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"neg_slope": 0.01, "mode": 1}),
        dict(name="unary_activations_bwd", spec="specs/act/unary_activations_bwd.bean", tier="p3",
             optimize=False,
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"neg_slope": 0.01, "mode": 1}),
        dict(name="groupnorm_fwd", spec="specs/norm/groupnorm_fwd.bean", tier="p3",
             al={"B": 4, "G": 8, "K": 64}, ir={"B": 3, "G": 7, "K": 71}, un={"B": 5, "G": 16, "K": 128},
             bsh=[{"B": 16, "G": 32, "K": 512}, {"B": 32, "G": 32, "K": 2048}, {"B": 64, "G": 32, "K": 4096}],
             sc={"eps": 1e-5}),
        dict(name="l2norm_fwd", spec="specs/norm/l2norm_fwd.bean", tier="p3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-6}),
        dict(name="l2norm_bwd", spec="specs/norm/l2norm_bwd.bean", tier="p3",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=norm_3, sc={"eps": 1e-6}),
        dict(name="pointwise_losses_fwd", spec="specs/loss/pointwise_losses_fwd.bean", tier="p3",
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"delta": 1.0, "mode": 3}),
        dict(name="pointwise_losses_bwd", spec="specs/loss/pointwise_losses_bwd.bean", tier="p3",
             optimize=False,
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3, sc={"delta": 1.0, "mode": 3}),

        # --- P4 INFERENCE & SAMPLING (5) ---
        dict(name="flash_decoding_split_kv_fwd", spec="specs/infer/flash_decoding_split_kv_fwd.bean", tier="p4",
             dtypes=["f32"],
             al={"BH": 8, "BH_kv": 2, "S": 4, "K_split": 16, "D": 32},
             ir={"BH": 6, "BH_kv": 2, "S": 3, "K_split": 19, "D": 37},
             un={"BH": 8, "BH_kv": 4, "S": 5, "K_split": 32, "D": 64},
             bsh=[
                 {"BH": 32, "BH_kv": 8, "S": 8, "K_split": 128, "D": 64},
                 {"BH": 64, "BH_kv": 16, "S": 16, "K_split": 256, "D": 64},
                 {"BH": 64, "BH_kv": 16, "S": 32, "K_split": 256, "D": 128},
             ],
             sc={"scale": 0.125, "softcap": 30.0, "gqa_groups": 4}),
        dict(name="attn_state_merge_fwd", spec="specs/infer/attn_state_merge_fwd.bean", tier="p4",
             dtypes=["f32"],
             al={"B": 4, "H": 8, "S": 8, "D": 64}, ir={"B": 3, "H": 7, "S": 7, "D": 71}, un={"B": 5, "H": 8, "S": 12, "D": 128},
             bsh=[{"B": 16, "H": 32, "S": 16, "D": 64}, {"B": 32, "H": 32, "S": 32, "D": 128}, {"B": 64, "H": 32, "S": 32, "D": 128}]),
        dict(name="kv_cache_layout_quant_fwd", spec="specs/infer/kv_cache_layout_quant_fwd.bean", tier="p4",
             al={"B": 2, "S": 16, "H_kv": 4, "D": 64}, ir={"B": 2, "S": 19, "H_kv": 3, "D": 71}, un={"B": 3, "S": 24, "H_kv": 4, "D": 128},
             bsh=[{"B": 4, "S": 512, "H_kv": 8, "D": 128}, {"B": 8, "S": 1024, "H_kv": 8, "D": 128}, {"B": 16, "S": 1024, "H_kv": 8, "D": 128}],
             sc={"qmax": 127.0, "eps": 1e-6}),
        dict(name="logits_process_entropy_fwd", spec="specs/infer/logits_process_entropy_fwd.bean", tier="p4",
             optimize=False,
             al={"B": 8, "V": 128}, ir={"B": 7, "V": 131}, un={"B": 11, "V": 256},
             bsh=[{"B": 32, "V": 32768}, {"B": 64, "V": 65536}, {"B": 128, "V": 128256}],
             sc={"inv_temp": 1.25, "softcap": 30.0, "use_softcap": 1}),
        dict(name="gumbel_max_score_fwd", spec="specs/infer/gumbel_max_score_fwd.bean", tier="p4",
             al={"B": 8, "V": 128}, ir={"B": 7, "V": 131}, un={"B": 11, "V": 256},
             bsh=[{"B": 32, "V": 32768}, {"B": 64, "V": 65536}, {"B": 128, "V": 128256}],
             sc={"inv_temp": 1.0, "use_gumbel": 1}),

        # --- P5 GEMM / LORA / QUANT / VISION / OPS / OPTIMISERS (14) ---
        dict(name="dense_gemm_epilogue_fwd", spec="specs/gemm/dense_gemm_epilogue_fwd.bean", tier="p5",
             dtypes=["bf16", "f16", "f32"],
             al={"M": 32, "K": 64, "N": 32}, ir={"M": 37, "K": 71, "N": 41}, un={"M": 48, "K": 96, "N": 64},
             bsh=gemm_3, sc={"alpha": 1.0, "beta": 1.0, "bias_scale": 1.0, "act_mode": 1}),
        dict(name="batched_gemm_fwd", spec="specs/gemm/batched_gemm_fwd.bean", tier="p5",
             dtypes=["bf16", "f16", "f32"],
             al={"B": 4, "M": 32, "K": 64, "N": 32}, ir={"B": 3, "M": 37, "K": 71, "N": 41}, un={"B": 5, "M": 48, "K": 96, "N": 64},
             bsh=[{"B": 8, "M": 128, "K": 256, "N": 256}, {"B": 16, "M": 256, "K": 512, "N": 512}, {"B": 32, "M": 256, "K": 512, "N": 512}],
             sc={"alpha": 1.0, "beta": 0.5}),
        dict(name="lora_fused_fwd", spec="specs/gemm/lora_fused_fwd.bean", tier="p5",
             dtypes=["bf16", "f16", "f32"],
             al={"M": 32, "K": 64, "N": 32, "R": 16}, ir={"M": 37, "K": 71, "N": 41, "R": 16}, un={"M": 48, "K": 96, "N": 64, "R": 32},
             bsh=[{"M": 256, "K": 512, "N": 512, "R": 16}, {"M": 512, "K": 1024, "N": 1024, "R": 32}, {"M": 1024, "K": 1024, "N": 1024, "R": 64}],
             sc={"lora_scale": 0.5}),
        dict(name="per_token_absmax_quant_fwd", spec="specs/quant/per_token_absmax_quant_fwd.bean", tier="p5",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"qmax": 127.0, "eps": 1e-6}),
        dict(name="rmsnorm_quant_fwd", spec="specs/quant/rmsnorm_quant_fwd.bean", tier="p5",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0, "res_scale": 1.0, "qmax": 127.0, "q_eps": 1e-6}),
        dict(name="groupwise_dequant_gemm_fwd", spec="specs/quant/groupwise_dequant_gemm_fwd.bean", tier="p5",
             dtypes=["f32"],
             al={"M": 32, "K": 64, "N": 32, "Ng": 4}, ir={"M": 37, "K": 64, "N": 41, "Ng": 4}, un={"M": 48, "K": 128, "N": 64, "Ng": 8},
             bsh=[{"M": 128, "K": 512, "N": 512, "Ng": 32}, {"M": 256, "K": 1024, "N": 1024, "Ng": 64}, {"M": 512, "K": 1024, "N": 1024, "Ng": 64}],
             sc={"group_size": 16}),
        dict(name="conv2d_pointwise_fwd", spec="specs/vision/conv2d_pointwise_fwd.bean", tier="p5",
             dtypes=["bf16", "f16", "f32"],
             al={"B": 2, "HW": 64, "Cin": 32, "Cout": 32}, ir={"B": 3, "HW": 71, "Cin": 37, "Cout": 41}, un={"B": 4, "HW": 96, "Cin": 64, "Cout": 64},
             bsh=[{"B": 4, "HW": 256, "Cin": 256, "Cout": 256}, {"B": 8, "HW": 256, "Cin": 512, "Cout": 512}, {"B": 16, "HW": 256, "Cin": 512, "Cout": 512}],
             sc={"act_mode": 1}),
        dict(name="pool_reduce_fwd", spec="specs/vision/pool_reduce_fwd.bean", tier="p5",
             al={"B": 4, "C": 16, "P": 64}, ir={"B": 3, "C": 19, "P": 71}, un={"B": 5, "C": 32, "P": 128},
             bsh=[{"B": 16, "C": 256, "P": 196}, {"B": 32, "C": 512, "P": 256}, {"B": 64, "C": 512, "P": 512}],
             sc={"mode": 0}),
        dict(name="batched_transpose_fwd", spec="specs/ops/batched_transpose_fwd.bean", tier="p5",
             al={"B": 4, "M": 32, "N": 64}, ir={"B": 3, "M": 37, "N": 71}, un={"B": 5, "M": 48, "N": 96},
             bsh=[{"B": 16, "M": 512, "N": 512}, {"B": 32, "M": 1024, "N": 1024}, {"B": 64, "M": 1024, "N": 1024}]),
        dict(name="row_stats_reduce_fwd", spec="specs/ops/row_stats_reduce_fwd.bean", tier="p5",
             al={"R": 32, "C": 64}, ir={"R": 37, "C": 131}, un={"R": 41, "C": 192},
             bsh=[{"R": 512, "C": 1024}, {"R": 2048, "C": 4096}, {"R": 4096, "C": 4096}]),
        dict(name="fused_lion_step", spec="specs/optim/fused_lion_step.bean", tier="p5",
             dtypes=["f32"], optimize=False,
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"lr": 1e-4, "beta1": 0.9, "beta2": 0.99, "wd": 0.01}),
        dict(name="fused_sgd_momentum", spec="specs/optim/fused_sgd_momentum.bean", tier="p5",
             dtypes=["f32"],
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"lr": 1e-3, "momentum": 0.9, "wd": 0.01, "nesterov": 1}),
        dict(name="grad_unscale_clip_fwd", spec="specs/optim/grad_unscale_clip_fwd.bean", tier="p5",
             dtypes=["f32"],
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"inv_loss_scale": 0.5, "grad_norm": 2.0, "max_norm": 1.0, "eps": 1e-6}),
        dict(name="ema_param_update", spec="specs/optim/ema_param_update.bean", tier="p5",
             dtypes=["f32"],
             al={"N": 256}, ir={"N": 257}, un={"N": 389}, bsh=vec1d_3,
             sc={"decay": 0.999}),
    ]

    campaigns: List[Dict[str, Any]] = []
    for s in specs:
        dtypes = s.get("dtypes", ["bf16", "f16", "f32"])
        for dt in dtypes:
            dt_tag = dt if dt is not None else "native"
            campaigns.append({
                "spec_path": str(REPO_ROOT / s["spec"]),
                "out_prefix": f"wave2_{s['tier']}_{s['name']}_{dt_tag}",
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
    all_campaigns = _build_wave2_specs(args.budget)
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
        f"[wave2] Launching {len(campaigns)} campaigns ({len(cached_results)} resumed) "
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
    out_path = CHECKPOINTS_DIR / "wave2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("=" * 96, flush=True)
    print(
        f"[wave2] COMPLETE in {wall/60:.2f} min | {passed}/{len(results)} passed | "
        f"strict_v1={strict_ok}/{len(results)} | {tot_evals:,} evals ({tot_evals/max(wall,1e-6):.1f} evals/s)",
        flush=True,
    )
    print(f"[wave2] Report written to {out_path}", flush=True)
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
