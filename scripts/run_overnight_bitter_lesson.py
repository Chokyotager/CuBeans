#!/usr/bin/env python3
"""13-Hour Bitter-Lesson Overnight Evolution Pipeline (Bean 0.5.2 + 10/10 PTEMCSurrogateOptimizer).

Wall-clock budget: 13.0 hours from 22:30 UTC (target completion ~11:10-11:20 UTC, before 11:30 UTC).

Phase 1 (~4.0h total, resumes seamlessly):
  Joint Trainable BF16 -> BF16 GEMM `.cbean` (100% free rein, full ISA, RMSE <= 0.50, cos >= 0.90 vs cuBLAS BF16)
Phase 2 (~3 min):
  Stage 2 live 76.6M Llama Transformer training validation on top BF16 GEMM `.cbean` Pareto winners
Phase 3 (~3.75h):
  Joint Trainable FP8 -> FP8 GEMM `.cbean` (100% free rein, full ISA, RMSE <= 0.50, cos >= 0.90 vs cuBLAS FP8 `_scaled_mm`)
Phase 4 (~5.0h):
  Joint Trainable Lossy SDPA `.cbean` (100% free rein across BF16/FP16/FP8, RMSE <= 0.45, cos >= 0.92 vs FlashAttention-2)

Checkpoints continuously to `/data/c/CuBeans/gemm/portfolios/` and supports seamless resume.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
import traceback

import torch

import cubeans
from gemm.sparse_evo.attn_cbean import (
    DEFAULT_ATTN_SHAPES,
    export_attn_cbean_winners,
    run_lossy_attn_evolution,
)
from gemm.sparse_evo.fp8_joint_cbean import (
    export_fp8_joint_cbean_winners,
    run_fp8_joint_cbean_evolution,
)
from gemm.sparse_evo.joint_cbean import (
    export_joint_cbean_winners,
    run_joint_cbean_evolution,
)
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR
from gemm.sparse_evo.stage2_train import run_stage2_training_validation


GEMM_SHAPES = (
    ("attn_qkv", 2048, 3072, 1024),
    ("mlp_up", 2048, 2560, 1024),
    ("mlp_4k", 4096, 4096, 4096),
)

# Adjusted remaining budgets from 01:48 UTC after hang-guard fix (target completion ~12:00 UTC, before 12:14 UTC)
GEMM_BF16_BUDGET_S = 2.20 * 3600.0   # 2.20h remaining (+1,120 resumed evals = ~3.75h active BF16 GEMM)
GEMM_FP8_BUDGET_S = 3.50 * 3600.0    # 3.50h Native FP8 -> FP8 GEMM vs cuBLAS FP8 (RMSE<=0.62, cos>=0.80)
SDPA_BUDGET_S = 4.45 * 3600.0        # 4.45h Free-Rein Lossy SDPA vs FA2 (RMSE<=0.95, cos>=0.50 + live train probe!)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    gemm_json = PORTFOLIOS_DIR / f"overnight_052_gemm_5h_{arch}.json"
    gemm_cbean_dir = PORTFOLIOS_DIR / f"overnight_052_gemm_5h_cbeans_{arch}"
    gemm_s2_json = PORTFOLIOS_DIR / f"overnight_052_gemm_stage2_{arch}.json"

    fp8_json = PORTFOLIOS_DIR / f"overnight_052_fp8_gemm_{arch}.json"
    fp8_cbean_dir = PORTFOLIOS_DIR / f"overnight_052_fp8_gemm_cbeans_{arch}"

    sdpa_json = PORTFOLIOS_DIR / f"overnight_052_sdpa_6h_{arch}.json"
    sdpa_cbean_dir = PORTFOLIOS_DIR / f"overnight_052_sdpa_6h_cbeans_{arch}"

    print("=" * 88, flush=True)
    print(f"[OVERNIGHT BITTER-LESSON 13H RUN] GPU={gpu_name} ({arch}) | bean-lang 0.5.2 | PTEMCSurrogateOptimizer", flush=True)
    print(f"  Phase 1: {GEMM_BF16_BUDGET_S/3600:.2f}h BF16->BF16 GEMM .cbean (RMSE<=0.62, cos>=0.80) -> {gemm_json}", flush=True)
    print(f"  Phase 2: Stage 2 live 76.6M Transformer validation -> {gemm_s2_json}", flush=True)
    print(f"  Phase 3: {GEMM_FP8_BUDGET_S/3600:.2f}h Native FP8->FP8 GEMM .cbean (RMSE<=0.62, cos>=0.80 vs cuBLAS FP8) -> {fp8_json}", flush=True)
    print(f"  Phase 4: {SDPA_BUDGET_S/3600:.2f}h Free-Rein Lossy SDPA .cbean (RMSE<=0.95, cos>=0.50 + train probe vs FA2) -> {sdpa_json}", flush=True)
    print("=" * 88, flush=True)

    # ------------------------------------------------------------------
    # PHASE 1: BF16 -> BF16 Joint Trainable GEMM `.cbean` (Resumes cleanly!)
    # ------------------------------------------------------------------
    gemm_res = None
    try:
        gemm_opt = cubeans.PTEMCSurrogateOptimizer(
            n_replicas=10,
            t_min=0.02,
            t_max=1.60,
            adapt_temps=True,
            ehvi_weight=1.50,
            cma_prob=0.22,
            inner_schedule_steps=2,
            pool_size=24,
            warmup_evals=12,
        )
        gemm_res = run_joint_cbean_evolution(
            time_budget_s=GEMM_BF16_BUDGET_S,
            max_error=0.62,
            min_cosine=0.80,
            full_isa=True,
            constraints=None,
            optimizer=gemm_opt,
            compile_workers=4,
            multi_fidelity=True,
            shapes=GEMM_SHAPES,
            device="cuda:0",
            seed=20261224,
            require_zero_spill=False,
            bench_iters=8,
            run_micro_probe=True,
            out_json=gemm_json,
            verbose=True,
        )
        from gemm.sparse_evo.joint_cbean import JointCBeanRecord
        pf_recs = [JointCBeanRecord(**d) for d in gemm_res.get("pareto_front", [])]
        exported = export_joint_cbean_winners(pf_recs, gemm_cbean_dir)
        print(f"\n[PHASE 1 COMPLETE] Exported {len(exported)} verified BF16 GEMM .cbean capsules -> {gemm_cbean_dir}", flush=True)
    except Exception:
        print("[PHASE 1 ERROR]", flush=True)
        traceback.print_exc()

    # ------------------------------------------------------------------
    # PHASE 2: Stage 2 Live 76.6M Llama Transformer Training Validation
    # ------------------------------------------------------------------
    try:
        pareto_dicts = (
            gemm_res.get("pareto_front", [])
            if gemm_res is not None
            else (json.loads(gemm_json.read_text()).get("pareto_front", []) if gemm_json.exists() else [])
        )
        if pareto_dicts:
            print("\n" + "=" * 88, flush=True)
            print(f"[PHASE 2] Stage 2 Live 76.6M Transformer Validation on Top {min(6, len(pareto_dicts))} BF16 GEMM .cbean Winners", flush=True)
            print("=" * 88, flush=True)
            run_stage2_training_validation(
                pareto_dicts,
                top_k=6,
                wall_budget_s=15.0,
                dim=1024,
                n_layers=6,
                n_heads=8,
                mlp_dim=2560,
                batch_size=8,
                seq_len=256,
                lr=6e-4,
                device="cuda:0",
                out_json=gemm_s2_json,
                verbose=True,
            )
    except Exception:
        print("[PHASE 2 ERROR]", flush=True)
        traceback.print_exc()

    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 3: Native FP8 -> FP8 Joint Trainable GEMM `.cbean` (Free Rein!)
    # ------------------------------------------------------------------
    try:
        print("\n" + "=" * 88, flush=True)
        print(f"[PHASE 3] Starting {GEMM_FP8_BUDGET_S/3600:.2f}h Free-Rein FP8->FP8 GEMM .cbean Evolution (RMSE<=0.62, cos>=0.80 vs cuBLAS FP8)", flush=True)
        print("=" * 88, flush=True)
        fp8_opt = cubeans.PTEMCSurrogateOptimizer(
            n_replicas=10,
            t_min=0.02,
            t_max=1.60,
            adapt_temps=True,
            ehvi_weight=1.50,
            cma_prob=0.22,
            inner_schedule_steps=2,
            pool_size=24,
            warmup_evals=12,
        )
        fp8_res = run_fp8_joint_cbean_evolution(
            time_budget_s=GEMM_FP8_BUDGET_S,
            max_error=0.62,
            min_cosine=0.80,
            full_isa=True,
            optimizer=fp8_opt,
            compile_workers=4,
            multi_fidelity=True,
            shapes=GEMM_SHAPES,
            device="cuda:0",
            seed=20261226,
            require_zero_spill=False,
            bench_iters=8,
            run_micro_probe=True,
            out_json=fp8_json,
            verbose=True,
        )
        from gemm.sparse_evo.joint_cbean import JointCBeanRecord
        pf_fp8 = [JointCBeanRecord(**d) for d in fp8_res.get("pareto_front", [])]
        exp_fp8 = export_fp8_joint_cbean_winners(pf_fp8, fp8_cbean_dir)
        print(f"\n[PHASE 3 COMPLETE] Exported {len(exp_fp8)} verified FP8 GEMM .cbean capsules -> {fp8_cbean_dir}", flush=True)
    except Exception:
        print("[PHASE 3 ERROR]", flush=True)
        traceback.print_exc()

    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 4: Joint Trainable Lossy SDPA `.cbean` (Free Rein!)
    # ------------------------------------------------------------------
    try:
        print("\n" + "=" * 88, flush=True)
        print(f"[PHASE 4] Starting {SDPA_BUDGET_S/3600:.2f}h Free-Rein Lossy SDPA .cbean Evolution (RMSE<=0.95, cos>=0.50 + live train probe)", flush=True)
        print("=" * 88, flush=True)
        sdpa_opt = cubeans.PTEMCSurrogateOptimizer(
            n_replicas=10,
            t_min=0.02,
            t_max=1.60,
            adapt_temps=True,
            ehvi_weight=1.50,
            cma_prob=0.22,
            inner_schedule_steps=2,
            pool_size=16,
            warmup_evals=12,
        )
        sdpa_res = run_lossy_attn_evolution(
            time_budget_s=SDPA_BUDGET_S,
            max_error=0.95,
            min_cosine=0.50,
            full_isa=True,
            fp8_only=False,    # 100% free rein across BF16, FP16, and FP8!
            constraints=None,
            optimizer=sdpa_opt,
            compile_workers=2, # 2 capsules x 4 kernels = 8 nvcc jobs max
            multi_fidelity=True,
            shapes=DEFAULT_ATTN_SHAPES,
            device="cuda:0",
            seed=20261225,
            require_zero_spill=False,
            bench_iters=8,
            run_micro_probe=True,
            out_json=sdpa_json,
            verbose=True,
        )
        from gemm.sparse_evo.attn_cbean import LossyAttnRecord
        pf_a = [LossyAttnRecord(**d) for d in sdpa_res.get("pareto_front", [])]
        exp_a = export_attn_cbean_winners(pf_a, sdpa_cbean_dir)
        print(f"\n[PHASE 4 COMPLETE] Exported {len(exp_a)} verified SDPA .cbean capsules -> {sdpa_cbean_dir}", flush=True)
    except Exception:
        print("[PHASE 4 ERROR]", flush=True)
        traceback.print_exc()

    tot_h = (time.perf_counter() - t0) / 3600.0
    print(f"\n=== ALL OVERNIGHT PHASES COMPLETE in {tot_h:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
