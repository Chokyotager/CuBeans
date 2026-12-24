#!/usr/bin/env python3
"""Unrestricted Native FP8 -> FP8 GEMM `.cbean` Evolution (runs on idle cuda:1 in parallel with SDPA).

Fixes applied vs Phase 3 v1:
  - Full k_frac unlocked down to 0.125 (E12 / E18 / E25 / E31 / E38 / E50 / E62 / E75 / dense)
  - Direct 1-byte FP8 copy in fp8_pk_f8e4m3 + cached workspace buffers
  - FLOP-weighted total wall-time speedup across realistic compute-bound LLM shapes
    (qkv_4k 2048x4096x4096, mlp_4k 4096x4096x4096, mlp_8k 4096x8192x4096)
  - Full 122-op `.gbean v2` bytecode/const/schedule evolution + PTEMCSurrogateOptimizer
"""

from __future__ import annotations

import time
import torch

import cubeans
from gemm.sparse_evo.fp8_joint_cbean import (
    export_fp8_joint_cbean_winners,
    run_fp8_joint_cbean_evolution,
)
from gemm.sparse_evo.joint_cbean import JointCBeanRecord
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR


FP8_LLM_SHAPES = (
    ("qkv_4k", 2048, 4096, 4096),
    ("mlp_4k", 4096, 4096, 4096),
    ("mlp_8k", 4096, 8192, 4096),
)

BUDGET_S = 2.15 * 3600.0  # ~2.15h -> finishes ~11:57 UTC right alongside Phase 4 SDPA!


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:1")
    gpu_name = torch.cuda.get_device_name(dev)
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"overnight_052_fp8_gemm_v2_{arch}.json"
    cbean_dir = PORTFOLIOS_DIR / f"overnight_052_fp8_gemm_v2_cbeans_{arch}"

    print("=" * 88, flush=True)
    print(f"[FP8->FP8 GEMM v2 UNRESTRICTED] GPU={gpu_name} ({arch}, cuda:1) | budget={BUDGET_S/3600:.2f}h", flush=True)
    print(f"  Shapes: {FP8_LLM_SHAPES} | Gate: RMSE<=0.62, cos>=0.80 + live 20-step train probe", flush=True)
    print(f"  Output: {out_json}", flush=True)
    print("=" * 88, flush=True)

    opt = cubeans.PTEMCSurrogateOptimizer(
        n_replicas=10,
        t_min=0.02,
        t_max=1.60,
        adapt_temps=True,
        ehvi_weight=1.50,
        cma_prob=0.22,
        inner_schedule_steps=2,
        pool_size=20,
        warmup_evals=14,
    )
    res = run_fp8_joint_cbean_evolution(
        time_budget_s=BUDGET_S,
        max_error=0.62,
        min_cosine=0.80,
        full_isa=True,
        optimizer=opt,
        compile_workers=2,  # Light CPU footprint to leave cuda:0 SDPA undisturbed
        multi_fidelity=True,
        shapes=FP8_LLM_SHAPES,
        device="cuda:1",
        seed=20261227,
        require_zero_spill=False,
        bench_iters=8,
        run_micro_probe=True,
        out_json=out_json,
        verbose=True,
    )
    pf = [JointCBeanRecord(**d) for d in res.get("pareto_front", [])]
    exported = export_fp8_joint_cbean_winners(pf, cbean_dir)
    print(
        f"\n=== FP8->FP8 v2 COMPLETE in {(time.perf_counter()-t0)/3600:.2f}h | "
        f"exported {len(exported)} verified .cbean capsules -> {cbean_dir} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
