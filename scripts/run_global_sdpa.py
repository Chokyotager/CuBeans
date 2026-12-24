#!/usr/bin/env python3
"""Global-Only Lossy SDPA `.cbean` Evolution on cuda:0 (RTX 4080 SUPER).

Blocks local-only `sink_window` via `EvolutionConstraints(allowed_sparsity=("dense", "head_hybrid", "nsa_topk"))`
so 100% of evolution budget focuses on true global-capable attention:
  - `dense`: 100% dense global FlashAttention (`f8e4m3` / `bf16` / `f16`, softcap, temp scale, full v2 + @cuda schedules)
  - `head_hybrid`: global dense heads + sparse heads in the same layer (`g1/g2/g4` global heads)
  - `nsa_topk`: content-addressed global block top-K retrieval across the full sequence
"""

from __future__ import annotations

import time
import torch

import cubeans
from gemm.sparse_evo.attn_cbean import (
    DEFAULT_ATTN_SHAPES,
    LossyAttnRecord,
    export_attn_cbean_winners,
    run_lossy_attn_evolution,
)
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR


BUDGET_S = 1.80 * 3600.0  # 1.80h from ~10:11 UTC -> finishes ~11:59 UTC (before 12:14 UTC)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"overnight_052_global_sdpa_{arch}.json"
    cbean_dir = PORTFOLIOS_DIR / f"overnight_052_global_sdpa_cbeans_{arch}"

    constraints = cubeans.EvolutionConstraints(
        allowed_sparsity=("dense", "head_hybrid", "nsa_topk"),
    )

    print("=" * 88, flush=True)
    print(f"[GLOBAL-ONLY LOSSY SDPA] GPU={gpu_name} ({arch}, cuda:0) | budget={BUDGET_S/3600:.2f}h", flush=True)
    print(f"  Allowed families: dense (100% global), head_hybrid (global+SW heads), nsa_topk (global top-K)", flush=True)
    print(f"  Gate: fwd_rmse<=0.95, fwd_cos>=0.50 + live 20-step Transformer train probe", flush=True)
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
        pool_size=16,
        warmup_evals=10,
    )
    res = run_lossy_attn_evolution(
        time_budget_s=BUDGET_S,
        max_error=0.95,
        min_cosine=0.50,
        full_isa=True,
        fp8_only=False,
        constraints=constraints,
        optimizer=opt,
        compile_workers=2,
        multi_fidelity=True,
        shapes=DEFAULT_ATTN_SHAPES,
        device="cuda:0",
        seed=20261228,
        require_zero_spill=False,
        bench_iters=8,
        run_micro_probe=True,
        out_json=out_json,
        verbose=True,
    )
    pf = [LossyAttnRecord(**d) for d in res.get("pareto_front", [])]
    exp = export_attn_cbean_winners(pf, cbean_dir)
    print(
        f"\n=== GLOBAL-ONLY SDPA COMPLETE in {(time.perf_counter()-t0)/3600:.2f}h | "
        f"exported {len(exp)} verified .cbean capsules -> {cbean_dir} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
