#!/usr/bin/env python3
"""Laissez-Faire Blank-Slate `.cbean` DAG Evolution: Global SDPA on cuda:0 (RTX 4080 SUPER).

Starts from ONE 1-stage naive dense causal FlashAttention `.cbean` (zero human hints).
Evaluates true GLOBAL causal attention against FlashAttention-2 across T = 1024, 2048, 4096.
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

import cubeans
from cubeans.evolve.cbean_dag import (
    evolve_cbean_dag,
    make_blank_slate_global_sdpa_cbean,
)
from gemm.sparse_evo.attn_cbean import make_realistic_attn_inputs
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR, _bench_l2_flushed_ms, _make_l2_flush_buffer


BUDGET_S = 35.0 * 60.0  # 35m focused run (~2,000+ clean evals on RTX 4080 SUPER)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"laissez_faire_global_sdpa_v2_{arch}.json"
    out_dir = PORTFOLIOS_DIR / f"laissez_faire_global_sdpa_v2_cbeans_{arch}"

    with torch.cuda.device(dev):
        flush = _make_l2_flush_buffer(dev, size_mb=64)
        workloads = []
        for idx, (nm, B, H, T, D) in enumerate((
            ("sdpa_2k", 4, 8, 2048, 128),
            ("sdpa_4k", 2, 8, 4096, 128),
            ("sdpa_8k", 1, 8, 8192, 128),
        )):
            # Use realistic RoPE + attention-sink + long-range retrieval keys (prevents uniform-averaging reward hacks!)
            Q, K, V, _ = make_realistic_attn_inputs(B, H, T, D, device=dev, seed=20261229 + idx * 97)
            sc = 1.0 / math.sqrt(float(D))
            ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True).float()
            base_ms = _bench_l2_flushed_ms(
                lambda Q=Q, K=K, V=V: F.scaled_dot_product_attention(Q, K, V, is_causal=True),
                flush, warmup=6, iters=12,
            )
            workloads.append({
                "name": nm,
                "inputs": {"Q": Q, "K": K, "V": V, "scale": sc},
                "ref": ref,
                "base_ms": base_ms,
                "flops": 2.0 * B * H * T * T * D,  # causal FLOPs = 0.5 * 4 * B*H*T^2*D
            })

    opt = cubeans.PTEMCSurrogateOptimizer(
        n_replicas=10,
        t_min=0.02,
        t_max=1.60,
        adapt_temps=True,
        ehvi_weight=1.50,
        inner_schedule_steps=2,
        pool_size=6,
        warmup_evals=10,
    )
    evolve_cbean_dag(
        make_blank_slate_global_sdpa_cbean(),
        workloads=workloads,
        primary_output="O",
        max_error=0.55,
        min_cosine=0.82,
        time_budget_s=BUDGET_S,
        optimizer=opt,
        compile_workers=8,
        device="cuda:0",
        seed=20261229,
        bench_iters=5,
        out_json=out_json,
        out_cbean_dir=out_dir,
        verbose=True,
    )
    print(f"\n=== LAISSEZ-FAIRE GLOBAL SDPA COMPLETE in {(time.perf_counter()-t0)/3600:.2f}h ===", flush=True)


if __name__ == "__main__":
    main()
