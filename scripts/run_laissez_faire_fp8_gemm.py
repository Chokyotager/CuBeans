#!/usr/bin/env python3
"""Laissez-Faire Blank-Slate `.cbean` DAG Evolution: Native FP8 -> FP8 GEMM on cuda:1 (RTX 4070 Ti SUPER).

Starts from ONE 1-stage naive FP8 -> FP8 GEMM `.cbean` (zero human hints).
Benchmarked directly against cuBLAS FP8 (`torch._scaled_mm(..., out_dtype=torch.float8_e4m3fn)`)
across compute-bound LLM shapes (`2048x4096x4096`, `4096^3`, `4096x8192x4096`).
"""

from __future__ import annotations

import math
import time
import torch

import cubeans
from cubeans.evolve.cbean_dag import (
    evolve_cbean_dag,
    make_blank_slate_fp8_gemm_cbean,
)
from gemm.sparse_evo.stage1_pareto import (
    PORTFOLIOS_DIR,
    _bench_l2_flushed_ms,
    _make_l2_flush_buffer,
    make_realistic_training_pair,
)


BUDGET_S = 0.54 * 3600.0  # ~32m remaining -> finishes ~12:04 UTC (before 12:14 UTC)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:1")
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"laissez_faire_fp8_gemm_{arch}.json"
    out_dir = PORTFOLIOS_DIR / f"laissez_faire_fp8_gemm_cbeans_{arch}"

    with torch.cuda.device(dev):
        flush = _make_l2_flush_buffer(dev, size_mb=64)
        one = torch.tensor(1.0, device=dev, dtype=torch.float32)
        workloads = []
        for idx, (nm, M, N, K) in enumerate((
            ("qkv_4k", 2048, 4096, 4096),
            ("mlp_4k", 4096, 4096, 4096),
            ("mlp_8k", 4096, 8192, 4096),
        )):
            A_bf, B_bf = make_realistic_training_pair(M, N, K, device=dev, seed=20261230 + idx * 97)
            A = (A_bf.float() / (A_bf.float().abs().amax() / 8.0).clamp(min=1e-6)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            B = (B_bf.float() / (B_bf.float().abs().amax() / 8.0).clamp(min=1e-6)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            sc = 1.0 / math.sqrt(float(K))
            t_sc = torch.tensor(sc, device=dev, dtype=torch.float32)
            ref = torch.mm(A.float(), B.float().t()) * sc
            base_ms = _bench_l2_flushed_ms(
                lambda A=A, B=B, t_sc=t_sc: torch._scaled_mm(A, B.t(), scale_a=one, scale_b=one, scale_result=t_sc, out_dtype=torch.float8_e4m3fn),
                flush, warmup=10, iters=15,
            )
            workloads.append({
                "name": nm,
                "inputs": {"A": A, "B": B, "out_scale": sc},
                "ref": ref,
                "base_ms": base_ms,
                "flops": 2.0 * M * N * K,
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
        make_blank_slate_fp8_gemm_cbean(),
        workloads=workloads,
        primary_output="C",
        max_error=0.62,
        min_cosine=0.80,
        time_budget_s=BUDGET_S,
        optimizer=opt,
        compile_workers=8,
        device="cuda:1",
        seed=20261231,
        bench_iters=5,
        out_json=out_json,
        out_cbean_dir=out_dir,
        verbose=True,
    )
    print(f"\n=== LAISSEZ-FAIRE FP8 GEMM COMPLETE in {(time.perf_counter()-t0)/3600:.2f}h ===", flush=True)


if __name__ == "__main__":
    main()
