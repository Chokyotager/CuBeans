#!/usr/bin/env python3
"""100% Pure-Bean Joint `Fwd + Bwd` BF16 -> BF16 GEMM `.cbean` Evolution on cuda:1 (RTX 4070 Ti SUPER).

Evolved through the unified Laissez-Faire DAG Engine (`cubeans.evolve_cbean_dag`) across
Llama-like training shapes (`M = B*T = 4096` tokens/step) in parallel with Global SDPA on cuda:0!
"""

from __future__ import annotations

import time
import torch

import cubeans
from cubeans.evolve.bf16_gemm_fb import make_blank_slate_bf16_gemm_fb_cbean
from cubeans.evolve.cbean_dag import evolve_cbean_dag
from gemm.sparse_evo.stage1_pareto import (
    PORTFOLIOS_DIR,
    _bench_l2_flushed_ms,
    _make_l2_flush_buffer,
    make_realistic_training_pair,
)


BUDGET_S = 15.0 * 60.0  # 15m focused run directly on (Speedup vs cuBLAS, Real Mini-Llama LM Val-Loss Gap)!


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")  # RTX 4080 SUPER (fastest GPU, dedicated!)
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"bf16_gemm_fb_lm_{arch}.json"
    out_dir = PORTFOLIOS_DIR / f"bf16_gemm_fb_lm_cbeans_{arch}"

    with torch.cuda.device(dev):
        flush = _make_l2_flush_buffer(dev, size_mb=64)
        workloads = []
        # Exact Llama-7B width training shapes (M = B*T = 4096 tokens/step)
        for idx, (nm, M, N, K) in enumerate((
            ("llama_qkv_4k", 4096, 4096, 4096),
            ("llama_mlp_u", 4096, 11008, 4096),
            ("llama_mlp_d", 4096, 4096, 11008),
        )):
            A, B = make_realistic_training_pair(M, N, K, device=dev, seed=20261232 + idx * 97)
            g = torch.Generator(device=dev).manual_seed(888 + idx)
            dC = (torch.randn((M, N), generator=g, device=dev) * 0.5).to(torch.bfloat16).contiguous()

            ref_C = torch.mm(A.float(), B.float().t())
            ref_dA = torch.mm(dC.float(), B.float())
            ref_dB = torch.mm(dC.float().t(), A.float())

            # Realistic achievable teacher target for 5-step Adam trainability verification
            b_t = (B.float() + 0.15 * torch.randn(B.shape, generator=g, device=dev)).to(torch.bfloat16)
            adam_target = torch.mm(A.float(), b_t.float().t())

            base_f_ms = _bench_l2_flushed_ms(lambda A=A, B=B: torch.mm(A, B.t()), flush, warmup=6, iters=12)

            def _cublas_fb(A=A, B=B, dC=dC):
                c = torch.mm(A, B.t())
                da = torch.mm(dC, B)
                db = torch.mm(dC.t(), A)
                return c, da, db

            base_fb_ms = _bench_l2_flushed_ms(_cublas_fb, flush, warmup=6, iters=12)
            workloads.append({
                "name": nm,
                "A": A, "B": B, "dC": dC,
                "ref_C": ref_C, "ref_dA": ref_dA, "ref_dB": ref_dB,
                "adam_target": adam_target,
                "base_f_ms": base_f_ms,
                "base_fb_ms": base_fb_ms,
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
        make_blank_slate_bf16_gemm_fb_cbean(),
        workloads=workloads,
        primary_output="C",
        max_error=0.55,
        min_cosine=0.82,
        time_budget_s=BUDGET_S,
        optimizer=opt,
        compile_workers=6,
        device="cuda:0",
        seed=20261235,
        bench_iters=5,
        out_json=out_json,
        out_cbean_dir=out_dir,
        verbose=True,
    )
    print(f"\n=== 100% PURE-BEAN BF16 GEMM FWD+BWD COMPLETE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
