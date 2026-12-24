#!/usr/bin/env python3
"""10-Minute Universal Unbiased Rotating-Block BF16 -> BF16 GEMM Evolution on RTX 4080 SUPER.

Evolves 100% pure-Bean multi-stream (`dA || dB`) unbiased `.cbean` GEMMs using ONLY our 3 validated
network-agnostic metrics (`speedup_fb`, `pers_bias`, worst-case 3-regime `log_norm + adam_3leg + muon_dB`).
Zero corpus, zero per-network tuning!
"""

from __future__ import annotations

import time
import torch

import cubeans
from cubeans.evolve.unbiased_gemm_fb import evolve_unbiased_gemm_fb
from gemm.sparse_evo.stage1_pareto import (
    PORTFOLIOS_DIR,
    _bench_l2_flushed_ms,
    _make_l2_flush_buffer,
    make_realistic_training_pair,
)


BUDGET_S = 12.0 * 60.0  # 12-minute focused run (U50/U25/U12 + F=U50 allowed, S=8 cycle zero-bias!) on RTX 4080 SUPER!


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"unbiased_bf16_gemm_fb_{arch}.json"
    out_dir = PORTFOLIOS_DIR / f"unbiased_bf16_gemm_fb_cbeans_{arch}"

    with torch.cuda.device(dev):
        flush = _make_l2_flush_buffer(dev, size_mb=64)
        workloads = []
        for idx, (nm, M, N, K) in enumerate((
            ("llama_qkv_4k", 4096, 4096, 4096),
            ("llama_mlp_u", 4096, 11008, 4096),
            ("llama_mlp_d", 4096, 4096, 11008),
        )):
            A, B = make_realistic_training_pair(M, N, K, device=dev, seed=20261245 + idx * 97)
            g = torch.Generator(device=dev).manual_seed(999 + idx)
            dC = (torch.randn((M, N), generator=g, device=dev) * 0.5).to(torch.bfloat16).contiguous()
            base_f_ms = _bench_l2_flushed_ms(lambda A=A, B=B: torch.mm(A, B.t()), flush, warmup=6, iters=12)

            def _cublas_fb(A=A, B=B, dC=dC):
                return torch.mm(A, B.t()), torch.mm(dC, B), torch.mm(dC.t(), A)

            base_fb_ms = _bench_l2_flushed_ms(_cublas_fb, flush, warmup=6, iters=12)
            workloads.append({"name": nm, "A": A, "B": B, "dC": dC, "base_f_ms": base_f_ms, "base_fb_ms": base_fb_ms})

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
    evolve_unbiased_gemm_fb(
        workloads=workloads,
        time_budget_s=BUDGET_S,
        optimizer=opt,
        compile_workers=6,
        device="cuda:0",
        seed=20261245,
        bench_iters=5,
        out_json=out_json,
        out_cbean_dir=out_dir,
        verbose=True,
    )
    print(f"\n=== UNIVERSAL UNBIASED BF16 GEMM EVOLUTION COMPLETE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
