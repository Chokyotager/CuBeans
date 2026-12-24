#!/usr/bin/env python3
"""Launch 100% Pure-Bean Universal Unbiased SDPA (`fwd_dag` + `bwd_dag`) Evolution."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from cubeans.evolve.unbiased_sdpa_fb import build_sdpa_workloads, evolve_unbiased_sdpa_fb
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=600.0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bench-iters", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261251)
    ap.add_argument("--optimizer", type=str, default="default")
    args = ap.parse_args()

    dev = torch.device(args.device)
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    shapes = [
        ("llama_h16_4k", 1, 16, 4096, 128),
        ("llama_h32_8k", 1, 32, 8192, 128),
    ]
    wls = build_sdpa_workloads(dev, shapes=shapes, bench_iters=8)

    out_json = PORTFOLIOS_DIR / f"unbiased_bf16_sdpa_fb_{arch}.json"
    out_dir = PORTFOLIOS_DIR / f"unbiased_sdpa_cbeans_{arch}"

    evolve_unbiased_sdpa_fb(
        workloads=wls,
        time_budget_s=args.budget,
        optimizer=args.optimizer,
        compile_workers=args.workers,
        device=args.device,
        seed=args.seed,
        bench_iters=args.bench_iters,
        out_json=out_json,
        out_cbean_dir=out_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
