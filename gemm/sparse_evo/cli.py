"""CLI entrypoint for Two-Stage Pure-Bean Evolved Sparse BF16 -> BF16 GEMM (`python -m gemm.sparse_evo`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from gemm.sparse_evo.stage1_pareto import (
    DEFAULT_TRAINING_SHAPES,
    PORTFOLIOS_DIR,
    run_stage1_pareto_evolution,
)
from gemm.sparse_evo.stage2_train import run_stage2_training_validation
from gemm.sparse_evo.free_rein import (
    format_gbean_v2_spec,
    make_gbean_v2_pair,
    run_free_rein_evolution,
)
from gemm.sparse_evo.joint_cbean import (
    DEFAULT_JOINT_SHAPES,
    make_joint_cbean,
    run_joint_cbean_evolution,
)
from gemm.sparse_evo.attn_cbean import (
    DEFAULT_ATTN_SHAPES,
    make_lossy_attn_cbean,
    run_lossy_attn_evolution,
)
from bean_cbean import format_cbean


def _parse_shapes(raw: Optional[str]) -> Tuple[Tuple[str, int, int, int], ...]:
    if not raw:
        return DEFAULT_TRAINING_SHAPES
    out: List[Tuple[str, int, int, int]] = []
    for i, item in enumerate(raw.split(";")):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            role, dims_s = item.split(":", 1)
        else:
            role, dims_s = f"shape_{i}", item
        m, n, k = (int(x.strip()) for x in dims_s.split(","))
        out.append((role.strip(), m, n, k))
    return tuple(out)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m gemm.sparse_evo",
        description="Two-stage pure-Bean evolved sparse BF16->BF16 GEMM pipeline (Stage 1 Pareto -> Stage 2 Training).",
    )
    p.add_argument("--mode", choices=("structured", "free-rein", "joint-cbean", "lossy-attn"), default="free-rein", help="Evolution engine: lossy-attn .cbean, joint trainable GEMM .cbean, pure .gbean v2 free-rein, or structured sparse.")
    p.add_argument("--optimizer", choices=("pt_emc", "bilevel_surrogate", "surrogate_map_elites", "map_elites", "random"), default="pt_emc", help="EvolutionaryOptimizer strategy (default: pt_emc).")
    p.add_argument("--print-genome", action="store_true", help="Print the starting genome (.gbean v2 or .cbean) and exit.")
    p.add_argument("--stage", choices=("1", "2", "both"), default="both", help="Which pipeline stage(s) to run.")
    p.add_argument("--budget", type=int, default=64, help="Stage 1 candidate evaluation budget (used when --time-budget is not set).")
    p.add_argument("--time-budget", type=float, default=None, help="Wall-clock seconds to run Stage 1 evolution (e.g. 1200 for 20 min).")
    p.add_argument("--max-error", type=float, default=None, help="Optional rel-RMSE accuracy budget (e.g. 0.15) to prioritize during evolution.")
    p.add_argument("--min-cosine", type=float, default=None, help="Optional minimum cosine similarity target (e.g. 0.90) to prioritize during evolution.")
    p.add_argument("--full-isa", action="store_true", help="Unlock all 120 universal ISA ops in the seed isa_dict from step 0.")
    p.add_argument("--fp8-only", action="store_true", help="Restrict lossy-attn evolution strictly to FP8 (f8e4m3) FlashAttention.")
    p.add_argument("--shapes", type=str, default=None, help='Semicolon-separated "role:M,N,K" list for Stage 1.')
    p.add_argument("--bench-iters", type=int, default=10, help="Cold-L2 timing iterations per shape in Stage 1.")
    p.add_argument("--require-zero-spill", action="store_true", help="Enforce strict 0 B register-spill compile gate.")
    p.add_argument("--stage1-json", type=str, default=None, help="Path to read/write Stage 1 Pareto JSON.")
    p.add_argument("--stage2-json", type=str, default=None, help="Path to write Stage 2 validation JSON.")
    p.add_argument("--top-k", type=int, default=5, help="Number of Stage 1 Pareto candidates to validate in Stage 2.")
    p.add_argument("--wall-budget", type=float, default=12.0, help="Wall-clock training seconds per candidate in Stage 2.")
    p.add_argument("--dim", type=int, default=1024, help="Stage 2 Transformer hidden dimension.")
    p.add_argument("--layers", type=int, default=6, help="Stage 2 Transformer layer count.")
    p.add_argument("--mlp-dim", type=int, default=2560, help="Stage 2 Transformer MLP intermediate dim.")
    p.add_argument("--batch-size", type=int, default=8, help="Stage 2 training batch size.")
    p.add_argument("--seq-len", type=int, default=256, help="Stage 2 training sequence length.")
    p.add_argument("--lr", type=float, default=6e-4, help="Stage 2 AdamW learning rate.")
    p.add_argument("--device", type=str, default="cuda:0", help="CUDA device (e.g. cuda:0, cuda:1).")
    p.add_argument("--seed", type=int, default=20261223, help="Random seed.")
    args = p.parse_args(argv)

    if args.print_genome:
        if args.mode == "lossy-attn":
            ac = make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", window=256, sinks=16, full_isa=args.full_isa)
            print(format_cbean(ac.to_cbean_capsule("seed_lossy_attn")))
        elif args.mode == "joint-cbean":
            jc = make_joint_cbean(full_isa=args.full_isa)
            print(format_cbean(jc.to_cbean_capsule("seed_joint_trainable")))
        else:
            pr = make_gbean_v2_pair("i8", k_frac=1.0, scale_mode="tensor", full_isa=args.full_isa)
            print(format_gbean_v2_spec(pr))
        return

    cap = torch.cuda.get_device_capability(torch.device(args.device))
    arch = f"sm_{cap[0]}{cap[1]}"
    mode_prefix = (
        "lossy_attn" if args.mode == "lossy-attn" else
        ("joint_cbean" if args.mode == "joint-cbean" else ("free_rein" if args.mode == "free-rein" else "sparse_evo"))
    )
    s1_path = Path(args.stage1_json) if args.stage1_json else (PORTFOLIOS_DIR / f"{mode_prefix}_stage1_{arch}.json")
    s2_path = Path(args.stage2_json) if args.stage2_json else (PORTFOLIOS_DIR / f"{mode_prefix}_stage2_{arch}.json")

    pareto_dicts: List[dict] = []
    if args.stage in ("1", "both"):
        if args.mode == "lossy-attn":
            run_lossy_attn_evolution(
                budget=args.budget,
                time_budget_s=args.time_budget,
                max_error=args.max_error if args.max_error is not None else 0.50,
                min_cosine=args.min_cosine if args.min_cosine is not None else 0.90,
                full_isa=args.full_isa,
                fp8_only=args.fp8_only,
                optimizer=args.optimizer,
                shapes=DEFAULT_ATTN_SHAPES,
                device=args.device,
                seed=args.seed,
                require_zero_spill=args.require_zero_spill,
                bench_iters=args.bench_iters,
                out_json=s1_path,
                verbose=True,
            )
            return
        elif args.mode == "joint-cbean":
            s1_res = run_joint_cbean_evolution(
                budget=args.budget,
                time_budget_s=args.time_budget,
                max_error=args.max_error if args.max_error is not None else 0.50,
                min_cosine=args.min_cosine if args.min_cosine is not None else 0.90,
                full_isa=args.full_isa,
                optimizer=args.optimizer,
                shapes=_parse_shapes(args.shapes) if args.shapes else DEFAULT_JOINT_SHAPES,
                device=args.device,
                seed=args.seed,
                require_zero_spill=args.require_zero_spill,
                bench_iters=args.bench_iters,
                out_json=s1_path,
                verbose=True,
            )
            pareto_dicts = list(s1_res["pareto_front"])
        elif args.mode == "free-rein":
            s1_res = run_free_rein_evolution(
                budget=args.budget,
                time_budget_s=args.time_budget,
                max_error=args.max_error,
                min_cosine=args.min_cosine,
                full_isa=args.full_isa,
                optimizer=args.optimizer,
                shapes=_parse_shapes(args.shapes),
                device=args.device,
                seed=args.seed,
                require_zero_spill=args.require_zero_spill,
                bench_iters=args.bench_iters,
                out_json=s1_path,
                verbose=True,
            )
            pareto_dicts = [asdict(r) for r in s1_res.pareto_front]
        else:
            s1_res = run_stage1_pareto_evolution(
                budget=args.budget,
                optimizer=args.optimizer,
                shapes=_parse_shapes(args.shapes),
                device=args.device,
                seed=args.seed,
                require_zero_spill=args.require_zero_spill,
                bench_iters=args.bench_iters,
                out_json=s1_path,
                verbose=True,
            )
            pareto_dicts = [asdict(r) for r in s1_res.pareto_front]

    if args.stage in ("2", "both"):
        if not pareto_dicts:
            if not s1_path.exists():
                raise FileNotFoundError(f"Stage 1 Pareto JSON not found at {s1_path}. Run --stage 1 first.")
            data = json.loads(s1_path.read_text(encoding="utf-8"))
            pareto_dicts = data.get("pareto_front", [])
        run_stage2_training_validation(
            pareto_dicts,
            top_k=args.top_k,
            wall_budget_s=args.wall_budget,
            dim=args.dim,
            n_layers=args.layers,
            n_heads=max(1, args.dim // 128),
            mlp_dim=args.mlp_dim,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            device=args.device,
            out_json=s2_path,
            verbose=True,
        )


if __name__ == "__main__":
    main()
