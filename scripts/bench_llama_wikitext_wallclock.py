#!/usr/bin/env python3
"""Out-of-Sample Real WikiText-103 Equal-Wall-Clock Training Benchmark (Llama-624M, T=4096):
Native PyTorch `torch.compile(fullgraph=True) + FA2` vs our newly evolved LM-loss-driven
100% Pure-Bean BF16 GEMM Pareto (`P00, P02, P03, P04`) + full-K lossless `F01`.

Answers the exact scientific question:
  On real held-out English WikiText-103 text (completely out-of-sample from the synthetic
  Mini-Llama evolution probe!), does a faster lossier GEMM (`P02/P03/P04`) actually reach
  LOWER held-out validation loss (bits-per-byte) in the SAME wall-clock time than cuBLAS BF16?
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.bf16_gemm_fb import compile_bf16_gemm_fb
from cubeans.runtime.jit import ensure_bean_on_path

ensure_bean_on_path()
from bean_cbean import parse_cbean_text
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_llama_gemm_only_fa2 import (
    LlamaModel,
    _GEMM_REGISTRY,
    _patch_scale_floor_1e12,
    _precompute_rope,
    register_cbean_gemm,
)


def load_wikitext103_bytes(
    *,
    seq_len: int = 4096,
    n_train: int = 240,
    n_val: int = 20,
    device: torch.device = torch.device("cuda:0"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    def _load(path: Path, n_seqs: int) -> torch.Tensor:
        txt = path.read_text(encoding="utf-8")
        # Skip the first metadata line from arrow extraction
        nl = txt.find("\n")
        if nl != -1 and txt.startswith('{"info":'):
            txt = txt[nl + 1 :]
        raw = txt.encode("utf-8")
        need = n_seqs * (seq_len + 1)
        assert len(raw) >= need, f"{path} only has {len(raw)} bytes, need {need}"
        arr = torch.frombuffer(bytearray(raw[:need]), dtype=torch.uint8).to(torch.long).view(n_seqs, seq_len + 1)
        return arr.to(device=device)

    data_dir = Path(os.environ.get("CUBEANS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
    return _load(data_dir / "wikitext103_train.txt", n_train), _load(data_dir / "wikitext103_val.txt", n_val)


@torch.no_grad()
def eval_val_loss(model: nn.Module, val_data: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> float:
    model.eval()
    tot = 0.0
    for i in range(val_data.shape[0]):
        x = val_data[i : i + 1, :-1]
        y = val_data[i : i + 1, 1:]
        tot += float(model(x, cos, sin, y).item())
    model.train()
    return tot / max(1, val_data.shape[0])


def run_wallclock_trial(
    label: str,
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    dim: int = 4096,
    n_layers: int = 3,
    n_heads: int = 32,
    mlp_dim: int = 11008,
    seq_len: int = 4096,
    ref_steps: int = 100,
    wall_budget_s: Optional[float] = None,
    warmup_steps: int = 6,
    lr: float = 4e-4,
    gemm_id: Optional[int] = None,
) -> Dict[str, Any]:
    if gemm_id is not None:
        _GEMM_REGISTRY[gemm_id]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModel(
        vocab_size=256, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
        gemm_id=gemm_id,
    ).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)

    cos, sin = _precompute_rope(seq_len, dim // n_heads, dev)
    init_val = eval_val_loss(model, val_data, cos, sin)

    train_fn = torch.compile(model, fullgraph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    # 1. Warmup steps (compile + cache fill, NOT counted in wall budget; same init weights are only stepped AFTER warmup?
    #    Wait: for 100% apples-to-apples weights, warmup on a throwaway copy OR count from step 0 after a 3-step dummy compile!)
    # Run 3 dummy steps on throwaway tensors (without stepping optimizer!) just to trigger torch.compile Inductor build!
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss_w = train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:])
        loss_w.backward()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(dev)

    t_start = time.perf_counter()
    max_steps = min(train_data.shape[0], 220) if wall_budget_s is not None else ref_steps
    val_at_ref_step: Optional[float] = None
    step_done = 0
    val_pause_s = 0.0
    grad_norms: List[float] = []
    losses: List[float] = []

    for st in range(max_steps):
        if wall_budget_s is not None:
            torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start - val_pause_s) >= wall_budget_s and st >= ref_steps:
                break

        x = train_data[st : st + 1, :-1]
        y = train_data[st : st + 1, 1:]

        # Identical constant-with-warmup LR schedule so extra wall-clock steps don't get artificially decayed to 0!
        cur_lr = lr * min(1.0, (st + 1) / 8.0)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss = train_fn(x, cos, sin, y)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        lv = float(loss.item())
        losses.append(lv)
        grad_norms.append(gn)
        step_done = st + 1

        if step_done == ref_steps:
            torch.cuda.synchronize(dev)
            tp0 = time.perf_counter()
            val_at_ref_step = eval_val_loss(model, val_data, cos, sin)
            torch.cuda.synchronize(dev)
            val_pause_s += time.perf_counter() - tp0
            print(f"  [{label}] step {step_done:3d} (equal-step): train={lv:.4f} val={val_at_ref_step:.4f} (bpb={val_at_ref_step/math.log(2):.3f}) gn={gn:.3f}", flush=True)
        elif step_done in (1, 25, 50, 75, 125, 150, 175):
            print(f"  [{label}] step {step_done:3d}: train={lv:.4f} gn={gn:.3f}", flush=True)

        if wall_budget_s is not None:
            torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start - val_pause_s) >= wall_budget_s:
                break

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start - val_pause_s
    ms_per_step = (train_wall_s / max(1, step_done)) * 1000.0
    tok_per_s = (float(seq_len) * step_done) / max(train_wall_s, 1e-6)
    final_val = val_at_ref_step if (step_done == ref_steps and val_at_ref_step is not None) else eval_val_loss(model, val_data, cos, sin)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    finite_ok = all(math.isfinite(x) for x in losses) and math.isfinite(final_val)

    res = {
        "label": label,
        "steps_done": step_done,
        "train_wall_s": round(train_wall_s, 2),
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": round(tok_per_s, 1),
        "init_val": round(init_val, 4),
        "val_at_ref_step": round(val_at_ref_step, 4) if val_at_ref_step is not None else None,
        "val_at_wall_s": round(final_val, 4),
        "bpb_at_wall_s": round(final_val / math.log(2.0), 4),
        "final_grad_norm": round(grad_norms[-1], 3),
        "peak_vram_gb": round(peak_gb, 2),
        "stable": finite_ok,
    }
    print(
        f"==> {label}: {step_done} steps in {train_wall_s:.2f}s ({ms_per_step:.2f} ms/step, {tok_per_s:,.0f} tok/s) | "
        f"val@{ref_steps}={res['val_at_ref_step']} | val@wall={final_val:.4f} (bpb={final_val/math.log(2):.3f}) | peak={peak_gb:.2f}G\n",
        flush=True,
    )
    del model, train_fn, opt
    if gemm_id is not None:
        _GEMM_REGISTRY[gemm_id]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== OUT-OF-SAMPLE REAL WIKITEXT-103 EQUAL-WALL-CLOCK BENCHMARK (Llama-624M, T=4096) on {gname} ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=4096, n_train=240, n_val=20, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModel(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, seq_len=4096)
    n_params = sum(p.numel() for p in ref_m.parameters())
    print(f"Model: {n_params/1e6:.1f}M params (dim=4096, 3 layers, heads=32, mlp=11008, T=4096, real WikiText-103 bytes)\n", flush=True)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m
    gc.collect()
    torch.cuda.empty_cache()

    # Load F01 (full-K lossless) + new LM-Pareto P00, P02, P03, P04
    v1_recs = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89_v1_backup.json").read_text())["all_records"]
    g_f01 = max(
        [r for r in v1_recs if r.get("trainable") and r["cosine"] >= 0.999 and r.get("da_cos", 0) >= 0.99 and r.get("db_cos", 0) >= 0.99],
        key=lambda r: r["speedup_fb"],
    )
    lm_pf = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_lm_sm_89.json").read_text())["pareto_front"]
    picks = [
        ("F01 (full-K i8, 1e-12)", _patch_scale_floor_1e12(parse_cbean_text(g_f01["cbean_text"])), g_f01["desc"]),
        ("P00 (1.19x, gap=0.00)", parse_cbean_text(lm_pf[0]["cbean_text"]), lm_pf[0]["desc"]),
        ("P02 (1.38x, gap=0.14)", parse_cbean_text(lm_pf[2]["cbean_text"]), lm_pf[2]["desc"]),
        ("P03 (1.50x, gap=0.25)", parse_cbean_text(lm_pf[3]["cbean_text"]), lm_pf[3]["desc"]),
        ("P04 (1.82x, gap=0.37)", parse_cbean_text(lm_pf[4]["cbean_text"]), lm_pf[4]["desc"]),
    ]
    gids = []
    for nm, cap, desc in picks:
        print(f"  {nm:24s}: {desc}", flush=True)
        gids.append((nm, register_cbean_gemm(compile_bf16_gemm_fb(cap))))
    print("", flush=True)

    # 1. Baseline PyTorch `torch.compile(fullgraph)` + FA2 for 100 steps -> defines exact wall-clock budget!
    ref_steps = 100
    r_base = run_wallclock_trial(
        "PyTorch torch.compile(fullgraph) + FA2",
        base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, gemm_id=None,
    )
    wall_budget_s = r_base["train_wall_s"]
    print(f"--- Equal wall-clock budget locked to PyTorch 100 steps = {wall_budget_s:.2f}s ---\n", flush=True)

    results = [r_base]
    for nm, gid in gids:
        results.append(run_wallclock_trial(
            f"Pure-Bean {nm} + FA2",
            base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_budget_s, gemm_id=gid,
        ))

    base_ms = r_base["ms_per_step"]
    base_val = r_base["val_at_wall_s"]
    print(f"\n=== REAL WIKITEXT-103 EQUAL-WALL-CLOCK SUMMARY (Llama-624M, T=4096, budget={wall_budget_s:.1f}s) ===")
    print(f"{'Configuration':42s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@100':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s}")
    print("-" * 112)
    for r in results:
        spd = base_ms / max(r["ms_per_step"], 1e-6)
        v100 = f"{r['val_at_ref_step']:.4f}" if r["val_at_ref_step"] is not None else "  n/a  "
        dv = r["val_at_wall_s"] - base_val
        print(
            f"{r['label']:42s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{v100:>7s} | {r['val_at_wall_s']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall_s']:5.3f}"
        )

    out_p = PORTFOLIOS_DIR / "llama_wikitext103_wallclock_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "n_params": n_params, "wall_budget_s": wall_budget_s, "results": results}, indent=2))
    print(f"\nSaved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
