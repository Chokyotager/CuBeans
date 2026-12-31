#!/usr/bin/env python3
"""Muon Equal-Wall-Clock Validation on Real Out-of-Sample WikiText-103 (Llama-609M, T=4096):

Tests whether our zero-corpus-evolved native pure-Bean unbiased GEMMs (`F01` full-K, `P05` dA-only U50,
`P08` U50/U50, `P10` U50/U25) interact cleanly with **Muon (Nesterov momentum + 5-step Newton-Schulz
orthogonalization)** vs native `PyTorch torch.compile(fullgraph=True) + FA2 + Muon`!

Uses the exact standard Muon recipe (Moonlight / Keller Jordan):
  - All 2D Transformer block linear weights -> Muon (lr=0.02, beta=0.95, Nesterov, NS5 in BF16,
    RMS-matched update scaling `0.2 * sqrt(max(m, n))`, weight_decay=0.01).
  - Embeddings, `lm_head`, and 1D RMSNorm weights -> AdamW (lr=3e-4, betas=(0.9, 0.95), fused=True).
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from cubeans.evolve.bf16_gemm_fb import compile_bf16_gemm_fb
from cubeans.evolve.unbiased_gemm_fb import compile_unbiased_gemm_fb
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
from bench_llama_wikitext_wallclock import eval_val_loss, load_wikitext103_bytes
from bench_native_unbiased_wikitext import LlamaModelN, _PHASE, _UGEMM_REG, register_ugemm


# ============================================================================
# 1. Fast Compiled Muon Optimizer (Exact 5-Step Quintic Newton-Schulz)
# ============================================================================

@torch.compile
def _zeropower_ns5(G: torch.Tensor) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class MuonWithAuxAdamW:
    """Standard Muon for 2D hidden block matrices + fused AdamW for embed / lm_head / RMSNorm."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
    ):
        self.muon_params: List[torch.nn.Parameter] = []
        adam_params: List[torch.nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and ("layers." in name):
                self.muon_params.append(p)
            else:
                adam_params.append(p)
        self.muon_bufs = [torch.zeros_like(p) for p in self.muon_params]
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.adam = torch.optim.AdamW(adam_params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=weight_decay, fused=True)

    def set_lr_mult(self, mult: float) -> None:
        self._cur_muon_lr = self.lr_muon * mult
        for pg in self.adam.param_groups:
            pg["lr"] = self.lr_adam * mult

    def zero_grad(self) -> None:
        for p in self.muon_params:
            p.grad = None
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self) -> None:
        lr = getattr(self, "_cur_muon_lr", self.lr_muon)
        beta = self.momentum
        wd = self.weight_decay
        for p, buf in zip(self.muon_params, self.muon_bufs):
            g = p.grad
            if g is None:
                continue
            buf.mul_(beta).add_(g)
            # Nesterov momentum
            u = g.add(buf, alpha=beta)
            orth = _zeropower_ns5(u)
            # Moonlight RMS-matched update scaling: 0.2 * sqrt(max(out_f, in_f))
            scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
            if wd > 0.0:
                p.mul_(1.0 - lr * wd)
            p.add_(orth.to(p.dtype), alpha=-lr * scale)
        self.adam.step()


# ============================================================================
# 2. Equal-Wall-Clock Runner under Muon
# ============================================================================

def run_muon_trial(
    label: str,
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    ref_steps: int = 120,
    wall_budget_s: Optional[float] = None,
    use_native_ugemm: bool = False,
    gid: Optional[int] = None,
) -> Dict[str, Any]:
    if gid is not None:
        if use_native_ugemm:
            _UGEMM_REG[gid]._bufs.clear()
        else:
            _GEMM_REGISTRY[gid]._bufs.clear()
    _PHASE[0] = 0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    if use_native_ugemm:
        model: nn.Module = LlamaModelN(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=gid).to(dev)
    else:
        model = LlamaModel(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, seq_len=4096, gemm_id=gid).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)
    cos, sin = _precompute_rope(4096, 128, dev)

    train_fn = torch.compile(model, fullgraph=True)
    opt = MuonWithAuxAdamW(model, lr_muon=0.02, lr_adam=3e-4, momentum=0.95, weight_decay=0.01)

    # 3 dummy compile warmup passes (including NS5 compile, zero parameter updates!)
    for _ in range(3):
        opt.zero_grad()
        train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:]).backward()
    _ = _zeropower_ns5(torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16))
    _ = _zeropower_ns5(torch.randn(11008, 4096, device=dev, dtype=torch.bfloat16))
    opt.zero_grad()
    _PHASE[0] = 0
    torch.cuda.synchronize(dev)

    t_start = time.perf_counter()
    max_steps = min(train_data.shape[0], 260) if wall_budget_s is not None else ref_steps
    val_at_ref: Optional[float] = None
    val_pause_s = 0.0
    step_done = 0
    last_gn = 0.0
    finite_ok = True

    for st in range(max_steps):
        el_now = time.perf_counter() - t_start - val_pause_s
        if wall_budget_s is not None and el_now >= wall_budget_s:
            break

        if st < 8:
            mult = (st + 1) / 8.0
        else:
            prog = min(1.0, max(0.0, el_now / max(wall_budget_s, 1e-3))) if wall_budget_s is not None else min(1.0, (st - 8) / max(1, ref_steps - 8))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_mult(mult)

        x = train_data[st : st + 1, :-1]
        y = train_data[st : st + 1, 1:]
        opt.zero_grad()
        loss = train_fn(x, cos, sin, y)
        loss.backward()
        last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        lv = float(loss.item())
        if not (math.isfinite(lv) and math.isfinite(last_gn)):
            finite_ok = False
        step_done = st + 1

        if step_done == ref_steps:
            torch.cuda.synchronize(dev)
            tp0 = time.perf_counter()
            val_at_ref = eval_val_loss(model, val_data, cos, sin)
            torch.cuda.synchronize(dev)
            val_pause_s += time.perf_counter() - tp0
            print(f"  [{label}] step {step_done:3d} (equal-step): val={val_at_ref:.4f} (bpb={val_at_ref/math.log(2):.3f}) gn={last_gn:.3f}", flush=True)
        elif step_done in (1, 40, 80, 160, 200):
            print(f"  [{label}] step {step_done:3d}: train={lv:.4f} gn={last_gn:.3f}", flush=True)

        if wall_budget_s is not None:
            torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start - val_pause_s) >= wall_budget_s:
                break

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start - val_pause_s
    ms_st = (train_wall_s / max(1, step_done)) * 1000.0
    final_val = val_at_ref if (step_done == ref_steps and val_at_ref is not None) else eval_val_loss(model, val_data, cos, sin)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)

    res = {
        "label": label,
        "steps_done": step_done,
        "train_wall_s": round(train_wall_s, 2),
        "ms_per_step": round(ms_st, 2),
        "tok_per_s": round((4096.0 * step_done) / max(train_wall_s, 1e-6), 1),
        "val_at_ref": round(val_at_ref, 4) if val_at_ref is not None else None,
        "val_at_wall": round(final_val, 4),
        "bpb_at_wall": round(final_val / math.log(2.0), 4),
        "final_gn": round(last_gn, 3),
        "peak_vram_gb": round(peak_gb, 2),
        "stable": finite_ok and math.isfinite(final_val),
    }
    print(
        f"==> {label}: {step_done} steps in {train_wall_s:.2f}s ({ms_st:.1f} ms/st, {res['tok_per_s']:,.0f} tok/s) | "
        f"val@{ref_steps}={res['val_at_ref']} | val@wall={final_val:.4f} (bpb={final_val/math.log(2):.3f}) | peak={peak_gb:.2f}G\n",
        flush=True,
    )
    del model, train_fn, opt
    if gid is not None:
        (_UGEMM_REG if use_native_ugemm else _GEMM_REGISTRY)[gid]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== MUON EQUAL-WALL-CLOCK VALIDATION ON REAL WIKITEXT-103 (Llama-609M, T=4096, {gname}) ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=4096, n_train=260, n_val=20, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModelN(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=None)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m; gc.collect()

    # Load F01 (full-K lossless) + unbiased Pareto P05 (dA-only U50), P08 (U50/U50), P10 (U50/U25)
    v1_recs = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89_v1_backup.json").read_text())["all_records"]
    g_f01 = max(
        [r for r in v1_recs if r.get("trainable") and r["cosine"] >= 0.999 and r.get("da_cos", 0) >= 0.99 and r.get("db_cos", 0) >= 0.99],
        key=lambda r: r["speedup_fb"],
    )
    gid_f01 = register_cbean_gemm(compile_bf16_gemm_fb(_patch_scale_floor_1e12(parse_cbean_text(g_f01["cbean_text"]))))

    pf = json.loads((PORTFOLIOS_DIR / "unbiased_bf16_gemm_fb_sm_89.json").read_text())["pareto_front"]
    gid_p05 = register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(pf[5]["cbean_text"])))
    gid_p08 = register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(pf[8]["cbean_text"])))
    gid_p10 = register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(pf[10]["cbean_text"])))

    print("Selected capsules for Muon check:")
    print(f"  F01 (full-K lossless): {g_f01['desc']}")
    print(f"  P05 (dA-only U50)    : {pf[5]['desc']} (muon_cycle={pf[5]['muon_cycle']:.3f})")
    print(f"  P08 (U50/U50)        : {pf[8]['desc']} (muon_cycle={pf[8]['muon_cycle']:.3f})")
    print(f"  P10 (U50/U25)        : {pf[10]['desc']} (muon_cycle={pf[10]['muon_cycle']:.3f})\n", flush=True)

    ref_steps = 120
    r_base = run_muon_trial("PyTorch torch.compile(fullgraph) + FA2 + Muon", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, use_native_ugemm=False, gid=None)
    wall_s = r_base["train_wall_s"]
    print(f"--- Wall-clock budget locked to PyTorch+Muon 120 steps = {wall_s:.2f}s ---\n", flush=True)

    results = [
        r_base,
        run_muon_trial("Pure-Bean F01 (full-K i8) + Muon", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, use_native_ugemm=False, gid=gid_f01),
        run_muon_trial("Pure-Bean P05 (dA-only U50, full-K dB) + Muon", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, use_native_ugemm=True, gid=gid_p05),
        run_muon_trial("Pure-Bean P08 (1.93x U50/U50) + Muon", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, use_native_ugemm=True, gid=gid_p08),
        run_muon_trial("Pure-Bean P10 (2.05x U50/U25) + Muon", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, use_native_ugemm=True, gid=gid_p10),
    ]

    b_ms, b_val = r_base["ms_per_step"], r_base["val_at_wall"]
    print(f"\n=== MUON + REAL WIKITEXT-103 EQUAL-WALL-CLOCK VERDICT ({wall_s:.1f}s) ===")
    print(f"{'Configuration':48s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@120':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s}")
    print("-" * 118)
    for r in results:
        spd = b_ms / max(r["ms_per_step"], 1e-6)
        v120 = f"{r['val_at_ref']:.4f}" if r["val_at_ref"] is not None else "  n/a  "
        dv = r["val_at_wall"] - b_val
        print(
            f"{r['label']:48s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{v120:>7s} | {r['val_at_wall']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall']:5.3f}"
        )

    out_p = PORTFOLIOS_DIR / "muon_unbiased_wikitext_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "wall_budget_s": wall_s, "results": results}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
