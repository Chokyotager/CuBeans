#!/usr/bin/env python3
"""High-Chinchilla, 24-Layer Deep Falsification Test on Pretrained `Qwen/Qwen3.5-0.8B`!

Tests our 100% Pure-Bean All-INT8 Exact-Forward + Unbiased Rotating-Backward (`U50/U50`, `U50/U12`, `U25/U12`)
kernels dropped directly into ALL 150 hidden projections across ALL 24 layers of pretrained `Qwen/Qwen3.5-0.8B`
(18 GatedDeltaNet linear-attn layers + 6 full GQA layers, trained at >1000x Chinchilla, NEVER seen during evolution!):

  1. Zero-Shot Held-Out WikiText-103 Perplexity: exact PyTorch BF16 vs 100% Pure-Bean `i8` forward across all 24 layers.
  2. High-Chinchilla Continued Pretraining (60 steps + equal wall-clock, low LR=2e-5, AdamW):
     Does unbiased rotating backward (`U50/U50`, `U50/U12`, `U25/U12`) keep perplexity DROPPING smoothly
     in a narrow, low-SNR high-Chinchilla basin across 24 deep layers — or does variance/bias kick it out?
"""

from __future__ import annotations

import copy
import gc
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.getLogger("kernels").setLevel(logging.ERROR)
logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)

from cubeans.mega.unbiased_block import PureBeanMegaEngine, _MEGA_PHASE, _MEGA_REG, register_mega_engine
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR


# ============================================================================
# 1. Pure-Bean Zero-Clone All-i8 Unbiased Linear Drop-In (Works on Any Shape!)
# ============================================================================

@torch.library.custom_op("cubeans::qwen_mega_lin_fwd", mutates_args=())
def _qwen_mega_lin_fwd(x: torch.Tensor, w: torch.Tensor, mid: int) -> torch.Tensor:
    eng = _MEGA_REG[mid]
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    w2 = w.contiguous()
    M, K = int(x2.shape[0]), int(x2.shape[1])
    N = int(w2.shape[0])
    s0 = int(torch.cuda.current_stream(x2.device).cuda_stream)
    Aq = eng._scratch("ql_Aq", (M, K), torch.int8)
    sA = eng._scratch("ql_sA", (M,), torch.float32)
    Wq = eng._scratch("ql_Wq", (N, K), torch.int8)
    sW = eng._scratch("ql_sW", (N,), torch.float32)
    Y = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    eng._run(eng.k_row_pk, (x2.data_ptr(), Aq.data_ptr(), sA.data_ptr()), {"R": M, "C": K}, s0)
    eng._run(eng.k_row_pk, (w2.data_ptr(), Wq.data_ptr(), sW.data_ptr()), {"R": N, "C": K}, s0)
    eng._run(eng.k_mm_row, (Aq.data_ptr(), Wq.data_ptr(), sA.data_ptr(), sW.data_ptr(), 1.0, Y.data_ptr()), {"M": M, "N": N, "K": K}, s0)
    return Y.view(*x.shape[:-1], N)


@_qwen_mega_lin_fwd.register_fake
def _qwen_mega_lin_fwd_fake(x: torch.Tensor, w: torch.Tensor, mid: int) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], w.shape[0]), device=x.device, dtype=torch.bfloat16)


@torch.library.custom_op("cubeans::qwen_mega_lin_bwd", mutates_args=())
def _qwen_mega_lin_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, mid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    eng = _MEGA_REG[mid]
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    dy2 = dy.reshape(-1, dy.shape[-1]).contiguous()
    w2 = w.contiguous()
    dx2, dw = eng.linear_res_bwd(dy2, x2, w2, phase=_MEGA_PHASE["step"])
    return dx2.view(*x.shape), dw


@_qwen_mega_lin_bwd.register_fake
def _qwen_mega_lin_bwd_fake(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, mid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x.shape, device=x.device, dtype=torch.bfloat16),
        torch.empty(w.shape, device=w.device, dtype=torch.bfloat16),
    )


def _setup_qlin(ctx, inputs, output):
    x, w, mid = inputs
    ctx.save_for_backward(x, w)
    ctx.mid = mid


def _bwd_qlin(ctx, grad_y):
    x, w = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.qwen_mega_lin_bwd(grad_y, x, w, ctx.mid)
    return dx, dw, None


_qwen_mega_lin_fwd.register_autograd(_bwd_qlin, setup_context=_setup_qlin)


class PureBeanUnbiasedLinear(nn.Module):
    def __init__(self, orig: nn.Linear, mid: int):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = orig.weight
        self.bias = orig.bias
        self.mid = int(mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.ops.cubeans.qwen_mega_lin_fwd(x, self.weight, self.mid)
        if self.bias is not None:
            y = y + self.bias
        return y


def replace_qwen_linears(model: nn.Module, mid: int) -> int:
    """Replace all 150 hidden layer Linear projections (out>=512, in>=512) with PureBeanUnbiasedLinear."""
    n_rep = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and "layers." in name and mod.in_features >= 512 and mod.out_features >= 512:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            setattr(parent, attr, PureBeanUnbiasedLinear(mod, mid))
            n_rep += 1
    return n_rep


# ============================================================================
# 2. Tokenized Real WikiText-103 Loader & Exact Chunked CE (Memory-Safe for 248K Vocab!)
# ============================================================================

def load_tokenized_wikitext(tok, seq_len: int = 1024, n_train: int = 240, n_val: int = 24, device: torch.device = torch.device("cuda:0")):
    data_dir = Path(os.environ.get("CUBEANS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
    tr_txt = (data_dir / "wikitext103_train.txt").read_text(encoding="utf-8")[:4_000_000]
    va_txt = (data_dir / "wikitext103_val.txt").read_text(encoding="utf-8")
    tr_ids = tok.encode(tr_txt, add_special_tokens=False)
    va_ids = tok.encode(va_txt, add_special_tokens=False)
    L = seq_len + 1
    n_tr = min(n_train, len(tr_ids) // L)
    n_va = min(n_val, len(va_ids) // L)
    tr = torch.tensor(tr_ids[: n_tr * L], dtype=torch.long, device=device).view(n_tr, L)
    va = torch.tensor(va_ids[: n_va * L], dtype=torch.long, device=device).view(n_va, L)
    return tr, va


@torch.no_grad()
def eval_wikitext_ppl(model: nn.Module, val_data: torch.Tensor, *, use_bean_eval: bool = False) -> Tuple[float, float]:
    """Evaluate exact held-out WikiText-103 NLL & Perplexity (optionally using Pure-Bean i8 forward!)."""
    model.eval()
    tot_loss = 0.0
    n = int(val_data.shape[0])
    for i in range(n):
        seq = val_data[i : i + 1]
        x, y = seq[:, :-1], seq[:, 1:]
        out = model.model(input_ids=x, use_cache=False)
        h = out.last_hidden_state
        logits = model.lm_head(h)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
        tot_loss += float(loss.item())
    nll = tot_loss / max(1, n)
    return nll, math.exp(nll)


def chunked_lm_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Memory-efficient exact cross-entropy over 248,320-vocab LM head (avoids 4GB fp32 logits spike!)."""
    h = model.model(input_ids=x, use_cache=False).last_hidden_state
    B, T, D = h.shape
    hf = h.reshape(B * T, D)
    yf = y.reshape(B * T)
    tot = torch.zeros((), device=h.device, dtype=torch.float32)
    n_tot = B * T
    for s in range(0, n_tot, chunk):
        e = min(s + chunk, n_tot)
        lg = model.lm_head(hf[s:e])
        tot = tot + F.cross_entropy(lg.float(), yf[s:e], reduction="sum")
    return tot / float(n_tot)


# ============================================================================
# 3. Run Zero-Shot + Continued Pretraining High-Chinchilla Falsification Test
# ============================================================================

def run_continued_pretrain(
    label: str,
    base_sd_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    mid: Optional[int],
    ref_steps: int = 60,
    wall_budget_s: Optional[float] = None,
    batch_size: int = 2,
    lr: float = 2e-5,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in base_sd_cpu.items()}, strict=True)
    n_rep = replace_qwen_linears(model, mid) if mid is not None else 0

    # Zero-shot held-out WikiText-103 PPL BEFORE any training step!
    nll0, ppl0 = eval_wikitext_ppl(model, val_data)
    print(f"  [{label}] ZERO-SHOT (replaced {n_rep} linears): NLL={nll0:.4f} | PPL={ppl0:.3f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    model.train()

    # 2-step warmup + reset cleanly so kernel caches/allocators are hot
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = chunked_lm_loss(model, train_data[0:batch_size, :-1], train_data[0:batch_size, 1:])
        loss.backward()
        opt.step()
    torch.cuda.synchronize(dev)

    model.load_state_dict({k: v.to(dev) for k, v in base_sd_cpu.items()}, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    _MEGA_PHASE["step"] = 0
    torch.cuda.reset_peak_memory_stats(dev)

    n_batches = train_data.shape[0] // batch_size
    max_steps = ref_steps if wall_budget_s is None else 300
    val_pause_s = 0.0
    nll_ref, ppl_ref = None, None
    step_done = 0
    last_gn = 0.0
    gn_hist: List[float] = []

    torch.cuda.synchronize(dev)
    t_start = time.perf_counter()
    for st in range(max_steps):
        if wall_budget_s is None:
            prog = min(1.0, st / max(1, ref_steps))
        else:
            elapsed = max(0.0, time.perf_counter() - t_start - val_pause_s)
            prog = min(1.0, elapsed / max(wall_budget_s, 1e-6))
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        _MEGA_PHASE["step"] = st
        bi = (st % n_batches) * batch_size
        batch = train_data[bi : bi + batch_size]
        opt.zero_grad(set_to_none=True)
        loss = chunked_lm_loss(model, batch[:, :-1], batch[:, 1:])
        loss.backward()
        last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        gn_hist.append(last_gn)
        opt.step()
        step_done = st + 1

        if step_done == ref_steps:
            torch.cuda.synchronize(dev)
            tp0 = time.perf_counter()
            nll_ref, ppl_ref = eval_wikitext_ppl(model, val_data)
            model.train()
            torch.cuda.synchronize(dev)
            val_pause_s += time.perf_counter() - tp0
            print(
                f"  [{label}] step {step_done:3d} (equal-step): NLL={nll_ref:.4f} (Δ={nll_ref-nll0:+.4f}) "
                f"PPL={ppl_ref:.3f} (Δ={ppl_ref-ppl0:+.3f}) gn={last_gn:.3f}",
                flush=True,
            )
        elif step_done in (1, 20, 40, 80, 100):
            print(f"  [{label}] step {step_done:3d}: train={float(loss.item()):.4f} gn={last_gn:.3f}", flush=True)

        if wall_budget_s is not None:
            torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start - val_pause_s) >= wall_budget_s:
                break

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start - val_pause_s
    ms_st = (train_wall_s / max(1, step_done)) * 1000.0
    if step_done == ref_steps and nll_ref is not None and ppl_ref is not None:
        nll_w, ppl_w = nll_ref, ppl_ref
    else:
        nll_w, ppl_w = eval_wikitext_ppl(model, val_data)

    # Also evaluate final weights using EXACT PyTorch BF16 forward (apples-to-apples true model quality!)
    if mid is not None:
        eval_m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, local_files_only=True).to(dev)
        eval_m.load_state_dict(model.state_dict(), strict=True)
        nll_bf16, ppl_bf16 = eval_wikitext_ppl(eval_m, val_data)
        del eval_m
    else:
        nll_bf16, ppl_bf16 = nll_w, ppl_w

    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    res = {
        "label": label,
        "n_replaced": n_rep,
        "zs_nll": round(nll0, 4),
        "zs_ppl": round(ppl0, 3),
        "steps_done": step_done,
        "train_wall_s": round(train_wall_s, 2),
        "ms_per_step": round(ms_st, 2),
        "tok_per_s": round((batch_size * (train_data.shape[1] - 1) * step_done) / max(train_wall_s, 1e-6), 1),
        "nll_at_ref": round(nll_ref, 4) if nll_ref is not None else None,
        "ppl_at_ref": round(ppl_ref, 3) if ppl_ref is not None else None,
        "nll_at_wall": round(nll_w, 4),
        "ppl_at_wall": round(ppl_w, 3),
        "bf16_eval_nll": round(nll_bf16, 4),
        "bf16_eval_ppl": round(ppl_bf16, 3),
        "mean_gn": round(sum(gn_hist) / max(1, len(gn_hist)), 3),
        "peak_vram_gb": round(peak_gb, 2),
    }
    print(
        f"==> {label}: {step_done} steps ({ms_st:.1f} ms/st, {res['tok_per_s']:,.0f} tok/s) | "
        f"ZS PPL={ppl0:.3f} -> Wall PPL={ppl_w:.3f} (Exact BF16 Eval PPL={ppl_bf16:.3f}, Δ={ppl_bf16-ppl0:+.3f}) | peak={peak_gb:.2f}G\n",
        flush=True,
    )
    del model, opt
    if mid is not None:
        _MEGA_REG[mid]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== HIGH-CHINCHILLA 24-LAYER FALSIFICATION TEST: PRETRAINED Qwen/Qwen3.5-0.8B ON WIKITEXT-103 ({gname}) ===\n", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    train_data, val_data = load_tokenized_wikitext(tok, seq_len=1024, n_train=240, n_val=24, device=dev)
    print(f"Loaded WikiText-103 tokens: train={tuple(train_data.shape)} val={tuple(val_data.shape)} (24,576 held-out val tokens)", flush=True)

    base_m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, local_files_only=True)
    base_sd_cpu = {k: v.detach().clone().cpu() for k, v in base_m.state_dict().items()}
    del base_m; gc.collect()

    mid_f_f  = register_mega_engine(PureBeanMegaEngine(dev, rot_da=1, rot_db=1))
    mid_f_50 = register_mega_engine(PureBeanMegaEngine(dev, rot_da=1, rot_db=2))
    mid_f_25 = register_mega_engine(PureBeanMegaEngine(dev, rot_da=1, rot_db=4))
    mid_f_12 = register_mega_engine(PureBeanMegaEngine(dev, rot_da=1, rot_db=8))

    ref_steps = 60
    r_pt = run_continued_pretrain("PyTorch BF16 (Exact Baseline)", base_sd_cpu, train_data, val_data, dev=dev, mid=None, ref_steps=ref_steps, wall_budget_s=None)
    wall_s = r_pt["train_wall_s"]
    print(f"--- Wall-clock budget locked to PyTorch 60 steps = {wall_s:.2f}s ---\n", flush=True)

    results = [
        r_pt,
        run_continued_pretrain("Pure-Bean All-i8 Full/Full (dA=1, dB=1)", base_sd_cpu, train_data, val_data, dev=dev, mid=mid_f_f, ref_steps=ref_steps, wall_budget_s=wall_s),
        run_continued_pretrain("Pure-Bean All-i8 Full/U50  (dA=1, dB=1/2)", base_sd_cpu, train_data, val_data, dev=dev, mid=mid_f_50, ref_steps=ref_steps, wall_budget_s=wall_s),
        run_continued_pretrain("Pure-Bean All-i8 Full/U25  (dA=1, dB=1/4)", base_sd_cpu, train_data, val_data, dev=dev, mid=mid_f_25, ref_steps=ref_steps, wall_budget_s=wall_s),
        run_continued_pretrain("Pure-Bean All-i8 Full/U12  (dA=1, dB=1/8)", base_sd_cpu, train_data, val_data, dev=dev, mid=mid_f_12, ref_steps=ref_steps, wall_budget_s=wall_s),
    ]

    b_ms, b_ppl, zs_pt = r_pt["ms_per_step"], r_pt["bf16_eval_ppl"], r_pt["zs_ppl"]
    print(f"\n=== HIGH-CHINCHILLA Qwen3.5-0.8B (24 LAYERS) WIKITEXT-103 VERDICT ({wall_s:.1f}s) ===")
    print(f"{'Configuration':50s} | {'ZS PPL':>6s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'PPL@60':>6s} | {'BF16 PPL':>8s} | {'Δ vs ZS':>8s} | {'Δ vs PT':>8s}")
    print("-" * 124)
    for r in results:
        spd = b_ms / max(r["ms_per_step"], 1e-6)
        p60 = f"{r['ppl_at_ref']:6.3f}" if r["ppl_at_ref"] is not None else "  n/a "
        print(
            f"{r['label']:50s} | {r['zs_ppl']:6.3f} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{p60} | {r['bf16_eval_ppl']:8.3f} | {r['bf16_eval_ppl']-zs_pt:+8.3f} | {r['bf16_eval_ppl']-b_ppl:+8.3f}"
        )

    out_p = PORTFOLIOS_DIR / "qwen35_08b_chinchilla_wikitext_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "model": "Qwen/Qwen3.5-0.8B", "wall_budget_s": wall_s, "results": results}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
