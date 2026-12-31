#!/usr/bin/env python3
"""Real Out-of-Sample WikiText-103 Equal-Wall-Clock Benchmark of Native Pure-Bean Multi-Stream
Unbiased Rotating-Block `.cbean` GEMMs (`P08 1.93x`, `P09 2.01x`, `P10 2.05x`) on Llama-609M (T=4096).

All configs use `torch.compile(model, fullgraph=True)` + exact FlashAttention-2 + wall-synced cosine LR.
Zero Python slicing, zero extra `* 2.0` kernel, native 2-stream `dA || dB`, zero corpus used in evolution!
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from cubeans.evolve.unbiased_gemm_fb import CompiledUnbiasedGemmFB, compile_unbiased_gemm_fb
from cubeans.runtime.jit import ensure_bean_on_path

ensure_bean_on_path()
from bean_cbean import parse_cbean_text
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_llama_gemm_only_fa2 import _precompute_rope
from bench_llama_wikitext_wallclock import eval_val_loss, load_wikitext103_bytes


_UGEMM_REG: Dict[int, CompiledUnbiasedGemmFB] = {}
_PHASE = [0]
_FWD_PHASE = [0]


def register_ugemm(comp: CompiledUnbiasedGemmFB) -> int:
    gid = len(_UGEMM_REG) + 1
    _UGEMM_REG[gid] = comp
    return gid


@torch.library.custom_op("cubeans::ugemm_native_fwd", mutates_args=())
def _ugemm_fwd(x2: torch.Tensor, w: torch.Tensor, gid: int) -> torch.Tensor:
    comp = _UGEMM_REG[gid]
    ph = 0
    if comp.rot_f > 1:
        ph = _FWD_PHASE[0]
        _FWD_PHASE[0] = ph + 1
    return comp.forward(x2.contiguous(), w.contiguous(), phase=ph).clone()


@_ugemm_fwd.register_fake
def _ugemm_fwd_fake(x2: torch.Tensor, w: torch.Tensor, gid: int) -> torch.Tensor:
    return torch.empty((x2.shape[0], w.shape[0]), device=x2.device, dtype=torch.bfloat16)


@torch.library.custom_op("cubeans::ugemm_native_bwd", mutates_args=())
def _ugemm_bwd(grad_out: torch.Tensor, x2: torch.Tensor, w: torch.Tensor, gid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    comp = _UGEMM_REG[gid]
    ph = _PHASE[0]
    _PHASE[0] = ph + 1
    dx, dw = comp.backward(grad_out.contiguous(), x2.contiguous(), w.contiguous(), phase=ph)
    return dx.clone(), dw.clone()


@_ugemm_bwd.register_fake
def _ugemm_bwd_fake(grad_out: torch.Tensor, x2: torch.Tensor, w: torch.Tensor, gid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x2, dtype=torch.bfloat16), torch.empty_like(w, dtype=torch.bfloat16)


def _setup(ctx, inputs, output):
    x2, w, gid = inputs
    ctx.save_for_backward(x2, w)
    ctx.gid = gid


def _bwd(ctx, grad_out):
    x2, w = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.ugemm_native_bwd(grad_out, x2, w, ctx.gid)
    return dx, dw, None


_ugemm_fwd.register_autograd(_bwd, setup_context=_setup)


class NativeUGemmLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, gid: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.gid = int(gid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            # Always evaluate held-out validation loss with exact full-K weights!
            return torch.nn.functional.linear(x, self.weight)
        s = x.shape
        return torch.ops.cubeans.ugemm_native_fwd(x.reshape(-1, s[-1]), self.weight, self.gid).reshape(*s[:-1], self.weight.shape[0])


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class LlamaBlockN(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, gid: Optional[int]):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        def _mk(i: int, o: int) -> nn.Module:
            if gid is not None:
                return NativeUGemmLinear(i, o, gid)
            l = nn.Linear(i, o, bias=False, dtype=torch.bfloat16)
            nn.init.normal_(l.weight, mean=0.0, std=0.02)
            return l

        self.q_proj, self.k_proj, self.v_proj, self.o_proj = _mk(dim, dim), _mk(dim, dim), _mk(dim, dim), _mk(dim, dim)
        self.gate_proj, self.up_proj, self.down_proj = _mk(dim, mlp_dim), _mk(dim, mlp_dim), _mk(mlp_dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = _apply_rope(self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x)
        return x + self.down_proj(torch.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2))


class LlamaModelN(nn.Module):
    def __init__(self, *, vocab_size: int = 256, dim: int = 4096, n_layers: int = 3, n_heads: int = 32, mlp_dim: int = 11008, gid: Optional[int] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([LlamaBlockN(dim, n_heads, mlp_dim, gid) for _ in range(n_layers)])
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(self.norm_f(x))
        if targets is None:
            return logits
        return torch.nn.functional.cross_entropy(logits.reshape(-1, self.vocab_size).float(), targets.reshape(-1))


def run_trial(
    label: str,
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    ref_steps: int = 120,
    wall_budget_s: Optional[float] = None,
    lr: float = 2.5e-4,
    gid: Optional[int] = None,
) -> Dict[str, Any]:
    if gid is not None:
        _UGEMM_REG[gid]._bufs.clear()
    _PHASE[0] = 0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModelN(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=gid).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)
    cos, sin = _precompute_rope(4096, 128, dev)

    train_fn = torch.compile(model, fullgraph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:]).backward()
    opt.zero_grad(set_to_none=True)
    _PHASE[0] = 0
    torch.cuda.synchronize(dev)

    t_start = time.perf_counter()
    max_steps = min(train_data.shape[0], 340) if wall_budget_s is not None else ref_steps
    val_at_ref: Optional[float] = None
    val_pause_s = 0.0
    step_done = 0
    last_gn = 0.0

    for st in range(max_steps):
        el_now = time.perf_counter() - t_start - val_pause_s
        if wall_budget_s is not None and el_now >= wall_budget_s:
            break

        if st < 8:
            cur_lr = lr * (st + 1) / 8.0
        else:
            prog = min(1.0, max(0.0, el_now / max(wall_budget_s, 1e-3))) if wall_budget_s is not None else min(1.0, (st - 8) / max(1, ref_steps - 8))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x = train_data[st : st + 1, :-1]
        y = train_data[st : st + 1, 1:]
        opt.zero_grad(set_to_none=True)
        loss = train_fn(x, cos, sin, y)
        loss.backward()
        last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        step_done = st + 1

        if step_done == ref_steps:
            torch.cuda.synchronize(dev)
            tp0 = time.perf_counter()
            val_at_ref = eval_val_loss(model, val_data, cos, sin)
            torch.cuda.synchronize(dev)
            val_pause_s += time.perf_counter() - tp0
            print(f"  [{label}] step {step_done:3d} (equal-step): val={val_at_ref:.4f} (bpb={val_at_ref/math.log(2):.3f}) gn={last_gn:.3f}", flush=True)
        elif step_done in (1, 40, 80, 160, 200):
            print(f"  [{label}] step {step_done:3d}: train={float(loss.item()):.4f} gn={last_gn:.3f} lr={cur_lr:.2e}", flush=True)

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
    }
    print(
        f"==> {label}: {step_done} steps in {train_wall_s:.2f}s ({ms_st:.1f} ms/st, {res['tok_per_s']:,.0f} tok/s) | "
        f"val@{ref_steps}={res['val_at_ref']} | val@wall={final_val:.4f} (bpb={final_val/math.log(2):.3f}) | peak={peak_gb:.2f}G\n",
        flush=True,
    )
    del model, train_fn, opt
    if gid is not None:
        _UGEMM_REG[gid]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== NATIVE PURE-BEAN MULTI-STREAM UNBIASED GEMM ON REAL WIKITEXT-103 (Llama-609M, T=4096, {gname}) ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=4096, n_train=340, n_val=20, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModelN(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=None)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m; gc.collect()

    pf = json.loads((PORTFOLIOS_DIR / "unbiased_bf16_gemm_fb_sm_89.json").read_text())["pareto_front"]
    picks = [
        ("P06 (2.23x F=full, U25/U25)", pf[6]),
        ("P10 (3.29x F=full, U25/U12)", pf[10]),
        ("P13 (4.49x F=full, U12/U12)", pf[13]),
        ("P15 (5.40x F=U50,  U25/U12)", pf[15]),
    ]
    gids = []
    for nm, p in picks:
        print(f"  {nm:34s}: {p['desc']} (bias={p['pers_bias']:.4f}, muon={p['muon_cycle']:.3f})", flush=True)
        gids.append((nm, register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(p["cbean_text"])))))
    print("", flush=True)

    ref_steps = 120
    r_base = run_trial("PyTorch torch.compile(fullgraph) + FA2", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, gid=None)
    wall_s = r_base["train_wall_s"]
    print(f"--- Wall-clock budget locked to PyTorch 120 steps = {wall_s:.2f}s (wall-synced cosine LR) ---\n", flush=True)

    results = [r_base]
    for nm, gid in gids:
        results.append(run_trial(f"Pure-Bean {nm}", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=gid))

    b_ms, b_val = r_base["ms_per_step"], r_base["val_at_wall"]
    print(f"\n=== NATIVE PURE-BEAN UNBIASED GEMM VERDICT: REAL WIKITEXT-103 ({wall_s:.1f}s) ===")
    print(f"{'Configuration':46s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@120':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s}")
    print("-" * 116)
    for r in results:
        spd = b_ms / max(r["ms_per_step"], 1e-6)
        v120 = f"{r['val_at_ref']:.4f}" if r["val_at_ref"] is not None else "  n/a  "
        dv = r["val_at_wall"] - b_val
        print(
            f"{r['label']:46s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{v120:>7s} | {r['val_at_wall']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall']:5.3f}"
        )

    out_p = PORTFOLIOS_DIR / "native_unbiased_v2_wikitext_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "wall_budget_s": wall_s, "results": results}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
