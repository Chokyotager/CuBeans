#!/usr/bin/env python3
"""3-Minute Falsification Test for Unbiased Lossy Training on Real WikiText-103 (Llama-609M, T=4096):

Tests whether ZERO-BIAS stratified rotating-block backward GEMMs (`E[g_tilde] == g`, exact `1/p`
Horvitz-Thompson scaling, ZERO gather/topk overhead, 100% Pure-Bean `i8/f8e4m3` Tensor Core kernels,
`torch.compile(fullgraph=True)` + exact FA2) beat native PyTorch `torch.compile(fullgraph) + FA2`
on REAL out-of-sample WikiText-103 held-out validation loss in EQUAL WALL-CLOCK TIME!

Configs (all synced to the exact same wall-clock cosine LR schedule over `T_wall = PyTorch 120 steps`):
  1. PyTorch `torch.compile(fullgraph) + FA2` (cuBLAS BF16 baseline)
  2. Pure-Bean `F01` full-K lossless (`1e-12` floor)
  3. Pure-Bean Unbiased-75% bwd (`F=full-K, dA & dB = rotating 75% K-blocks * 4/3`)
  4. Pure-Bean Unbiased-50% bwd (`F=full-K, dA & dB = rotating 50% K-blocks * 2.0`)
  5. Pure-Bean Unbiased-50% `dA`-only (`F=full-K, dB=full-K, dA=rotating 50% * 2.0` — Muon-friendly!)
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

from cubeans.evolve.bf16_gemm_fb import CompiledBF16GemmFB, compile_bf16_gemm_fb
from cubeans.runtime.jit import ensure_bean_on_path

ensure_bean_on_path()
from bean_cbean import parse_cbean_text
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_llama_gemm_only_fa2 import _patch_scale_floor_1e12, _precompute_rope
from bench_llama_wikitext_wallclock import eval_val_loss, load_wikitext103_bytes


# ============================================================================
# 1. Zero-Graph-Break Custom Op Supporting Exact Full-K & Unbiased Rotating-Block Bwd
# ============================================================================

_STEP_COUNTER = [0]
_BASE_COMP: Optional[CompiledBF16GemmFB] = None
# mode_id: 0 = full-K, 1 = unbiased 75% dA&dB, 2 = unbiased 50% dA&dB, 3 = unbiased 50% dA-only (full-K dB)


def _unbiased_slice_pair(
    X: torch.Tensor, Y: torch.Tensor, keep_num: int, keep_den: int, phase: int
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Stratified rotating K-block slice (exact zero bias over `keep_den` steps, 100% coalesced!).
    X: [M, K], Y: [N, K] -> returns (Xs, Ys, inv_p = keep_den / keep_num)."""
    K = X.shape[1]
    blk = K // keep_den
    drop = phase % keep_den
    if keep_num == keep_den - 1:
        # e.g. 3/4 (75%): drop 1 contiguous quarter per step -> exact 3/4 keep, visits every col 3x per 4 steps!
        if drop == 0:
            return X[:, blk:].contiguous(), Y[:, blk:].contiguous(), float(keep_den) / float(keep_num)
        if drop == keep_den - 1:
            return X[:, : blk * keep_num].contiguous(), Y[:, : blk * keep_num].contiguous(), float(keep_den) / float(keep_num)
        xs = torch.cat((X[:, : drop * blk], X[:, (drop + 1) * blk :]), dim=1).contiguous()
        ys = torch.cat((Y[:, : drop * blk], Y[:, (drop + 1) * blk :]), dim=1).contiguous()
        return xs, ys, float(keep_den) / float(keep_num)
    # 1/2 (50%): alternate first half / second half -> ZERO cat, ZERO gather, pure contiguous slice!
    half = K // 2
    if (phase & 1) == 0:
        return X[:, :half].contiguous(), Y[:, :half].contiguous(), 2.0
    return X[:, half:].contiguous(), Y[:, half:].contiguous(), 2.0


@torch.library.custom_op("cubeans::ub_gemm_fwd", mutates_args=())
def _ub_gemm_fwd(x2: torch.Tensor, w: torch.Tensor, mode_id: int) -> torch.Tensor:
    assert _BASE_COMP is not None
    return _BASE_COMP.forward(x2.contiguous(), w.contiguous()).clone()


@_ub_gemm_fwd.register_fake
def _ub_gemm_fwd_fake(x2: torch.Tensor, w: torch.Tensor, mode_id: int) -> torch.Tensor:
    return torch.empty((x2.shape[0], w.shape[0]), device=x2.device, dtype=torch.bfloat16)


@torch.library.custom_op("cubeans::ub_gemm_bwd", mutates_args=())
def _ub_gemm_bwd(
    grad_out: torch.Tensor, x2: torch.Tensor, w: torch.Tensor, mode_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert _BASE_COMP is not None
    gc_c = grad_out.contiguous()
    xc = x2.contiguous()
    wc = w.contiguous()
    if mode_id == 0:
        dx, dw = _BASE_COMP.backward(gc_c, xc, wc)
        return dx.clone(), dw.clone()

    # Use step counter + subtle pointer-independent layer hash? Even simpler: step counter rotates cleanly
    # and we use a per-call rotating counter so different layers see different phases on the same step too!
    ph = _STEP_COUNTER[0]
    _STEP_COUNTER[0] = ph + 1

    # dA = dC[M, N] @ B[N, K] = dC[M, N] @ BT[K, N]^T  (reduction axis is N!)
    # dB = dC[M, N]^T @ A[M, K] = dCT[N, M] @ AT[K, M]^T (reduction axis is M!)
    # Note: _BASE_COMP.forward(U, V) computes U @ V^T in pure-Bean full-K i8:R!
    if mode_id == 1:
        # Unbiased 75% on BOTH dA and dB (exact 4/3 scaling!)
        dCs, Bs, g_a = _unbiased_slice_pair(gc_c, wc.t(), 3, 4, ph)
        dx = (_BASE_COMP.forward(dCs, Bs) * g_a).to(torch.bfloat16)
        dCTs, ATs, g_b = _unbiased_slice_pair(gc_c.t(), xc.t(), 3, 4, ph + 1)
        dw = (_BASE_COMP.forward(dCTs, ATs) * g_b).to(torch.bfloat16)
        return dx, dw
    if mode_id == 2:
        # Unbiased 50% on BOTH dA and dB (exact 2.0 scaling, ZERO cat!)
        dCs, Bs, g_a = _unbiased_slice_pair(gc_c, wc.t(), 1, 2, ph)
        dx = (_BASE_COMP.forward(dCs, Bs) * g_a).to(torch.bfloat16)
        dCTs, ATs, g_b = _unbiased_slice_pair(gc_c.t(), xc.t(), 1, 2, ph + 1)
        dw = (_BASE_COMP.forward(dCTs, ATs) * g_b).to(torch.bfloat16)
        return dx, dw
    # mode_id == 3: Unbiased 50% dA-only (exact 2.0 scaling), 100% FULL-K dB (Muon-friendly!)
    dCs, Bs, g_a = _unbiased_slice_pair(gc_c, wc.t(), 1, 2, ph)
    dx = (_BASE_COMP.forward(dCs, Bs) * g_a).to(torch.bfloat16)
    dw = _BASE_COMP.forward(gc_c.t().contiguous(), xc.t().contiguous()).clone()
    return dx, dw


@_ub_gemm_bwd.register_fake
def _ub_gemm_bwd_fake(
    grad_out: torch.Tensor, x2: torch.Tensor, w: torch.Tensor, mode_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x2, dtype=torch.bfloat16), torch.empty_like(w, dtype=torch.bfloat16)


def _ub_setup(ctx, inputs, output):
    x2, w, mode_id = inputs
    ctx.save_for_backward(x2, w)
    ctx.mode_id = mode_id


def _ub_bwd(ctx, grad_out):
    x2, w = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.ub_gemm_bwd(grad_out, x2, w, ctx.mode_id)
    return dx, dw, None


_ub_gemm_fwd.register_autograd(_ub_bwd, setup_context=_ub_setup)


class UnbiasedBeanLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, mode_id: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.mode_id = int(mode_id)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        y2 = torch.ops.cubeans.ub_gemm_fwd(x.reshape(-1, s[-1]), self.weight, self.mode_id)
        return y2.reshape(*s[:-1], self.weight.shape[0])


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


class LlamaBlockUB(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, mode_id: Optional[int]):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        def _mk(i: int, o: int) -> nn.Module:
            if mode_id is not None:
                return UnbiasedBeanLinear(i, o, mode_id)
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


class LlamaModelUB(nn.Module):
    def __init__(self, *, vocab_size: int = 256, dim: int = 4096, n_layers: int = 3, n_heads: int = 32, mlp_dim: int = 11008, mode_id: Optional[int] = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([LlamaBlockUB(dim, n_heads, mlp_dim, mode_id) for _ in range(n_layers)])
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
    mode_id: Optional[int] = None,
) -> Dict[str, Any]:
    assert _BASE_COMP is not None
    _BASE_COMP._bufs.clear()
    _STEP_COUNTER[0] = 0
    gc.collect()
    torch.cuda.empty_cache()

    model = LlamaModelUB(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, mode_id=mode_id).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)
    cos, sin = _precompute_rope(4096, 128, dev)

    train_fn = torch.compile(model, fullgraph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    # 3 dummy compile warmup passes (no optimizer step!)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:]).backward()
    opt.zero_grad(set_to_none=True)
    _STEP_COUNTER[0] = 0
    torch.cuda.synchronize(dev)

    t_start = time.perf_counter()
    max_steps = min(train_data.shape[0], 240) if wall_budget_s is not None else ref_steps
    val_at_ref: Optional[float] = None
    val_pause_s = 0.0
    step_done = 0
    last_gn = 0.0

    for st in range(max_steps):
        el_now = time.perf_counter() - t_start - val_pause_s
        if wall_budget_s is not None and el_now >= wall_budget_s:
            break

        # Fair cosine LR schedule: synced to wall-clock progress (when wall_budget_s set) or step progress!
        if st < 8:
            cur_lr = lr * (st + 1) / 8.0
        else:
            if wall_budget_s is not None:
                prog = min(1.0, max(0.0, el_now / max(wall_budget_s, 1e-3)))
            else:
                prog = min(1.0, (st - 8) / max(1, ref_steps - 8))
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
        elif step_done in (1, 40, 80, 150, 180):
            print(f"  [{label}] step {step_done:3d}: train={float(loss.item()):.4f} gn={last_gn:.3f} lr={cur_lr:.2e}", flush=True)

        if wall_budget_s is not None:
            torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start - val_pause_s) >= wall_budget_s:
                break

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start - val_pause_s
    ms_st = (train_wall_s / max(1, step_done)) * 1000.0
    final_val = val_at_ref if (step_done == ref_steps and val_at_ref is not None) else eval_val_loss(model, val_data, cos, sin)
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
    }
    print(
        f"==> {label}: {step_done} steps in {train_wall_s:.2f}s ({ms_st:.1f} ms/st) | "
        f"val@{ref_steps}={res['val_at_ref']} | val@wall={final_val:.4f} (bpb={final_val/math.log(2):.3f})\n",
        flush=True,
    )
    del model, train_fn, opt
    _BASE_COMP._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    global _BASE_COMP
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    print(f"=== UNBIASED LOSSY FALSIFICATION TEST ON REAL WIKITEXT-103 (Llama-609M, T=4096, {torch.cuda.get_device_name(dev)}) ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=4096, n_train=240, n_val=20, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModelUB(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, mode_id=None)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m; gc.collect()

    # Use our verified pure-Bean full-K F01 (i8:R/i8:R/f8e4m3:R, 1e-12 floor) as the exact TC engine
    v1_recs = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89_v1_backup.json").read_text())["all_records"]
    g_f01 = max(
        [r for r in v1_recs if r.get("trainable") and r["cosine"] >= 0.999 and r.get("da_cos", 0) >= 0.99 and r.get("db_cos", 0) >= 0.99],
        key=lambda r: r["speedup_fb"],
    )
    _BASE_COMP = compile_bf16_gemm_fb(_patch_scale_floor_1e12(parse_cbean_text(g_f01["cbean_text"])))

    ref_steps = 120
    r_base = run_trial("PyTorch torch.compile(fullgraph) + FA2", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, mode_id=None)
    wall_s = r_base["train_wall_s"]
    print(f"--- Wall-clock budget locked to PyTorch 120 steps = {wall_s:.2f}s (wall-synced cosine LR) ---\n", flush=True)

    results = [r_base]
    for label, mid in (
        ("Pure-Bean F01 (100% full-K lossless)", 0),
        ("Pure-Bean Unbiased-75% bwd (rot 3/4 * 4/3)", 1),
        ("Pure-Bean Unbiased-50% bwd (rot 1/2 * 2.0)", 2),
        ("Pure-Bean Unbiased-50% dA-only (full-K dB)", 3),
    ):
        results.append(run_trial(label, base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, mode_id=mid))

    b_ms, b_val = r_base["ms_per_step"], r_base["val_at_wall"]
    print(f"\n=== FALSIFICATION VERDICT: REAL WIKITEXT-103 EQUAL WALL-CLOCK ({wall_s:.1f}s, cosine LR) ===")
    print(f"{'Configuration':44s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@120':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s}")
    print("-" * 114)
    for r in results:
        spd = b_ms / max(r["ms_per_step"], 1e-6)
        v120 = f"{r['val_at_ref']:.4f}" if r["val_at_ref"] is not None else "  n/a  "
        dv = r["val_at_wall"] - b_val
        print(
            f"{r['label']:44s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{v120:>7s} | {r['val_at_wall']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall']:5.3f}"
        )

    out_p = PORTFOLIOS_DIR / "unbiased_lossy_falsification_sm_89.json"
    out_p.write_text(json.dumps({"wall_budget_s": wall_s, "results": results}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
