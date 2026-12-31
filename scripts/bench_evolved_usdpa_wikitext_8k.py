#!/usr/bin/env python3
"""Real Out-of-Sample WikiText-103 Benchmark (Llama-609M, T=8192, fullgraph=True):
Evaluates our newly evolved **100% Pure-Bean Unbiased SDPA** `.cbean` capsules
(`U12/U12`, `U12/U06`, `U06/U06`, zero PyTorch slicing/cloning, evolved @cuda schedules)
both isolated (with cuBLAS) and stacked with our evolved **100% Pure-Bean Unbiased GEMM (`U50/U50`)**
against `PyTorch torch.compile(fullgraph=True) + FA2` at equal wall-clock time!
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.unbiased_gemm_fb import compile_unbiased_gemm_fb
from cubeans.evolve.unbiased_sdpa_fb import CompiledUnbiasedSDPAFB, compile_unbiased_sdpa_fb
from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR

ensure_bean_on_path()
from bean_cbean import parse_cbean_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_llama_gemm_only_fa2 import _precompute_rope
from bench_llama_wikitext_wallclock import eval_val_loss, load_wikitext103_bytes
from bench_native_unbiased_wikitext import NativeUGemmLinear, _PHASE, _UGEMM_REG, register_ugemm


# ============================================================================
# 1. Full-Graph Custom Op Registry for Evolved CompiledUnbiasedSDPAFB Capsules
# ============================================================================

_USDPA_REG: Dict[int, CompiledUnbiasedSDPAFB] = {}
_USDPA_PHASE: Dict[int, int] = {}


def register_usdpa(comp: CompiledUnbiasedSDPAFB) -> int:
    sid = len(_USDPA_REG) + 1
    _USDPA_REG[sid] = comp
    _USDPA_PHASE[sid] = 0
    return sid


@torch.library.custom_op("cubeans::evolved_usdpa_fwd", mutates_args=())
def _evolved_usdpa_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return _USDPA_REG[sid].forward(q, k, v)


@_evolved_usdpa_fwd.register_fake
def _evolved_usdpa_fwd_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sid: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("cubeans::evolved_usdpa_bwd", mutates_args=())
def _evolved_usdpa_bwd(
    dO: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, sid: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ph = _USDPA_PHASE[sid]
    _USDPA_PHASE[sid] = ph + 1
    return _USDPA_REG[sid].backward(dO, q, k, v, o, lse, phase=ph)


@_evolved_usdpa_bwd.register_fake
def _evolved_usdpa_bwd_fake(
    dO: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, sid: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty(k.shape, device=k.device, dtype=k.dtype),
        torch.empty(v.shape, device=v.device, dtype=v.dtype),
    )


def _evolved_usdpa_setup(ctx, inputs, output):
    q, k, v, sid = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, o, lse)
    ctx.sid = sid


def _evolved_usdpa_bwd_wrap(ctx, grad_o, grad_lse):
    q, k, v, o, lse = ctx.saved_tensors
    dq, dk, dv = torch.ops.cubeans.evolved_usdpa_bwd(grad_o, q, k, v, o, lse, ctx.sid)
    return dq, dk, dv, None


_evolved_usdpa_fwd.register_autograd(_evolved_usdpa_bwd_wrap, setup_context=_evolved_usdpa_setup)


# ============================================================================
# 2. Full-Graph Llama-609M Model (Zero Graph Breaks!)
# ============================================================================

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


class LlamaBlockFull(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, gid: Optional[int], sid: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.sid = int(sid)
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
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        if self.sid > 0 and self.training:
            a, _ = torch.ops.cubeans.evolved_usdpa_fwd(q, k, v, self.sid)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class LlamaModelFull(nn.Module):
    def __init__(self, *, vocab_size: int = 256, dim: int = 4096, n_layers: int = 3, n_heads: int = 32, mlp_dim: int = 11008, gid: Optional[int] = None, sid: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([LlamaBlockFull(dim, n_heads, mlp_dim, gid=gid, sid=sid) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, self.vocab_size), targets.view(-1))


def run_trial(
    label: str,
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    ref_steps: int,
    wall_budget_s: Optional[float],
    gid: Optional[int],
    sid: int,
) -> Dict[str, Any]:
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModelFull(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=gid, sid=sid).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in base_state_cpu.items()}, strict=True)
    cos, sin = _precompute_rope(8192, 128, dev)

    def _loss_step(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return model(x, c, s, y)

    train_fn = torch.compile(_loss_step, fullgraph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    # Warmup compile + reset weights cleanly
    model.train()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:]).backward()
        opt.step()
    torch.cuda.synchronize(dev)

    model.load_state_dict({k: v.to(dev) for k, v in base_state_cpu.items()}, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    _PHASE[0] = 0
    if sid > 0:
        _USDPA_PHASE[sid] = 0
    torch.cuda.reset_peak_memory_stats(dev)

    n_seq = train_data.shape[0]
    max_steps = ref_steps if wall_budget_s is None else 500
    val_pause_s = 0.0
    val_at_ref: Optional[float] = None
    step_done = 0
    last_gn = 0.0

    torch.cuda.synchronize(dev)
    t_start = time.perf_counter()
    for st in range(max_steps):
        if wall_budget_s is None:
            prog = min(1.0, st / max(1, ref_steps))
        else:
            elapsed = max(0.0, time.perf_counter() - t_start - val_pause_s)
            prog = min(1.0, elapsed / max(wall_budget_s, 1e-6))
        lr = 3e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        _PHASE[0] = st
        seq = train_data[st % n_seq : (st % n_seq) + 1]
        opt.zero_grad(set_to_none=True)
        loss = train_fn(seq[:, :-1], cos, sin, seq[:, 1:])
        loss.backward()
        last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        step_done = st + 1

        if step_done == ref_steps:
            torch.cuda.synchronize(dev)
            tp0 = time.perf_counter()
            val_at_ref = eval_val_loss(model, val_data, cos, sin)
            torch.cuda.synchronize(dev)
            val_pause_s += time.perf_counter() - tp0
            print(f"  [{label}] step {step_done:3d} (equal-step): val={val_at_ref:.4f} (bpb={val_at_ref/math.log(2):.3f}) gn={last_gn:.3f}", flush=True)
        elif step_done in (1, 30, 60, 100, 130):
            print(f"  [{label}] step {step_done:3d}: train={float(loss.item()):.4f} gn={last_gn:.3f}", flush=True)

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
        "tok_per_s": round((8192.0 * step_done) / max(train_wall_s, 1e-6), 1),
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
    if sid > 0:
        _USDPA_REG[sid]._buf_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== EVOLVED 100% PURE-BEAN UNBIASED SDPA + FULL STACK ON REAL WIKITEXT-103 (Llama-609M, T=8192, {gname}) ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=8192, n_train=200, n_val=12, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModelFull(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=None, sid=0)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m; gc.collect()

    # Load evolved SDPA champions from unbiased_bf16_sdpa_fb_sm_89.json
    sdpa_data = json.loads((PORTFOLIOS_DIR / "unbiased_bf16_sdpa_fb_sm_89.json").read_text())
    champs = {(c["r_dq"], c["r_dkv"]): c for c in sdpa_data["recombined_champions"]}
    sid_u12_u12 = register_usdpa(compile_unbiased_sdpa_fb(parse_cbean_text(champs[(8, 8)]["cbean_text"])))
    sid_u12_u06 = register_usdpa(compile_unbiased_sdpa_fb(parse_cbean_text(champs[(8, 16)]["cbean_text"])))
    sid_u06_u06 = register_usdpa(compile_unbiased_sdpa_fb(parse_cbean_text(champs[(16, 16)]["cbean_text"])))

    # Load verified v1 P08 (U50/U50) unbiased GEMM
    pf_v1 = json.loads((PORTFOLIOS_DIR / "unbiased_bf16_gemm_fb_sm_89_v1_backup.json").read_text())["pareto_front"]
    gid_u50 = register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(pf_v1[8]["cbean_text"])))

    ref_steps = 80
    r_base = run_trial("PyTorch torch.compile(fullgraph) + FA2", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, gid=None, sid=0)
    wall_s = r_base["train_wall_s"]
    print(f"--- Wall-clock budget locked to PyTorch 80 steps (T=8192) = {wall_s:.2f}s ---\n", flush=True)

    results = [
        r_base,
        run_trial("cuBLAS + Evolved Pure-Bean SDPA U12/U12", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=None, sid=sid_u12_u12),
        run_trial("cuBLAS + Evolved Pure-Bean SDPA U12/U06", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=None, sid=sid_u12_u06),
        run_trial("cuBLAS + Evolved Pure-Bean SDPA U06/U06", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=None, sid=sid_u06_u06),
        run_trial("100% Pure-Bean (GEMM U50/U50 + SDPA U12/U06)", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=gid_u50, sid=sid_u12_u06),
        run_trial("100% Pure-Bean (GEMM U50/U50 + SDPA U06/U06)", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=gid_u50, sid=sid_u06_u06),
    ]

    b_ms, b_val = r_base["ms_per_step"], r_base["val_at_wall"]
    print(f"\n=== EVOLVED PURE-BEAN UNBIASED SDPA — REAL WIKITEXT-103 (T=8192) VERDICT ({wall_s:.1f}s) ===")
    print(f"{'Configuration':46s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@80':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s}")
    print("-" * 116)
    for r in results:
        spd = b_ms / max(r["ms_per_step"], 1e-6)
        v80 = f"{r['val_at_ref']:.4f}" if r["val_at_ref"] is not None else "  n/a  "
        dv = r["val_at_wall"] - b_val
        print(
            f"{r['label']:46s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{v80:>7s} | {r['val_at_wall']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall']:5.3f}"
        )

    out_p = PORTFOLIOS_DIR / "evolved_usdpa_fullstack_wikitext_8k_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "wall_budget_s": wall_s, "results": results}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
