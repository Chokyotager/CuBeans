#!/usr/bin/env python3
"""Real Out-of-Sample WikiText-103 Benchmark (Llama-609M, T=8192, fullgraph=True):
100% Pure-Bean Fused Megakernels (RMSNorm->i8 pack->Fused QKV, Evolved Unbiased SDPA U12/U06,
O_proj+Res, RMSNorm->i8 pack->Fused GateUp->SwiGLU->i8 pack->Down+Res, zero cuBLAS/FA2/clones!)
head-to-head against `PyTorch torch.compile(fullgraph=True) + FA2` on BOTH AdamW AND Muon
at equal wall-clock time!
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

from cubeans.evolve.unbiased_sdpa_fb import compile_unbiased_sdpa_fb
from cubeans.mega.unbiased_block import (
    PureBeanMegaEngine,
    _MEGA_PHASE,
    _MEGA_REG,
    mega_linear_residual,
    mega_rmsnorm_linear,
    mega_swiglu_down_residual,
    register_mega_engine,
)
from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR

ensure_bean_on_path()
from bean_cbean import parse_cbean_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_evolved_usdpa_wikitext_8k import (
    LlamaModelFull,
    _USDPA_PHASE,
    _USDPA_REG,
    _apply_rope,
    register_usdpa,
)
from bench_llama_gemm_only_fa2 import _precompute_rope
from bench_llama_wikitext_wallclock import eval_val_loss, load_wikitext103_bytes
from bench_muon_wikitext import MuonWithAuxAdamW


# ============================================================================
# 1. 100% Pure-Bean Megakernel Llama-609M (Exact Weight-Equivalent to LlamaModelFull!)
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class LlamaBlockMega(nn.Module):
    """Exact parameter-equivalent Transformer block using 100% Pure-Bean Fused Megakernels + Unbiased SDPA."""

    def __init__(self, dim: int, n_heads: int, mlp_dim: int, mid: int, sid: int):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.mlp_dim = mlp_dim
        self.mid = int(mid)
        self.sid = int(sid)

        self.norm1_w = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.w_qkv = nn.Parameter(torch.empty((3 * dim, dim), dtype=torch.bfloat16))
        self.w_o = nn.Parameter(torch.empty((dim, dim), dtype=torch.bfloat16))
        self.norm2_w = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.w_gu = nn.Parameter(torch.empty((2 * mlp_dim, dim), dtype=torch.bfloat16))
        self.w_down = nn.Parameter(torch.empty((dim, mlp_dim), dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if self.training:
            # 1. Fused RMSNorm -> i8 pack -> Wide QKV GEMM
            qkv = mega_rmsnorm_linear(x, self.norm1_w, self.w_qkv, self.mid)
            q, k, v = qkv.split(D, dim=-1)
            q = _apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            k = _apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
            # 2. Evolved Pure-Bean Unbiased SDPA
            a, _ = torch.ops.cubeans.evolved_usdpa_fwd(q, k, v, self.sid)
            # 3. Fused O_proj + Residual
            x = mega_linear_residual(a.transpose(1, 2).reshape(B, T, D), self.w_o, x, self.mid)
            # 4. Fused RMSNorm -> i8 pack -> Wide Gate+Up GEMM
            gu = mega_rmsnorm_linear(x, self.norm2_w, self.w_gu, self.mid)
            # 5. Fused SwiGLU -> i8 pack -> Down_proj + Residual
            return mega_swiglu_down_residual(gu, self.w_down, x, self.mid)
        else:
            # Exact BF16 eval path (apples-to-apples validation loss!)
            xf = x.float()
            h = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm1_w.float()).to(x.dtype)
            q, k, v = F.linear(h, self.w_qkv).split(D, dim=-1)
            q = _apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            k = _apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(a.transpose(1, 2).reshape(B, T, D), self.w_o)
            xf2 = x.float()
            h2 = (xf2 * torch.rsqrt(xf2.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm2_w.float()).to(x.dtype)
            g, u = F.linear(h2, self.w_gu).split(self.mlp_dim, dim=-1)
            return x + F.linear(F.silu(g) * u, self.w_down)


class LlamaModelMega(nn.Module):
    def __init__(self, *, vocab_size: int = 256, dim: int = 4096, n_layers: int = 3, n_heads: int = 32, mlp_dim: int = 11008, mid: int, sid: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([LlamaBlockMega(dim, n_heads, mlp_dim, mid=mid, sid=sid) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)

    def load_from_llama_state(self, ref_sd: Dict[str, torch.Tensor], dev: torch.device) -> None:
        """Load exact identical initial weights from unfused LlamaModelFull state_dict!"""
        with torch.no_grad():
            self.tok_emb.weight.copy_(ref_sd["tok_emb.weight"].to(dev))
            self.norm.weight.copy_(ref_sd["norm.weight"].to(dev))
            self.lm_head.weight.copy_(ref_sd["lm_head.weight"].to(dev))
            for i, lyr in enumerate(self.layers):
                p = f"layers.{i}"
                lyr.norm1_w.copy_(ref_sd[f"{p}.norm1.weight"].to(dev))
                lyr.w_qkv.copy_(torch.cat([ref_sd[f"{p}.q_proj.weight"], ref_sd[f"{p}.k_proj.weight"], ref_sd[f"{p}.v_proj.weight"]], dim=0).to(dev))
                lyr.w_o.copy_(ref_sd[f"{p}.o_proj.weight"].to(dev))
                lyr.norm2_w.copy_(ref_sd[f"{p}.norm2.weight"].to(dev))
                lyr.w_gu.copy_(torch.cat([ref_sd[f"{p}.gate_proj.weight"], ref_sd[f"{p}.up_proj.weight"]], dim=0).to(dev))
                lyr.w_down.copy_(ref_sd[f"{p}.down_proj.weight"].to(dev))

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, self.vocab_size), targets.view(-1))


def _make_opt(model: nn.Module, opt_kind: str):
    if opt_kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    return MuonWithAuxAdamW(model, lr_muon=0.02, lr_adam=3e-4, momentum=0.95, weight_decay=0.01)


def run_trial(
    label: str,
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    ref_steps: int,
    wall_budget_s: Optional[float],
    mid: Optional[int],
    sid: int,
    opt_kind: str = "adamw",
) -> Dict[str, Any]:
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    if mid is None:
        model: nn.Module = LlamaModelFull(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=None, sid=0).to(dev)
        model.load_state_dict({k: v.to(dev) for k, v in base_state_cpu.items()}, strict=True)
    else:
        model = LlamaModelMega(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, mid=mid, sid=sid).to(dev)
        model.load_from_llama_state(base_state_cpu, dev)

    cos, sin = _precompute_rope(8192, 128, dev)
    train_fn = torch.compile(lambda x, c, s, y: model(x, c, s, y), fullgraph=True)
    opt = _make_opt(model, opt_kind)

    # Warmup compile + reset weights cleanly
    model.train()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:]).backward()
        opt.step()
    torch.cuda.synchronize(dev)

    if mid is None:
        model.load_state_dict({k: v.to(dev) for k, v in base_state_cpu.items()}, strict=True)
    else:
        model.load_from_llama_state(base_state_cpu, dev)
    opt = _make_opt(model, opt_kind)
    _MEGA_PHASE["step"] = 0
    if sid > 0:
        _USDPA_PHASE[sid] = 0
    torch.cuda.reset_peak_memory_stats(dev)

    n_seq = train_data.shape[0]
    max_steps = ref_steps if wall_budget_s is None else 600
    val_pause_s = 0.0
    val_at_ref: Optional[float] = None
    step_done = 0
    last_gn = 0.0
    base_lrs = [pg["lr"] for pg in opt.param_groups] if hasattr(opt, "param_groups") else []

    torch.cuda.synchronize(dev)
    t_start = time.perf_counter()
    for st in range(max_steps):
        if wall_budget_s is None:
            prog = min(1.0, st / max(1, ref_steps))
        else:
            elapsed = max(0.0, time.perf_counter() - t_start - val_pause_s)
            prog = min(1.0, elapsed / max(wall_budget_s, 1e-6))
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        if hasattr(opt, "set_lr_mult"):
            opt.set_lr_mult(mult)
        else:
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult

        _MEGA_PHASE["step"] = st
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
        elif step_done in (1, 30, 60, 100, 140, 180):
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
        "opt": opt_kind,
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
    if mid is not None:
        _MEGA_REG[mid]._bufs.clear()
    if sid > 0:
        _USDPA_REG[sid]._buf_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== 100% PURE-BEAN FUSED MEGAKERNEL + UNBIASED SDPA ON REAL WIKITEXT-103 (Llama-609M, T=8192, {gname}) ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=8192, n_train=250, n_val=12, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModelFull(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=None, sid=0)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m; gc.collect()

    # Load evolved SDPA U12/U06 champion
    sdpa_data = json.loads((PORTFOLIOS_DIR / "unbiased_sdpa_pareto_sm_89.json").read_text())
    c1206 = [c for c in sdpa_data["recombined_champions"] if (c["r_dq"], c["r_dkv"]) == (8, 16)][0]
    sid_1206 = register_usdpa(compile_unbiased_sdpa_fb(parse_cbean_text(c1206["cbean_text"])))

    mid_50_50 = register_mega_engine(PureBeanMegaEngine(dev, rot_da=2, rot_db=2))
    mid_50_12 = register_mega_engine(PureBeanMegaEngine(dev, rot_da=2, rot_db=8))
    mid_25_12 = register_mega_engine(PureBeanMegaEngine(dev, rot_da=4, rot_db=8))

    ref_steps = 80
    # === Part A: AdamW ===
    r_pt_a = run_trial("PyTorch torch.compile(fullgraph) + FA2 [AdamW]", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, mid=None, sid=0, opt_kind="adamw")
    wall_a = r_pt_a["train_wall_s"]
    print(f"--- [AdamW] Wall-clock budget locked to PyTorch 80 steps (T=8192) = {wall_a:.2f}s ---\n", flush=True)
    res_adam = [
        r_pt_a,
        run_trial("Pure-Bean Megakernel (i8 U50/U50 + SDPA U12/U06) [AdamW]", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_a, mid=mid_50_50, sid=sid_1206, opt_kind="adamw"),
        run_trial("Pure-Bean Megakernel (i8 U50/U12 + SDPA U12/U06) [AdamW]", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_a, mid=mid_50_12, sid=sid_1206, opt_kind="adamw"),
        run_trial("Pure-Bean Megakernel (i8 U25/U12 + SDPA U12/U06) [AdamW]", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_a, mid=mid_25_12, sid=sid_1206, opt_kind="adamw"),
    ]

    # === Part B: Muon ===
    r_pt_m = run_trial("PyTorch torch.compile(fullgraph) + FA2 [Muon]", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, mid=None, sid=0, opt_kind="muon")
    wall_m = r_pt_m["train_wall_s"]
    print(f"--- [Muon] Wall-clock budget locked to PyTorch 80 steps (T=8192) = {wall_m:.2f}s ---\n", flush=True)
    res_muon = [
        r_pt_m,
        run_trial("Pure-Bean Megakernel (i8 U50/U12 + SDPA U12/U06) [Muon]", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_m, mid=mid_50_12, sid=sid_1206, opt_kind="muon"),
    ]

    def _print_table(title: str, rows: List[Dict[str, Any]]):
        b_ms, b_val = rows[0]["ms_per_step"], rows[0]["val_at_wall"]
        print(f"\n=== {title} ===")
        print(f"{'Configuration':58s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@80':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s} | {'VRAM':>5s}")
        print("-" * 134)
        for r in rows:
            spd = b_ms / max(r["ms_per_step"], 1e-6)
            v80 = f"{r['val_at_ref']:.4f}" if r["val_at_ref"] is not None else "  n/a  "
            dv = r["val_at_wall"] - b_val
            print(
                f"{r['label']:58s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
                f"{v80:>7s} | {r['val_at_wall']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall']:5.3f} | {r['peak_vram_gb']:4.2f}G"
            )

    _print_table(f"ADAMW — REAL WIKITEXT-103 (T=8192) EQUAL-WALL VERDICT ({wall_a:.1f}s)", res_adam)
    _print_table(f"MUON  — REAL WIKITEXT-103 (T=8192) EQUAL-WALL VERDICT ({wall_m:.1f}s)", res_muon)

    out_p = PORTFOLIOS_DIR / "megakernel_fullstack_wikitext_8k_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "adamw": res_adam, "muon": res_muon}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
