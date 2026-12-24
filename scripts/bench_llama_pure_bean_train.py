#!/usr/bin/env python3
"""End-to-End Llama-Style Training Benchmark: Native PyTorch (`torch.compile` + FA2) vs
100% Pure-Bean Drop-In (`bf16_gemm_fb` + `global_sdpa_fb`, NO megakernels).

Tests whether a ~214M Llama-style model (`dim=2048, layers=4, heads=16, head_dim=128,
mlp=5632, seq_len=4096`) trains cleanly, converges on held-out validation loss (including
long-range retrieval tokens), and measures real end-to-end tokens/sec and ms/step!
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.bf16_gemm_fb import CBeanLinearFB, CompiledBF16GemmFB, compile_bf16_gemm_fb
from cubeans.evolve.global_sdpa_fb import CompiledGlobalSDPAFB, compile_global_sdpa_fb, run_cbean_sdpa_trainable
from cubeans.runtime.jit import ensure_bean_on_path

ensure_bean_on_path()
from bean_cbean import parse_cbean_text
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR


# ============================================================================
# 1. RoPE + RMSNorm + SwiGLU Llama-Style Model (~214M params, T=4096)
# ============================================================================

def _precompute_rope(seq_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)
    sin = freqs.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class LlamaBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_dim: int,
        gemm_compiled: Optional[CompiledBF16GemmFB] = None,
        sdpa_compiled: Optional[CompiledGlobalSDPAFB] = None,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.sdpa_compiled = sdpa_compiled
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        def _mk_lin(in_f: int, out_f: int) -> nn.Module:
            lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            return CBeanLinearFB(lin, gemm_compiled) if gemm_compiled is not None else lin

        self.q_proj = _mk_lin(dim, dim)
        self.k_proj = _mk_lin(dim, dim)
        self.v_proj = _mk_lin(dim, dim)
        self.o_proj = _mk_lin(dim, dim)
        self.gate_proj = _mk_lin(dim, mlp_dim)
        self.up_proj = _mk_lin(dim, mlp_dim)
        self.down_proj = _mk_lin(mlp_dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = _apply_rope(self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.sdpa_compiled is not None:
            a = run_cbean_sdpa_trainable(q, k, v, self.sdpa_compiled)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, D))

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class LlamaModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 2048,
        dim: int = 2048,
        n_layers: int = 4,
        n_heads: int = 16,
        mlp_dim: int = 5632,
        seq_len: int = 4096,
        gemm_compiled: Optional[CompiledBF16GemmFB] = None,
        sdpa_compiled: Optional[CompiledGlobalSDPAFB] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([
            LlamaBlock(dim, n_heads, mlp_dim, gemm_compiled=gemm_compiled, sdpa_compiled=sdpa_compiled)
            for _ in range(n_layers)
        ])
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
        return F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), targets.reshape(-1))


# ============================================================================
# 2. Structured Long-Context Language Dataset (Local Phrases + Long-Range Copy)
# ============================================================================

def make_long_context_lm_data(
    *,
    vocab_size: int = 2048,
    seq_len: int = 4096,
    n_train: int = 80,
    n_val: int = 12,
    device: torch.device = torch.device("cuda:0"),
    seed: int = 20261224,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Structured language corpus with Markov transitions, recurring phrases, AND long-range recall."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    next_tok = torch.randint(0, vocab_size, (vocab_size, 8), generator=g)
    motifs = torch.randint(0, vocab_size, (64, 16), generator=g)

    def _gen(n_seqs: int) -> torch.Tensor:
        out = torch.empty((n_seqs, seq_len + 1), dtype=torch.long)
        cur = torch.randint(0, vocab_size, (n_seqs,), generator=g)
        out[:, 0] = cur
        t = 1
        while t < seq_len + 1:
            if t + 16 <= seq_len + 1 and (t % 64 == 1):
                m_ids = torch.randint(0, 64, (n_seqs,), generator=g)
                out[:, t : t + 16] = motifs[m_ids]
                cur = out[:, t + 15]
                t += 16
            elif t >= 1024 and t + 16 <= seq_len + 1 and (t % 256 == 17):
                # Long-range global recall: repeat a 16-token span from 1024 tokens earlier!
                out[:, t : t + 16] = out[:, t - 1024 : t - 1008]
                cur = out[:, t + 15]
                t += 16
            else:
                ch = torch.randint(0, 8, (n_seqs,), generator=g)
                nxt = next_tok[cur, ch]
                jump = torch.rand((n_seqs,), generator=g) < 0.10
                rand_t = torch.randint(0, vocab_size, (n_seqs,), generator=g)
                cur = torch.where(jump, rand_t, nxt)
                out[:, t] = cur
                t += 1
        return out.to(device=device)

    return _gen(n_train), _gen(n_val)


# ============================================================================
# 3. Training Runner
# ============================================================================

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


def run_training_trial(
    label: str,
    base_state: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    steps: int = 60,
    warmup_steps: int = 8,
    lr: float = 3e-4,
    use_compile: bool = False,
    gemm_compiled: Optional[CompiledBF16GemmFB] = None,
    sdpa_compiled: Optional[CompiledGlobalSDPAFB] = None,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModel(
        vocab_size=2048, dim=2048, n_layers=4, n_heads=16, mlp_dim=5632, seq_len=4096,
        gemm_compiled=gemm_compiled, sdpa_compiled=sdpa_compiled,
    ).to(dev)
    model.load_state_dict(base_state, strict=True)

    cos, sin = _precompute_rope(4096, 128, dev)
    init_val = eval_val_loss(model, val_data, cos, sin)

    train_fn: nn.Module = torch.compile(model) if use_compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    losses = []
    grad_norms = []
    t_meas_start = None
    n_meas = 0

    for st in range(steps):
        if st == warmup_steps:
            torch.cuda.synchronize(dev)
            t_meas_start = time.perf_counter()

        bi = st % train_data.shape[0]
        x = train_data[bi : bi + 1, :-1]
        y = train_data[bi : bi + 1, 1:]

        # Cosine LR with 5-step warmup
        if st < 5:
            cur_lr = lr * (st + 1) / 5.0
        else:
            prog = (st - 5) / max(1, steps - 5)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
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
        if st >= warmup_steps:
            n_meas += 1
        if st in (0, 9, 19, 29, 39, 49, steps - 1):
            print(f"  [{label}] step {st+1:3d}/{steps}: loss={lv:.4f} grad_norm={gn:.3f}", flush=True)

    torch.cuda.synchronize(dev)
    t_meas = time.perf_counter() - (t_meas_start or time.perf_counter())
    ms_per_step = (t_meas / max(1, n_meas)) * 1000.0
    tok_per_s = (4096.0 * n_meas) / max(t_meas, 1e-6)
    final_val = eval_val_loss(model, val_data, cos, sin)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    finite_ok = all(math.isfinite(x) for x in losses) and math.isfinite(final_val)

    res = {
        "label": label,
        "init_val_loss": round(init_val, 4),
        "final_train_loss": round(sum(losses[-5:]) / 5.0, 4),
        "final_val_loss": round(final_val, 4),
        "val_drop": round(init_val - final_val, 4),
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "mean_grad_norm": round(sum(grad_norms) / len(grad_norms), 3),
        "stable": finite_ok,
    }
    print(
        f"==> {label}: val {init_val:.4f} -> {final_val:.4f} (drop={init_val-final_val:+.4f}) | "
        f"{ms_per_step:.2f} ms/step ({tok_per_s:,.0f} tok/s) | peak={peak_gb:.2f} GB | stable={finite_ok}\n",
        flush=True,
    )
    del model, train_fn, opt
    torch.cuda.empty_cache()
    return res


def _pick_pareto(path: Path, *, max_rmse: float, min_cos: float) -> Dict[str, Any]:
    d = json.loads(path.read_text())
    pf = [
        p for p in d["pareto_front"]
        if p.get("trainable", True)
        and p["rel_rmse"] <= max_rmse
        and p["cosine"] >= min_cos
        and p.get("speedup_fwd", p.get("speedup_f", 1.0)) >= 0.9
    ]
    if not pf:
        pf = [p for p in d["pareto_front"] if p.get("trainable", True)] or d["pareto_front"]
    return max(pf, key=lambda p: p["speedup_fb"])


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== LLAMA-214M PURE-BEAN DROP-IN TRAINING BENCHMARK on {gname} (T=4096, 60 steps) ===", flush=True)

    train_data, val_data = make_long_context_lm_data(device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModel(vocab_size=2048, dim=2048, n_layers=4, n_heads=16, mlp_dim=5632, seq_len=4096).to(dev)
    n_params = sum(p.numel() for p in ref_m.parameters())
    print(f"Model params: {n_params/1e6:.1f}M (dim=2048, layers=4, heads=16, mlp=5632, seq_len=4096)\n", flush=True)
    base_state = copy.deepcopy(ref_m.state_dict())
    del ref_m
    torch.cuda.empty_cache()

    gemm_json = PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89.json"
    sdpa_json = PORTFOLIOS_DIR / "global_sdpa_fb_sm_89.json"

    g_hi = _pick_pareto(gemm_json, max_rmse=0.10, min_cos=0.99)   # Near-lossless fast GEMM (~1.72x, cos=0.9998!)
    g_fast = _pick_pareto(gemm_json, max_rmse=0.45, min_cos=0.88) # Fastest trainable GEMM (~1.81x+)
    s_4x = _pick_pareto(sdpa_json, max_rmse=0.46, min_cos=0.90)   # Global 4x SDPA (~1.3-1.45x, cos=0.91+)
    s_8x = _pick_pareto(sdpa_json, max_rmse=0.55, min_cos=0.82)   # Global 8x SDPA (~2.2x, cos=0.87+)

    print("Selected evolved 100% pure-Bean .cbean capsules:")
    print(f"  GEMM hi-acc : {g_hi['desc']} (fb={g_hi['speedup_fb']:.2f}x, rmse={g_hi['rel_rmse']:.4f}, cos={g_hi['cosine']:.4f})")
    print(f"  GEMM fastest: {g_fast['desc']} (fb={g_fast['speedup_fb']:.2f}x, rmse={g_fast['rel_rmse']:.4f}, cos={g_fast['cosine']:.4f})")
    print(f"  SDPA 4x     : {s_4x['desc']} (fb={s_4x['speedup_fb']:.2f}x, rmse={s_4x['rel_rmse']:.4f}, cos={s_4x['cosine']:.4f})")
    print(f"  SDPA 8x     : {s_8x['desc']} (fb={s_8x['speedup_fb']:.2f}x, rmse={s_8x['rel_rmse']:.4f}, cos={s_8x['cosine']:.4f})\n", flush=True)

    results = []

    # 1. Native PyTorch + torch.compile() + FlashAttention-2
    results.append(run_training_trial(
        "PyTorch torch.compile() + FA2",
        base_state, train_data, val_data, dev=dev, steps=60, use_compile=True,
    ))

    # 2. Pure-Bean Drop-In (Balanced: Near-lossless GEMM + Global 4x SDPA, NO megakernels!)
    cg_hi = compile_bf16_gemm_fb(parse_cbean_text(g_hi["cbean_text"]))
    cs_4x = compile_global_sdpa_fb(parse_cbean_text(s_4x["cbean_text"]))
    results.append(run_training_trial(
        "Pure-Bean Drop-In (GEMM hi-acc + Global SDPA 4x)",
        base_state, train_data, val_data, dev=dev, steps=60, use_compile=False,
        gemm_compiled=cg_hi, sdpa_compiled=cs_4x,
    ))

    # 3. Pure-Bean Drop-In (Fastest: Fastest GEMM + Global 8x SDPA, NO megakernels!)
    cg_fast = compile_bf16_gemm_fb(parse_cbean_text(g_fast["cbean_text"]))
    cs_8x = compile_global_sdpa_fb(parse_cbean_text(s_8x["cbean_text"]))
    results.append(run_training_trial(
        "Pure-Bean Drop-In (GEMM fastest + Global SDPA 8x)",
        base_state, train_data, val_data, dev=dev, steps=60, use_compile=False,
        gemm_compiled=cg_fast, sdpa_compiled=cs_8x,
    ))

    base_ms = results[0]["ms_per_step"]
    print("\n=== SUMMARY: LLAMA-214M (T=4096) END-TO-END TRAINING ===")
    print(f"{'Configuration':50s} | {'ms/step':>8s} | {'vs Comp+FA2':>11s} | {'tok/s':>8s} | {'ValLoss':>8s} | {'Drop':>7s}")
    print("-" * 108)
    for r in results:
        spd = base_ms / max(r["ms_per_step"], 1e-6)
        print(f"{r['label']:50s} | {r['ms_per_step']:8.2f} | {spd:10.2f}x | {r['tok_per_s']:8.0f} | {r['final_val_loss']:8.4f} | {r['val_drop']:+7.4f}")

    out_p = PORTFOLIOS_DIR / "llama_pure_bean_train_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "n_params": n_params, "results": results}, indent=2))
    print(f"\nSaved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
