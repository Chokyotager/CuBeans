#!/usr/bin/env python3
"""End-to-End Large Llama Training Benchmark:
Native PyTorch (`torch.compile` + FA2) vs 100% Pure-Bean Drop-In (`bf16_gemm_fb` +
`global_sdpa_fb`, NO megakernels) with `@torch.compile` on all non-Bean ops!

Benchmarks two Llama-7B-width regimes on RTX 4080 SUPER (16 GB):
  A) Llama-826M (`dim=4096, layers=4, heads=32, head_dim=128, mlp=11008, T=4096`), 50 steps
  B) Llama-624M Long-Context (`dim=4096, layers=3, heads=32, head_dim=128, mlp=11008, T=8192`), 40 steps

Every configuration starts from identical weights, sees identical training/validation
batches (including 1024-token long-range recall spans), and runs identical AdamW + cosine LR.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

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
# 1. Non-Bean Glue Ops (Eager vs `@torch.compile`)
# ============================================================================

def _precompute_rope(seq_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)
    sin = freqs.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)
    return cos, sin


def _rmsnorm_impl(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _rope_prep_impl(
    q_lin: torch.Tensor,
    k_lin: torch.Tensor,
    v_lin: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = q_lin.shape
    q = q_lin.view(B, T, n_heads, head_dim).transpose(1, 2)
    k = k_lin.view(B, T, n_heads, head_dim).transpose(1, 2)
    v = v_lin.view(B, T, n_heads, head_dim).transpose(1, 2)
    q1, q2 = q[..., ::2], q[..., 1::2]
    k1, k2 = k[..., ::2], k[..., 1::2]
    q_rot = torch.stack((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1).flatten(-2)
    k_rot = torch.stack((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1).flatten(-2)
    return q_rot.contiguous(), k_rot.contiguous(), v.contiguous()


def _swiglu_impl(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return F.silu(g) * u


def _resid_rmsnorm_impl(
    x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_new = x + delta
    xf = x_new.float()
    h = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
    return x_new, h


def _attn_out_reshape_impl(a: torch.Tensor) -> torch.Tensor:
    B, H, T, D = a.shape
    return a.transpose(1, 2).reshape(B, T, H * D).contiguous()


def _lm_loss_impl(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    lm_w: torch.Tensor,
    targets: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    h = _rmsnorm_impl(x, norm_w, eps)
    logits = F.linear(h, lm_w)
    if targets is None:
        return logits
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1))


# Compiled versions used exclusively for non-Bean ops in the Pure-Bean drop-in model
_rmsnorm_compiled = torch.compile(_rmsnorm_impl)
_rope_prep_compiled = torch.compile(_rope_prep_impl)
_swiglu_compiled = torch.compile(_swiglu_impl)
_resid_rmsnorm_compiled = torch.compile(_resid_rmsnorm_impl)
_attn_out_reshape_compiled = torch.compile(_attn_out_reshape_impl)
_lm_loss_compiled = torch.compile(_lm_loss_impl)


# ============================================================================
# 2. Llama-Style Model (Supports Native PyTorch `torch.compile` OR
#    Pure-Bean Drop-In + `@torch.compile` on non-Bean glue ops)
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))


class LlamaBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_dim: int,
        *,
        gemm_compiled: Optional[CompiledBF16GemmFB] = None,
        sdpa_compiled: Optional[CompiledGlobalSDPAFB] = None,
        compile_glue: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.sdpa_compiled = sdpa_compiled
        self.compile_glue = compile_glue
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
        if self.compile_glue:
            h = _rmsnorm_compiled(x, self.norm1.weight, self.norm1.eps)
            q, k, v = _rope_prep_compiled(
                self.q_proj(h), self.k_proj(h), self.v_proj(h),
                cos, sin, self.n_heads, self.head_dim,
            )
            if self.sdpa_compiled is not None:
                a = run_cbean_sdpa_trainable(q, k, v, self.sdpa_compiled)
            else:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a_flat = _attn_out_reshape_compiled(a)
            x, h2 = _resid_rmsnorm_compiled(x, self.o_proj(a_flat), self.norm2.weight, self.norm2.eps)
            m = _swiglu_compiled(self.gate_proj(h2), self.up_proj(h2))
            return x + self.down_proj(m)
        else:
            h = _rmsnorm_impl(x, self.norm1.weight, self.norm1.eps)
            q, k, v = _rope_prep_impl(
                self.q_proj(h), self.k_proj(h), self.v_proj(h),
                cos, sin, self.n_heads, self.head_dim,
            )
            if self.sdpa_compiled is not None:
                a = run_cbean_sdpa_trainable(q, k, v, self.sdpa_compiled)
            else:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a_flat = _attn_out_reshape_impl(a)
            x, h2 = _resid_rmsnorm_impl(x, self.o_proj(a_flat), self.norm2.weight, self.norm2.eps)
            m = _swiglu_impl(self.gate_proj(h2), self.up_proj(h2))
            return x + self.down_proj(m)


class LlamaModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 2048,
        dim: int = 4096,
        n_layers: int = 4,
        n_heads: int = 32,
        mlp_dim: int = 11008,
        seq_len: int = 4096,
        gemm_compiled: Optional[CompiledBF16GemmFB] = None,
        sdpa_compiled: Optional[CompiledGlobalSDPAFB] = None,
        compile_glue: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.compile_glue = compile_glue
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([
            LlamaBlock(
                dim, n_heads, mlp_dim,
                gemm_compiled=gemm_compiled,
                sdpa_compiled=sdpa_compiled,
                compile_glue=compile_glue,
            )
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x, cos, sin)
        if self.compile_glue:
            return _lm_loss_compiled(x, self.norm_f.weight, self.lm_head.weight, targets, self.norm_f.eps)
        return _lm_loss_impl(x, self.norm_f.weight, self.lm_head.weight, targets, self.norm_f.eps)


# ============================================================================
# 3. Structured Long-Context Language Dataset (Local Motifs + 1024-tok Recall)
# ============================================================================

def make_long_context_lm_data(
    *,
    vocab_size: int = 2048,
    seq_len: int = 4096,
    n_train: int = 64,
    n_val: int = 10,
    device: torch.device = torch.device("cuda:0"),
    seed: int = 20261224,
) -> Tuple[torch.Tensor, torch.Tensor]:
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
# 4. Training Runner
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
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    dim: int,
    n_layers: int,
    n_heads: int,
    mlp_dim: int,
    seq_len: int,
    steps: int = 50,
    warmup_steps: int = 6,
    lr: float = 2e-4,
    use_full_compile: bool = False,
    compile_glue: bool = False,
    gemm_compiled: Optional[CompiledBF16GemmFB] = None,
    sdpa_compiled: Optional[CompiledGlobalSDPAFB] = None,
) -> Dict[str, Any]:
    if gemm_compiled is not None:
        gemm_compiled._bufs.clear()
    if sdpa_compiled is not None:
        sdpa_compiled._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModel(
        vocab_size=2048,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        mlp_dim=mlp_dim,
        seq_len=seq_len,
        gemm_compiled=gemm_compiled,
        sdpa_compiled=sdpa_compiled,
        compile_glue=compile_glue,
    ).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)

    cos, sin = _precompute_rope(seq_len, dim // n_heads, dev)
    init_val = eval_val_loss(model, val_data, cos, sin)

    train_fn: nn.Module = torch.compile(model) if use_full_compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    losses: List[float] = []
    grad_norms: List[float] = []
    t_meas_start: Optional[float] = None
    n_meas = 0

    for st in range(steps):
        if st == warmup_steps:
            torch.cuda.synchronize(dev)
            t_meas_start = time.perf_counter()

        bi = st % train_data.shape[0]
        x = train_data[bi : bi + 1, :-1]
        y = train_data[bi : bi + 1, 1:]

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
        if st in (0, 9, 19, 29, 39, steps - 1):
            print(f"  [{label}] step {st+1:3d}/{steps}: loss={lv:.4f} grad_norm={gn:.3f}", flush=True)

    torch.cuda.synchronize(dev)
    t_meas = time.perf_counter() - (t_meas_start or time.perf_counter())
    ms_per_step = (t_meas / max(1, n_meas)) * 1000.0
    tok_per_s = (float(seq_len) * n_meas) / max(t_meas, 1e-6)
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
    if gemm_compiled is not None:
        gemm_compiled._bufs.clear()
    if sdpa_compiled is not None:
        sdpa_compiled._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_suite(
    suite_name: str,
    *,
    dev: torch.device,
    dim: int,
    n_layers: int,
    n_heads: int,
    mlp_dim: int,
    seq_len: int,
    steps: int,
    cg_p01: CompiledBF16GemmFB,
    cg_p02: CompiledBF16GemmFB,
    cs_4x: CompiledGlobalSDPAFB,
    cs_8x: CompiledGlobalSDPAFB,
) -> Dict[str, Any]:
    print(
        f"\n{'='*92}\n"
        f"SUITE: {suite_name} (dim={dim}, layers={n_layers}, heads={n_heads}, mlp={mlp_dim}, T={seq_len}, {steps} steps)\n"
        f"{'='*92}",
        flush=True,
    )
    train_data, val_data = make_long_context_lm_data(seq_len=seq_len, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModel(
        vocab_size=2048, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
    )
    n_params = sum(p.numel() for p in ref_m.parameters())
    print(f"Model params: {n_params/1e6:.1f}M\n", flush=True)
    # Keep reference weights on CPU so GPU VRAM is 100% free during trials!
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m
    gc.collect()
    torch.cuda.empty_cache()

    results: List[Dict[str, Any]] = []

    # 1. Native PyTorch `torch.compile()` + FlashAttention-2
    results.append(run_training_trial(
        "PyTorch torch.compile() + FA2",
        base_state_cpu, train_data, val_data,
        dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
        steps=steps, use_full_compile=True, compile_glue=False,
    ))

    # 2. Pure-Bean v2 (GEMM P01 1.66x cos=0.9998 + Global SDPA 4x) + `@torch.compile` glue
    results.append(run_training_trial(
        "Pure-Bean v2 (GEMM P01 + SDPA 4x) + compile glue",
        base_state_cpu, train_data, val_data,
        dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
        steps=steps, use_full_compile=False, compile_glue=True,
        gemm_compiled=cg_p01, sdpa_compiled=cs_4x,
    ))

    # 3. Pure-Bean v2 (GEMM P01 1.66x cos=0.9998 + Global SDPA 8x) + `@torch.compile` glue
    results.append(run_training_trial(
        "Pure-Bean v2 (GEMM P01 + SDPA 8x) + compile glue",
        base_state_cpu, train_data, val_data,
        dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
        steps=steps, use_full_compile=False, compile_glue=True,
        gemm_compiled=cg_p01, sdpa_compiled=cs_8x,
    ))

    # 4. Pure-Bean v2 (GEMM P02 1.89x unbiased E50R + Global SDPA 4x) + `@torch.compile` glue
    results.append(run_training_trial(
        "Pure-Bean v2 (GEMM P02 + SDPA 4x) + compile glue",
        base_state_cpu, train_data, val_data,
        dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
        steps=steps, use_full_compile=False, compile_glue=True,
        gemm_compiled=cg_p02, sdpa_compiled=cs_4x,
    ))

    base_ms = results[0]["ms_per_step"]
    print(f"\n=== SUMMARY: {suite_name} ({n_params/1e6:.1f}M params, T={seq_len}) ===")
    print(f"{'Configuration':52s} | {'ms/step':>8s} | {'vs Comp+FA2':>11s} | {'tok/s':>8s} | {'ValLoss':>8s} | {'Drop':>7s} | {'VRAM':>6s}")
    print("-" * 118)
    for r in results:
        spd = base_ms / max(r["ms_per_step"], 1e-6)
        print(
            f"{r['label']:52s} | {r['ms_per_step']:8.2f} | {spd:10.2f}x | "
            f"{r['tok_per_s']:8.0f} | {r['final_val_loss']:8.4f} | {r['val_drop']:+7.4f} | {r['peak_vram_gb']:5.2f}G"
        )

    return {
        "suite": suite_name,
        "n_params": n_params,
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "mlp_dim": mlp_dim,
        "seq_len": seq_len,
        "steps": steps,
        "results": results,
    }


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== LARGE LLAMA PURE-BEAN + @torch.compile GLUE BENCHMARK on {gname} ===\n", flush=True)

    # Load newly evolved v2 Bitter-Lesson Pareto capsules directly from the saved fronts!
    gemm_pf = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89.json").read_text())["pareto_front"]
    sdpa_pf = json.loads((PORTFOLIOS_DIR / "global_sdpa_fb_sm_89.json").read_text())["pareto_front"]

    g_p01 = max([p for p in gemm_pf if p["cosine"] >= 0.99], key=lambda p: p["speedup_fb"])
    g_p02 = max(gemm_pf, key=lambda p: p["speedup_fb"])
    s_4x = max([p for p in sdpa_pf if p["rel_rmse"] <= 0.45 and p["cosine"] >= 0.90], key=lambda p: p["speedup_fb"])
    s_8x = max(sdpa_pf, key=lambda p: p["speedup_fb"])

    print("Selected newly evolved v2 Bitter-Lesson 100% pure-Bean .cbean capsules:")
    print(f"  GEMM P01 (hi-acc) : {g_p01['desc']} (fb={g_p01['speedup_fb']:.2f}x, cos={g_p01['cosine']:.4f}, 3L-dL={g_p01['delta_loss']:+.3f})")
    print(f"  GEMM P02 (fastest): {g_p02['desc']} (fb={g_p02['speedup_fb']:.2f}x, cos={g_p02['cosine']:.4f}, 3L-dL={g_p02['delta_loss']:+.3f})")
    print(f"  SDPA 4x           : {s_4x['desc']} (fb={s_4x['speedup_fb']:.2f}x, cos={s_4x['cosine']:.4f}, 3L-dL={s_4x['delta_loss']:+.3f})")
    print(f"  SDPA 8x           : {s_8x['desc']} (fb={s_8x['speedup_fb']:.2f}x, cos={s_8x['cosine']:.4f}, 3L-dL={s_8x['delta_loss']:+.3f})\n", flush=True)

    cg_p01 = compile_bf16_gemm_fb(parse_cbean_text(g_p01["cbean_text"]))
    cg_p02 = compile_bf16_gemm_fb(parse_cbean_text(g_p02["cbean_text"]))
    cs_4x = compile_global_sdpa_fb(parse_cbean_text(s_4x["cbean_text"]))
    cs_8x = compile_global_sdpa_fb(parse_cbean_text(s_8x["cbean_text"]))

    suites = []
    # Suite A: Llama-826M (exact Llama-7B width, 4 layers, T=4096)
    suites.append(run_suite(
        "Llama-826M (7B-width, T=4096)",
        dev=dev, dim=4096, n_layers=4, n_heads=32, mlp_dim=11008, seq_len=4096, steps=50,
        cg_p01=cg_p01, cg_p02=cg_p02, cs_4x=cs_4x, cs_8x=cs_8x,
    ))

    # Suite B: Llama-624M Long-Context (exact Llama-7B width, 3 layers, T=8192)
    suites.append(run_suite(
        "Llama-624M (7B-width, T=8192)",
        dev=dev, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, seq_len=8192, steps=40,
        cg_p01=cg_p01, cg_p02=cg_p02, cs_4x=cs_4x, cs_8x=cs_8x,
    ))

    out_p = PORTFOLIOS_DIR / "llama_large_pure_bean_v2_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "suites": suites}, indent=2))
    print(f"\nSaved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
