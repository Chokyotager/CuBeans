#!/usr/bin/env python3
"""End-to-End Large Llama Training Benchmark:
Pure-Bean BF16 GEMM (`bf16_gemm_fb`) + Exact FlashAttention-2 (`F.scaled_dot_product_attention`)
glued together with FULL-GRAPH `torch.compile(model, fullgraph=True)` via `torch.library.custom_op`!

Zero graph breaks: PyTorch Inductor compiles and fuses the ENTIRE Transformer (RMSNorm, RoPE,
FA2, residuals, SwiGLU, lm_head, cross_entropy) around our 100% Pure-Bean `.cbean` GEMM op.

Tests both:
  A) Llama-826M (`dim=4096, layers=4, heads=32, mlp=11008, T=4096`, 50 steps)
  B) Llama-624M (`dim=4096, layers=3, heads=32, mlp=11008, T=8192`, 40 steps)
"""

from __future__ import annotations

import gc
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.bf16_gemm_fb import CompiledBF16GemmFB, compile_bf16_gemm_fb
from cubeans.runtime.jit import ensure_bean_on_path

ensure_bean_on_path()
from bean_cbean import parse_cbean_text
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR


# ============================================================================
# 1. Zero-Graph-Break `torch.library.custom_op` Registration for Pure-Bean GEMM
# ============================================================================

_GEMM_REGISTRY: Dict[int, CompiledBF16GemmFB] = {}


def register_cbean_gemm(comp: CompiledBF16GemmFB) -> int:
    gid = len(_GEMM_REGISTRY) + 1
    _GEMM_REGISTRY[gid] = comp
    return gid


@torch.library.custom_op("cubeans::gemm_fb_fwd", mutates_args=())
def _cbean_gemm_fb_fwd(x2: torch.Tensor, w: torch.Tensor, gemm_id: int) -> torch.Tensor:
    comp = _GEMM_REGISTRY[gemm_id]
    return comp.forward(x2.contiguous(), w.contiguous()).clone()


@_cbean_gemm_fb_fwd.register_fake
def _cbean_gemm_fb_fwd_fake(x2: torch.Tensor, w: torch.Tensor, gemm_id: int) -> torch.Tensor:
    return torch.empty((x2.shape[0], w.shape[0]), device=x2.device, dtype=torch.bfloat16)


@torch.library.custom_op("cubeans::gemm_fb_bwd", mutates_args=())
def _cbean_gemm_fb_bwd(
    grad_out: torch.Tensor, x2: torch.Tensor, w: torch.Tensor, gemm_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    comp = _GEMM_REGISTRY[gemm_id]
    dx, dw = comp.backward(grad_out.contiguous(), x2.contiguous(), w.contiguous())
    return dx.clone(), dw.clone()


@_cbean_gemm_fb_bwd.register_fake
def _cbean_gemm_fb_bwd_fake(
    grad_out: torch.Tensor, x2: torch.Tensor, w: torch.Tensor, gemm_id: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x2, dtype=torch.bfloat16),
        torch.empty_like(w, dtype=torch.bfloat16),
    )


def _setup_ctx(ctx, inputs, output):
    x2, w, gemm_id = inputs
    ctx.save_for_backward(x2, w)
    ctx.gemm_id = gemm_id


def _backward(ctx, grad_out):
    x2, w = ctx.saved_tensors
    dx, dw = torch.ops.cubeans.gemm_fb_bwd(grad_out, x2, w, ctx.gemm_id)
    return dx, dw, None


_cbean_gemm_fb_fwd.register_autograd(_backward, setup_context=_setup_ctx)


class CompiledCBeanLinear(nn.Module):
    """Drop-in `nn.Linear` backed by `torch.ops.cubeans.gemm_fb_fwd` (100% `fullgraph=True` compatible!)."""

    def __init__(self, in_f: int, out_f: int, gemm_id: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_f, in_f), dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.gemm_id = int(gemm_id)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        y2 = torch.ops.cubeans.gemm_fb_fwd(x2, self.weight, self.gemm_id)
        return y2.reshape(*orig_shape[:-1], self.weight.shape[0])


# ============================================================================
# 2. Clean Llama-Style Model (FA2 + either cuBLAS `nn.Linear` or `CompiledCBeanLinear`)
# ============================================================================

def _precompute_rope(seq_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)
    sin = freqs.sin().to(torch.bfloat16).view(1, 1, seq_len, head_dim // 2)
    return cos, sin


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


class LlamaBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, gemm_id: Optional[int] = None):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        def _mk_lin(in_f: int, out_f: int) -> nn.Module:
            if gemm_id is not None:
                return CompiledCBeanLinear(in_f, out_f, gemm_id)
            lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            return lin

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
        dim: int = 4096,
        n_layers: int = 4,
        n_heads: int = 32,
        mlp_dim: int = 11008,
        seq_len: int = 4096,
        gemm_id: Optional[int] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([
            LlamaBlock(dim, n_heads, mlp_dim, gemm_id=gemm_id)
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
        logits = self.lm_head(self.norm_f(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), targets.reshape(-1))


# ============================================================================
# 3. Dataset & Training Runner (Exact-Step AND Wall-Clock-Matched Comparison!)
# ============================================================================

def make_long_context_lm_data(
    *,
    vocab_size: int = 2048,
    seq_len: int = 4096,
    n_train: int = 80,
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


def run_trial(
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
    steps: int,
    warmup_steps: int = 6,
    lr: float = 2e-4,
    gemm_id: Optional[int] = None,
) -> Dict[str, Any]:
    if gemm_id is not None:
        _GEMM_REGISTRY[gemm_id]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModel(
        vocab_size=2048, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
        gemm_id=gemm_id,
    ).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)

    cos, sin = _precompute_rope(seq_len, dim // n_heads, dev)
    init_val = eval_val_loss(model, val_data, cos, sin)

    # FULL-GRAPH torch.compile(model, fullgraph=True) for BOTH PyTorch AND Pure-Bean GEMM + FA2!
    train_fn = torch.compile(model, fullgraph=True)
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
        "final_grad_norm": round(grad_norms[-1], 3),
        "stable": finite_ok,
    }
    print(
        f"==> {label}: val {init_val:.4f} -> {final_val:.4f} (drop={init_val-final_val:+.4f}) | "
        f"{ms_per_step:.2f} ms/step ({tok_per_s:,.0f} tok/s) | peak={peak_gb:.2f} GB | stable={finite_ok}\n",
        flush=True,
    )
    del model, train_fn, opt
    if gemm_id is not None:
        _GEMM_REGISTRY[gemm_id]._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _patch_scale_floor_1e12(cap):
    """Replace the old 1e-6 quantization scale floor in const_pool of pack stages with 1e-12 (keeps evolved @cuda schedules intact!)."""
    from dataclasses import replace
    def _patch_dag(dag):
        if dag is None:
            return None
        new_st = []
        for st in dag.stages:
            if st.kind == "gbean_v2" and st.gbean_v2 is not None and ("_pk" in st.stage_id):
                gf = st.gbean_v2
                new_cp = tuple(1e-12 if (isinstance(v, float) and 5e-7 <= v <= 2e-6) else v for v in gf.const_pool)
                gf2 = replace(gf, const_pool=new_cp)
                new_st.append(replace(st, gbean_v2=gf2))
            else:
                new_st.append(st)
        return replace(dag, stages=tuple(new_st))
    return replace(cap, fwd_dag=_patch_dag(cap.fwd_dag), bwd_dag=_patch_dag(cap.bwd_dag))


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
    gid_f01: int,
    gid_p01: int,
) -> Dict[str, Any]:
    print(
        f"\n{'='*96}\n"
        f"SUITE: {suite_name} (dim={dim}, layers={n_layers}, heads={n_heads}, mlp={mlp_dim}, T={seq_len}, {steps} steps)\n"
        f"{'='*96}",
        flush=True,
    )
    train_data, val_data = make_long_context_lm_data(seq_len=seq_len, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModel(
        vocab_size=2048, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len,
    )
    n_params = sum(p.numel() for p in ref_m.parameters())
    print(f"Model params: {n_params/1e6:.1f}M | ALL configs use torch.compile(model, fullgraph=True) + exact FA2 + 1e-12 scale floor!\n", flush=True)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m
    gc.collect()
    torch.cuda.empty_cache()

    results = [
        run_trial("PyTorch torch.compile(fullgraph) + FA2", base_state_cpu, train_data, val_data, dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len, steps=steps, gemm_id=None),
        run_trial("Pure-Bean GEMM F01 (full-K i8, 1e-12) + FA2 + fullgraph", base_state_cpu, train_data, val_data, dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len, steps=steps, gemm_id=gid_f01),
        run_trial("Pure-Bean GEMM P01 (v2 E50T, 1e-12) + FA2 + fullgraph", base_state_cpu, train_data, val_data, dev=dev, dim=dim, n_layers=n_layers, n_heads=n_heads, mlp_dim=mlp_dim, seq_len=seq_len, steps=steps, gemm_id=gid_p01),
    ]

    base_ms = results[0]["ms_per_step"]
    print(f"\n=== SUMMARY: {suite_name} ({n_params/1e6:.1f}M params, T={seq_len}) ===")
    print(f"{'Configuration':56s} | {'ms/step':>8s} | {'vs Comp+FA2':>11s} | {'tok/s':>8s} | {'ValLoss':>8s} | {'Drop':>7s} | {'VRAM':>6s}")
    print("-" * 122)
    for r in results:
        spd = base_ms / max(r["ms_per_step"], 1e-6)
        print(
            f"{r['label']:56s} | {r['ms_per_step']:8.2f} | {spd:10.2f}x | "
            f"{r['tok_per_s']:8.0f} | {r['final_val_loss']:8.4f} | {r['val_drop']:+7.4f} | {r['peak_vram_gb']:5.2f}G"
        )
    return {"suite": suite_name, "n_params": n_params, "seq_len": seq_len, "steps": steps, "results": results}


def main() -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== FULL-GRAPH torch.compile() PURE-BEAN GEMM (1e-12 FIX) + EXACT FA2 BENCHMARK on {gname} ===\n", flush=True)

    v1_recs = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89_v1_backup.json").read_text())["all_records"]
    f01_cands = [
        r for r in v1_recs
        if r.get("trainable") and r["cosine"] >= 0.999 and r.get("da_cos", 0) >= 0.99 and r.get("db_cos", 0) >= 0.99
    ]
    g_f01 = max(f01_cands, key=lambda r: r["speedup_fb"])

    v2_pf = json.loads((PORTFOLIOS_DIR / "bf16_gemm_fb_sm_89.json").read_text())["pareto_front"]
    g_p01 = max([p for p in v2_pf if p["cosine"] >= 0.99], key=lambda p: p["speedup_fb"])

    print("Selected 100% pure-Bean .cbean GEMM capsules (patched 1e-6 -> 1e-12 scale floor, evolved schedules intact):")
    print(f"  GEMM F01 (full-K) : {g_f01['desc']} (fb={g_f01['speedup_fb']:.2f}x, cos={g_f01['cosine']:.4f})")
    print(f"  GEMM P01 (v2 hi)  : {g_p01['desc']} (fb={g_p01['speedup_fb']:.2f}x, cos={g_p01['cosine']:.4f})\n", flush=True)

    gid_f01 = register_cbean_gemm(compile_bf16_gemm_fb(_patch_scale_floor_1e12(parse_cbean_text(g_f01["cbean_text"]))))
    gid_p01 = register_cbean_gemm(compile_bf16_gemm_fb(_patch_scale_floor_1e12(parse_cbean_text(g_p01["cbean_text"]))))

    suites = [
        run_suite(
            "Llama-826M (7B-width, T=4096)",
            dev=dev, dim=4096, n_layers=4, n_heads=32, mlp_dim=11008, seq_len=4096, steps=50,
            gid_f01=gid_f01, gid_p01=gid_p01,
        ),
        run_suite(
            "Llama-624M (7B-width, T=8192)",
            dev=dev, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, seq_len=8192, steps=40,
            gid_f01=gid_f01, gid_p01=gid_p01,
        ),
    ]

    out_p = PORTFOLIOS_DIR / "llama_gemm_only_fa2_fullgraph_1e12_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "suites": suites}, indent=2))
    print(f"\nSaved full results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
