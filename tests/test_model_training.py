"""End-to-end Mini-Llama Transformer training test & benchmark with `cubeans.compile(model)`.

Run tests:
    pytest -v tests/test_model_training.py

Run live GPU training & inference benchmark:
    python3 tests/test_model_training.py --bench
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import cubeans


CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")


# ============================================================================
# Standard PyTorch Mini-Llama Language Model (HuggingFace-style naming)
# ============================================================================

class LlamaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(x.dtype)


class LlamaMLP(nn.Module):
    def __init__(self, dim: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    def __init__(self, dim: int, intermediate_size: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        assert dim % num_heads == 0 and num_heads % num_kv_heads == 0
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.gqa_groups = num_heads // num_kv_heads

        self.input_layernorm = LlamaRMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.post_attention_layernorm = LlamaRMSNorm(dim)
        self.mlp = LlamaMLP(dim, intermediate_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Rotary position embedding
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
        k = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)

        if self.gqa_groups > 1:
            k_exp = k.repeat_interleave(self.gqa_groups, dim=1)
            v_exp = v.repeat_interleave(self.gqa_groups, dim=1)
        else:
            k_exp, v_exp = k, v

        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MiniLlamaLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 2048,
        dim: int = 256,
        intermediate_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.head_dim = dim // num_heads
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            LlamaDecoderLayer(dim, intermediate_size, num_heads, num_kv_heads)
            for _ in range(num_layers)
        ])
        self.norm = LlamaRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, self.head_dim // 2), persistent=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        x = self.embed_tokens(input_ids)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        use_cubeans_flce: bool = False,
        use_cubeans_ce: bool = False,
    ):
        h = self.forward_hidden(input_ids)
        if labels is None:
            return self.lm_head(h)
        if use_cubeans_flce:
            return cubeans.ops.fused_linear_cross_entropy(h, self.lm_head.weight, labels)
        logits = self.lm_head(h)
        if use_cubeans_ce:
            return cubeans.ops.cross_entropy(logits.view(-1, self.vocab_size), labels.view(-1))
        return F.cross_entropy(logits.view(-1, self.vocab_size), labels.view(-1))


def _make_learnable_lm_batch(batch_size: int, seq_len: int, vocab_size: int, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic structured token sequences (shifted modular arithmetic patterns) so LM loss drops sharply."""
    g = torch.Generator(device=device).manual_seed(2026)
    base = torch.randint(0, vocab_size // 4, (batch_size, 1), generator=g, device=device)
    stride = torch.randint(1, 7, (batch_size, 1), generator=g, device=device)
    pos = torch.arange(seq_len + 1, device=device).unsqueeze(0)
    seq = (base + pos * stride) % vocab_size
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


# ============================================================================
# Pytest Suite: Real Multi-Step Training Convergence & Parity
# ============================================================================

def test_mini_llama_wrapped_training_convergence_and_parity():
    """Wrap a Mini-Llama LM with `cubeans.compile`, train 20 AdamW steps, verify convergence + parity."""
    torch.manual_seed(123)
    base_model = MiniLlamaLM(
        vocab_size=512, dim=256, intermediate_size=640, num_layers=2, num_heads=4, num_kv_heads=2
    ).cuda().bfloat16()

    ref_model = copy.deepcopy(base_model)
    raw_cb_model = copy.deepcopy(base_model)

    # Wrap with CuBeans (patches all RMSNorm + SwiGLU MLP + lowers SDPA via cubeans.backend)
    cb_model = cubeans.compile(raw_cb_model, mode="default", dtype="bf16", use_torch_compile=True)

    # Confirm modules were genuinely patched to CuBeans drop-in layers
    rms_count = sum(1 for m in raw_cb_model.modules() if isinstance(m, cubeans.nn.RMSNorm))
    mlp_count = sum(1 for m in raw_cb_model.modules() if isinstance(m, cubeans.nn.SwiGLUMLP))
    assert rms_count == 5, f"Expected 5 patched RMSNorm modules, got {rms_count}"
    assert mlp_count == 2, f"Expected 2 patched SwiGLUMLP modules, got {mlp_count}"

    opt_ref = torch.optim.AdamW(ref_model.parameters(), lr=3e-3, weight_decay=0.01)
    opt_cb = torch.optim.AdamW(raw_cb_model.parameters(), lr=3e-3, weight_decay=0.01)

    input_ids, labels = _make_learnable_lm_batch(batch_size=8, seq_len=128, vocab_size=512)

    ref_losses: List[float] = []
    cb_losses: List[float] = []

    for step in range(20):
        opt_ref.zero_grad(set_to_none=True)
        loss_ref = ref_model(input_ids, labels)
        loss_ref.backward()
        opt_ref.step()

        opt_cb.zero_grad(set_to_none=True)
        loss_cb = cb_model(input_ids, labels)
        loss_cb.backward()
        opt_cb.step()

        lr_v = float(loss_ref.item())
        lc_v = float(loss_cb.item())
        assert torch.isfinite(loss_cb).item(), f"Non-finite loss at step {step}: {lc_v}"
        ref_losses.append(lr_v)
        cb_losses.append(lc_v)

    # Strong convergence: loss drops by > 75% over 20 steps
    assert cb_losses[-1] < cb_losses[0] * 0.25, f"Model failed to converge: {cb_losses[0]:.3f} -> {cb_losses[-1]:.3f}"
    # Close trajectory parity with PyTorch eager baseline across training
    max_step_diff = max(abs(a - b) for a, b in zip(cb_losses, ref_losses))
    assert max_step_diff < 0.15, f"Training trajectory diverged from PyTorch eager: max_diff={max_step_diff:.4f}"
    assert abs(cb_losses[-1] - ref_losses[-1]) < 0.08


def test_mini_llama_training_with_fused_linear_cross_entropy():
    """Verify training convergence & parity when combining `cubeans.compile` with zero-logit FLCE."""
    torch.manual_seed(99)
    base_model = MiniLlamaLM(
        vocab_size=256, dim=128, intermediate_size=384, num_layers=2, num_heads=2, num_kv_heads=2
    ).cuda().bfloat16()

    ref_model = copy.deepcopy(base_model)
    cb_model = copy.deepcopy(base_model)
    cubeans.apply_to_model(cb_model)

    opt_ref = torch.optim.AdamW(ref_model.parameters(), lr=3e-3)
    opt_cb = torch.optim.AdamW(cb_model.parameters(), lr=3e-3)
    input_ids, labels = _make_learnable_lm_batch(batch_size=4, seq_len=64, vocab_size=256)

    for _ in range(12):
        opt_ref.zero_grad(set_to_none=True)
        loss_ref = ref_model(input_ids, labels, use_cubeans_flce=False)
        loss_ref.backward()
        opt_ref.step()

        opt_cb.zero_grad(set_to_none=True)
        loss_cb = cb_model(input_ids, labels, use_cubeans_flce=True)
        loss_cb.backward()
        opt_cb.step()

    assert float(loss_cb.item()) < 2.0
    assert abs(float(loss_cb.item()) - float(loss_ref.item())) < 0.15


def test_mini_llama_fp8_wrapped_training_convergence():
    """Wrap Mini-Llama with `cubeans.compile(model, precision='fp8')`, train 20 steps, verify convergence."""
    torch.manual_seed(77)
    base_model = MiniLlamaLM(
        vocab_size=512, dim=256, intermediate_size=640, num_layers=2, num_heads=4, num_kv_heads=2
    ).cuda().bfloat16()

    ref_model = copy.deepcopy(base_model)
    fp8_raw = copy.deepcopy(base_model)
    fp8_model = cubeans.compile(fp8_raw, mode="default", dtype="bf16", precision="fp8", use_torch_compile=True)

    fp8_linears = sum(
        1 for m in fp8_raw.modules()
        if isinstance(m, (cubeans.nn.FP8Linear, cubeans.nn.AdaptiveLinear))
    )
    assert fp8_linears == 14, f"Expected 14 FP8/Adaptive linear layers (7/block * 2), got {fp8_linears}"
    assert isinstance(fp8_raw.lm_head, nn.Linear)  # lm_head preserved in BF16 for exact logits!

    opt_ref = torch.optim.AdamW(ref_model.parameters(), lr=3e-3, weight_decay=0.01)
    opt_fp8 = torch.optim.AdamW(fp8_raw.parameters(), lr=3e-3, weight_decay=0.01)
    input_ids, labels = _make_learnable_lm_batch(batch_size=8, seq_len=128, vocab_size=512)

    init_loss, final_loss = 0.0, 0.0
    for step in range(20):
        opt_ref.zero_grad(set_to_none=True)
        l_ref = ref_model(input_ids, labels)
        l_ref.backward()
        opt_ref.step()

        opt_fp8.zero_grad(set_to_none=True)
        l_fp8 = fp8_model(input_ids, labels)
        l_fp8.backward()
        opt_fp8.step()

        assert torch.isfinite(l_fp8).item()
        if step == 0:
            init_loss = float(l_fp8.item())
        final_loss = float(l_fp8.item())

    assert final_loss < init_loss * 0.25, f"FP8 training failed to converge: {init_loss:.3f} -> {final_loss:.3f}"
    assert abs(final_loss - float(l_ref.item())) < 0.25


def test_mini_llama_min_memory_auto_flce_training_and_vram_drop():
    """`cubeans.compile(model, mode='min-memory')` auto-fuses `lm_head + F.cross_entropy -> FLCE` with zero model edits!"""
    torch._dynamo.reset()
    torch.manual_seed(314)
    base_model = MiniLlamaLM(
        vocab_size=16384, dim=256, intermediate_size=640, num_layers=2, num_heads=4, num_kv_heads=2
    ).cuda().bfloat16()

    ref_model = copy.deepcopy(base_model)
    mm_raw = copy.deepcopy(base_model)
    # Zero model changes: standard `F.cross_entropy(self.lm_head(h).view(-1, V), labels.view(-1))` auto-fuses to FLCE!
    mm_model = cubeans.compile(mm_raw, mode="min-memory", dtype="bf16")

    opt_ref = torch.optim.AdamW(ref_model.parameters(), lr=3e-3, weight_decay=0.01)
    opt_mm = torch.optim.AdamW(mm_raw.parameters(), lr=3e-3, weight_decay=0.01)
    input_ids, labels = _make_learnable_lm_batch(batch_size=8, seq_len=128, vocab_size=16384)

    # Warmup & measure peak VRAM delta of 1 fwd+bwd step
    def _measure_peak_mb(m, opt):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_m = torch.cuda.memory_allocated()
        loss = m(input_ids, labels)
        loss.backward()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base_m) / (1024.0 * 1024.0)
        opt.step()
        return peak, float(loss.item())

    # Warmup
    _measure_peak_mb(ref_model, opt_ref)
    _measure_peak_mb(mm_model, opt_mm)

    ref_peak_mb, _ = _measure_peak_mb(ref_model, opt_ref)
    mm_peak_mb, init_loss = _measure_peak_mb(mm_model, opt_mm)
    # Verify real peak VRAM reduction from automatic zero-logit FLCE fusion
    assert mm_peak_mb < ref_peak_mb * 0.75, f"Expected >25% VRAM drop in min-memory mode: eager={ref_peak_mb:.1f}MB vs min-mem={mm_peak_mb:.1f}MB"

    # Train 12 more steps and verify strong convergence + parity
    final_ref = final_mm = 0.0
    for _ in range(12):
        _, final_ref = _measure_peak_mb(ref_model, opt_ref)
        _, final_mm = _measure_peak_mb(mm_model, opt_mm)
    assert final_mm < init_loss * 0.5, f"min-memory model failed to converge: {init_loss:.3f} -> {final_mm:.3f}"
    assert abs(final_mm - final_ref) < 0.25
    cubeans.set_config(memory_mode="default")


# ============================================================================
# Standalone End-to-End Model Training & Inference Benchmark
# ============================================================================

def _bench_fn(fn: Callable[[], Any], *, warmup: int = 8, iters: int = 31) -> Tuple[float, float, float]:
    """Return (median_ms, iqr_ms, peak_vram_mb)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0))

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ts: List[float] = []
    for _ in range(iters):
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        ts.append(ev0.elapsed_time(ev1))
    ts.sort()
    q1, q3 = ts[len(ts) // 4], ts[(3 * len(ts)) // 4]
    return statistics.median(ts), q3 - q1, peak_mb


def run_benchmark(
    *,
    batch_size: int = 4,
    seq_len: int = 512,
    vocab_size: int = 32768,
    dim: int = 1024,
    intermediate_size: int = 2816,
    num_layers: int = 4,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    iters: int = 25,
) -> None:
    hw = cubeans.hardware_info()
    tokens_per_step = batch_size * seq_len
    print(
        f"\nMini-Llama Benchmark | {hw.device_name} ({hw.arch}) | BF16 | "
        f"L={num_layers}, D={dim}, H={num_heads}, H_kv={num_kv_heads}, V={vocab_size}, B={batch_size}, T={seq_len} ({tokens_per_step} tok/step)"
    )
    print("=" * 108)

    torch.manual_seed(42)
    base = MiniLlamaLM(
        vocab_size=vocab_size,
        dim=dim,
        intermediate_size=intermediate_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_seq_len=max(seq_len, 1024),
    ).cuda().bfloat16()
    n_params = sum(p.numel() for p in base.parameters()) / 1e6
    print(f"Parameters: {n_params:.2f}M")

    input_ids, labels = _make_learnable_lm_batch(batch_size, seq_len, vocab_size)

    # 1. PyTorch Eager
    m_eager = copy.deepcopy(base)
    opt_eager = torch.optim.AdamW(m_eager.parameters(), lr=1e-4)

    # 2. CuBeans eager FX (zero Inductor warmup: RMSNorm + SwiGLU + native-GQA FlashAttn + CE)
    m_cb_eager_raw = copy.deepcopy(base)
    m_cb_eager = cubeans.compile(m_cb_eager_raw, mode="default", dtype="bf16", use_torch_compile=True, inductor=False)
    opt_cb_eager = torch.optim.AdamW(m_cb_eager_raw.parameters(), lr=1e-4)

    # 3. Double-compiled: CuBeans + Inductor (cubeans.backend rewrites to torch.ops.cubeans.* -> compile_fx!)
    m_cb_ind_raw = copy.deepcopy(base)
    m_cb_ind = cubeans.compile(m_cb_ind_raw, mode="default", dtype="bf16", use_torch_compile=True, inductor=True)
    opt_cb_ind = torch.optim.AdamW(m_cb_ind_raw.parameters(), lr=1e-4)

    # 4. CuBeans FLCE (zero [BT, V] logit materialisation, forward eval memory showcase)
    m_cb_flce = copy.deepcopy(base)
    cubeans.apply_to_model(m_cb_flce)

    # 5. Pure torch.compile (Inductor)
    m_ind_raw = copy.deepcopy(base)
    m_ind = torch.compile(m_ind_raw)
    opt_ind = torch.optim.AdamW(m_ind_raw.parameters(), lr=1e-4)

    def _make_train_step(model, opt):
        def _step():
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids, labels)
            loss.backward()
            opt.step()
            return loss
        return _step

    def _make_fwd_step(model, *, use_flce: bool = False):
        def _step():
            with torch.no_grad():
                return model(input_ids, labels, use_cubeans_flce=True) if use_flce else model(input_ids, labels)
        return _step

    for phase, runners in [
        ("Forward Only (Inference / Eval Loss)", [
            ("PyTorch Eager", _make_fwd_step(m_eager)),
            ("cubeans (eager FX, 0 warmup)", _make_fwd_step(m_cb_eager)),
            ("cubeans + Inductor (double)", _make_fwd_step(m_cb_ind)),
            ("cubeans + FLCE (zero logits)", _make_fwd_step(m_cb_flce, use_flce=True)),
            ("torch.compile (Inductor)", _make_fwd_step(m_ind)),
        ]),
        ("Full Training Step (Fwd + Bwd + AdamW)", [
            ("PyTorch Eager", _make_train_step(m_eager, opt_eager)),
            ("cubeans (eager FX, 0 warmup)", _make_train_step(m_cb_eager, opt_cb_eager)),
            ("cubeans + Inductor (double)", _make_train_step(m_cb_ind, opt_cb_ind)),
            ("torch.compile (Inductor)", _make_train_step(m_ind, opt_ind)),
        ]),
    ]:
        print(f"\n[{phase}]")
        print(f"{'Configuration':32s} | {'Median ms':>10s} | {'IQR ms':>8s} | {'Tokens/s':>10s} | {'Peak Delta MB':>13s} | {'vs Eager':>9s}")
        print("-" * 108)
        eager_ms = None
        for label, fn in runners:
            med, iqr, mem = _bench_fn(fn, warmup=6, iters=iters)
            if eager_ms is None:
                eager_ms = med
            tps = tokens_per_step / (med / 1000.0)
            print(f"{label:32s} | {med:10.3f} | {iqr:8.3f} | {tps:10.0f} | {mem:13.1f} | {eager_ms/med:8.3f}x")


def run_grand_benchmark() -> None:
    """Interleaved A/B/B/A 4-lever head-to-head benchmark vs `torch.compile` on host GPU."""
    torch._dynamo.config.cache_size_limit = 64
    hw = cubeans.hardware_info()

    def _interleaved(runners: Dict[str, Callable[[], Any]], warmup: int = 6, iters: int = 21):
        names = list(runners.keys())
        peaks: Dict[str, float] = {}
        for nm in names:
            for _ in range(warmup):
                runners[nm]()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            bmem = torch.cuda.memory_allocated()
            runners[nm]()
            torch.cuda.synchronize()
            peaks[nm] = max(0.0, (torch.cuda.max_memory_allocated() - bmem) / (1024 * 1024))
        ts: Dict[str, List[float]] = {nm: [] for nm in names}
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for it in range(iters):
            order = names if (it % 2 == 0) else list(reversed(names))
            for nm in order:
                e0.record(); runners[nm](); e1.record(); torch.cuda.synchronize()
                ts[nm].append(e0.elapsed_time(e1))
        return {nm: (statistics.median(ts[nm]), peaks[nm]) for nm in names}

    print(f"\n================ GRAND 4-LEVER BENCHMARK | {hw.device_name} ({hw.arch}) ================")

    # 1. Full Training: MiniLlama (D=1024, H=8, H_kv=2 [D_head=128], L=6, B=2, T=2048, V=32768)
    # Comparing Eager vs torch.compile (BF16) vs cubeans+Inductor (BF16) vs cubeans+Inductor (FP8!)
    torch._dynamo.reset()
    torch.manual_seed(42)
    B, T, V, D, H, Hkv, L = 2, 2048, 32768, 1024, 8, 2, 6
    base = MiniLlamaLM(vocab_size=V, dim=D, intermediate_size=2816, num_layers=L, num_heads=H, num_kv_heads=Hkv, max_seq_len=T).cuda().bfloat16()
    x, y = _make_learnable_lm_batch(B, T, V)

    m_eag = copy.deepcopy(base); o_eag = torch.optim.AdamW(m_eag.parameters(), lr=1e-4, fused=True)
    m_ind_r = copy.deepcopy(base); m_ind = torch.compile(m_ind_r); o_ind = torch.optim.AdamW(m_ind_r.parameters(), lr=1e-4, fused=True)
    m_cb_bf16_r = copy.deepcopy(base); m_cb_bf16 = cubeans.compile(m_cb_bf16_r, dtype="bf16", use_torch_compile=True); o_cb_bf16 = torch.optim.AdamW(m_cb_bf16_r.parameters(), lr=1e-4, fused=True)
    m_cb_full_r = copy.deepcopy(base); m_cb_full = cubeans.compile(m_cb_full_r, dtype="bf16", use_torch_compile=True); o_cb_full = cubeans.optim.AdamW(m_cb_full_r.parameters(), lr=1e-4)
    m_cb_mm_r = copy.deepcopy(base); m_cb_mm = cubeans.compile(m_cb_mm_r, mode="min-memory", dtype="bf16"); o_cb_mm = cubeans.optim.AdamW(m_cb_mm_r.parameters(), lr=1e-4)
    cubeans.set_config(memory_mode="default")
    m_cb_fp8_r = copy.deepcopy(base); m_cb_fp8 = cubeans.compile(m_cb_fp8_r, dtype="bf16", precision="fp8", use_torch_compile=True); o_cb_fp8 = cubeans.optim.AdamW(m_cb_fp8_r.parameters(), lr=1e-4)

    fwd_1 = _interleaved({
        "PyTorch Eager (BF16)":               lambda: torch.no_grad()(lambda: m_eag(x, y))(),
        "torch.compile (BF16)":               lambda: torch.no_grad()(lambda: m_ind(x, y))(),
        "cubeans+Ind (BF16, pt AdamW)":       lambda: torch.no_grad()(lambda: m_cb_bf16(x, y))(),
        "cubeans+Ind (BF16, Bean AdamW)":     lambda: torch.no_grad()(lambda: m_cb_full(x, y))(),
        "cubeans (min-memory, Bean AdamW)":   lambda: torch.no_grad()(lambda: m_cb_mm(x, y))(),
        "cubeans+Ind (FP8, Bean AdamW)":      lambda: torch.no_grad()(lambda: m_cb_fp8(x, y))(),
    })
    trn_1 = _interleaved({
        "PyTorch Eager (BF16)":               lambda: (o_eag.zero_grad(set_to_none=True), m_eag(x, y).backward(), o_eag.step()),
        "torch.compile (BF16)":               lambda: (o_ind.zero_grad(set_to_none=True), m_ind(x, y).backward(), o_ind.step()),
        "cubeans+Ind (BF16, pt AdamW)":       lambda: (o_cb_bf16.zero_grad(set_to_none=True), m_cb_bf16(x, y).backward(), o_cb_bf16.step()),
        "cubeans+Ind (BF16, Bean AdamW)":     lambda: (o_cb_full.zero_grad(set_to_none=True), m_cb_full(x, y).backward(), o_cb_full.step()),
        "cubeans (min-memory, Bean AdamW)":   lambda: (o_cb_mm.zero_grad(set_to_none=True), m_cb_mm(x, y).backward(), o_cb_mm.step()),
        "cubeans+Ind (FP8, Bean AdamW)":      lambda: (o_cb_fp8.zero_grad(set_to_none=True), m_cb_fp8(x, y).backward(), o_cb_fp8.step()),
    })
    print(f"\n[1. End-to-End 6-Layer Llama LM (B={B}, T={T}, D={D}, H={H}/{Hkv}, V={V})]")
    print(f"  {'Configuration':33s} | {'Fwd ms':>8s} | {'Fwd/Ind':>8s} | {'Trn ms':>8s} | {'Trn/Eag':>8s} | {'Trn/Ind':>8s} | {'Trn MB':>8s}")
    print("  " + "-"*99)
    fi, ti, te = fwd_1["torch.compile (BF16)"][0], trn_1["torch.compile (BF16)"][0], trn_1["PyTorch Eager (BF16)"][0]
    for k in fwd_1:
        fm, _ = fwd_1[k]; tm, tmem = trn_1[k]
        print(f"  {k:33s} | {fm:8.3f} | {fi/fm:7.3f}x | {tm:8.3f} | {te/tm:7.3f}x | {ti/tm:7.3f}x | {tmem:8.1f}")

    # 2. FlexAttention Shootout (Gemma-2 Softcap=50 + Sliding Window=256 + Sinks=4, GQA 4:1, D=128, N=4096)
    del m_eag, m_ind, m_ind_r, m_cb_bf16, m_cb_bf16_r, m_cb_full, m_cb_full_r, m_cb_mm, m_cb_mm_r, m_cb_fp8, m_cb_fp8_r, base
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    try:
        from torch.nn.attention.flex_attention import flex_attention as pt_flex_attention, create_block_mask
        Bq, Hq, Hkv2, Nq, Dq = 2, 16, 4, 4096, 128
        q = torch.randn(Bq, Hq, Nq, Dq, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(Bq, Hkv2, Nq, Dq, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(Bq, Hkv2, Nq, Dq, device="cuda", dtype=torch.bfloat16)

        def _mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (kv_idx >= q_idx - 256)

        def _score_mod(score, b, h, q_idx, kv_idx):
            return 50.0 * torch.tanh(score / 50.0)

        bmask = create_block_mask(_mask_mod, B=None, H=None, Q_LEN=Nq, KV_LEN=Nq, device="cuda")
        pt_flex_compiled = torch.compile(lambda q_, k_, v_: pt_flex_attention(q_, k_, v_, score_mod=_score_mod, block_mask=bmask, enable_gqa=True))

        # Verify exact parity
        o_pt_ref = pt_flex_compiled(q, k, v)
        o_cb_ref = cubeans.ops.flex_attention(q, k, v, causal=True, window=256, softcap=50.0)
        max_flex_diff = (o_cb_ref.float() - o_pt_ref.float()).abs().max().item()

        flex_res = _interleaved({
            "torch.compile flex_attention": lambda: pt_flex_compiled(q, k, v),
            "cubeans.ops.flex_attention":   lambda: cubeans.ops.flex_attention(q, k, v, causal=True, window=256, softcap=50.0),
        })
        pt_ms, cb_ms = flex_res["torch.compile flex_attention"][0], flex_res["cubeans.ops.flex_attention"][0]
        print(f"\n[2. Gemma-2 FlexAttention: Softcap=50 + Window=256 (GQA 4:1, B={Bq}, H={Hq}/{Hkv2}, N={Nq}, D={Dq}, diff={max_flex_diff:.4f})]")
        print(f"  torch.compile flex_attention : {pt_ms:.3f} ms")
        print(f"  cubeans.ops.flex_attention   : {cb_ms:.3f} ms -> {pt_ms/cb_ms:.3f}x vs torch.compile!")
    except Exception as exc:
        print(f"\n[2. FlexAttention benchmark skipped: {exc}]")

    # 3. Llama-3 V=128,256 Large-Vocab LM Head + Loss (Chunked FLCE vs torch.compile)
    torch._dynamo.reset()
    BT, D3, V3 = 4096, 1024, 128256
    h_in = torch.randn(BT, D3, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_lm = torch.randn(V3, D3, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, V3, (BT,), device="cuda", dtype=torch.long)
    ind_lm = torch.compile(lambda h_, w_, t_: F.cross_entropy(F.linear(h_, w_), t_))

    def _lm_step(fn):
        def _f():
            h_in.grad = None; w_lm.grad = None
            loss = fn(h_in, w_lm, tgt)
            loss.backward()
            return loss
        return _f

    flce_res = _interleaved({
        "PyTorch Eager (Linear+CE)": _lm_step(lambda h_, w_, t_: F.cross_entropy(F.linear(h_, w_), t_)),
        "torch.compile (Linear+CE)": _lm_step(ind_lm),
        "cubeans Chunked FLCE":      _lm_step(lambda h_, w_, t_: cubeans.ops.fused_linear_cross_entropy(h_, w_, t_, chunk_size=1024)),
    }, warmup=5, iters=15)
    print(f"\n[3. Llama-3 V=128,256 LM Head + CrossEntropy (BT={BT}, D={D3}, V={V3}, Fwd+Bwd)]")
    print(f"  {'Configuration':28s} | {'Median ms':>10s} | {'Peak VRAM MB':>12s} | {'vs Inductor':>11s}")
    print("  " + "-"*72)
    ind_ms = flce_res["torch.compile (Linear+CE)"][0]
    for k, (ms_v, mem_v) in flce_res.items():
        print(f"  {k:28s} | {ms_v:10.3f} | {mem_v:12.1f} | {ind_ms/ms_v:10.3f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-all", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--iters", type=int, default=25)
    args = ap.parse_args()
    if args.bench_all:
        run_grand_benchmark()
    elif args.bench:
        run_benchmark(
            batch_size=args.batch,
            seq_len=args.seq,
            vocab_size=args.vocab,
            dim=args.dim,
            num_layers=args.layers,
            iters=args.iters,
        )
    else:
        raise SystemExit(pytest.main(["-v", __file__]))
