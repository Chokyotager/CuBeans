"""Comprehensive end-to-end GPU verification suite for the `cubeans` Python package."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import cubeans
from cubeans.runtime.cache import DiskCache
from cubeans.runtime.dispatch import DispatchTier
from cubeans.runtime.jit import compile_kernel


CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")


@pytest.fixture(autouse=True)
def _reset_config():
    cubeans.set_config(verify_strict=False, fallback="pytorch", require_zero_spill=True)
    yield
    cubeans.set_config(verify_strict=False, fallback="pytorch", require_zero_spill=True)


# ============================================================================
# 1. Library catalog, hardware probe, persistent disk cache & strict_v1
# ============================================================================

def test_catalog_and_hardware_info():
    kernels = cubeans.list_kernels()
    assert len(kernels) >= 140
    assert "norm/rmsnorm_fwd" in kernels
    assert "attention/gqa_flash_attn_fwd" in kernels
    assert "ssm/mamba2_linear_recurrence_scan_fwd" in kernels

    hw = cubeans.hardware_info()
    assert hw.backend == "cuda"
    assert hw.arch.startswith("sm_")
    assert hw.sm_count > 0
    assert hw.has_nvcc


def test_jit_disk_cache_hit_and_zero_spill(tmp_path: Path):
    dc = DiskCache(root=tmp_path / "cache")
    k1 = compile_kernel("norm/rmsnorm_fwd", dtype="bf16", cache=dc, require_zero_spill=True)
    assert k1.spill_bytes == 0
    assert k1.so_path.exists()
    assert not k1.cache_hit

    # Clear in-memory cache to verify fast disk `.so` reload
    from cubeans.runtime import jit as jit_mod
    jit_mod._MEM_CACHE.clear()
    k2 = compile_kernel("norm/rmsnorm_fwd", dtype="bf16", cache=dc, require_zero_spill=True)
    assert k2.cache_hit
    assert k2.compile_ms < 50.0  # dlopen reload (typically < 1 ms)
    assert k2.spill_bytes == 0
    assert dc.stats()["compiled_kernels"] == 1


def test_jit_lean_strict_v1_gate(tmp_path: Path):
    dc = DiskCache(root=tmp_path / "strict_cache")
    k = compile_kernel("norm/rmsnorm_fwd", dtype="bf16", cache=dc, verify_strict=True)
    assert k.strict_v1_ok is True
    assert k.spill_bytes == 0


def test_cpu_graceful_fallback_tier4():
    x = torch.randn(8, 64, dtype=torch.float32)  # CPU tensor -> Tier 4 PyTorch eager fallback
    w = torch.randn(64, dtype=torch.float32)
    y = cubeans.ops.rmsnorm(x, w, eps=1e-6)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    assert torch.allclose(y, ref, atol=1e-5)


# ============================================================================
# 2. All registered torch.ops.cubeans.* ops (forward + backward vs FP64!)
# ============================================================================

def test_rmsnorm_fwd_bwd_and_gemma_offset():
    torch.manual_seed(1)
    for offset in (0.0, 1.0):
        x = torch.randn(16, 19, 131, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(131, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)

        y = cubeans.ops.rmsnorm(x, w, eps=1e-6, weight_offset=offset)
        dx, dw = torch.autograd.grad(y, (x, w), dy)

        xf = x.detach().double().requires_grad_(True)
        wf = w.detach().double().requires_grad_(True)
        ref_y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (wf + offset)
        ref_dx, ref_dw = torch.autograd.grad(ref_y, (xf, wf), dy.double())

        torch.testing.assert_close(y.double(), ref_y, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dx.double(), ref_dx, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(dw.double(), ref_dw, rtol=3e-2, atol=5e-2)


def test_layernorm_fwd_bwd():
    torch.manual_seed(2)
    x = torch.randn(12, 23, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(128, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(128, device="cuda", dtype=torch.float32, requires_grad=True)
    dy = torch.randn_like(x)

    y = cubeans.ops.layernorm(x, w, b, eps=1e-5)
    dx, dw, db = torch.autograd.grad(y, (x, w, b), dy)

    xf = x.detach().double().requires_grad_(True)
    wf = w.detach().double().requires_grad_(True)
    bf = b.detach().double().requires_grad_(True)
    ref_y = F.layer_norm(xf, (128,), wf, bf, 1e-5)
    ref_dx, ref_dw, ref_db = torch.autograd.grad(ref_y, (xf, wf, bf), dy.double())

    assert (y.double() - ref_y).abs().max().item() < 1e-4
    assert (dx.double() - ref_dx).abs().max().item() < 1e-4
    assert (dw.double() - ref_dw).abs().max().item() < 1e-3
    assert (db.double() - ref_db).abs().max().item() < 1e-3


def test_residual_rmsnorm_fwd_bwd():
    torch.manual_seed(3)
    x = torch.randn(16, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    res = torch.randn(16, 128, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(128, device="cuda", dtype=torch.float32, requires_grad=True)
    dy = torch.randn_like(x)
    dh_next = torch.randn_like(x)

    y, h = cubeans.ops.residual_rmsnorm(x, res, w, eps=1e-6)
    dx, dres, dw = torch.autograd.grad((y, h), (x, res, w), (dy, dh_next))

    xf = x.detach().double().requires_grad_(True)
    rf = res.detach().double().requires_grad_(True)
    wf = w.detach().double().requires_grad_(True)
    hf = xf + rf
    ref_y = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wf
    ref_dx, ref_dres, ref_dw = torch.autograd.grad((ref_y, hf), (xf, rf, wf), (dy.double(), dh_next.double()))

    assert (y.double() - ref_y).abs().max().item() < 1e-4
    assert (h.double() - hf).abs().max().item() < 1e-5
    assert (dx.double() - ref_dx).abs().max().item() < 1e-4
    assert (dres.double() - ref_dres).abs().max().item() < 1e-4
    assert (dw.double() - ref_dw).abs().max().item() < 1e-3


def test_swiglu_and_geglu_fwd_bwd():
    torch.manual_seed(4)
    for name, fn, ref_fn in [
        ("swiglu", cubeans.ops.swiglu, lambda g, u: F.silu(g) * u),
        ("geglu", cubeans.ops.geglu, lambda g, u: F.gelu(g, approximate="tanh") * u),
    ]:
        g = torch.randn(32, 257, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        u = torch.randn(32, 257, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(g)
        y = fn(g, u)
        dg, du = torch.autograd.grad(y, (g, u), dy)

        gf = g.detach().double().requires_grad_(True)
        uf = u.detach().double().requires_grad_(True)
        ref_y = ref_fn(gf, uf)
        ref_dg, ref_du = torch.autograd.grad(ref_y, (gf, uf), dy.double())

        assert (y.double() - ref_y).abs().max().item() < 3e-2, name
        assert (dg.double() - ref_dg).abs().max().item() < 5e-2, name
        assert (du.double() - ref_du).abs().max().item() < 5e-2, name


def test_rope_and_qknorm_rope_fwd_bwd():
    torch.manual_seed(5)
    q = torch.randn(2, 4, 37, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    cos = torch.randn(37, 32, device="cuda", dtype=torch.float32)
    sin = torch.randn(37, 32, device="cuda", dtype=torch.float32)
    dy = torch.randn_like(q)

    y = cubeans.ops.rope(q, cos, sin)
    (dq,) = torch.autograd.grad(y, (q,), dy)

    qf = q.detach().double().requires_grad_(True)
    q1, q2 = qf.chunk(2, dim=-1)
    ref_y = torch.cat((q1 * cos.double() - q2 * sin.double(), q2 * cos.double() + q1 * sin.double()), dim=-1)
    (ref_dq,) = torch.autograd.grad(ref_y, (qf,), dy.double())
    assert (y.double() - ref_y).abs().max().item() < 1e-4
    assert (dq.double() - ref_dq).abs().max().item() < 1e-4

    # QKNorm + RoPE
    w = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    y2 = cubeans.ops.qknorm_rope(q, w, cos, sin, eps=1e-6)
    dq2, dw2 = torch.autograd.grad(y2, (q, w), dy)

    qf2 = q.detach().double().requires_grad_(True)
    wf2 = w.detach().double().requires_grad_(True)
    qn = qf2 * torch.rsqrt(qf2.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wf2
    n1, n2 = qn.chunk(2, dim=-1)
    ref_y2 = torch.cat((n1 * cos.double() - n2 * sin.double(), n2 * cos.double() + n1 * sin.double()), dim=-1)
    ref_dq2, ref_dw2 = torch.autograd.grad(ref_y2, (qf2, wf2), dy.double())
    assert (y2.double() - ref_y2).abs().max().item() < 1e-4
    assert (dq2.double() - ref_dq2).abs().max().item() < 1e-4
    assert (dw2.double() - ref_dw2).abs().max().item() < 1e-3


def test_softmax_cross_entropy_and_flce_fwd_bwd():
    torch.manual_seed(6)
    # Softmax + LogSoftmax
    for log_mode in (False, True):
        x = torch.randn(24, 131, device="cuda", dtype=torch.float32, requires_grad=True)
        dy = torch.randn_like(x)
        y = cubeans.ops.softmax(x, log_mode=log_mode)
        (dx,) = torch.autograd.grad(y, (x,), dy)
        xf = x.detach().double().requires_grad_(True)
        ref_y = F.log_softmax(xf, dim=-1) if log_mode else F.softmax(xf, dim=-1)
        (ref_dx,) = torch.autograd.grad(ref_y, (xf,), dy.double())
        assert (y.double() - ref_y).abs().max().item() < 1e-4
        assert (dx.double() - ref_dx).abs().max().item() < 1e-4

    # CrossEntropy
    z = torch.randn(32, 257, device="cuda", dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, 257, (32,), device="cuda", dtype=torch.long)
    t[0] = -100
    loss = cubeans.ops.cross_entropy(z, t, ignore_index=-100)
    (dz,) = torch.autograd.grad(loss, (z,))
    zf = z.detach().double().requires_grad_(True)
    ref_loss = F.cross_entropy(zf, t, ignore_index=-100)
    (ref_dz,) = torch.autograd.grad(ref_loss, (zf,))
    assert abs(loss.item() - ref_loss.item()) < 1e-4
    assert (dz.double() - ref_dz).abs().max().item() < 1e-4

    # FLCE (zero [BT, V] logit materialization!)
    h = torch.randn(32, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(193, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    t2 = torch.randint(0, 193, (32,), device="cuda", dtype=torch.long)
    flce_loss = cubeans.ops.fused_linear_cross_entropy(h, w, t2)
    dh, dw = torch.autograd.grad(flce_loss, (h, w))
    hf = h.detach().double().requires_grad_(True)
    wf = w.detach().double().requires_grad_(True)
    ref_flce = F.cross_entropy(F.linear(hf, wf), t2)
    ref_dh, ref_dw = torch.autograd.grad(ref_flce, (hf, wf))
    assert abs(flce_loss.item() - ref_flce.item()) < 1e-4
    assert (dh.double() - ref_dh).abs().max().item() < 1e-4
    assert (dw.double() - ref_dw).abs().max().item() < 1e-3


def test_flash_attention_gqa_and_linear_scan():
    torch.manual_seed(7)
    for D in (64, 128):
        for causal in (False, True):
            q = torch.randn(2, 8, 192, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(2, 2, 192, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(2, 2, 192, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            out = cubeans.ops.flash_attention(q, k, v, causal=causal)
            ke = k.repeat_interleave(4, dim=1)
            ve = v.repeat_interleave(4, dim=1)
            ref = F.scaled_dot_product_attention(q.float(), ke.float(), ve.float(), is_causal=causal)
            assert (out.float() - ref).abs().max().item() < 2.5e-2
            # Backward works cleanly
            out.sum().backward()
            assert q.grad is not None and torch.isfinite(q.grad).all()

    # Mamba-2 tile_scan
    a = torch.rand(2, 4, 64, device="cuda", dtype=torch.float32) * 0.9
    x = torch.randn(2, 4, 64, device="cuda", dtype=torch.float32)
    y = cubeans.ops.linear_recurrence_scan(a, x)
    h = torch.zeros(2, 4, device="cuda", dtype=torch.float64)
    ys = []
    for t in range(64):
        h = a[:, :, t].double() * h + x[:, :, t].double()
        ys.append(h)
    ref_y = torch.stack(ys, dim=-1)
    assert (y.double() - ref_y).abs().max().item() < 1e-4


# ============================================================================
# 3. `cubeans.compile`, `torch.compile(backend=cubeans.backend)`, HF/Liger patching
# ============================================================================

class _MockLlamaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(x.dtype)


class _MockLlamaMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockLlamaBlock(nn.Module):
    def __init__(self, dim: int = 128, hidden: int = 256, heads: int = 4, kv_heads: int = 2):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.input_layernorm = _MockLlamaRMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.post_attention_layernorm = _MockLlamaRMSNorm(dim)
        self.mlp = _MockLlamaMLP(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        ke = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        ve = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        attn = F.scaled_dot_product_attention(q, ke, ve, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


def test_compile_apply_to_model_and_torch_compile_backend():
    torch.manual_seed(42)
    ref_model = _MockLlamaBlock(dim=256, hidden=512, heads=4, kv_heads=2).cuda().bfloat16()
    opt_model = _MockLlamaBlock(dim=256, hidden=512, heads=4, kv_heads=2).cuda().bfloat16()
    opt_model.load_state_dict(ref_model.state_dict())

    patched = cubeans.apply_to_model(opt_model)
    assert patched["rmsnorm"] == 2
    assert patched["swiglu_mlp"] == 1
    assert isinstance(opt_model.input_layernorm, cubeans.nn.RMSNorm)
    assert isinstance(opt_model.mlp, cubeans.nn.SwiGLUMLP)

    compiled = torch.compile(opt_model, backend=cubeans.backend)

    x_ref = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)

    y_ref = ref_model(x_ref)
    y_opt = compiled(x_opt)
    assert (y_opt.float() - y_ref.float()).abs().max().item() < 5e-2

    y_ref.backward(dy)
    y_opt.backward(dy)
    assert (x_opt.grad.float() - x_ref.grad.float()).abs().max().item() < 8e-2


def test_liger_compat_and_vllm_hooks():
    m = _MockLlamaBlock(dim=128, hidden=256, heads=2, kv_heads=2).cuda().bfloat16()
    counts = cubeans.integrations.apply_cubeans_kernel_to_llama(m)
    assert counts["rmsnorm"] == 2
    assert counts["swiglu_mlp"] == 1
    vllm_ops = cubeans.integrations.get_vllm_custom_ops()
    assert "rms_norm" in vllm_ops and "flash_attention" in vllm_ops


def test_fp8_quant_residual_rmsnorm_fp8_and_fp8_linear_fwd_bwd():
    torch.manual_seed(11)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    w_norm = torch.ones(128, device="cuda", dtype=torch.bfloat16)

    # 1. Bean dynamic rowwise FP8 quant
    q, sc = cubeans.ops.fp8_quant_rowwise(x)
    assert q.dtype == torch.float8_e4m3fn and sc.shape == (64, 1)
    deq = q.float() * sc
    assert (deq - x.float()).abs().max().item() < 0.15

    # 2. Bean fused Residual + RMSNorm + FP8 quant
    h, q2, sc2 = cubeans.ops.residual_rmsnorm_fp8_quant(x, res, w_norm)
    hf_ref = x.float() + res.float()
    yn_ref = hf_ref * torch.rsqrt(hf_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert (h.float() - hf_ref).abs().max().item() < 3e-2
    assert (q2.float() * sc2 - yn_ref).abs().max().item() < 0.25

    # 3. FP8Linear forward + backward vs FP64 reference
    w = (torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    dy = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    y = cubeans.ops.fp8_linear(x, w)
    dx, dw = torch.autograd.grad(y, (x, w), dy)

    xf = x.detach().double().requires_grad_(True)
    wf = w.detach().double().requires_grad_(True)
    ref_y = F.linear(xf, wf)
    ref_dx, ref_dw = torch.autograd.grad(ref_y, (xf, wf), dy.double())
    # Cosine similarity > 0.995 for FP8 E4M3 forward & gradients
    assert F.cosine_similarity(y.float().flatten(), ref_y.float().flatten(), dim=0).item() > 0.995
    assert F.cosine_similarity(dx.float().flatten(), ref_dx.float().flatten(), dim=0).item() > 0.995
    assert F.cosine_similarity(dw.float().flatten(), ref_dw.float().flatten(), dim=0).item() > 0.995


def test_flex_attention_modes_and_grn_decay_scan():
    torch.manual_seed(12)
    B, H, Hkv, N, D = 1, 8, 2, 128, 64
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, Hkv, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, Hkv, N, D, device="cuda", dtype=torch.bfloat16) * 0.5

    # Gemma-2 softcap + sliding window + attention sinks
    out = cubeans.ops.flex_attention(q, k, v, causal=True, window=32, sinks=4, softcap=30.0)
    ke = k.repeat_interleave(4, dim=1).float()
    ve = v.repeat_interleave(4, dim=1).float()
    sc = 30.0 * torch.tanh(torch.matmul(q.float(), ke.transpose(-1, -2)) * (D ** -0.5) / 30.0)
    qi, ki = torch.arange(N, device="cuda")[:, None], torch.arange(N, device="cuda")[None, :]
    active = (ki <= qi) & ((ki >= qi - 32) | (ki < 4))
    ref = torch.matmul(torch.softmax(sc.masked_fill(~active, float("-inf")), dim=-1), ve)
    assert (out.float() - ref).abs().max().item() < 3e-2

    # GRN-v3 decay tile_scan
    g = torch.rand(2, 4, 64, device="cuda", dtype=torch.float32) * 0.8 + 0.1
    x = torch.randn(2, 4, 64, device="cuda", dtype=torch.float32)
    y = cubeans.ops.grn_decay_scan(g, x)
    h = torch.zeros(2, 4, device="cuda", dtype=torch.float64)
    ys = []
    for t in range(64):
        gt = g[:, :, t].double()
        h = gt * h + (1.0 - gt) * x[:, :, t].double()
        ys.append(h)
    assert (y.double() - torch.stack(ys, dim=-1)).abs().max().item() < 1e-4


def test_native_bean_pattern4_attention_backward():
    torch.manual_seed(13)
    B, H, Hkv, N, D = 1, 4, 2, 64, 64
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, Hkv, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, Hkv, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    do = torch.randn_like(q) * 0.5
    out, lse = cubeans.ops.flash_attention(q, k, v, causal=True, return_lse=True)
    dq, dk, dv = cubeans.ops.flash_attention_bwd_bean(q, k, v, out, lse, do, causal=True)

    qf = q.float().detach().requires_grad_(True)
    kf = k.float().detach().requires_grad_(True)
    vf = v.float().detach().requires_grad_(True)
    ref_o = F.scaled_dot_product_attention(qf, kf.repeat_interleave(2, dim=1), vf.repeat_interleave(2, dim=1), is_causal=True)
    ref_dq, ref_dk, ref_dv = torch.autograd.grad(ref_o, (qf, kf, vf), do.float())
    assert F.cosine_similarity(dq.float().flatten(), ref_dq.flatten(), dim=0).item() > 0.99
    assert F.cosine_similarity(dk.float().flatten(), ref_dk.flatten(), dim=0).item() > 0.99
    assert F.cosine_similarity(dv.float().flatten(), ref_dv.flatten(), dim=0).item() > 0.99


# ============================================================================
# 4. Autotune, Benchmark & CLI
# ============================================================================

def test_autotune_and_benchmark_and_cli(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUBEANS_CACHE_DIR", str(tmp_path / "at_cache"))
    res = cubeans.autotune("norm/rmsnorm_fwd", shapes={"R": 512, "D": 1024}, dtype="bf16", max_candidates=4, iters=7)
    assert res.evaluated >= 1
    assert res.spill_bytes == 0
    assert res.best_ms > 0.0

    # Benchmark
    rep = cubeans.benchmark("rmsnorm", baselines=["torch_eager"], shapes={"R": 1024, "D": 1024}, dtype="bf16", iters=11, warmup=3, flush_mb=64)
    assert "cubeans" in rep.results and "torch_eager" in rep.results
    assert "CuBeans Benchmark" in rep.summary()

    # CLI smoke test
    r = subprocess.run([sys.executable, "-m", "cubeans", "info"], capture_output=True, text=True, check=True)
    assert "cubeans_version" in r.stdout
    assert "bean_version" in r.stdout


def test_pareto_memory_autotune_and_resource_caps(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUBEANS_CACHE_DIR", str(tmp_path / "mem_at_cache"))
    res_mem = cubeans.autotune(
        "norm/rmsnorm_fwd_stats",
        shapes={"R": 1024, "D": 1024},
        dtype="bf16",
        max_candidates=6,
        iters=7,
        objective="min-memory",
        max_regs=48,
        max_smem_bytes=16384,
    )
    assert res_mem.evaluated >= 1
    assert res_mem.objective == "min-memory"
    assert res_mem.spill_bytes == 0
    assert res_mem.regs <= 48
    assert res_mem.smem_bytes <= 16384
    assert len(res_mem.pareto_front) >= 1
    # Verify Pareto frontier is strictly monotonic in (latency asc, mem_score desc)
    for a, b in zip(res_mem.pareto_front, res_mem.pareto_front[1:]):
        assert a.latency_ms <= b.latency_ms
        assert a.mem_score > b.mem_score

    res_bal = cubeans.autotune(
        "norm/rmsnorm_fwd_stats",
        shapes={"R": 1024, "D": 1024},
        dtype="bf16",
        max_candidates=4,
        iters=5,
        objective="balanced",
        cache=False,
    )
    assert res_bal.objective == "balanced"
    assert res_bal.spill_bytes == 0


def test_surrogate_map_elites_autotune_and_feasibility_pruning(tmp_path: Path, monkeypatch):
    from cubeans.evolve import HAS_SKLEARN, SurrogateMAPElites
    assert HAS_SKLEARN, "scikit-learn expected in dev environment"

    # Synthetic 10D discrete benchmark with hard feasibility cliff: surrogate must find near-optimum quickly
    class _FakeKnob:
        def __init__(self, values):
            self.values = values
            self.limit = len(values)

    class _FakeSchema:
        knobs = [
            _FakeKnob([16, 32, 64, 128]),
            _FakeKnob([16, 32, 64]),
            _FakeKnob(["row", "swizzle4", "swizzle8"]),
            _FakeKnob([1, 2, 3, 4]),
            _FakeKnob(["direct", "smem_vec"]),
            _FakeKnob([1, 2, 4]),
        ]
        def default_vector(self):
            return [0, 0, 0, 0, 0, 0]

    prop = SurrogateMAPElites(_FakeSchema(), objective="speed", seed=7, pool_size=256)
    best_found = 999.0
    batch = prop.initial_batch(8)
    for _round in range(6):
        for q in batch:
            # Cliff: q[0]==3 and q[1]==2 spills! Optimum at q=[2, 1, 2, 2, 0, 2]
            if q[0] == 3 and q[1] == 2:
                prop.tell(q, feasible=False)
            else:
                dist = abs(q[0] - 2) + abs(q[1] - 1) + (0 if q[2] == 2 else 1) + abs(q[3] - 2) + q[4] + abs(q[5] - 2)
                lat = 0.2 + 0.15 * dist
                mem = 4096 * (q[0] + 1) + 1024 * (q[3] + 1)
                prop.tell(q, feasible=True, latency_ms=lat, mem_score=mem)
                best_found = min(best_found, lat)
        batch = prop.ask(batch_size=4)
    assert best_found <= 0.36, f"SurrogateMAPElites failed to converge on synthetic discrete space: {best_found}"

    # Live GPU Surrogate-Assisted MAP-Elites autotune with parallel nvcc compilation
    monkeypatch.setenv("CUBEANS_CACHE_DIR", str(tmp_path / "surr_cache"))
    res = cubeans.autotune(
        "norm/residual_rmsnorm_fwd_stats",
        shapes={"R": 2048, "D": 1024},
        dtype="bf16",
        max_candidates=14,
        iters=7,
        strategy="surrogate",
        compile_workers=4,
        objective="speed",
    )
    assert res.strategy == "surrogate"
    assert res.evaluated >= 6
    assert res.spill_bytes == 0
    assert len(res.pareto_front) >= 1


def test_overnight_evolved_cpp_ops_linear_residual_fp8_gemm_sinkwin_scans():
    """Verify the 5 newly wired C++ ops + overnight evolved schedules (parity & autograd)."""
    torch.manual_seed(123)
    dev = "cuda"

    # 1. BF16 TC-MMA linear_residual (fwd + bwd)
    M, K, N = 256, 256, 128
    sc = K ** -0.5
    x = (torch.randn(M, K, device=dev, dtype=torch.bfloat16) * sc).detach().requires_grad_(True)
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * sc).detach().requires_grad_(True)
    r = (torch.randn(M, N, device=dev, dtype=torch.bfloat16) * sc).detach().requires_grad_(True)
    y = cubeans.ops.linear_residual(x, w, r)
    y_ref = F.linear(x, w) + r
    assert (y.float() - (F.linear(x.float(), w.float()) + r.float())).abs().max().item() < 1e-2
    dy = torch.randn_like(y) * 0.1
    dx, dw, dr = torch.autograd.grad(y, (x, w, r), dy)
    dx_r, dw_r, dr_r = torch.autograd.grad(y_ref, (x, w, r), dy)
    assert (dx - dx_r).abs().max().item() < 1e-3
    assert (dw - dw_r).abs().max().item() < 1e-3
    assert (dr - dr_r).abs().max().item() == 0.0

    # 2. Native Bean FP8 E4M3 TC-MMA GEMM
    a = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) * (256 ** -0.5)
    b = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) * (256 ** -0.5)
    aq, sa = cubeans.ops.fp8_quant_rowwise(a)
    bq, sb = cubeans.ops.fp8_quant_rowwise(b)
    y_fp8 = cubeans.ops.fp8_gemm(aq, bq, sa.squeeze(-1), sb.squeeze(-1))
    y_fp8_ref = torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb.t(), out_dtype=torch.bfloat16)
    assert (y_fp8 - y_fp8_ref).abs().max().item() < 2e-2

    # 3. FlexAttention sinks + sliding window + softcap (C++ fast path, D=64 & D=128)
    for D in (64, 128):
        B, H, Hkv, Seq = 2, 8, 2, 256
        q = torch.randn(B, H, Seq, D, device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn(B, Hkv, Seq, D, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(B, Hkv, Seq, D, device=dev, dtype=torch.bfloat16) * 0.5
        out = cubeans.ops.flex_attention(q, k, v, causal=True, window=64, sinks=4, softcap=50.0)
        ke = k.repeat_interleave(H // Hkv, dim=1).float()
        ve = v.repeat_interleave(H // Hkv, dim=1).float()
        scores = 50.0 * torch.tanh((torch.matmul(q.float(), ke.transpose(-1, -2)) / (D ** 0.5)) / 50.0)
        qi = torch.arange(Seq, device=dev)[:, None]
        ki = torch.arange(Seq, device=dev)[None, :]
        mask = (ki <= qi) & ((ki >= qi - 64) | (ki < 4))
        ref = torch.matmul(torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1), ve).to(torch.bfloat16)
        assert (out - ref).abs().max().item() < 2e-2

    # 4. C++ Mamba-2 & GRN parallel-prefix scans
    a_s = torch.rand(2, 16, 128, device=dev, dtype=torch.bfloat16) * 0.5 + 0.4
    x_s = torch.randn(2, 16, 128, device=dev, dtype=torch.bfloat16) * 0.2
    y_m2 = cubeans.ops.linear_recurrence_scan(a_s, x_s)
    y_grn = cubeans.ops.grn_decay_scan(a_s, x_s)
    h1 = torch.zeros(2, 16, device=dev, dtype=torch.float32)
    h2 = torch.zeros(2, 16, device=dev, dtype=torch.float32)
    r1, r2 = [], []
    for t in range(128):
        at, xt = a_s[:, :, t].float(), x_s[:, :, t].float()
        h1 = at * h1 + xt; r1.append(h1)
        h2 = at * h2 + (1.0 - at) * xt; r2.append(h2)
    assert (y_m2 - torch.stack(r1, -1).to(torch.bfloat16)).abs().max().item() < 2e-2
    assert (y_grn - torch.stack(r2, -1).to(torch.bfloat16)).abs().max().item() < 2e-2


def test_cubeans_optim_adamw_parity_and_state_dict():
    """Verify `cubeans.optim.AdamW` matches `torch.optim.AdamW(fused=True)` across BF16, FP32, and CPU."""
    torch.manual_seed(99)
    for dt, tol in ((torch.bfloat16, 5e-3), (torch.float32, 1e-5)):
        p_pt = [nn.Parameter(torch.randn(256, 512, device="cuda", dtype=dt)), nn.Parameter(torch.randn(512, device="cuda", dtype=dt))]
        p_cb = [nn.Parameter(p.detach().clone()) for p in p_pt]
        opt_pt = torch.optim.AdamW(p_pt, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True)
        opt_cb = cubeans.optim.AdamW(p_cb, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        for _step in range(5):
            for a, b in zip(p_pt, p_cb):
                g = torch.randn_like(a) * 0.05
                a.grad = g.clone()
                b.grad = g.clone()
            opt_pt.step()
            opt_cb.step()
        for a, b in zip(p_pt, p_cb):
            assert (a - b).abs().max().item() <= tol

        # state_dict round-trip
        sd = opt_cb.state_dict()
        opt_cb2 = cubeans.optim.AdamW([nn.Parameter(p.detach().clone()) for p in p_cb], lr=1e-3)
        opt_cb2.load_state_dict(sd)
        assert len(opt_cb2.state_dict()["state"]) == 2

    # CPU fallback works cleanly
    p_cpu = [nn.Parameter(torch.randn(32, 32))]
    p_cpu[0].grad = torch.randn_like(p_cpu[0])
    opt_cpu = cubeans.optim.AdamW(p_cpu, lr=1e-2)
    before = p_cpu[0].detach().clone()
    opt_cpu.step()
    assert (p_cpu[0] - before).abs().max().item() > 0.0


def test_megakernel_genome_evolution(tmp_path: Path, monkeypatch):
    """Verify Bean v0.4 hierarchical MegaGenome evolution via SurrogateMAPElites on a 2-layer Llama decode DAG."""
    import ctypes as ct
    import sys

    bean_ex = Path(__file__).resolve().parent.parent / "external" / "Bean" / "examples"
    bean_tst = Path(__file__).resolve().parent.parent / "external" / "Bean" / "tests"
    if not (bean_ex / "mega_llama_decode.py").exists():
        pytest.skip("Bean v0.4 mega_llama_decode example not present")
    for p in (str(bean_ex), str(bean_tst)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from mega_llama_decode import build_llama_decode_megagraph
    from test_v04_m6_llama_e2e_bench import _alloc_llama_inputs, _torch_llama_decode_ref

    monkeypatch.setenv("CUBEANS_CACHE_DIR", str(tmp_path / "mega_cache"))
    dims = dict(B=1, D=128, NKV=32, HQ=4, HKV=1, HD=32, I=256, MAX_S=32, POS=7, SEQ_LEN=8, NUM_LAYERS=2)
    g = build_llama_decode_megagraph(num_layers=2, use_layer_loop=True, name="test_llama2l")

    H0, weights, k_caches, v_caches, cos_t, sin_t, ptr_arrays = _alloc_llama_inputs(dims, seed=11)
    k_ref = [t.clone() for t in k_caches]
    v_ref = [t.clone() for t in v_caches]
    H_ref = _torch_llama_decode_ref(
        H0.clone(), weights, k_ref, v_ref, cos_t, sin_t,
        hq=dims["HQ"], hkv=dims["HKV"], hd=dims["HD"], pos=dims["POS"], seq_len=dims["SEQ_LEN"],
    )
    ptrs_k = torch.tensor([t.data_ptr() for t in k_caches], dtype=torch.int64, device="cuda")
    ptrs_v = torch.tensor([t.data_ptr() for t in v_caches], dtype=torch.int64, device="cuda")
    counters_t = torch.zeros(256, dtype=torch.int32, device="cuda")
    cursors_t = torch.zeros(1024, dtype=torch.int32, device="cuda")

    def eval_fn(lib, em, plan, num_ctas):
        launch = getattr(lib, em.launcher_name)
        launch.argtypes = (
            [ct.c_void_p] * len(em.abi_buffer_order)
            + [ct.c_int] * len(em.abi_dim_order)
            + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        )
        launch.restype = ct.c_int
        allocs = {}
        for bname in em.abi_buffer_order:
            if bname == plan.arena_name:
                allocs[bname] = torch.zeros(max(256, plan.peak_arena_bytes), dtype=torch.uint8, device="cuda")
            elif bname not in ("H", "Cos", "Sin", "K_cache", "V_cache") and bname not in ptr_arrays:
                allocs[bname] = torch.zeros(max(256, plan.total_unaliased_bytes), dtype=torch.uint8, device="cuda")
        H_buf = H0.clone()
        bptrs = {
            "H": H_buf.data_ptr(),
            "Cos": cos_t.data_ptr(), "Sin": sin_t.data_ptr(),
            "K_cache": ptrs_k.data_ptr(), "V_cache": ptrs_v.data_ptr(),
            **{k: v.data_ptr() for k, v in ptr_arrays.items()},
            **{k: v.data_ptr() for k, v in allocs.items()},
        }
        base_args = [bptrs[b] for b in em.abi_buffer_order] + [dims[d] for d in em.abi_dim_order] + [
            counters_t.data_ptr(), cursors_t.data_ptr(), 0, 0, num_ctas, 0
        ]
        rc = launch(*base_args)
        torch.cuda.synchronize()
        if rc != 0 or float((H_buf - H_ref).abs().max().item()) >= 5e-3:
            return float("inf"), False
        for _ in range(3):
            launch(*base_args)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(10):
            launch(*base_args)
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / 10.0, True

    res = cubeans.evolve_megakernel(
        g, dims, eval_fn,
        max_candidates=8,
        compile_workers=4,
        objective="speed",
        allow_fallback_multikernel=False,
        seed=7,
    )
    assert res.valid_evaluated >= 2
    assert res.spill_bytes == 0
    assert res.best_ms > 0.0
    assert res.speedup_vs_default >= 1.0
    assert len(res.pareto_front) >= 1


def test_three_megakernel_split_training_and_mega_clip_adamw():
    """Verify the 3-Megakernel Split: MK1 (Fwd+Loss) -> MK2 (Reverse Bwd) -> MK3 (MegaClipAdamW)."""
    from cubeans.mega import MegaClipAdamW, ThreeMegaLlamaTrainer

    # 1. Verify MK3 (MegaClipAdamW) matches PyTorch clip_grad_norm_ + AdamW(fused=True)
    torch.manual_seed(55)
    p_pt = [nn.Parameter(torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)), nn.Parameter(torch.randn(256, device="cuda", dtype=torch.bfloat16))]
    p_mg = [nn.Parameter(p.detach().clone()) for p in p_pt]
    opt_pt = torch.optim.AdamW(p_pt, lr=1e-3, weight_decay=0.01, fused=True)
    opt_mg = MegaClipAdamW(p_mg, lr=1e-3, weight_decay=0.01, max_grad_norm=1.0, chunk_size=4096)
    for a, b in zip(p_pt, p_mg):
        g = torch.randn_like(a) * 0.2  # large norm -> activates clipping!
        a.grad = g.clone()
        b.grad.copy_(g)
    torch.nn.utils.clip_grad_norm_(p_pt, 1.0)
    opt_pt.step()
    opt_mg.step()
    torch.cuda.synchronize()
    for a, b in zip(p_pt, p_mg):
        assert (a - b).abs().max().item() <= 4e-3

    # 2. Verify full 3-megakernel training loop (3 launches/step) converges cleanly
    tr = ThreeMegaLlamaTrainer(
        batch_size=2, seq_len=32, num_layers=2, num_heads=4, head_dim=32,
        intermediate_size=128, vocab_size=128, dtype="bf16", lr=3e-3, max_grad_norm=1.0, seed=19,
    )
    h_in = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    tgt = (torch.arange(64, device="cuda", dtype=torch.int32) % 16)
    l0 = tr.step(h_in, tgt)
    lf = l0
    for _ in range(14):
        lf = tr.step(h_in, tgt)
    assert l0 is not None and lf is not None
    assert lf < l0 * 0.35, f"3-megakernel trainer failed to converge: {l0:.4f} -> {lf:.4f}"
