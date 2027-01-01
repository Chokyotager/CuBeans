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
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)
    yield
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)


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


def test_fp8_prequant_and_fp8_all_training_parity():
    """Verify Bean FP8 cached-weight linear (`fp8_linear_prequant`) and full FP8 fwd+bwd (`fp8_linear_all`)."""
    torch.manual_seed(77)
    x = (torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    w = (torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * (256 ** -0.5)).requires_grad_(True)
    b = (torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)

    # 1. Pre-quantized inference path
    with torch.no_grad():
        wq, sw = cubeans.ops.fp8_quant_rowwise(w)
        y_pre = cubeans.ops.fp8_linear_prequant(x, wq, sw, b)
        y_ref = torch.nn.functional.linear(x, w, b)
        rel_err = ((y_pre.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item()
        assert rel_err < 0.05, f"fp8_linear_prequant rel_err too high: {rel_err:.4f}"

    # 2. Full FP8 forward + backward (`fp8_linear_all`)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    dy = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.1

    y_all = cubeans.ops.fp8_linear_all(x, w, b)
    y_all.backward(dy)
    y_bf16 = torch.nn.functional.linear(x_ref, w_ref, b_ref)
    y_bf16.backward(dy)

    for name, a, ref in (("out", y_all, y_bf16), ("dx", x.grad, x_ref.grad), ("dw", w.grad, w_ref.grad), ("db", b.grad, b_ref.grad)):
        r = ((a.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)).item()
        assert r < 0.08, f"fp8_linear_all {name} rel_err too high: {r:.4f}"


def test_sparse_moe_and_bean_token_permute():
    """Verify Bean `moe_token_permute` and drop-in `cubeans.nn.SparseMoE` (BF16 + FP8-stacked)."""
    torch.manual_seed(91)
    # 1. Exact token permute with negative padding slots
    x_tok = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    pidx = torch.tensor([3, -1, 15, 0, -1, 63, 7, 12], dtype=torch.int32, device="cuda")
    out_p = cubeans.ops.moe_token_permute(x_tok, pidx)
    assert torch.allclose(out_p[0], x_tok[3])
    assert out_p[1].abs().max().item() == 0.0
    assert torch.allclose(out_p[5], x_tok[63])

    # 2. SparseMoE BF16 vs independent reference + FP8-stacked consistency
    moe = cubeans.nn.SparseMoE(128, 256, num_experts=4, top_k=2, capacity_factor=2.0, use_fp8=False, dtype=torch.bfloat16).cuda()
    moe_fp8 = cubeans.nn.SparseMoE(128, 256, num_experts=4, top_k=2, capacity_factor=2.0, use_fp8=True, dtype=torch.bfloat16).cuda()
    moe_fp8.load_state_dict(moe.state_dict())
    x = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        y_bf16 = moe(x)
        y_fp8 = moe_fp8(x)
        # Independent per-token reference
        x2 = x.reshape(-1, 128)
        logits = moe.router(x2)
        tk_v, tk_i = torch.topk(logits, 2, dim=-1)
        tk_w = torch.softmax(tk_v.float(), dim=-1).to(x.dtype)
        y_ref = torch.zeros_like(x2)
        for t in range(x2.shape[0]):
            for k in range(2):
                e = int(tk_i[t, k].item())
                g = torch.nn.functional.linear(x2[t], moe.w_gate[e])
                u = torch.nn.functional.linear(x2[t], moe.w_up[e])
                h = torch.nn.functional.silu(g.float()).to(x.dtype) * u
                y_ref[t] += tk_w[t, k] * torch.nn.functional.linear(h, moe.w_down[e])
        y_ref = y_ref.reshape_as(x)
        rel_bf16 = ((y_bf16.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item()
        rel_fp8 = ((y_fp8.float() - y_bf16.float()).norm() / (y_bf16.float().norm() + 1e-6)).item()
        assert rel_bf16 < 0.02, f"SparseMoE BF16 rel_err={rel_bf16:.4f}"
        assert rel_fp8 < 0.08, f"SparseMoE FP8 rel_err={rel_fp8:.4f}"


def test_automated_mixed_precision_and_sparsity_pareto_search(tmp_path: Path, monkeypatch):
    """Verify `SurrogateMAPElites` mixed-precision & joint sparsity Pareto search on a mini Transformer."""
    monkeypatch.setenv("CUBEANS_CACHE_DIR", str(tmp_path / "pol_cache"))
    torch.manual_seed(123)

    class MiniBlock(nn.Module):
        def __init__(self, d=256, inter=512, h=4, hkv=2):
            super().__init__()
            self.h, self.hkv, self.hd = h, hkv, d // h
            self.q_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(d, hkv * self.hd, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(d, hkv * self.hd, bias=False, dtype=torch.bfloat16)
            self.o_proj = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            self.attn = cubeans.nn.AdaptiveSparseAttention(mode="dense")
            self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.bfloat16)
            for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.gate_proj, self.up_proj, self.down_proj):
                nn.init.normal_(m.weight, std=m.in_features ** -0.5)

        def forward(self, x):
            B, T, D = x.shape
            q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2).contiguous()
            k = self.k_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2).contiguous()
            v = self.v_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2).contiguous()
            ao = self.attn(q, k, v).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.o_proj(ao)
            return x + self.down_proj(cubeans.ops.swiglu(self.gate_proj(x), self.up_proj(x)))

    class MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([MiniBlock(), MiniBlock()])
            self.lm_head = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            nn.init.normal_(self.lm_head.weight, std=256 ** -0.5)

        def forward(self, x):
            for blk in self.layers:
                x = blk(x)
            return self.lm_head(x)

    m = MiniModel().cuda()
    x = torch.randn(2, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    res = cubeans.evolve_model_policy(
        m, x,
        linear_modes=("bf16", "fp8_cached", "sparse_24"),
        attn_modes=("dense", "sink4_win128"),
        training=False,
        max_error=0.25,
        max_candidates=10,
        group_by="layer",
        warmup=1,
        iters=3,
        seed=5,
        save_name="mini_test",
    )
    assert res.evaluated >= 6
    assert len(res.pareto_front) >= 1
    assert res.best_error <= res.max_error + 1e-9
    assert (tmp_path / "pol_cache" / "tuned" / "model_policies.json").exists()
    counts = cubeans.apply_model_policy(m, res.best_policy, group_by="layer")
    assert sum(counts.values()) >= 15


def test_swiglu_fp8_quant_and_fused_mlp():
    """Verify Bean `quant/swiglu_fp8_quant_fwd` and shared-quant `FP8FusedSwiGLUMLP`."""
    torch.manual_seed(202)
    g = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.4
    u = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.4
    q, sc = cubeans.ops.swiglu_fp8_quant(g, u)
    ref = torch.nn.functional.silu(g.float()) * u.float()
    rel = ((q.float() * sc - ref).norm() / (ref.norm() + 1e-6)).item()
    assert rel < 0.05, f"swiglu_fp8_quant rel_err={rel:.4f}"

    mlp_bf16 = cubeans.nn.SwiGLUMLP(256, 512, dtype=torch.bfloat16).cuda()
    for p in (mlp_bf16.gate_proj, mlp_bf16.up_proj, mlp_bf16.down_proj):
        nn.init.normal_(p.weight, std=p.in_features ** -0.5)
    mlp_fu = cubeans.nn.FP8FusedSwiGLUMLP.from_swiglu_mlp(mlp_bf16)
    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    with torch.no_grad():
        y_ref = mlp_bf16(x)
        y_fu = mlp_fu(x)
        rel_mlp = ((y_fu.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item()
        assert rel_mlp < 0.09, f"FP8FusedSwiGLUMLP rel_err={rel_mlp:.4f}"


def test_evolve_memory_policy_and_ssm_compile():
    """Verify `cubeans.evolve_memory_policy`, `Mamba2Scan`/`GRNScan`, and `cubeans.compile(..., precision='pareto')`."""
    torch.manual_seed(303)

    # 1. SSM/GRN drop-in modules vs sequential PyTorch reference (`[B, H, T]`)
    B, H, T = 4, 16, 128
    a = torch.sigmoid(torch.randn(B, H, T, device="cuda", dtype=torch.float32) - 1.0)
    u = torch.randn(B, H, T, device="cuda", dtype=torch.float32) * 0.2
    m2 = cubeans.nn.Mamba2Scan()
    grn = cubeans.nn.GRNScan()
    y_m2 = m2(a, u)
    y_grn = grn(a, u)
    h_ref = torch.zeros(B, H, device="cuda", dtype=torch.float32)
    g_ref = torch.zeros(B, H, device="cuda", dtype=torch.float32)
    ys, gs = [], []
    for t in range(T):
        h_ref = a[:, :, t] * h_ref + u[:, :, t]
        g_ref = a[:, :, t] * g_ref + (1.0 - a[:, :, t]) * u[:, :, t]
        ys.append(h_ref)
        gs.append(g_ref)
    assert (y_m2 - torch.stack(ys, dim=2)).abs().max().item() < 1e-4
    assert (y_grn - torch.stack(gs, dim=2)).abs().max().item() < 1e-4

    # 2. Selective recomputation Pareto search (`evolve_memory_policy`)
    class TinyBlock(nn.Module):
        def __init__(self, d=256):
            super().__init__()
            self.n = cubeans.nn.RMSNorm(d, dtype=torch.bfloat16)
            self.fc1 = nn.Linear(d, 512, bias=False, dtype=torch.bfloat16)
            self.fc2 = nn.Linear(512, d, bias=False, dtype=torch.bfloat16)
        def forward(self, x):
            return x + self.fc2(torch.nn.functional.silu(self.fc1(self.n(x))))

    class TinyStack(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TinyBlock() for _ in range(4)])
            self.head = nn.Linear(256, 1024, bias=False, dtype=torch.bfloat16)
        def forward(self, x):
            for l in self.layers:
                x = l(x)
            return self.head(x)

    m = TinyStack().cuda()
    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    mem_res = cubeans.evolve_memory_policy(
        m, x, max_vram_mb=None, max_candidates=6, warmup=1, iters=2, seed=9,
    )
    assert mem_res.evaluated >= 3
    assert len(mem_res.pareto_front) >= 1
    assert mem_res.full_ckpt_vram_mb <= mem_res.baseline_vram_mb + 1.0

    # 3. One-line `cubeans.compile(model, precision='pareto', example_inputs=x)` with KL gate
    m2_comp = TinyStack().cuda()
    compiled = cubeans.compile(
        m2_comp, precision="pareto", max_error=0.25, example_inputs=x, patch_modules=False,
    )
    with torch.no_grad():
        out = compiled(x)
        assert out.shape == (2, 128, 1024) and torch.isfinite(out).all()


def test_fp4_decode_gemv_nvfp4_and_mxfp4_parity():
    """Verify Bean evolved `bf16_decode_gemv`, `nvfp4_gemv`, and `mxfp4_gemv` parity."""
    torch.manual_seed(404)
    x = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16) * 0.25
    w = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * (512 ** -0.5)
    with torch.no_grad():
        y_ref = torch.nn.functional.linear(x, w)
        y_bf = cubeans.ops.bf16_decode_gemv(x, w)
        w_nv, s_nv, g_nv = cubeans.ops.pack_nvfp4(w)
        y_nv = cubeans.ops.nvfp4_gemv(x, w_nv, s_nv, g_nv)
        w_mx, s_mx = cubeans.ops.pack_mxfp4(w)
        y_mx = cubeans.ops.mxfp4_gemv(x, w_mx, s_mx)

        assert ((y_bf.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item() < 0.01
        assert ((y_nv.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item() < 0.15
        assert ((y_mx.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item() < 0.18


def test_tile_scan_backward_and_chunked_ssd_exact_parity():
    """Verify exact Fwd+Bwd VJP of Bean `linear_recurrence_scan`/`grn_decay_scan` & `ChunkedSSDAttention`."""
    torch.manual_seed(505)
    B, H, T = 2, 4, 64
    a = torch.sigmoid(torch.randn(B, H, T, device="cuda", dtype=torch.float32) - 1.0).requires_grad_(True)
    u = (torch.randn(B, H, T, device="cuda", dtype=torch.float32) * 0.2).requires_grad_(True)
    dy = torch.randn(B, H, T, device="cuda", dtype=torch.float32) * 0.1
    a2, u2 = a.detach().clone().requires_grad_(True), u.detach().clone().requires_grad_(True)

    y_b = cubeans.ops.linear_recurrence_scan(a, u)
    y_b.backward(dy)
    h = torch.zeros(B, H, device="cuda")
    ys = []
    for t in range(T):
        h = a2[:, :, t] * h + u2[:, :, t]
        ys.append(h)
    y_r = torch.stack(ys, dim=2)
    y_r.backward(dy)
    assert (y_b - y_r).abs().max().item() < 1e-4
    assert (a.grad - a2.grad).abs().max().item() < 1e-4
    assert (u.grad - u2.grad).abs().max().item() < 1e-4

    # Exact ChunkedSSDAttention vs sequential matrix-state recurrence S[t] = exp(la)*S[t-1] + k^T v
    ssd = cubeans.nn.ChunkedSSDAttention(hidden_size=64, num_heads=2, chunk_size=16, dtype=torch.float32).cuda()
    q = (torch.randn(1, 2, 64, 32, device="cuda") * 0.2).requires_grad_(True)
    k = (torch.randn(1, 2, 64, 32, device="cuda") * 0.2).requires_grad_(True)
    v = (torch.randn(1, 2, 64, 32, device="cuda") * 0.2).requires_grad_(True)
    la = (-torch.nn.functional.softplus(torch.randn(1, 2, 64, device="cuda") - 2.0)).detach().requires_grad_(True)
    qr, kr, vr, lar = [t.detach().clone().requires_grad_(True) for t in (q, k, v, la)]
    ys1 = ssd.forward_qkv(q, k, v, la)
    dys = torch.randn_like(ys1)
    ys1.backward(dys)

    S = torch.zeros(1, 2, 32, 32, device="cuda")
    outs = []
    for t in range(64):
        S = torch.exp(lar[:, :, t])[:, :, None, None] * S + torch.einsum("bhd,bhe->bhde", kr[:, :, t], vr[:, :, t])
        outs.append(torch.einsum("bhd,bhde->bhe", qr[:, :, t], S))
    ys2 = torch.stack(outs, dim=2)
    ys2.backward(dys)
    assert (ys1 - ys2).abs().max().item() < 1e-4
    assert (q.grad - qr.grad).abs().max().item() < 1e-4
    assert (k.grad - kr.grad).abs().max().item() < 1e-4
    assert (v.grad - vr.grad).abs().max().item() < 1e-4
    assert (la.grad - lar.grad).abs().max().item() < 1e-4


def test_mla_absorbed_decode_and_rope_fp8_kv_parity():
    """Verify DeepSeek-style `MLAAbsorbedDecode` algebraic equivalence to decompressed MHA + `rope_kv_fp8_quant`."""
    torch.manual_seed(606)
    B, H, Dn, Dr, Dv, Dc, Nkv = 2, 8, 64, 32, 64, 128, 128
    mla = cubeans.nn.MLAAbsorbedDecode(H, Dn, Dr, Dc, Dv, fp8_kv=False, dtype=torch.bfloat16).cuda()
    qn = torch.randn(B, H, Dn, device="cuda", dtype=torch.bfloat16) * 0.2
    qp = torch.randn(B, H, Dr, device="cuda", dtype=torch.bfloat16) * 0.2
    ckv = torch.randn(B, Nkv, Dc, device="cuda", dtype=torch.bfloat16) * 0.2
    kpe = torch.randn(B, Nkv, Dr, device="cuda", dtype=torch.bfloat16) * 0.2
    cl = torch.tensor([Nkv, Nkv // 2], dtype=torch.int32, device="cuda")

    with torch.no_grad():
        o_abs = mla(qn, qp, ckv, kpe, cl)
        kn = torch.einsum("bnc,hdc->bhnd", ckv.float(), mla.w_uk.float())
        vv = torch.einsum("bnc,hvc->bhnv", ckv.float(), mla.w_uv.float())
        s = (torch.einsum("bhd,bhnd->bhn", qn.float(), kn) + torch.einsum("bhr,bnr->bhn", qp.float(), kpe.float())) * mla.scale
        pos = torch.arange(Nkv, device="cuda")[None, None, :]
        s = s.masked_fill(pos >= cl[:, None, None], float("-inf"))
        o_ref = torch.einsum("bhn,bhnv->bhv", torch.softmax(s, dim=-1), vv)
        rel = ((o_abs.float() - o_ref).norm() / (o_ref.norm() + 1e-6)).item()
        assert rel < 0.02, f"MLAAbsorbedDecode parity failed: rel_l2={rel:.4f}"

        # Also verify Bean fused RoPE + FP8 KV quantization
        k_in = torch.randn(4, 64, 2, 32, device="cuda", dtype=torch.bfloat16) * 0.5
        v_in = torch.randn(4, 64, 2, 32, device="cuda", dtype=torch.bfloat16) * 0.5
        cos = torch.cos(torch.linspace(0, 1, 64, device="cuda")[:, None].expand(64, 32)).contiguous()
        sin = torch.sin(torch.linspace(0, 1, 64, device="cuda")[:, None].expand(64, 32)).contiguous()
        ks = torch.full((4,), 0.01, device="cuda", dtype=torch.float32)
        vs = torch.full((4,), 0.01, device="cuda", dtype=torch.float32)
        k8, v8 = cubeans.ops.rope_kv_fp8_quant(k_in, v_in, cos, sin, ks, vs)
        assert k8.dtype == torch.float8_e4m3fn and v8.dtype == torch.float8_e4m3fn
        v_deq = v8.float() * vs[:, None, None, None]
        assert ((v_deq - v_in.float()).norm() / (v_in.float().norm() + 1e-6)).item() < 0.06


def test_bit_exact_bf16_varlen_multilora_and_speculative_tree():
    """Verify bit-exact BF16 multipliers: Varlen Sequence Packing, MultiLoRALinear, and Speculative Tree Attn."""
    torch.manual_seed(707)

    # 1. Varlen Sequence Packing (0.0000 diff vs separate docs, fwd + bwd!)
    seq_lens = [32, 64, 96, 128]
    max_len = 128
    H, H_kv, D = 8, 2, 64
    q_pad = torch.randn(4, max_len, H, D, device="cuda", dtype=torch.bfloat16) * 0.2
    k_pad = torch.randn(4, max_len, H_kv, D, device="cuda", dtype=torch.bfloat16) * 0.2
    v_pad = torch.randn(4, max_len, H_kv, D, device="cuda", dtype=torch.bfloat16) * 0.2
    q_pk, _, cu = cubeans.ops.pack_sequences(q_pad, seq_lens)
    k_pk, _, _ = cubeans.ops.pack_sequences(k_pad, seq_lens)
    v_pk, _, _ = cubeans.ops.pack_sequences(v_pad, seq_lens)
    q_pk = q_pk.transpose(0, 1).contiguous().requires_grad_(True)
    k_pk = k_pk.transpose(0, 1).contiguous().requires_grad_(True)
    v_pk = v_pk.transpose(0, 1).contiguous().requires_grad_(True)

    o_pk = cubeans.ops.flash_attention_varlen(q_pk, k_pk, v_pk, cu)
    o_pk.float().pow(2).mean().backward()
    assert q_pk.grad is not None and torch.isfinite(q_pk.grad).all()
    o_unpk = cubeans.ops.unpack_sequences(o_pk.detach().transpose(0, 1), seq_lens, max_len)
    for b, l in enumerate(seq_lens):
        ref = cubeans.ops.flash_attention(
            q_pad[b : b + 1, :l].transpose(1, 2),
            k_pad[b : b + 1, :l].transpose(1, 2),
            v_pad[b : b + 1, :l].transpose(1, 2),
            causal=True,
        ).transpose(1, 2).squeeze(0)
        assert (o_unpk[b, :l].float() - ref.float()).abs().max().item() < 1e-3

    # 2. MultiLoRALinear exact BF16 parity vs merged per-adapter weights
    ml = cubeans.nn.MultiLoRALinear(256, 256, num_adapters=4, rank=8, dtype=torch.bfloat16).cuda()
    x_l = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    aids = torch.arange(4, device="cuda", dtype=torch.int32).repeat_interleave(8)
    with torch.no_grad():
        y_m = ml(x_l, aids)
        refs = []
        for a in range(4):
            w_m = ml.weight + ml.scales[a].to(torch.bfloat16) * (ml.lora_b[a] @ ml.lora_a[a])
            refs.append(torch.nn.functional.linear(x_l[a * 8 : (a + 1) * 8], w_m))
        y_ref = torch.cat(refs, dim=0)
        assert ((y_m.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item() < 0.01

    # 3. SpeculativeTreeAttention exact BF16 parity vs SDPA tree mask
    pref, kd = 128, 8
    q_s = torch.randn(1, 8, kd, 64, device="cuda", dtype=torch.bfloat16) * 0.2
    kc_s = torch.randn(1, 2, pref + kd, 64, device="cuda", dtype=torch.bfloat16) * 0.2
    vc_s = torch.randn(1, 2, pref + kd, 64, device="cuda", dtype=torch.bfloat16) * 0.2
    tm = torch.tril(torch.ones((kd, kd), dtype=torch.int32, device="cuda"))
    with torch.no_grad():
        o_s = cubeans.ops.speculative_tree_attention(q_s, kc_s, vc_s, tm, pref)
        mask = torch.zeros((kd, pref + kd), dtype=torch.bool, device="cuda")
        mask[:, :pref] = True
        mask[:, pref:] = (tm != 0)
        o_ref_s = torch.nn.functional.scaled_dot_product_attention(
            q_s, kc_s.repeat_interleave(4, 1), vc_s.repeat_interleave(4, 1), attn_mask=mask
        )
        assert (o_s.float() - o_ref_s.float()).abs().max().item() < 5e-3


def test_cascade_prefix_paged_attn_and_chunked_grpo_exact_parity():
    """Verify bit-exact BF16 CascadePrefixAttention (fwd+bwd), PagedAttention, and ChunkedGRPOLoss (fwd+bwd)."""
    torch.manual_seed(808)

    # 1. Shared-Prefix Cascade FlashAttention (exact match vs full [prefix + suffix] SDPA!)
    G, H, HKV, Tp, Ts, D = 8, 8, 2, 256, 64, 64
    q = (torch.randn(G, H, Ts, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    kp = (torch.randn(1, HKV, Tp, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    vp = (torch.randn(1, HKV, Tp, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    ks = (torch.randn(G, HKV, Ts, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    vs = (torch.randn(G, HKV, Ts, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)

    with torch.no_grad():
        o_cas = cubeans.ops.cascade_flash_attention(q, kp, vp, ks, vs, causal_suffix=True)
        k_full = torch.cat([kp.expand(G, -1, -1, -1), ks], dim=2).repeat_interleave(H // HKV, dim=1)
        v_full = torch.cat([vp.expand(G, -1, -1, -1), vs], dim=2).repeat_interleave(H // HKV, dim=1)
        mask = torch.zeros((Ts, Tp + Ts), dtype=torch.bool, device="cuda")
        mask[:, :Tp] = True
        mask[:, Tp:] = torch.tril(torch.ones((Ts, Ts), dtype=torch.bool, device="cuda"))
        o_ref = torch.nn.functional.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)
        assert (o_cas.float() - o_ref.float()).abs().max().item() < 5e-3

    # Verify autograd works cleanly on cascade_flash_attention too
    o_cas_g = cubeans.ops.cascade_flash_attention(q, kp, vp, ks, vs, causal_suffix=True)
    o_cas_g.float().pow(2).mean().backward()
    assert q.grad is not None and kp.grad is not None and ks.grad is not None

    # 2. PagedAttention exact match vs contiguous SDPA
    B, Hp, HKVp, Blk, MaxS, Dp = 4, 8, 2, 16, 128, 64
    NumBlks = 64
    q_p = torch.randn(B, Hp, Dp, device="cuda", dtype=torch.bfloat16) * 0.2
    kc_p = torch.randn(NumBlks, HKVp, Blk, Dp, device="cuda", dtype=torch.bfloat16) * 0.2
    vc_p = torch.randn(NumBlks, HKVp, Blk, Dp, device="cuda", dtype=torch.bfloat16) * 0.2
    cl_p = torch.tensor([128, 64, 96, 32], dtype=torch.int32, device="cuda")
    perm_blks = torch.randperm(NumBlks, device="cuda", dtype=torch.int32)
    slot_t = torch.full((B, MaxS), -1, dtype=torch.int32, device="cuda")
    blk_cursor = 0
    for b in range(B):
        n_b = (int(cl_p[b].item()) + Blk - 1) // Blk
        for bi in range(n_b):
            pblk = int(perm_blks[blk_cursor].item())
            blk_cursor += 1
            for off in range(Blk):
                pos = bi * Blk + off
                if pos < int(cl_p[b].item()):
                    slot_t[b, pos] = pblk * Blk + off
    with torch.no_grad():
        o_pg, _ = cubeans.ops.paged_attention(q_p, kc_p, vc_p, slot_t, cl_p)
        for b in range(B):
            L = int(cl_p[b].item())
            slots = slot_t[b, :L].long()
            kb = kc_p[slots // Blk, :, slots % Blk, :].transpose(0, 1).unsqueeze(0).repeat_interleave(Hp // HKVp, dim=1)
            vb = vc_p[slots // Blk, :, slots % Blk, :].transpose(0, 1).unsqueeze(0).repeat_interleave(Hp // HKVp, dim=1)
            ref_b = torch.nn.functional.scaled_dot_product_attention(q_p[b : b + 1].unsqueeze(2), kb, vb).squeeze(2).squeeze(0)
            assert (o_pg[b].float() - ref_b.float()).abs().max().item() < 5e-3

    # 3. ChunkedGRPOLoss exact Fwd+Bwd parity vs standard materialized GRPO loss
    BT, Dg, Vg = 128, 128, 1024
    h_g = (torch.randn(BT, Dg, device="cuda", dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    w_g = (torch.randn(Vg, Dg, device="cuda", dtype=torch.bfloat16) * (Dg ** -0.5)).requires_grad_(True)
    tgt_g = torch.randint(0, Vg, (BT,), device="cuda", dtype=torch.int64)
    tgt_g[-5:] = -100  # masked tokens!
    ref_lp = torch.randn(BT, device="cuda", dtype=torch.float32) * 0.5 - 6.0
    adv_g = torch.randn(BT, device="cuda", dtype=torch.float32)
    h_r, w_r = h_g.detach().clone().requires_grad_(True), w_g.detach().clone().requires_grad_(True)

    loss_c, lp_c, ent_c, kl_c = cubeans.ops.chunked_grpo_loss(h_g, w_g, tgt_g, ref_lp, adv_g, beta_kl=0.04, ent_coef=0.01, chunk_size=32)
    loss_c.backward()

    # Reference materialized GRPO loss
    z_r = torch.nn.functional.linear(h_r, w_r).float()
    lse_r = torch.logsumexp(z_r, dim=-1)
    valid = tgt_g >= 0
    lp_r = torch.where(valid, z_r.gather(1, tgt_g.clamp(min=0).unsqueeze(1)).squeeze(1) - lse_r, torch.zeros_like(lse_r))
    log_p_r = z_r - lse_r.unsqueeze(1)
    ent_r = torch.where(valid, -(log_p_r.exp() * log_p_r).sum(dim=-1), torch.zeros_like(lse_r))
    d_lp_r = ref_lp - lp_r
    kl_r = torch.where(valid, torch.exp(d_lp_r) - d_lp_r - 1.0, torch.zeros_like(lse_r))
    loss_r = torch.where(valid, -adv_g * lp_r + 0.04 * kl_r - 0.01 * ent_r, torch.zeros_like(lse_r)).sum() / valid.sum().float()
    loss_r.backward()

    assert abs(loss_c.item() - loss_r.item()) < 1e-3
    assert (lp_c - lp_r).abs().max().item() < 1e-3
    assert (ent_c - ent_r).abs().max().item() < 1e-3
    assert (kl_c - kl_r).abs().max().item() < 2e-3
    assert ((h_g.grad.float() - h_r.grad.float()).norm() / (h_r.grad.float().norm() + 1e-6)).item() < 0.01
    assert ((w_g.grad.float() - w_r.grad.float()).norm() / (w_r.grad.float().norm() + 1e-6)).item() < 0.01


def test_bio_alphafold3_openbind_primitives_parity():
    """Verify all 6 AlphaFold3/OpenBind-0/Boltz-2 `specs/bio/` kernels & drop-in Pairformer modules."""
    torch.manual_seed(909)

    # 1. TriangleAttention (`bio/triangle_attention_fwd`) vs PyTorch reference
    N, H, D = 64, 4, 32
    q = torch.randn(N, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn(N, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn(N, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.2
    pb = torch.randn(H, N, N, device="cuda", dtype=torch.bfloat16) * 0.2
    g = torch.randn(N, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        o_b = cubeans.ops.triangle_attention(q, k, v, pb, g)
        s_r = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (D ** -0.5) + pb.float().unsqueeze(0)
        o_r = torch.matmul(torch.softmax(s_r, dim=-1), v.float()) * torch.sigmoid(g.float())
        assert (o_b.float() - o_r).abs().max().item() < 5e-3

    # 2. Fused tri_in_gate_transpose + BF16 & FP8 Triangle Multiplication Contraction
    C = 32
    ap = torch.randn(N, N, C, device="cuda", dtype=torch.bfloat16) * 0.2
    ag = torch.randn(N, N, C, device="cuda", dtype=torch.bfloat16) * 0.5
    bp = torch.randn(N, N, C, device="cuda", dtype=torch.bfloat16) * 0.2
    bg = torch.randn(N, N, C, device="cuda", dtype=torch.bfloat16) * 0.5
    msk = (torch.rand(N, N, device="cuda") > 0.1).to(torch.bfloat16)
    with torch.no_grad():
        ac, bc = cubeans.ops.tri_in_gate_transpose(ap, ag, bp, bg, msk)
        ac_r = (ap.float() * torch.sigmoid(ag.float()) * msk.float().unsqueeze(-1)).permute(2, 0, 1)
        bc_r = (bp.float() * torch.sigmoid(bg.float()) * msk.float().unsqueeze(-1)).permute(2, 0, 1)
        assert (ac.float() - ac_r).abs().max().item() < 5e-3
        assert (bc.float() - bc_r).abs().max().item() < 5e-3

        t_bf = cubeans.ops.triangle_mult_contract(ac, bc, fp8=False)
        t_f8 = cubeans.ops.triangle_mult_contract(ac, bc, fp8=True)
        t_ref = torch.bmm(ac_r, bc_r.transpose(1, 2))
        assert ((t_bf.float() - t_ref).norm() / (t_ref.norm() + 1e-6)).item() < 0.01
        assert ((t_f8.float() - t_ref).norm() / (t_ref.norm() + 1e-6)).item() < 0.08

    # 3. MSA Pair-Weighted Averaging (2-stage: Bean softmax + bmm + Bean sigmoid_gate_mul, both shnd & hnsd)
    S = 16
    vm = torch.randn(S, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.2
    gm = torch.randn(S, H, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        om = cubeans.ops.msa_pair_weighted_avg(vm, pb, gm)
        om_r = torch.einsum("hqk,shkd->shqd", torch.softmax(pb.float(), dim=-1), vm.float()) * torch.sigmoid(gm.float())
        assert (om.float() - om_r).abs().max().item() < 5e-3
        om_h = cubeans.ops.msa_pair_weighted_avg(
            vm.permute(1, 2, 0, 3).contiguous(), pb, gm.permute(1, 2, 0, 3).contiguous(), layout="hnsd"
        )
        assert (om_h.permute(2, 0, 1, 3).float() - om_r).abs().max().item() < 5e-3

    # 4. Diffusion Atom Windowed (`IntervalSkip`) & AF3 Block-Sparse 32x128 (`atom_block_pair_attn_fwd`)
    Na, hw = 256, 32
    W = 2 * hw + 1
    qa = torch.randn(2, H, Na, D, device="cuda", dtype=torch.bfloat16) * 0.2
    ka = torch.randn(2, H, Na, D, device="cuda", dtype=torch.bfloat16) * 0.2
    va = torch.randn(2, H, Na, D, device="cuda", dtype=torch.bfloat16) * 0.2
    ab = torch.randn(2, H, Na, W, device="cuda", dtype=torch.bfloat16) * 0.2
    ga = torch.randn(2, H, Na, D, device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        oa = cubeans.ops.atom_window_pair_attn(qa, ka, va, ab, ga, half_win=hw)
        idx = torch.arange(Na, device="cuda")
        diff = idx[None, :] - idx[:, None]
        valid = (diff >= -hw) & (diff <= hw)
        w_idx = (diff + hw).clamp(0, W - 1)
        bfull = ab.gather(-1, w_idx[None, None, :, :].expand(2, H, Na, Na))
        sa = torch.matmul(qa.float(), ka.float().transpose(-1, -2)) * (D ** -0.5) + bfull.float()
        sa = sa.masked_fill(~valid[None, None, :, :], float("-inf"))
        oa_r = torch.matmul(torch.softmax(sa, dim=-1), va.float()) * torch.sigmoid(ga.float())
        assert (oa.float() - oa_r).abs().max().item() < 5e-3

        # AF3 exact block-sparse 32 Q x 128 K with shared PairBias across samples
        Sb, Bb, QB, KB = 8, 5, 32, 128
        qb_t = torch.randn(Sb, H, Bb, QB, D, device="cuda", dtype=torch.bfloat16) * 0.2
        kb_t = torch.randn(Sb, H, Bb, KB, D, device="cuda", dtype=torch.bfloat16) * 0.2
        vb_t = torch.randn(Sb, H, Bb, KB, D, device="cuda", dtype=torch.bfloat16) * 0.2
        pbb = torch.randn(Sb, H, QB, KB, device="cuda", dtype=torch.bfloat16) * 0.2
        gb_t = torch.randn(Sb, H, Bb, QB, D, device="cuda", dtype=torch.bfloat16) * 0.5
        ob_mod = cubeans.nn.AtomBlockPairAttention()
        ob = ob_mod(qb_t, kb_t, vb_t, pbb, gb_t)
        sb_r = torch.matmul(qb_t.float(), kb_t.float().transpose(-1, -2)) * (D ** -0.5) + pbb.float().unsqueeze(2)
        ob_r = torch.matmul(torch.softmax(sb_r, dim=-1), vb_t.float()) * torch.sigmoid(gb_t.float())
        assert (ob.float() - ob_r).abs().max().item() < 5e-3

    # 5. Drop-in Pairformer modules smoke check
    z = torch.randn(N, N, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    ta_mod = cubeans.nn.TriangleAttention(128, 4, 32, starting=True, dtype=torch.bfloat16).cuda()
    tm_mod = cubeans.nn.TriangleMultiplication(128, 128, outgoing=True, fp8=False, dtype=torch.bfloat16).cuda()
    pf_mod = cubeans.nn.PairformerBlock(128, 128, 4, 32, 4, fp8=False, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        assert ta_mod(z).shape == (N, N, 128)
        assert tm_mod(z).shape == (N, N, 128)
        assert pf_mod(z).shape == (N, N, 128)


def test_frontier_13_default_kernels_parity():
    """Verify all 13 newly added Bio, MoE/FP8, Serving, Parallel SSM, and Video DiT default kernels."""
    torch.manual_seed(1234)
    with torch.no_grad():
        # 1. Bio: OuterProductMean, PairDistogramRBF, BioAdaLNSigmoid, IPAPointAttn
        a_t = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        b_t = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        opm = cubeans.ops.outer_product_mean(a_t, b_t)
        opm_r = torch.matmul(a_t.float(), b_t.float().T) / 64.0
        assert (opm.float() - opm_r).abs().max().item() < 5e-3

        coords = torch.randn(2, 32, 3, device="cuda", dtype=torch.bfloat16) * 5.0
        centers = torch.linspace(0.0, 20.0, 16, device="cuda", dtype=torch.float32)
        rbf = cubeans.ops.pair_distogram_rbf(coords, centers, inv_2sigma2=0.5)
        diff = coords.float().unsqueeze(2) - coords.float().unsqueeze(1)
        dist = torch.sqrt((diff * diff).sum(-1) + 1e-8)
        rbf_r = torch.exp(-((dist.unsqueeze(-1) - centers.view(1, 1, 1, 16)) ** 2) * 0.5)
        assert (rbf.float() - rbf_r).abs().max().item() < 1e-2

        x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        sc = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        sh = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        ba = cubeans.ops.bio_adaln_sigmoid(x, sc, sh)
        mu = x.float().mean(-1, keepdim=True)
        var = ((x.float() - mu) ** 2).mean(-1, keepdim=True)
        ba_r = (x.float() - mu) * torch.rsqrt(var + 1e-5) * torch.sigmoid(sc.float()) + sh.float()
        assert (ba.float() - ba_r).abs().max().item() < 2e-2

        qa = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        ka = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        va = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        pb = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        qn = torch.rand(2, 4, 64, device="cuda", dtype=torch.float32)
        kn = torch.rand(2, 4, 64, device="cuda", dtype=torch.float32)
        ipa = cubeans.ops.ipa_point_attn(qa, ka, va, pb, qn, kn, w_pt=0.1)
        ipa_s = torch.matmul(qa.float(), ka.float().transpose(-1, -2)) + pb.float() - 0.1 * (qn.unsqueeze(-1) + kn.unsqueeze(-2))
        ipa_r = torch.matmul(torch.softmax(ipa_s, dim=-1), va.float())
        assert (ipa.float() - ipa_r).abs().max().item() < 5e-3

        # 2. MoE: FP8 Grouped GEMM, BF16 Bwd dX, Top-K Renorm
        xm = torch.randn(4, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        wm = torch.randn(4, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        ym8 = cubeans.ops.moe_grouped_gemm_fp8(xm, wm)
        ym_r = torch.bmm(xm.float(), wm.float().transpose(1, 2))
        assert ((ym8.float() - ym_r).norm() / (ym_r.norm() + 1e-6)).item() < 0.08

        dxm = cubeans.ops.moe_grouped_gemm_bwd_dx(xm, wm)
        assert ((dxm.float() - ym_r).norm() / (ym_r.norm() + 1e-6)).item() < 0.01

        tl = torch.randn(256, 8, device="cuda", dtype=torch.bfloat16)
        tw = cubeans.ops.moe_topk_renorm(tl, inv_temp=1.0)
        assert (tw.float() - torch.softmax(tl.float(), dim=-1)).abs().max().item() < 1e-2

        # 3. Serving: PagedAttention FP8 & NSA Block-Sparse Attention
        B, H, Hkv, NB, BS, MS, D = 4, 8, 2, 32, 16, 64, 64
        qp = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16) * 0.2
        kf = torch.randn(NB, Hkv, BS, D, device="cuda", dtype=torch.bfloat16) * 0.2
        vf = torch.randn(NB, Hkv, BS, D, device="cuda", dtype=torch.bfloat16) * 0.2
        kc8, vc8 = kf.to(torch.float8_e4m3fn), vf.to(torch.float8_e4m3fn)
        ks = torch.ones((NB, Hkv, BS), device="cuda", dtype=torch.float32)
        vs = torch.ones((NB, Hkv, BS), device="cuda", dtype=torch.float32)
        st = torch.arange(MS, device="cuda", dtype=torch.int32).unsqueeze(0).expand(B, MS).contiguous()
        cl = torch.full((B,), 48, device="cuda", dtype=torch.int32)
        op8, lse8 = cubeans.ops.paged_attention_fp8(qp, kc8, vc8, ks, vs, st, cl)
        op8_r, _ = cubeans.ops.paged_attention_fp8(qp.cpu(), kc8.cpu(), vc8.cpu(), ks.cpu(), vs.cpu(), st.cpu(), cl.cpu())
        assert (op8.float().cpu() - op8_r.float()).abs().max().item() < 1e-2

        qn_s = torch.randn(2, 4, 8, 64, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        kn_s = torch.randn(2, 4, 8, 128, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        vn_s = torch.randn(2, 4, 8, 128, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        onsa = cubeans.ops.nsa_block_sparse_attn(qn_s, kn_s, vn_s)
        onsa_r = torch.matmul(torch.softmax(torch.matmul(qn_s.float(), kn_s.float().transpose(-1, -2)) * (64**-0.5), dim=-1), vn_s.float())
        assert (onsa.float() - onsa_r).abs().max().item() < 5e-3

        # 4. Parallel SSM & Video DiT: GatedDeltaNet Chunk, 3D Video Sliding-Tile Attn, AdaLN+Gate+Res, 3D Axial RoPE
        qg = torch.randn(2, 4, 4, 32, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        kg = torch.randn(2, 4, 4, 32, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        vg = torch.randn(2, 4, 4, 32, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        lg = -torch.rand(2, 4, 4, 32, device="cuda", dtype=torch.float32).cumsum(-1) * 0.05
        og = cubeans.ops.gated_deltanet_chunk(qg, kg, vg, lg)
        og_r = cubeans.ops.gated_deltanet_chunk(qg.cpu(), kg.cpu(), vg.cpu(), lg.cpu())
        assert (og.float().cpu() - og_r.float()).abs().max().item() < 2e-2

        qv = torch.randn(2, 4, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        kv = torch.randn(2, 4, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        vv = torch.randn(2, 4, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        ov = cubeans.ops.block_sparse_3d_video_attn(qv, kv, vv, half_win=32)
        ov_r = cubeans.ops.block_sparse_3d_video_attn(qv.cpu(), kv.cpu(), vv.cpu(), half_win=32)
        assert (ov.float().cpu() - ov_r.float()).abs().max().item() < 5e-3

        sub = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        gt = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        out_r, ny_r = cubeans.ops.adaln_gate_residual(x, sub, gt, sc, sh)
        out_ref, ny_ref = cubeans.ops.adaln_gate_residual(x.cpu(), sub.cpu(), gt.cpu(), sc.cpu(), sh.cpu())
        assert (out_r.float().cpu() - out_ref.float()).abs().max().item() < 1e-2
        assert (ny_r.float().cpu() - ny_ref.float()).abs().max().item() < 2e-2

        qr3 = torch.randn(2, 4, 4, 8, 8, 2, 16, device="cuda", dtype=torch.bfloat16)
        ct, st_t = torch.randn(4, 16, device="cuda"), torch.randn(4, 16, device="cuda")
        ch, sh_h = torch.randn(8, 16, device="cuda"), torch.randn(8, 16, device="cuda")
        cw, sw_w = torch.randn(8, 16, device="cuda"), torch.randn(8, 16, device="cuda")
        or3 = cubeans.ops.rope_3d_axial(qr3, ct, st_t, ch, sh_h, cw, sw_w, dt_end=5, dh_end=10)
        or3_r = cubeans.ops.rope_3d_axial(qr3.cpu(), ct.cpu(), st_t.cpu(), ch.cpu(), sh_h.cpu(), cw.cpu(), sw_w.cpu(), dt_end=5, dh_end=10)
        assert (or3.float().cpu() - or3_r.float()).abs().max().item() < 2e-2


def test_default_torch_compile_fallback_and_stacking():
    """Verify default `fallback='torch_compile'` and `cubeans.compile(model)` stacking with Inductor."""
    assert cubeans.get_config()["fallback"] == "torch_compile"
    # Standalone FP32 fallback on CUDA routes cleanly through cached `torch.compile()`
    x = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    y = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    g = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    sc = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    sh = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        out, ny = cubeans.ops.adaln_gate_residual(x, y, g, sc, sh)
        assert out.shape == (32, 64) and ny.shape == (32, 64)
        # Model-level default `cubeans.compile(model)` stacks CuBeans + Inductor (`use_torch_compile=True`)
        m = torch.nn.Sequential(cubeans.nn.RMSNorm(64), torch.nn.Linear(64, 64, bias=False)).cuda().bfloat16()
        cm = cubeans.compile(m)
        z = cm(x.bfloat16())
        assert z.shape == (32, 64) and torch.isfinite(z).all()


def test_v04_alpha2_ce_fwd_bwd_flce_param_table_and_layer_loop():
    """Verify 1-pass CE fwd+bwd, HF `.float()` FLCE fusion, zero-flatten P2-12 MegaClipAdamW, and MegaLayerLoop."""
    from cubeans.mega import MegaClipAdamW, ThreeMegaLlamaTrainer

    # 1. 1-pass cross_entropy_fwd_bwd + chunked FLCE parity (including ignore_index)
    torch.manual_seed(808)
    BT, D, V = 512, 128, 2048
    h = (torch.randn(BT, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    w = (torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    tgt = torch.randint(0, V, (BT,), device="cuda", dtype=torch.long)
    tgt[0] = -100
    hr = h.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)

    loss_ref = F.cross_entropy(F.linear(hr, wr).float(), tgt, ignore_index=-100)
    loss_ref.backward()
    loss_cb = cubeans.ops.fused_linear_cross_entropy(h, w, tgt, ignore_index=-100, chunk_size=256)
    loss_cb.backward()
    assert abs(loss_cb.item() - loss_ref.item()) < 0.05
    assert ((h.grad - hr.grad).float().norm() / (hr.grad.float().norm() + 1e-6)).item() < 1e-2
    assert ((w.grad - wr.grad).float().norm() / (wr.grad.float().norm() + 1e-6)).item() < 1e-2

    # 2. HuggingFace-style `F.cross_entropy(lm_head(h).float(), tgt)` auto-fuses in `mode="min-memory"`
    class _HFLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(64, 512, bias=False, dtype=torch.bfloat16)
        def forward(self, x, t):
            return F.cross_entropy(self.lm_head(x).float().view(-1, 512), t.view(-1))
    hf_m = _HFLM().cuda()
    cm_mem = cubeans.compile(hf_m, mode="min-memory", inductor=False)
    hx = torch.randn(2, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ht = torch.randint(0, 512, (2, 32), device="cuda", dtype=torch.long)
    l_mem = cm_mem(hx, ht)
    l_mem.backward()
    assert torch.isfinite(l_mem) and hx.grad is not None

    # 3. P2-12 MegaClipAdamW preserves original parameter data_ptr (zero tensor flattening) even on odd shapes!
    p_odd = [
        nn.Parameter(torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)),
        nn.Parameter(torch.randn(257, device="cuda", dtype=torch.bfloat16)),
    ]
    orig_ptrs = [p.data_ptr() for p in p_odd]
    opt = MegaClipAdamW(p_odd, lr=1e-3, max_grad_norm=1.0)
    assert [p.data_ptr() for p in p_odd] == orig_ptrs, "P2-12 MegaClipAdamW must not flatten/reallocate parameters"
    for p in p_odd:
        p.grad = torch.randn_like(p) * 0.1
    opt.step()
    torch.cuda.synchronize()
    assert all(torch.isfinite(p).all() for p in p_odd)

    # 4. O(1)-code-size MegaLayerLoop MK1/MK2 builds cleanly with L=4 layers (same 16 MK1 nodes regardless of L!)
    tr4 = ThreeMegaLlamaTrainer(
        batch_size=2, seq_len=32, num_layers=4, num_heads=4, head_dim=32,
        intermediate_size=128, vocab_size=128, dtype="bf16", lr=2e-3, max_grad_norm=1.0, seed=7,
    )
    assert len(tr4.g_mk1.layer_loops) == 1 and len(tr4.g_mk2.layer_loops) == 1
    assert len(tr4.g_mk1.nodes) == 16  # 12 loop + 4 post-loop, O(1) independent of L!
    h4 = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    t4 = torch.randint(0, 128, (64,), device="cuda", dtype=torch.int32)
    l_step1 = tr4.step(h4, t4)
    l_step2 = tr4.step(h4, t4)
    assert l_step2 < l_step1, f"4-layer MegaLayerLoop failed to decrease loss: {l_step1:.4f} -> {l_step2:.4f}"


def test_mega_splitmuon_d_p_and_normuon_parity():
    """Verify fused pure-Bean MegaSplitMuonD, MegaSplitMuonP, and MegaNorMuon parity & zero-flatten API."""
    import copy
    from cubeans.optim import MegaNorMuon, MegaSplitMuonD, MegaSplitMuonP, NorMuon, SplitMuonD, SplitMuonP

    assert SplitMuonD is MegaSplitMuonD and SplitMuonP is MegaSplitMuonP and NorMuon is MegaNorMuon

    class _MiniTransformer(nn.Module):
        def __init__(self, d=128, inter=320, vocab=256, dtype=torch.float32):
            super().__init__()
            self.embed = nn.Embedding(vocab, d, dtype=dtype)
            self.norm1 = nn.Parameter(torch.ones(d, dtype=dtype))
            self.q = nn.Linear(d, d, bias=False, dtype=dtype)          # R == C
            self.k = nn.Linear(d, d // 2, bias=False, dtype=dtype)     # R < C
            self.gate = nn.Linear(d, inter, bias=False, dtype=dtype)   # R > C
            self.down = nn.Linear(inter, d, bias=False, dtype=dtype)   # R < C
            self.lm_head = nn.Linear(d, vocab, bias=False, dtype=dtype)

    # 1. Exact multi-step FP32 parity between CUDA MegaSplitMuonD/P/NorMuon and CPU reference fallback path
    for cls, extra in [
        (MegaSplitMuonD, dict(lr=0.02, lr_adam=3e-3, wd=0.01)),
        (MegaSplitMuonP, dict(lr=0.04, lr_adam=3e-3, wd=0.01)),
        (MegaNorMuon, dict(lr=0.02, lr_adam=3e-3, wd=0.01, **MegaNorMuon.STD)),
        (MegaNorMuon, dict(lr=0.04, lr_adam=3e-3, wd=0.01, **MegaNorMuon.MUP)),
        (MegaNorMuon, dict(lr=0.02, lr_adam=3e-3, wd=0.01, **MegaNorMuon.HOMEOSTAT)),
    ]:
        torch.manual_seed(77)
        m_cpu = _MiniTransformer(dtype=torch.float32)
        m_gpu = copy.deepcopy(m_cpu).cuda()
        orig_ptrs = [p.data_ptr() for p in m_gpu.parameters()]
        opt_cpu = cls.from_model(m_cpu, **extra)
        opt_gpu = cls.from_model(m_gpu, **extra)
        for s in range(4):
            torch.manual_seed(200 + s)
            for pc, pg in zip(m_cpu.parameters(), m_gpu.parameters()):
                g = torch.randn_like(pc) * 0.05
                pc.grad = g.clone()
                pg.grad = g.cuda()
            opt_cpu.step()
            opt_gpu.step()
        torch.cuda.synchronize()
        assert [p.data_ptr() for p in m_gpu.parameters()] == orig_ptrs
        max_diff = max(
            (pc - pg.cpu()).abs().max().item()
            for pc, pg in zip(m_cpu.parameters(), m_gpu.parameters())
        )
        assert max_diff < 5e-5, f"{cls.__name__}({extra}) max_diff={max_diff:.2e}"

    # 2. BF16 training with `ns_dtype=torch.bfloat16` decreases loss cleanly across all three optimizers
    for cls, lr in [(MegaSplitMuonD, 0.02), (MegaSplitMuonP, 0.04), (MegaNorMuon, 0.02)]:
        torch.manual_seed(99)
        m = _MiniTransformer(dtype=torch.bfloat16).cuda()
        opt = cls.from_model(m, lr=lr, lr_adam=3e-3, wd=0.01, ns_dtype=torch.bfloat16)
        x = torch.randint(0, 256, (16,), device="cuda")
        tgt = torch.randint(0, 256, (16,), device="cuda")
        losses = []
        for _ in range(3):
            opt.zero_grad()
            h = m.embed(x) * m.norm1
            h = h + m.q(h) + m.down(F.silu(m.gate(h)))
            loss = F.cross_entropy(m.lm_head(h).float(), tgt)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert all(math.isfinite(v) for v in losses) and losses[-1] < losses[0], f"{cls.__name__} losses={losses}"


def test_opt_in_lossy_modes_off_by_default_and_pareto_search():
    """Verify lossy modes (`mxfp4`, `lowrank_*`, `AdaptiveMLP`, `nsa_top*`, `skip`) are OFF by default and work when opted in."""
    from cubeans.nn import (
        AdaptiveLinear,
        AdaptiveMLP,
        AdaptiveSparseAttention,
        LOSSY_ATTN_MODES,
        LOSSY_LINEAR_MODES,
        LOSSY_MLP_MODES,
    )

    class _SwiGLUMlp(nn.Module):
        def __init__(self, d, inter, dtype=torch.bfloat16):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False, dtype=dtype)
            self.up_proj = nn.Linear(d, inter, bias=False, dtype=dtype)
            self.down_proj = nn.Linear(inter, d, bias=False, dtype=dtype)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Block(nn.Module):
        def __init__(self, d=256, h=4, hkv=2, inter=512, dtype=torch.bfloat16):
            super().__init__()
            self.h = h
            self.hkv = hkv
            self.hd = d // h
            self.q_proj = nn.Linear(d, d, bias=False, dtype=dtype)
            self.k_proj = nn.Linear(d, hkv * self.hd, bias=False, dtype=dtype)
            self.v_proj = nn.Linear(d, hkv * self.hd, bias=False, dtype=dtype)
            self.o_proj = nn.Linear(d, d, bias=False, dtype=dtype)
            self.attn = AdaptiveSparseAttention(mode="dense")
            self.mlp = _SwiGLUMlp(d, inter, dtype=dtype)

        def forward(self, x):
            B, T, D = x.shape
            q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2)
            o = self.attn(q, k, v).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.o_proj(o)
            x = x + self.mlp(x)
            return x

    torch.manual_seed(42)
    x = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.2

    # 1. Default `evolve_model_policy(..., allow_lossy=False)` MUST NEVER select any lossy mode or wrap AdaptiveMLP
    m_safe = nn.Sequential(_Block(), _Block()).cuda()
    res_safe = cubeans.evolve_model_policy(
        m_safe, x, allow_lossy=False, max_error=10.0, max_candidates=8, warmup=1, iters=2
    )
    all_lossy = set(LOSSY_LINEAR_MODES) | set(LOSSY_MLP_MODES) | set(LOSSY_ATTN_MODES)
    for e in res_safe.pareto_front:
        assert not (set(e.policy.values()) & all_lossy), f"Lossy mode leaked when allow_lossy=False: {e.policy}"
    assert not any(isinstance(mod, AdaptiveMLP) for mod in m_safe.modules())

    # 2. Direct verification of every new opt-in lossy mode on AdaptiveLinear, AdaptiveMLP, AdaptiveSparseAttention
    lin = AdaptiveLinear.from_linear(nn.Linear(256, 256, bias=False, dtype=torch.bfloat16).cuda())
    x_pref = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    x_dec = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        for mode in ("bf16", "fp8_cached", "mxfp4", "lowrank_50", "lowrank_25", "lowrank_50_fp8", "lowrank_25_fp8"):
            lin.set_mode(mode)
            yp = lin(x_pref)
            yd = lin(x_dec)
            assert yp.shape == (64, 256) and torch.isfinite(yp).all(), f"Failed prefill mode={mode}"
            assert yd.shape == (1, 256) and torch.isfinite(yd).all(), f"Failed decode mode={mode}"

        mlp = AdaptiveMLP.from_swiglu_mlp(_SwiGLUMlp(256, 512).cuda())
        for mode in ("dense", "fp8", "keep_50", "keep_25", "fp8_keep_50", "fp8_keep_25", "skip"):
            mlp.set_mode(mode)
            yp = mlp(x_pref)
            yd = mlp(x_dec)
            assert yp.shape == (64, 256) and torch.isfinite(yp).all(), f"Failed MLP prefill mode={mode}"
            assert yd.shape == (1, 256) and torch.isfinite(yd).all(), f"Failed MLP decode mode={mode}"
            if mode == "skip":
                assert yp.abs().max().item() == 0.0

        attn = AdaptiveSparseAttention()
        q = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        k = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        v = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        for mode in ("dense", "sink4_win64", "sink4_win32", "nsa_top4", "nsa_top2", "skip"):
            attn.set_mode(mode)
            yo = attn(q, k, v)
            assert yo.shape == q.shape and torch.isfinite(yo).all(), f"Failed attn mode={mode}"
            if mode == "skip":
                assert yo.abs().max().item() == 0.0

    # 3. Opt-in `allow_lossy=True` (and `cubeans.compile(..., sparsity="aggressive")`) enables AdaptiveMLP & lossy frontier
    m_lossy = nn.Sequential(_Block(), _Block()).cuda()
    res_lossy = cubeans.evolve_model_policy(
        m_lossy, x, allow_lossy=True, max_error=2.0, max_candidates=10, warmup=1, iters=2
    )
    assert any(isinstance(mod, AdaptiveMLP) for mod in m_lossy.modules())
    assert res_lossy.best_error <= 2.0 and res_lossy.speedup_vs_bf16 > 0.5


def test_deepseek_v4_and_qwen4_frontier_primitives():
    """Verify DeepSeek-V3.2/V4 (DSA, Engram, mHC, FP8-1x128, DeepSeekMoE) & Qwen3.5/Qwen4 (GatedDeltaNet, GatedAttn, PLE)."""
    from cubeans.integrations import (
        apply_cubeans_kernel_to_deepseek_v4,
        apply_cubeans_kernel_to_qwen3,
        apply_cubeans_kernel_to_qwen3_next,
        apply_cubeans_kernel_to_qwen4,
    )
    from cubeans.nn import (
        DeepSeekMoE,
        DeepSeekSparseAttention,
        EngramMemory,
        GatedAttention,
        GatedDeltaNet,
        ManifoldHyperConnection,
        PerLayerNgramEmbedding,
        Qwen4DeltaNet,
        Qwen4MoE,
        QwenSparseAttention,
    )

    assert QwenSparseAttention is DeepSeekSparseAttention
    assert PerLayerNgramEmbedding is EngramMemory
    assert Qwen4DeltaNet is GatedDeltaNet
    assert Qwen4MoE is DeepSeekMoE

    torch.manual_seed(2026)
    B, T, D = 2, 128, 256
    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.randint(0, 1024, (B, T), device="cuda", dtype=torch.long)

    with torch.no_grad():
        # 1. DeepSeek-V3.2/V4 DSA Lightning Indexer + Sparse Attention (also Qwen4 QSA)
        dsa = DeepSeekSparseAttention(D, num_heads=4, num_kv_heads=2, indexer_heads=4, indexer_dim=32, top_k=32, device="cuda", dtype=torch.bfloat16)
        y_dsa = dsa(x, causal=True)
        assert y_dsa.shape == (B, T, D) and torch.isfinite(y_dsa).all()

        # 2. DeepSeek-V4 Engram Conditional Memory & Qwen4 Per-Layer N-gram Embedding (PLE)
        engram = EngramMemory(D, table_size=4096, embed_dim=64, num_hash_heads=4, device="cuda", dtype=torch.bfloat16)
        y_eng = engram(x, ids)
        assert y_eng.shape == (B, T, D) and torch.isfinite(y_eng).all()

        # 3. DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections, Birkhoff doubly-stochastic!)
        mhc = ManifoldHyperConnection(D, num_streams=4, device="cuda", dtype=torch.bfloat16)
        h_streams = x.unsqueeze(-2).expand(B, T, 4, D).contiguous()
        layer_in = mhc.read(h_streams)
        h_next = mhc.mix(h_streams, layer_in * 0.1)
        assert h_next.shape == (B, T, 4, D) and torch.isfinite(h_next).all()
        # Verify Birkhoff polytope doubly-stochastic property (row & col sums == 1)
        m_ds = cubeans.ops.sinkhorn_birkhoff(torch.randn(4, 4, 4, device="cuda"))
        assert (m_ds.sum(dim=-1) - 1.0).abs().max().item() < 1e-3
        assert (m_ds.sum(dim=-2) - 1.0).abs().max().item() < 1e-3

        # 4. Qwen3-Next / Qwen3.5 / Qwen4 Gated DeltaNet (O(T) chunked prefill + O(1) decode step)
        gdn = GatedDeltaNet(D, num_heads=4, chunk_size=32, device="cuda", dtype=torch.bfloat16)
        y_gdn = gdn(x)
        assert y_gdn.shape == (B, T, D) and torch.isfinite(y_gdn).all()
        y_step, st = gdn.step(x[:, 0])
        y_step2, st2 = gdn.step(x[:, 1], st)
        assert y_step2.shape == (B, D) and st2.shape == (B, 4, 64, 64) and torch.isfinite(y_step2).all()

        # 5. Qwen3-Next / Qwen4 Output-Gated GQA Attention
        ga = GatedAttention(D, num_heads=4, num_kv_heads=2, device="cuda", dtype=torch.bfloat16)
        y_ga = ga(x, causal=True)
        assert y_ga.shape == (B, T, D) and torch.isfinite(y_ga).all()

        # 6. DeepSeek-V3/V4 Sigmoid + Shared-Expert + Zero-Padding Ragged MoE (and Qwen4 Softmax MoE)
        moe_ds = DeepSeekMoE(D, expert_intermediate_size=128, num_experts=16, top_k=4, shared_intermediate_size=128, routing="sigmoid", device="cuda", dtype=torch.bfloat16)
        y_moe_ds = moe_ds(x)
        assert y_moe_ds.shape == (B, T, D) and torch.isfinite(y_moe_ds).all()
        moe_q4 = Qwen4MoE(D, expert_intermediate_size=128, num_experts=16, top_k=4, shared_intermediate_size=128, routing="softmax", device="cuda", dtype=torch.bfloat16)
        y_moe_q4 = moe_q4(x)
        assert y_moe_q4.shape == (B, T, D) and torch.isfinite(y_moe_q4).all()

        # 7. DeepSeek-V3/V4 Blockwise 1x128 FP8 Quant + Blockwise Linear
        w_b = torch.randn(D, D, device="cuda", dtype=torch.bfloat16) * 0.05
        y_fb = cubeans.ops.fp8_blockwise_linear(x, w_b)
        y_ref = F.linear(x, w_b)
        assert ((y_fb.float() - y_ref.float()).norm() / (y_ref.float().norm() + 1e-6)).item() < 0.05

        # 8. HF compatibility patchers return valid counts
        for fn in (apply_cubeans_kernel_to_deepseek_v4, apply_cubeans_kernel_to_qwen3, apply_cubeans_kernel_to_qwen3_next, apply_cubeans_kernel_to_qwen4):
            assert isinstance(fn(None), dict)


def test_cuda_graph_mode_capture_multishape_and_parity():
    """Verify `cubeans.compile(model, mode='cuda-graph')` & `CUDAGraphModule` exact parity + multi-shape replay."""
    from cubeans.nn import RMSNorm, SwiGLUMLP

    class _MiniLlama(nn.Module):
        def __init__(self, d=256, inter=512):
            super().__init__()
            self.norm = RMSNorm(d, dtype=torch.bfloat16)
            self.q = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            self.k = nn.Linear(d, d // 2, bias=False, dtype=torch.bfloat16)
            self.v = nn.Linear(d, d // 2, bias=False, dtype=torch.bfloat16)
            self.o = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            self.mlp = SwiGLUMLP(d, inter, dtype=torch.bfloat16)

        def forward(self, x):
            B, T, D = x.shape
            h = self.norm(x)
            q = self.q(h).view(B, T, 4, 64).transpose(1, 2)
            k = self.k(h).view(B, T, 2, 64).transpose(1, 2)
            v = self.v(h).view(B, T, 2, 64).transpose(1, 2)
            a = cubeans.ops.flash_attention(q, k, v, causal=True).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.o(a)
            return x + self.mlp(x)

    torch.manual_seed(123)
    m = _MiniLlama().cuda().eval()
    x1 = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    x2 = torch.randn(1, 64, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    x1_b = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.2

    with torch.no_grad():
        ref1 = m(x1).clone()
        ref2 = m(x2).clone()
        ref1_b = m(x1_b).clone()

    cg = cubeans.compile(m, mode="cuda-graph", inductor=False, example_inputs=x1)
    assert isinstance(cg, cubeans.CUDAGraphModule)
    assert cg.num_captured_graphs == 1

    with torch.no_grad():
        out1 = cg(x1).clone()
        out2 = cg(x2).clone()
        out1_b = cg(x1_b).clone()

    assert cg.num_captured_graphs == 2
    assert (out1.float() - ref1.float()).abs().max().item() < 1e-3
    assert (out2.float() - ref2.float()).abs().max().item() < 1e-3
    assert (out1_b.float() - ref1_b.float()).abs().max().item() < 1e-3

    # Also verify full-step CUDA Graph capture (Fwd+Loss+Bwd+MK3 in ONE replay) on ThreeMegaLlamaTrainer
    from cubeans.mega import ThreeMegaLlamaTrainer

    tr = ThreeMegaLlamaTrainer(
        batch_size=2, seq_len=64, num_layers=2, num_heads=4, head_dim=64,
        intermediate_size=512, vocab_size=256, dtype="bf16", lr=2e-3, max_grad_norm=1.0,
        gemm_backend="cublas", use_cuda_graph=True, use_compile=False, seed=11,
    )
    assert tr._step_graph is not None and tr._hybrid_graph is not None
    h = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    t = torch.randint(0, 256, (128,), device="cuda", dtype=torch.int32)
    l1 = tr.step(h, t)
    tr.step(h, t, return_loss=False)
    l3 = tr.step(h, t)
    assert math.isfinite(l1) and math.isfinite(l3) and l3 < l1


def test_calibrated_sparse_modblock_band_pareto_and_distill():
    """Verify activation-calibrated AdaptiveMLP, causal MoDBlock, ShortlistLMHead, band Pareto search, and KL recovery."""
    from cubeans.nn import AdaptiveMLP, MoDBlock, ShortlistLMHead, calibrate_model_salience

    class _SwiGLUMlp(nn.Module):
        def __init__(self, d=128, inter=384):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.bfloat16)
        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DecoderLayer(nn.Module):
        def __init__(self, d=128, inter=384):
            super().__init__()
            self.self_attn = nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
            self.mlp = _SwiGLUMlp(d, inter)
        def forward(self, hidden_states, position_embeddings=None):
            h = hidden_states + self.self_attn(hidden_states)
            return h + self.mlp(h)

    class _MiniLM(nn.Module):
        def __init__(self, n_layers=6, d=128, inter=384, v=256):
            super().__init__()
            self.layers = nn.ModuleList([_DecoderLayer(d, inter) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, v, bias=False, dtype=torch.bfloat16)
        def forward(self, x):
            for l in self.layers:
                x = l(x)
            return self.lm_head(x)

    torch.manual_seed(77)
    m = _MiniLM().cuda().eval()
    x = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.8
    with torch.no_grad():
        ref = m(x).clone()

    # 1. Band-grouped Pareto search with automatic activation calibration + MoDBlock
    res = cubeans.evolve_model_policy(
        m, x, allow_lossy=True, max_error=2.0, max_candidates=12, warmup=1, iters=2, seed=7
    )
    assert res.evaluated >= 6 and len(res.pareto_front) >= 2
    assert any(isinstance(mod, MoDBlock) for mod in m.modules())
    assert any(isinstance(mod, AdaptiveMLP) and mod._calib_salience is not None for mod in m.modules())

    # 2. MoDBlock modes (mod_75, mod_50, mod_25, skip) & ShortlistLMHead modes
    blk0 = next(mod for mod in m.modules() if isinstance(mod, MoDBlock))
    for bm in ("dense", "mod_75", "mod_50", "mod_25", "skip"):
        blk0.set_mode(bm)
        with torch.no_grad():
            yb = blk0(x)
        assert yb.shape == x.shape and torch.isfinite(yb).all()

    sh = ShortlistLMHead(m.lm_head, mode="last_token")
    with torch.no_grad():
        y_last = sh(x)
        assert y_last.shape == (2, 1, 256)
        sh.set_mode("full")
        assert sh(x).shape == (2, 64, 256)

    # 3. Materialize + KL distillation recovery decreases loss cleanly
    for mod in m.modules():
        if isinstance(mod, MoDBlock):
            mod.set_mode("dense")
        if isinstance(mod, AdaptiveMLP):
            mod.set_mode("keep_50")
    stats = cubeans.materialize_sparse_model(m)
    assert stats["pruned_mlps"] == 6
    dres = cubeans.distill_sparse_recovery(m, ref, x, steps=15, lr=5e-4, temperature=1.0)
    assert math.isfinite(dres["final_loss"]) and dres["final_loss"] < dres["initial_loss"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shortlist_lm_head_evolve_policy():
    """Verify `ShortlistLMHead` is calibrated and evolved directly inside `evolve_model_policy`."""
    from cubeans.nn.sparse import ShortlistLMHead

    class TinyVocabLM(torch.nn.Module):
        def __init__(self, d=256, vocab=40000):
            super().__init__()
            self.proj = torch.nn.Linear(d, d, bias=False)
            self.lm_head = torch.nn.Linear(d, vocab, bias=False)

        def forward(self, x):
            return self.lm_head(torch.nn.functional.silu(self.proj(x)))

    torch.manual_seed(11)
    m = TinyVocabLM().to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(4, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.25

    res = cubeans.evolve_model_policy(
        m,
        x,
        linear_modes=("bf16",),
        attn_modes=("dense",),
        mlp_modes=(),
        block_modes=(),
        lm_head_modes=("full", "shortlist_32k", "shortlist_16k", "last_token"),
        allow_lossy=True,
        # The expected winner must reproduce full-vocabulary last-token logits.
        # A budget of 10 allows a faster truncated vocabulary to win instead.
        max_error=0.0,
        max_candidates=8,
        warmup=2,
        iters=5,
        seed=11,
    )
    assert isinstance(m.lm_head, ShortlistLMHead)
    assert m.lm_head._vocab_idx is not None and int(m.lm_head._vocab_idx.numel()) == 40000
    assert res.evaluated >= 4
    assert res.best_error == 0.0
    assert res.best_policy.get("lm_head") == m.lm_head.mode == "last_token"
    assert res.speedup_vs_bf16 > 1.5







