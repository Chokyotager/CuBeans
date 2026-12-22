"""Reproducible L2-flushed paired A/B benchmarking against PyTorch, `torch.compile`, Liger, and FlashAttention."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from cubean.bench import l2_flushed_paired_bench
from cubeans import ops
from cubeans.runtime.dispatch import get_hardware_summary


@dataclass
class BenchmarkReport:
    op: str
    dtype: str
    device: str
    arch: str
    shapes: Dict[str, int]
    results: Dict[str, Dict[str, float]] = field(default_factory=dict)
    speedups: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "dtype": self.dtype,
            "device": self.device,
            "arch": self.arch,
            "shapes": dict(self.shapes),
            "results": dict(self.results),
            "speedups": dict(self.speedups),
        }

    def summary(self) -> str:
        lines = [
            f"CuBeans Benchmark | op={self.op} | dtype={self.dtype} | {self.device} ({self.arch}) | shapes={self.shapes}",
            "-" * 88,
            f"{'Implementation':22s} | {'Median (ms)':>11s} | {'IQR (ms)':>9s} | {'Peak Mem (MB)':>13s} | {'CuBeans Speedup':>15s}",
            "-" * 88,
        ]
        for name, m in self.results.items():
            sp = self.speedups.get(name, 1.0)
            sp_str = "baseline" if name == "cubeans" else f"{sp:.3f}x"
            lines.append(
                f"{name:22s} | {m['median_ms']:11.4f} | {m['iqr_ms']:9.4f} | {m['peak_mem_mb']:13.2f} | {sp_str:>15s}"
            )
        return "\n".join(lines)


def _to_dtype(dtype: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "f16": torch.float16, "fp16": torch.float16, "f32": torch.float32, "fp32": torch.float32}[dtype]


def benchmark(
    op: str = "rmsnorm",
    *,
    baselines: Optional[Sequence[str]] = None,
    shapes: Optional[Dict[str, int]] = None,
    dtype: str = "bf16",
    iters: int = 51,
    warmup: int = 10,
    flush_mb: int = 256,
) -> BenchmarkReport:
    """Run an interleaved A/B/B/A L2-flushed benchmark for `op` against requested baselines."""
    if not torch.cuda.is_available():
        raise RuntimeError("cubeans.benchmark requires a CUDA GPU")

    hw = get_hardware_summary()
    tdt = _to_dtype(dtype)
    want = list(baselines) if baselines is not None else ["torch_eager", "torch_compile"]
    cands: Dict[str, Callable[[], Any]] = {}
    eff_shapes: Dict[str, int] = dict(shapes or {})

    if op == "rmsnorm":
        R = int(eff_shapes.setdefault("R", 4096))
        D = int(eff_shapes.setdefault("D", 4096))
        x = torch.randn(R, D, device="cuda", dtype=tdt)
        w = torch.ones(D, device="cuda", dtype=tdt)

        def _eager():
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(tdt)

        cands["cubeans"] = lambda: ops.rmsnorm(x, w, eps=1e-6)
        if "torch_eager" in want:
            cands["torch_eager"] = _eager
        if "torch_compile" in want:
            cands["torch_compile"] = torch.compile(_eager)
        if "liger" in want:
            try:
                from liger_kernel.transformers.rms_norm import LigerRMSNorm
                m = LigerRMSNorm(D, eps=1e-6).to(device="cuda", dtype=tdt)
                cands["liger"] = lambda: m(x)
            except Exception:
                pass

    elif op == "layernorm":
        R = int(eff_shapes.setdefault("R", 4096))
        D = int(eff_shapes.setdefault("D", 4096))
        x = torch.randn(R, D, device="cuda", dtype=tdt)
        w = torch.ones(D, device="cuda", dtype=tdt)
        b = torch.zeros(D, device="cuda", dtype=tdt)
        cands["cubeans"] = lambda: ops.layernorm(x, w, b, eps=1e-5)
        if "torch_eager" in want:
            cands["torch_eager"] = lambda: F.layer_norm(x, (D,), w, b, 1e-5)
        if "torch_compile" in want:
            cands["torch_compile"] = torch.compile(lambda: F.layer_norm(x, (D,), w, b, 1e-5))

    elif op == "swiglu":
        R = int(eff_shapes.setdefault("R", 4096))
        D = int(eff_shapes.setdefault("D", 11008))
        g = torch.randn(R, D, device="cuda", dtype=tdt)
        u = torch.randn(R, D, device="cuda", dtype=tdt)
        cands["cubeans"] = lambda: ops.swiglu(g, u)
        if "torch_eager" in want:
            cands["torch_eager"] = lambda: F.silu(g) * u
        if "torch_compile" in want:
            cands["torch_compile"] = torch.compile(lambda: F.silu(g) * u)

    elif op == "geglu":
        R = int(eff_shapes.setdefault("R", 4096))
        D = int(eff_shapes.setdefault("D", 11008))
        g = torch.randn(R, D, device="cuda", dtype=tdt)
        u = torch.randn(R, D, device="cuda", dtype=tdt)
        cands["cubeans"] = lambda: ops.geglu(g, u)
        if "torch_eager" in want:
            cands["torch_eager"] = lambda: F.gelu(g, approximate="tanh") * u
        if "torch_compile" in want:
            cands["torch_compile"] = torch.compile(lambda: F.gelu(g, approximate="tanh") * u)

    elif op == "rope":
        BH = int(eff_shapes.setdefault("BH", 64))
        T = int(eff_shapes.setdefault("T", 2048))
        D = int(eff_shapes.setdefault("D", 128))
        q = torch.randn(BH, T, D, device="cuda", dtype=tdt)
        cos = torch.randn(T, D // 2, device="cuda", dtype=tdt)
        sin = torch.randn(T, D // 2, device="cuda", dtype=tdt)

        def _eager_rope():
            q1, q2 = q.chunk(2, dim=-1)
            return torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)

        cands["cubeans"] = lambda: ops.rope(q, cos, sin)
        if "torch_eager" in want:
            cands["torch_eager"] = _eager_rope
        if "torch_compile" in want:
            cands["torch_compile"] = torch.compile(_eager_rope)

    elif op == "cross_entropy":
        R = int(eff_shapes.setdefault("R", 2048))
        V = int(eff_shapes.setdefault("V", 32768))
        z = torch.randn(R, V, device="cuda", dtype=tdt)
        t = torch.randint(0, V, (R,), device="cuda", dtype=torch.long)
        cands["cubeans"] = lambda: ops.cross_entropy(z, t)
        if "torch_eager" in want:
            cands["torch_eager"] = lambda: F.cross_entropy(z, t)
        if "liger" in want:
            try:
                from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss
                m = LigerCrossEntropyLoss()
                cands["liger"] = lambda: m(z, t)
            except Exception:
                pass

    elif op == "flash_attention":
        B = int(eff_shapes.setdefault("B", 2))
        H = int(eff_shapes.setdefault("H", 32))
        H_kv = int(eff_shapes.setdefault("H_kv", 8))
        N = int(eff_shapes.setdefault("N", 2048))
        D = int(eff_shapes.setdefault("D", 128))
        causal = bool(eff_shapes.get("causal", 1))
        q = torch.randn(B, H, N, D, device="cuda", dtype=tdt)
        k = torch.randn(B, H_kv, N, D, device="cuda", dtype=tdt)
        v = torch.randn(B, H_kv, N, D, device="cuda", dtype=tdt)
        gqa = H // H_kv
        cands["cubeans"] = lambda: ops.flash_attention(q, k, v, causal=causal)
        if "torch_eager" in want or "torch_sdpa" in want:
            cands["torch_sdpa"] = lambda: F.scaled_dot_product_attention(
                q, k.repeat_interleave(gqa, dim=1), v.repeat_interleave(gqa, dim=1), is_causal=causal
            )
        if "flash_attn" in want:
            try:
                import flash_attn
                qf, kf, vf = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
                cands["flash_attn"] = lambda: flash_attn.flash_attn_func(qf, kf, vf, causal=causal)
            except Exception:
                pass

    else:
        raise ValueError(
            f"Unknown benchmark op {op!r}; supported: rmsnorm, layernorm, swiglu, geglu, rope, cross_entropy, flash_attention"
        )

    raw = l2_flushed_paired_bench(cands, iters=iters, warmup=warmup, flush_mb=flush_mb)
    cb_ms = raw["cubeans"]["median_ms"]
    speedups = {name: round(m["median_ms"] / max(cb_ms, 1e-9), 4) for name, m in raw.items()}

    return BenchmarkReport(
        op=op,
        dtype=dtype,
        device=hw.device_name,
        arch=hw.arch,
        shapes=eff_shapes,
        results=raw,
        speedups=speedups,
    )


__all__ = ["BenchmarkReport", "benchmark"]
