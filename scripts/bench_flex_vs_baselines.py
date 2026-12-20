#!/usr/bin/env python3
"""CuBean × Bean Generalized FlexAttention vs PyTorch `flex_attention` (Triton) & FlashAttention v2.8.3.post2.

100% Fair, L2-Flushed (>=2.5x L2) Interleaved A/B/B/A Benchmark & FP64 Accuracy Audit on BOTH GPUs!

Usage:
  # 1. Measure baselines (PyTorch torch.compile(flex_attention) + flash-attn 2.8.3.post2) on both GPUs:
  PYTHONPATH=.../scratch/fa_latest /home/hilbert/miniconda3/envs/distogram/bin/python3 \
      scripts/bench_flex_vs_baselines.py --baselines-only

  # 2. Full 51-iter shootout of evolved CuBean checkpoints vs baselines on BOTH GPUs:
  PYTHONPATH=.../scratch/fa_latest /home/hilbert/miniconda3/envs/distogram/bin/python3 \
      scripts/bench_flex_vs_baselines.py --eval-specs spec1.json spec2.json ...
"""

from __future__ import annotations
import argparse
import ctypes
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

try:
    import flash_attn
    from flash_attn import flash_attn_func
    HAS_FA2 = True
    FA2_VER = getattr(flash_attn, "__version__", "unknown")
except Exception:
    HAS_FA2 = False
    FA2_VER = "N/A"

REPO_ROOT = Path(__file__).resolve().parent.parent


def exact_active_pairs(mode: str, Nq: int, Nkv: int, window: int, sinks: int) -> int:
    tot = 0
    for q in range(Nq):
        if mode == "full":
            tot += Nkv
        elif mode in ("causal", "alibi") or (mode in ("sw", "softcap_sw") and window <= 0):
            tot += min(q + 1, Nkv)
        elif mode in ("sw", "softcap_sw"):
            hi = min(q + 1, Nkv)
            lo = max(0, q - window + 1)
            if hi > lo:
                tot += (hi - lo)
        elif mode == "sink_sw":
            hi = min(q + 1, Nkv)
            win_lo = max(0, q - window + 1)
            sink_hi = min(sinks, hi)
            if win_lo <= sink_hi:
                tot += hi
            else:
                tot += sink_hi + max(0, hi - win_lo)
    return tot


def exact_flops(mode: str, B: int, Hq: int, Nq: int, Nkv: int, D: int, window: int, sinks: int) -> float:
    return 4.0 * B * Hq * exact_active_pairs(mode, Nq, Nkv, window, sinks) * D


def alibi_slopes_tensor(Hq: int, device: torch.device) -> torch.Tensor:
    p2 = 1
    while (p2 << 1) <= Hq:
        p2 <<= 1
    slopes = []
    for h in range(Hq):
        if h < p2:
            slopes.append(2.0 ** (-8.0 * (h + 1) / p2))
        else:
            slopes.append(2.0 ** (-4.0 * (2 * (h - p2) + 1) / p2))
    return torch.tensor(slopes, dtype=torch.float32, device=device)


class L2Flusher:
    def __init__(self, device: torch.device):
        props = torch.cuda.get_device_properties(device)
        l2_bytes = props.L2_cache_size
        n_bytes = max(int(l2_bytes * 2.5), 64 * 1024 * 1024)
        self.buf = torch.empty(n_bytes // 4, dtype=torch.int32, device=device)
        self.seed = 1

    def flush(self):
        self.seed = (self.seed * 1664525 + 1013904223) & 0x7FFFFFFF
        self.buf.bitwise_xor_(self.seed)


def paired_ab_benchmark(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    flusher: L2Flusher,
    warmup: int = 10,
    iters: int = 51,
) -> Tuple[float, float, float]:
    """Interleaved A/B/B/A paired CUDA-event timing with >=2.5x L2 flush before EVERY launch."""
    for _ in range(warmup):
        flusher.flush()
        fn_a()
        flusher.flush()
        fn_b()
    torch.cuda.synchronize()

    a_times: List[float] = []
    b_times: List[float] = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    for i in range(iters):
        order = (0, 1) if (i % 2 == 0) else (1, 0)
        for which in order:
            flusher.flush()
            ev0.record()
            if which == 0:
                fn_a()
            else:
                fn_b()
            ev1.record()
            ev1.synchronize()
            dt = ev0.elapsed_time(ev1)
            if which == 0:
                a_times.append(dt)
            else:
                b_times.append(dt)

    med_a = statistics.median(a_times)
    med_b = statistics.median(b_times)
    # Paired per-iteration median speedup ratio (drift-proof!)
    ratios = [b / max(a, 1e-9) for a, b in zip(a_times, b_times)]
    med_ratio = statistics.median(ratios)
    return med_a, med_b, med_ratio


def solo_benchmark(fn: Callable[[], Any], flusher: L2Flusher, warmup: int = 10, iters: int = 31) -> float:
    for _ in range(warmup):
        flusher.flush()
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        flusher.flush()
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1))
    return statistics.median(times)


def build_flex_pytorch_runner(
    mode: str, B: int, Hq: int, Hkv: int, Nq: int, Nkv: int,
    window: int, sinks: int, softcap: float, device: torch.device,
):
    """Build compiled PyTorch `flex_attention` (Triton) callable + block_mask for exact workload."""
    torch._dynamo.reset()
    compiled_flex = torch.compile(flex_attention)
    enable_gqa = (Hq != Hkv)

    block_mask = None
    score_mod = None

    if mode == "full":
        pass
    elif mode == "causal":
        def mask_mod(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=Nq, KV_LEN=Nkv, device=device)
    elif mode == "sw":
        W = window
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < W)
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=Nq, KV_LEN=Nkv, device=device)
    elif mode == "softcap_sw":
        W = window
        cap = float(softcap)
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < W)
        def smod(score, b, h, q_idx, kv_idx):
            return cap * torch.tanh(score / cap)
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=Nq, KV_LEN=Nkv, device=device)
        score_mod = smod
    elif mode == "alibi":
        slopes = alibi_slopes_tensor(Hq, device)
        def mask_mod(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx
        def smod(score, b, h, q_idx, kv_idx):
            return score - slopes[h] * (q_idx - kv_idx)
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=Nq, KV_LEN=Nkv, device=device)
        score_mod = smod
    elif mode == "sink_sw":
        W = window
        S = sinks
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((kv_idx < S) | ((q_idx - kv_idx) < W))
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=Nq, KV_LEN=Nkv, device=device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    def run(q, k, v):
        return compiled_flex(q, k, v, score_mod=score_mod, block_mask=block_mask, enable_gqa=enable_gqa)
    return run


def build_fa2_runner(mode: str, Hq: int, window: int, softcap: float, device: torch.device):
    """Build FlashAttention v2.8.3.post2 runner when supported (returns None for sink_sw!)."""
    if not HAS_FA2 or mode == "sink_sw":
        return None
    slopes = alibi_slopes_tensor(Hq, device) if mode == "alibi" else None
    win = (window - 1, 0) if (mode in ("sw", "softcap_sw") and window > 0) else (-1, -1)
    causal = (mode != "full")
    cap = float(softcap) if mode == "softcap_sw" else 0.0

    def run(q_bnhd, k_bnhd, v_bnhd):
        return flash_attn_func(
            q_bnhd, k_bnhd, v_bnhd,
            dropout_p=0.0, causal=causal,
            window_size=win, softcap=cap, alibi_slopes=slopes,
        )
    return run


def fp64_ref_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    mode: str, window: int, sinks: int, softcap: float,
) -> torch.Tensor:
    """Exact independent PyTorch FP64 reference on [B, Hq, Nq, D] & [B, Hkv, Nkv, D]."""
    B, Hq, Nq, D = q.shape
    _, Hkv, Nkv, _ = k.shape
    gqa = Hq // Hkv
    qf = q.to(torch.float64)
    kf = k.repeat_interleave(gqa, dim=1).to(torch.float64)
    vf = v.repeat_interleave(gqa, dim=1).to(torch.float64)
    scale = 1.0 / math.sqrt(D)
    s = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    q_idx = torch.arange(Nq, device=q.device)[:, None]
    kv_idx = torch.arange(Nkv, device=q.device)[None, :]

    if mode == "softcap_sw":
        s = float(softcap) * torch.tanh(s / float(softcap))
    elif mode == "alibi":
        slopes = alibi_slopes_tensor(Hq, q.device).to(torch.float64)[None, :, None, None]
        s = s - slopes * (q_idx - kv_idx).to(torch.float64)[None, None, :, :]

    if mode == "full":
        mask = torch.ones((Nq, Nkv), dtype=torch.bool, device=q.device)
    elif mode in ("causal", "alibi"):
        mask = kv_idx <= q_idx
    elif mode in ("sw", "softcap_sw"):
        mask = (kv_idx <= q_idx) & ((q_idx - kv_idx) < window) if window > 0 else (kv_idx <= q_idx)
    elif mode == "sink_sw":
        mask = (kv_idx <= q_idx) & ((kv_idx < sinks) | ((q_idx - kv_idx) < window))
    else:
        raise ValueError(mode)

    s = s.masked_fill(~mask[None, None, :, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    p = torch.nan_to_num(p, nan=0.0)
    return torch.matmul(p, vf).to(torch.float32)


_FLEX_LIB = None


def get_cubean_flex_lib():
    global _FLEX_LIB
    if _FLEX_LIB is None:
        so_path = REPO_ROOT / "build" / "libbench_flex_nvrtc.so"
        lib = ctypes.CDLL(str(so_path))
        lib.launch_cubean_flex_kernel.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_cubean_flex_kernel.restype = ctypes.c_int
        _FLEX_LIB = lib
    return _FLEX_LIB


FLAGSHIP_WORKLOADS = [
    # (name, mode, dtype, B, Hq, Hkv, Nq, Nkv, D, window, sinks, softcap)
    ("softcap_sw_bf16_d128", "softcap_sw", "bf16", 1, 16, 4, 4096, 4096, 128, 1024, 64, 50.0),
    ("sink_sw_fp16_d128",    "sink_sw",    "fp16", 1, 16, 4, 4096, 4096, 128, 1024, 64, 50.0),
    ("alibi_bf16_d128",      "alibi",      "bf16", 1, 16, 4, 4096, 4096, 128, 1024, 64, 50.0),
    ("sw_fp16_d128",         "sw",         "fp16", 1, 16, 4, 4096, 4096, 128, 512,  64, 50.0),
    ("softcap_sw_bf16_d64",  "softcap_sw", "bf16", 1, 16, 4, 4096, 4096, 64,  1024, 64, 50.0),
    ("cross_causal_bf16_d128","causal",    "bf16", 1, 16, 4, 2048, 4096, 128, 1024, 64, 50.0),
]


def run_baselines(gpus: List[int]) -> None:
    print(f"PyTorch {torch.__version__} | FlashAttention {FA2_VER}")
    for dev_id in gpus:
        torch.cuda.set_device(dev_id)
        dev = torch.device(f"cuda:{dev_id}")
        props = torch.cuda.get_device_properties(dev_id)
        flusher = L2Flusher(dev)
        print("\n" + "=" * 96)
        print(f" GPU {dev_id}: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, L2={props.L2_cache_size//1048576}MB)")
        print("=" * 96)
        print(f"{'Workload':24s} | {'PyTorch flex_attn (Triton)':26s} | {'FlashAttn ' + FA2_VER:26s}")
        print("-" * 96)
        for name, mode, dt_s, B, Hq, Hkv, Nq, Nkv, D, W, S, cap in FLAGSHIP_WORKLOADS:
            dt = torch.bfloat16 if dt_s == "bf16" else torch.float16
            flops = exact_flops(mode, B, Hq, Nq, Nkv, D, W, S)
            q = torch.randn((B, Hq, Nq, D), dtype=dt, device=dev) * 0.5
            k = torch.randn((B, Hkv, Nkv, D), dtype=dt, device=dev) * 0.5
            v = torch.randn((B, Hkv, Nkv, D), dtype=dt, device=dev) * 0.5

            flex_fn = build_flex_pytorch_runner(mode, B, Hq, Hkv, Nq, Nkv, W, S, cap, dev)
            # Trigger Triton compilation before timing
            _ = flex_fn(q, k, v)
            torch.cuda.synchronize()
            flex_ms = solo_benchmark(lambda: flex_fn(q, k, v), flusher, warmup=8, iters=25)
            flex_tf = flops / (flex_ms * 1e9)

            fa_fn = build_fa2_runner(mode, Hq, W, cap, dev)
            if fa_fn is not None and Nq == Nkv:
                qb = q.transpose(1, 2).contiguous()
                kb = k.transpose(1, 2).contiguous()
                vb = v.transpose(1, 2).contiguous()
                _ = fa_fn(qb, kb, vb)
                torch.cuda.synchronize()
                fa_ms = solo_benchmark(lambda: fa_fn(qb, kb, vb), flusher, warmup=8, iters=25)
                fa_tf = flops / (fa_ms * 1e9)
                fa_str = f"{fa_ms:6.3f} ms ({fa_tf:6.2f} TF)"
            elif fa_fn is not None and Nq != Nkv:
                # Note: FA2 causal with Nq != Nkv is bottom-right aligned, unlike FlexAttention top-left!
                fa_str = "N/A (bottom-right causal)"
            else:
                fa_str = "N/A (unsupported in FA2)"

            print(f"{name:24s} | {flex_ms:6.3f} ms ({flex_tf:6.2f} TF)     | {fa_str:26s}")
            sys.stdout.flush()


def eval_checkpoint_on_gpu(json_path: Path, dev_id: int, iters: int = 51) -> Dict[str, Any]:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    cu_path = json_path.with_suffix(".cu")
    mode = meta["mode"]
    dt_s = meta["dtype"]
    B, Hq, Hkv = int(meta["B"]), int(meta["Hq"]), int(meta["Hkv"])
    Nq, Nkv, D = int(meta["Nq"]), int(meta["Nkv"]), int(meta["D"])
    W, S, cap = int(meta["window"]), int(meta["sinks"]), float(meta["softcap"])
    br, thr, smem, mr = int(meta["Br"]), int(meta["threads"]), int(meta["smem_bytes"]), int(meta["max_regs"])
    dt = torch.bfloat16 if dt_s == "bf16" else torch.float16

    torch.cuda.set_device(dev_id)
    dev = torch.device(f"cuda:{dev_id}")
    flusher = L2Flusher(dev)
    lib = get_cubean_flex_lib()
    cu_b = str(cu_path.resolve()).encode("utf-8")
    kn_b = b"cubean_evolved_flex_ada"
    scale = 1.0 / math.sqrt(D)

    def launch_cb(q_t, k_t, v_t, o_t, nq_v, nkv_v, w_v, s_v):
        st = torch.cuda.current_stream(dev).cuda_stream
        rc = lib.launch_cubean_flex_kernel(
            cu_b, kn_b, dev_id, br, thr, smem, mr,
            ctypes.c_void_p(q_t.data_ptr()),
            ctypes.c_void_p(k_t.data_ptr()),
            ctypes.c_void_p(v_t.data_ptr()),
            ctypes.c_void_p(o_t.data_ptr()),
            B, Hq, Hkv, nq_v, nkv_v,
            ctypes.c_float(scale), w_v, s_v, ctypes.c_float(cap),
            ctypes.c_void_p(st),
        )
        if rc != 0:
            raise RuntimeError(f"CuBean kernel launch failed with rc={rc}")

    # 1. Independent PyTorch FP64 accuracy check on prime non-divisible (277) + aligned (512)
    max_err_fp64 = 0.0
    for vNq, vNkv, vW, vS in ((512, 512 if Nq == Nkv else 384, min(W, 96), min(S, 32)),
                              (277, 277 if Nq == Nkv else 313, min(W, 73), min(S, 19))):
        torch.manual_seed(42 + vNq)
        vq = torch.randn((B, Hq, vNq, D), dtype=dt, device=dev) * 0.5
        vk = torch.randn((B, Hkv, vNkv, D), dtype=dt, device=dev) * 0.5
        vv = torch.randn((B, Hkv, vNkv, D), dtype=dt, device=dev) * 0.5
        vo = torch.empty_like(vq)
        launch_cb(vq, vk, vv, vo, vNq, vNkv, vW, vS)
        torch.cuda.synchronize()
        vref = fp64_ref_attention(vq, vk, vv, mode, vW, vS, cap)
        err = (vo.to(torch.float32) - vref).abs().max().item()
        max_err_fp64 = max(max_err_fp64, err)

    # 2. Full benchmark shape timing
    torch.manual_seed(2026)
    q = torch.randn((B, Hq, Nq, D), dtype=dt, device=dev) * 0.5
    k = torch.randn((B, Hkv, Nkv, D), dtype=dt, device=dev) * 0.5
    v = torch.randn((B, Hkv, Nkv, D), dtype=dt, device=dev) * 0.5
    o = torch.empty_like(q)
    flops = exact_flops(mode, B, Hq, Nq, Nkv, D, W, S)

    flex_fn = build_flex_pytorch_runner(mode, B, Hq, Hkv, Nq, Nkv, W, S, cap, dev)
    o_flex = flex_fn(q, k, v)
    launch_cb(q, k, v, o, Nq, Nkv, W, S)
    torch.cuda.synchronize()
    diff_vs_flex = (o.to(torch.float32) - o_flex.to(torch.float32)).abs().max().item()

    cb_ms_f, flex_ms, sp_flex = paired_ab_benchmark(
        lambda: launch_cb(q, k, v, o, Nq, Nkv, W, S),
        lambda: flex_fn(q, k, v),
        flusher, warmup=10, iters=iters,
    )

    fa_ms, sp_fa, diff_vs_fa = None, None, None
    fa_fn = build_fa2_runner(mode, Hq, W, cap, dev)
    if fa_fn is not None and Nq == Nkv:
        qb = q.transpose(1, 2).contiguous()
        kb = k.transpose(1, 2).contiguous()
        vb = v.transpose(1, 2).contiguous()
        o_fa = fa_fn(qb, kb, vb).transpose(1, 2).contiguous()
        torch.cuda.synchronize()
        diff_vs_fa = (o.to(torch.float32) - o_fa.to(torch.float32)).abs().max().item()
        cb_ms_fa, fa_ms, sp_fa = paired_ab_benchmark(
            lambda: launch_cb(q, k, v, o, Nq, Nkv, W, S),
            lambda: fa_fn(qb, kb, vb),
            flusher, warmup=10, iters=iters,
        )
        cb_ms = min(cb_ms_f, cb_ms_fa)
    else:
        cb_ms = cb_ms_f

    return {
        "json": str(json_path),
        "gpu": torch.cuda.get_device_properties(dev_id).name,
        "mode": mode, "dtype": dt_s, "Hq": Hq, "Hkv": Hkv, "Nq": Nq, "Nkv": Nkv, "D": D,
        "window": W, "sinks": S, "softcap": cap,
        "cubean_ms": cb_ms_f,
        "cubean_tf": flops / (cb_ms_f * 1e9),
        "flex_ms": flex_ms,
        "flex_tf": flops / (flex_ms * 1e9),
        "speedup_vs_flex": sp_flex,
        "fa2_ms": fa_ms,
        "fa2_tf": (flops / (fa_ms * 1e9)) if fa_ms else None,
        "speedup_vs_fa2": sp_fa,
        "max_err_fp64": max_err_fp64,
        "diff_vs_flex": diff_vs_flex,
        "diff_vs_fa2": diff_vs_fa,
        "genome": meta["genome_summary"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--iters", type=int, default=51)
    ap.add_argument("--eval-jsons", nargs="*", default=[])
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if args.baselines_only:
        run_baselines(gpus)
        return 0

    results = []
    for dev_id in gpus:
        props = torch.cuda.get_device_properties(dev_id)
        print("\n" + "=" * 110)
        print(f" 51-Iter L2-Flushed Paired A/B Shootout — GPU {dev_id}: {props.name}")
        print("=" * 110)
        for jp in args.eval_jsons:
            r = eval_checkpoint_on_gpu(Path(jp), dev_id, iters=args.iters)
            results.append(r)
            fa_s = f"{r['fa2_ms']:6.3f}ms ({r['fa2_tf']:6.2f}TF, {r['speedup_vs_fa2']:.3f}x)" if r["fa2_ms"] else "N/A"
            print(
                f"{Path(jp).stem:34s} | CB {r['cubean_ms']:6.3f}ms ({r['cubean_tf']:6.2f}TF) | "
                f"Flex {r['flex_ms']:6.3f}ms ({r['speedup_vs_flex']:.3f}x) | "
                f"FA2 {fa_s:28s} | err64={r['max_err_fp64']:.1e}"
            )
            sys.stdout.flush()

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
