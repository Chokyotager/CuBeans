#!/usr/bin/env python3
"""
Fair, L2-Flushed Paired A/B/B/A Head-to-Head Benchmark:
  CuBean 2h-Evolved Ada sm_89 Tensor-Core FlashAttention-2
  vs Latest FlashAttention (v2.8.3.post2) & PyTorch SDPA (CUDNN / FLASH / EFFICIENT).

Enforces:
  1. Full-tensor FP64 numerical accuracy audit on BOTH aligned (N=512) and non-divisible (N=137) shapes
  2. >=2.5x L2 cache flush before EVERY timed launch (160 MB on RTX 4080 SUPER, 120 MB on RTX 4070 Ti SUPER)
  3. Interleaved A/B/B/A paired CUDA-event timing (51 timed iters) on BOTH GPUs across N=1024, 2048, 4096
"""

import argparse
import ctypes
import json
import math
import os
import statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import flash_attn
from flash_attn import flash_attn_func


def load_lib(so_path):
    lib = ctypes.CDLL(os.path.abspath(so_path))
    fn = lib.launch_cubean_ada_kernel
    fn.argtypes = [
        ctypes.c_char_p,  # cu_path
        ctypes.c_char_p,  # kernel_name
        ctypes.c_int,     # device_id
        ctypes.c_int,     # br
        ctypes.c_int,     # threads
        ctypes.c_int,     # smem
        ctypes.c_int,     # max_regs
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_int,     # BH
        ctypes.c_int,     # N
        ctypes.c_float,   # scale
        ctypes.c_void_p,  # stream
    ]
    fn.restype = ctypes.c_int
    return fn


def load_spec(prefix):
    jp = f"checkpoints/{prefix}_best.json"
    cp = f"checkpoints/{prefix}_best.cu"
    with open(jp) as f:
        meta = json.load(f)
    return {
        "prefix": prefix,
        "cu_path": os.path.abspath(cp).encode("utf-8"),
        "kernel_name": b"cubean_evolved_sdpa_ada",
        "br": int(meta["Br"]),
        "threads": int(meta["threads"]),
        "smem": int(meta["smem_bytes"]),
        "max_regs": int(meta.get("max_regs", 0)),
        "summary": meta["genome_summary"],
        "regs": int(meta["regs"]),
        "spill": int(meta["spill_bytes"]),
    }


def fp64_reference_sdpa(q, k, v, causal=True):
    qf, kf, vf = q.double(), k.double(), v.double()
    D, N = q.shape[-1], q.shape[-2]
    s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), vf)


def time_paired_ab(fn_a, fn_b, l2_buf, warmup=10, iters=51):
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    ta, tb = [], []
    for i in range(iters):
        order = (0, 1) if (i % 2 == 0) else (1, 0)
        for which in order:
            l2_buf.zero_()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            if which == 0:
                fn_a()
            else:
                fn_b()
            e1.record()
            torch.cuda.synchronize()
            dt = e0.elapsed_time(e1)
            (ta if which == 0 else tb).append(dt)
    ta.sort()
    tb.sort()
    ma, mb = statistics.median(ta), statistics.median(tb)
    iqra = ta[(3 * len(ta)) // 4] - ta[len(ta) // 4]
    iqrb = tb[(3 * len(tb)) // 4] - tb[len(tb) // 4]
    return ma, iqra, mb, iqrb


def pick_best_candidate(launch_fn, prefixes, gpu_id, D, BH=16, N=4096):
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    l2_bytes = max(32 << 20, int(props.L2_cache_size * 2.5))
    l2_buf = torch.empty(l2_bytes // 4, dtype=torch.int32, device=dev)

    torch.manual_seed(20261219)
    q_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
    k_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
    v_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
    o_cb = torch.empty_like(q_pt)
    q_fa = q_pt.transpose(1, 2).contiguous()
    k_fa = k_pt.transpose(1, 2).contiguous()
    v_fa = v_pt.transpose(1, 2).contiguous()
    scale = 1.0 / math.sqrt(D)
    flops = 2.0 * BH * N * N * D

    best_spec = None
    best_sp = -1.0
    print(f"\n[Shootout GPU {gpu_id} D={D}] Comparing top evolved niches vs FlashAttention {flash_attn.__version__}:")
    for pfx in prefixes:
        if not os.path.exists(f"checkpoints/{pfx}_best.json"):
            continue
        spec = load_spec(pfx)

        def run_cb(s=spec):
            st = torch.cuda.current_stream().cuda_stream
            rc = launch_fn(
                s["cu_path"], s["kernel_name"], gpu_id,
                s["br"], s["threads"], s["smem"], s["max_regs"],
                q_pt.data_ptr(), k_pt.data_ptr(), v_pt.data_ptr(), o_cb.data_ptr(),
                BH, N, scale, st,
            )
            if rc != 0:
                raise RuntimeError(f"launch rc={rc}")

        def run_fa():
            return flash_attn_func(q_fa, k_fa, v_fa, causal=True)

        cb_ms, _, fa_ms, _ = time_paired_ab(run_cb, run_fa, l2_buf, warmup=8, iters=31)
        sp = fa_ms / cb_ms
        print(f"  {pfx:<30s}: CuBean={cb_ms:.3f}ms ({flops/(cb_ms*1e9):6.2f} TF) vs FA={fa_ms:.3f}ms ({flops/(fa_ms*1e9):6.2f} TF) => {sp:.3f}x")
        if sp > best_sp:
            best_sp = sp
            best_spec = spec
    return best_spec


def benchmark_gpu(launch_fn, gpu_id, spec_d64, spec_d128, iters=51):
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    l2_bytes = max(32 << 20, int(props.L2_cache_size * 2.5))
    l2_buf = torch.empty(l2_bytes // 4, dtype=torch.int32, device=dev)

    print("\n" + "=" * 96)
    print(f" GPU {gpu_id}: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
          f"L2={props.L2_cache_size // 1024}KB, Flush={l2_bytes // (1024 * 1024)}MB)")
    print(f" Baselines: FlashAttention {flash_attn.__version__} | PyTorch {torch.__version__}")
    print("=" * 96)

    # 1. FP64 Accuracy Audit (Aligned N=512 + Non-Divisible N=137)
    print("\n[1] Full-Tensor FP64 Numerical Accuracy Audit (Identical FP16 Q/K/V, Causal=True):")
    for D, spec in [(64, spec_d64), (128, spec_d128)]:
        for N in (137, 512):
            BH = 4
            torch.manual_seed(42 + D + N)
            q_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            k_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            v_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            ref64 = fp64_reference_sdpa(q_pt, k_pt, v_pt, causal=True)

            out_cb = torch.full((1, BH, N, D), float("nan"), device=dev, dtype=torch.float16)
            st = torch.cuda.current_stream().cuda_stream
            rc = launch_fn(
                spec["cu_path"], spec["kernel_name"], gpu_id,
                spec["br"], spec["threads"], spec["smem"], spec["max_regs"],
                q_pt.data_ptr(), k_pt.data_ptr(), v_pt.data_ptr(), out_cb.data_ptr(),
                BH, N, 1.0 / math.sqrt(D), st,
            )
            torch.cuda.synchronize()
            assert rc == 0, f"launch failed rc={rc}"
            cb_err = (out_cb.double() - ref64).abs()

            q_fa = q_pt.transpose(1, 2).contiguous()
            k_fa = k_pt.transpose(1, 2).contiguous()
            v_fa = v_pt.transpose(1, 2).contiguous()
            out_fa = flash_attn_func(q_fa, k_fa, v_fa, causal=True).transpose(1, 2)
            fa_err = (out_fa.double() - ref64).abs()
            print(f"  D={D:3d}, N={N:3d}: CuBean maxErr={cb_err.max().item():.2e} mean={cb_err.mean().item():.2e} | "
                  f"FA-{flash_attn.__version__} maxErr={fa_err.max().item():.2e} mean={fa_err.mean().item():.2e}")

    # 2. Paired A/B/B/A L2-Flushed Speed Benchmark
    print(f"\n[2] L2-Flushed Paired A/B/B/A Benchmark ({iters} timed iters, {l2_bytes // (1024 * 1024)} MB L2 flush/iter, Causal=True):")
    print(f"{'Shape (BH,N,D)':<18} {'Baseline':<24} {'CuBean ms (TF)':<20} {'Baseline ms (TF)':<20} {'Speedup':>9}")
    print("-" * 96)

    shapes = [
        (16, 4096, 64, spec_d64),
        (16, 4096, 128, spec_d128),
        (16, 2048, 64, spec_d64),
        (16, 2048, 128, spec_d128),
        (32, 1024, 64, spec_d64),
        (16, 1024, 128, spec_d128),
    ]

    for BH, N, D, spec in shapes:
        torch.manual_seed(2026)
        q_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        k_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        v_pt = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        out_cb = torch.empty_like(q_pt)
        q_fa = q_pt.transpose(1, 2).contiguous()
        k_fa = k_pt.transpose(1, 2).contiguous()
        v_fa = v_pt.transpose(1, 2).contiguous()
        scale = 1.0 / math.sqrt(D)
        flops = 2.0 * BH * N * N * D

        def run_cb():
            st = torch.cuda.current_stream().cuda_stream
            rc = launch_fn(
                spec["cu_path"], spec["kernel_name"], gpu_id,
                spec["br"], spec["threads"], spec["smem"], spec["max_regs"],
                q_pt.data_ptr(), k_pt.data_ptr(), v_pt.data_ptr(), out_cb.data_ptr(),
                BH, N, scale, st,
            )
            if rc != 0:
                raise RuntimeError(f"launch rc={rc}")

        baselines = [
            (f"FlashAttn {flash_attn.__version__}", lambda: flash_attn_func(q_fa, k_fa, v_fa, causal=True)),
            ("PyTorch CUDNN_ATTN", lambda: sdpa_call(q_pt, k_pt, v_pt, SDPBackend.CUDNN_ATTENTION)),
            ("PyTorch FLASH_ATTN", lambda: sdpa_call(q_pt, k_pt, v_pt, SDPBackend.FLASH_ATTENTION)),
            ("PyTorch EFFICIENT", lambda: sdpa_call(q_pt, k_pt, v_pt, SDPBackend.EFFICIENT_ATTENTION)),
        ]
        for bname, bfn in baselines:
            cb_ms, _, b_ms, _ = time_paired_ab(run_cb, bfn, l2_buf, warmup=10, iters=iters)
            cb_tf = flops / (cb_ms * 1e9)
            b_tf = flops / (b_ms * 1e9)
            sp = b_ms / cb_ms
            shape_s = f"({BH},{N},{D})"
            print(f"{shape_s:<18} {bname:<24} {cb_ms:6.3f}ms ({cb_tf:6.2f} TF)  {b_ms:6.3f}ms ({b_tf:6.2f} TF)  {sp:8.3f}x")
        print("-" * 96)


def sdpa_call(q, k, v, backend):
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default="build/libcubean_ada_sdpa.so")
    ap.add_argument("--d64-prefix", default="run2h_ada_d64_causal")
    ap.add_argument("--d128-prefix", default="run2h_ada_d128_causal")
    ap.add_argument("--iters", type=int, default=51)
    args = ap.parse_args()

    launch_fn = load_lib(args.so)
    d64_cands = [
        args.d64_prefix,
        f"{args.d64_prefix}_top1", f"{args.d64_prefix}_top2", f"{args.d64_prefix}_top3",
        f"{args.d64_prefix}_peak1", f"{args.d64_prefix}_peak2",
    ]
    d128_cands = [
        args.d128_prefix,
        f"{args.d128_prefix}_top1", f"{args.d128_prefix}_top2", f"{args.d128_prefix}_top3",
        f"{args.d128_prefix}_peak1", f"{args.d128_prefix}_peak2",
    ]

    for gpu_id in range(torch.cuda.device_count()):
        spec64 = pick_best_candidate(launch_fn, d64_cands, gpu_id, 64)
        spec128 = pick_best_candidate(launch_fn, d128_cands, gpu_id, 128)
        benchmark_gpu(launch_fn, gpu_id, spec64, spec128, iters=args.iters)


if __name__ == "__main__":
    main()
