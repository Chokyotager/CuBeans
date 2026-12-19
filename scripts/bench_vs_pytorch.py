#!/usr/bin/env python3
"""
Fair, L2-flushed Paired A/B Benchmark: CuBean 2h-Evolved Volta HMMA.884 FlashAttention-2
vs PyTorch F.scaled_dot_product_attention (All Available V100 Backends).

Checks:
  1. Full-tensor numerical accuracy against independent FP64 ground truth (both CuBean & PyTorch)
  2. Interleaved L2-flushed (>= 5x V100 6 MB L2) paired A/B CUDA-event timing (51 timed iters)
  3. Reports median ms, IQR, TFLOPS, and exact speedup across D=64 and D=128 (N=1024, 2048, 4096)
"""

import ctypes
import math
import os
import statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def load_cubean_lib(so_path):
    lib = ctypes.CDLL(so_path)
    for fn_name in ("launch_cubean_d64", "launch_cubean_d128"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,  # Q (fp16)
            ctypes.c_void_p,  # K (fp16)
            ctypes.c_void_p,  # V (fp16)
            ctypes.c_void_p,  # O (fp32)
            ctypes.c_int,     # BH
            ctypes.c_int,     # N
            ctypes.c_float,   # scale
            ctypes.c_void_p,  # cudaStream_t
        ]
        fn.restype = ctypes.c_int
    return lib


def fp64_reference_sdpa(q, k, v, causal=True):
    # Exact FP64 attention on the exact FP16-quantized inputs
    qf = q.double()
    kf = k.double()
    vf = v.double()
    D = q.shape[-1]
    N = q.shape[-2]
    s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, vf)


def time_paired_ab(fn_a, fn_b, l2_buf, warmup=10, iters=51):
    # Interleaved A/B/B/A with >=32 MB L2 cache flush before EVERY timed launch!
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    times_a, times_b = [], []
    for i in range(iters):
        order = (0, 1) if (i % 2 == 0) else (1, 0)
        for which in order:
            l2_buf.zero_()  # Flush 32 MB (>5x V100 6 MB L2)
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
            if which == 0:
                times_a.append(dt)
            else:
                times_b.append(dt)
    times_a.sort()
    times_b.sort()
    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    iqr_a = times_a[(3 * len(times_a)) // 4] - times_a[len(times_a) // 4]
    iqr_b = times_b[(3 * len(times_b)) // 4] - times_b[len(times_b) // 4]
    return med_a, iqr_a, med_b, iqr_b


def main():
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print("=" * 88)
    print(f" CuBean (2h-Evolved Volta HMMA.884 FA-2) vs PyTorch {torch.__version__} SDPA")
    print(f" GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print("=" * 88)

    lib = load_cubean_lib(os.path.abspath("build/libcubean_best_sdpa.so"))
    l2_buf = torch.empty(8 * 1024 * 1024, dtype=torch.int32, device=dev)  # 32 MB L2 flusher

    # 1. Probe which PyTorch SDPA backends actually run on V100 (sm_70)
    print("\n[1] Probing PyTorch SDPA backends on V100 (FP16, causal=True):")
    q_t = torch.randn(1, 4, 256, 64, device=dev, dtype=torch.float16)
    k_t = torch.randn_like(q_t)
    v_t = torch.randn_like(q_t)
    available_backends = []
    for name, be in [
        ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
        ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
        ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
        ("MATH", SDPBackend.MATH),
    ]:
        try:
            with sdpa_kernel(be):
                _ = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            torch.cuda.synchronize()
            print(f"  - {name:20s}: SUPPORTED")
            available_backends.append((name, be))
        except Exception as e:
            msg = str(e).splitlines()[0][:90]
            print(f"  - {name:20s}: unavailable ({msg})")

    # 2. Full-tensor Accuracy Audit vs FP64 Ground Truth (aligned N=512 + non-divisible N=137)
    print("\n[2] Numerical Accuracy vs Exact FP64 Reference (identical FP16 Q/K/V):")
    for D, launch_fn in [(64, lib.launch_cubean_d64), (128, lib.launch_cubean_d128)]:
        for N in (137, 512):
            BH = 4
            torch.manual_seed(42 + D + N)
            q = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            k = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            v = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            ref64 = fp64_reference_sdpa(q, k, v, causal=True)

            out_cb = torch.full((1, BH, N, D), float("nan"), device=dev, dtype=torch.float32)
            stream = torch.cuda.current_stream().cuda_stream
            rc = launch_fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), out_cb.data_ptr(),
                           BH, N, 1.0 / math.sqrt(D), stream)
            torch.cuda.synchronize()
            assert rc == 0, f"CuBean kernel launch failed with rc={rc}"
            cb_max = (out_cb.double() - ref64).abs().max().item()
            cb_mean = (out_cb.double() - ref64).abs().mean().item()

            # PyTorch default (auto-selected fastest backend)
            out_pt = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            pt_max = (out_pt.double() - ref64).abs().max().item()
            pt_mean = (out_pt.double() - ref64).abs().mean().item()
            print(f"  D={D:3d}, N={N:3d}: CuBean(FP32 out) maxErr={cb_max:.2e} mean={cb_mean:.2e} | "
                  f"PyTorch(FP16 out) maxErr={pt_max:.2e} mean={pt_mean:.2e}")

    # 3. L2-Flushed Paired A/B Speed Benchmark
    print("\n[3] L2-Flushed Paired A/B/B/A Benchmark (51 timed iters, 32 MB L2 flush/iter, causal=True):")
    print(f"{'Shape (BH,N,D)':<18} {'PyTorch Backend':<20} {'CuBean ms (TF)':<18} {'PyTorch ms (TF)':<18} {'Speedup':>9}")
    print("-" * 88)

    configs = [
        (16, 4096, 64, lib.launch_cubean_d64),
        (16, 4096, 128, lib.launch_cubean_d128),
        (16, 2048, 64, lib.launch_cubean_d64),
        (16, 2048, 128, lib.launch_cubean_d128),
        (32, 1024, 64, lib.launch_cubean_d64),
        (16, 1024, 128, lib.launch_cubean_d128),
    ]

    for BH, N, D, launch_fn in configs:
        torch.manual_seed(2026)
        q = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        k = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        v = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        out_cb = torch.empty((1, BH, N, D), device=dev, dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        flops = 2.0 * BH * N * N * D  # Causal SDPA FLOPs

        def run_cb():
            stream = torch.cuda.current_stream().cuda_stream
            rc = launch_fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), out_cb.data_ptr(),
                           BH, N, scale, stream)
            if rc != 0:
                raise RuntimeError(f"launch failed rc={rc}")

        # Test PyTorch Default (Auto), plus each supported explicit backend
        test_list = [("AUTO (default)", None)] + available_backends
        for bname, be in test_list:
            if be is None:
                def run_pt():
                    F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                def run_pt(be_cap=be):
                    with sdpa_kernel(be_cap):
                        F.scaled_dot_product_attention(q, k, v, is_causal=True)

            cb_ms, cb_iqr, pt_ms, pt_iqr = time_paired_ab(run_cb, run_pt, l2_buf, warmup=8, iters=41)
            cb_tf = flops / (cb_ms * 1e9)
            pt_tf = flops / (pt_ms * 1e9)
            sp = pt_ms / cb_ms
            shape_str = f"({BH},{N},{D})"
            print(f"{shape_str:<18} {bname:<20} {cb_ms:6.3f}ms ({cb_tf:5.2f} TF)  {pt_ms:6.3f}ms ({pt_tf:5.2f} TF)  {sp:8.2f}x")
        print("-" * 88)


if __name__ == "__main__":
    main()
