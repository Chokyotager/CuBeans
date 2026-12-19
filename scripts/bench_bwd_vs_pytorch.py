#!/usr/bin/env python3
"""
Fair, L2-Flushed Paired A/B Benchmark:
  CuBean 2h-Evolved Volta HMMA.884 FlashAttention-2 BACKWARD (and Forward+Backward)
  vs PyTorch 2.14.1+cu126 F.scaled_dot_product_attention + .backward() (EFFICIENT_ATTENTION & MATH).

Checks:
  1. Full-tensor numerical accuracy of dQ, dK, dV against exact FP64 PyTorch autograd (N=137 & N=512)
  2. Interleaved L2-flushed paired A/B CUDA-event timing for Backward-only AND Forward+Backward!
"""

import ctypes
import math
import os
import statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def load_libs():
    fwd_lib = ctypes.CDLL(os.path.abspath("build/libcubean_best_sdpa.so"))
    for fn_name in ("launch_cubean_d64", "launch_cubean_d128"):
        fn = getattr(fwd_lib, fn_name)
        fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        fn.restype = ctypes.c_int

    bwd_lib = ctypes.CDLL(os.path.abspath("build/libcubean_bwd_sdpa.so"))
    for fn_name in ("launch_cubean_bwd_d64", "launch_cubean_bwd_d128"):
        fn = getattr(bwd_lib, fn_name)
        fn.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return fwd_lib, bwd_lib


def fp64_fwd_bwd_ref(q, k, v, do, causal=True):
    qf = q.double().detach().requires_grad_(True)
    kf = k.double().detach().requires_grad_(True)
    vf = v.double().detach().requires_grad_(True)
    D, N = q.shape[-1], q.shape[-2]
    s = torch.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
    lse_log2 = torch.logsumexp(s, dim=-1) * math.log2(math.e)
    p = torch.softmax(s, dim=-1)
    o = torch.matmul(p, vf)
    dq, dk, dv = torch.autograd.grad(o, (qf, kf, vf), do.double())
    return o.detach(), lse_log2.detach().float(), dq.detach(), dk.detach(), dv.detach()


def time_paired_ab(fn_a, fn_b, l2_buf, warmup=6, iters=31):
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
    return statistics.median(ta), statistics.median(tb)


def main():
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print("=" * 92)
    print(f" CuBean Volta HMMA.884 FA-2 BACKWARD vs PyTorch {torch.__version__} Autograd SDPA")
    print(f" GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print("=" * 92)

    fwd_lib, bwd_lib = load_libs()
    l2_buf = torch.empty(8 * 1024 * 1024, dtype=torch.int32, device=dev)

    # 1. Numerical Accuracy of dQ, dK, dV vs Exact FP64 PyTorch Autograd
    print("\n[1] Gradient Accuracy (dQ, dK, dV) vs Exact FP64 PyTorch Autograd (identical FP16 inputs):")
    for D, bwd_fn in [(64, bwd_lib.launch_cubean_bwd_d64), (128, bwd_lib.launch_cubean_bwd_d128)]:
        for N in (137, 512):
            BH = 4
            torch.manual_seed(100 + D + N)
            q = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            k = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            v = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            do = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
            o_ref, lse_log2, dq_ref, dk_ref, dv_ref = fp64_fwd_bwd_ref(q, k, v, do, causal=True)
            o_h = o_ref.half().contiguous()
            l_buf = lse_log2.contiguous()
            delta = torch.empty((1, BH, N), device=dev, dtype=torch.float32)
            dq_cb = torch.full((1, BH, N, D), float("nan"), device=dev, dtype=torch.float32)
            dk_cb = torch.full((1, BH, N, D), float("nan"), device=dev, dtype=torch.float32)
            dv_cb = torch.full((1, BH, N, D), float("nan"), device=dev, dtype=torch.float32)
            st = torch.cuda.current_stream().cuda_stream
            rc = bwd_fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), do.data_ptr(), o_h.data_ptr(),
                        l_buf.data_ptr(), delta.data_ptr(), dq_cb.data_ptr(), dk_cb.data_ptr(), dv_cb.data_ptr(),
                        BH, N, 1.0 / math.sqrt(D), st)
            torch.cuda.synchronize()
            assert rc == 0, f"CuBean bwd launch failed rc={rc}"
            cb_eq = (dq_cb.double() - dq_ref).abs().max().item()
            cb_ek = (dk_cb.double() - dk_ref).abs().max().item()
            cb_ev = (dv_cb.double() - dv_ref).abs().max().item()

            # PyTorch EFFICIENT_ATTENTION backward
            qp = q.detach().clone().requires_grad_(True)
            kp = k.detach().clone().requires_grad_(True)
            vp = v.detach().clone().requires_grad_(True)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                op = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True)
            dq_pt, dk_pt, dv_pt = torch.autograd.grad(op, (qp, kp, vp), do)
            pt_eq = (dq_pt.double() - dq_ref).abs().max().item()
            pt_ek = (dk_pt.double() - dk_ref).abs().max().item()
            pt_ev = (dv_pt.double() - dv_ref).abs().max().item()
            print(f"  D={D:3d}, N={N:3d} | CuBean maxErr(dQ/dK/dV)={cb_eq:.2e}/{cb_ek:.2e}/{cb_ev:.2e} | "
                  f"PyTorch maxErr={pt_eq:.2e}/{pt_ek:.2e}/{pt_ev:.2e}")

    # 2. L2-Flushed Paired A/B Speed Benchmark: BACKWARD-ONLY & FULL FWD+BWD
    print("\n[2] L2-Flushed Paired A/B Benchmark (31 timed iters, 32 MB L2 flush/iter, causal=True):")
    print(f"{'Workload (BH,N,D)':<22} {'PyTorch Backend':<20} {'CuBean ms (TF)':<18} {'PyTorch ms (TF)':<18} {'Speedup':>8}")
    print("-" * 92)

    for BH, N, D, fwd_fn, bwd_fn in [
        (16, 4096, 64, fwd_lib.launch_cubean_d64, bwd_lib.launch_cubean_bwd_d64),
        (16, 4096, 128, fwd_lib.launch_cubean_d128, bwd_lib.launch_cubean_bwd_d128),
        (16, 2048, 64, fwd_lib.launch_cubean_d64, bwd_lib.launch_cubean_bwd_d64),
        (16, 2048, 128, fwd_lib.launch_cubean_d128, bwd_lib.launch_cubean_bwd_d128),
    ]:
        torch.manual_seed(2026)
        q = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        k = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        v = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        do = (torch.randn(1, BH, N, D, device=dev) * 0.5).half().contiguous()
        o_h = (torch.randn(1, BH, N, D, device=dev) * 0.25).half().contiguous()
        o_f32 = torch.empty((1, BH, N, D), device=dev, dtype=torch.float32)
        l_buf = torch.full((1, BH, N), math.log2(N) + 0.5, device=dev, dtype=torch.float32)
        delta = torch.empty((1, BH, N), device=dev, dtype=torch.float32)
        dq_cb = torch.empty((1, BH, N, D), device=dev, dtype=torch.float32)
        dk_cb = torch.empty((1, BH, N, D), device=dev, dtype=torch.float32)
        dv_cb = torch.empty((1, BH, N, D), device=dev, dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        bwd_flops = 5.0 * BH * N * N * D
        tot_flops = 7.0 * BH * N * N * D

        def run_cb_bwd():
            st = torch.cuda.current_stream().cuda_stream
            rc = bwd_fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), do.data_ptr(), o_h.data_ptr(),
                        l_buf.data_ptr(), delta.data_ptr(), dq_cb.data_ptr(), dk_cb.data_ptr(), dv_cb.data_ptr(),
                        BH, N, scale, st)
            if rc != 0:
                raise RuntimeError(f"bwd launch rc={rc}")

        def run_cb_fwdbwd():
            st = torch.cuda.current_stream().cuda_stream
            rc1 = fwd_fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), o_f32.data_ptr(), BH, N, scale, st)
            rc2 = bwd_fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), do.data_ptr(), o_h.data_ptr(),
                         l_buf.data_ptr(), delta.data_ptr(), dq_cb.data_ptr(), dk_cb.data_ptr(), dv_cb.data_ptr(),
                         BH, N, scale, st)
            if rc1 != 0 or rc2 != 0:
                raise RuntimeError(f"fwdbwd launch rc={rc1}/{rc2}")

        for bname, be in [("EFFICIENT_ATTN", SDPBackend.EFFICIENT_ATTENTION), ("MATH", SDPBackend.MATH)]:
            # Pre-build graph for backward-only timing (retain_graph=True on clean autograd graph)
            qp = q.detach().clone().requires_grad_(True)
            kp = k.detach().clone().requires_grad_(True)
            vp = v.detach().clone().requires_grad_(True)
            with sdpa_kernel(be):
                op = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True)

            def run_pt_bwd():
                torch.autograd.grad(op, (qp, kp, vp), do, retain_graph=True)

            cb_ms, pt_ms = time_paired_ab(run_cb_bwd, run_pt_bwd, l2_buf, warmup=5, iters=25)
            print(f"BWD ({BH},{N},{D}){'':<4} {bname:<20} {cb_ms:6.3f}ms ({bwd_flops/(cb_ms*1e9):5.2f} TF)  "
                  f"{pt_ms:6.3f}ms ({bwd_flops/(pt_ms*1e9):5.2f} TF)  {pt_ms/cb_ms:7.2f}x")

            if bname == "EFFICIENT_ATTN":
                def run_pt_fwdbwd():
                    q2 = q.detach().requires_grad_(True)
                    k2 = k.detach().requires_grad_(True)
                    v2 = v.detach().requires_grad_(True)
                    with sdpa_kernel(be):
                        o2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
                    torch.autograd.grad(o2, (q2, k2, v2), do)

                cb_t, pt_t = time_paired_ab(run_cb_fwdbwd, run_pt_fwdbwd, l2_buf, warmup=5, iters=25)
                print(f"F+B ({BH},{N},{D}){'':<4} {bname:<20} {cb_t:6.3f}ms ({tot_flops/(cb_t*1e9):5.2f} TF)  "
                      f"{pt_t:6.3f}ms ({tot_flops/(pt_t*1e9):5.2f} TF)  {pt_t/cb_t:7.2f}x")
        print("-" * 92)


if __name__ == "__main__":
    main()
