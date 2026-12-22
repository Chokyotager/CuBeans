"""CLI to evolve a generalized multi-regime GEMM portfolio and benchmark it across seen & unseen shapes."""

from __future__ import annotations

import argparse
import math
from typing import List, Tuple

import torch
import torch.nn.functional as F

from gemm.evolver import default_portfolio_path, evolve_gemm_portfolio, fit_gemm_router, load_portfolio
from gemm.router import GeneralizedGEMM

# 14 diverse shapes spanning decode, primes/odds, small matrices, Qwen2.5, Llama-3, and large square
TEST_SHAPES: List[Tuple[str, int, int, int]] = [
    ("decode_m1",       1,    4096, 4096),
    ("decode_m3_odd",   3,    1536, 8960),
    ("decode_m7_prime", 7,    1021,  773),
    ("prime_tiny",      13,    509,  311),
    ("prime_med",       317,  1021,  773),
    ("small_batch_32",  32,   8960, 1536),
    ("small_sq_256",    256,   256,  256),
    ("unseen_tall",     4096,  512,  512),
    ("qwen15b_up",      2048, 8960, 1536),
    ("qwen15b_down",    2048, 1536, 8960),
    ("qwen7b_up",       1024, 18944, 3584),
    ("llama3_8b_qkv",   1024, 6144, 4096),
    ("llama3_8b_down",  1024, 4096, 14336),
    ("large_sq_2048",   2048, 2048, 2048),
]


def _bench(fn, warmup: int = 20, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def benchmark_portfolio(variant: str = "fp8", precompile: bool = True) -> None:
    gemm = GeneralizedGEMM(variant, precompile=precompile)
    print(f"\n=== GeneralizedGEMM({variant!r}) Unseen-Shape Correctness & Steady-State Benchmark ===")
    print(f"Portfolio regimes loaded: {sorted(gemm._regime_schedules.keys())}")

    # Steady-state thermal/power warmup
    wA = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    for _ in range(40):
        F.linear(wA, wA)
    torch.cuda.synchronize()

    hdr = f"{'Shape':16s} {'(M,N,K)':19s} {'Regime':12s} {'MaxErr':8s} {'PyTorch':9s} {'BeanGEMM':9s} {'TFLOP/s':8s} {'vsRef':7s}"
    print(hdr)
    print("-" * len(hdr))

    ratios: List[float] = []
    for label, M, N, K in TEST_SHAPES:
        A_bf16 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
        B_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
        regime = gemm.route(M, N, K)
        flops = 2.0 * M * N * K

        if variant == "fp8":
            A_fp8 = A_bf16.to(torch.float8_e4m3fn)
            B_fp8 = B_bf16.to(torch.float8_e4m3fn)
            sa = torch.ones((M,), device="cuda", dtype=torch.float32)
            sb = torch.ones((N,), device="cuda", dtype=torch.float32)
            out_buf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

            # Reference: FP32-accumulated exact FP8 matmul (cuBLASLt fails on odd/unaligned shapes!)
            ref = torch.matmul(A_fp8.float(), B_fp8.float().t()).to(torch.bfloat16)
            got = gemm(A_fp8, B_fp8, scale_a=sa, scale_b=sb, out=out_buf)
            torch.cuda.synchronize()
            max_err = (got.float() - ref.float()).abs().max().item()

            # Compare against cuBLAS BF16 (which works at all shapes, unlike _scaled_mm!)
            t_ref = _bench(lambda: F.linear(A_bf16, B_bf16))
            t_bean = _bench(lambda: gemm(A_fp8, B_fp8, scale_a=sa, scale_b=sb, out=out_buf))
        else:
            bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1
            res = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.1
            out_buf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

            def _eager_ref():
                return F.silu(F.linear(A_bf16, B_bf16, bias)) + res

            ref = _eager_ref()
            got = gemm(A_bf16, B_bf16, bias=bias, residual=res, act="silu", beta=1.0, out=out_buf)
            torch.cuda.synchronize()
            max_err = (got.float() - ref.float()).abs().max().item()

            t_ref = _bench(_eager_ref)
            t_bean = _bench(lambda: gemm(A_bf16, B_bf16, bias=bias, residual=res, act="silu", beta=1.0, out=out_buf))

        ratio = t_ref / t_bean
        ratios.append(ratio)
        tflops = flops / (t_bean * 1e9)
        print(
            f"{label:16s} {str((M, N, K)):19s} {regime:12s} {max_err:8.4f} "
            f"{t_ref:7.4f}ms {t_bean:7.4f}ms {tflops:7.1f}  {ratio:6.2f}x"
        )

    geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    print("-" * len(hdr))
    print(f"Geomean speedup across all {len(ratios)} shapes (incl. primes/decode/unseen): {geomean:.2f}x")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evolve and benchmark CuBeans GeneralizedGEMM")
    ap.add_argument("--variant", choices=["fp8", "bf16_epilogue"], default="fp8")
    ap.add_argument("--evolve", action="store_true", help="Run multi-regime evolution before benchmarking")
    ap.add_argument("--fit-router", action="store_true", help="Fit GPU latency-regret decision-tree router on existing portfolio")
    ap.add_argument("--budget", type=int, default=64, help="PT-EMC budget per regime")
    ap.add_argument("--bench", action="store_true", help="Run seen+unseen shape benchmark")
    args = ap.parse_args()

    if args.evolve:
        p = evolve_gemm_portfolio(args.variant, budget_per_regime=args.budget)
        print(f"\nSaved portfolio ({p['unique_kernels']} unique kernels, {p['total_wall_s']}s) -> {p['portfolio_path']}")
    elif args.fit_router:
        from cubeans.runtime.dispatch import get_hardware_summary
        pp = default_portfolio_path(args.variant, get_hardware_summary().arch)
        p = fit_gemm_router(load_portfolio(pp), out_path=pp)
        lr = p.get("learned_router", {})
        print(
            f"\nFitted GPU router ({lr.get('num_calib_shapes')} shapes): "
            f"heuristic_overhead={lr.get('heuristic_geomean_overhead')}x -> "
            f"learned_overhead={lr.get('learned_geomean_overhead')}x -> {pp}"
        )
    if args.bench or (not args.evolve and not args.fit_router):
        benchmark_portfolio(args.variant)


if __name__ == "__main__":
    main()
