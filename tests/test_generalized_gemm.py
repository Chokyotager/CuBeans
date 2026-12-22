"""Unit and GPU parity tests for the generalized multi-regime GEMM module (`gemm/`)."""

from __future__ import annotations

import pytest
import torch

from gemm import GEMM_REGIMES, GeneralizedGEMM, classify_shape, default_gemm_warm_starts


def test_classify_shape_covers_all_regimes():
    assert classify_shape(1, 4096, 4096) == "decode"
    assert classify_shape(7, 1021, 773) == "decode"
    assert classify_shape(13, 509, 311) == "irregular"
    assert classify_shape(317, 1021, 773) == "irregular"
    assert classify_shape(32, 8960, 1536) == "small_batch"
    assert classify_shape(256, 256, 256) == "small_gemm"
    assert classify_shape(2048, 8960, 1536) == "wide_proj"
    assert classify_shape(2048, 1536, 8960) == "deep_k"
    assert classify_shape(2048, 2048, 2048) == "large_square"
    assert len(GEMM_REGIMES) == 7
    assert len(default_gemm_warm_starts()) >= 6
    with pytest.raises(ValueError):
        classify_shape(0, 64, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_generalized_fp8_gemm_arbitrary_and_prime_shapes():
    gemm = GeneralizedGEMM.fp8()
    for M, N, K in [(1, 128, 128), (7, 101, 73), (13, 509, 311), (64, 256, 128), (128, 512, 256)]:
        A = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
        B = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
        sa = torch.ones((M,), device="cuda", dtype=torch.float32)
        sb = torch.ones((N,), device="cuda", dtype=torch.float32)
        got = gemm(A, B, scale_a=sa, scale_b=sb)
        ref = torch.matmul(A.float(), B.float().t()).to(torch.bfloat16)
        assert got.shape == (M, N)
        assert got.dtype == torch.bfloat16
        assert (got.float() - ref.float()).abs().max().item() <= 0.125
