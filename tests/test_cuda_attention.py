"""Check CUDA attention output, normalizer and empty states."""

import pytest
import torch

import cubeans

CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")


@pytest.fixture(autouse=True)
def _reset_config():
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)
    yield
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)


@torch.no_grad()
def test_cuda_empty_merge():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    cubeans.set_config(fallback="raise")
    x = torch.ones((3, 64), device="cuda", dtype=torch.bfloat16)
    a = torch.tensor([-torch.inf, 0.0, -torch.inf], device="cuda")
    b = torch.tensor([-torch.inf, -torch.inf, 0.0], device="cuda")
    out, lse = cubeans.ops.lse_merge_2way(x, a, x * 2, b)
    torch.testing.assert_close(out, torch.stack((x[0] * 0, x[1], x[2] * 2)))
    torch.testing.assert_close(lse, torch.logaddexp(a, b))


@pytest.mark.parametrize("causal", [False, True])
def test_cuda_gqa_joint_output_and_lse_gradients(causal):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    cubeans.set_config(fallback="raise")
    torch.manual_seed(170)
    # Cross a query tile boundary and give each KV head two query heads.
    q, k, v = [
        torch.randn(2, n, h, 64, dtype=torch.bfloat16, device="cuda").transpose(1, 2).requires_grad_()
        for n, h in ((67, 4), (71, 2), (71, 2))
    ]
    out, lse = cubeans.ops.flash_attention(q, k, v, causal=causal, return_lse=True)
    scores = q.float() @ k.float().repeat_interleave(2, 1).transpose(-1, -2) / 8
    if causal:
        mask = torch.ones((67, 71), device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, -torch.inf)
    ref_out = scores.softmax(-1) @ v.float().repeat_interleave(2, 1)
    ref_lse = scores.logsumexp(-1)
    torch.testing.assert_close(out.float(), ref_out, rtol=0.02, atol=0.005)
    torch.testing.assert_close(lse, ref_lse, rtol=0.001, atol=0.001)
    dout, dlse = torch.randn_like(out), torch.randn_like(lse)
    actual = torch.autograd.grad((out, lse), (q, k, v), (dout, dlse))
    expected = torch.autograd.grad((ref_out, ref_lse), (q, k, v), (dout.float(), dlse))
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.003)


def test_cuda_packed_gqa_backward_skips_empty_document():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    cubeans.set_config(fallback="raise")
    torch.manual_seed(871)
    q, k, v = [torch.randn(h, 72, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
               for h in (4, 2, 2)]
    offsets = torch.tensor([0, 7, 7, 72], dtype=torch.int32, device=q.device)
    out = cubeans.ops.flash_attention_varlen(q, k, v, offsets, use_single_kernel=True)
    parts = []
    for start, end in ((0, 7), (7, 72)):
        qt = q[:, start:end].float()
        kt, vt = (t[:, start:end].float().repeat_interleave(2, 0) for t in (k, v))
        scores = qt @ kt.transpose(-1, -2) / 8
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
        parts.append(scores.masked_fill(mask, -torch.inf).softmax(-1) @ vt)
    expected = torch.cat(parts, dim=1)
    torch.testing.assert_close(out.float(), expected, rtol=0.02, atol=0.005)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, k, v), grad)
    reference = torch.autograd.grad(expected, (q, k, v), grad.float())
    torch.testing.assert_close(actual, reference, rtol=0.05, atol=0.015)
