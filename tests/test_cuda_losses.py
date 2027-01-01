"""Check token weights and saved statistics against PyTorch on CUDA."""

import pytest
import torch
import torch.nn.functional as F

import cubeans

CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")


@pytest.fixture(autouse=True)
def _reset_config():
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)
    yield
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)


def test_cuda_weighted_flce_and_saved_statistics():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    cubeans.set_config(fallback="raise")
    # Dyadic weights and a uniform softmax make the expected gradients
    # representable in BF16, including across an uneven final chunk.
    x = torch.zeros(13, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(128, 32, device="cuda", dtype=torch.bfloat16)
    x[:, -1] = 1
    w[1::2, 0] = 1
    x.requires_grad_()
    w.requires_grad_()
    target = torch.arange(13, device="cuda")
    target[3] = -100
    upstream = (torch.arange(13, device="cuda").float() - 6) / 8
    loss = cubeans.ops.fused_linear_cross_entropy(
        x, w, target, chunk_size=5, reduction="none", fp32_loss=True
    )
    ref = F.cross_entropy(F.linear(x.float(), w.float()), target, reduction="none")
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)
    actual = torch.autograd.grad(loss, (x, w), upstream)
    expected = torch.autograd.grad(ref, (x, w), upstream)
    torch.testing.assert_close(actual, expected)
    _, inv_rms = torch.ops.cubeans.rmsnorm_fwd(x, w[1], 1e-6, 0.0)
    assert inv_rms.dtype == torch.float32
    torch.testing.assert_close(inv_rms, (x.float().square().mean(-1) + 1e-6).rsqrt())


@torch.no_grad()
def test_cuda_centered_cross_entropy():
    cubeans.set_config(fallback="raise")
    logits = torch.full((3, 128), 1e8, device="cuda")
    ids = torch.tensor([0, 127, -100], device="cuda")
    result = cubeans.ops.cross_entropy(logits, ids, label_smoothing=0.1, reduction="none")
    torch.testing.assert_close(result, F.cross_entropy(logits, ids, label_smoothing=0.1, reduction="none"))
