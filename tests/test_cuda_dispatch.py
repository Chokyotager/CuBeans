"""Check tuned shapes and concurrent split-K launches on CUDA."""

import pytest
import torch

import cubeans
from cubeans.runtime.cache import DiskCache
from cubeans.runtime.jit import compile_kernel

CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA GPU required")


@pytest.fixture(autouse=True)
def _reset_config():
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)
    yield
    cubeans.set_config(verify_strict=False, fallback="torch_compile", require_zero_spill=True)


def test_split_k_workspace_isolated_across_streams(tmp_path):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    kernel = compile_kernel(
        "gemm/batched_gemm_fwd", dtype="native", q_vec=[], cache=DiskCache(tmp_path),
        schedule_overrides={"split_k": 2, "split_k_mode": "workspace"},
    )
    dims = {"B": 2, "M": 128, "N": 128, "K": 256}
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    batch = []
    for i in range(4):
        stream = torch.cuda.Stream()
        inputs = {
            "A": torch.full((2, 128, 256), (i + 1) / 8, **opts),
            "W": torch.ones((2, 128, 256), **opts),
            "D_res": torch.zeros((2, 128, 128), **opts),
            "alpha": 1.0,
            "beta": 0.0,
        }
        outputs = torch.empty((16, 2, 128, 128), **opts)
        stream.wait_stream(torch.cuda.current_stream())
        batch.append((stream, inputs, outputs))
    for trial in range(16):
        for stream, inputs, outputs in batch:
            kernel.launch({**inputs, "C": outputs[trial]}, dims, stream_ptr=stream.cuda_stream)
    for i, (stream, _, outputs) in enumerate(batch):
        stream.synchronize()
        # Constant, exactly representable products isolate cross-stream contamination.
        assert torch.all(outputs == 32 * (i + 1))


def test_two_tuned_shapes_and_dynamic_default_survive_warm_dispatch(tmp_path, monkeypatch):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 GPU required")
    from cubeans.ops import torch_ops
    from cubeans.runtime import cache, dispatch

    dc = DiskCache(tmp_path)
    monkeypatch.setattr(cache, "_DEFAULT_CACHE", dc)
    spec = "act/swiglu_fwd"
    arch = dispatch.get_hardware_summary().arch
    small, default = [1, 1, 0, 0], [2, 1, 0, 0]
    for rows, q in ((5, small), (7, default)):
        dc.save_tuned_schedule(spec, arch, "bf16", {"shapes": {"R": rows, "D": 64}, "q_vec": q})
    selected = []

    def record(spec_id, **kwargs):
        kernel = compile_kernel(spec_id, **kwargs)
        selected.append((kwargs["dims"]["R"], kernel.decision.q_vec))
        return kernel

    monkeypatch.setattr(torch_ops, "compile_kernel", record)
    cubeans.set_config(fallback="raise")
    torch_ops.clear_fast_kernel_cache()
    try:
        for rows in (7, 5, 11, 5, 7, 9):
            x, y = torch.randn((2, rows, 64), device="cuda", dtype=torch.bfloat16)
            out = cubeans.ops.swiglu(x, y)
            expected = (torch.nn.functional.silu(x.float()) * y.float()).to(x.dtype)
            torch.testing.assert_close(out, expected, atol=0.01, rtol=0.01)
        assert selected == [(7, default), (5, small)]
    finally:
        torch_ops.clear_fast_kernel_cache()


@pytest.mark.parametrize("shape", [(96, 64), (64, 96)])
def test_splitmuon_updates_every_matrix_in_a_shared_bucket(shape):
    from cubeans.optim import MegaSplitMuonD

    rng = torch.Generator().manual_seed(113)
    cpu = [torch.nn.Parameter(torch.randn(shape, generator=rng)) for _ in range(3)]
    gpu = [torch.nn.Parameter(p.detach().cuda()) for p in cpu]
    ref, fused = MegaSplitMuonD(cpu), MegaSplitMuonD(gpu)
    for _ in range(3):
        for a, b in zip(cpu, gpu):
            a.grad = torch.randn(shape, generator=rng) * 0.05
            b.grad = a.grad.cuda()
        ref.step()
        fused.step()
        for a, b in zip(cpu, gpu):
            torch.testing.assert_close(b.cpu(), a, rtol=0, atol=5e-5)
            torch.testing.assert_close(fused.state[b]["m"].cpu(), ref.state[a]["m"])
