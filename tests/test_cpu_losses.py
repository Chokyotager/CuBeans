"""Differential tests for token losses, RMSNorm and their gradients."""

import pytest
import torch
import torch.nn.functional as F

import cubeans


def _reference(h, w, target, reduction, *, cap=0.0, z_loss=0.0):
    logits = F.linear(h, w).flatten(0, -2).float()
    if cap:
        logits = cap * (logits / cap).tanh()
    t = target.reshape(-1)
    per_token = F.cross_entropy(logits, t, reduction="none", ignore_index=-7)
    if z_loss:
        per_token = per_token + z_loss * logits.logsumexp(-1).square().masked_fill(t == -7, 0)
    if reduction == "none":
        return per_token.reshape(target.shape)
    if reduction == "sum":
        return per_token.sum()
    return per_token.sum() / (t != -7).sum()


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("shape", [(5,), (2, 131)])
@pytest.mark.parametrize("cap,z_loss", [(0.0, 0.0), (2.0, 0.025)])
def test_flce_weighted_gradients(shape, reduction, cap, z_loss):
    # Equal row count and width used to broadcast without an error but give
    # the wrong gradients. The longer case also includes a partial final chunk.
    gen = torch.Generator().manual_seed(435)
    h = torch.randn(*shape, 5, generator=gen, requires_grad=True)
    w = torch.randn(5, 5, generator=gen, requires_grad=True)
    targets = torch.randint(0, 5, shape, generator=gen)
    targets[..., 0] = -7
    actual = cubeans.ops.fused_linear_cross_entropy(
        h,
        w,
        targets,
        ignore_index=-7,
        reduction=reduction,
        chunk_size=256,
        softcap=cap,
        z_loss_weight=z_loss,
    )
    expected = _reference(h, w, targets, reduction, cap=cap, z_loss=z_loss)
    torch.testing.assert_close(actual, expected)
    for i in range(2):
        grad = torch.randn(expected.shape, generator=gen)
        got = torch.autograd.grad(actual, (h, w), grad, retain_graph=(i == 0))
        ref = torch.autograd.grad(expected, (h, w), grad, retain_graph=(i == 0))
        torch.testing.assert_close(got, ref, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("reduction", ["sum", "mean", "none"])
def test_cross_entropy_no_valid_targets(rows, reduction):
    h = torch.randn(rows, 4, requires_grad=True)
    w = torch.randn(7, 4, requires_grad=True)
    t = torch.full((rows,), -100, dtype=torch.long)
    expected = F.cross_entropy(F.linear(h, w), t, reduction=reduction)
    for loss in (
        cubeans.ops.cross_entropy(F.linear(h, w), t, reduction=reduction),
        cubeans.ops.fused_linear_cross_entropy(h, w, t, reduction=reduction),
    ):
        torch.testing.assert_close(loss, expected, equal_nan=True)
        dh, dw = torch.autograd.grad(loss.sum(), (h, w))
        torch.testing.assert_close(dh, torch.zeros_like(h))
        torch.testing.assert_close(dw, torch.zeros_like(w))


@pytest.mark.parametrize("train_h,train_w", [(True, False), (False, True), (False, False)])
def test_flce_noncontiguous_inputs_and_frozen_parameters(train_h, train_w):
    h = torch.randn(7, 3, 4).transpose(0, 1).requires_grad_(train_h)
    w = torch.randn(4, 11).t().requires_grad_(train_w)
    t = torch.randint(0, 11, (7, 3)).t()
    grads = torch.randn(7, 3).t()
    actual = cubeans.nn.FusedLinearCrossEntropyLoss(reduction="none")(w, h, t)
    expected = _reference(h, w, t, "none")
    torch.testing.assert_close(actual, expected)
    active = [x for x in (h, w) if x.requires_grad]
    if active:
        torch.testing.assert_close(
            torch.autograd.grad(actual, active, grads), torch.autograd.grad(expected, active, grads)
        )
    else:
        assert not actual.requires_grad


@pytest.mark.parametrize("fused", [False, True])
def test_loss_input_validation(fused):
    x = torch.randn(4, 7)
    w = torch.randn(8, 7)
    t = torch.tensor([1, 2, 3, 4])
    fn, args = (cubeans.ops.fused_linear_cross_entropy, (x, w)) if fused else (cubeans.ops.cross_entropy, (x,))
    with pytest.raises(ValueError, match="reduction"):
        fn(*args, t, reduction="batchmean")
    with pytest.raises(ValueError, match="target"):
        fn(*args, t[:-1])
    with pytest.raises(TypeError, match="target"):
        fn(*args, t.float())


def test_flce_unreduced_aot_autograd():
    h = torch.randn(11, 7, requires_grad=True)
    w = torch.randn(9, 7, requires_grad=True)
    t = torch.arange(11) % 9
    grad = torch.linspace(-1, 1, len(t))

    def loss(x, weight, targets):
        return cubeans.ops.fused_linear_cross_entropy(x, weight, targets, reduction="none")

    actual = torch.compile(loss, backend="aot_eager", fullgraph=True)(h, w, t)
    expected = F.cross_entropy(F.linear(h, w), t, reduction="none")
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (h, w), grad), torch.autograd.grad(expected, (h, w), grad)
    )


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_softcap_and_smoothing_gradcheck(reduction):
    torch.manual_seed(110)
    h = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    t = torch.tensor([1, -100, 2, 0])
    options = {"reduction": reduction, "softcap": 1.75, "z_loss_weight": 0.04}

    def plain(x):
        return cubeans.ops.cross_entropy(x, t, label_smoothing=0.15, **options)

    def fused(x, weight):
        return cubeans.ops.fused_linear_cross_entropy(x, weight, t, chunk_size=3, **options)

    assert torch.autograd.gradcheck(plain, (h,))
    assert torch.autograd.gradcheck(fused, (h, w))


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_flce_fp32_loss_and_bounded_temporary_storage(monkeypatch, reduction):
    torch.manual_seed(617)
    h = torch.randn(29, 7, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(13, 7, dtype=torch.bfloat16, requires_grad=True)
    t = torch.arange(29) % 13
    expected = F.cross_entropy(F.linear(h, w).float(), t, reduction=reduction)
    saved_shapes, chunk_rows = [], []
    mm = torch.mm

    def track_projection(a, b, *, out):
        if b.shape == (7, 13):
            chunk_rows.append(a.shape[0])
        return mm(a, b, out=out)

    def remember(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    monkeypatch.setattr(torch, "mm", track_projection)
    with torch.autograd.graph.saved_tensors_hooks(remember, lambda x: x):
        loss = cubeans.ops.fused_linear_cross_entropy(h, w, t, reduction=reduction, fp32_loss=True, chunk_size=8)
        loss.sum().backward()
    torch.testing.assert_close(loss, expected)
    assert chunk_rows == [8, 8, 8, 5] * (2 if reduction == "none" else 1)
    assert (29, 13) not in saved_shapes
    with torch.no_grad():
        loss = cubeans.ops.fused_linear_cross_entropy(h, w, t, reduction=reduction, fp32_loss=True, chunk_size=8)
        torch.testing.assert_close(loss, expected)


def test_cross_entropy_fp16_mean_accumulates_without_overflow():
    logits = torch.zeros(32768, 9, dtype=torch.float16)
    target = torch.zeros(32768, dtype=torch.long)
    loss = cubeans.ops.cross_entropy(logits, target)
    torch.testing.assert_close(loss, torch.tensor(9.0).log().half())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_shifted_logits_keep_normalizer_in_fp32(dtype):
    torch.manual_seed(336)
    z = (torch.randn(8, 257) + 1000).to(dtype).requires_grad_()
    t = torch.randint(0, z.shape[1], (8,))
    loss = cubeans.ops.cross_entropy(z, t, reduction="sum")
    ref = F.cross_entropy(z.double(), t, reduction="sum")
    (actual,) = torch.autograd.grad(loss, z)
    (expected,) = torch.autograd.grad(ref, z)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0.008)
    assert actual.float().sum(-1).abs().max() < 0.005


@pytest.mark.parametrize("fused", [False, True])
def test_target_bounds_checked_before_int32_conversion(fused):
    x, w = torch.randn(3, 5), torch.randn(7, 5)
    fn, args = (cubeans.ops.fused_linear_cross_entropy, (x, w)) if fused else (cubeans.ops.cross_entropy, (x,))
    classes = 7 if fused else 5
    for bad in (-1, classes, 2**32 + 1):
        with pytest.raises(RuntimeError, match="out of bounds"):
            fn(*args, torch.tensor([0, bad, 3]))
    t = torch.tensor([1, 2**32 + 1, 3])
    out = fn(*args, t, ignore_index=2**32 + 1, reduction="none")
    assert out[1] == 0 and out[0] > 0


@pytest.mark.parametrize("train_hidden", [True, False])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_frozen_flce_skips_unused_gradient_buffers(monkeypatch, train_hidden, reduction):
    from cubeans.ops import torch_ops

    hidden = torch.randn(13, 5, requires_grad=train_hidden)
    weight = torch.randn(9, 5, requires_grad=not train_hidden)
    trainable = hidden if train_hidden else weight
    t = torch.arange(13) % 9
    t[2] = -100
    sizes = []
    run = torch_ops._flce_chunks

    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        sizes.append(tuple(g.numel() for g in result[1:]))
        return result

    monkeypatch.setattr(torch_ops, "_flce_chunks", record)
    actual = cubeans.ops.fused_linear_cross_entropy(hidden, weight, t, reduction=reduction, chunk_size=4)
    ref = F.cross_entropy(F.linear(hidden, weight), t, reduction=reduction)
    grad = torch.randn_like(ref)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(
        torch.autograd.grad(actual, trainable, grad), torch.autograd.grad(ref, trainable, grad)
    )
    assert sizes[-1] == ((hidden.numel(), 0) if train_hidden else (0, weight.numel()))
    if reduction == "none":
        assert sizes[0] == (0, 0)


def test_flce_bf16_chunks_accumulate_weight_gradient_in_fp32():
    # Each row contributes the same number. In BF16, repeated additions of
    # one unit stall at 256 even though the exact result is representable.
    h = torch.ones(512, 2, dtype=torch.bfloat16)
    w = torch.zeros(2, 2, dtype=torch.bfloat16, requires_grad=True)
    t = torch.zeros(len(h), dtype=torch.long)
    loss = cubeans.nn.FusedLinearCrossEntropyLoss(chunk_size=1, reduction="sum", fp32_loss=True)(w, h, t)
    ref = F.cross_entropy(F.linear(h, w).float(), t, reduction="sum")
    torch.testing.assert_close(loss, ref, rtol=5e-6, atol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(loss, w), torch.autograd.grad(ref, w), rtol=0, atol=0)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_scalar_flce_backward_supports_dynamic_tracing(reduction):
    h = torch.randn(7, 4, requires_grad=True)
    w = torch.randn(9, 4, requires_grad=True)
    t = torch.arange(7, dtype=torch.int32)
    torch.library.opcheck(
        torch.ops.cubeans.chunked_flce_fwd.default,
        (h, w, t, 0.0, 1.0, False, reduction, 3, True),
    )


def test_scalar_flce_amp_scale_is_not_narrowed_to_fp16():
    h = torch.ones(4, 2, dtype=torch.half, requires_grad=True)
    w = torch.zeros(2, 2, dtype=torch.half, requires_grad=True)
    t = torch.tensor([0, 1, 0, 1])
    expected = F.cross_entropy(F.linear(h, w).float(), t)
    actual = cubeans.ops.fused_linear_cross_entropy(h, w, t, fp32_loss=True, chunk_size=2)
    scale = torch.tensor(65536.0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (h, w), scale),
        torch.autograd.grad(expected, (h, w), scale),
    )


@pytest.mark.parametrize("shift", [1e6, 1e8, 1e20])
@pytest.mark.parametrize("mode", ["ce", "smoothed", "mean", "none"])
def test_logit_offset_preserves_loss_and_gradient(shift, mode):
    # The identity projection makes logits identical across GEMM algorithms.
    torch.manual_seed(418)
    x = (torch.randn(8, 37) + shift).requires_grad_()
    t = torch.arange(8)
    t[1] = -100
    smoothing = 0.2 if mode == "smoothed" else 0.0
    reduction = "mean" if mode == "mean" else "none"
    if mode in ("ce", "smoothed"):
        actual = cubeans.ops.cross_entropy(x, t, reduction=reduction, label_smoothing=smoothing)
    else:
        actual = cubeans.ops.fused_linear_cross_entropy(x, torch.eye(37), t, reduction=reduction, chunk_size=3)
    ref = F.cross_entropy(x, t, reduction=reduction, label_smoothing=smoothing)
    dy = torch.randn_like(ref)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy), torch.autograd.grad(ref, x, dy))


def test_losses_reject_integer_logits_and_weights():
    x, w, t = torch.randn(3, 5), torch.randn(7, 5), torch.tensor([1, 2, 3])
    with pytest.raises(TypeError, match="floating-point"):
        cubeans.ops.cross_entropy(x.int(), t)
    with pytest.raises(TypeError, match="floating-point"):
        cubeans.ops.fused_linear_cross_entropy(x, w.long(), t)


@pytest.mark.parametrize("mode,rows", [("default", [6, 6, 1]), ("min-memory", [3, 3, 3, 3, 1])])
def test_flce_cuda_abi_never_overwrites_logits(monkeypatch, mode, rows):
    """Exercise the CUDA call contract with CPU tensors and a recording launcher."""
    from cubeans.ops import torch_ops

    observed = []

    class Kernel:
        def launch(self, args, dims):
            z, dz, t = args["Z"], args["dZ"], args["target"].long()
            assert z.untyped_storage().data_ptr() != dz.untyped_storage().data_ptr()
            assert dims == {"R": z.shape[0], "V": 17}
            observed.append(z.shape[0])
            args["loss"].copy_(F.cross_entropy(z, t, reduction="none"))
            dz.copy_((z.softmax(-1) - F.one_hot(t, 17)) * args["dloss"][:, None])

    def lookup(spec, **kwargs):
        assert spec == "loss/cross_entropy_fwd_bwd"
        return Kernel()

    monkeypatch.setitem(torch_ops._CONFIG, "memory_mode", mode)
    monkeypatch.setattr(torch_ops, "_can_use_cuda", lambda t: True)
    monkeypatch.setattr(torch_ops, "_try_get_kernel", lookup)
    h = torch.randn(13, 7, requires_grad=True)
    w = torch.randn(17, 7, requires_grad=True)
    t = torch.arange(13)
    actual = cubeans.ops.fused_linear_cross_entropy(h, w, t, chunk_size=6)
    ref = F.cross_entropy(F.linear(h, w), t)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, (h, w)), torch.autograd.grad(ref, (h, w)))
    assert observed == rows


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_rmsnorm_statistics_preserve_small_gradients(dtype, residual):
    x = torch.full((8, 1024), 1.2, dtype=dtype, requires_grad=True)
    w = torch.ones(1024, dtype=dtype, requires_grad=True)
    r = torch.zeros_like(x, requires_grad=True)
    if residual:
        y, _, stat = torch.ops.cubeans.residual_rmsnorm_fwd(x, r, w, 1e-6, 0.0)
        xf = x.double() + r.double()
        params = (x, w, r)
    else:
        y, stat = torch.ops.cubeans.rmsnorm_fwd(x, w, 1e-6, 0.0)
        xf, params = x.double(), (x, w)
    expected = xf * (xf.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w.double()
    assert stat.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert not stat.requires_grad
    ga = torch.autograd.grad(y.sum(), params)
    gb = torch.autograd.grad(expected.sum(), params)
    torch.testing.assert_close(ga, gb, rtol=1e-6, atol=5e-7 if dtype != torch.float64 else 1e-13)


def test_rmsnorm_validates_buffers_before_dispatch():
    with pytest.raises(ValueError, match="one RMSNorm weight"):
        cubeans.ops.rmsnorm(torch.randn(3, 7), torch.ones(6))
    with pytest.raises(ValueError, match="matching"):
        cubeans.ops.residual_rmsnorm(torch.randn(3, 7), torch.randn(1, 7), torch.ones(7))


@pytest.mark.parametrize(
    "spec,wide",
    [
        ("norm/rmsnorm_fwd_stats", ["Rstd"]),
        ("norm/residual_rmsnorm_fwd_stats", ["Rstd"]),
        ("norm/residual_rmsnorm_bwd", ["Rstd"]),
        ("norm/rmsnorm_bwd_saved", ["Rstd"]),
        ("loss/cross_entropy_fwd", ["lse"]),
        ("loss/cross_entropy_bwd", ["lse"]),
        ("loss/cross_entropy_fwd_bwd", ["dloss", "loss"]),
    ],
)
def test_launch_uses_opmath_buffers(monkeypatch, spec, wide):
    from types import SimpleNamespace

    from cubeans.ops import torch_ops

    hw = SimpleNamespace(arch="sm_86", backend="cuda", has_nvcc=True)
    monkeypatch.setattr(torch_ops, "get_hardware_summary", lambda: hw)
    monkeypatch.setattr(torch_ops, "_FAST_KERNEL_CACHE", {})
    monkeypatch.setattr(torch_ops, "_FAILED_JIT_KEYS", set())
    calls = []
    monkeypatch.setattr(torch_ops, "compile_kernel", lambda spec, **kw: calls.append(kw) or object())
    torch_ops._try_get_kernel(spec, dtype="bf16")
    for name in wide:
        assert calls[0]["dtype_map"][name] == "f32"
