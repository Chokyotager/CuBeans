"""Run lowered FX graphs against PyTorch, including their input gradients."""

import operator

import pytest
import torch
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

import cubeans
from cubeans.integrations.compile_backend import _rewrite_fx_graph


def _rewrite(fn, inputs, *, fuse_flce=False):
    gm = torch.fx.symbolic_trace(fn)
    with torch.no_grad():
        ShapeProp(gm).propagate(*inputs)
    _rewrite_fx_graph(gm, fuse_flce=fuse_flce, flce_chunk_size=4)
    gm.graph.lint()
    return gm


def _calls(gm):
    return {n.target for n in gm.graph.nodes if n.op == "call_function"}


def _compare(fn, gm, inputs):
    xs = tuple(x.detach().requires_grad_(x.is_floating_point()) for x in inputs)
    differentiable = tuple(x for x in xs if x.requires_grad)
    actual = gm(*xs)
    expected = fn(*xs)
    torch.testing.assert_close(actual, expected)
    if isinstance(expected, torch.Tensor):
        expected, actual = (expected,), (actual,)
    grad = tuple(torch.randn_like(y) for y in expected)
    got = torch.autograd.grad(actual, differentiable, grad)
    ref = torch.autograd.grad(expected, differentiable, grad)
    torch.testing.assert_close(got, ref, rtol=3e-5, atol=2e-5)


@pytest.mark.parametrize("case", ["multi_axis", "implicit_eps", "scaled", "broadcast", "early_use", "mixed"])
def test_rmsnorm_rewrite_preserves_semantics(case):
    x = torch.randn(2, 5, 7)
    r = torch.randn_like(x)
    w = torch.randn(7)
    if case == "multi_axis":
        fn = lambda a, b: F.rms_norm(a, (5, 7), b, eps=1e-5)
        args = (x, torch.randn(5, 7))
    elif case == "implicit_eps":
        fn = lambda a, b: F.rms_norm(a, (7,), b)
        args = (x * 1e-4, w)
    elif case == "scaled":
        fn = lambda a, b, c: F.rms_norm(torch.add(a, b, alpha=3), (7,), c, eps=1e-5)
        args = (x, r, w)
    elif case in ("broadcast", "mixed"):
        fn = lambda a, b, c: F.rms_norm(a + b, (7,), c, eps=1e-5)
        args = (x, r[0, 0], w) if case == "broadcast" else (x.half(), r, w)
    else:

        def fn(a, b, c):
            residual = a + b
            earlier = residual.sin()
            return F.rms_norm(residual, (7,), c, 1e-5), earlier

        args = (x, r, w)
    gm = _rewrite(fn, args)
    assert cubeans.ops.residual_rmsnorm not in _calls(gm)
    _compare(fn, gm, args)


def test_rmsnorm_fuses_valid_residual_and_both_outputs_have_gradients():
    def fn(x, residual, w):
        h = x + residual
        return F.rms_norm(h, (7,), w, eps=1e-5), h

    args = torch.randn(3, 7), torch.randn(3, 7), torch.randn(7)
    gm = _rewrite(fn, args)
    assert cubeans.ops.residual_rmsnorm in _calls(gm)
    assert operator.add not in _calls(gm)
    _compare(fn, gm, args)


def test_model_patch_preserves_default_rmsnorm_epsilon_and_eval_mode():
    model = torch.nn.Sequential(torch.nn.RMSNorm(7), torch.nn.LayerNorm(7)).eval()
    x = torch.randn(3, 7) * 1e-4
    expected = model(x)
    cubeans.apply_to_model(model)
    assert all(not m.training for m in model.modules())
    torch.testing.assert_close(model(x), expected)


@pytest.mark.filterwarnings("ignore:size_average and reduce args will be deprecated:UserWarning")
@pytest.mark.parametrize("case", ["spatial", "probabilities", "unbatched", "legacy_reduce"])
def test_cross_entropy_keeps_pytorch_layout_and_reduction(case):
    fn = lambda x, t: F.cross_entropy(x, t)
    if case == "spatial":
        args = torch.randn(3, 5, 7), torch.randint(0, 5, (3, 7))
    elif case == "probabilities":
        args = torch.randn(5, 7), torch.softmax(torch.randn(5, 7), -1)
    elif case == "unbatched":
        args = torch.randn(5), torch.tensor(3)
    else:
        fn = lambda x, t: F.cross_entropy(x, t, reduce=False)
        args = torch.randn(4, 7), torch.arange(4)
    gm = _rewrite(fn, args)
    assert F.cross_entropy in _calls(gm)
    _compare(fn, gm, args)


def test_linear_cross_entropy_rewrite_requires_preserved_class_axis():
    def fn(x, w, t):
        return F.cross_entropy(F.linear(x, w).reshape(-1, 5), t, reduction="none")

    args = torch.randn(5, 7), torch.randn(11, 7), torch.randint(0, 5, (11,))
    gm = _rewrite(fn, args, fuse_flce=True)
    assert cubeans.ops.fused_linear_cross_entropy not in _calls(gm)
    assert cubeans.ops.cross_entropy in _calls(gm)
    _compare(fn, gm, args)


@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_valid_linear_cross_entropy_fusion_preserves_fp32_logits_cast(reduction):
    def fn(x, w, t):
        return F.cross_entropy(F.linear(x, w).float().view(-1, 13), t.flatten(), reduction=reduction)

    args = (torch.randn(2, 4, 7).bfloat16(), torch.randn(13, 7).bfloat16(), torch.randint(13, (2, 4)))
    gm = _rewrite(fn, args, fuse_flce=True)
    assert cubeans.ops.fused_linear_cross_entropy in _calls(gm)
    assert F.linear not in _calls(gm)
    actual = gm(*args)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, fn(*args))


@pytest.mark.parametrize(
    "case", ["rank3", "q_broadcast", "kv_broadcast", "value_width", "zero_scale", "negative_scale"]
)
def test_sdpa_rewrite_rejects_incompatible_inputs(case):
    q, k, v = torch.randn(3, 2, 4, 5, 8).unbind()
    scale = 0.0 if case == "zero_scale" else -0.25 if case == "negative_scale" else None

    def fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)

    if case == "rank3":
        q, k, v = q[0], k[0], v[0]
    if case == "q_broadcast":
        q = q[:1]
    if case == "kv_broadcast":
        k, v = k[:1], v[:1]
    if case == "value_width":
        v = v[..., :3]
    args = (q, k, v)
    gm = _rewrite(fn, args)
    assert F.scaled_dot_product_attention in _calls(gm)
    _compare(fn, gm, args)


@pytest.mark.parametrize("uniform", [False, True])
def test_grouped_query_rewrite_only_removes_uniform_repeats(uniform):
    def fn(q, k, v):
        repeats = 2 if uniform else torch.tensor([1, 3])
        k = k.repeat_interleave(repeats, dim=1)
        v = torch.repeat_interleave(v, repeats, dim=1)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    args = torch.randn(2, 4, 5, 8), torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8)
    gm = _rewrite(fn, args)
    assert cubeans.ops.flash_attention in _calls(gm)
    assert (torch.repeat_interleave not in _calls(gm)) == uniform
    _compare(fn, gm, args)


@pytest.mark.parametrize("alpha,broadcast", [(1, False), (2, False), (1, True)])
def test_linear_residual_fusion_checks_scale_and_shape_without_large_allocations(alpha, broadcast):
    def fn(h, w, residual):
        return torch.add(F.linear(h, w), residual, alpha=alpha)

    args = [
        torch.empty(shape, device="meta", dtype=torch.bfloat16)
        for shape in ((4096, 2048), (1024, 2048), (1024,) if broadcast else (4096, 1024))
    ]
    gm = _rewrite(fn, args)
    assert (cubeans.ops.linear_residual in _calls(gm)) == (not broadcast and alpha == 1)


def test_geglu_matches_tanh_gelu_backward():
    args = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    _compare(lambda gate, up: F.gelu(gate, approximate="tanh") * up, cubeans.ops.geglu, args)


@pytest.mark.parametrize("weight_offset", [0.0, 1.0])
def test_qknorm_rope_backward(weight_offset):
    x = torch.randn(2, 3, 5, 8).transpose(0, 1)
    weight = torch.randn(8)
    angle = torch.randn(5, 4)
    cos, sin = angle.cos(), angle.sin()

    def reference(x, w):
        y = F.rms_norm(x, (8,), w + weight_offset, eps=1e-6)
        a, b = y.chunk(2, dim=-1)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

    def actual(x, w):
        return cubeans.ops.qknorm_rope(x, w, cos, sin, weight_offset=weight_offset)

    _compare(reference, actual, (x, weight))


def test_autocast_linear_keeps_projection_rounding_before_float_ce():
    def fn(x, w, target):
        return F.cross_entropy(F.linear(x, w).float(), target, reduction="none")

    torch.manual_seed(158)
    x = torch.randn(9, 7, requires_grad=True)
    w = torch.randn(17, 7, requires_grad=True)
    t = torch.arange(9)
    # ShapeProp runs without gradients. Older PyTorch versions otherwise
    # reuse its detached BF16 weight in the differentiable reference.
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        gm = _rewrite(fn, (x, w, t), fuse_flce=True)
    assert cubeans.ops.fused_linear_cross_entropy in _calls(gm)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = fn(x, w, t)
        actual = gm(x, w, t)
    torch.testing.assert_close(actual, ref)
    grad = torch.linspace(0.1, 1, len(t))
    got_h, got_w = torch.autograd.grad(actual, (x, w), grad)
    ref_h, ref_w = torch.autograd.grad(ref, (x, w), grad)
    torch.testing.assert_close(got_h, ref_h, rtol=0.02, atol=0.002)
    torch.testing.assert_close(got_w, ref_w, rtol=0.02, atol=0.005)


@pytest.mark.parametrize("residual", [False, True])
def test_traced_norm_still_checks_input_shapes(residual):
    module = (cubeans.nn.ResidualRMSNorm if residual else cubeans.nn.RMSNorm)(8)
    traced = torch.fx.symbolic_trace(module)
    x, r = torch.randn(3, 8), torch.randn(3, 8)
    _compare(module, traced, (x, r) if residual else (x,))
    with pytest.raises(ValueError, match="one RMSNorm weight"):
        traced(x[:, :-1], *([r] if residual else []))
    if residual:
        with pytest.raises(ValueError, match="matching"):
            traced(x, r[:1])
