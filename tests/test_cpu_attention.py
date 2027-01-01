"""Check the softmax normalizer and its VJP, including shared-prefix attention."""

from itertools import pairwise

import pytest
import torch
from torch.nn import functional as F

from cubeans.ops import cascade_flash_attention, flash_attention


def _compare(outputs, ref, inputs):
    torch.testing.assert_close(outputs, ref)
    weights = tuple(torch.randn_like(o) for o in outputs)
    actual = torch.autograd.grad(outputs, inputs, weights)
    expected = torch.autograd.grad(ref, inputs, weights)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("scale", [None, 0.0, -0.625, 0.125])
def test_attention_output_and_log_normalizer_joint_vjp(causal, scale):
    torch.manual_seed(112)
    q, k, v = [torch.randn(2, n, h, 8).transpose(1, 2).requires_grad_() for n, h in [(5, 4), (7, 2), (7, 2)]]
    output, lse = flash_attention(q, k, v, causal=causal, scale=scale, return_lse=True)
    scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) * (8**-0.5 if scale is None else scale)
    if causal:
        scores = scores.masked_fill(torch.ones(5, 7, dtype=torch.bool).triu(1), -torch.inf)
    expected = scores.softmax(-1) @ v.repeat_interleave(2, 1)
    torch.testing.assert_close(flash_attention(q, k, v, causal=causal, scale=scale), expected)
    _compare((output, lse), (expected, scores.logsumexp(-1)), (q, k, v))


def test_lse_only_loss_and_empty_context():
    q, k, v = [torch.randn(1, 2, n, 4, requires_grad=True) for n in (5, 3, 3)]
    _, lse = flash_attention(q, k, v, causal=False, return_lse=True)
    dq, dk, dv = torch.autograd.grad(lse.sum(), (q, k, v))
    expected = ((q @ k.transpose(-1, -2)) / 2).logsumexp(-1).sum()
    torch.testing.assert_close((dq, dk), torch.autograd.grad(expected, (q, k)))
    torch.testing.assert_close(dv, torch.zeros_like(v))
    out, lse = flash_attention(q, k[:, :, :0], v[:, :, :0], return_lse=True)
    assert not out.count_nonzero() and torch.isneginf(lse).all()


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("prefix", [0, 7])
def test_cascade_attention_matches_full_context_and_all_five_gradients(causal, prefix):
    torch.manual_seed(223)
    shapes = [(2, 4, 3, 8), (1, 2, prefix, 8), (1, 2, prefix, 8), (2, 2, 3, 8), (2, 2, 3, 8)]
    q, kp, vp, ks, vs = inputs = [torch.randn(*shape, requires_grad=True) for shape in shapes]
    k = torch.cat([kp.expand(2, -1, -1, -1), ks], dim=2).repeat_interleave(2, 1)
    v = torch.cat([vp.expand(2, -1, -1, -1), vs], dim=2).repeat_interleave(2, 1)
    mask = torch.ones(3, prefix + 3, dtype=torch.bool).tril(prefix) if causal else None
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    result = cascade_flash_attention(q, kp, vp, ks, vs, causal_suffix=causal)
    _compare((result,), (ref,), inputs)


def test_attention_rejects_invalid_layouts_before_dispatch():
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 2, 3, 8)
    for args in [(q[:, :3], k, k), (q, k, k[:1]), (q, k[..., :4], k[..., :4]), (q, k[:, :0], k[:, :0])]:
        with pytest.raises(ValueError, match="Q/K/V"):
            flash_attention(*args)


def test_attention_aot_autograd_with_lse():
    def fn(q, k, v):
        return flash_attention(q, k, v, return_lse=True)

    q, k, v = (torch.randn(1, 2, n, 8, requires_grad=True) for n in (6, 3, 3))
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
    _compare(compiled(q, k, v), fn(q, k, v), (q, k, v))


@pytest.mark.parametrize("lengths", [[2, 0, 1, 4], [0, 0], []])
def test_pack_unpack_handles_empty_documents_and_preserves_gradients(lengths):
    from cubeans.ops import pack_sequences, unpack_sequences

    x = torch.randn(len(lengths), 2, 4).transpose(1, 2).requires_grad_()
    packed, starts, cu = pack_sequences(x, lengths)
    assert starts.tolist() == [sum(lengths[:i]) for i, n in enumerate(lengths) for _ in range(n)]
    assert cu.tolist() == [sum(lengths[:i]) for i in range(len(lengths) + 1)]
    restored = unpack_sequences(packed, lengths, 4)
    mask = torch.arange(4)[None, :] < torch.tensor(lengths)[:, None]
    torch.testing.assert_close(restored, x * mask[..., None])
    restored.sum().backward()
    torch.testing.assert_close(x.grad, mask[..., None].expand_as(x).to(x.dtype))


def test_packed_layout_rejects_malformed_metadata():
    from cubeans.ops import flash_attention_varlen, pack_sequences, unpack_sequences

    q = torch.randn(2, 5, 4)
    for lengths in ([6, 3], [3, -1], [2]):
        with pytest.raises(ValueError):
            pack_sequences(q, lengths)
    with pytest.raises(ValueError):
        unpack_sequences(q, [1, 2], 5)
    for offsets in ([1, 5], [0, 5, 3, 5], [0, 4], [0.0, 5.0], []):
        with pytest.raises(ValueError, match="cu_seqlens"):
            flash_attention_varlen(q, q, q, torch.tensor(offsets))


@pytest.mark.parametrize("lengths", [[2, 0, 1, 4], [0, 0]])
@pytest.mark.parametrize("scale", [None, 0.0, -0.3])
def test_varlen_matches_independent_causal_documents(lengths, scale):
    from cubeans.ops import flash_attention_varlen

    q, k, v = [torch.randn(sum(lengths), h, 8).transpose(0, 1).requires_grad_() for h in (4, 2, 2)]
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0)
    out = flash_attention_varlen(q, k, v, cu, scale=scale)
    refs = []
    for start, end in pairwise(cu):
        scores = q[:, start:end] @ k[:, start:end].repeat_interleave(2, 0).transpose(-1, -2)
        scores = scores * (8**-0.5 if scale is None else scale)
        masked = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
        refs.append(masked.softmax(-1) @ v[:, start:end].repeat_interleave(2, 0))
    _compare((out,), (torch.cat(refs, dim=1),), (q, k, v))


def test_single_launch_varlen_uses_saved_stats_for_backward():
    from cubeans.ops.torch_ops import _VarlenFlashAttnFn

    class ReferenceKernel:
        @staticmethod
        def launch(args, dims):
            q = args["Q"]
            k, v = (args[name].repeat_interleave(args["gqa_groups"], 0) for name in ("K", "V"))
            scores = q @ k.transpose(-1, -2) * args["scale"]
            col = torch.arange(dims["TotalN"])
            allowed = (col >= args["DocStart"][:, None]) & (col <= col[:, None])
            scores.masked_fill_(~allowed, -torch.inf)
            args["O"].copy_(scores.softmax(-1) @ v)
            args["LSE"].copy_(scores.logsumexp(-1))

    q, k, v = [torch.randn(h, 7, 8, requires_grad=True) for h in (4, 2, 2)]
    offsets = [0, 2, 2, 3, 7]
    starts = torch.tensor([0, 0, 2, 3, 3, 3, 3], dtype=torch.int32)
    out = _VarlenFlashAttnFn.apply(q, k, v, starts, offsets, 0.25, ReferenceKernel())
    expected = torch.cat(
        [
            flash_attention(q[None, :, s:e], k[None, :, s:e], v[None, :, s:e], scale=0.25).squeeze(0)
            for s, e in pairwise(offsets)
            if s < e
        ],
        dim=1,
    )
    _compare((out,), (expected,), (q, k, v))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_multiple_query_tiles_preserve_positions_and_gradients(causal, monkeypatch):
    from cubeans.ops import torch_ops

    torch.manual_seed(528)
    batches, heads, n, m, d = 2, 6, 11, 7, 8
    monkeypatch.setattr(torch_ops, "_ATTENTION_TILE_ELEMENTS", batches * heads * m * 3)
    q = torch.randn(batches, heads, n, d, requires_grad=True)
    k, v = (torch.randn(batches, 2, m, d, requires_grad=True) for _ in range(2))
    scores = q @ k.repeat_interleave(3, dim=1).transpose(-1, -2) * 0.25
    if causal:
        scores = scores.masked_fill(torch.ones(n, m, dtype=torch.bool).triu(1), -torch.inf)
    ref = scores.softmax(-1) @ v.repeat_interleave(3, dim=1), scores.logsumexp(-1)
    got = flash_attention(q, k, v, causal=causal, scale=0.25, return_lse=True)
    _compare(got, ref, (q, k, v))
    torch.testing.assert_close(flash_attention(q, k, v, causal=causal, scale=0.25), ref[0])


def test_cascade_double_precision_gradcheck():
    torch.manual_seed(331)
    shapes = ((2, 2, 3, 4), (1, 1, 2, 4), (1, 1, 2, 4), (2, 1, 3, 4), (2, 1, 3, 4))
    args = tuple(torch.randn(shape, dtype=torch.double, requires_grad=True) for shape in shapes)
    assert torch.autograd.gradcheck(cascade_flash_attention, args, fast_mode=True)


def test_lse_merge_rejects_short_buffers():
    from cubeans.ops import lse_merge_2way

    x = torch.randn(1, 2, 3, 4)
    lse = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="log-normalizer"):
        lse_merge_2way(x, lse, x, lse[:, :1])
    with pytest.raises(ValueError, match="same shape"):
        lse_merge_2way(x, lse, x[:, :1], lse)


def test_merge_two_empty_or_partially_empty_attention_segments():
    from cubeans.ops import lse_merge_2way

    o1 = torch.tensor([[1.0], [2.0], [3.0], [4.0]], requires_grad=True)
    o2 = torch.tensor([[6.0], [7.0], [8.0], [9.0]], requires_grad=True)
    a = torch.tensor([-torch.inf, -torch.inf, 0.0, 1.0], requires_grad=True)
    b = torch.tensor([-torch.inf, 0.0, -torch.inf, 1.0], requires_grad=True)
    out, lse = lse_merge_2way(o1, a, o2, b)
    torch.testing.assert_close(out.flatten(), torch.tensor([0.0, 7.0, 3.0, 6.5]))
    torch.testing.assert_close(lse, torch.logaddexp(a, b))
    gradients = torch.autograd.grad((out.sum(), lse.sum()), (o1, a, o2, b))
    for grad in gradients:
        assert torch.isfinite(grad).all()
        assert grad[0].item() == 0
    torch.testing.assert_close(gradients[0].flatten(), torch.tensor([0.0, 0.0, 1.0, 0.5]))
    torch.testing.assert_close(gradients[2].flatten(), torch.tensor([0.0, 1.0, 0.0, 0.5]))
