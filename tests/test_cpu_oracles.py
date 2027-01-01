"""Compare actual Bean source programs with CuBeans on a host without CUDA."""

import pytest
import torch

import cubeans
from cubeans.runtime.jit import _load_prog, ensure_bean_on_path


def _interpret(spec, dimensions, **inputs):
    ensure_bean_on_path()
    original = _load_prog(cubeans.resolve_spec(spec))
    from bean_interp import interpret_bean
    from bean_typecheck import typecheck_program

    flat = {
        key: value.detach().flatten().tolist() if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    results = interpret_bean(typecheck_program(original), flat, dimensions)
    return {name: torch.tensor(values, dtype=torch.double) for name, values in results.items()}


def _check(value, reference):
    torch.testing.assert_close(value.double().flatten(), reference, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("cap", [0.0, 2.5])
def test_weighted_flce_against_three_independent_bean_programs(cap):
    torch.manual_seed(402)
    h = torch.randn(7, 5, requires_grad=True)
    w = torch.randn(9, 5, requires_grad=True)
    targets = torch.tensor([3, 1, -100, 6, 3, 0, 8])
    grad = torch.linspace(-1.25, 1.25, 7)
    dims = {"BT": 7, "D": 5, "V": 9}
    args = {
        "H": h,
        "W": w,
        "target": targets,
        "z_loss_weight": 0.03,
        "softcap": cap or 1.0,
        "use_softcap": int(cap > 0),
    }
    out = _interpret("loss/flce_fwd", dims, **args)
    loss = cubeans.ops.fused_linear_cross_entropy(
        h, w, targets, reduction="none", z_loss_weight=0.03, softcap=cap, chunk_size=3
    )
    dh, dw = torch.autograd.grad(loss, (h, w), grad)
    _check(loss, out["loss"])
    args.update(lse=out["lse"], dloss=grad, label_smoothing=0.0)
    _check(dh, _interpret("loss/flce_bwd_dh", dims, **args)["dH"])
    _check(dw, _interpret("loss/flce_bwd_dw", dims, **args)["dW"])


def test_cross_entropy_and_backward_against_bean():
    torch.manual_seed(926)
    logits = torch.randn(5, 7, requires_grad=True)
    t = torch.tensor([3, -100, 1, 4, 6])
    dy = torch.randn(5)
    dims = {"R": 5, "V": 7}
    args = {
        "Z": logits,
        "target": t,
        "label_smoothing": 0.17,
        "z_loss_weight": 0.02,
        "softcap": 1.5,
        "use_softcap": 1,
    }
    fwd = _interpret("loss/cross_entropy_fwd", dims, **args)
    bwd = _interpret("loss/cross_entropy_bwd", dims, **args, lse=fwd["lse"], dloss=dy)
    loss = cubeans.ops.cross_entropy(
        logits, t, reduction="none", label_smoothing=0.17, z_loss_weight=0.02, softcap=1.5
    )
    _check(loss, fwd["loss"])
    _check(torch.autograd.grad(loss, logits, dy)[0], bwd["dZ"])


def test_geglu_and_backward_against_bean():
    torch.manual_seed(816)
    gate, up = (torch.randn(4, 5, requires_grad=True) for _ in range(2))
    grad = torch.randn_like(gate)
    dims = {"R": 4, "D": 5}
    out = cubeans.ops.geglu(gate, up)
    dg, du = torch.autograd.grad(out, (gate, up), grad)
    _check(out, _interpret("act/geglu_fwd", dims, G=gate, U=up)["Y"])
    bwd = _interpret("act/geglu_bwd", dims, G=gate, U=up, dY=grad)
    _check(dg, bwd["dG"])
    _check(du, bwd["dU"])


def test_centered_fused_bean_ce_retains_normalizer_at_extreme_offsets():
    import math

    # Even the FP64 interpreter cannot distinguish 1e20 + log(7) from 1e20.
    out = _interpret(
        "loss/cross_entropy_fwd_bwd",
        {"R": 1, "V": 7},
        Z=[1e20] * 7,
        target=[0],
        dloss=[1.0],
        z_loss_weight=0.0,
        softcap=1.0,
        use_softcap=0,
    )
    assert out["loss"].item() == pytest.approx(math.log(7))
    assert out["dZ"].sum().abs() < 1e-12
    assert out["dZ"][0] == pytest.approx(-6 / 7)


@pytest.mark.parametrize("smoothing", [0.0, 0.1, 1.0])
def test_centered_bean_cross_entropy_smoothing_is_shift_invariant(smoothing):
    import math

    out = _interpret(
        "loss/cross_entropy_fwd",
        {"R": 2, "V": 7},
        Z=[1e20] * 7 + [-1e20] * 7,
        target=[0, 6],
        label_smoothing=smoothing,
        z_loss_weight=0.0,
        softcap=1.0,
        use_softcap=0,
    )
    assert out["loss"].tolist() == pytest.approx([math.log(7)] * 2)
