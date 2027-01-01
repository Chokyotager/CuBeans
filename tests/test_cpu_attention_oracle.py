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


@pytest.mark.parametrize("causal", [False, True])
def test_grouped_attention_output_and_lse_against_bean(causal):
    torch.manual_seed(896)
    q = torch.randn(1, 4, 5, 8).bfloat16().float()
    k, v = torch.randn(2, 1, 2, 7, 8).bfloat16().float().unbind()
    dims = {"B": 1, "H": 4, "H_kv": 2, "N": 5, "M": 7, "D": 8}
    ref = _interpret(
        "attention/gqa_flash_attn_fwd",
        dims,
        Q=q,
        K=k,
        V=v,
        head_scale=torch.full((4,), 0.25),
        causal=int(causal),
        gqa_groups=2,
    )
    out, lse = cubeans.ops.flash_attention(q, k, v, causal=causal, scale=0.25, return_lse=True)
    _check(lse, ref["LSE"])
    torch.testing.assert_close(out.bfloat16().flatten(), ref["O"].bfloat16())
