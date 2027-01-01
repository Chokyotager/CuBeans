"""Exercise the real Bean front end and CuBeans tuner without a CUDA device."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

import cubeans
from cubeans.evolve import engine
from cubeans.ops import torch_ops
from cubeans.runtime.cache import DiskCache
from cubeans.runtime.jit import _prepare_program


@pytest.mark.parametrize(
    "spec,dtype,expected",
    [
        ("norm/rmsnorm_bwd_saved", "bf16", {"dW": torch.float32, "dX": torch.bfloat16}),
        ("attention/gqa_flash_attn_fwd", "f16", {"head_scale": torch.float16, "LSE": torch.float16}),
        ("attention/gqa_flash_attn_fwd", "native", {"head_scale": torch.float32, "LSE": torch.float32}),
        ("attention/fp8_gqa_flash_attn_fwd", "native", {"Q": torch.float8_e4m3fn}),
        ("quant/mxfp4_gemv_fwd", "native", {"W": torch.uint8}),
        ("ops/embedding_bwd", "bf16", {"Indices": torch.int32, "dW": torch.float32}),
    ],
)
def test_autotune_buffers_match_specialized_program(spec, dtype, expected):
    _, prog = _prepare_program(cubeans.resolve_spec(spec), dtype=dtype)
    dims = {str(d): 3 for p in prog.all_params() for d in p.shape}
    args = engine._make_dummy_tensors(prog, dims, device="cpu")
    for name, dt in expected.items():
        assert args[name].dtype == dt
    if spec == "norm/rmsnorm_bwd_saved":
        assert (args["Rstd"] > 0).all()
    for p in prog.all_params():
        if p.shape:
            assert args[p.name].shape == tuple(int(d) if str(d).isdigit() else 3 for d in p.shape)


def test_model_autotune_collects_real_kernels_without_overwriting_shapes(monkeypatch):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = cubeans.nn.RMSNorm(8)
            self.residual = cubeans.nn.ResidualRMSNorm(8)
            self.mlp = cubeans.nn.SwiGLUMLP(8, 12)
            self.act = cubeans.nn.GeGLU()

        def forward(self, x):
            self.norm(x=x[:2])
            self.norm(x)
            y, _ = self.residual(self.norm(x=x), x)
            return self.act(gate=self.mlp(y), up=x)

    model = Net()
    monkeypatch.setattr(engine, "_autotune_single_spec", lambda sid, **kw: (sid, kw))
    results = engine.autotune(
        model, example_inputs=(torch.randn(5, 8),), warm_starts=[[1]], scalars={"eps": 0.001}
    )
    assert set(results) == {
        "norm/rmsnorm_fwd_stats:f32:D=8,R=2",
        "norm/rmsnorm_fwd_stats:f32:D=8,R=5",
        "norm/residual_rmsnorm_fwd_stats:f32",
        "act/swiglu_fwd:f32",
        "act/geglu_fwd:f32",
    }
    assert results["act/swiglu_fwd:f32"][1]["shapes"] == {"D": 12, "R": 5}
    for _, kw in results.values():
        assert kw["warm_starts"] == [[1]] and kw["scalars"] == {"eps": 0.001}
    assert all(not m._forward_hooks for m in model.modules())


def test_autotune_cache_regime_budget_and_failed_timings(tmp_path, monkeypatch):
    hw = SimpleNamespace(arch="sm_89", backend="cuda", has_nvcc=True, raw_hw_info=None)
    monkeypatch.setattr(engine, "get_hardware_summary", lambda: hw)
    monkeypatch.setattr(engine, "_make_dummy_tensors", partial(engine._make_dummy_tensors, device="cpu"))
    spec = "act/swiglu_fwd"
    cache = DiskCache(tmp_path)
    _, prog = _prepare_program(cubeans.resolve_spec(spec), dtype="bf16")
    from bean_sched import derive_schedule_schema
    from bean_typecheck import typecheck_program

    schema = derive_schedule_schema(typecheck_program(prog), "cuda")
    default = list(schema.default_vector())
    warm = default.copy()
    warm[0] = (warm[0] + 1) % schema.knobs[0].limit
    cache.save_tuned_schedule(spec, hw.arch, "bf16", {"q_vec": warm}, regime="min_memory")
    seen = []

    def compile_one(path, *, q_vec, **kw):
        seen.append(q_vec)
        return SimpleNamespace(regs=10, spill_bytes=0, smem_bytes=0)

    times = iter([float("nan"), 0.4])

    def measure(kernel, args, shapes, **kw):
        for p in prog.outputs:
            args[p.name].zero_()
        return next(times)

    monkeypatch.setattr(engine, "compile_kernel", compile_one)
    monkeypatch.setattr(engine, "_time_kernel_ms", measure)
    monkeypatch.setattr(torch_ops, "clear_fast_kernel_cache", lambda: None)
    result = engine._autotune_single_spec(
        spec,
        shapes={"R": 2, "D": 4},
        optimizer="pt_emc",
        objective="min-memory",
        max_candidates=2,
        compile_workers=1,
        disk_cache=cache,
    )
    assert seen == [default, warm]
    assert result.default_ms is None and result.speedup is None
    assert result.failures == {"measurement": 1}
    assert result.best_q_vec == warm and result.strategy == "pt_emc" and result.evaluated == 1
    assert cache.get_tuned_schedule(spec, hw.arch, "bf16", regime="min_memory")["strategy"] == "pt_emc"
    assert cache.get_tuned_schedule(spec, hw.arch, "bf16") is None


def test_tuning_compiles_unique_kernels_and_tells_every_proposal(tmp_path, monkeypatch):
    # Use real Bean emission to compare schedules whose effective tiles coincide.
    engine.ensure_bean_on_path()
    from bean_hw import get_hardware_profile

    hw = SimpleNamespace(arch="sm_86", backend="cuda", has_nvcc=True, raw_hw_info=get_hardware_profile("sm_86"))
    monkeypatch.setattr(engine, "get_hardware_summary", lambda: hw)
    monkeypatch.setattr(engine, "_make_dummy_tensors", partial(engine._make_dummy_tensors, device="cpu"))
    identities = {}
    monkeypatch.setattr(engine, "_schedule_identities", lambda *keys: identities)
    spec = "act/swiglu_fwd"
    proposals = [[0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 0, 0], [1, 1, 0, 0]]
    compiled = []
    measured = []
    feedback = []
    lowered = []
    real_lower = engine._lower_schedule

    def lower(*args):
        kernel = real_lower(*args)
        lowered.append(kernel)
        return kernel

    def build(spec, *, q_vec, **kw):
        compiled.append(q_vec)
        return SimpleNamespace(regs=12, smem_bytes=0, spill_bytes=0, q=q_vec)

    def measure(kernel, args, shapes, **kw):
        measured.append(kernel.q)
        args["Y"].zero_()
        return 0.01

    def proposer(*args, **kwargs):
        return SimpleNamespace(
            stats=lambda: {"optimizer": "test"},
            initial_batch=lambda *a, **kw: proposals[::2],
            ask=lambda **kw: proposals[1::2],
            tell=lambda q, **kw: feedback.append((q, kw)),
        )

    monkeypatch.setattr(engine, "_lower_schedule", lower)
    monkeypatch.setattr(engine, "compile_kernel", build)
    monkeypatch.setattr(engine, "_time_kernel_ms", measure)
    monkeypatch.setattr(engine, "make_schema_proposer", proposer)
    for workers in (1, 4):
        result = engine._autotune_single_spec(
            spec,
            shapes={"R": 2, "D": 4},
            optimizer="random",
            cache=False,
            compile_workers=workers,
            max_candidates=4,
            disk_cache=DiskCache(tmp_path),
        )
        assert 0 < result.skipped_duplicates < 4
        assert result.evaluated + result.skipped_duplicates == 4
        assert len(measured) == len(compiled) == result.evaluated
        assert measured[0] == proposals[0] and proposals[1] not in measured
        assert [q for q, _ in feedback] == proposals[::2] + proposals[1::2]
        assert all(message["feasible"] and message["latency_ms"] == 0.01 for _, message in feedback)
        compiled.clear()
        measured.clear()
        feedback.clear()
    assert len(lowered) == 4


def test_autotune_cli_serializes_nested_pareto_front(monkeypatch, capsys):
    import json

    from cubeans import cli

    seen = {}

    def tune(spec, **kwargs):
        seen.update(kwargs)
        return engine.AutotuneResult(
            spec_id=spec,
            arch="sm_89",
            dtype="bf16",
            best_q_vec=[1],
            best_ms=0.4,
            default_ms=None,
            speedup=None,
            evaluated=1,
            regs=32,
            spill_bytes=0,
            saved_to_cache=False,
            elapsed_s=1.25,
            pareto_front=[engine.ParetoEntry([1], 0.4, 32, 0, 0, 4096)],
        )

    monkeypatch.setattr(cubeans, "autotune", tune)
    assert (
        cli.main(
            [
                "autotune",
                "act/swiglu_fwd",
                "--shapes",
                "R=2,D=4",
                "--objective",
                "min-memory",
                "--optimizer",
                "pt_emc",
                "--seed",
                "77",
                "--max-regs",
                "50",
                "--no-cache",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["pareto_front"][0]["q_vec"] == [1]
    assert payload["speedup"] is None
    assert seen["shapes"] == {"R": 2, "D": 4}
    assert seen["optimizer"] == "pt_emc" and seen["objective"] == "min-memory"
    assert seen["max_regs"] == 50 and seen["seed"] == 77 and not seen["cache"]


@pytest.mark.parametrize(
    "spec",
    [
        "grn/grn_cumsum_log_decay_fwd",
        "infer/kv_cache_layout_quant_fwd",
        "infer/rope_kv_fp8_quant_fwd",
        "optim/fused_adagrad_step",
        "quant/rmsnorm_quant_fwd",
        "attention/gqa_flex_attn_fwd_lse",
        "attention/gqa_flash_attn_varlen_fwd",
        "infer/paged_attention_fwd",
        "attention/dsa_lightning_indexer_fwd",
    ],
)
def test_generated_inputs_execute_in_bean_without_domain_faults(spec):
    _, prog = _prepare_program(cubeans.resolve_spec(spec), dtype="f16")
    from bean_interp import interpret_bean
    from bean_typecheck import typecheck_program

    typed = typecheck_program(prog)
    dims = {name: 4 if name == "H" else 2 for name in typed.dims}
    args = engine._make_dummy_tensors(prog, dims, device="cpu", seed=11)
    flat = {p.name: args[p.name].flatten().tolist() if p.shape else args[p.name] for p in prog.inputs}
    out = interpret_bean(typed, flat, dims)
    for values in out.values():
        assert torch.isfinite(torch.tensor(values)).all()


def test_tuning_inputs_are_seeded_without_consuming_training_rng():
    _, prog = _prepare_program(cubeans.resolve_spec("attention/gqa_flash_attn_fwd"), dtype="native")
    dims = {"B": 1, "H": 8, "H_kv": 2, "M": 7, "N": 5, "D": 8}
    state = torch.random.get_rng_state()
    args = engine._make_dummy_tensors(prog, dims, device="cpu", seed=74)
    other = engine._make_dummy_tensors(prog, dims, {"causal": 0}, device="cpu", seed=74)
    changed = engine._make_dummy_tensors(prog, dims, device="cpu", seed=76)
    assert torch.equal(state, torch.random.get_rng_state())
    assert args["gqa_groups"] == 4 and args["causal"] == 1 and other["causal"] == 0
    assert torch.equal(args["Q"], other["Q"]) and not torch.equal(args["Q"], changed["Q"])
    with pytest.raises(ValueError, match="positive"):
        engine._make_dummy_tensors(prog, {**dims, "H_kv": 0}, device="cpu")


def test_cuda_timer_keeps_flush_outside_events_and_waits_only_once(monkeypatch):
    trace = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            self.slot = len(trace)
            trace.append(self)

        def synchronize(self):
            assert self is trace[-1]
            trace.append("ready")

        def elapsed_time(self, end):
            assert trace[-1] == "ready"
            assert trace[self.slot - 1] == "flush"
            assert trace[self.slot + 1] == "kernel"
            assert end.slot == self.slot + 2
            return self.slot

    flush = SimpleNamespace(zero_=lambda: trace.append("flush"))
    kernel = SimpleNamespace(launch=lambda *args: trace.append("kernel"))
    monkeypatch.setattr(torch, "empty", lambda *args, **kw: flush)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("unexpected device-wide barrier"))
    measured = engine._time_kernel_ms(kernel, {}, {}, warmup=2, iters=3)
    assert trace.count("kernel") == 5
    assert trace.count("flush") == 3
    assert trace.count("ready") == 1
    assert measured == 13.0  # Event pairs begin at trace positions 9, 13 and 17.


@pytest.mark.parametrize(
    "spec,wide",
    [
        ("norm/rmsnorm_fwd_stats", ["Rstd"]),
        ("norm/residual_rmsnorm_fwd_stats", ["Rstd"]),
        ("norm/residual_rmsnorm_bwd", ["Rstd", "dW"]),
        ("norm/rmsnorm_bwd_saved", ["Rstd", "dW"]),
        ("loss/cross_entropy_fwd", ["lse"]),
        ("loss/cross_entropy_bwd", ["lse"]),
        ("loss/cross_entropy_fwd_bwd", ["dloss", "loss"]),
    ],
)
def test_autotune_uses_opmath_buffers(spec, wide):
    from cubeans.runtime.abi import _operator_dtype_map

    dmap = _operator_dtype_map(spec, "bf16")
    _, program = _prepare_program(cubeans.resolve_spec(spec), dtype="bf16", dtype_map=dmap)
    args = engine._make_dummy_tensors(program, {"R": 3, "D": 4, "V": 5}, device="cpu")
    for name in wide:
        assert args[name].dtype == torch.float32


def test_strict_retry_requires_a_verified_portable_schedule(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from cubeans.runtime import dispatch, jit

    jit.ensure_bean_on_path()
    import bean_verify_strict

    monkeypatch.setattr(jit, "_MEM_CACHE", {})
    monkeypatch.setattr(dispatch, "_WARNED_ONCE", set())
    monkeypatch.setattr(jit, "get_bean_version", lambda: "probe")
    monkeypatch.setattr(jit, "subprocess", Mock())
    verified = Mock(return_value=SimpleNamespace(ok=False, error="rejected"))
    monkeypatch.setattr(bean_verify_strict, "verify_ml_strict", verified)
    hw = dispatch.HardwareSummary("cuda", "sm_89", "mock", 80, 49152, True, "nvcc")
    args = {"dtype": "bf16", "hw": hw, "cache": DiskCache(tmp_path), "verify_strict": True}
    spec = "norm/rmsnorm_bwd_saved"
    with pytest.warns(RuntimeWarning, match="portable schedule"), pytest.raises(RuntimeError, match="rejected"):
        jit.compile_kernel(spec, **args)
    assert verified.call_count == 2
    assert verified.call_args_list[0].args[2] != verified.call_args_list[1].args[2]
    for explicit in ({"q_vec": [0]}, {"schedule_overrides": {"block_size": 128}}):
        verified.reset_mock()
        with pytest.raises(RuntimeError, match="rejected"):
            jit.compile_kernel(spec, **args, **explicit)
        assert verified.call_count == 1
    jit.subprocess.run.assert_not_called()


@pytest.mark.parametrize("mode", ["autotune", "min-memory", "max-autotune"])
def test_example_inputs_keep_cpu_fallback_and_respect_raise(mode, monkeypatch):
    from types import SimpleNamespace

    from cubeans.integrations import compile_backend
    from cubeans.ops import torch_ops

    monkeypatch.setattr(torch_ops, "_CONFIG", torch_ops.get_runtime_config())
    monkeypatch.setattr(
        compile_backend,
        "get_hardware_summary",
        lambda: SimpleNamespace(backend="cpu", has_nvcc=False, nvcc_path=None),
    )
    messages = []
    monkeypatch.setattr(compile_backend, "warn_once", lambda key, message: messages.append(message))
    x = torch.randn(4, 6)
    model = cubeans.nn.RMSNorm(6)
    expected = model(x)
    actual = cubeans.compile(model, mode=mode, example_inputs=(x,), inductor=False)(x)
    torch.testing.assert_close(actual, expected)
    assert len(messages) == 1 and "Autotuning requires CUDA" in messages[0]
    with pytest.raises(RuntimeError, match="Autotuning requires CUDA"):
        cubeans.compile(model, mode=mode, example_inputs=(x,), fallback="raise")
