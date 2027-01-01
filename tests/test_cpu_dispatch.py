"""Exercise shape selection and cache invalidation without launching CUDA."""

from functools import partial
from types import SimpleNamespace

import pytest

import cubeans
from cubeans.ops import torch_ops
from cubeans.runtime.cache import DiskCache
from cubeans.runtime.dispatch import select_schedule

SPEC = "norm/rmsnorm_fwd_stats"
ARCH = "sm_86"


def _save(cache, rows, q, regime="default"):
    cache.save_tuned_schedule(SPEC, ARCH, "bf16", {"q_vec": [q], "shapes": {"D": 64, "R": rows}}, regime)


def test_shapes_survive_restart_retuning_and_regime_selection(tmp_path):
    cache = DiskCache(tmp_path)
    _save(cache, 5, 1)
    _save(cache, 6, 2)
    _save(cache, 5, 3)
    _save(cache, 7, 4)
    _save(cache, 5, 5, "min_memory")
    cache = DiskCache(tmp_path)
    assert cache.stats()["tuned_schedules"] == 4
    assert cache.get_tuned_schedule(SPEC, ARCH, "bf16")["q_vec"] == [4]
    hw = SimpleNamespace(backend="cuda", has_nvcc=True, arch=ARCH)

    def pick(rows, regime="default"):
        return select_schedule(
            cubeans.resolve_spec(SPEC), dtype="bf16", hw=hw, dims={"R": rows, "D": 64}, cache=cache, regime=regime
        ).q_vec

    assert [pick(n) for n in (5, 6, 7, 8)] == [[3], [2], [4], [4]]
    assert pick(5, "min_memory") == [5]
    assert pick(6, "custom") == [2]
    cache.save_tuned_schedule(SPEC, ARCH, "bf16", {"q_vec": [9]})
    assert pick(5) == [9]


@pytest.fixture
def isolated_dispatch(monkeypatch, tmp_path):
    cache = DiskCache(tmp_path)
    hw = SimpleNamespace(arch=ARCH, backend="cuda", has_nvcc=True)
    monkeypatch.setattr(torch_ops, "get_default_cache", lambda: cache)
    monkeypatch.setattr(torch_ops, "get_hardware_summary", lambda: hw)
    monkeypatch.setattr(torch_ops, "_CONFIG", dict(torch_ops._CONFIG, memory_mode="default", fallback="pytorch"))
    monkeypatch.setattr(torch_ops, "_NATIVE", None)
    monkeypatch.setattr(torch_ops, "_FAST_KERNEL_CACHE", {})
    monkeypatch.setattr(torch_ops, "_FAILED_JIT_KEYS", set())
    monkeypatch.setattr(torch_ops, "warn_once", lambda *a: None)
    torch_ops.clear_fast_kernel_cache()
    yield cache
    torch_ops.clear_fast_kernel_cache()


def test_dynamic_sizes_do_not_fill_hot_cache_or_share_failed_shape(monkeypatch, isolated_dispatch):
    cache = isolated_dispatch
    _save(cache, 5, 1)
    _save(cache, 6, 2)
    _save(cache, 7, 3)
    _save(cache, 8, 3)
    lookups = []

    def compile_one(spec, *, dims, **kwargs):
        lookups.append(dims)
        if dims["R"] == 6:
            raise RuntimeError("invalid schedule")
        return cache.get_tuned_schedule(spec, ARCH, "bf16", shapes=dims)["q_vec"]

    monkeypatch.setattr(torch_ops, "compile_kernel", compile_one)

    def load(rows):
        return torch_ops._try_get_kernel(SPEC, dtype="bf16", dims={"R": rows, "D": 64})

    assert load(6) is None and load(6) is None
    assert load(5) == [1]
    assert all(load(rows) == [3] for rows in range(7, 207))
    assert len(lookups) == 3
    _save(cache, 5, 4)
    torch_ops.clear_fast_kernel_cache()
    assert load(5) == [4] and load(7) == [3]


def test_native_registration_passes_ordered_dimensions_and_invalidates_on_policy_change(
    monkeypatch, isolated_dispatch
):
    records, clears = [], []

    class Dispatcher:
        def __getattr__(self, name):
            if name.startswith("OP_"):
                return name
            raise AttributeError(name)

        def register_kernel(self, *args):
            records.append(args)

        def clear_kernels(self):
            clears.append(True)

    _save(isolated_dispatch, 5, 1)
    _save(isolated_dispatch, 6, 2)
    monkeypatch.setattr(torch_ops, "_NATIVE", Dispatcher())
    result = SimpleNamespace(
        so_path="probe.so", kernel_name="probe", grid_expr=("1", "1", "1"), dim_names=("R", "D")
    )
    monkeypatch.setattr(torch_ops, "compile_kernel", lambda *args, **kwargs: result)
    torch_ops._native_load_kernel("OP_RMSNORM_FWD", 0, "bf16", [5, 64], device=3)
    assert records[0][-3:] == ([5, 64], [[5, 64]], 3)
    previous = torch_ops.get_runtime_config()
    next_strict = not previous["verify_strict"]
    torch_ops.set_runtime_config(verify_strict=next_strict)
    torch_ops.set_runtime_config(verify_strict=next_strict)
    assert len(clears) == 1
    assert not torch_ops._FAST_KERNEL_CACHE
    torch_ops.set_runtime_config(require_zero_spill=not previous["require_zero_spill"])
    assert len(clears) == 2
    with pytest.raises(ValueError):
        torch_ops.set_runtime_config(verify_strict=not next_strict, fallback="unknown")
    assert torch_ops.get_runtime_config()["verify_strict"] == next_strict


def test_parallel_writers_preserve_profiles_and_refresh_other_readers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    reader = DiskCache(tmp_path)
    _save(reader, 2, 0)
    assert reader.stats()["tuned_schedules"] == 1
    caches = [DiskCache(tmp_path) for _ in range(3)]

    def update(n):
        cache = caches[n % len(caches)]
        _save(cache, n + 2, n)
        cache.write_meta(tmp_path / "shared.meta.json", {"worker": n})

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(update, range(1, 37)))
    assert reader.stats()["tuned_schedules"] == 37
    assert reader.read_meta(tmp_path / "shared.meta.json")["worker"] in range(1, 37)
    for n in range(37):
        assert reader.get_tuned_schedule(SPEC, ARCH, "bf16", shapes={"R": n + 2, "D": 64})["q_vec"] == [n]
    caches[0].clear(clear_tuned=True)
    assert reader.stats()["tuned_schedules"] == 0
    assert not list(tmp_path.rglob("*.tmp"))


def test_failed_schedule_writes_do_not_publish_or_erase_results(tmp_path, monkeypatch):
    import os

    cache = DiskCache(tmp_path)
    _save(cache, 1, 1)
    assert cache.get_tuned_schedule(SPEC, ARCH, "bf16")["q_vec"] == [1]

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            _save(cache, 2, 2)
    assert not list(tmp_path.rglob("*.tmp"))
    assert cache.get_tuned_schedule(SPEC, ARCH, "bf16")["q_vec"] == [1]
    _save(cache, 2, 2)
    assert DiskCache(tmp_path).stats()["tuned_schedules"] == 2
    cache.tuned_path.write_text("invalid", encoding="utf-8")
    assert cache.get_tuned_schedule(SPEC, ARCH, "bf16") is None
    with pytest.raises(ValueError):
        _save(cache, 3, 3)
    assert cache.tuned_path.read_text(encoding="utf-8") == "invalid"


def test_jit_memory_hits_respect_spill_policy_cache_root_and_clear(tmp_path, monkeypatch):
    from cubeans.runtime import jit

    first, second = (DiskCache(tmp_path / name) for name in ("first", "second"))
    hw = SimpleNamespace(arch=ARCH, backend="cuda", has_nvcc=True)
    monkeypatch.setattr(jit, "_MEM_CACHE", {})
    monkeypatch.setattr(jit, "get_bean_version", lambda: "probe")
    monkeypatch.setattr(jit.ct, "CDLL", lambda path: SimpleNamespace(cubeans_launch_probe=SimpleNamespace()))
    library = first.kernels_dir / "probe.so"
    library.touch()
    meta = first.kernels_dir / "probe.meta.json"
    first.write_meta(
        meta,
        {
            "kernel_name": "probe",
            "param_specs": [],
            "dim_names": [],
            "regs": 20,
            "spill_bytes": 16,
            "smem_bytes": 0,
            "grid_expr": ["1"] * 3,
            "block_dims": [1] * 3,
        },
    )
    monkeypatch.setattr(first, "kernel_paths", lambda **kw: (library, meta))

    def miss(*args, **kwargs):
        raise RuntimeError("reached compilation")

    monkeypatch.setattr(jit, "_load_prog", miss)

    def get(cache, strict=False):
        return jit.compile_kernel(SPEC, q_vec=[], hw=hw, cache=cache, require_zero_spill=strict)

    permissive = get(first)
    assert permissive.cache_hit and get(first) is permissive
    with pytest.raises(RuntimeError, match="reached compilation"):
        get(first, strict=True)
    with pytest.raises(RuntimeError, match="reached compilation"):
        get(second)
    first.clear()
    with pytest.raises(RuntimeError, match="reached compilation"):
        get(first)


def test_split_k_shim_uses_stream_ordered_workspace_and_preserves_launch_error():
    from cubeans.runtime.jit import _build_launcher_shim, ensure_bean_on_path

    ensure_bean_on_path()
    tensor = SimpleNamespace(dtype="f32", name="Y", shape=["N"])
    launch = SimpleNamespace(grid_expr=["1"] * 3, block_dims=[64, 1, 1], dynamic_smem_bytes=65536)
    module = SimpleNamespace(name="probe", launch=launch, splitk_reduce_km=SimpleNamespace(launch=launch))
    shim, _, _ = _build_launcher_shim(
        prog=SimpleNamespace(inputs=[], outputs=[tensor]),
        tp=SimpleNamespace(dims=["N"]),
        km=module,
        atomic_outputs=set(),
    )
    assert "static float*" not in shim
    assert shim.index("cudaMallocAsync") < shim.index("probe_partial<<<") < shim.index("probe_reduce<<<")
    assert shim.index("probe_reduce<<<") < shim.index("cudaFreeAsync(__ws_buf, stream)")
    assert "cudaFuncSetAttribute(probe_partial" in shim
    assert "launch_err == cudaSuccess ? free_err : launch_err" in shim


@pytest.mark.parametrize("kind", ["stores", "loads"])
def test_spill_gate_audits_every_ptxas_entry_point(tmp_path, monkeypatch, kind):
    from unittest.mock import Mock

    from cubeans.runtime import dispatch, jit

    stderr = (
        f"0 bytes spill stores, 0 bytes spill loads\nUsed 20 registers\n16 bytes spill {kind}\nUsed 48 registers\n"
    )
    monkeypatch.setattr(jit, "_MEM_CACHE", {})
    monkeypatch.setattr(jit, "get_bean_version", lambda: "probe")
    monkeypatch.setattr(
        jit, "subprocess", Mock(run=Mock(return_value=SimpleNamespace(returncode=0, stderr=stderr)))
    )
    hw = dispatch.HardwareSummary("cuda", "sm_89", "mock", 80, 49152, True, "nvcc")
    with pytest.raises(RuntimeError, match="regs=48, spill=16B"):
        jit.compile_kernel(SPEC, dtype="bf16", hw=hw, cache=DiskCache(tmp_path), q_vec=[])


@pytest.mark.parametrize("bad", [
    "null",
    '{"shape_variants": null}',
    '{"shape_variants": [{}]}',
    '{"shape_variants": [{"shapes": {"R": [2]}}]}',
    '{"shapes": {"D": 9223372036854775808}}',
])
def test_malformed_profiles_do_not_break_readers_or_get_overwritten(tmp_path, bad):
    cache = DiskCache(tmp_path)
    data = '{"profile": ' + bad + "}"
    cache.tuned_path.write_text(data, encoding="utf-8")
    assert cache.stats()["tuned_schedules"] == 0
    with pytest.raises(ValueError, match="Invalid schedule cache"):
        _save(cache, 8, 1)
    assert cache.tuned_path.read_text(encoding="utf-8") == data


def test_invalid_dimensions_do_not_replace_a_working_profile(tmp_path):
    cache = DiskCache(tmp_path)
    _save(cache, 2, 1)
    with pytest.raises(ValueError, match="Invalid schedule dimensions"):
        _save(cache, [3], 2)
    assert cache.get_tuned_schedule(SPEC, ARCH, "bf16")["shapes"]["R"] == 2


def test_missing_ptxas_report_cannot_satisfy_zero_spill(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    from cubeans.runtime import dispatch, jit

    def nvcc(cmd, **kwargs):
        Path(cmd[cmd.index("-o") + 1]).touch()
        return SimpleNamespace(returncode=0, stderr="Used 32 registers")

    monkeypatch.setattr(jit, "_MEM_CACHE", {})
    monkeypatch.setattr(jit, "get_bean_version", lambda: "probe")
    monkeypatch.setattr(jit, "subprocess", Mock(run=nvcc))
    monkeypatch.setattr(jit.ct, "CDLL", Mock())
    hw = dispatch.HardwareSummary("cuda", "sm_89", "mock", 80, 49152, True, "nvcc")
    kwargs = {"dtype": "bf16", "hw": hw, "cache": DiskCache(tmp_path), "q_vec": []}
    assert jit.compile_kernel(SPEC, require_zero_spill=False, **kwargs).spill_bytes == -1
    for clear_memory in (False, True):
        if clear_memory:
            jit._MEM_CACHE.clear()
        with pytest.raises(RuntimeError, match="Missing ptxas spill report"):
            jit.compile_kernel(SPEC, **kwargs)


def test_fast_dispatch_separates_abi_arch_and_failure_keys(monkeypatch):
    hw = SimpleNamespace(arch="sm_89", backend="cuda", has_nvcc=True)
    monkeypatch.setattr(torch_ops, "get_hardware_summary", lambda: hw)
    monkeypatch.setattr(torch_ops, "_FAST_KERNEL_CACHE", {})
    monkeypatch.setattr(torch_ops, "_FAILED_JIT_KEYS", set())
    monkeypatch.setitem(torch_ops._CONFIG, "fallback", "pytorch")
    monkeypatch.setattr(torch_ops, "warn_once", lambda *a: None)
    compiled = []

    def compile_one(spec, **kw):
        compiled.append(kw)
        if kw["fp_contract"] == "bad":
            raise ValueError("unsupported")
        return object()

    monkeypatch.setattr(torch_ops, "compile_kernel", compile_one)
    load = partial(torch_ops._try_get_kernel, "test", dtype="native")
    assert load(fp_contract="bad") is None and load(fp_contract="bad") is None
    a = load(dtype_map={"x": "f16", "y": "bf16"})
    assert a is not None and load(dtype_map={"y": "bf16", "x": "f16"}) is a
    b = load(dtype_map={"x": "bf16", "y": "bf16"})
    assert b is not a
    hw.arch = "sm_90"
    assert load(dtype_map={"x": "f16", "y": "bf16"}) is not a
    assert len(compiled) == 4
