"""CPU-only regression tests for shared disk caches."""

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
import threading

import pytest

from cubeans.runtime.cache import DiskCache


def _save(root, barrier, key):
    cache = DiskCache(root)
    cache.stats()  # All workers start with the same stale snapshot.
    barrier.wait(timeout=60)
    cache.save_tuned_schedule(key, "sm_89", "bf16", {"q_vec": [1]})


def test_process_writes(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [ctx.Process(target=_save, args=(tmp_path, barrier, key)) for key in ("a", "b")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=90)
        assert worker.exitcode == 0
    assert DiskCache(tmp_path).stats()["tuned_schedules"] == 2


def test_thread_writes(tmp_path):
    barrier = threading.Barrier(8)
    with ThreadPoolExecutor(8) as pool:
        tasks = [pool.submit(_save, tmp_path, barrier, str(i)) for i in range(8)]
        for task in tasks:
            task.result()
    assert DiskCache(tmp_path).stats()["tuned_schedules"] == 8


def test_existing_cache_tracks_updates_and_clear(tmp_path):
    reader = DiskCache(tmp_path)
    writer = DiskCache(tmp_path)
    reader.tuned_path.write_text('{"a::sm_89::bf16::default": {"q_vec": [1]}}')
    assert reader.get_tuned_schedule("a", "sm_89", "bf16") == {"q_vec": [1]}
    writer.save_tuned_schedule("b", "sm_89", "bf16", {"q_vec": [2]})
    assert reader.get_tuned_schedule("b", "sm_89", "bf16") == {"q_vec": [2]}
    reader.save_tuned_schedule("c", "sm_89", "bf16", {"q_vec": [3]})
    assert writer.stats()["tuned_schedules"] == 3
    writer.clear(clear_tuned=True)
    assert reader.stats()["tuned_schedules"] == 0


def test_clear_does_not_resurrect_old_schedules(tmp_path):
    cache = DiskCache(tmp_path)
    cache.save_tuned_schedule("old", "sm_89", "bf16", {"q_vec": [1]})
    barrier = threading.Barrier(2)
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(_save, tmp_path, barrier, "new")
        barrier.wait(timeout=60)
        cache.clear(clear_tuned=True)
        task.result()
    # Either operation can win, but the old key must be gone in both cases.
    assert DiskCache(tmp_path).get_tuned_schedule("old", "sm_89", "bf16") is None


def test_failed_replace_preserves_snapshot(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path)
    cache.save_tuned_schedule("a", "sm_89", "bf16", {"q_vec": [1]})

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        cache.save_tuned_schedule("b", "sm_89", "bf16", {"q_vec": [2]})
    assert cache.stats()["tuned_schedules"] == 1
    assert DiskCache(tmp_path).stats()["tuned_schedules"] == 1
    assert not list(cache.tuned_dir.glob("*.tmp"))


def test_concurrent_metadata_writes(tmp_path, monkeypatch):
    cache = DiskCache(tmp_path)
    path = tmp_path / "kernel.meta.json"
    barrier = threading.Barrier(2)
    replace = os.replace

    def simultaneous_replace(src, dst):
        barrier.wait(timeout=10)
        replace(src, dst)

    monkeypatch.setattr(os, "replace", simultaneous_replace)
    entries = [{"regs": 16}, {"regs": 32}]
    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(cache.write_meta, path, entry) for entry in entries]
        for task in tasks:
            task.result()
    assert json.loads(path.read_text()) in entries


def test_invalid_schedule_file_is_not_overwritten(tmp_path):
    cache = DiskCache(tmp_path)
    cache.tuned_path.write_text('{"unfinished":')
    assert cache.get_tuned_schedule("a", "sm_89", "bf16") is None
    with pytest.raises(ValueError):
        cache.save_tuned_schedule("a", "sm_89", "bf16", {"q_vec": [1]})
    assert cache.tuned_path.read_text() == '{"unfinished":'
