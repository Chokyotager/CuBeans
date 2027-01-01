"""Persistent host disk cache for compiled `.so` kernels and locally autotuned schedules.

Layout under `~/.cache/cubeans` (or `$CUBEANS_CACHE_DIR`):
  <cache_dir>/
    kernels/<bean_ver>/<arch>/<spec_hash>_<sched_hash>_<dtype>.so
    kernels/<bean_ver>/<arch>/<spec_hash>_<sched_hash>_<dtype>.meta.json
    tuned/schedules.json
    tuned/schedules.lock
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Optional


def get_cache_dir() -> Path:
    env = os.environ.get("CUBEANS_CACHE_DIR", "").strip()
    base = Path(env).expanduser() if env else (Path.home() / ".cache" / "cubeans")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _write_json(path: Path, data: Dict[str, Any], *, sort_keys: bool = False) -> None:
    # A unique sibling keeps replacement atomic even for writers in the same process.
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    try:
        with tmp:
            json.dump(data, tmp, indent=2, sort_keys=sort_keys)
            tmp.write("\n")
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _version(st: os.stat_result) -> tuple[int, int, int, int]:
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size


def _valid_shapes(shapes: Any) -> bool:
    # The dispatch cache hashes the sorted dimension pairs and passes them to
    # the C++ loader as signed 64-bit integers.
    return isinstance(shapes, dict) and all(
        isinstance(key, str) and type(size) is int and 0 <= size < 2**63
        for key, size in shapes.items()
    )


def _valid_schedule(entry: Any) -> bool:
    """Validate the profile structure before indexing or updating an existing cache."""
    if not isinstance(entry, dict) or ("shapes" in entry and not _valid_shapes(entry["shapes"])):
        return False
    profiles = entry.get("shape_variants", [])
    return isinstance(profiles, list) and all(
        isinstance(profile, dict) and _valid_shapes(profile.get("shapes"))
        and "shape_variants" not in profile
        for profile in profiles
    )


class DiskCache:
    """Persistent kernel cache with atomic metadata writes and serialized schedule updates."""

    def __init__(self, root: Optional[Path] = None):
        self.root = (root or get_cache_dir()).expanduser()
        self.kernels_dir = self.root / "kernels"
        self.tuned_dir = self.root / "tuned"
        self.tuned_path = self.tuned_dir / "schedules.json"
        self.kernels_dir.mkdir(parents=True, exist_ok=True)
        self.tuned_dir.mkdir(parents=True, exist_ok=True)
        self._tuned_mem: Optional[tuple[tuple[int, int, int, int], Dict[str, Any]]] = None

    @staticmethod
    def hash_dict(obj: Any) -> str:
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def kernel_paths(
        self,
        *,
        bean_ver: str,
        arch: str,
        spec_hash: str,
        sched_hash: str,
        dtype: str,
        strict_v1: bool = False,
    ) -> tuple[Path, Path]:
        sub = self.kernels_dir / bean_ver / arch
        sub.mkdir(parents=True, exist_ok=True)
        suffix = "_strict" if strict_v1 else ""
        stem = f"{spec_hash}_{sched_hash}_{dtype}{suffix}"
        return sub / f"{stem}.so", sub / f"{stem}.meta.json"

    def write_meta(self, meta_path: Path, meta: Dict[str, Any]) -> None:
        _write_json(meta_path, meta)

    def read_meta(self, meta_path: Path) -> Optional[Dict[str, Any]]:
        if not meta_path.exists():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    # ---- Locally autotuned schedules (~/.cache/cubeans/tuned/schedules.json) ----

    def _tuned_lock(self):
        from filelock import FileLock

        # Lock a stable sibling: the JSON file itself is replaced or removed.
        return FileLock(self.tuned_dir / "schedules.lock")

    def _load_tuned_all(self, *, refresh: bool = False) -> Dict[str, Any]:
        snapshot = self._tuned_mem
        try:
            if not refresh and snapshot is not None and _version(self.tuned_path.stat()) == snapshot[0]:
                return snapshot[1]
            with self.tuned_path.open(encoding="utf-8") as f:
                # Tag the data with the opened file's identity, even if another
                # writer replaces the path while this reader parses the JSON.
                version = _version(os.fstat(f.fileno()))
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            if refresh:
                raise  # Never overwrite a file we couldn't read during an update.
            return {}
        if not isinstance(data, dict) or not all(_valid_schedule(entry) for entry in data.values()):
            if refresh:
                raise ValueError(f"Invalid schedule cache at {self.tuned_path}")
            return {}
        if not refresh:
            self._tuned_mem = (version, data)
        return data

    @staticmethod
    def tuned_key(spec_id: str, arch: str, dtype: str, regime: str = "default") -> str:
        return f"{spec_id}::{arch}::{dtype}::{regime}"

    def get_tuned_schedule(
        self,
        spec_id: str,
        arch: str,
        dtype: str,
        regime: str = "default",
        *,
        shapes: dict[str, int] | None = None,
    ) -> Optional[Dict[str, Any]]:
        """Prefer the exact dimensions and fall back to the latest schedule."""
        data = self._load_tuned_all()
        entry = data.get(self.tuned_key(spec_id, arch, dtype, regime)) or data.get(
            self.tuned_key(spec_id, arch, dtype, "default")
        )
        if entry and shapes and entry.get("shapes") != shapes:
            for variant in entry.get("shape_variants", ()):
                if variant.get("shapes") == shapes:
                    return variant
        return entry

    def save_tuned_schedule(
        self,
        spec_id: str,
        arch: str,
        dtype: str,
        entry: Dict[str, Any],
        regime: str = "default",
    ) -> None:
        key = self.tuned_key(spec_id, arch, dtype, regime)
        with self._tuned_lock():
            data = self._load_tuned_all(refresh=True)
            previous = data.get(key)
            current = dict(entry)
            current.pop("shape_variants", None)
            if not _valid_schedule(current):
                raise ValueError("Invalid schedule dimensions")
            # The latest shape stays at the top level for older readers.
            # Each other shape keeps its own most recent measurement.
            if previous and previous.get("shapes") and current.get("shapes"):
                variants = [*previous.pop("shape_variants", ()), previous]
                others = [v for v in variants if v.get("shapes") != current["shapes"]]
                if others:
                    current["shape_variants"] = others
            data[key] = current
            _write_json(self.tuned_path, data, sort_keys=True)
            self._tuned_mem = None

    def stats(self) -> Dict[str, Any]:
        so_files = list(self.kernels_dir.rglob("*.so"))
        total_bytes = sum(p.stat().st_size for p in so_files if p.exists())
        tuned = self._load_tuned_all()
        return {
            "cache_dir": str(self.root),
            "compiled_kernels": len(so_files),
            "compiled_mb": round(total_bytes / (1024 * 1024), 3),
            "tuned_schedules": sum(1 + len(e.get("shape_variants", ())) for e in tuned.values()),
        }

    def clear(self, *, clear_tuned: bool = False) -> None:
        with self._tuned_lock():
            if self.kernels_dir.exists():
                shutil.rmtree(self.kernels_dir)
                self.kernels_dir.mkdir(parents=True, exist_ok=True)
            if clear_tuned:
                self.tuned_path.unlink(missing_ok=True)
                self._tuned_mem = None


_DEFAULT_CACHE: Optional[DiskCache] = None


def get_default_cache() -> DiskCache:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = DiskCache()
    return _DEFAULT_CACHE
