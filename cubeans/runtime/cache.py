"""Persistent host disk cache for compiled `.so` kernels and locally autotuned schedules.

Layout under `~/.cache/cubeans` (or `$CUBEANS_CACHE_DIR`):
  <cache_dir>/
    kernels/<bean_ver>/<arch>/<spec_hash>_<sched_hash>_<dtype>.so
    kernels/<bean_ver>/<arch>/<spec_hash>_<sched_hash>_<dtype>.meta.json
    tuned/schedules.json
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Optional


def get_cache_dir() -> Path:
    env = os.environ.get("CUBEANS_CACHE_DIR", "").strip()
    base = Path(env).expanduser() if env else (Path.home() / ".cache" / "cubeans")
    base.mkdir(parents=True, exist_ok=True)
    return base


class DiskCache:
    """Thread/process-safe persistent cache for compiled kernels and host-tuned schedules."""

    def __init__(self, root: Optional[Path] = None):
        self.root = (root or get_cache_dir()).expanduser()
        self.kernels_dir = self.root / "kernels"
        self.tuned_dir = self.root / "tuned"
        self.tuned_path = self.tuned_dir / "schedules.json"
        self.kernels_dir.mkdir(parents=True, exist_ok=True)
        self.tuned_dir.mkdir(parents=True, exist_ok=True)
        self._tuned_mem: Optional[Dict[str, Any]] = None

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
        tmp = meta_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, meta_path)

    def read_meta(self, meta_path: Path) -> Optional[Dict[str, Any]]:
        if not meta_path.exists():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    # ---- Locally autotuned schedules (~/.cache/cubeans/tuned/schedules.json) ----

    def _load_tuned_all(self) -> Dict[str, Any]:
        if self._tuned_mem is not None:
            return self._tuned_mem
        if not self.tuned_path.exists():
            self._tuned_mem = {}
            return self._tuned_mem
        try:
            data = json.loads(self.tuned_path.read_text(encoding="utf-8"))
            self._tuned_mem = data if isinstance(data, dict) else {}
        except Exception:
            self._tuned_mem = {}
        return self._tuned_mem

    def _save_tuned_all(self, data: Dict[str, Any]) -> None:
        self._tuned_mem = dict(data)
        tmp = self.tuned_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.tuned_path)

    @staticmethod
    def tuned_key(spec_id: str, arch: str, dtype: str, regime: str = "default") -> str:
        return f"{spec_id}::{arch}::{dtype}::{regime}"

    def get_tuned_schedule(
        self,
        spec_id: str,
        arch: str,
        dtype: str,
        regime: str = "default",
    ) -> Optional[Dict[str, Any]]:
        data = self._load_tuned_all()
        return data.get(self.tuned_key(spec_id, arch, dtype, regime)) or data.get(
            self.tuned_key(spec_id, arch, dtype, "default")
        )

    def save_tuned_schedule(
        self,
        spec_id: str,
        arch: str,
        dtype: str,
        entry: Dict[str, Any],
        regime: str = "default",
    ) -> None:
        data = self._load_tuned_all()
        data[self.tuned_key(spec_id, arch, dtype, regime)] = dict(entry)
        self._save_tuned_all(data)

    def stats(self) -> Dict[str, Any]:
        so_files = list(self.kernels_dir.rglob("*.so"))
        total_bytes = sum(p.stat().st_size for p in so_files if p.exists())
        tuned = self._load_tuned_all()
        return {
            "cache_dir": str(self.root),
            "compiled_kernels": len(so_files),
            "compiled_mb": round(total_bytes / (1024 * 1024), 3),
            "tuned_schedules": len(tuned),
        }

    def clear(self, *, clear_tuned: bool = False) -> None:
        if self.kernels_dir.exists():
            shutil.rmtree(self.kernels_dir)
            self.kernels_dir.mkdir(parents=True, exist_ok=True)
        if clear_tuned and self.tuned_path.exists():
            self.tuned_path.unlink(missing_ok=True)
            self._tuned_mem = {}


_DEFAULT_CACHE: Optional[DiskCache] = None


def get_default_cache() -> DiskCache:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = DiskCache()
    return _DEFAULT_CACHE
