"""Automatic host C++ builder & loader for `_cubeans_C` (`TORCH_LIBRARY` zero-overhead dispatcher).

Compiles `cubeans/csrc/cubeans_dispatch.cpp` once with `g++ -O3 -shared -fPIC` into
`~/.cache/cubeans/ext/` (keyed by source hash + PyTorch/Python ABI) and loads it cleanly.
Contains ZERO CUDA kernels; it only `dlopen`s Bean-compiled `.so` kernels and dispatches
them straight from C++ on PyTorch's active CUDA stream.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from typing import Any, Optional
import warnings

from cubeans.runtime.cache import get_default_cache

_NATIVE_MOD: Optional[Any] = None
_LOAD_ATTEMPTED: bool = False


def _ext_source_path() -> Path:
    return Path(__file__).resolve().parent.parent / "csrc" / "cubeans_dispatch.cpp"


def _find_compatible_cxx() -> Optional[str]:
    env_cxx = os.environ.get("CXX", "").strip()
    if env_cxx:
        return env_cxx
    # If running inside a Conda env whose bundled libstdc++.so.6 lacks GLIBCXX_3.4.32
    # (emitted by GCC 13+ <iostream>), prefer g++-12/11/10 if installed.
    conda_libstd = Path(sys.executable).resolve().parent.parent / "lib" / "libstdc++.so.6"
    need_older_gcc = False
    if conda_libstd.exists():
        try:
            data = conda_libstd.read_bytes()
            if b"GLIBCXX_3.4.32" not in data:
                need_older_gcc = True
        except Exception:
            pass
    cands = ("g++-12", "g++-11", "g++-10", "g++", "c++") if need_older_gcc else ("g++", "c++", "g++-12", "g++-11", "g++-10")
    for c in cands:
        p = shutil.which(c)
        if p:
            return p
    return None


def load_native_dispatcher(*, force_rebuild: bool = False) -> Optional[Any]:
    """Compile (if not cached) and return the `_cubeans_C` pybind11/TORCH_LIBRARY module."""
    global _NATIVE_MOD, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED and not force_rebuild:
        return _NATIVE_MOD
    _LOAD_ATTEMPTED = True

    if os.environ.get("CUBEANS_DISABLE_CPP_DISPATCH", "").strip() in ("1", "true", "yes"):
        return None

    src = _ext_source_path()
    if not src.exists():
        return None

    import torch

    if not torch.cuda.is_available():
        return None

    cxx = _find_compatible_cxx()
    if not cxx:
        return None

    src_bytes = src.read_bytes()
    abi_flag = "1" if getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True) else "0"
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    key = hashlib.sha256(
        src_bytes + f"|{torch.__version__}|abi={abi_flag}|{py_tag}|{cxx}".encode("utf-8")
    ).hexdigest()[:16]

    ext_dir = get_default_cache().root / "ext"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = ext_dir / f"_cubeans_C_{key}{ext_suffix}"

    if not so_path.exists() or force_rebuild:
        # CPU-only installations and cache hits need no C++ build tooling.
        try:
            import torch.utils.cpp_extension as ce
            inc_paths = list(ce.include_paths("cuda"))
            lib_paths = list(ce.library_paths("cuda"))
        except (ImportError, OSError, RuntimeError) as exc:
            warnings.warn(f"[cubeans] C++ dispatcher dependencies unavailable ({exc}), using Python custom_op.", RuntimeWarning)
            return None
        py_inc = sysconfig.get_path("include")
        if py_inc and py_inc not in inc_paths:
            inc_paths.append(py_inc)

        tmp_so = so_path.with_suffix(f".{os.getpid()}.tmp.so")
        cmd = [
            cxx, "-O3", "-std=c++17", "-shared", "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi_flag}",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            "-DTORCH_EXTENSION_NAME=_cubeans_C",
            "-Wno-unused-function",
            *[f"-I{p}" for p in inc_paths],
            str(src),
            *[f"-L{p}" for p in lib_paths],
            *[f"-Wl,-rpath,{p}" for p in lib_paths],
            "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-ltorch_python", "-ldl",
            "-o", str(tmp_so),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                warnings.warn(
                    f"[cubeans] C++ TORCH_LIBRARY dispatcher build failed; falling back to Python custom_op:\n{r.stderr[:1200]}",
                    RuntimeWarning,
                )
                return None
            os.replace(tmp_so, so_path)
        except Exception as exc:
            tmp_so.unlink(missing_ok=True)
            warnings.warn(
                f"[cubeans] C++ TORCH_LIBRARY dispatcher build error ({exc}); falling back to Python custom_op.",
                RuntimeWarning,
            )
            return None

    try:
        spec = importlib.util.spec_from_file_location("_cubeans_C", str(so_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NATIVE_MOD = mod
        return mod
    except Exception as exc:
        warnings.warn(f"[cubeans] Failed to load _cubeans_C ({exc}); falling back to Python custom_op.", RuntimeWarning)
        return None
