"""Importing CPU operators must not require a C++ extension build toolchain."""

import sys

import torch

from cubeans.runtime import native


def test_cpu_dispatch_skips_extension_tooling(monkeypatch):
    monkeypatch.delenv("CUBEANS_DISABLE_CPP_DISPATCH", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(native, "_LOAD_ATTEMPTED", False)
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", None)
    assert native.load_native_dispatcher() is None
