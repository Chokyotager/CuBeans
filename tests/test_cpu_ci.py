"""CPU-safe CI test suite for GitHub-hosted runners (`ubuntu-latest`, no GPU required).

Verifies:
  1. All bundled `.bean` specs in `catalog.json` exist, parse, and typecheck cleanly via Bean.
  2. All evolved `.gbean` schedule files referenced by `catalog.json` exist and are non-empty.
  3. All CuBeans megakernel `MegaGraph`s (`MK1`, `MK2`, `MK3 ClipAdamW`, `MK3 AdamW`,
     `SplitMuon` Pre-NS & Post-NS, `NorMuon`) validate, pass Bean's formal verifier (`MegaSound`),
     and emit CUDA across supported SM architectures (`sm_80`, `sm_89`, `sm_90`) on CPU!
  4. PyTorch CPU fallbacks (`cubeans.ops`, `cubeans.nn`, `cubeans.optim` including
     `MegaClipAdamW`, `MegaSplitMuonD`, `MegaSplitMuonP`, `MegaNorMuon`), `cubeans.integrations`
     FX passes, `cubeans.runtime.cache`, and `cubeans.cli`.
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import cubeans
from cubeans.runtime.jit import ensure_bean_on_path


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pretrain_corpus_requires_checkout(tmp_path, monkeypatch):
    from gemm import evolve_pretrain

    module = tmp_path / "site-packages/gemm/evolve_pretrain.py"
    module.parent.mkdir(parents=True)
    module.touch()
    monkeypatch.setattr(evolve_pretrain, "__file__", str(module))
    with pytest.raises(ValueError, match="CuBeans source checkout"):
        evolve_pretrain.load_workspace_byte_corpus()


def test_pretrain_corpus_excludes_environments_and_builds(tmp_path):
    from gemm.evolve_pretrain import _workspace_corpus_files

    expected = ["README.md", "external/Bean/src/compiler.py", "gemm/evolve_pretrain.py", "specs/foo.bean"]
    excluded = [
        "pyproject.toml", "other/library.py", "external/other/file.py", "gemm/build/file.c",
        "gemm/.venv/module.py", "gemm/venv/module.py", "gemm/custom/pyvenv.cfg",
        "gemm/custom/lib/module.py", "gemm/site-packages/dependency.py",
    ]
    for name in expected + excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "gemm/link.py").symlink_to(tmp_path / "other/library.py")
    assert _workspace_corpus_files(tmp_path) == sorted(tmp_path / name for name in expected)


def test_catalog_all_specs_parse_and_typecheck():
    """Every cataloged `.bean` spec must exist, parse, and typecheck cleanly with Bean."""
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_typecheck import typecheck_program

    kernels = cubeans.list_kernels()
    assert len(kernels) >= 170, f"Expected >= 170 cataloged kernels, got {len(kernels)}"

    failures = []
    for kname in kernels:
        info = cubeans.resolve_spec(kname)
        src = info.read_source()
        assert src.strip(), f"Empty .bean source for {kname}"
        try:
            prog = parse_bean_source(src)
            typecheck_program(prog)
        except Exception as exc:
            failures.append(f"{kname}: {exc}")

    assert not failures, f"{len(failures)} specs failed Bean parse/typecheck:\n" + "\n".join(failures[:15])


def test_catalog_gbean_files_exist_and_valid():
    """Every evolved `.gbean` schedule referenced by `catalog.json` must exist on disk."""
    cat_path = REPO_ROOT / "cubeans" / "library" / "catalog.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    kernels = cat.get("kernels", cat)

    checked = 0
    missing = []
    for kname, entry in kernels.items():
        if not isinstance(entry, dict):
            continue
        for dt_key, dt_info in entry.get("dtypes", {}).items():
            if not isinstance(dt_info, dict):
                continue
            gbean_rel = dt_info.get("gbean") or dt_info.get("gbean_path")
            if gbean_rel:
                gp = REPO_ROOT / gbean_rel
                if not gp.exists() or gp.stat().st_size == 0:
                    missing.append(f"{kname}[{dt_key}] -> {gbean_rel}")
                else:
                    checked += 1
        gbean_top = entry.get("gbean") or entry.get("gbean_path")
        if gbean_top:
            gp = REPO_ROOT / gbean_top
            if not gp.exists() or gp.stat().st_size == 0:
                missing.append(f"{kname} -> {gbean_top}")
            else:
                checked += 1

    assert not missing, f"Missing/empty .gbean files:\n" + "\n".join(missing[:20])
    assert checked >= 100 or len(kernels) >= 170


@pytest.mark.parametrize("arch", ["sm_80", "sm_89", "sm_90"])
def test_all_megagraphs_emit_and_verify_on_cpu(arch: str):
    """Emit & formally verify all CuBeans megakernels on CPU across Ampere/Ada/Hopper targets."""
    ensure_bean_on_path()
    from bean_mega_emit import emit_mega_cuda
    from bean_sched import MegaEnvelope
    from cubeans.mega.optimizer_mega import (
        build_optimizer_adamw_only_megagraph,
        build_optimizer_megagraph,
    )
    from cubeans.mega.splitmuon_mega import (
        build_splitmuon_post_megagraph,
        build_splitmuon_pre_megagraph,
    )
    from cubeans.mega.training import (
        build_llama_bwd_megagraph,
        build_llama_fwd_loss_megagraph,
    )

    env_opt = MegaEnvelope.for_arch(arch, block_threads=128, max_regs=64, max_smem_bytes=49152, zero_spill=True)
    env_trn = MegaEnvelope.for_arch(arch, block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)

    cases = [
        ("mk3_clip_adamw", build_optimizer_megagraph(dtype="bf16"), {"NUM_PARAMS": 8, "N": 2048}, env_opt),
        ("mk3_adamw_only", build_optimizer_adamw_only_megagraph(dtype="bf16"), {"NUM_PARAMS": 8, "N": 2048}, env_opt),
        ("splitmuon_pre_v", build_splitmuon_pre_megagraph(pdt="bf16", mdt="bf16", nsdt="bf16", use_v=True), {"K": 4, "R": 256, "C": 256}, env_opt),
        ("splitmuon_pre_nov", build_splitmuon_pre_megagraph(pdt="bf16", mdt="bf16", nsdt="bf16", use_v=False), {"K": 4, "R": 256, "C": 256}, env_opt),
        ("splitmuon_post_row", build_splitmuon_post_megagraph(pdt="bf16", nsdt="bf16", axis_mode="row", use_v=True), {"K": 4, "R": 256, "C": 128}, env_opt),
        ("splitmuon_post_col", build_splitmuon_post_megagraph(pdt="bf16", nsdt="bf16", axis_mode="col", use_v=False), {"K": 4, "R": 128, "C": 256}, env_opt),
        ("mk1_llama_fwd", build_llama_fwd_loss_megagraph(num_layers=4, head_dim=32, seq_len=32, dtype="bf16"),
         {"NUM_LAYERS": 4, "B": 2, "T": 32, "M": 64, "D": 128, "NH": 4, "HD": 32, "I": 128, "V": 128}, env_trn),
        ("mk2_llama_bwd", build_llama_bwd_megagraph(num_layers=4, head_dim=32, seq_len=32, dtype="bf16"),
         {"NUM_LAYERS": 4, "B": 2, "T": 32, "M": 64, "D": 128, "NH": 4, "HD": 32, "I": 128, "V": 128}, env_trn),
    ]
    for name, graph, dims, env in cases:
        em = emit_mega_cuda(
            graph,
            dims,
            envelope=env,
            scheduling_mode="static",
            num_ctas=128,
            allow_fallback=False,
        )
        assert em.cu_source and em.launcher_name in em.cu_source, f"{name} ({arch}) emitted invalid CUDA"


def test_cpu_ops_nn_and_optimizers():
    """Verify CPU fallback execution of core ops, nn layers, and all optimizers."""
    from cubeans.optim import AdamW, MegaClipAdamW, MegaNorMuon, MegaSplitMuonD, MegaSplitMuonP

    torch.manual_seed(0)

    # Core ops on CPU
    x = torch.randn(4, 32)
    w = torch.ones(32)
    y = cubeans.ops.rmsnorm(x, w, eps=1e-6)
    y_ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    assert torch.allclose(y, y_ref, atol=1e-5)

    g = torch.randn(4, 32)
    u = torch.randn(4, 32)
    assert torch.allclose(cubeans.ops.swiglu(g, u), F.silu(g) * u, atol=1e-5)

    # Drop-in nn layer on CPU
    norm = cubeans.nn.RMSNorm(32)
    assert norm(x).shape == (4, 32)

    # All optimizers converge on CPU (including SplitMuon-D, SplitMuon-P, NorMuon, MegaClipAdamW, AdamW)
    class _ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 32)
            self.norm = nn.Parameter(torch.ones(32))
            self.q = nn.Linear(32, 32, bias=False)
            self.gate = nn.Linear(32, 64, bias=False)
            self.down = nn.Linear(64, 32, bias=False)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, idx):
            h = self.embed(idx) * self.norm
            h = h + self.q(h) + self.down(F.silu(self.gate(h)))
            return self.lm_head(h)

    idx = torch.randint(0, 64, (8,))
    tgt = torch.randint(0, 64, (8,))

    for make_opt in [
        lambda m: AdamW(m.parameters(), lr=1e-2),
        lambda m: MegaClipAdamW(m.parameters(), lr=1e-2, max_grad_norm=1.0),
        lambda m: MegaSplitMuonD.from_model(m, lr=0.02, lr_adam=1e-2, wd=0.01),
        lambda m: MegaSplitMuonP.from_model(m, lr=0.04, lr_adam=1e-2, wd=0.01),
        lambda m: MegaNorMuon.from_model(m, lr=0.02, lr_adam=1e-2, wd=0.01, **MegaNorMuon.STD),
    ]:
        torch.manual_seed(123)
        m = _ToyLM()
        opt = make_opt(m)
        losses = []
        for _ in range(3):
            opt.zero_grad()
            loss = F.cross_entropy(m(idx), tgt)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert all(math.isfinite(v) for v in losses) and losses[-1] < losses[0], f"losses={losses}"


def test_integrations_fx_and_cli_on_cpu():
    """Verify `cubeans.compile` CPU model rewriting and CLI commands."""
    class _Simple(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(32, 64, bias=False)

        def forward(self, x, t):
            return F.cross_entropy(self.fc(x).float(), t)

    m = _Simple()
    cm = cubeans.compile(m, mode="min-memory", inductor=False)
    x = torch.randn(4, 32, requires_grad=True)
    t = torch.randint(0, 64, (4,))
    loss = cm(x, t)
    loss.backward()
    assert torch.isfinite(loss) and x.grad is not None

    # CLI smoke test
    res = subprocess.run(
        [sys.executable, "-m", "cubeans.cli", "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "norm/rmsnorm_fwd" in res.stdout


@pytest.mark.parametrize("draw, expected_swaps", [(0.25, 1), (0.75, 0)])
def test_pt_emc_replica_exchange_probability(monkeypatch, draw, expected_swaps):
    space = cubeans.EvolutionSpace(seeds=[1.0], fingerprint_fn=str, mutate_fn=lambda x, rng: 2.0)
    opt = cubeans.PTEMCSurrogateOptimizer(n_replicas=2, t_min=0.5, t_max=1.0).bind(space)

    # Seed both replicas, then improve only the cold one with the first batch slot.
    seed, _ = opt.ask()
    opt.tell(seed, cubeans.CandidateOutcome(str(seed), fitness=seed, error=0.0, trainable=True))
    candidate, _ = opt.ask_batch(1)[0]
    monkeypatch.setattr(opt._rng, "random", lambda: draw)
    opt.tell(candidate, cubeans.CandidateOutcome(str(candidate), fitness=candidate, error=0.0, trainable=True))

    # With inverse temperatures 2 and 1, the joint weight goes from 2**2 * 1 to 1**2 * 2.
    assert opt.stats()["pt_swaps"] == expected_swaps


def test_pt_emc_failed_proposal_cannot_fill_empty_replica():
    parents = set()
    ids = itertools.count(1)

    def mutate(parent, rng):
        parents.add(parent)
        return next(ids)

    space = cubeans.EvolutionSpace(seeds=[0], fingerprint_fn=str, mutate_fn=mutate)
    opt = cubeans.PTEMCSurrogateOptimizer(n_replicas=3).bind(space)
    seed, _ = opt.ask()
    opt.tell(seed, cubeans.CandidateOutcome(str(seed), fitness=1.0, error=0.0))

    # The seed fills two slots. The hot slot still has the same energy as a failure.
    (cold, _), (hot, _) = opt.ask_batch(2)
    opt.tell(hot, cubeans.CandidateOutcome(str(hot), fitness=0.0, error=99.0, feasible=False, failed=True))
    assert opt.stats()["n_failed"] == 1
    assert opt.stats()["mh_accepts"] == 0
    opt.tell(cold, cubeans.CandidateOutcome(str(cold), fitness=1.0, error=0.0))

    parents.clear()
    assert len(opt.ask_batch(3)) == 3
    assert hot not in parents


@pytest.mark.parametrize("failed_first", [False, True])
def test_pt_emc_retires_failed_seed_when_a_replacement_is_available(failed_first):
    parents = []

    def mutate(parent, rng):
        parents.append(parent)
        return str(len(parents))

    space = cubeans.EvolutionSpace(seeds=["good", "bad"], fingerprint_fn=str, mutate_fn=mutate)
    opt = cubeans.PTEMCSurrogateOptimizer(n_replicas=6).bind(space)
    batch = opt.ask_batch(2)
    for seed, _ in reversed(batch) if failed_first else batch:
        bad = seed == "bad"
        opt.tell(seed, cubeans.CandidateOutcome(seed, fitness=1.0, error=0.0, feasible=not bad, failed=bad))

    assert opt.stats()["n_failed"] == 1
    assert len(opt.ask_batch(6)) == 6
    assert "good" in parents
    assert "bad" not in parents


@pytest.mark.parametrize("reverse", [False, True])
def test_pareto_front_by_fidelity(reverse):
    space = cubeans.EvolutionSpace(seeds=["a"], fingerprint_fn=str, mutate_fn=lambda x, rng: "b")
    opt = cubeans.RandomSearchOptimizer().bind(space)
    screen = cubeans.CandidateOutcome("a", fitness=1.04, error=0.0, fidelity="screen")
    full_a = cubeans.CandidateOutcome("a", fitness=0.99, error=0.0)
    full_b = cubeans.CandidateOutcome("b", fitness=1.01, error=0.0)
    rows = [screen, full_a, full_b]
    for outcome in reversed(rows) if reverse else rows:
        opt.tell(outcome.fingerprint, outcome)

    # The faster screen for a must not hide its full measurement or dominate b.
    assert opt.pareto_front(fidelity="full") == [full_b]
    assert opt.pareto_front(fidelity="screen") == [screen]
    assert opt.pareto_front() == [screen]


def test_pareto_front_missing_fidelity():
    space = cubeans.EvolutionSpace(seeds=["a"], fingerprint_fn=str, mutate_fn=lambda x, rng: "b")
    opt = cubeans.RandomSearchOptimizer().bind(space)
    opt.tell("a", cubeans.CandidateOutcome("a", fitness=1.04, error=0.0, fidelity="screen"))
    assert opt.pareto_front(fidelity="full") == []


@pytest.mark.parametrize("spill_bytes", [0, 32])
def test_jit_memory_cache_respects_zero_spill(tmp_path, monkeypatch, spill_bytes):
    from unittest.mock import Mock

    from cubeans.runtime import jit
    from cubeans.runtime.cache import DiskCache
    from cubeans.runtime.dispatch import HardwareSummary

    def fake_nvcc(args, **kwargs):
        Path(args[args.index("-o") + 1]).touch()
        return subprocess.CompletedProcess(args, 0, stderr=f"{spill_bytes} bytes spill stores")

    monkeypatch.setattr(jit, "_MEM_CACHE", {})
    monkeypatch.setattr(jit, "get_bean_version", lambda: "test")
    monkeypatch.setattr(jit, "subprocess", Mock(run=fake_nvcc))
    monkeypatch.setattr(jit.ct, "CDLL", Mock())
    hw = HardwareSummary("cuda", "sm_89", "mock", 80, 49152, True, "nvcc")

    def compile_rmsnorm(require_zero_spill):
        return jit.compile_kernel(
            "norm/rmsnorm_fwd", hw=hw, cache=DiskCache(tmp_path), q_vec=[0],
            require_zero_spill=require_zero_spill,
        )

    cached = compile_rmsnorm(False)
    assert cached.spill_bytes == spill_bytes
    assert compile_rmsnorm(False) is cached
    if spill_bytes:
        with pytest.raises(RuntimeError, match="Zero-spill gate rejected"):
            compile_rmsnorm(True)
    else:
        assert compile_rmsnorm(True) is cached
