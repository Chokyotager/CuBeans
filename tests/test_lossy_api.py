"""End-to-end GPU tests for the unified CuBeans Lossy Evolution API (`cubeans.evolve.api`).

Verifies:
  1. `cubeans.evolve_einsum("m k, n k -> m n", ...)` (trainable `.cbean`, autograd, `.save`/`.load_cbean`, `torch.compile`).
  2. `cubeans.evolve_op(F.scaled_dot_product_attention, ..., fp8_only=True)` (FP8 FlashAttention, autograd, `.cbean`).
  3. `cubeans.evolve_op(custom_fn, ...)` via generic PyTorch FX -> `.bean` transpiler (`SwiGLU` & `RMSNorm`).
  4. `cubeans.compile(model, mode="lossy", ...)` end-to-end training step (`loss.backward()` + `AdamW.step()`).
"""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import cubeans


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_evolve_einsum_autograd_cbean_and_compile(tmp_path: Path):
    op = cubeans.evolve_einsum(
        "m k, n k -> m n",
        shapes={"m": 512, "n": 512, "k": 512},
        trainable=True,
        target=cubeans.AccuracySpec(max_rmse=0.50, min_cosine=0.90),
        budget=4,
        verbose=False,
    )
    assert len(op.pareto) >= 1
    clean_op = op.cleanest()

    # Forward + autograd backward
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = clean_op(x, w)
    assert y.shape == (512, 512) and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    (y.float() ** 2).mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

    # Save & reload `.cbean` (`cbean 1`)
    cbean_p = clean_op.save(tmp_path / "evolved_gemm.cbean")
    assert cbean_p.read_text().startswith("cbean 1\n")
    reloaded = cubeans.load_cbean(cbean_p)
    y2 = reloaded(x.detach(), w.detach())
    assert torch.allclose(y.detach().float(), y2.float(), atol=1e-2, rtol=1e-2)

    # Verify torch.compile compatibility via @torch.library.custom_op (no graph-break crash!)
    compiled_fn = torch.compile(lambda a, b: reloaded(a, b) + 1.0)
    y3 = compiled_fn(x.detach(), w.detach())
    assert y3.shape == (512, 512) and torch.isfinite(y3).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_evolve_op_fp8_attention_and_cbean_roundtrip(tmp_path: Path):
    from gemm.sparse_evo.attn_cbean import make_realistic_attn_inputs

    Q, K, V, dO = make_realistic_attn_inputs(2, 4, 512, 128, torch.device("cuda"), seed=19)
    attn = cubeans.evolve_op(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        (Q, K, V),
        name="test_fp8_attn",
        trainable=True,
        fp8_only=True,
        target=cubeans.AccuracySpec(max_rmse=0.50, min_cosine=0.90),
        budget=3,
        verbose=False,
    )
    assert len(attn.pareto) >= 1

    q_ = Q.detach().clone().requires_grad_(True)
    k_ = K.detach().clone().requires_grad_(True)
    v_ = V.detach().clone().requires_grad_(True)
    o = attn(q_, k_, v_)
    assert o.shape == Q.shape and torch.isfinite(o).all()
    o.backward(dO)
    assert torch.isfinite(q_.grad).all() and torch.isfinite(k_.grad).all() and torch.isfinite(v_.grad).all()

    p = attn.save(tmp_path / "fp8_attn.cbean")
    assert p.read_text().startswith("cbean 1\n")
    reloaded = cubeans.load_cbean(p)
    o2 = reloaded(Q, K, V)
    assert torch.allclose(o.detach().float(), o2.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_evolve_op_generic_fx_transpiler_swiglu_and_rmsnorm(tmp_path: Path):
    # 1. Custom fused SwiGLU elementwise op via generic FX -> .bean transpiler
    g = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    u = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    swiglu_ref = lambda a, b: (F.silu(a.float()) * b.float()).to(torch.bfloat16)
    op_sw = cubeans.evolve_op(
        swiglu_ref,
        (g, u),
        name="fx_swiglu",
        trainable=False,
        target=cubeans.AccuracySpec(max_rmse=0.05, min_cosine=0.99),
        budget=4,
        verbose=False,
    )
    out_sw = op_sw(g, u)
    ref_sw = swiglu_ref(g, u)
    assert float((out_sw.float() - ref_sw.float()).norm() / (ref_sw.float().norm() + 1e-8)) < 0.05
    p_sw = op_sw.save(tmp_path / "fx_swiglu.cbean")
    assert torch.allclose(out_sw.float(), cubeans.load_cbean(p_sw)(g, u).float(), atol=1e-3)

    # 2. Custom RMSNorm row-reduction op via generic FX -> .bean transpiler (`tile_fold`)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    rms_ref = lambda a, wt: (a.float() * torch.rsqrt(a.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wt.float()).to(torch.bfloat16)
    op_rms = cubeans.evolve_op(
        rms_ref,
        (x, w),
        name="fx_rmsnorm",
        trainable=False,
        target=cubeans.AccuracySpec(max_rmse=0.05, min_cosine=0.99),
        budget=3,
        verbose=False,
    )
    out_rms = op_rms(x, w)
    ref_rms = rms_ref(x, w)
    assert float((out_rms.float() - ref_rms.float()).norm() / (ref_rms.float().norm() + 1e-8)) < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compile_model_lossy_mode(tmp_path: Path):
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(512, 1024, bias=False)
            self.fc2 = nn.Linear(1024, 512, bias=False)

        def forward(self, x):
            return self.fc2(F.silu(self.fc1(x)))

    model = TinyMLP().to("cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 128, 512, device="cuda", dtype=torch.bfloat16)
    compiled_m = cubeans.compile(
        model,
        mode="lossy",
        example_inputs=x,
        lossy_budget=4,
        use_torch_compile=False,
    )
    assert hasattr(compiled_m, "_cubeans_lossy_ops")
    assert isinstance(compiled_m.fc1, cubeans.EvolvedLinear)

    opt = torch.optim.AdamW(compiled_m.parameters(), lr=1e-3)
    opt.zero_grad()
    y = compiled_m(x)
    loss = (y.float() ** 2).mean()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss).item()
    assert torch.isfinite(compiled_m.fc1.weight.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_evolution_constraints_oversight(tmp_path: Path):
    # 1. Default EvolutionConstraints() must be 100% free rein
    default_c = cubeans.EvolutionConstraints()
    assert default_c.is_free_rein()

    # 2. Strictly constrained GEMM: BF16-only, dense-only, tc_mma-only, symmetric backward, schedule-only
    gemm_cons = cubeans.EvolutionConstraints(
        allowed_cores=("tc_mma",),
        allowed_dtypes=("bf16",),
        allowed_sparsity=("dense",),
        allow_asymmetric_bwd=False,
        allow_bytecode_mutation=False,
        allow_const_mutation=False,
        max_regs_per_thread=255,
        max_smem_bytes=100_000,
    )
    assert not gemm_cons.is_free_rein()
    op = cubeans.evolve_einsum(
        "m k, n k -> m n",
        shapes={"m": 512, "n": 512, "k": 512},
        trainable=True,
        target=cubeans.AccuracySpec(max_rmse=0.50, min_cosine=0.90),
        constraints=gemm_cons,
        budget=3,
        verbose=False,
    )
    assert len(op.pareto) >= 1
    for pt in op.pareto:
        g = pt.genome
        for leg in ("fwd", "dx", "dw"):
            assert g[leg]["dtype"] == "bf16"
            assert float(g[leg]["k_frac"]) >= 0.999
            assert int(g[leg]["fold_k"]) == 1
        assert g["fwd"]["dtype"] == g["dx"]["dtype"] == g["dw"]["dtype"]

    # Audit metadata must persist inside saved `.cbean` (`cbean 1`)
    p = op.save(tmp_path / "constrained_gemm.cbean")
    reloaded = cubeans.load_cbean(p)
    assert reloaded.constraints is not None
    assert reloaded.constraints["allowed_dtypes"] == ["bf16"]
    assert reloaded.constraints["allowed_cores"] == ["tc_mma"]
    assert reloaded.constraints["allowed_sparsity"] == ["dense"]
    assert reloaded.constraints["allow_asymmetric_bwd"] is False

    # 3. Strictly constrained Attention: FP8 dense-only, symmetric backward
    from gemm.sparse_evo.attn_cbean import make_realistic_attn_inputs
    Q, K, V, _ = make_realistic_attn_inputs(2, 4, 512, 128, torch.device("cuda"), seed=23)
    attn_cons = cubeans.EvolutionConstraints(
        allowed_dtypes=("f8e4m3",),
        allowed_sparsity=("dense",),
        allow_asymmetric_bwd=False,
    )
    attn = cubeans.evolve_op(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        (Q, K, V),
        name="constrained_fp8_dense_attn",
        trainable=True,
        constraints=attn_cons,
        budget=2,
        verbose=False,
    )
    assert len(attn.pareto) >= 1
    for pt in attn.pareto:
        assert pt.genome["mode"] == "dense"
        assert pt.genome["fwd_dtype"] == "f8e4m3"
        assert float(pt.genome["bwd_window_ratio"]) >= 0.999

    # 4. Verify ptxas register cap enforcement directly
    from gemm.sparse_evo.free_rein import _compile_single_gbean, make_minimal_gbean_v2
    with pytest.raises(RuntimeError, match="Register cap exceeded"):
        _compile_single_gbean(make_minimal_gbean_v2(), max_regs_per_thread=1)


def test_evolutionary_optimizers_unit_and_reuse():
    """Fast CPU unit test for all reusable EvolutionaryOptimizer classes + custom subclassing."""
    # Toy 2-mechanism + 2-schedule-knob problem where schedule polish unlocks higher fitness
    def _fp(g):
        return f"{g['mech']}:{g['x']}:{g['s']}"

    def _mut(g, rng):
        return {
            "mech": rng.choice(("fast_mech", "clean_mech")),
            "x": max(0, min(10, g["x"] + rng.choice((-2, -1, 1, 2)))),
            "s": rng.randint(0, 7),
        }

    def _sched_mut(g, rng):
        return {"mech": g["mech"], "x": g["x"], "s": (g["s"] + rng.choice((-1, 1, 2))) % 8}

    def _xover(a, b, rng):
        return {"mech": rng.choice((a["mech"], b["mech"])), "x": a["x"], "s": b["s"]}

    def _feats(g):
        return [1.0 if g["mech"] == "fast_mech" else 0.0, float(g["x"]), float(g["s"])]

    def _eval(g):
        # Optimal schedule is s == 4; fast_mech has higher fitness & slightly higher error
        sched_bonus = 1.0 - abs(g["s"] - 4) * 0.15
        if g["mech"] == "fast_mech":
            fit = 1.5 + 0.1 * g["x"] + sched_bonus
            err = 0.25 + 0.01 * g["x"]
        else:
            fit = 1.0 + 0.05 * g["x"] + sched_bonus
            err = 0.02 + 0.005 * g["x"]
        return cubeans.CandidateOutcome(
            fingerprint=_fp(g),
            fitness=fit,
            error=err,
            cosine=max(0.0, 1.0 - err * 0.2),
            feasible=(err <= 0.32),
            trainable=(err <= 0.30),
            mechanism=g["mech"],
        )

    space = cubeans.EvolutionSpace(
        seeds=[{"mech": "fast_mech", "x": 2, "s": 0}, {"mech": "clean_mech", "x": 2, "s": 0}],
        fingerprint_fn=_fp,
        mutate_fn=_mut,
        crossover_fn=_xover,
        schedule_mutate_fn=_sched_mut,
        mechanism_fn=lambda g: g["mech"],
        features_fn=_feats,
        continuous_get_fn=lambda g: [float(g["x"]), float(g["s"])],
        continuous_set_fn=lambda g, v: {
            "mech": g["mech"],
            "x": max(0, min(10, int(round(v[0])))),
            "s": max(0, min(7, int(round(v[1])))),
        },
    )

    for name in ("pt_emc", "bilevel_surrogate", "surrogate_map_elites", "map_elites", "random"):
        opt = cubeans.resolve_optimizer(name).bind(space, seed=7)
        for _ in range(10):
            batch = opt.ask_batch(3)
            if not batch:
                break
            for cand, _tag in batch:
                opt.tell(cand, _eval(cand))
        st = opt.stats()
        assert st["n_evaluated"] >= 20
        assert len(opt.pareto_front()) >= 1
        if name == "pt_emc":
            assert st["n_replicas"] == 8
            assert st["surrogate_active"] is True
            assert st["mh_accepts"] >= 1
            assert st["pareto_hv"] > 0.0
            assert st["cma_updates"] >= 1
        if name == "bilevel_surrogate":
            assert st["inner_schedule_evals"] >= 1
            assert st["surrogate_active"] is True
        if name == "surrogate_map_elites":
            assert st["surrogate_active"] is True

    # Default optimizer is PTEMCSurrogateOptimizer
    assert isinstance(cubeans.resolve_optimizer(None), cubeans.PTEMCSurrogateOptimizer)

    # Verify stateless reuse: passing one configured optimizer instance twice clones cleanly!
    shared_opt = cubeans.PTEMCSurrogateOptimizer(n_replicas=6, inner_schedule_steps=2, warmup_evals=6, pool_size=16)
    o1 = cubeans.resolve_optimizer(shared_opt).bind(space, seed=11)
    o2 = cubeans.resolve_optimizer(shared_opt).bind(space, seed=11)
    assert o1 is not shared_opt and o1 is not o2
    assert o1.ask()[0] == o2.ask()[0]

    # Verify unified discrete schema proposer (SurrogateMAPElites inherits EvolutionaryOptimizer + SchemaOptimizerAdapter)
    from dataclasses import dataclass as _dc
    @_dc
    class _Knob:
        values: tuple
        @property
        def limit(self):
            return len(self.values)
    @_dc
    class _Schema:
        knobs: list
        def default_vector(self):
            return [0] * len(self.knobs)

    from cubeans.evolve import make_schema_proposer
    sch = _Schema(knobs=[_Knob((16, 32, 64)), _Knob((2, 4, 8)), _Knob(("a", "b"))])
    p_def = make_schema_proposer(sch, optimizer=None, objective="speed", seed=3)
    assert isinstance(p_def, cubeans.EvolutionaryOptimizer)
    p_pt = make_schema_proposer(sch, optimizer="pt_emc", objective="speed", seed=3)
    b0 = p_pt.initial_batch(3)
    assert len(b0) == 3
    for q in b0:
        p_pt.tell(q, feasible=True, latency_ms=1.0 + sum(q) * 0.1, mem_score=1024)
    b1 = p_pt.ask(2)
    assert len(b1) >= 1 and p_pt.stats()["optimizer"] == "pt_emc"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_evolve_api_with_pluggable_optimizer_and_cbean_stats(tmp_path: Path):
    opt = cubeans.PTEMCSurrogateOptimizer(n_replicas=4, inner_schedule_steps=1, warmup_evals=4, pool_size=16)
    op = cubeans.evolve_einsum(
        "m k, n k -> m n",
        shapes={"m": 512, "n": 512, "k": 512},
        trainable=True,
        optimizer=opt,
        constraints=cubeans.EvolutionConstraints(allowed_dtypes=("bf16", "i8"), allowed_sparsity=("dense",)),
        budget=4,
        verbose=False,
    )
    assert op.optimizer_stats is not None
    assert op.optimizer_stats["optimizer"] == "pt_emc"
    assert op.optimizer_stats["n_replicas"] == 4
    assert op.optimizer_stats["n_evaluated"] >= 1

    # Persists optimizer_stats across `.cbean` save/load round-trip
    p = op.save(tmp_path / "opt_gemm.cbean")
    reloaded = cubeans.load_cbean(p)
    assert reloaded.optimizer_stats is not None
    assert reloaded.optimizer_stats["optimizer"] == "pt_emc"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bean_052_sp24_and_mixed_mc_end_to_end(tmp_path: Path):
    """Verify Bean 0.5.2 `contract_sp24` (f8e4m3, i8, bf16 + pure-Bean 2:4 compressor) and `mixed_mc`."""
    from gemm.sparse_evo.free_rein import compile_gbean_v2_pair, make_gbean_v2_pair
    from gemm.sparse_evo.stage1_pareto import _error_metrics, make_realistic_training_pair

    dev = torch.device("cuda:0")
    A, B = make_realistic_training_pair(512, 512, 512, device=dev, seed=77)
    ref = (A.float() @ B.float().t()).contiguous()

    # 1. Direct pure-Bean sp24 execution across f8e4m3, i8, bf16 + mixed_mc
    for dt, sel in (("f8e4m3", "sp24"), ("i8", "sp24"), ("bf16", "sp24"), ("i8", "mixed_mc")):
        pr = make_gbean_v2_pair(dt, k_selector=sel)
        comp = compile_gbean_v2_pair(pr, require_zero_spill=True)
        out = comp(A, B)
        assert out.shape == (512, 512) and out.dtype == torch.bfloat16 and torch.isfinite(out).all()
        rmse, cos = _error_metrics(out, ref)
        assert cos > 0.97, f"{dt}/{sel} cosine too low: {cos}"
        assert rmse < 0.25, f"{dt}/{sel} rmse too high: {rmse}"

    # 2. Full CuBeans API evolution constrained strictly to Bean 0.5.2 2:4 sparse (`sp24`) + .cbean save/reload
    op = cubeans.evolve_einsum(
        "m k, n k -> m n",
        shapes={"m": 512, "n": 512, "k": 512},
        trainable=True,
        constraints=cubeans.EvolutionConstraints(allowed_dtypes=("f8e4m3", "i8"), allowed_sparsity=("sp24",)),
        budget=2,
        verbose=False,
    )
    assert len(op.pareto) >= 1
    assert op.active.genome["fwd"]["k_selector"] == "sp24"
    x = A.detach().clone().requires_grad_(True)
    w = B.detach().clone().requires_grad_(True)
    y = op(x, w)
    assert torch.isfinite(y).all()
    (y.float() ** 2).mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

    cbean_p = op.save(tmp_path / "sp24_gemm.cbean")
    assert cbean_p.read_text().startswith("cbean 1\n")
    reloaded = cubeans.load_cbean(cbean_p)
    assert torch.allclose(y.detach().float(), reloaded(A, B).float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_universal_unbiased_metrics_api_gemm_and_sdpa(tmp_path: Path):
    """Verify universal zero-corpus metrics (pers_bias, log_norm, adam_cycle, muon_cycle, step_var)
    are wired into AccuracySpec, EvolvedOp.select(), evolve_op/evolve_einsum, load_cbean, and fullgraph torch.compile."""
    spec = cubeans.AccuracySpec.universal(
        max_pers_bias=0.12,
        max_log_norm=0.15,
        max_adam_cycle=0.28,
        max_muon_cycle=0.28,
        max_fwd_err=0.08,
    )
    assert spec.mode == "unbiased"

    # 1. Universal Unbiased GEMM via evolve_einsum
    gemm_op = cubeans.evolve_einsum(
        "m k, n k -> m n",
        shapes={"m": 512, "n": 512, "k": 512},
        trainable=True,
        target=spec,
        budget=2,
        verbose=False,
    )
    assert gemm_op.kind == "unbiased_gemm"
    assert len(gemm_op.pareto) >= 1
    pt_g = gemm_op.active
    assert pt_g.pers_bias is not None and pt_g.mean_log_norm is not None
    assert pt_g.adam_cycle is not None and pt_g.muon_cycle is not None and pt_g.step_var is not None
    assert "pb=" in gemm_op.summary() and "muon=" in gemm_op.summary()

    sel_g = gemm_op.select(max_pers_bias=0.20, max_log_norm=0.20, max_adam_cycle=0.35, max_muon_cycle=0.35)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    fn_g = torch.compile(lambda a, b: (sel_g(a, b).float() ** 2).mean(), fullgraph=True)
    loss_g = fn_g(x, w)
    loss_g.backward()
    assert torch.isfinite(loss_g).item() and torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()

    gp = sel_g.save(tmp_path / "unbiased_gemm.cbean")
    assert gp.read_text().startswith("cbean 1\n")
    rg = cubeans.load_cbean(gp)
    assert rg.kind == "unbiased_gemm" and rg.active.pers_bias is not None

    # 2. Universal Unbiased SDPA via evolve_op
    Q = torch.randn(1, 4, 512, 128, device="cuda", dtype=torch.bfloat16)
    K = torch.randn(1, 4, 512, 128, device="cuda", dtype=torch.bfloat16)
    V = torch.randn(1, 4, 512, 128, device="cuda", dtype=torch.bfloat16)
    sdpa_op = cubeans.evolve_op(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        (Q, K, V),
        name="test_usdpa_api",
        trainable=True,
        target=spec,
        budget=2,
        verbose=False,
    )
    assert sdpa_op.kind == "unbiased_sdpa"
    assert len(sdpa_op.pareto) >= 1
    pt_s = sdpa_op.active
    assert pt_s.pers_bias is not None and pt_s.fwd_err is not None and pt_s.adam_cycle is not None

    sel_s = sdpa_op.select(max_pers_bias=0.08, max_fwd_err=0.08, max_log_norm=0.15)
    q_ = Q.detach().clone().requires_grad_(True)
    k_ = K.detach().clone().requires_grad_(True)
    v_ = V.detach().clone().requires_grad_(True)
    fn_s = torch.compile(lambda a, b, c: (sel_s(a, b, c).float() ** 2).mean(), fullgraph=True)
    loss_s = fn_s(q_, k_, v_)
    loss_s.backward()
    assert torch.isfinite(loss_s).item() and torch.isfinite(q_.grad).all() and torch.isfinite(k_.grad).all() and torch.isfinite(v_.grad).all()

    sp = sel_s.save(tmp_path / "unbiased_sdpa.cbean")
    assert sp.read_text().startswith("cbean 1\n")
    rs = cubeans.load_cbean(sp)
    assert rs.kind == "unbiased_sdpa" and rs.active.pers_bias is not None
