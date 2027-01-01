"""GPU Verification Suite for Pure-Bean Evolved Sparse BF16 -> BF16 GEMM (`gemm.sparse_evo`)."""

from __future__ import annotations

from pathlib import Path
import random

import pytest
import torch

from gemm.sparse_evo import (
    ALL_BEAN_DTYPES,
    ALL_UNIVERSAL_OPS,
    BeanScheduleGene,
    EvolvedSparseLinear,
    GBeanFile,
    GBeanV2Pair,
    MiniSparseTransformer,
    SparseBranchGene,
    SparseGEMMGenome,
    SparseTrainingContext,
    bean_transpose_bf16,
    compile_gbean_v2,
    compile_gbean_v2_pair,
    compile_sparse_genome,
    crossover_gbean_v2,
    crossover_gbean_v2_pairs,
    format_gbean_file,
    format_gbean_v2_spec,
    gbean_v2_fingerprint,
    make_gbean_v2_pair,
    make_minimal_gbean_v2,
    make_realistic_training_pair,
    mutate_gbean_v2,
    mutate_gbean_v2_pair,
    parse_gbean_source,
    run_free_rein_evolution,
    run_stage1_pareto_evolution,
    run_stage2_training_validation,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def test_genome_roundtrip_mutation_and_crossover():
    rng = random.Random(7)
    g1 = SparseGEMMGenome.random(rng)
    g2 = SparseGEMMGenome.random(rng)
    assert SparseGEMMGenome.from_dict(g1.to_dict()).fingerprint() == g1.fingerprint()
    gm = g1.mutate(rng)
    gc = SparseGEMMGenome.crossover(g1, g2, rng)
    assert gm.ops_per_bf16_flop() > 0
    assert gc.ops_per_bf16_flop() > 0


@pytest.mark.parametrize(
    "branch",
    [
        SparseBranchGene(mechanism="dense_pack", compute_dtype="bf16", schedule=BeanScheduleGene.default_for("bf16")),
        SparseBranchGene(mechanism="dense_pack", compute_dtype="f8e4m3", schedule=BeanScheduleGene.default_for("f8e4m3")),
        SparseBranchGene(mechanism="dense_pack", compute_dtype="i8", schedule=BeanScheduleGene.default_for("i8")),
        SparseBranchGene(mechanism="k_fold", compute_dtype="bf16", fold_factor=2, schedule=BeanScheduleGene.default_for("bf16")),
        SparseBranchGene(mechanism="k_fold", compute_dtype="f8e4m3", fold_factor=2, schedule=BeanScheduleGene.default_for("f8e4m3")),
        SparseBranchGene(mechanism="k_fold", compute_dtype="i8", fold_factor=4, schedule=BeanScheduleGene.default_for("i8")),
        SparseBranchGene(mechanism="k_energy", compute_dtype="f8e4m3", k_keep=0.5, k_block=16, sample_rows=32, schedule=BeanScheduleGene.default_for("f8e4m3")),
        SparseBranchGene(mechanism="k_stride", compute_dtype="i8", k_keep=0.5, k_block=32, schedule=BeanScheduleGene.default_for("i8")),
        SparseBranchGene(mechanism="block_diag", compute_dtype="f8e4m3", groups=4, fold_factor=1, schedule=BeanScheduleGene.default_for("f8e4m3")),
        SparseBranchGene(mechanism="block_diag", compute_dtype="i8", groups=2, fold_factor=2, schedule=BeanScheduleGene.default_for("i8")),
        SparseBranchGene(mechanism="m_gather", compute_dtype="bf16", m_keep=0.5, m_selector="energy_topk", schedule=BeanScheduleGene.default_for("bf16", gathered=True)),
    ],
)
def test_all_pure_bean_sparse_mechanisms_execute_cleanly(branch: SparseBranchGene):
    M, N, K = 256, 256, 512
    A, B = make_realistic_training_pair(M, N, K, role="fwd", seed=11)
    ref = A.float() @ B.float().t()

    genome = SparseGEMMGenome(branches=(branch,))
    compiled = compile_sparse_genome(genome)
    # Every branch must synthesize pure .bean source
    assert compiled.all_bean_sources()
    for src in compiled.all_bean_sources().values():
        assert "bean " in src

    C = compiled(A, B, step=0)
    assert C.dtype == torch.bfloat16
    assert tuple(C.shape) == (M, N)
    assert torch.isfinite(C).all()
    # Dense BF16 / F8 / I8 should closely match exact reference
    rel_err = float((C.float() - ref).norm() / (ref.norm() + 1e-8))
    if branch.mechanism == "dense_pack":
        assert rel_err < 0.08, f"{branch.short_desc()} rel_err={rel_err}"
    else:
        # Sparse/folded approximations must still correlate positively with exact output
        cos = float(torch.nn.functional.cosine_similarity(C.float().reshape(-1), ref.reshape(-1), dim=0))
        assert cos > 0.25, f"{branch.short_desc()} cos={cos}"


def test_multibranch_and_gbean_v2_export(tmp_path: Path):
    g = SparseGEMMGenome(
        branches=(
            SparseBranchGene(mechanism="k_fold", compute_dtype="f8e4m3", fold_factor=2, seed=5, schedule=BeanScheduleGene.default_for("f8e4m3")),
            SparseBranchGene(mechanism="k_energy", compute_dtype="i8", k_keep=0.25, k_block=16, schedule=BeanScheduleGene.default_for("i8")),
        ),
        branch_weights=(0.6, 0.4),
        post_shrink=1e-4,
    )
    compiled = compile_sparse_genome(g)
    A, B = make_realistic_training_pair(256, 256, 512, seed=3)
    C = compiled(A, B, step=1)
    assert C.dtype == torch.bfloat16 and C.shape == (256, 256) and torch.isfinite(C).all()

    exported = compiled.export_gbean_v2(tmp_path / "gbean_out")
    assert any(k.endswith(".bean") for k in exported)
    assert any(k.endswith(".gbean") for k in exported)


def test_pure_bean_transpose_and_autograd_training_step():
    X = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    Xt = bean_transpose_bf16(X)
    assert torch.equal(Xt, X.t().contiguous())

    g = SparseGEMMGenome((
        SparseBranchGene(mechanism="k_fold", compute_dtype="f8e4m3", fold_factor=2, schedule=BeanScheduleGene.default_for("f8e4m3")),
    ))
    prog = compile_sparse_genome(g)
    tctx = SparseTrainingContext(fwd_prog=prog, dx_prog=prog, dw_prog=prog)
    layer = EvolvedSparseLinear(256, 256, tctx).cuda()
    x = torch.randn(4, 64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert y.dtype == torch.bfloat16 and y.shape == (4, 64, 256)
    loss = y.float().pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_two_stage_pipeline_smoke(tmp_path: Path):
    s1 = run_stage1_pareto_evolution(
        budget=6,
        shapes=(("fwd_smoke", 512, 512, 512),),
        bench_iters=3,
        out_json=tmp_path / "s1.json",
        export_gbean_dir=tmp_path / "gbean",
        verbose=False,
    )
    assert len(s1.pareto_front) >= 1
    assert (tmp_path / "s1.json").exists()

    s2 = run_stage2_training_validation(
        [r.__dict__ for r in s1.pareto_front],
        top_k=2,
        wall_budget_s=1.5,
        dim=256,
        n_layers=2,
        n_heads=4,
        mlp_dim=512,
        batch_size=4,
        seq_len=64,
        out_json=tmp_path / "s2.json",
        verbose=False,
    )
    assert s2["baseline"]["steps"] >= 1
    assert len(s2["ranked"]) >= 2
    assert (tmp_path / "s2.json").exists()


def test_free_rein_pure_gbean_v2_evolution(tmp_path: Path):
    from bean_gbean_v2 import UNIVERSAL_ISA_V2

    assert ALL_UNIVERSAL_OPS == tuple(UNIVERSAL_ISA_V2)
    assert {"contract", "contract_view", "contract_sp24"}.issubset(ALL_UNIVERSAL_OPS)
    assert "f4e2m1x2" in ALL_BEAN_DTYPES and "i8" in ALL_BEAN_DTYPES and "bf16" in ALL_BEAN_DTYPES

    # Minimal 42-byte native `.gbean v2` genome (zero v3, zero recipes!)
    gf = make_minimal_gbean_v2(seed_tc_mma=True)
    assert isinstance(gf, GBeanFile)
    assert gf.version == 2
    assert len(gf.genes) == 42

    # Official `.gbean v2` round-trip serialization
    v2_text = format_gbean_file(gf)
    assert v2_text.startswith("version 2\n")
    gf_rt = parse_gbean_source(v2_text)
    assert gbean_v2_fingerprint(gf_rt) == gbean_v2_fingerprint(gf)
    spec_text = format_gbean_v2_spec(gf)
    assert "version 2" in spec_text and "bean evo_gemm_v2" in spec_text

    # Exact baseline execution on GPU
    M, N, K = 512, 512, 512
    A, B = make_realistic_training_pair(M, N, K, role="fwd", seed=99)
    ref = A.float() @ B.float().t()
    C = compile_gbean_v2(gf)(A, B, step=0)
    assert C.dtype == torch.bfloat16 and tuple(C.shape) == (M, N) and torch.isfinite(C).all()
    rel_err = float((C.float() - ref).norm() / (ref.norm() + 1e-8))
    assert rel_err < 0.01

    # Verify byte-level + schedule + full-ISA + consts/iconsts mutation + crossover!
    gf_full = make_minimal_gbean_v2(seed_tc_mma=True, full_isa=True)
    assert gf_full.isa_dict is not None
    entries = gf_full.isa_dict.entries
    assert len(entries) == len(ALL_UNIVERSAL_OPS)
    assert {entry.op_name for entry in entries.values()} == set(ALL_UNIVERSAL_OPS)
    # Verify anchor preservation during multi-scale const & iconst mutation
    from gemm.sparse_evo.free_rein import _mutate_float_consts, _mutate_int_consts
    rng = random.Random(123)
    fc = list(gf.const_pool or [])
    ic = list(gf.int_const_pool or [])
    for _ in range(20):
        fc = _mutate_float_consts(fc, rng)
        ic = _mutate_int_consts(ic, rng)
        assert fc[:3] == [0.0, 1.0, -1.0]
        assert ic[:4] == [0, 1, 2, -1]
    assert fc != list(gf.const_pool or []) and ic != list(gf.int_const_pool or [])

    m1 = mutate_gbean_v2(gf, rng)
    m2 = mutate_gbean_v2(gf, rng)
    cx = crossover_gbean_v2(m1, m2, rng)
    assert parse_gbean_source(format_gbean_file(cx)).version == 2

    # Test co-evolved 2-file `.gbean v2` pair (1-pass INT8 pack + INT8 TC-MMA)
    pr = make_gbean_v2_pair("i8", k_frac=1.0, scale_mode="tensor")
    assert GBeanV2Pair.from_dict(pr.to_dict()).fingerprint() == pr.fingerprint()
    C_i8 = compile_gbean_v2_pair(pr)(A, B, step=0)
    assert C_i8.dtype == torch.bfloat16 and tuple(C_i8.shape) == (M, N) and torch.isfinite(C_i8).all()
    assert float((C_i8.float() - ref).norm() / (ref.norm() + 1e-8)) < 0.08

    pr_m = mutate_gbean_v2_pair(pr, rng)
    pr_x = crossover_gbean_v2_pairs(pr, pr_m, rng)
    assert pr_x.mm_gbean.version == 2

    # End-to-end pure `.gbean v2` pair co-evolution + standalone `.gbean` file export!
    res = run_free_rein_evolution(
        budget=12,
        max_error=0.25,
        shapes=(("fwd_v2", 512, 512, 512),),
        bench_iters=3,
        out_json=tmp_path / "v2_s1.json",
        export_v2_dir=tmp_path / "v2_genomes",
        verbose=False,
    )
    assert len(res.pareto_front) >= 1
    assert (tmp_path / "v2_s1.json").exists()
    assert any(p.suffix == ".gbean" for p in (tmp_path / "v2_genomes").rglob("*.gbean"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_joint_trainable_cbean_and_evolution(tmp_path: Path):
    """Joint `(Fwd, dX, dW)` `.cbean` capsule: CBean round-trip, autograd, dual gate, micro-probe, and evolution."""
    import random
    from bean_cbean import format_cbean, parse_cbean_text
    from gemm.sparse_evo.joint_cbean import (
        JointCBeanLinear,
        JointCBeanTrainingContext,
        JointTrainableCBean,
        compile_joint_cbean,
        crossover_joint_cbean,
        make_joint_cbean,
        mutate_joint_cbean,
        run_joint_cbean_evolution,
    )

    # 1. Build joint `.cbean` capsule and verify `cbean 1` serialization + round-trip + arena planning
    jc = make_joint_cbean(
        ("i8", 1.0, "tensor", "slice"),
        ("i8", 1.0, "tensor", "slice"),
        ("i8", 0.5, "row", "energy"),
        reuse_fwd_q=True,
        bwd_stream_overlap=True,
        fused_bwd_gather=True,
    )
    assert JointTrainableCBean.from_dict(jc.to_dict()).fingerprint() == jc.fingerprint()
    cap = jc.to_cbean_capsule("test_joint_linear")
    txt = format_cbean(cap)
    assert txt.startswith("cbean 1\n")
    cap_rt = parse_cbean_text(txt)
    assert cap_rt.name == "test_joint_linear" and cap_rt.bwd_dag is not None
    dims = {"M": 512, "N": 512, "K": 512, "MW": 256, "SW": 32}
    cap_rt.plan_arenas(dims, direction="fwd")
    cap_rt.plan_arenas(dims, direction="bwd")

    # 2. Verify autograd `(Fwd, dX, dW)` accuracy & gradient flow on GPU
    compiled = compile_joint_cbean(jc)
    jctx = JointCBeanTrainingContext(compiled)
    layer = JointCBeanLinear(512, 512, jctx).to("cuda")
    x = torch.randn(4, 128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert y.shape == (4, 128, 512) and y.dtype == torch.bfloat16 and torch.isfinite(y).all()
    loss = (y.float() ** 2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()

    # Check exact FP32 reference accuracy on all 3 legs (Y, dX, dW) on realistic heavy-tailed training tensors
    with torch.no_grad():
        x2, w2 = make_realistic_training_pair(512, 512, 512, role="fwd", seed=42)
        dy, _ = make_realistic_training_pair(512, 512, 512, role="bwd_dy", seed=99)
        y_hat, sv = compiled.forward_with_ctx(x2, w2)
        dx_hat, dw_hat = compiled.backward(x2, w2, dy, sv)
        y_ref = x2.float() @ w2.float().t()
        dx_ref = dy.float() @ w2.float()
        dw_ref = dy.float().t() @ x2.float()
        for hat, ref in ((y_hat, y_ref), (dx_hat, dx_ref), (dw_hat, dw_ref)):
            cos = float(torch.nn.functional.cosine_similarity(hat.float().reshape(-1), ref.reshape(-1), dim=0))
            rmse = float((hat.float() - ref).norm() / (ref.norm() + 1e-8))
            assert cos > 0.90 and rmse < 0.50

    # 3. Verify mutation & crossover
    rng = random.Random(42)
    m1 = mutate_joint_cbean(jc, rng)
    m2 = mutate_joint_cbean(jc, rng)
    cx = crossover_joint_cbean(m1, m2, rng)
    assert parse_cbean_text(format_cbean(cx.to_cbean_capsule("cx_test"))).bwd_dag is not None

    # 4. End-to-end joint evolution smoke test (dual gate rmse <= 0.5 & cos >= 0.9 + micro-train probe!)
    res = run_joint_cbean_evolution(
        budget=6,
        max_error=0.50,
        min_cosine=0.90,
        shapes=(("sq_512", 512, 512, 512),),
        bench_iters=3,
        run_micro_probe=True,
        out_json=tmp_path / "joint_s1.json",
        verbose=False,
    )
    assert res["n_evaluated"] == 6
    assert res["n_feasible"] >= 1
    assert res["n_trainable"] >= 1
    assert len(res["pareto_front"]) >= 1
    assert (tmp_path / "joint_s1.json").exists()
    assert any(p.suffix == ".cbean" for p in tmp_path.rglob("*.cbean"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lossy_attn_cbean_and_evolution(tmp_path: Path):
    """Joint `(Fwd, dQ, dK, dV)` lossy attention `.cbean` capsule vs FlashAttention-2 + micro-train probe."""
    import random
    from bean_cbean import format_cbean, parse_cbean_text
    from gemm.sparse_evo.attn_cbean import (
        LossyAttnCBean,
        compile_lossy_attn_cbean,
        crossover_lossy_attn_cbean,
        make_lossy_attn_cbean,
        make_realistic_attn_inputs,
        mutate_lossy_attn_cbean,
        run_lossy_attn,
        run_lossy_attn_evolution,
    )

    # 1. CBean serialization + round-trip + arena plan
    ac = make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=256, sinks=16, head_dim=128)
    assert LossyAttnCBean.from_dict(ac.to_dict()).fingerprint() == ac.fingerprint()
    cap = ac.to_cbean_capsule("test_lossy_attn")
    txt = format_cbean(cap)
    assert txt.startswith("cbean 1\n")
    cap_rt = parse_cbean_text(txt)
    assert cap_rt.bwd_dag is not None
    dims = {"B": 2, "H": 4, "T": 512, "D": 128}
    cap_rt.plan_arenas(dims, direction="fwd")
    cap_rt.plan_arenas(dims, direction="bwd")

    # 2. Autograd Fwd + Bwd on Sink+Window FP8 and NSA Top-K
    Q, K, V, dO = make_realistic_attn_inputs(2, 4, 512, 128, torch.device("cuda"), seed=11)
    for g_test in (
        ac,
        make_lossy_attn_cbean("nsa_topk", fwd_dtype="bf16", bwd_dtype="bf16", nsa_block=64, nsa_topk=4, head_dim=128),
    ):
        comp = compile_lossy_attn_cbean(g_test)
        q_ = Q.detach().clone().requires_grad_(True)
        k_ = K.detach().clone().requires_grad_(True)
        v_ = V.detach().clone().requires_grad_(True)
        o_ = run_lossy_attn(q_, k_, v_, comp)
        assert o_.shape == Q.shape and o_.dtype == torch.bfloat16 and torch.isfinite(o_).all()
        o_.backward(dO)
        assert torch.isfinite(q_.grad).all() and torch.isfinite(k_.grad).all() and torch.isfinite(v_.grad).all()

    # 3. Mutation & crossover
    rng = random.Random(7)
    m1 = mutate_lossy_attn_cbean(ac, rng)
    m2 = mutate_lossy_attn_cbean(ac, rng)
    cx = crossover_lossy_attn_cbean(m1, m2, rng)
    assert parse_cbean_text(format_cbean(cx.to_cbean_capsule("cx_attn"))).bwd_dag is not None

    # 4. Short evolution smoke test vs FlashAttention-2
    res = run_lossy_attn_evolution(
        budget=3,
        max_error=0.50,
        min_cosine=0.90,
        shapes=(("attn_512", 2, 4, 512, 128),),
        bench_iters=3,
        run_micro_probe=True,
        out_json=tmp_path / "attn_s1.json",
        verbose=False,
    )
    assert res["n_evaluated"] == 3
    assert res["n_fwd_feasible"] >= 1
    assert res["n_trainable"] >= 1
    assert len(res["pareto_front"]) >= 1
    assert any(p.suffix == ".cbean" for p in tmp_path.rglob("*.cbean"))
