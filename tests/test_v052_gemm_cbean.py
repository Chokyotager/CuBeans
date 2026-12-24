"""Unit + GPU differential tests for Bean v0.5.2 upgrade, `.cbean` migration,
fused Global->SMEM operand views, native `contract_sp24`, single-CTA fused multi-branch
bulk+outlier kernels, `.gbean v2` constant/tile-skip/sub-K evolution, and CUDA-Graph Pareto eval.
"""

from __future__ import annotations

from pathlib import Path
import random
import tempfile

try:
    import pytest
except ImportError:  # pragma: no cover
    class _MarkStub:
        @staticmethod
        def skipif(cond, reason=""):
            def _dec(fn):
                return fn
            return _dec
    class _PytestStub:
        mark = _MarkStub()
    pytest = _PytestStub()  # type: ignore[assignment]
import torch
import torch.nn.functional as F

from cubeans.nn import (
    AdaptiveLinear,
    BEAN_SP24_DTYPES,
    pack_sp24_weight,
    run_bean_sp24_linear,
    unpack_sp24_dense,
)
from cubeans.runtime.jit import compile_kernel, ensure_bean_on_path
from gemm import (
    BeanBranchGene,
    BeanProgramGenome,
    BeanScheduleGene,
    BeanStageGene,
    CuBeansLinear,
    GeneralizedGEMM,
    V052_EXPAND_OPS,
    bench_cuda_graph_us,
    build_gemm_cbean,
    evaluate_pareto_cuda_graph,
    evolve_sparse_gbean_v2,
    export_and_verify_cbean,
    make_hoisted_affine_band_gemm,
    make_hoisted_row_energy_ballot_gemm,
    make_kmask_skip_gemm,
    make_subk_slice_gemm,
    materialize_genome_runner,
    mutate_v052_gbean_genome,
    prepare_gemm_capsule_state,
    seed_gbean_v2_from_source,
    synthesize_fused_multibranch_source,
    synthesize_fused_view_stage_source,
)
from gemm.gp_bean import _BeanStageCompilerCache


# ============================================================================
# 1. Bean v0.5.2 Dependency & `.cbean` Migration + CuBeans Host `prepare_hook`
# ============================================================================

def test_1_bean_v052_pyproject_and_cbean_migration_and_prepare_hook(tmp_path):
    ensure_bean_on_path()
    from bean_cbean import CBeanCapsule, format_cbean, parse_cbean_text

    repo_root = Path(__file__).resolve().parent.parent
    pyproj = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "bean-lang>=0.5.2" in pyproj

    cap_src = (repo_root / "gemm" / "capsule_v3.py").read_text(encoding="utf-8")
    assert "bean_gbean_v3" not in cap_src
    assert "from bean_cbean import" in cap_src

    M, N, K = 64, 128, 128
    torch.manual_seed(11)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    A_cal = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.25
    W = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.25

    cases = [
        ("fv_f8", BeanStageGene(dtype="f8e4m3", use_bean=True, quant_mode="fused_view"), 1),
        ("fv_i8_bs", BeanStageGene(dtype="i8", use_bean=True, quant_mode="fused_block_scale", block_k=64), 1),
        ("sp24_bf16_bean", BeanStageGene(dtype="sp24_bf16", use_bean=True), 1),
        ("sp24_i8_bean", BeanStageGene(dtype="sp24_i8", use_bean=True), 2),
        ("sp24_ext", BeanStageGene(dtype="sp24_bf16", use_bean=False), 1),
        ("w4lut_f8", BeanStageGene(dtype="w4lut_f8", use_bean=True), 3),
    ]
    for tag, st, expected_stages in cases:
        g = BeanProgramGenome(branches=[BeanBranchGene(topology="contract1", stage1=st)], opt_scale=True)
        cap = build_gemm_cbean(g, (M, N, K), name=f"cap_{tag}", include_bwd_dag=(tag == "fv_f8"))
        assert isinstance(cap, CBeanCapsule)
        assert len(cap.fwd_dag.stages) == expected_stages

        # Serialize + round-trip `.cbean`
        txt = format_cbean(cap)
        rt = parse_cbean_text(txt)
        assert rt.name == cap.name

        # Host `prepare_capsule_state(..., custom_inits=..., prepare_hook=...)` strictly outside Lean TCB
        prep = prepare_gemm_capsule_state(
            rt, W, A_cal=A_cal, dims={"M": M, "N": N, "K": K, "KB": K // 64},
            calib_steps=5 if tag in ("fv_f8", "w4lut_f8") else 0,
        )
        assert prep.outside_lean_tcb is True
        assert prep.meta.get("cubeans_prepared") is True
        for sp in rt.state_sig:
            assert sp.name in prep.state_tensors

        # Verify Lean 4 `Bean.Verified.CBean` on representative fused-view, sp24, and w4lut capsules
        if tag in ("fv_f8", "sp24_bf16_bean", "w4lut_f8"):
            summ = export_and_verify_cbean(
                cap, tmp_path / f"{tag}.cbean", shape=(M, N, K), verify_lean=True
            )
            assert (tmp_path / f"{tag}.cbean").exists()
            assert summ.lean_verified, f"Lean CBean verification failed for {tag}: {summ.errors}"


# ============================================================================
# 2. Fused Global->SMEM Operand Views (Zero Prep Kernel) + Pipe Stages + Split-K
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_2_fused_global_to_smem_operand_views_and_splitk():
    torch.manual_seed(22)
    M, N, K = 128, 128, 256
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
    ref = F.linear(A, W)
    kcache = _BeanStageCompilerCache(max_compiles=32)

    # 2a. Fused static views across f8e4m3, f8e5m2, i8 with pipe_stages={2,3,4} & split_k={workspace, atomic}
    configs = [
        ("f8e4m3", "fused_view", BeanScheduleGene(tile_m=64, tile_n=64, tile_k=64, pipe_stages=2, split_k=1), 0.08),
        ("f8e5m2", "fused_view", BeanScheduleGene(tile_m=64, tile_n=64, tile_k=64, pipe_stages=3, split_k=1), 0.14),
        ("i8", "fused_view", BeanScheduleGene(tile_m=64, tile_n=64, tile_k=64, pipe_stages=4, split_k=2, split_k_mode="workspace"), 0.06),
        ("i8", "fused_view", BeanScheduleGene(tile_m=64, tile_n=64, tile_k=64, pipe_stages=2, split_k=2, split_k_mode="atomic"), 0.06),
        ("i8", "fused_block_scale", BeanScheduleGene(tile_m=64, tile_n=64, tile_k=64, pipe_stages=2, split_k=1), 0.06),
        ("f8e4m3", "fused_block_scale", BeanScheduleGene(tile_m=64, tile_n=64, tile_k=64, pipe_stages=2, split_k=1), 0.08),
    ]
    for dt, qm, sched, max_err in configs:
        g = BeanProgramGenome(
            branches=[BeanBranchGene(topology="contract1", stage1=BeanStageGene(dtype=dt, use_bean=True, quant_mode=qm, block_k=64, sched=sched))],
            opt_scale=False,
        )
        mat = materialize_genome_runner(g, A, W, kcache, ref_cal=ref)
        assert mat is not None, f"Failed to materialize fused view {(dt, qm, sched)}"
        run_fn, y_out, preps = mat
        assert preps == [], f"Expected zero separate HBM prep kernels for fused view {(dt, qm)}, got {preps}"
        rel_l2 = float((y_out.float() - ref.float()).norm() / ref.float().norm())
        assert rel_l2 < max_err, f"Fused view {(dt, qm, sched.split_k, sched.split_k_mode)} rel_l2={rel_l2:.4f} >= {max_err}"

        # Dynamic M check (M=64)
        y_half = run_fn(A[:64])
        rel_half = float((y_half.float() - ref[:64].float()).norm() / ref[:64].float().norm())
        assert rel_half < max_err

    # 2b. Linear K-fold (`A[m, 0..K:2] + A[m, 1..K:2]`) exact parity vs folded PyTorch reference
    g_kf = BeanProgramGenome(
        branches=[BeanBranchGene(topology="contract1", stage1=BeanStageGene(dtype="f8e4m3", use_bean=True, quant_mode="fused_kfold", kfold_op="+"))],
        opt_scale=False,
    )
    mat_kf = materialize_genome_runner(g_kf, A, W, kcache, ref_cal=ref)
    assert mat_kf is not None
    _, y_kf, preps_kf = mat_kf
    assert preps_kf == []
    a_fold = A.float()[:, 0::2] + A.float()[:, 1::2]
    w_fold = 0.5 * (W.float()[:, 0::2] + W.float()[:, 1::2])
    ref_fold = a_fold @ w_fold.t()
    rel_kf = float((y_kf.float() - ref_fold).norm() / ref_fold.norm())
    assert rel_kf < 0.08, f"Linear K-fold mismatch vs exact folded ref: rel_l2={rel_kf:.4f}"

    # 2c. Fused `k_gather` (`sIdx_k`) with zero HBM gather prep kernel!
    g_kg = BeanProgramGenome(
        branches=[BeanBranchGene(topology="contract1", k_transform="importance", k_frac=0.5, stage1=BeanStageGene(dtype="f8e4m3", use_bean=True, quant_mode="fused_view"))],
        opt_scale=False,
    )
    mat_kg = materialize_genome_runner(g_kg, A, W, kcache, ref_cal=ref)
    assert mat_kg is not None
    _, y_kg, preps_kg = mat_kg
    assert preps_kg == [], f"Expected zero prep kernels for fused k_gather view, got {preps_kg}"
    assert torch.isfinite(y_kg).all()


# ============================================================================
# 3. Native `contract_sp24` Across bf16, f16, i8 (k64 & k32), f8e4m3, f8e5m2
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_3_native_contract_sp24_all_5_dtypes_and_adaptive_linear():
    torch.manual_seed(33)
    M, N, K = 64, 64, 128
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
    col_rms = A.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)

    for dt in BEAN_SP24_DTYPES:
        w_nz, w_meta, w_sc = pack_sp24_weight(W, col_rms, dtype=dt)
        assert w_nz.shape == (N, K // 2)
        assert w_meta.shape == (N, (K + 31) // 32)
        W_dense_exact = unpack_sp24_dense(w_nz, w_meta, K, w_sc)
        ref_sp24 = A.float() @ W_dense_exact.t()

        tk_list = [64, 32] if dt == "i8" else [None]
        for tk in tk_list:
            y = run_bean_sp24_linear(
                A, w_nz, w_meta, w_sc, dtype=dt, tile_k=tk, pipe_stages=2, split_k=1
            )
            rel_l2 = float((y.float() - ref_sp24).norm() / ref_sp24.norm())
            tol = 0.02 if dt in ("bf16", "f16") else (0.06 if dt == "i8" else 0.14)
            assert rel_l2 < tol, f"contract_sp24 {dt} (tk={tk}) mismatch vs dense masked ref: rel_l2={rel_l2:.4f}"

    # Verify Split-K workspace & atomic on pure-Bean sp24_bf16 + AdaptiveLinear modes
    w_nz_b, w_meta_b, w_sc_b = pack_sp24_weight(W, col_rms, dtype="bf16")
    ref_b = A.float() @ unpack_sp24_dense(w_nz_b, w_meta_b, K, w_sc_b).t()
    for sk_mode in ("workspace", "atomic"):
        y_sk = run_bean_sp24_linear(A, w_nz_b, w_meta_b, w_sc_b, dtype="bf16", pipe_stages=2, split_k=2, split_k_mode=sk_mode)
        rel_sk = float((y_sk.float() - ref_b).norm() / ref_b.norm())
        assert rel_sk < 0.02, f"sp24_bf16 split_k ({sk_mode}) rel_l2={rel_sk:.4f}"

    # AdaptiveLinear `bean_sp24_*` mode switching
    lin = torch.nn.Linear(K, N, bias=True).to(device="cuda", dtype=torch.bfloat16)
    alin = AdaptiveLinear.from_linear(lin, mode="bean_sp24_i8")
    alin.set_input_rms(col_rms)
    with torch.no_grad():
        y_al = alin(A)
    assert y_al.shape == (M, N) and torch.isfinite(y_al).all()


# ============================================================================
# 4. Single-CTA Fused Multi-Branch Bulk + Outlier Contractions (`k_gather`)
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_4_single_cta_fused_multibranch_bulk_plus_outlier():
    torch.manual_seed(44)
    M, N, K = 64, 64, 256
    # Heavy-tailed outlier columns where bulk i8/f8 + rank-R bf16 outlier shines!
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.2
    A[:, :32] *= 10.0
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.2
    W[:, :32] *= 4.0
    ref = F.linear(A, W)
    kcache = _BeanStageCompilerCache(max_compiles=16)

    for bulk_dt, bulk_kfrac in [("i8", 1.0), ("f8e4m3", 1.0), ("i8", 0.75)]:
        g = BeanProgramGenome(
            branches=[
                BeanBranchGene(
                    topology="contract1",
                    k_transform="identity" if bulk_kfrac >= 0.99 else "importance",
                    k_frac=bulk_kfrac,
                    stage1=BeanStageGene(dtype=bulk_dt, use_bean=True, quant_mode="fused_view"),
                ),
                BeanBranchGene(
                    topology="contract1",
                    k_transform="importance",
                    k_frac=0.125,  # R = 32 outlier columns via k_gather
                    stage1=BeanStageGene(dtype="bf16", use_bean=True),
                ),
            ],
            opt_scale=False,
        )
        mat = materialize_genome_runner(g, A, W, kcache, ref_cal=ref)
        assert mat is not None, f"Failed single-CTA multibranch {(bulk_dt, bulk_kfrac)}"
        run_fn, y_out, preps = mat
        assert any(p.startswith("fused_multibranch:") for p in preps), f"Expected fused single-CTA path, got {preps}"
        rel_l2 = float((y_out.float() - ref.float()).norm() / ref.float().norm())
        # Full-K bulk + outlier should be very accurate even under 40x outliers
        if bulk_kfrac >= 0.99:
            assert rel_l2 < 0.05, f"Single-CTA fused multibranch {bulk_dt} rel_l2={rel_l2:.4f}"
        # Dynamic M check
        y_dyn = run_fn(A[:32])
        assert y_dyn.shape == (32, N) and torch.isfinite(y_dyn).all()


# ============================================================================
# 5. Native `.gbean v2` Constant Evolution & Hoisted Tile / Sub-K Skipping
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_5_native_gbean_v2_const_evolution_and_tile_subk_skipping(tmp_path):
    # 5a. Native mutate_v2_genome_full preserves 0,1 iconst anchors & smoothly evolves const_pool + unlocks v0.5.2 ops
    assert "contract_view" in V052_EXPAND_OPS and "contract_sp24" in V052_EXPAND_OPS
    seed_src = make_subk_slice_gemm("subk_seed", stride=2, out_scale=1e-5)
    enc = seed_gbean_v2_from_source(seed_src, unlock_v052_families=True)
    assert "contract_view" in enc["isa_dict"].active_op_names()
    assert "contract_sp24" in enc["isa_dict"].active_op_names()

    rng = random.Random(55)
    g, d, cp, icp = list(enc["genes"]), enc["isa_dict"], list(enc["const_pool"]), [0, 1, 4, 16, 32]
    icp_changed = False
    for _ in range(40):
        g, d, cp, icp = mutate_v052_gbean_genome(g, d, cp, icp, rng)
        assert icp[0] == 0 and icp[1] == 1
        if icp != [0, 1, 4, 16, 32]:
            icp_changed = True
    assert icp_changed, "Expected mutate_v2_genome_full to mutate int_const_pool indices >= 2"

    # 5b. GPU differential check for hoisted affine band, row-energy ballot, sub-K slice, and KMask skip!
    torch.manual_seed(56)
    M, N, K = 64, 64, 64
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
    B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
    dense_ref = F.linear(A, B).float()

    # Hoisted affine lower-triangular band (m >= n)
    s_aff = make_hoisted_affine_band_gemm("t5_affine", mode="lower_tri", fill_val=0.0)
    p_aff = tmp_path / "t5_affine.bean"
    p_aff.write_text(s_aff, encoding="utf-8")
    k_aff = compile_kernel(p_aff, dtype="native", fp_contract="fast_math", require_zero_spill=False)
    out_aff = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    k_aff.launch({"A": A, "B": B, "C": out_aff}, {"M": M, "N": N, "K": K})
    torch.cuda.synchronize()
    mask_lt = torch.tril(torch.ones((M, N), device="cuda", dtype=torch.bool))
    ref_lt = torch.where(mask_lt, dense_ref, torch.zeros_like(dense_ref))
    assert float((out_aff.float() - ref_lt).abs().max().item()) < 0.05

    # Hoisted row-energy CTA ballot (`let e_m = RowE[m]; if e_m > 0.5`)
    row_e = torch.tensor([1.0 if (i % 32) < 16 else 0.0 for i in range(M)], device="cuda", dtype=torch.float32)
    s_bal = make_hoisted_row_energy_ballot_gemm("t5_ballot", thresh=0.5, fill_val=0.0)
    p_bal = tmp_path / "t5_ballot.bean"
    p_bal.write_text(s_bal, encoding="utf-8")
    k_bal = compile_kernel(p_bal, dtype="native", fp_contract="fast_math", require_zero_spill=False)
    out_bal = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    k_bal.launch({"A": A, "B": B, "RowE": row_e, "C": out_bal}, {"M": M, "N": N, "K": K})
    torch.cuda.synchronize()
    ref_bal = torch.where((row_e > 0.5).unsqueeze(1), dense_ref, torch.zeros_like(dense_ref))
    assert float((out_bal.float() - ref_bal).abs().max().item()) < 0.05

    # Sub-K `0..K:2` slice & `mask(KMask[:] != 0, A[m, :], absent)` K-tile skipping
    kmask = torch.zeros((K,), device="cuda", dtype=torch.int32)
    kmask[32:64] = 1
    s_km = make_kmask_skip_gemm("t5_kmask", out_scale=1.0)
    p_km = tmp_path / "t5_kmask.bean"
    p_km.write_text(s_km, encoding="utf-8")
    k_km = compile_kernel(p_km, dtype="native", fp_contract="fast_math", require_zero_spill=False)
    out_km = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    k_km.launch({"A": A, "B": B, "KMask": kmask, "C": out_km}, {"M": M, "N": N, "K": K})
    torch.cuda.synchronize()
    ref_km = A[:, 32:64].float() @ B[:, 32:64].float().t()
    assert float((out_km.float() - ref_km).abs().max().item()) < 0.05

    # Native `.gbean v2` evolutionary loop smoke test under CUDA-Graph scoring
    evo_res = evolve_sparse_gbean_v2(A, B, budget=4, warmup=2, iters=5, use_cuda_graph=True)
    assert evo_res.evaluated >= 2
    assert evo_res.cublas_us > 0.0
    assert len(evo_res.pareto_front) >= 1


# ============================================================================
# 6. End-to-End CUDA-Graph Pareto Evaluation, Router & `CuBeansLinear` Replay
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_6_cuda_graph_pareto_eval_router_and_cubeans_linear():
    torch.manual_seed(66)
    M, N, K = 128, 256, 256
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
    col_rms = A.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)

    lin_fv = CuBeansLinear.from_fused_view(W, dtype="f8e4m3", A_cal=A, view_mode="static")
    lin_sp24 = CuBeansLinear.from_sp24(W, dtype="bf16", col_rms=col_rms)

    # Verify GeneralizedGEMM v0.5.2 router dispatch (`fused_view` & `sp24`)
    g_fv = GeneralizedGEMM.fused_view("i8", view_mode="static")
    from gemm.capsule_v3 import _quantize_weight_rowwise
    wq_i8, sb_i8 = _quantize_weight_rowwise(W, "i8")
    y_router_fv = g_fv(A, wq_i8, scale_b=sb_i8, inv_a_scale=127.0 / 2.0, out_scale=2.0 / 127.0)
    assert y_router_fv.shape == (M, N) and torch.isfinite(y_router_fv).all()

    w_nz, w_meta, w_sc = pack_sp24_weight(W, col_rms, dtype="bf16")
    g_sp = GeneralizedGEMM.sp24("bf16")
    y_router_sp = g_sp(A, w_nz, w_meta=w_meta, scale_b=w_sc)
    assert y_router_sp.shape == (M, N) and torch.isfinite(y_router_sp).all()

    # Verify end-to-end CUDA-Graph capture & replay of CuBeansLinear
    us_fv = bench_cuda_graph_us(lambda: lin_fv(A), warmup=3, iters=10)
    us_sp = bench_cuda_graph_us(lambda: lin_sp24(A), warmup=3, iters=10)
    assert us_fv > 0.0 and us_sp > 0.0

    # End-to-end CUDA-Graph Pareto evaluation vs cuBLASLt (& torch.compile)
    rep = evaluate_pareto_cuda_graph(
        A,
        W,
        {
            "bean_fused_view_f8": ("bean", lambda x: lin_fv(x)),
            "cbean_sp24_bf16": ("cbean", lambda x: lin_sp24(x)),
        },
        warmup=3,
        iters=10,
        include_torch_compile=False,
    )
    assert rep["cublas_us"] > 0.0
    assert len(rep["entries"]) == 3
    assert len(rep["pareto_front"]) >= 1
    for entry in rep["entries"]:
        assert entry.cuda_graph_us > 0.0
        assert entry.rel_l2_error < 0.6


if __name__ == "__main__":
    import inspect
    tests = [
        (name, fn) for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        print(f"=== Running {name} ===", flush=True)
        sig = inspect.signature(fn)
        if "tmp_path" in sig.parameters:
            with tempfile.TemporaryDirectory(prefix=f"{name}_") as td:
                fn(Path(td))
        else:
            fn()
        print(f"  [PASS] {name}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} v0.5.2 CuBeans GEMM & .cbean TESTS PASSED!")
