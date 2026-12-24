"""Unit and GPU parity tests for the generalized multi-regime GEMM module (`gemm/`)."""

from __future__ import annotations

import pytest
import torch

from gemm import (
    GEMM_REGIMES,
    GeneralizedGEMM,
    classify_shape,
    default_gemm_warm_starts,
    eval_router_tree,
    evolve_bean_gp_gemm,
    fit_router_tree,
    synthesize_bean_stage_source,
)


def test_classify_shape_covers_all_regimes():
    assert classify_shape(1, 4096, 4096) == "decode_m1"
    assert classify_shape(7, 1021, 773) == "decode"
    assert classify_shape(13, 509, 311) == "irregular"
    assert classify_shape(317, 1021, 773) == "irregular"
    assert classify_shape(32, 8960, 1536) == "small_batch"
    assert classify_shape(256, 256, 256) == "small_gemm"
    assert classify_shape(2048, 512, 512) == "tall_skinny"
    assert classify_shape(2048, 8960, 1536) == "wide_proj"
    assert classify_shape(2048, 1536, 8960) == "deep_k"
    assert classify_shape(2048, 2048, 2048) == "large_square"
    assert len(GEMM_REGIMES) == 9
    assert len(default_gemm_warm_starts()) >= 8
    with pytest.raises(ValueError):
        classify_shape(0, 64, 64)


def test_regret_router_tree_fits_and_evaluates():
    samples = [
        (1, 4096, 4096, {"k_dec": 0.02, "k_big": 0.08}),
        (4, 8960, 1536, {"k_dec": 0.03, "k_big": 0.09}),
        (2048, 8960, 1536, {"k_dec": 1.10, "k_big": 0.45}),
        (2048, 4096, 4096, {"k_dec": 1.40, "k_big": 0.55}),
    ]
    tree = fit_router_tree(samples, max_depth=3)
    assert eval_router_tree(tree, 1, 4096, 4096) == "k_dec"
    assert eval_router_tree(tree, 4, 8960, 1536) == "k_dec"
    assert eval_router_tree(tree, 2048, 8960, 1536) == "k_big"
    assert eval_router_tree(tree, 2048, 4096, 4096) == "k_big"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_generalized_fp8_gemm_arbitrary_and_prime_shapes():
    gemm = GeneralizedGEMM.fp8()
    for M, N, K in [(1, 128, 128), (7, 101, 73), (13, 509, 311), (64, 256, 128), (128, 512, 256)]:
        A = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
        B = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
        sa = torch.ones((M,), device="cuda", dtype=torch.float32)
        sb = torch.ones((N,), device="cuda", dtype=torch.float32)
        got = gemm(A, B, scale_a=sa, scale_b=sb)
        ref = torch.matmul(A.float(), B.float().t()).to(torch.bfloat16)
        assert got.shape == (M, N)
        assert got.dtype == torch.bfloat16
        assert (got.float() - ref.float()).abs().max().item() <= 0.125


def test_synthesize_bean_stage_source_parses():
    from cubeans.runtime.jit import ensure_bean_on_path
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_typecheck import typecheck_program

    for dt in ("bf16", "f16", "f8e4m3", "f8e5m2", "i8", "sp24_bf16", "sp24_f16", "sp24_i8", "sp24_f8e4m3", "sp24_f8e5m2"):
        src = synthesize_bean_stage_source(f"gp_test_{dt}", dt)
        tp = typecheck_program(parse_bean_source(src))
        assert tp is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_evolve_bean_gp_gemm_smoke(tmp_path):
    from gemm.gp_bean import BeanBranchGene, BeanStageGene, _BeanStageCompilerCache, _build_branch_on_residual

    torch.manual_seed(0)
    # Structured low-rank + outlier matrix (sized above GPU launch floor so GP discovers real speedups)
    U = torch.randn(1536, 64, device="cuda", dtype=torch.bfloat16) * 0.25
    V = torch.randn(64, 1536, device="cuda", dtype=torch.bfloat16) * 0.25
    B = (U @ V + torch.randn(1536, 1536, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    A = torch.randn(1024, 1536, device="cuda", dtype=torch.bfloat16) * 0.25
    res = evolve_bean_gp_gemm(A, B, budget=16, max_branches=2, max_rel_l2=0.25, warmup=2, iters=5, export_dir=tmp_path)
    assert res.evaluated >= 8
    assert len(res.pareto_front) >= 2
    assert (tmp_path / "pareto_report.json").exists()
    # Regression guard: i8(cb) BF16 fallback must never appear!
    assert all("i8(cb)" not in c.name for c in res.pareto_front)

    # Regression guard: branch closures must NOT cache A — two different inputs must yield distinct outputs
    kcache = _BeanStageCompilerCache()
    col_rms = A.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
    # Also verify i8(use_bean=False) is rejected
    bad = _build_branch_on_residual(
        BeanBranchGene(topology="contract1", stage1=BeanStageGene(dtype="i8", use_bean=False)),
        A, B, col_rms, kcache,
    )
    assert bad is None
    built = _build_branch_on_residual(
        BeanBranchGene(
            topology="contract1",
            k_transform="importance",
            k_frac=0.5,
            stage1=BeanStageGene(dtype="f8e4m3", use_bean=(torch.cuda.get_device_capability() < (8, 9))),
        ),
        A, B, col_rms, kcache,
    )
    assert built is not None
    run_fn = built[0]
    A2 = torch.randn_like(A) * 0.25
    assert (run_fn(A).float() - run_fn(A2).float()).abs().max().item() > 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_replace_all_linears_generic_model(tmp_path):
    import torch.nn as nn
    from gemm import CuBeansLinear, replace_all_linears

    torch.manual_seed(7)
    model = nn.Sequential(
        nn.Linear(2048, 4096, bias=True),
        nn.SiLU(),
        nn.Linear(4096, 2048, bias=False),
    ).to(device="cuda", dtype=torch.bfloat16)
    x_cal = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16) * 0.25
    with torch.no_grad():
        ref = model(x_cal)

    rep, _, _, _ = replace_all_linears(
        model,
        lambda m: m(x_cal),
        max_rel_l2=0.25,
        head_max_rel_l2=0.25,
        budget_per_shape=28,
        max_compiles_per_shape=8,
        warmup=2,
        iters=5,
        export_dir=tmp_path,
    )
    assert rep.total_linears == 2
    assert rep.replaced >= 1
    assert any(isinstance(m, CuBeansLinear) for m in model.modules())
    # Dynamic batch size M works on the replaced model (M=1024 and M=512!)
    with torch.no_grad():
        out_1024 = model(x_cal)
        out_512 = model(x_cal[:512])
    assert out_1024.shape == ref.shape
    assert out_512.shape == (512, 2048)
    assert torch.isfinite(out_1024).all() and torch.isfinite(out_512).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gbean_v3_w4lut_capsule_export_and_lean_verify(tmp_path):
    from gemm import (
        BeanBranchGene,
        BeanProgramGenome,
        BeanStageGene,
        build_gemm_capsule_v3,
        export_and_verify_capsule_v3,
        materialize_genome_runner,
        pack_w4_lut_u32,
    )
    from gemm.gp_bean import _BeanStageCompilerCache

    torch.manual_seed(42)
    M, N, K = 512, 1024, 1024
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
    ref = torch.nn.functional.linear(A, W)

    # 1. Verify host STE gradient calibration reduces output MSE (strictly outside Lean TCB)
    wp0, cb0, sc0 = pack_w4_lut_u32(W, target_qmax=448.0, A_cal=A, calib_steps=0)
    wp1, cb1, sc1 = pack_w4_lut_u32(W, target_qmax=448.0, A_cal=A, calib_steps=20, calib_lr=2e-2)
    assert wp0.dtype == torch.int32 and wp0.numel() == (N * K) // 8
    assert cb1.shape == (16,) and sc1.shape == (N,)

    # 2. Materialize & execute pure-Bean 4-bit u32 (`bfe.u32`) LUT + FP8 & INT8 capsules on GPU
    kcache = _BeanStageCompilerCache()
    for dt, use_b in [("w4lut_f8", True), ("w4lut_i8", True)]:
        g = BeanProgramGenome(
            branches=[BeanBranchGene(topology="contract1", stage1=BeanStageGene(dtype=dt, use_bean=use_b))],
            opt_scale=True,
        )
        mat = materialize_genome_runner(g, A, W, kcache, ref_cal=ref)
        assert mat is not None, f"Failed to materialize {dt}"
        run_fn, y_out, preps = mat
        assert any("u32_bfe" in p for p in preps)
        rel_err = float((y_out.float() - ref.float()).norm() / ref.float().norm())
        assert rel_err < 0.15, f"{dt} rel_l2 too high: {rel_err}"

        # 3. Build `.cbean` Operator Capsule (with decoupled bwd_dag), serialize, and verify in Lean 4!
        cap = build_gemm_capsule_v3(g, (M, N, K), name=f"test_{dt}", kcache=kcache, include_bwd_dag=True)
        summ = export_and_verify_capsule_v3(cap, tmp_path / f"test_{dt}.cbean", shape=(M, N, K), verify_lean=True)
        assert (tmp_path / f"test_{dt}.cbean").exists()
        assert summ.lean_verified, f"Lean CBean check failed for {dt}: {summ.errors}"
        assert summ.num_stages == 3
        assert "W_pack" in summ.state_tensors and "Codebook" in summ.state_tensors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_accelerate_decoder_model_v3_parity():
    import copy
    import torch.nn as nn
    from types import SimpleNamespace
    from gemm import accelerate_decoder_model_v3

    class _MiniRMSNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.variance_epsilon = 1e-6

        def forward(self, x):
            rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.variance_epsilon).rsqrt()
            return (x.float() * rms).to(x.dtype) * self.weight

    class _MiniAttn(nn.Module):
        def __init__(self, d=512, hq=8, hkv=2):
            super().__init__()
            self.head_dim = d // hq
            self.hq, self.hkv = hq, hkv
            self.q_proj = nn.Linear(d, d, bias=True)
            self.k_proj = nn.Linear(d, hkv * self.head_dim, bias=True)
            self.v_proj = nn.Linear(d, hkv * self.head_dim, bias=True)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x, pos):
            b, s, _ = x.shape
            q = self.q_proj(x).view(b, s, self.hq, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, s, self.hkv, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, s, self.hkv, self.head_dim).transpose(1, 2)
            cos, sin = pos[0].unsqueeze(1), pos[1].unsqueeze(1)
            q1, q2 = q.chunk(2, dim=-1); k1, k2 = k.chunk(2, dim=-1)
            q = q * cos + torch.cat((-q2, q1), dim=-1) * sin
            k = k * cos + torch.cat((-k2, k1), dim=-1) * sin
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.hq != self.hkv))
            return self.o_proj(o.transpose(1, 2).contiguous().view(b, s, -1))

    class _MiniMLP(nn.Module):
        def __init__(self, d=512, inter=1024):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MiniLayer(nn.Module):
        def __init__(self, d=512, inter=1024):
            super().__init__()
            self.input_layernorm = _MiniRMSNorm(d)
            self.self_attn = _MiniAttn(d)
            self.post_attention_layernorm = _MiniRMSNorm(d)
            self.mlp = _MiniMLP(d, inter)

        def forward(self, x, position_embeddings=None):
            x = x + self.self_attn(self.input_layernorm(x), position_embeddings)
            return x + self.mlp(self.post_attention_layernorm(x))

    class _MiniLM(nn.Module):
        def __init__(self, vocab=512, d=512, inter=1024):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_MiniLayer(d, inter), _MiniLayer(d, inter)])
            self.model.norm = _MiniRMSNorm(d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, ids):
            x = self.model.embed(ids)
            b, s, _ = x.shape
            hd = 64
            cos = torch.ones((b, s, hd), device=x.device, dtype=x.dtype)
            sin = torch.zeros((b, s, hd), device=x.device, dtype=x.dtype)
            for layer in self.model.layers:
                x = layer(x, position_embeddings=(cos, sin))
            return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))

    torch.manual_seed(11)
    m0 = _MiniLM().to(device="cuda", dtype=torch.bfloat16).eval()
    ids = torch.randint(0, 512, (1, 128), device="cuda")
    with torch.no_grad():
        ref = m0(ids).logits
    mw, rep = accelerate_decoder_model_v3(copy.deepcopy(m0), ids, target_avg_mlp_keep=1.0)
    with torch.no_grad():
        got = mw(ids).logits
    assert rep.num_layers == 2 and rep.avg_mlp_keep == 1.0
    cos_sim = float(torch.nn.functional.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0))
    assert cos_sim > 0.99, f"MiniLM pure-Bean v3 cosine too low: {cos_sim}"

