"""Unrestricted Bitter-Lesson BF16 -> BF16 Pareto Evolver (`gemm/evolve_bf16.py`).

External contract (the ONLY constraint):
    Input:  A: bf16[M, K]
    Output: C: bf16[M, N]
    Goal:   Minimize validation `rel_rmse(C, A @ B^T)` AND minimize end-to-end cold-L2 `ms`.

Zero human prescriptions inside the black box:
  Evolution freely searches over arbitrary combinations of:
    - Grouped 2D block-K sparsity (`G` output groups x per-group `K_act` + optional row clustering)
    - Activation-weighted low-rank factorization (`A @ U @ V`)
    - Hybrid grouped-sparse + low-rank residual (`sp_first` or `lr_first`)
    - Output-row CUR / Nyström basis (`n_keep` active rows + linear reconstruction or zeroing)
    - Pure-Bean gather / quantize / unpermute leaf kernels + Tensor Core GEMM backends
    - Internal precision (`bf16` strictly-BF16 compute OR `f8e4m3`/`i8` internal quantization)

Tracks TWO separate Pareto frontiers side by side:
  1. `pure_bf16_pareto`: strictly `bf16` compute (zero FP8/INT8 quantization) — pure sparsity/structure!
  2. `unrestricted_pareto`: total freedom over both structure AND internal precision (`bf16`/`f8e4m3`/`i8`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from cubeans.runtime.jit import compile_kernel
from gemm.gp_bean import _quant_fp8_row, _quant_i8_row, synthesize_bean_stage_source


def _bms_cold(fns: Sequence[Callable[[], Any]], warmup: int = 2, iters: int = 12) -> float:
    n = len(fns)
    with torch.no_grad():
        for i in range(warmup * n):
            fns[i % n]()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for i in range(iters * n):
            fns[i % n]()
        e.record()
        torch.cuda.synchronize()
    return s.elapsed_time(e) / (iters * n)


# Pure-Bean leaf kernels for BF16->BF16 structural prep & unpermute (zero hand-written CUDA!)
_BEAN_KERNELS: Dict[str, Any] = {}


def _get_leaf_kernels() -> Dict[str, Any]:
    if _BEAN_KERNELS:
        return _BEAN_KERNELS
    wdir = Path(tempfile.mkdtemp(prefix="cubeans_bf16_evo_"))

    src_gather_grp = """bean evo_gather_grp_bf16(A: bf16[M, K], Idx: i32[G, KA]) -> (Ag: bf16[G, M, KA]) {
  par g in 0..G {
    par m in 0..M {
      par k in 0..KA {
        let ki = clamp_idx(Idx[g, k], K)
        Ag[g, m, k] := A[m, ki]
      }
    }
  }
}"""

    src_gather_1d = """bean evo_gather_1d_bf16(A: bf16[M, K], Idx: i32[KA]) -> (As: bf16[M, KA]) {
  par m in 0..M {
    par k in 0..KA {
      let ki = clamp_idx(Idx[k], K)
      As[m, k] := A[m, ki]
    }
  }
}"""

    src_unperm_gmn = """bean evo_unperm_gmn_bf16(Cg: bf16[G, M, NG], InvG: i32[N], InvL: i32[N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let g = clamp_idx(InvG[n], G)
      let l = clamp_idx(InvL[n], NG)
      C[m, n] := Cg[g, m, l]
    }
  }
}"""

    src_gmn_to_mn = """bean evo_gmn_to_mn_bf16(Cg: bf16[G, M, NG]) -> (C: bf16[M, G, NG]) {
  par m in 0..M {
    par g in 0..G {
      par n in 0..NG {
        C[m, g, n] := Cg[g, m, n]
      }
    }
  }
}"""

    src_add_gmn = """bean evo_add_gmn_bf16(Cg: bf16[G, M, NG], Res: bf16[M, G, NG]) -> (C: bf16[M, G, NG]) {
  par m in 0..M {
    par g in 0..G {
      par n in 0..NG {
        C[m, g, n] := bf16(f32(Cg[g, m, n]) + f32(Res[m, g, n]))
      }
    }
  }
}"""

    src_add_unperm_gmn = """bean evo_add_unperm_gmn_bf16(Cg: bf16[G, M, NG], Res: bf16[M, N], InvG: i32[N], InvL: i32[N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let g = clamp_idx(InvG[n], G)
      let l = clamp_idx(InvL[n], NG)
      C[m, n] := bf16(f32(Cg[g, m, l]) + f32(Res[m, n]))
    }
  }
}"""

    src_scatter_n_zero = """bean evo_scatter_n_bf16(Csub: bf16[M, NA], FullToSub: i32[N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let si = FullToSub[n]
      let csi = clamp_idx(si, NA)
      C[m, n] := mask(si >= 0, Csub[m, csi], bf16(0.0))
    }
  }
}"""

    for name, src in [
        ("gather_grp", src_gather_grp),
        ("gather_1d", src_gather_1d),
        ("unperm_gmn", src_unperm_gmn),
        ("gmn_to_mn", src_gmn_to_mn),
        ("add_gmn", src_add_gmn),
        ("add_unperm_gmn", src_add_unperm_gmn),
        ("scatter_n", src_scatter_n_zero),
    ]:
        p = wdir / f"{name}.bean"
        p.write_text(src, encoding="utf-8")
        _BEAN_KERNELS[name] = compile_kernel(p, dtype="native", fp_contract="auto", require_zero_spill=False)
    # Pure-Bean INT8 TC-MMA GEMM
    p_i8 = wdir / "evo_mm_i8.bean"
    p_i8.write_text(synthesize_bean_stage_source("evo_mm_i8", "i8", with_scale=True, static_a_scale=False), encoding="utf-8")
    _BEAN_KERNELS["mm_i8"] = compile_kernel(
        p_i8, dtype="native", fp_contract="auto", require_zero_spill=False,
        schedule_overrides={"mma_mode": "tc_mma", "tile_m": 64, "tile_n": 128, "tile_k": 64, "warps_m": 2, "warps_n": 2, "pipe_stages": 3, "swz_B": 3},
    )
    return _BEAN_KERNELS


@dataclass
class BF16Genome:
    family: str            # "dense" | "grouped_k" | "lowrank" | "hybrid" | "n_sparse" | "n_cur"
    internal_dtype: str    # "bf16" | "f8e4m3" | "i8"
    groups: int            # G in {1, 2, 4, 8, 16, 32}
    k_keep: float          # fraction of K kept per group in [0.10 .. 1.0]
    rank: int              # low-rank bottleneck (0 if unused)
    n_keep: float          # fraction of N kept for n_sparse / n_cur
    cluster_rows: bool     # cluster output rows into G groups sharing similar K support
    order: str             # "lr_first" | "sp_first" (for hybrid)
    ridge: float           # L2 regularization in prepare() refit

    def key(self) -> Tuple[Any, ...]:
        return (
            self.family,
            self.internal_dtype,
            self.groups if self.family in ("grouped_k", "hybrid") else 1,
            round(self.k_keep, 3) if self.family in ("grouped_k", "hybrid") else 1.0,
            self.rank if self.family in ("lowrank", "hybrid", "n_cur") else 0,
            round(self.n_keep, 3) if self.family in ("n_sparse", "n_cur") else 1.0,
            bool(self.cluster_rows) if self.family in ("grouped_k", "hybrid") and self.groups > 1 else False,
            self.order if self.family == "hybrid" else "none",
            round(math.log10(max(self.ridge, 1e-8)), 1),
        )

    def short_desc(self) -> str:
        dt = self.internal_dtype
        if self.family == "dense":
            return f"dense[{dt}]"
        if self.family == "grouped_k":
            cl = "+clust" if (self.cluster_rows and self.groups > 1) else ""
            return f"grpK[{dt}](G={self.groups}{cl}, k={self.k_keep*100:.0f}%)"
        if self.family == "lowrank":
            return f"lowrank[{dt}](r={self.rank})"
        if self.family == "hybrid":
            cl = "+clust" if (self.cluster_rows and self.groups > 1) else ""
            return f"hybrid[{dt}](G={self.groups}{cl}, k={self.k_keep*100:.0f}%, r={self.rank}, {self.order})"
        if self.family == "n_sparse":
            return f"nSparse[{dt}](n={self.n_keep*100:.0f}%)"
        if self.family == "n_cur":
            return f"nCUR[{dt}](n={self.n_keep*100:.0f}%)"
        return f"{self.family}[{dt}]"


class _LayerCalCache:
    """Caches calibration statistics (Gram matrix, weighted SVD, row clusters) on GPU for fast prepare()."""

    def __init__(self, B_bf: torch.Tensor, A_cal: torch.Tensor, A_val: torch.Tensor):
        self.B_bf = B_bf.contiguous()
        self.N, self.K = B_bf.shape
        self.A_cal = A_cal.contiguous()
        self.A_val = A_val.contiguous()
        self.M = A_val.shape[0]
        self.B_f = B_bf.float()
        self.A_cal_f = A_cal.float()
        self.A_val_f = A_val.float()
        self.Y_cal = self.A_cal_f @ self.B_f.t()  # [M_cal, N]
        self.Y_val = self.A_val_f @ self.B_f.t()  # [M_val, N]
        self.y_val_norm = float(self.Y_val.norm().item())
        self.gram = self.A_cal_f.t() @ self.A_cal_f  # [K, K]
        self.gram_diag = self.gram.diag().clamp(min=1e-8)
        self.gram_scale = float(self.gram_diag.mean().item())
        self.row_energy = (self.Y_cal ** 2).sum(dim=0)  # [N]

        # Precompute activation-weighted SVD of A_cal @ B^T ONCE (for instant optimal low-rank!)
        # Dampened Gram (gram + 0.02*scale*I) prevents inverting nullspace noise when M_cal < K!
        damp = (0.02 if self.A_cal_f.shape[0] < self.K else 1e-3) * self.gram_scale
        evals, evecs = torch.linalg.eigh(self.gram + damp * torch.eye(self.K, device="cuda"))
        evals = evals.clamp(min=1e-5 * self.gram_scale)
        self.R_sqrt = (evals.sqrt().unsqueeze(1) * evecs.t())      # [K, K]
        self.R_inv = (evecs * evals.rsqrt().unsqueeze(0))          # [K, K]
        RBt = self.R_sqrt @ self.B_f.t()                           # [K, N]
        self.svd_U, self.svd_S, self.svd_Vh = torch.linalg.svd(RBt, full_matrices=False)
        self._cluster_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get_row_clusters(self, G: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced k-means clustering of B's N rows by weighted support energy |B[n,k]| * sqrt(gram_diag[k]).
        Returns (perm_rows[G, NG], inv_g[N], inv_l[N]) with exact equal group size NG = N // G."""
        if G in self._cluster_cache:
            return self._cluster_cache[G]
        N, K = self.N, self.K
        NG = N // G
        # Feature per output row: activation-weighted squared magnitude (compressed to 64 dims if large K)
        feat = (self.B_f * self.gram_diag.sqrt().unsqueeze(0)).abs()
        if K > 128:
            # Strided/block energy summary keeps clustering instant (<15ms) while preserving support structure
            b = K // 64
            feat = feat[:, : b * 64].view(N, 64, b).pow(2).sum(dim=2).sqrt()
        feat = F.normalize(feat, dim=1)
        # Seed centroids greedily (farthest-first)
        gen = torch.Generator(device="cuda").manual_seed(42 + G)
        c_idx = [int(torch.randint(0, N, (1,), generator=gen, device="cuda").item())]
        dists = torch.full((N,), 1e9, device="cuda")
        for _ in range(G - 1):
            d_new = 1.0 - (feat @ feat[c_idx[-1]])
            dists = torch.minimum(dists, d_new)
            c_idx.append(int(torch.argmax(dists).item()))
        cents = feat[c_idx].clone()  # [G, F]
        for _ in range(8):
            sim = feat @ cents.t()  # [N, G]
            assign = sim.argmax(dim=1)
            for g in range(G):
                m = assign == g
                if m.any():
                    cents[g] = F.normalize(feat[m].mean(dim=0, keepdim=True), dim=1).squeeze(0)
        # Balanced assignment: greedy best-margin fill to exact NG per group
        sim = feat @ cents.t()  # [N, G]
        top2 = sim.topk(min(2, G), dim=1)
        margin = top2.values[:, 0] - (top2.values[:, 1] if G > 1 else 0.0)
        order = torch.argsort(margin, descending=True).tolist()
        sim_cpu = sim.cpu()
        counts = [0] * G
        groups_list: List[List[int]] = [[] for _ in range(G)]
        for r in order:
            # pick best non-full group
            prefs = torch.argsort(sim_cpu[r], descending=True).tolist()
            for g in prefs:
                if counts[g] < NG:
                    groups_list[g].append(r)
                    counts[g] += 1
                    break
        perm = torch.tensor(groups_list, device="cuda", dtype=torch.int64)  # [G, NG]
        inv_g = torch.empty(N, device="cuda", dtype=torch.int32)
        inv_l = torch.empty(N, device="cuda", dtype=torch.int32)
        g_ids = torch.arange(G, device="cuda", dtype=torch.int32).unsqueeze(1).expand(G, NG)
        l_ids = torch.arange(NG, device="cuda", dtype=torch.int32).unsqueeze(0).expand(G, NG)
        inv_g[perm.reshape(-1)] = g_ids.reshape(-1)
        inv_l[perm.reshape(-1)] = l_ids.reshape(-1)
        res = (perm, inv_g, inv_l)
        self._cluster_cache[G] = res
        return res

    def fit_lowrank(self, rank: int, target_B: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact activation-weighted optimal rank-r factorization U[r, K], V[N, r] minimizing ||A_cal(U^T V^T - B^T)||_F."""
        r = max(16, min(rank, self.K - 1, self.N - 1))
        r = (r // 16) * 16
        if target_B is None:
            U_s, S, Vh = self.svd_U[:, :r], self.svd_S[:r], self.svd_Vh[:r, :]
        else:
            RBt = self.R_sqrt @ target_B.t()
            U_s, S, Vh = torch.linalg.svd(RBt, full_matrices=False)
            U_s, S, Vh = U_s[:, :r], S[:r], Vh[:r, :]
        s_sq = S.clamp(min=0.0).sqrt()
        # A @ U^T @ V^T where U_mat = (R_inv @ U_s * s_sq)^T : [r, K], V_mat = (s_sq[:, None] * Vh)^T : [N, r]
        U_mat = (self.R_inv @ (U_s * s_sq.unsqueeze(0))).t().contiguous()  # [r, K]
        V_mat = (s_sq.unsqueeze(1) * Vh).t().contiguous()                  # [N, r]
        return U_mat, V_mat

    def fit_grouped_k_sparse(
        self,
        G: int,
        k_keep: float,
        cluster_rows: bool,
        ridge: float,
        target_B: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Fit grouped 2D block-K sparse weights with exact per-group activation-weighted ridge regression!
        Returns: (Idx[G, KA] int32, Bg[G, NG, KA] f32, perm[G, NG]|None, inv_g[N]|None, inv_l[N]|None)."""
        B_tgt = self.B_f if target_B is None else target_B
        N, K = self.N, self.K
        NG = N // G
        KA = max(32, min(K, int(round(K * k_keep / 32.0)) * 32))

        if cluster_rows and G > 1:
            perm, inv_g, inv_l = self.get_row_clusters(G)
            B_grp = B_tgt[perm]  # [G, NG, K]
        else:
            perm = inv_g = inv_l = None
            B_grp = B_tgt.view(G, NG, K)

        # Importance of each K channel for each group g: sum_{n in g} B_grp[g, n, k]^2 * gram_diag[k]
        imp = (B_grp ** 2).sum(dim=1) * self.gram_diag.unsqueeze(0)  # [G, K]
        Idx = torch.topk(imp, KA, dim=1, largest=True, sorted=False).indices  # [G, KA]
        Idx, _ = torch.sort(Idx, dim=1)  # sorted indices -> coalesced memory reads in gather!

        # Prior-anchored exact per-group ridge refit:
        #   min_{Bg} ||A_g Bg^T - A_cal B_grp^T||_F^2 + lam * ||Bg - B_0||_F^2
        # Uses primal solve when KA <= M_cal, and exact Woodbury dual solve when KA > M_cal!
        lam = ridge * self.gram_scale
        M_cal = self.A_cal_f.shape[0]
        Bg_out = torch.empty((G, NG, KA), device="cuda", dtype=torch.float32)
        if KA <= M_cal:
            eye_k = torch.eye(KA, device="cuda", dtype=torch.float32)
            for g in range(G):
                idx_g = Idx[g]
                B0_g = B_grp[g][:, idx_g]                                  # [NG, KA]
                G_sub = self.gram[idx_g][:, idx_g] + lam * eye_k           # [KA, KA]
                rhs = self.gram[idx_g] @ B_grp[g].t() + lam * B0_g.t()     # [KA, NG]
                Bg_out[g] = torch.linalg.solve(G_sub, rhs).t()
        else:
            eye_m = torch.eye(M_cal, device="cuda", dtype=torch.float32)
            Y_tgt = self.A_cal_f @ B_grp.transpose(1, 2)                   # [G, M_cal, NG]
            for g in range(G):
                idx_g = Idx[g]
                A_g = self.A_cal_f[:, idx_g]                               # [M_cal, KA]
                B0_g = B_grp[g][:, idx_g]                                  # [NG, KA]
                resid = Y_tgt[g] - (A_g @ B0_g.t())                        # [M_cal, NG]
                K_m = (A_g @ A_g.t()) + lam * eye_m                        # [M_cal, M_cal]
                alpha = torch.linalg.solve(K_m, resid)                     # [M_cal, NG]
                Bg_out[g] = B0_g + (alpha.t() @ A_g)                       # [NG, KA]
        return Idx.to(torch.int32).contiguous(), Bg_out.contiguous(), perm, inv_g, inv_l


def _make_dense_gemm_fn(dtype: str, A_ref: torch.Tensor, W_bf: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build an honest end-to-end `A: bf16 -> C: bf16` runner for a single linear op (BF16/FP8/INT8)."""
    M, K = A_ref.shape
    N = W_bf.shape[0]
    if dtype == "bf16":
        W_c = W_bf.contiguous()
        return lambda A: F.linear(A, W_c)
    if dtype == "f8e4m3":
        if M >= 16 and M % 16 == 0 and N % 16 == 0 and K % 16 == 0:
            Wq, Ws = _quant_fp8_row(W_bf)
            Wt = Wq.t()
            Ws_r = Ws.unsqueeze(0)
            def _run_f8(A: torch.Tensor, _wt=Wt, _ws=Ws_r) -> torch.Tensor:
                Aq, As = _quant_fp8_row(A)
                return torch._scaled_mm(Aq, _wt, scale_a=As.unsqueeze(1), scale_b=_ws, out_dtype=torch.bfloat16)
            return _run_f8
        W_c = W_bf.contiguous()
        return lambda A: F.linear(A, W_c)
    if dtype == "i8":
        Wq, Ws = _quant_i8_row(W_bf)
        kern = _get_leaf_kernels()["mm_i8"]
        out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        dv = tuple({"M": M, "N": N, "K": K}[d] for d in kern.dim_names)
        gr = tuple(int(f(*dv)) for f in kern._grid_fns)
        def _run_i8(A: torch.Tensor, _wq=Wq, _ws=Ws, _k=kern, _o=out, _dv=dv, _gr=gr) -> torch.Tensor:
            Aq, As = _quant_i8_row(A)
            _k._fn(Aq.data_ptr(), _wq.data_ptr(), As.data_ptr(), _ws.data_ptr(), 1.0, _o.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
            return _o
        return _run_i8
    raise ValueError(dtype)


def _eval_genome(
    genome: BF16Genome,
    cache: _LayerCalCache,
    leaf: Dict[str, Any],
    copies: int,
) -> Optional[Dict[str, Any]]:
    """Prepare weights on A_cal, verify error strictly on A_val, and time cold-L2 end-to-end on GPU."""
    M, K, N = cache.M, cache.K, cache.N
    dt = genome.internal_dtype
    fam = genome.family

    # Validity checks (minimal physical divisibility only)
    G = genome.groups if fam in ("grouped_k", "hybrid") else 1
    if N % G != 0:
        return None
    NG = N // G
    if NG < 16 or (dt in ("f8e4m3", "i8") and NG % 16 != 0):
        return None

    with torch.no_grad():
        runners: List[Callable[[torch.Tensor], torch.Tensor]] = []

        if fam == "dense":
            for _ in range(copies):
                runners.append(_make_dense_gemm_fn(dt, cache.A_val, cache.B_bf.clone()))

        elif fam == "lowrank":
            r = max(16, min(genome.rank, min(N, K) - 16))
            r = (r // 16) * 16
            if r < 16:
                return None
            U_f, V_f = cache.fit_lowrank(r)
            U_bf, V_bf = U_f.to(torch.bfloat16), V_f.to(torch.bfloat16)
            for _ in range(copies):
                fn1 = _make_dense_gemm_fn(dt, cache.A_val, U_bf.clone())
                # Probe shape for fn2
                H_probe = torch.empty((M, r), device="cuda", dtype=torch.bfloat16)
                fn2 = _make_dense_gemm_fn(dt, H_probe, V_bf.clone())
                runners.append(lambda A, _f1=fn1, _f2=fn2: _f2(_f1(A)))

        elif fam == "grouped_k":
            Idx, Bg_f, perm, inv_g, inv_l = cache.fit_grouped_k_sparse(
                G, genome.k_keep, genome.cluster_rows, genome.ridge
            )
            KA = Idx.shape[1]
            Bg_bf = Bg_f.to(torch.bfloat16).contiguous()
            if G == 1:
                idx_1d = Idx[0].contiguous()
                k_g = leaf["gather_1d"]
                As_buf = torch.empty((M, KA), device="cuda", dtype=torch.bfloat16)
                B_sub = Bg_bf[0].contiguous()
                for _ in range(copies):
                    fn_mm = _make_dense_gemm_fn(dt, As_buf, B_sub.clone())
                    idx_c = idx_1d.clone()
                    def _run_g1(A: torch.Tensor, _idx=idx_c, _as=As_buf, _mm=fn_mm, _kg=k_g) -> torch.Tensor:
                        _kg.launch({"A": A, "Idx": _idx, "As": _as}, {"M": M, "K": K, "KA": KA})
                        return _mm(_as)
                    runners.append(_run_g1)
            else:
                # Grouped 2D Block-K Sparse: pure-Bean gather_grp + batched GEMM (+ pure-Bean unpermute if clustered!)
                k_g = leaf["gather_grp"]
                Ag_buf = torch.empty((G, M, KA), device="cuda", dtype=torch.bfloat16)
                C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                k_fin = leaf["unperm_gmn"] if (genome.cluster_rows and inv_g is not None) else leaf["gmn_to_mn"]
                if dt == "bf16":
                    BgT = Bg_bf.transpose(1, 2).contiguous()
                    for _ in range(copies):
                        idx_c = Idx.clone()
                        bgt_c = BgT.clone()
                        ig_c = inv_g.clone() if inv_g is not None else None
                        il_c = inv_l.clone() if inv_l is not None else None
                        def _run_gb(A: torch.Tensor, _idx=idx_c, _bgt=bgt_c, _ig=ig_c, _il=il_c) -> torch.Tensor:
                            k_g.launch({"A": A, "Idx": _idx, "Ag": Ag_buf}, {"G": G, "M": M, "K": K, "KA": KA})
                            Cg = torch.bmm(Ag_buf, _bgt)
                            if _ig is not None:
                                k_fin.launch({"Cg": Cg, "InvG": _ig, "InvL": _il, "C": C_out}, {"G": G, "M": M, "NG": NG, "N": N})
                            else:
                                k_fin.launch({"Cg": Cg, "C": C_out}, {"G": G, "M": M, "NG": NG})
                            return C_out
                        runners.append(_run_gb)
                else:
                    # Per-group FP8/INT8 GEMMs (reuses Ag_buf per group)
                    for _ in range(copies):
                        idx_c = Idx.clone()
                        fns_g = [_make_dense_gemm_fn(dt, Ag_buf[g], Bg_bf[g].clone()) for g in range(G)]
                        ig_c = inv_g.clone() if inv_g is not None else None
                        il_c = inv_l.clone() if inv_l is not None else None
                        Cg_buf = torch.empty((G, M, NG), device="cuda", dtype=torch.bfloat16)
                        def _run_gq(A: torch.Tensor, _idx=idx_c, _fns=fns_g, _cg=Cg_buf, _ig=ig_c, _il=il_c) -> torch.Tensor:
                            k_g.launch({"A": A, "Idx": _idx, "Ag": Ag_buf}, {"G": G, "M": M, "K": K, "KA": KA})
                            for g in range(G):
                                _cg[g].copy_(_fns[g](Ag_buf[g]))
                            if _ig is not None:
                                k_fin.launch({"Cg": _cg, "InvG": _ig, "InvL": _il, "C": C_out}, {"G": G, "M": M, "NG": NG, "N": N})
                            else:
                                k_fin.launch({"Cg": _cg, "C": C_out}, {"G": G, "M": M, "NG": NG})
                            return C_out
                        runners.append(_run_gq)

        elif fam == "hybrid":
            r = max(16, min(genome.rank, min(N, K) - 16))
            r = (r // 16) * 16
            if r < 16:
                return None
            if genome.order == "lr_first":
                U_f, V_f = cache.fit_lowrank(r)
                B_res = cache.B_f - (V_f @ U_f)
                Idx, Bg_f, perm, inv_g, inv_l = cache.fit_grouped_k_sparse(
                    G, genome.k_keep, genome.cluster_rows, genome.ridge, target_B=B_res
                )
            else:
                Idx, Bg_f, perm, inv_g, inv_l = cache.fit_grouped_k_sparse(
                    G, genome.k_keep, genome.cluster_rows, genome.ridge
                )
                # Reconstruct dense equivalent of Bg_f to compute exact residual for low-rank
                B_sp_dense = torch.zeros_like(cache.B_f)
                for g in range(G):
                    rows = perm[g] if perm is not None else torch.arange(g * NG, (g + 1) * NG, device="cuda")
                    B_sp_dense[rows[:, None], Idx[g].long()[None, :]] = Bg_f[g]
                U_f, V_f = cache.fit_lowrank(r, target_B=cache.B_f - B_sp_dense)

            KA = Idx.shape[1]
            U_bf, V_bf = U_f.to(torch.bfloat16).contiguous(), V_f.to(torch.bfloat16).contiguous()
            Bg_bf = Bg_f.to(torch.bfloat16).contiguous()
            H_probe = torch.empty((M, r), device="cuda", dtype=torch.bfloat16)

            if G == 1:
                idx_1d = Idx[0].contiguous()
                k_g = leaf["gather_1d"]
                As_buf = torch.empty((M, KA), device="cuda", dtype=torch.bfloat16)
                B_sub = Bg_bf[0].contiguous()
                for _ in range(copies):
                    fn_sp = _make_dense_gemm_fn(dt, As_buf, B_sub.clone())
                    fn_u = _make_dense_gemm_fn(dt, cache.A_val, U_bf.clone())
                    fn_v = _make_dense_gemm_fn(dt, H_probe, V_bf.clone())
                    idx_c = idx_1d.clone()
                    def _run_h1(A: torch.Tensor, _idx=idx_c, _as=As_buf, _fsp=fn_sp, _fu=fn_u, _fv=fn_v) -> torch.Tensor:
                        k_g.launch({"A": A, "Idx": _idx, "As": _as}, {"M": M, "K": K, "KA": KA})
                        return _fsp(_as) + _fv(_fu(A))
                    runners.append(_run_h1)
            else:
                k_g = leaf["gather_grp"]
                Ag_buf = torch.empty((G, M, KA), device="cuda", dtype=torch.bfloat16)
                C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                k_add = leaf["add_unperm_gmn"] if (genome.cluster_rows and inv_g is not None) else leaf["add_gmn"]
                BgT = Bg_bf.transpose(1, 2).contiguous()
                for _ in range(copies):
                    idx_c = Idx.clone()
                    bgt_c = BgT.clone()
                    ig_c = inv_g.clone() if inv_g is not None else None
                    il_c = inv_l.clone() if inv_l is not None else None
                    fn_u = _make_dense_gemm_fn(dt, cache.A_val, U_bf.clone())
                    fn_v = _make_dense_gemm_fn(dt, H_probe, V_bf.clone())
                    def _run_hg(A: torch.Tensor, _idx=idx_c, _bgt=bgt_c, _ig=ig_c, _il=il_c, _fu=fn_u, _fv=fn_v) -> torch.Tensor:
                        k_g.launch({"A": A, "Idx": _idx, "Ag": Ag_buf}, {"G": G, "M": M, "K": K, "KA": KA})
                        Cg = torch.bmm(Ag_buf, _bgt)
                        Res = _fv(_fu(A))
                        if _ig is not None:
                            k_add.launch({"Cg": Cg, "Res": Res, "InvG": _ig, "InvL": _il, "C": C_out}, {"G": G, "M": M, "NG": NG, "N": N})
                        else:
                            k_add.launch({"Cg": Cg, "Res": Res, "C": C_out}, {"G": G, "M": M, "NG": NG})
                        return C_out
                    runners.append(_run_hg)

        elif fam in ("n_sparse", "n_cur"):
            NA = max(32, min(N - 16, int(round(N * genome.n_keep / 32.0)) * 32))
            if NA < 32 or NA >= N:
                return None
            keep_idx = torch.topk(cache.row_energy, NA, largest=True, sorted=False).indices
            keep_idx, _ = torch.sort(keep_idx)
            B_sub_bf = cache.B_bf[keep_idx].contiguous()
            if fam == "n_sparse":
                full_to_sub = torch.full((N,), -1, device="cuda", dtype=torch.int32)
                full_to_sub[keep_idx] = torch.arange(NA, device="cuda", dtype=torch.int32)
                k_sc = leaf["scatter_n"]
                C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                for _ in range(copies):
                    fn_sub = _make_dense_gemm_fn(dt, cache.A_val, B_sub_bf.clone())
                    f2s = full_to_sub.clone()
                    def _run_ns(A: torch.Tensor, _fn=fn_sub, _f2s=f2s) -> torch.Tensor:
                        Csub = _fn(A)
                        k_sc.launch({"Csub": Csub, "FullToSub": _f2s, "C": C_out}, {"M": M, "NA": NA, "N": N})
                        return C_out
                    runners.append(_run_ns)
            else:
                # Output-row CUR / Nyström: Y_sub = A @ B_sub^T, then Y_hat = Y_sub @ P where P = argmin ||Y_sub P - Y_cal||
                Y_sub = cache.Y_cal[:, keep_idx]  # [M_cal, NA]
                G_y = Y_sub.t() @ Y_sub
                lam = genome.ridge * float(G_y.diag().mean().clamp(min=1e-8).item())
                P_f = torch.linalg.solve(G_y + lam * torch.eye(NA, device="cuda"), Y_sub.t() @ cache.Y_cal)  # [NA, N]
                P_t_bf = P_f.t().contiguous().to(torch.bfloat16)  # [N, NA]
                C_probe = torch.empty((M, NA), device="cuda", dtype=torch.bfloat16)
                for _ in range(copies):
                    fn_sub = _make_dense_gemm_fn(dt, cache.A_val, B_sub_bf.clone())
                    fn_p = _make_dense_gemm_fn(dt, C_probe, P_t_bf.clone())
                    runners.append(lambda A, _f1=fn_sub, _f2=fn_p: _f2(_f1(A)))
        else:
            return None

        # 1. Held-out validation accuracy on A_val
        C_val = runners[0](cache.A_val)
        torch.cuda.synchronize()
        if not torch.isfinite(C_val).all():
            return None
        val_err = float((C_val.float() - cache.Y_val).norm().item() / max(cache.y_val_norm, 1e-6))

        # 2. Honest cold-L2 latency across rotating copies
        cold_ms = _bms_cold([lambda _r=r: _r(cache.A_val) for r in runners], warmup=2, iters=10)

        return {
            "genome": asdict(genome),
            "desc": genome.short_desc(),
            "internal_dtype": dt,
            "family": fam,
            "cold_ms": round(cold_ms, 5),
            "val_rel_rmse": round(val_err, 5),
        }


def _pareto_front(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(records, key=lambda r: (r["cold_ms"], r["val_rel_rmse"]))
    front: List[Dict[str, Any]] = []
    best_err = float("inf")
    for r in ordered:
        if r["val_rel_rmse"] < best_err - 1e-5:
            front.append(r)
            best_err = r["val_rel_rmse"]
    return front


def evolve_bf16_layer(
    name: str,
    B_bf: torch.Tensor,
    A_cal: torch.Tensor,
    A_val: torch.Tensor,
    *,
    budget: int = 120,
    seed: int = 20261223,
) -> Dict[str, Any]:
    """Run unrestricted 2D Pareto evolution (cold_ms vs val_rel_rmse) for a BF16 -> BF16 linear layer."""
    rng = random.Random(seed ^ hash((name, B_bf.shape)))
    leaf = _get_leaf_kernels()
    cache = _LayerCalCache(B_bf, A_cal, A_val)
    N, K = cache.N, cache.K

    # Cold-L2 rotating copies (>80 MB)
    bytes_per_w = N * K * 2
    copies = max(2, min(8, int((80 * 1024 * 1024) // max(bytes_per_w, 1)) + 1))

    # Valid G divisors of N where NG >= 32 and NG % 16 == 0
    valid_Gs = [g for g in (1, 2, 4, 8, 16, 32) if N % g == 0 and (N // g) >= 32 and (N // g) % 16 == 0]
    max_rank = min(N, K) // 2
    rank_choices = [r for r in (32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768) if r <= max_rank]
    k_choices = [0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.50, 0.5625, 0.625, 0.75, 0.875]
    n_choices = [0.25, 0.375, 0.50, 0.625, 0.75, 0.875]
    ridge_choices = [1e-5, 1e-4, 1e-3, 1e-2]
    families = ["grouped_k", "lowrank", "hybrid", "n_sparse", "n_cur", "dense"]
    dtypes = ["bf16", "f8e4m3", "i8"]

    def _rand_genome(force_bf16: bool = False) -> BF16Genome:
        fam = rng.choice(families)
        dt = "bf16" if force_bf16 else rng.choice(dtypes)
        return BF16Genome(
            family=fam,
            internal_dtype=dt,
            groups=rng.choice(valid_Gs),
            k_keep=rng.choice(k_choices),
            rank=rng.choice(rank_choices) if rank_choices else 64,
            n_keep=rng.choice(n_choices),
            cluster_rows=rng.choice([False, True]),
            order=rng.choice(["lr_first", "sp_first"]),
            ridge=rng.choice(ridge_choices),
        )

    def _mutate(g: BF16Genome, force_bf16: bool = False) -> BF16Genome:
        d = asdict(g)
        for _ in range(rng.randint(1, 3)):
            field = rng.choice(["family", "internal_dtype", "groups", "k_keep", "rank", "n_keep", "cluster_rows", "order", "ridge"])
            if field == "family":
                d["family"] = rng.choice(families)
            elif field == "internal_dtype":
                d["internal_dtype"] = "bf16" if force_bf16 else rng.choice(dtypes)
            elif field == "groups":
                d["groups"] = rng.choice(valid_Gs)
            elif field == "k_keep":
                # Local step or jump
                if rng.random() < 0.6:
                    d["k_keep"] = max(0.10, min(0.92, round((d["k_keep"] + rng.uniform(-0.15, 0.15)) * 16) / 16))
                else:
                    d["k_keep"] = rng.choice(k_choices)
            elif field == "rank" and rank_choices:
                d["rank"] = rng.choice(rank_choices)
            elif field == "n_keep":
                d["n_keep"] = rng.choice(n_choices)
            elif field == "cluster_rows":
                d["cluster_rows"] = not d["cluster_rows"]
            elif field == "order":
                d["order"] = "sp_first" if d["order"] == "lr_first" else "lr_first"
            elif field == "ridge":
                d["ridge"] = rng.choice(ridge_choices)
        if force_bf16:
            d["internal_dtype"] = "bf16"
        return BF16Genome(**d)

    def _crossover(a: BF16Genome, b: BF16Genome, force_bf16: bool = False) -> BF16Genome:
        da, db = asdict(a), asdict(b)
        dc = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in da}
        if force_bf16:
            dc["internal_dtype"] = "bf16"
        return BF16Genome(**dc)

    t0 = time.time()
    all_recs: List[Dict[str, Any]] = []
    seen = set()

    # Always evaluate exact dense BF16 baseline first as reference anchor
    base_g = BF16Genome("dense", "bf16", 1, 1.0, 0, 1.0, False, "lr_first", 1e-4)
    seen.add(base_g.key())
    base_rec = _eval_genome(base_g, cache, leaf, copies)
    assert base_rec is not None
    t_bf16 = base_rec["cold_ms"]
    base_rec["speedup"] = 1.0
    all_recs.append(base_rec)

    # Also seed dense f8/i8 once so evolution doesn't miss trivial anchors
    for dt in ("f8e4m3", "i8"):
        g0 = BF16Genome("dense", dt, 1, 1.0, 0, 1.0, False, "lr_first", 1e-4)
        if g0.key() not in seen:
            seen.add(g0.key())
            rec = _eval_genome(g0, cache, leaf, copies)
            if rec is not None:
                rec["speedup"] = round(t_bf16 / rec["cold_ms"], 3)
                all_recs.append(rec)

    # Unrestricted 2D Pareto evolution (half budget explicitly explores pure-BF16 frontier too so both frontiers are deeply populated!)
    attempts = 0
    while len(all_recs) < budget and attempts < budget * 6:
        attempts += 1
        # Alternate pressure on pure-BF16 Pareto front & full unrestricted Pareto front
        focus_bf16 = (len(all_recs) % 2 == 0)
        pool = [r for r in all_recs if r["internal_dtype"] == "bf16"] if focus_bf16 else all_recs
        front = _pareto_front(pool)

        if len(all_recs) < max(24, budget // 3) or not front:
            cand = _rand_genome(force_bf16=focus_bf16)
        else:
            r_u = rng.random()
            if r_u < 0.45 and len(front) >= 2:
                p1, p2 = rng.sample(front, 2)
                cand = _mutate(_crossover(BF16Genome(**p1["genome"]), BF16Genome(**p2["genome"]), force_bf16=focus_bf16), force_bf16=focus_bf16)
            elif r_u < 0.85:
                p1 = rng.choice(front)
                cand = _mutate(BF16Genome(**p1["genome"]), force_bf16=focus_bf16)
            else:
                cand = _rand_genome(force_bf16=focus_bf16)

        k = cand.key()
        if k in seen:
            continue
        seen.add(k)
        rec = _eval_genome(cand, cache, leaf, copies)
        if rec is None:
            continue
        rec["speedup"] = round(t_bf16 / rec["cold_ms"], 3)
        all_recs.append(rec)

    dt_s = time.time() - t0
    bf16_front = _pareto_front([r for r in all_recs if r["internal_dtype"] == "bf16"])
    unres_front = _pareto_front(all_recs)

    print(f"=== {name} ({cache.M}x{N}x{K}, copies={copies}) | dense_bf16={t_bf16:.4f}ms | eval={len(all_recs)} in {dt_s:.1f}s ===")
    print("  [1] PURE-BF16-ONLY Pareto Frontier (zero FP8/INT8 quantization):")
    for r in bf16_front:
        if r["speedup"] >= 1.00 or r["family"] == "dense":
            print(f"    {r['cold_ms']:.4f}ms ({r['speedup']:4.2f}x) | val_rel_rmse={r['val_rel_rmse']*100:5.2f}% | {r['desc']}")
    print("  [2] FULL UNRESTRICTED BF16->BF16 Pareto Frontier (any structure + any internal precision):")
    for r in unres_front:
        if r["speedup"] >= 1.00 or r["family"] == "dense":
            print(f"    {r['cold_ms']:.4f}ms ({r['speedup']:4.2f}x) | val_rel_rmse={r['val_rel_rmse']*100:5.2f}% | {r['desc']}")
    print()

    return {
        "name": name,
        "shape": [cache.M, N, K],
        "dense_bf16_ms": t_bf16,
        "n_evaluated": len(all_recs),
        "elapsed_s": round(dt_s, 1),
        "pure_bf16_pareto": bf16_front,
        "unrestricted_pareto": unres_front,
    }


def run_qwen15b_bf16_evolution(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    budget: int = 120,
    out_json: str = "gemm/portfolios/bf16_pareto_qwen15b.json",
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Capturing real calibration & held-out validation activations from {model_id}...")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    # Use genuinely diverse, non-repeating real text + code from the workspace so A_cal and A_val are full-rank!
    repo_root = Path(__file__).resolve().parents[1]
    cal_chunks: List[str] = []
    val_chunks: List[str] = []
    src_files = sorted(list((repo_root / "gemm").glob("*.py")) + list((repo_root / "cubeans").rglob("*.py")) + list(repo_root.glob("*.md")))
    for i, fp in enumerate(src_files):
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if i % 2 == 0:
            cal_chunks.append(txt)
        else:
            val_chunks.append(txt)
    cal_text = "\n\n".join(cal_chunks)
    val_text = "\n\n".join(val_chunks)

    cal_ids = tok(cal_text, return_tensors="pt", truncation=True, max_length=1024).input_ids.cuda()
    val_ids = tok(val_text, return_tensors="pt", truncation=True, max_length=1024).input_ids.cuda()

    targets = [
        ("L14_gate_proj", model.model.layers[14].mlp.gate_proj),
        ("L14_down_proj", model.model.layers[14].mlp.down_proj),
        ("L14_q_proj",    model.model.layers[14].self_attn.q_proj),
    ]
    captured: Dict[str, Dict[str, torch.Tensor]] = {n: {} for n, _ in targets}

    def _capture(tag: str, ids: torch.Tensor):
        hooks = []
        for name, mod in targets:
            def _hk(_m, inp, _out, _n=name, _t=tag):
                captured[_n][_t] = inp[0].detach().reshape(-1, inp[0].shape[-1]).contiguous()
            hooks.append(mod.register_forward_hook(_hk))
        with torch.no_grad():
            model(ids)
        for h in hooks:
            h.remove()

    _capture("cal", cal_ids)
    _capture("val", val_ids)

    # Extract weights & free the rest of the 1.5B model so GPU has full VRAM for cold-L2 evolution!
    layer_data = [(name, mod.weight.detach().clone(), captured[name]["cal"], captured[name]["val"]) for name, mod in targets]
    del model
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {"model_id": model_id, "layers": {}}
    for name, W, A_cal, A_val in layer_data:
        results["layers"][name] = evolve_bf16_layer(name, W, A_cal, A_val, budget=budget)

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Pareto results to {out_p}")
    return results


if __name__ == "__main__":
    run_qwen15b_bf16_evolution(budget=120)
