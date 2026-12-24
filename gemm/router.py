"""Runtime O(1) shape-routing GeneralizedGEMM dispatcher for any `(M, N, K)` shape."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from gemm.evolver import GEMM_VARIANTS, default_portfolio_path, load_portfolio
from gemm.regimes import classify_shape, eval_router_tree

_ACT_MODES = {
    "none": 0,
    "linear": 0,
    "silu": 1,
    "relu": 2,
    "gelu": 3,
}


class GeneralizedGEMM:
    """Shape-polymorphic pure-Bean GEMM backed by a compiled multi-regime schedule portfolio.

    Accepts **any** positive `(M, N, K)` dimensions (aligned, prime/odd, decode `M=1`,
    small batch, wide projections, deep-K, or large square), routes in O(1) to the
    corresponding evolved Bean kernel, and caches zero-bias/zero-residual buffers per device.
    """

    def __init__(
        self,
        variant: str = "fp8",
        portfolio: Optional[Dict[str, Any]] = None,
        portfolio_path: Optional[Path] = None,
        *,
        fp_contract: str = "fast_math",
        precompile: bool = False,
    ) -> None:
        if variant not in GEMM_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(GEMM_VARIANTS)}")
        self.variant = variant
        self.vcfg = GEMM_VARIANTS[variant]
        self.fp_contract = fp_contract
        self._v052_view_mode: str = "static"
        self._v052_block_k: int = 64
        self._v052_kfold_op: str = "+"
        self._v052_pipe_stages: int = 2
        self._v052_split_k: int = 1
        self._v052_split_k_mode: str = "workspace"
        self._v052_tile_k: Optional[int] = None
        self._v052_kernel: Any = None

        if portfolio is not None:
            self.portfolio = portfolio
        elif portfolio_path is not None:
            self.portfolio = load_portfolio(Path(portfolio_path))
        else:
            from cubeans.runtime.dispatch import get_hardware_summary

            p = default_portfolio_path(variant, get_hardware_summary().arch)
            if p.exists():
                self.portfolio = load_portfolio(p)
            else:
                self.portfolio = {"variant": variant, "regimes": {}}

        self._regime_schedules: Dict[str, Optional[Dict[str, Any]]] = {}
        self._kernel_schedules: Dict[str, Dict[str, Any]] = {}
        self._regime_to_kid: Dict[str, str] = {}
        for rname, entry in self.portfolio.get("regimes", {}).items():
            if entry.get("passed") and entry.get("schedule_dict"):
                sched = dict(entry["schedule_dict"])
                kid = str(entry.get("kernel_id") or rname)
                self._regime_schedules[rname] = sched
                self._regime_to_kid[rname] = kid
                self._kernel_schedules[kid] = sched

        lr = self.portfolio.get("learned_router")
        self._learned_tree: Optional[Dict[str, Any]] = lr.get("tree") if isinstance(lr, dict) else None
        self._compiled: Dict[str, Any] = {}
        self._dispatch_cache: Dict[Tuple[int, int, int], Tuple[Any, Tuple[int, ...], int, int, int]] = {}
        self._zero_bufs: Dict[Tuple[str, int, torch.dtype, int], torch.Tensor] = {}
        self._one_bufs: Dict[Tuple[int, int], torch.Tensor] = {}

        if precompile:
            for kid in list(self._kernel_schedules.keys()):
                self._get_kernel(kid)

    @classmethod
    def fp8(cls, portfolio_path: Optional[Path] = None, **kwargs: Any) -> "GeneralizedGEMM":
        return cls("fp8", portfolio_path=portfolio_path, **kwargs)

    @classmethod
    def bf16_epilogue(cls, portfolio_path: Optional[Path] = None, **kwargs: Any) -> "GeneralizedGEMM":
        return cls("bf16_epilogue", portfolio_path=portfolio_path, **kwargs)

    @classmethod
    def fused_view(
        cls,
        dtype: str = "f8e4m3",
        *,
        view_mode: str = "static",
        block_k: int = 64,
        kfold_op: str = "+",
        pipe_stages: int = 2,
        split_k: int = 1,
        split_k_mode: str = "workspace",
        **kwargs: Any,
    ) -> "GeneralizedGEMM":
        vmap = {"f8e4m3": "fp8_fused_view", "f8e5m2": "fp8_e5m2_fused_view", "i8": "i8_fused_view"}
        if dtype not in vmap:
            raise ValueError(f"Unsupported fused_view dtype {dtype!r}; choose from {sorted(vmap)}")
        obj = cls(vmap[dtype], **kwargs)
        obj._v052_view_mode = str(view_mode)
        obj._v052_block_k = int(block_k)
        obj._v052_kfold_op = str(kfold_op)
        obj._v052_pipe_stages = int(pipe_stages)
        obj._v052_split_k = int(split_k)
        obj._v052_split_k_mode = str(split_k_mode)
        return obj

    @classmethod
    def sp24(
        cls,
        dtype: str = "bf16",
        *,
        tile_k: Optional[int] = None,
        pipe_stages: int = 2,
        split_k: int = 1,
        split_k_mode: str = "workspace",
        **kwargs: Any,
    ) -> "GeneralizedGEMM":
        vname = f"sp24_{dtype}"
        if vname not in GEMM_VARIANTS:
            raise ValueError(f"Unsupported sp24 dtype {dtype!r}")
        obj = cls(vname, **kwargs)
        obj._v052_tile_k = tile_k
        obj._v052_pipe_stages = int(pipe_stages)
        obj._v052_split_k = int(split_k)
        obj._v052_split_k_mode = str(split_k_mode)
        return obj

    def _get_v052_fused_view_kernel(self) -> Any:
        if self._v052_kernel is not None:
            return self._v052_kernel
        import tempfile
        from cubeans.runtime.jit import compile_kernel
        from gemm.gp_bean import BeanScheduleGene, synthesize_fused_view_stage_source

        dt = self.vcfg["dtype"]
        op_name = f"router_fv_{dt}_{self._v052_view_mode}_b{self._v052_block_k}_p{self._v052_pipe_stages}_sk{self._v052_split_k}"
        src = synthesize_fused_view_stage_source(
            op_name,
            dt,
            view_mode=self._v052_view_mode,
            block_k=self._v052_block_k,
            kfold_op=self._v052_kfold_op,
            use_kgather=False,
        )
        td = Path(tempfile.gettempdir()) / "cubeans_router_v052"
        td.mkdir(parents=True, exist_ok=True)
        sp = td / f"{op_name}.bean"
        sp.write_text(src, encoding="utf-8")
        sched = BeanScheduleGene(
            pipe_stages=self._v052_pipe_stages,
            split_k=self._v052_split_k,
            split_k_mode=self._v052_split_k_mode,
        )
        try:
            kern = compile_kernel(
                sp,
                dtype="native",
                schedule_overrides=sched.to_overrides(dt),
                fp_contract=self.fp_contract,
                require_zero_spill=False,
            )
        except Exception:
            kern = compile_kernel(sp, dtype="native", fp_contract=self.fp_contract, require_zero_spill=False)
        self._v052_kernel = kern
        return kern

    def route(self, M: int, N: int, K: int) -> str:
        """Return the active kernel/regime key for `(M, N, K)` (uses GPU-fitted tree if available)."""
        if self._learned_tree is not None:
            kid = eval_router_tree(self._learned_tree, M, N, K)
            if kid in self._kernel_schedules:
                return kid
        r = classify_shape(M, N, K)
        if r in self._regime_to_kid:
            return self._regime_to_kid[r]
        if "irregular" in self._regime_to_kid:
            return self._regime_to_kid["irregular"]
        if self._kernel_schedules:
            return next(iter(self._kernel_schedules.keys()))
        return "default"

    def _get_kernel(self, key: str) -> Any:
        kern = self._compiled.get(key)
        if kern is not None:
            return kern
        from cubeans.ops.torch_ops import _try_get_kernel

        sched = self._kernel_schedules.get(key, self._regime_schedules.get(key))
        kern = _try_get_kernel(
            self.vcfg["spec_id"],
            dtype=self.vcfg["dtype"],
            schedule_overrides=sched,
            fp_contract=self.fp_contract,
        )
        if kern is None:
            raise RuntimeError(f"Failed to compile Bean kernel {self.vcfg['spec_id']} for key={key!r}")
        self._compiled[key] = kern
        return kern

    def _zero_1d(self, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = ("1d", n, dtype, device.index or 0)
        buf = self._zero_bufs.get(key)
        if buf is None:
            buf = torch.zeros((n,), dtype=dtype, device=device)
            self._zero_bufs[key] = buf
        return buf

    def _zero_2d(self, m: int, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = ("2d", (m << 24) | n, dtype, device.index or 0)
        buf = self._zero_bufs.get(key)
        if buf is None:
            buf = torch.zeros((m, n), dtype=dtype, device=device)
            self._zero_bufs[key] = buf
        return buf

    def _one_1d(self, n: int, device: torch.device) -> torch.Tensor:
        key = (n, device.index or 0)
        buf = self._one_bufs.get(key)
        if buf is None:
            buf = torch.ones((n,), dtype=torch.float32, device=device)
            self._one_bufs[key] = buf
        return buf

    def _get_fast_plan(self, M: int, N: int, K: int) -> Tuple[Any, Tuple[int, ...], int, int, int]:
        """O(1) cached `(kernel, ordered_dim_vals, gx, gy, gz)` eliminating per-call tree & grid evals."""
        key = (M, N, K)
        plan = self._dispatch_cache.get(key)
        if plan is not None:
            return plan
        kern = self._get_kernel(self.route(M, N, K))
        dmap = {"M": M, "N": N, "K": K}
        dvals = tuple(dmap[d] for d in kern.dim_names)
        gx = int(kern._grid_fns[0](*dvals))
        gy = int(kern._grid_fns[1](*dvals))
        gz = int(kern._grid_fns[2](*dvals))
        plan = (kern, dvals, gx, gy, gz)
        if len(self._dispatch_cache) > 4096:
            self._dispatch_cache.clear()
        self._dispatch_cache[key] = plan
        return plan

    def __call__(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        scale_a: Optional[torch.Tensor] = None,
        scale_b: Optional[torch.Tensor] = None,
        inv_a_scale: float = 1.0,
        out_scale: float = 1.0,
        w_meta: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: str = "none",
        alpha: float = 1.0,
        beta: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute `A @ B^T` (with scales/epilogue/fused-view/sp24 per variant) for ANY shape `(..., K) x (N, K)`."""
        if self.vcfg["spec_id"] == "__v052_sp24__":
            from cubeans.nn.sparse import run_bean_sp24_linear

            if w_meta is None:
                raise ValueError(f"GeneralizedGEMM({self.variant!r}) requires w_meta=[N, ceil(K/32)] ordered u32 metadata")
            return run_bean_sp24_linear(
                A,
                B,
                w_meta,
                scale_b,
                dtype=self.vcfg["dtype"],
                scale_a=scale_a,
                out_scale=out_scale,
                bias=bias,
                tile_k=self._v052_tile_k,
                pipe_stages=self._v052_pipe_stages,
                split_k=self._v052_split_k,
                split_k_mode=self._v052_split_k_mode,
                out=out,
            )

        is_2d = A.dim() == 2
        if is_2d:
            M, K = A.shape
            A2 = A if A.is_contiguous() else A.contiguous()
            orig_shape = None
        else:
            orig_shape = A.shape[:-1]
            K = A.shape[-1]
            A2 = A.contiguous().reshape(-1, K)
            M = A2.shape[0]
        N = B.shape[0]
        B2 = B if B.is_contiguous() else B.contiguous()

        if self.vcfg["spec_id"] == "__v052_fused_view__":
            kern = self._get_v052_fused_view_kernel()
            C2 = torch.empty((M, N), dtype=torch.bfloat16, device=A2.device) if out is None else out.reshape(M, N)
            if self._v052_view_mode == "block_scale":
                kb = K // self._v052_block_k
                sa_t = scale_a if scale_a is not None else torch.ones((M, kb), dtype=torch.float32, device=A2.device)
                sb_t = scale_b if scale_b is not None else torch.ones((N, kb), dtype=torch.float32, device=A2.device)
                kern.launch(
                    {"A": A2, "B": B2, "SA": sa_t, "SB": sb_t, "inv_a_sc": float(inv_a_scale), "out_scale": float(out_scale), "C": C2},
                    {"M": M, "N": N, "K": K, "KB": kb},
                )
            else:
                sb_t = scale_b if scale_b is not None else self._one_1d(N, A2.device)
                kern.launch(
                    {"A": A2, "B": B2, "ScaleB": sb_t, "inv_a_sc": float(inv_a_scale), "out_scale": float(out_scale), "C": C2},
                    {"M": M, "N": N, "K": K},
                )
            if bias is not None:
                C2 = C2 + bias.to(C2.dtype)
            return C2 if is_2d else C2.reshape(*orig_shape, N)

        kern, dvals, gx, gy, gz = self._get_fast_plan(M, N, K)
        stream_ptr = torch.cuda.current_stream().cuda_stream

        if self.variant == "fp8":
            if out is None:
                C2 = torch.empty((M, N), dtype=torch.bfloat16, device=A2.device)
            else:
                C2 = out if (is_2d and out.is_contiguous()) else out.reshape(M, N)
            if scale_a is not None:
                sa = scale_a if (scale_a.dim() == 1 and scale_a.is_contiguous()) else scale_a.contiguous().reshape(-1)
            else:
                sa = self._one_1d(M, A2.device)
            if scale_b is not None:
                sb = scale_b if (scale_b.dim() == 1 and scale_b.is_contiguous()) else scale_b.contiguous().reshape(-1)
            else:
                sb = self._one_1d(N, A2.device)
            if bias is not None:
                b_t = bias if (bias.dim() == 1 and bias.dtype == torch.float32 and bias.is_contiguous()) else bias.contiguous().to(torch.float32).reshape(-1)
                b_scale = 1.0
            else:
                b_t = self._zero_1d(N, torch.float32, A2.device)
                b_scale = 0.0
            # Direct pre-bound ctypes launch: (A, B, ScaleA, ScaleB, Bias, bias_scale, C, *dims, gx, gy, gz, stream)
            rc = kern._fn(
                A2.data_ptr(), B2.data_ptr(), sa.data_ptr(), sb.data_ptr(), b_t.data_ptr(), b_scale, C2.data_ptr(),
                *dvals, gx, gy, gz, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"GeneralizedGEMM fp8 launch failed with CUDA error {rc}")
            return C2 if is_2d else C2.reshape(*orig_shape, N)

        # variant == "bf16_epilogue"
        act_code = _ACT_MODES.get(act.lower())
        if act_code is None:
            raise ValueError(f"Unsupported act={act!r}; choose from {sorted(_ACT_MODES)}")
        if out is None:
            C2 = torch.empty((M, N), dtype=torch.bfloat16, device=A2.device)
        else:
            C2 = out if (is_2d and out.is_contiguous()) else out.reshape(M, N)
        if bias is not None:
            b_t = bias if (bias.dim() == 1 and bias.dtype == torch.bfloat16 and bias.is_contiguous()) else bias.contiguous().to(torch.bfloat16).reshape(-1)
            b_scale = 1.0
        else:
            b_t = self._zero_1d(N, torch.bfloat16, A2.device)
            b_scale = 0.0
        if residual is not None:
            r_t = residual if (residual.dim() == 2 and residual.dtype == torch.bfloat16 and residual.is_contiguous()) else residual.contiguous().to(torch.bfloat16).reshape(M, N)
            eff_beta = 1.0 if beta is None else float(beta)
        else:
            r_t = self._zero_2d(M, N, torch.bfloat16, A2.device)
            eff_beta = 0.0
        rc = kern._fn(
            A2.data_ptr(), B2.data_ptr(), b_t.data_ptr(), r_t.data_ptr(),
            float(alpha), eff_beta, b_scale, int(act_code), C2.data_ptr(),
            *dvals, gx, gy, gz, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"GeneralizedGEMM bf16_epilogue launch failed with CUDA error {rc}")
        return C2 if is_2d else C2.reshape(*orig_shape, N)
