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
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: str = "none",
        alpha: float = 1.0,
        beta: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute `A @ B^T` (with scales/epilogue per variant) for ANY shape `(..., K) x (N, K)`."""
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
