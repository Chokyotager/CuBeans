"""Runtime O(1) shape-routing GeneralizedGEMM dispatcher for any `(M, N, K)` shape."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from gemm.evolver import GEMM_VARIANTS, default_portfolio_path, load_portfolio
from gemm.regimes import classify_shape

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
        for rname, entry in self.portfolio.get("regimes", {}).items():
            if entry.get("passed") and entry.get("schedule_dict"):
                self._regime_schedules[rname] = dict(entry["schedule_dict"])

        self._compiled: Dict[str, Any] = {}
        self._zero_bufs: Dict[Tuple[str, int, torch.dtype, int], torch.Tensor] = {}

        if precompile:
            for rname in list(self._regime_schedules.keys()):
                self._get_kernel(rname)

    @classmethod
    def fp8(cls, portfolio_path: Optional[Path] = None, **kwargs: Any) -> "GeneralizedGEMM":
        return cls("fp8", portfolio_path=portfolio_path, **kwargs)

    @classmethod
    def bf16_epilogue(cls, portfolio_path: Optional[Path] = None, **kwargs: Any) -> "GeneralizedGEMM":
        return cls("bf16_epilogue", portfolio_path=portfolio_path, **kwargs)

    def route(self, M: int, N: int, K: int) -> str:
        """Return the active regime name for `(M, N, K)`."""
        r = classify_shape(M, N, K)
        if r in self._regime_schedules:
            return r
        # Fall back cleanly to any available evolved regime, or default spec schedule
        if "irregular" in self._regime_schedules:
            return "irregular"
        if self._regime_schedules:
            return next(iter(self._regime_schedules.keys()))
        return "default"

    def _get_kernel(self, regime: str) -> Any:
        kern = self._compiled.get(regime)
        if kern is not None:
            return kern
        from cubeans.ops.torch_ops import _try_get_kernel

        sched = self._regime_schedules.get(regime)
        kern = _try_get_kernel(
            self.vcfg["spec_id"],
            dtype=self.vcfg["dtype"],
            schedule_overrides=sched,
            fp_contract=self.fp_contract,
        )
        if kern is None:
            raise RuntimeError(f"Failed to compile Bean kernel {self.vcfg['spec_id']} for regime={regime!r}")
        self._compiled[regime] = kern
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
        orig_shape = A.shape[:-1]
        K = int(A.shape[-1])
        N = int(B.shape[0])
        if int(B.shape[1]) != K:
            raise ValueError(f"Inner dim mismatch: A.shape={tuple(A.shape)}, B.shape={tuple(B.shape)}")

        A2 = A.contiguous().reshape(-1, K)
        B2 = B.contiguous()
        M = int(A2.shape[0])
        regime = self.route(M, N, K)
        kern = self._get_kernel(regime)

        if self.variant == "fp8":
            if out is None:
                C2 = torch.empty((M, N), dtype=torch.bfloat16, device=A2.device)
            else:
                C2 = out.reshape(M, N)
            sa = scale_a.contiguous().reshape(-1) if scale_a is not None else torch.ones((M,), dtype=torch.float32, device=A2.device)
            sb = scale_b.contiguous().reshape(-1) if scale_b is not None else torch.ones((N,), dtype=torch.float32, device=A2.device)
            b_t = bias.contiguous().to(torch.float32).reshape(-1) if bias is not None else self._zero_1d(N, torch.float32, A2.device)
            b_scale = 1.0 if bias is not None else 0.0
            kern.launch(
                {"A": A2, "B": B2, "ScaleA": sa, "ScaleB": sb, "Bias": b_t, "bias_scale": b_scale, "C": C2},
                {"M": M, "N": N, "K": K},
            )
            return C2.reshape(*orig_shape, N)

        # variant == "bf16_epilogue"
        act_code = _ACT_MODES.get(act.lower())
        if act_code is None:
            raise ValueError(f"Unsupported act={act!r}; choose from {sorted(_ACT_MODES)}")
        if out is None:
            C2 = torch.empty((M, N), dtype=torch.bfloat16, device=A2.device)
        else:
            C2 = out.reshape(M, N)
        b_t = bias.contiguous().to(torch.bfloat16).reshape(-1) if bias is not None else self._zero_1d(N, torch.bfloat16, A2.device)
        b_scale = 1.0 if bias is not None else 0.0
        if residual is not None:
            r_t = residual.contiguous().to(torch.bfloat16).reshape(M, N)
            eff_beta = 1.0 if beta is None else float(beta)
        else:
            r_t = self._zero_2d(M, N, torch.bfloat16, A2.device)
            eff_beta = 0.0
        kern.launch(
            {
                "A": A2, "B": B2, "Bias": b_t, "Res": r_t,
                "alpha": float(alpha), "beta": eff_beta, "bias_scale": b_scale, "act_mode": int(act_code),
                "C": C2,
            },
            {"M": M, "N": N, "K": K},
        )
        return C2.reshape(*orig_shape, N)
