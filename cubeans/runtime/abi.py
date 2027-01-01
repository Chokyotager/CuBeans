"""Dtype overrides for the buffers passed to specialized Bean kernels."""


def _operator_dtype_map(spec_id: str, dtype: str) -> dict[str, str] | None:
    """Mixed-precision ABI shared by the PyTorch operators and autotuner."""
    if dtype not in ("bf16", "f16", "f32"):
        return None
    if spec_id in (
        "norm/rmsnorm_fwd_stats", "norm/rmsnorm_bwd_saved",
        "norm/residual_rmsnorm_fwd_stats", "norm/residual_rmsnorm_bwd",
    ):
        return {"Rstd": "f32"}
    if spec_id in ("loss/cross_entropy_fwd", "loss/cross_entropy_bwd"):
        return {"lse": "f32"}
    if spec_id == "loss/cross_entropy_fwd_bwd":
        return {"Z": dtype, "dloss": "f32", "loss": "f32", "dZ": dtype}
    return None
