"""`cubeans.compile(model)` and `torch.compile(model, backend=cubeans.backend)` FX+Inductor backend.

`cubeans.backend` composes CuBeans' verified Bean CUDA kernels WITH PyTorch Inductor:
  1. Rewrites recognized norm, attention (including unwrapping `repeat_interleave` GQA into
     native GQA FlashAttention!), and cross-entropy subgraphs to `torch.ops.cubeans.*`.
  2. Hands the rewritten FX graph to `torch._inductor.compile_fx` so Inductor fuses all
     surrounding glue ops (RoPE, residual adds, reshapes, GEMM layouts) while keeping
     CuBeans' verified zero-spill kernels intact in both forward and backward passes.
"""

from __future__ import annotations

import operator
import warnings
from collections.abc import Callable
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans import ops
from cubeans.integrations.huggingface import apply_to_model
from cubeans.ops.torch_ops import set_runtime_config


def _tensor_meta(node: Any) -> Any:
    """Read Dynamo, export, or FX ShapeProp metadata without evaluating user code."""
    if isinstance(node, torch.fx.Node):
        for key in ("example_value", "val", "tensor_meta"):
            meta = node.meta.get(key)
            if hasattr(meta, "shape") and isinstance(getattr(meta, "dtype", None), torch.dtype):
                return meta
    return None


def _static_shape(node: Any) -> tuple[int, ...] | None:
    meta = _tensor_meta(node)
    if meta is None or not all(isinstance(d, int) for d in meta.shape):
        return None
    return tuple(meta.shape)


def _plain_tensor_add(node: Any) -> bool:
    """Fused epilogues require two dense operands with no scaling or broadcasting."""
    if not (isinstance(node, torch.fx.Node) and node.op == "call_function"
            and node.target in (operator.add, torch.add) and len(node.args) == 2):
        return False
    if node.kwargs.get("alpha", 1) != 1 or node.kwargs.get("out") is not None:
        return False
    a, b = node.args
    shape = _static_shape(a)
    return bool(shape and shape == _static_shape(b) and _tensor_meta(a).dtype == _tensor_meta(b).dtype)


def _supports_sdpa(node: torch.fx.Node) -> bool:
    if len(node.args) < 3:
        return False
    q, k, v = node.args[:3]
    qs, ks, vs = map(_static_shape, (q, k, v))
    if (qs is None or ks is None or len(qs) != 4 or len(ks) != 4 or ks != vs
            or qs[0] != ks[0] or qs[-1] != ks[-1] or min(qs + ks) <= 0):
        return False
    if qs[1] != ks[1] and not (node.kwargs.get("enable_gqa") is True and qs[1] % ks[1] == 0):
        return False
    dt = _tensor_meta(q).dtype
    out = _tensor_meta(node)
    return (dt in (torch.float16, torch.bfloat16, torch.float32)
            and dt == _tensor_meta(k).dtype == _tensor_meta(v).dtype
            and (out is None or out.dtype == dt))


def _supports_cross_entropy(node: torch.fx.Node) -> bool:
    # F.cross_entropy uses axis 1 for batched inputs, whereas the Bean kernel
    # always uses the last axis. Soft labels have different semantics too.
    x, t = map(_tensor_meta, node.args[:2])
    size_average = node.kwargs.get("size_average", node.args[3] if len(node.args) > 3 else None)
    reduce = node.kwargs.get("reduce", node.args[5] if len(node.args) > 5 else None)
    return (x is not None and t is not None and len(x.shape) == 2 and len(t.shape) == 1
            and t.dtype in (torch.int64, torch.uint8) and size_average is None and reduce is None
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and (_tensor_meta(node) is None or _tensor_meta(node).dtype == x.dtype))


def _unwrap_view_chain(node: Any, *, allow_float_cast: bool = False) -> tuple[Any, list[torch.fx.Node]]:
    """Unwrap chains of `.view(...)` / `.reshape(...)` / `.contiguous()` (and optionally `.float()` / `.to(f32)`)."""
    wrappers: list[torch.fx.Node] = []
    cur = node
    while isinstance(cur, torch.fx.Node):
        if cur.op == "call_method" and cur.target in ("view", "reshape", "contiguous"):
            if cur.target == "view" and len(cur.args) > 1 and isinstance(cur.args[1], torch.dtype):
                break
            wrappers.append(cur)
            cur = cur.args[0]
        elif allow_float_cast and cur.op == "call_method" and cur.target == "float" and len(cur.args) == 1:
            wrappers.append(cur)
            cur = cur.args[0]
        elif allow_float_cast and cur.op == "call_method" and cur.target == "to":
            dt_arg = cur.kwargs.get("dtype", cur.args[1] if len(cur.args) >= 2 else None)
            if dt_arg is torch.float32 and len(cur.args) <= 2 and not (cur.kwargs.keys() - {"dtype"}):
                wrappers.append(cur)
                cur = cur.args[0]
            else:
                break
        elif cur.op == "call_function" and cur.target in (torch.reshape,):
            wrappers.append(cur)
            cur = cur.args[0]
        else:
            break
    return cur, wrappers


def _match_unbiased_linear(gm: torch.fx.GraphModule, node: Any) -> tuple[Any, Any] | None:
    """If `node` is an unbiased linear (`F.linear(h, W)` or unbiased `nn.Linear` module), return `(h, W)`."""
    if not isinstance(node, torch.fx.Node):
        return None
    if node.op == "call_function" and node.target is F.linear:
        bias = node.kwargs.get("bias", node.args[2] if len(node.args) > 2 else None)
        if bias is None and len(node.args) >= 2:
            return node.args[0], node.args[1]
    if node.op == "call_module" and isinstance(node.target, str):
        sub = gm.get_submodule(node.target)
        if (type(sub) is nn.Linear and sub.bias is None and len(node.args) >= 1
                and not sub._forward_hooks and not sub._forward_pre_hooks and not sub._backward_hooks):
            return node.args[0], (node.target, "weight")
    return None


def _head_repeat(node: torch.fx.Node) -> int | None:
    """Only a constant uniform repeat on the head axis is equivalent to GQA."""
    if ((node.op == "call_method" and node.target == "repeat_interleave") or
            (node.op == "call_function" and node.target is torch.repeat_interleave)):
        dim = node.kwargs.get("dim", node.args[2] if len(node.args) > 2 else None)
        repeats = node.kwargs.get("repeats", node.args[1] if len(node.args) > 1 else None)
        if (node.args and dim == 1 and isinstance(repeats, int) and repeats > 0
                and node.kwargs.get("output_size") is None):
            return repeats
    return None


def _rewrite_fx_graph(
    gm: torch.fx.GraphModule,
    *,
    fuse_flce: Any = False,
    flce_chunk_size: int = 1024,
) -> torch.fx.GraphModule:
    """Lower recognized PyTorch functional ops in an FX GraphModule to `cubeans.ops.*`."""
    graph = gm.graph
    changed = False
    dead_candidates: list[torch.fx.Node] = []

    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        tgt = node.target

        # 1. F.scaled_dot_product_attention -> cubeans.ops.flash_attention (native GQA, zero repeat_interleave!)
        if tgt is F.scaled_dot_product_attention:
            attn_mask = node.kwargs.get("attn_mask", node.args[3] if len(node.args) > 3 else None)
            dropout_p = node.kwargs.get("dropout_p", node.args[4] if len(node.args) > 4 else 0.0)
            is_causal = node.kwargs.get("is_causal", node.args[5] if len(node.args) > 5 else False)
            scale = node.kwargs.get("scale", node.args[6] if len(node.args) > 6 else None)
            if (attn_mask is None and dropout_p == 0.0 and isinstance(is_causal, bool)
                    and (scale is None or (isinstance(scale, (int, float)) and scale > 0.0))
                    and _supports_sdpa(node)):
                k_src, v_src = node.args[1:3]
                repeats = _head_repeat(k_src)
                if repeats is not None and repeats == _head_repeat(v_src):
                    dead_candidates.extend([k_src, v_src])
                    k_src, v_src = k_src.args[0], v_src.args[0]
                with graph.inserting_before(node):
                    new_node = graph.call_function(
                        ops.flash_attention,
                        args=(node.args[0], k_src, v_src),
                        kwargs={"causal": is_causal, "scale": scale},
                    )
                node.replace_all_uses_with(new_node)
                graph.erase_node(node)
                changed = True

        # 2. F.rms_norm -> cubeans.ops.rmsnorm (PyTorch 2.4+)
        elif tgt in (getattr(F, "rms_norm", None), getattr(torch, "rms_norm", None)) and len(node.args) >= 2:
            norm_shape = node.args[1]
            weight = node.kwargs.get("weight", node.args[2] if len(node.args) > 2 else None)
            eps = node.kwargs.get("eps", node.args[3] if len(node.args) > 3 else None)
            # eps=None is dtype-dependent in PyTorch. Leave that decision to
            # PyTorch, along with multi-axis normalization and type promotion.
            x_meta, w_meta = map(_tensor_meta, (node.args[0], weight))
            if (isinstance(eps, (float, int)) and isinstance(norm_shape, (tuple, list))
                    and len(norm_shape) == 1 and x_meta is not None and w_meta is not None
                    and x_meta.dtype == w_meta.dtype and x_meta.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and (_tensor_meta(node) is None or _tensor_meta(node).dtype == x_meta.dtype)):
                with graph.inserting_before(node):
                    new_node = graph.call_function(
                        ops.rmsnorm,
                        args=(node.args[0], weight),
                        kwargs={"eps": float(eps)},
                    )
                node.replace_all_uses_with(new_node)
                graph.erase_node(node)
                changed = True

        # 3. F.layer_norm -> cubeans.ops.layernorm (1D normalized_shape)
        elif tgt is F.layer_norm and len(node.args) >= 2:
            norm_shape = node.args[1]
            weight = node.kwargs.get("weight", node.args[2] if len(node.args) > 2 else None)
            bias = node.kwargs.get("bias", node.args[3] if len(node.args) > 3 else None)
            eps = node.kwargs.get("eps", node.args[4] if len(node.args) > 4 else 1e-5)
            x_meta, w_meta, b_meta = map(_tensor_meta, (node.args[0], weight, bias))
            if (isinstance(eps, (int, float)) and isinstance(norm_shape, (tuple, list))
                    and len(norm_shape) == 1 and x_meta is not None and w_meta is not None
                    and x_meta.dtype == w_meta.dtype and x_meta.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and (bias is None or (b_meta is not None and b_meta.dtype == x_meta.dtype))
                    and (_tensor_meta(node) is None or _tensor_meta(node).dtype == x_meta.dtype)):
                with graph.inserting_before(node):
                    new_node = graph.call_function(
                        ops.layernorm,
                        args=(node.args[0], weight, bias),
                        kwargs={"eps": eps},
                    )
                node.replace_all_uses_with(new_node)
                graph.erase_node(node)
                changed = True

        # 4. F.cross_entropy -> fused_linear_cross_entropy (when `fuse_flce=True` & fed by lm_head) or cross_entropy
        elif tgt is F.cross_entropy and len(node.args) >= 2:
            weight = node.kwargs.get("weight", node.args[2] if len(node.args) > 2 else None)
            if weight is None and _supports_cross_entropy(node):
                ignore_index = node.kwargs.get("ignore_index", node.args[4] if len(node.args) > 4 else -100)
                reduction = node.kwargs.get("reduction", node.args[6] if len(node.args) > 6 else "mean")
                label_smoothing = node.kwargs.get("label_smoothing", node.args[7] if len(node.args) > 7 else 0.0)
                if (not isinstance(ignore_index, int) or reduction not in ("sum", "none", "mean")
                        or not isinstance(label_smoothing, (int, float)) or not 0 <= label_smoothing <= 1):
                    continue

                fused_done = False
                if fuse_flce and label_smoothing == 0.0:
                    lin_node, view_chain = _unwrap_view_chain(node.args[0], allow_float_cast=True)
                    lin_match = _match_unbiased_linear(gm, lin_node)
                    # Only fuse if logits tensor has no external users outside this cross_entropy chain
                    chain_single_use = all(len(w.users) == 1 for w in view_chain) and (
                        isinstance(lin_node, torch.fx.Node) and len(lin_node.users) == 1
                    )
                    linear = _tensor_meta(lin_node)
                    logits = _tensor_meta(node.args[0])
                    hidden = _tensor_meta(lin_match[0]) if lin_match is not None else None
                    if (lin_match is not None and chain_single_use and linear is not None and hidden is not None
                            and linear.dtype in (torch.float16, torch.bfloat16, torch.float32)
                            and isinstance(linear.shape[-1], int) and isinstance(logits.shape[-1], int)
                            and linear.shape[-1] == logits.shape[-1]):
                        h_src, w_src = lin_match
                        if fuse_flce != "auto" or linear.shape[-1] >= 8192:
                            with graph.inserting_before(node):
                                # mm(out=...) does not participate in autocast. Match the
                                # projection dtype before applying a possible logits.float().
                                if hidden.dtype != linear.dtype:
                                    h_src = graph.call_method("to", args=(h_src, linear.dtype))
                                if isinstance(w_src, tuple):
                                    w_node = graph.get_attr(f"{w_src[0]}.{w_src[1]}")
                                else:
                                    w_node = w_src
                                new_node = graph.call_function(
                                    ops.fused_linear_cross_entropy,
                                    args=(h_src, w_node, node.args[1]),
                                    kwargs={
                                        "ignore_index": ignore_index,
                                        "reduction": reduction,
                                        "chunk_size": int(flce_chunk_size),
                                        "fp32_loss": logits.dtype == torch.float32,
                                    },
                                )
                            node.replace_all_uses_with(new_node)
                            graph.erase_node(node)
                            dead_candidates.extend(view_chain)
                            dead_candidates.append(lin_node)
                            changed = True
                            fused_done = True

                if not fused_done:
                    with graph.inserting_before(node):
                        new_node = graph.call_function(
                            ops.cross_entropy,
                            args=(node.args[0], node.args[1]),
                            kwargs={
                                "ignore_index": ignore_index,
                                "reduction": reduction,
                                "label_smoothing": label_smoothing,
                            },
                        )
                    node.replace_all_uses_with(new_node)
                    graph.erase_node(node)
                    changed = True

    # 4b. Fuse `x + F.linear(h, W)` (unbiased, single-use linear) -> `cubeans.ops.linear_residual`
    #     Only when:
    #       1. The `add` does NOT directly feed an `rmsnorm` (otherwise Pass 5 `residual_rmsnorm`
    #          fusion is strictly better end-to-end because it eliminates the extra norm read/write
    #          and backward residual-add launch!).
    #       2. Static FX shapes are in the verified winning regime (`M >= 4096, K >= 2048, N >= 1024`).
    rmsnorm_targets = (ops.rmsnorm, torch.ops.cubeans.rmsnorm_fwd, torch.ops.cubeans.rmsnorm_fwd.default)

    for node in list(graph.nodes):
        if _plain_tensor_add(node):
            # Preserve Pass 5 `residual_rmsnorm` fusion whenever this residual sum feeds RMSNorm!
            if any(u.op == "call_function" and u.target in rmsnorm_targets and len(u.args) >= 1 and u.args[0] is node for u in node.users):
                continue
            a0, a1 = node.args[0], node.args[1]
            m1 = _match_unbiased_linear(gm, a1)
            m0 = _match_unbiased_linear(gm, a0) if m1 is None else None
            if m1 is not None and len(a1.users) == 1:
                lin_node, res_node, (h_src, w_src) = a1, a0, m1
            elif m0 is not None and len(a0.users) == 1:
                lin_node, res_node, (h_src, w_src) = a0, a1, m0
            else:
                continue
            h_shape = _static_shape(h_src)
            if isinstance(w_src, tuple):
                sub_mod = gm.get_submodule(w_src[0])
                w_shape = tuple(int(s) for s in sub_mod.weight.shape)
            else:
                w_shape = _static_shape(w_src)
            if h_shape is None or w_shape is None or len(h_shape) < 2 or len(w_shape) != 2:
                continue
            if _tensor_meta(h_src).dtype != _tensor_meta(lin_node).dtype:
                continue
            K = h_shape[-1]
            M = 1
            for d in h_shape[:-1]:
                M *= d
            N = w_shape[0]
            if not (M >= 4096 and K >= 2048 and N >= 1024 and (K % 32 == 0) and (N % 32 == 0)):
                continue
            with graph.inserting_before(node):
                w_node = graph.get_attr(f"{w_src[0]}.{w_src[1]}") if isinstance(w_src, tuple) else w_src
                new_node = graph.call_function(
                    ops.linear_residual,
                    args=(h_src, w_node, res_node),
                )
            node.replace_all_uses_with(new_node)
            graph.erase_node(node)
            dead_candidates.append(lin_node)
            changed = True

    # 5. Fuse `h = x + res` followed by `cubeans.rmsnorm_fwd(h, w, eps, offset)` -> `cubeans.ops.residual_rmsnorm`
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in rmsnorm_targets and len(node.args) >= 2:
            inp = node.args[0]
            # The fused residual is produced at the norm. Replacing an earlier
            # use of the sum would make the FX graph non-topological.
            if _plain_tensor_add(inp) and not any(u < node for u in inp.users):
                eps = float(node.kwargs.get("eps", node.args[2] if len(node.args) > 2 else 1e-6))
                w_off = float(node.kwargs.get("weight_offset", node.args[3] if len(node.args) > 3 else 0.0))
                with graph.inserting_before(node):
                    fused = graph.call_function(
                        ops.residual_rmsnorm,
                        args=(inp.args[0], inp.args[1], node.args[1]),
                        kwargs={"eps": eps, "weight_offset": w_off},
                    )
                    y_node = graph.call_function(operator.getitem, args=(fused, 0))
                    h_node = graph.call_function(operator.getitem, args=(fused, 1))
                # If target was `cubeans.rmsnorm_fwd` (2-tuple `(y, rstd)`), redirect getitem(node, 0) -> y_node
                if node.target is ops.rmsnorm:
                    node.replace_all_uses_with(y_node)
                    erased_ok = True
                else:
                    users = list(node.users)
                    if all(u.op == "call_function" and u.target is operator.getitem and u.args[1] == 0 for u in users):
                        for u in users:
                            u.replace_all_uses_with(y_node)
                            graph.erase_node(u)
                        erased_ok = True
                    else:
                        erased_ok = False
                if erased_ok:
                    for u in list(inp.users):
                        if u is not fused:
                            u.replace_input_with(inp, h_node)
                    graph.erase_node(node)
                    if len(inp.users) == 0:
                        graph.erase_node(inp)
                    changed = True
                else:
                    graph.erase_node(h_node)
                    graph.erase_node(y_node)
                    graph.erase_node(fused)

    for dc in dead_candidates:
        if dc in graph.nodes and len(dc.users) == 0:
            graph.erase_node(dc)

    if changed:
        graph.lint()
        gm.recompile()
    return gm


def backend_eager(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
    """Zero-Inductor-warmup FX backend: rewrites ops to `torch.ops.cubeans.*` and runs eager."""
    rewritten = _rewrite_fx_graph(gm)
    return rewritten.forward


def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
    """Double-compiling `torch.compile` backend (`torch.compile(model, backend=cubeans.backend)`).

    1. Rewrites recognized norm, attention (native GQA), and cross-entropy subgraphs to
       `torch.ops.cubeans.*` (verified 0-spill Bean CUDA kernels).
    2. Compiles the rewritten graph with PyTorch Inductor (`compile_fx`) so all surrounding
       glue ops (RoPE, residual adds, reshapes, linear layouts) are fused automatically.
    """
    rewritten = _rewrite_fx_graph(gm)
    try:
        from torch._inductor.compile_fx import compile_fx
        return compile_fx(rewritten, example_inputs)
    except Exception:
        return rewritten.forward


def backend_min_memory_eager(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
    """Memory-optimal eager FX backend: fuses `lm_head + cross_entropy -> Chunked FLCE` (zero logits!)."""
    rewritten = _rewrite_fx_graph(gm, fuse_flce=True, flce_chunk_size=512)
    return rewritten.forward


def backend_min_memory(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
    """Memory-optimal CuBeans + Inductor backend: auto-fuses `lm_head + CE -> Chunked FLCE` (zero `[BT, V]` logits)."""
    rewritten = _rewrite_fx_graph(gm, fuse_flce=True, flce_chunk_size=512)
    try:
        from torch._inductor.compile_fx import compile_fx
        return compile_fx(rewritten, example_inputs)
    except Exception:
        return rewritten.forward


def compile(
    model: nn.Module,
    *,
    mode: str = "default",
    dtype: str = "auto",
    precision: str = "auto",
    sparsity: str = "none",
    allow_lossy: bool = False,
    max_error: float = 0.05,
    max_vram_mb: Optional[float] = None,
    verify_strict: bool = False,
    fallback: str = "torch_compile",
    use_torch_compile: bool = True,
    inductor: bool = True,
    cuda_graph: bool = False,
    cuda_graph_clone_outputs: bool = False,
    example_inputs: Optional[Any] = None,
    patch_modules: bool = True,
    lossy_target: Optional[Any] = None,
    lossy_constraints: Optional[Any] = None,
    lossy_optimizer: Optional[Any] = None,
    lossy_budget: int = 16,
    lossy_time_budget: Optional[Any] = None,
    lossy_trainable: bool = True,
    lossy_gemm_cbean: Optional[Any] = None,
) -> nn.Module:
    """Accelerate a PyTorch / HuggingFace model with CuBeans kernels (optionally double-compiled with Inductor).

    Args:
        model: Any `torch.nn.Module` (Llama, Qwen, Mistral, Gemma, DeepSeek, or custom Transformer).
        mode: `"default"` (use packaged/cached schedules), `"autotune"` (quick host sweep if `example_inputs`
              provided), `"max-autotune"` (autotune + CuBeans+Inductor double-compilation), `"min-memory"`
              (auto-fuses `lm_head + cross_entropy -> Chunked FLCE` + selects min-memory Pareto schedules), or
              `"cuda-graph"` (stacks CuBeans + Inductor + low-overhead raw `CUDAGraphModule` replay, beating
              both `torch.compile()` and `torch.compile(mode="reduce-overhead")`).
        dtype: `"auto"` | `"bf16"` | `"fp16"` | `"fp32"`.
        precision: `"auto"` (native BF16/FP16), `"fp8"` (uniform FP8 on block linears), or `"pareto"`
                   (runs `SurrogateMAPElites` automated mixed-precision Pareto search when `example_inputs` given).
        sparsity: `"none"` | `"auto"` | `"pareto"` | `"aggressive"` (`"aggressive"` implies `allow_lossy=True`,
                  enabling `mxfp4`, SVD `lowrank_50/25`, `AdaptiveMLP` neuron pruning/`skip`, `sink4_win64/32`,
                  and dynamic `nsa_top4` attention in the Pareto search).
        allow_lossy: Opt-in flag (default `False` — strictly OFF by default!) enabling aggressive lossy
                     precision/sparsity modes during Pareto policy search.
        max_error: Maximum allowed accuracy error (KL-divergence for logits, rel-L2 otherwise) for `"pareto"` search.
        max_vram_mb: Optional VRAM budget (MB); when set with `example_inputs`, runs `evolve_memory_policy` for
                     selective per-layer activation recomputation.
        verify_strict: Require Lean 4 `strict_v1` certificates before caching JIT kernels.
        fallback: `"torch_compile"` (default — stacks CuBeans kernels with PyTorch Inductor fallback),
                  `"pytorch"` (eager 4-tier fallback), or `"raise"` (strict error on unsupported ops).
        use_torch_compile: Wrap with `torch.compile(..., backend=cubeans.backend)` (default `True`, composing
                           CuBeans kernels + Inductor glue/fallback fusion).
        inductor: When `use_torch_compile=True`, hand remaining glue ops to Inductor (`True`, default)
                  or run instant eager FX (`False`, zero Inductor warmup).
        cuda_graph: Wrap the compiled model in `CUDAGraphModule` for ~4 µs raw CUDA Graph replay
                    (automatically enabled when `mode="cuda-graph"`).
        cuda_graph_clone_outputs: Clone static CUDA Graph outputs on replay (`False` = fastest).
        example_inputs: Optional sample inputs for `mode="autotune"` / `"max-autotune"` / `"min-memory"` /
                        `"cuda-graph"` pre-capture or Pareto policy search.
        patch_modules: Replace compatible RMSNorm/LayerNorm/MLP (and FP8 Linear) modules in-place via `apply_to_model`.
    """
    if mode not in ("default", "autotune", "max-autotune", "min-memory", "cuda-graph", "lossy"):
        raise ValueError(
            f"Unsupported mode {mode!r}; expected 'default' | 'autotune' | 'max-autotune' | 'min-memory' | 'cuda-graph' | 'lossy'"
        )

    if mode == "lossy":
        from cubeans.evolve.api import AccuracySpec, compile_lossy_model
        if dtype in ("bf16", "bfloat16", "auto"):
            model = model.to(dtype=torch.bfloat16)
        elif dtype in ("fp16", "f16", "float16"):
            model = model.to(dtype=torch.float16)
        spec = lossy_target if lossy_target is not None else AccuracySpec(max_rmse=max_error if max_error > 0.05 else 0.50)
        model = compile_lossy_model(
            model,
            example_inputs=example_inputs,
            target=spec,
            constraints=lossy_constraints,
            optimizer=lossy_optimizer,
            budget=lossy_budget,
            time_budget=lossy_time_budget,
            trainable=lossy_trainable,
            gemm_cbean=lossy_gemm_cbean,
        )
        if use_torch_compile:
            return torch.compile(model, backend=(backend if inductor else backend_eager))
        return model

    use_cg = bool(cuda_graph or mode == "cuda-graph")

    mem_mode = "min-memory" if mode == "min-memory" else "default"
    set_runtime_config(verify_strict=verify_strict, fallback=fallback, memory_mode=mem_mode)

    prec_l = precision.lower()
    spar_l = sparsity.lower()
    eff_lossy = bool(allow_lossy or spar_l == "aggressive")
    use_fp8_uniform = prec_l == "fp8" and spar_l == "none"
    if dtype in ("bf16", "bfloat16") or (prec_l in ("fp8", "pareto") and dtype == "auto"):
        model = model.to(dtype=torch.bfloat16)
    elif dtype in ("fp16", "f16", "float16"):
        model = model.to(dtype=torch.float16)
    elif dtype in ("fp32", "f32", "float32"):
        model = model.to(dtype=torch.float32)

    if patch_modules:
        apply_to_model(model, inplace=True, fp8=use_fp8_uniform)

    if (prec_l == "pareto" or spar_l in ("auto", "pareto", "aggressive")) and example_inputs is not None:
        from cubeans.evolve.policy import evolve_model_policy, evolve_precision, evolve_sparsity
        if prec_l in ("pareto", "fp8") and spar_l in ("auto", "pareto", "aggressive"):
            evolve_model_policy(
                model, example_inputs, allow_lossy=eff_lossy, max_error=max_error, max_candidates=16, apply_best=True
            )
        elif prec_l == "pareto":
            evolve_precision(
                model, example_inputs, allow_lossy=eff_lossy, max_error=max_error, max_candidates=16, apply_best=True
            )
        else:
            evolve_sparsity(
                model, example_inputs, allow_lossy=eff_lossy, max_error=max_error, max_candidates=16, apply_best=True
            )

    if max_vram_mb is not None and example_inputs is not None:
        from cubeans.evolve.memory import evolve_memory_policy
        evolve_memory_policy(
            model, example_inputs, max_vram_mb=max_vram_mb, max_candidates=12, apply_best=True
        )

    if mode in ("autotune", "max-autotune", "min-memory") and example_inputs is not None:
        from cubeans.evolve.engine import autotune
        obj = "min-memory" if mode == "min-memory" else "speed"
        ex_t = example_inputs if isinstance(example_inputs, tuple) else (example_inputs,)
        autotune(
            model,
            example_inputs=ex_t,
            max_candidates=16 if mode == "max-autotune" else 6,
            cache=True,
            objective=obj,
        )

    compiled_model: nn.Module = model
    if use_torch_compile or mode in ("max-autotune", "min-memory"):
        if mode == "min-memory":
            chosen_backend = backend_min_memory if inductor else backend_min_memory_eager
        else:
            chosen_backend = backend if inductor else backend_eager
        try:
            compiled_model = torch.compile(model, backend=chosen_backend, dynamic=False if use_cg else None)
        except Exception as exc:
            if fallback == "raise":
                raise
            warnings.warn(f"[cubeans.compile] torch.compile fallback to module-patched eager: {exc}", RuntimeWarning)
            compiled_model = model

    if use_cg:
        from cubeans.runtime.cuda_graph import capture_cuda_graph
        return capture_cuda_graph(
            compiled_model,
            example_inputs=example_inputs,
            clone_outputs=cuda_graph_clone_outputs,
        )

    return compiled_model
