"""A LoRA linear, ``x @ W.T + s * (dropout(x) @ A.T) @ B.T``, as one autograd function over GEMMs. The dropout is
torch's, which draws the mask PEFT's would from the same generator state; the backward applies that mask inside the
low-rank product, and each low-rank term accumulates in the epilogue of the full-width GEMM instead of in passes of its
own. The base weight takes no gradient."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch


@triton.jit(do_not_specialize=["m", "rank", "low_rank_scale", "dropout_scale"])
def _masked_low_rank_kernel(
    g_ptr,
    a_ptr,
    mask_ptr,
    out_ptr,
    m,
    k,
    rank,
    low_rank_scale,
    dropout_scale,
    RANK_CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``out = dropout'(low_rank_scale * g @ a)`` for ``g [m, rank]`` and ``a [rank, k]``: the gradient that reaches a
    dropout's input, zero where the forward's ``mask`` dropped and scaled by ``dropout_scale`` where it kept. The
    rank is a runtime argument, so one compile serves every adapter."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_row, in_col = rows < m, cols < k
    product = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, rank, RANK_CHUNK):
        chunk = start + tl.arange(0, RANK_CHUNK)
        in_rank = chunk < rank
        g_offsets = rows[:, None].to(tl.int64) * rank + chunk[None, :]
        g = tl.load(g_ptr + g_offsets, mask=in_row[:, None] & in_rank[None, :], other=0.0)
        a = tl.load(a_ptr + chunk[:, None] * k + cols[None, :], mask=in_rank[:, None] & in_col[None, :], other=0.0)
        product += tl.dot(g, a, input_precision="ieee")  # fp32 adapters keep fp32 products; bf16 ignores it
    dtype = out_ptr.dtype.element_ty
    # The eager form rounds the low-rank product before the dropout's backward scales it.
    product = (product * low_rank_scale).to(dtype).to(tl.float32)
    in_tile = in_row[:, None] & in_col[None, :]
    offsets = rows[:, None].to(tl.int64) * k + cols[None, :]
    keep = tl.load(mask_ptr + offsets, mask=in_tile, other=0) != 0
    tl.store(out_ptr + offsets, tl.where(keep, product * dropout_scale, 0.0).to(dtype), mask=in_tile)


def _masked_low_rank(g: torch.Tensor, a: torch.Tensor, mask: torch.Tensor, p: float, scale: float) -> torch.Tensor:
    m, rank = g.shape
    k = a.shape[1]
    out = torch.empty(m, k, device=g.device, dtype=g.dtype)
    launch(
        _masked_low_rank_kernel,
        (triton.cdiv(m, 64), triton.cdiv(k, 128)),
        g,
        a,
        mask.view(torch.uint8),
        out,
        m,
        k,
        rank,
        scale,
        1.0 / (1.0 - p),
        RANK_CHUNK=64,
        BLOCK_M=64,
        BLOCK_N=128,
        num_warps=4,
    )
    return out


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, scaling: float, dropout_p: float):
        shape = x.shape
        rows = x.reshape(-1, shape[-1]).contiguous()
        dropped, mask = rows, None
        if dropout_p > 0.0:
            # On x as PEFT's dropout takes it, so the call reads the generator as that one does.
            dropped, mask = torch.native_dropout(x, dropout_p, True)
            dropped, mask = dropped.reshape(rows.shape).contiguous(), mask.reshape(rows.shape).contiguous()
        down = torch.mm(dropped, lora_a.t())
        out = torch.mm(down, lora_b.t())
        out.addmm_(rows, weight.t(), beta=scaling)
        ctx.save_for_backward(dropped, mask, down)
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks.
        ctx.weights = (weight, lora_a, lora_b)
        ctx.scaling, ctx.dropout_p = scaling, dropout_p
        return out.view(*shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dropped, mask, down = ctx.saved_tensors
        weight, lora_a, lora_b = ctx.weights
        scaling, dropout_p = ctx.scaling, ctx.dropout_p
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        through_b = torch.mm(grad, lora_b)
        dx = da = db = None
        if ctx.needs_input_grad[0]:
            if mask is not None:
                dx = _masked_low_rank(through_b, lora_a, mask, dropout_p, scaling)
            else:
                dx = torch.mm(through_b * scaling, lora_a)
            dx.addmm_(grad, weight)
            dx = dx.view(*grad_out.shape[:-1], weight.shape[1])
        # beta=0 never reads the uninitialized output.
        if ctx.needs_input_grad[2]:
            da = torch.empty_like(lora_a).addmm_(through_b.t(), dropped, beta=0, alpha=scaling)
        if ctx.needs_input_grad[3]:
            db = torch.empty_like(lora_b).addmm_(grad.t(), down, beta=0, alpha=scaling)
        return dx, None, da, db, None, None


def lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
) -> torch.Tensor:
    """``x @ weight.T + scaling * (dropout(x) @ lora_a.T) @ lora_b.T`` for a frozen ``weight`` and an inverted dropout
    of rate ``dropout_p`` (0 for none), in ``x``'s dtype, which all three weights share."""
    return _LoraLinear.apply(x, weight, lora_a, lora_b, scaling, dropout_p)


def warm_lora_linear_kernels(device: torch.device, dtype: torch.dtype, in_features: int) -> None:
    """Compile the dropout's backward for inputs ``in_features`` wide, at any adapter rank. Rank-local, and draws
    nothing from a generator."""
    options = {"device": device, "dtype": dtype}
    mask = torch.zeros(16, in_features, device=device, dtype=torch.bool)
    _masked_low_rank(torch.zeros(16, 16, **options), torch.zeros(16, in_features, **options), mask, 0.5, 2.0)
