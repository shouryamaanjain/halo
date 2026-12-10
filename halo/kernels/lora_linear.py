"""A LoRA linear, ``x @ W.T + s * (dropout(x) @ A.T) @ B.T``, as one autograd function over GEMMs. The dropout is
torch's, which draws the mask PEFT's would from the same generator state; the backward applies that mask inside the
low-rank product, and each low-rank term accumulates in the epilogue of the full-width GEMM instead of in passes of its
own. The base weight takes no gradient. Given its known output, it and a frozen plain linear compute only what their
backward reads."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import launch


@triton.jit
def _g_chunk(g_ptr, rows, start, m, rank, RANK_CHUNK: tl.constexpr):
    """Columns ``[start, start + RANK_CHUNK)`` of ``rows`` of the ``[m, rank]`` g, zero past its edges."""
    chunk = start + tl.arange(0, RANK_CHUNK)
    in_tile = (rows < m)[:, None] & (chunk < rank)[None, :]
    return tl.load(g_ptr + rows[:, None].to(tl.int64) * rank + chunk[None, :], mask=in_tile, other=0.0)


@triton.jit
def _a_chunk(a_ptr, cols, start, k, rank, RANK_CHUNK: tl.constexpr):
    """Rows ``[start, start + RANK_CHUNK)`` of ``cols`` of the ``[rank, k]`` a, zero past its edges."""
    chunk = start + tl.arange(0, RANK_CHUNK)
    in_tile = (chunk < rank)[:, None] & (cols < k)[None, :]
    return tl.load(a_ptr + chunk[:, None] * k + cols[None, :], mask=in_tile, other=0.0)


@triton.jit
def _masked_store(out_ptr, mask_ptr, product, rows, cols, m, k, low_rank_scale, dropout_scale):
    """Store ``dropout'(low_rank_scale * product)`` over the tile ``rows`` x ``cols`` of the ``[m, k]`` output."""
    dtype = out_ptr.dtype.element_ty
    # The eager form rounds the low-rank product before the dropout's backward scales it.
    product = (product * low_rank_scale).to(dtype).to(tl.float32)
    in_tile = (rows < m)[:, None] & (cols < k)[None, :]
    offsets = rows[:, None].to(tl.int64) * k + cols[None, :]
    keep = tl.load(mask_ptr + offsets, mask=in_tile, other=0) != 0
    tl.store(out_ptr + offsets, tl.where(keep, product * dropout_scale, 0.0).to(dtype), mask=in_tile)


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
    ONE_CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COL_TILES: tl.constexpr,
):
    """``out = dropout'(low_rank_scale * g @ a)`` for ``g [m, rank]`` and ``a [rank, k]``: the gradient that reaches a
    dropout's input, zero where the forward's ``mask`` dropped and scaled by ``dropout_scale`` where it kept. The
    rank is a runtime argument. With ``ONE_CHUNK`` (rank at most ``RANK_CHUNK``) a program reads its rows of g once
    and pipelines ``COL_TILES`` column tiles; otherwise it sums the rank in chunks over one tile. fp32 adapters keep
    fp32 products; bf16 ignores ``input_precision``."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    if ONE_CHUNK:
        g = _g_chunk(g_ptr, rows, 0, m, rank, RANK_CHUNK)
        first = tl.program_id(1) * COL_TILES
        for tile in tl.range(first, tl.minimum(first + COL_TILES, tl.cdiv(k, BLOCK_N)), num_stages=3):
            cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            product = tl.dot(g, _a_chunk(a_ptr, cols, 0, k, rank, RANK_CHUNK), input_precision="ieee")
            _masked_store(out_ptr, mask_ptr, product, rows, cols, m, k, low_rank_scale, dropout_scale)
    else:
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        product = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start in range(0, rank, RANK_CHUNK):
            g_chunk = _g_chunk(g_ptr, rows, start, m, rank, RANK_CHUNK)
            product += tl.dot(g_chunk, _a_chunk(a_ptr, cols, start, k, rank, RANK_CHUNK), input_precision="ieee")
        _masked_store(out_ptr, mask_ptr, product, rows, cols, m, k, low_rank_scale, dropout_scale)


def _masked_low_rank(g: torch.Tensor, a: torch.Tensor, mask: torch.Tensor, p: float, scale: float) -> torch.Tensor:
    m, rank = g.shape
    k = a.shape[1]
    out = torch.empty(m, k, device=g.device, dtype=g.dtype)
    # Held across tiles, a wider chunk or an fp32 one spills registers.
    one_chunk = rank <= 64 and g.element_size() == 2
    col_tiles = 4 if one_chunk else 1
    launch(
        _masked_low_rank_kernel,
        (triton.cdiv(m, 64), triton.cdiv(triton.cdiv(k, 128), col_tiles)),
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
        ONE_CHUNK=one_chunk,
        BLOCK_M=64,
        BLOCK_N=128,
        COL_TILES=col_tiles,
        num_warps=8 if one_chunk else 4,
    )
    return out


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, scaling: float, dropout_p: float, known: torch.Tensor | None):
        shape = x.shape
        contiguous = x.is_contiguous()
        rows = x.view(-1, shape[-1]) if contiguous else x.reshape(-1, shape[-1]).contiguous()
        dropped, mask = rows, None
        if dropout_p > 0.0:
            # On the memory PEFT's dropout takes, so the call reads the generator as that one does: torch's kernel
            # draws by element count, address and layout, which a contiguous x and its view of rows share.
            dropped, mask = torch.native_dropout(rows if contiguous else x, dropout_p, True)
            if not contiguous:
                dropped, mask = dropped.reshape(rows.shape).contiguous(), mask.reshape(rows.shape).contiguous()
        down = torch.nn.functional.linear(dropped, lora_a)
        ctx.save_for_backward(dropped, mask, down)
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks.
        ctx.weights = (weight, lora_a, lora_b)
        ctx.scaling, ctx.dropout_p = scaling, dropout_p
        if known is not None:
            if known.shape != (*shape[:-1], weight.shape[0]) or known.dtype != x.dtype or known.device != x.device:
                raise ValueError(
                    f"lora_linear was given a known output {tuple(known.shape)} {known.dtype} on {known.device} for an "
                    f"input {tuple(shape)} {x.dtype} on {x.device} and {weight.shape[0]} output features: it must be "
                    "this call's own output."
                )
            return known
        out = torch.nn.functional.linear(down, lora_b)
        out.addmm_(rows, weight.t(), beta=scaling)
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
        # beta=0 takes only the shape and dtype of the first argument.
        if ctx.needs_input_grad[2]:
            da = torch.addmm(lora_a, through_b.t(), dropped, beta=0, alpha=scaling)
        if ctx.needs_input_grad[3]:
            db = torch.addmm(lora_b, grad.t(), down, beta=0, alpha=scaling)
        return dx, None, da, db, None, None, None


def lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    known: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ weight.T + scaling * (dropout(x) @ lora_a.T) @ lora_b.T`` for a frozen ``weight`` and an inverted dropout
    of rate ``dropout_p`` (0 for none), in ``x``'s dtype, which all three weights share. ``known`` is that result from
    an earlier call on the same input at the same generator state, as a checkpoint's recompute makes: the call then
    computes only what its backward reads and returns ``known``."""
    return _LoraLinear.apply(x, weight, lora_a, lora_b, scaling, dropout_p, known)


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, known: torch.Tensor | None):
        shape = (*x.shape[:-1], weight.shape[0])
        if known is None:
            out = torch.mm(x.reshape(-1, x.shape[-1]), weight.t()).view(shape)
        elif known.shape != shape or known.dtype != x.dtype or known.device != x.device:
            raise ValueError(
                f"frozen_linear was given a known output {tuple(known.shape)} {known.dtype} on {known.device} for an "
                f"input {tuple(x.shape)} {x.dtype} on {x.device} and {weight.shape[0]} output features: it must be "
                "this call's own output."
            )
        else:
            out = known
        # Held as it is, past the saved-tensor hooks: a call given its output saves what the call that made it saved.
        ctx.weight = weight
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        weight = ctx.weight
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(grad_out.reshape(-1, grad_out.shape[-1]), weight).view(*grad_out.shape[:-1], weight.shape[1])
        return dx, None, None


def frozen_linear(x: torch.Tensor, weight: torch.Tensor, known: torch.Tensor | None = None) -> torch.Tensor:
    """``x @ weight.T`` for a frozen bias-free ``weight`` in ``x``'s dtype, the product ``F.linear`` runs. ``known`` is
    that result from an earlier call on the same input, as a checkpoint's recompute makes: the call then returns it,
    computing nothing, and saves for its backward what the call that made it saved."""
    return _FrozenLinear.apply(x, weight, known)


def warm_lora_linear_kernels(device: torch.device, dtype: torch.dtype, in_features: int, rank: int) -> None:
    """Compile the dropout's backward for inputs ``in_features`` wide under an adapter of ``rank``. Rank-local, and
    draws nothing from a generator."""
    options = {"device": device, "dtype": dtype}
    mask = torch.zeros(16, in_features, device=device, dtype=torch.bool)
    _masked_low_rank(torch.zeros(16, rank, **options), torch.zeros(rank, in_features, **options), mask, 0.5, 2.0)
