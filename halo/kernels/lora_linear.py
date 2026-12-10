"""A LoRA linear, ``x @ W.T + s * (dropout(x) @ A.T) @ B.T``, as one autograd function over GEMMs: a Triton dropout draws
its mask from a seed and keeps it as one bit an element, the backward applies it inside the low-rank product, and each
low-rank term accumulates in the epilogue of the full-width GEMM instead of in passes of its own. The base weight takes
no gradient."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The dropout keeps its mask as bits, 32 columns to a word along a row, so an input's width is a multiple of it.
LORA_INPUT_WIDTH_MULTIPLE = 32
# Philox counters are 32-bit, one per 4 elements.
_MAX_ELEMENTS = 2**34
_DROPOUT_ROWS = 4
_DROPOUT_WORDS = 16


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _dropout_lane(x_ptr, out_ptr, first, mask, random, lane: tl.constexpr, p, scale):
    """Drop columns ``lane * 8`` to ``lane * 8 + 7`` of each word on ``random``; returns the words' bits they keep."""
    offsets = first + lane * 8
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    keep = (random >> 8).to(tl.float32) * (1.0 / 16777216.0) >= p
    tl.store(out_ptr + offsets, tl.where(keep, x * scale, 0.0).to(out_ptr.dtype.element_ty), mask=mask)
    shift = (lane * 8 + tl.arange(0, 8)).to(tl.uint32)
    return tl.reduce(keep.to(tl.uint32) << shift[None, None, :], 2, _or)


@triton.jit(do_not_specialize=["n_rows", "seed", "p", "scale"])
def _dropout_kernel(x_ptr, out_ptr, bits_ptr, n_rows, width, seed, p, scale, ROWS: tl.constexpr, WORDS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    words = tl.program_id(1) * WORDS + tl.arange(0, WORDS)
    row_words = width // 32
    in_tile = (rows < n_rows)[:, None] & (words < row_words)[None, :]
    word_index = rows[:, None].to(tl.int64) * row_words + words[None, :]
    group = tl.arange(0, 8)[None, None, :]
    first = word_index[:, :, None] * 32 + group
    # One Philox call per word and column group draws the randoms of its four 8-column lanes.
    r0, r1, r2, r3 = tl.randint4x(seed, (word_index[:, :, None] * 8 + group).to(tl.uint32))
    mask = in_tile[:, :, None]
    bits = _dropout_lane(x_ptr, out_ptr, first, mask, r0, 0, p, scale)
    bits |= _dropout_lane(x_ptr, out_ptr, first, mask, r1, 1, p, scale)
    bits |= _dropout_lane(x_ptr, out_ptr, first, mask, r2, 2, p, scale)
    bits |= _dropout_lane(x_ptr, out_ptr, first, mask, r3, 3, p, scale)
    tl.store(bits_ptr + word_index, bits, mask=in_tile)


@triton.jit(do_not_specialize=["m", "rank", "low_rank_scale", "dropout_scale"])
def _masked_low_rank_kernel(
    g_ptr,
    a_ptr,
    bits_ptr,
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
    dropout's input, zero where the forward's ``bits`` dropped and scaled by ``dropout_scale`` where they kept. The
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
    words = tl.load(bits_ptr + rows[:, None].to(tl.int64) * (k // 32) + cols[None, :] // 32, mask=in_tile, other=0)
    keep = ((words >> (cols[None, :] % 32)) & 1) != 0
    out = tl.where(keep, product * dropout_scale, 0.0).to(dtype)
    tl.store(out_ptr + rows[:, None].to(tl.int64) * k + cols[None, :], out, mask=in_tile)


def _dropout(x: torch.Tensor, seed: int, p: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` [rows, width] with its dropped elements zeroed and its kept ones scaled, and its mask's bits."""
    n_rows, width = x.shape
    out = torch.empty_like(x)
    bits = torch.empty(n_rows, width // 32, device=x.device, dtype=torch.int32)
    grid = (triton.cdiv(n_rows, _DROPOUT_ROWS), triton.cdiv(width // 32, _DROPOUT_WORDS))
    _dropout_kernel[grid](
        x, out, bits, n_rows, width, seed, p, 1.0 / (1.0 - p), ROWS=_DROPOUT_ROWS, WORDS=_DROPOUT_WORDS
    )
    return out, bits


def _masked_low_rank(g: torch.Tensor, a: torch.Tensor, bits: torch.Tensor, p: float, scale: float) -> torch.Tensor:
    m, rank = g.shape
    k = a.shape[1]
    out = torch.empty(m, k, device=g.device, dtype=g.dtype)
    grid = (triton.cdiv(m, 64), triton.cdiv(k, 128))
    _masked_low_rank_kernel[grid](
        g, a, bits, out, m, k, rank, scale, 1.0 / (1.0 - p), RANK_CHUNK=64, BLOCK_M=64, BLOCK_N=128, num_warps=4
    )
    return out


def _draw_seed() -> int:
    """From the CPU generator, which a checkpoint's recompute restores, so the recompute draws the forward's masks."""
    return int(torch.randint(2**31 - 1, ()).item())


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, scaling: float, dropout_p: float):
        shape = x.shape
        rows = x.reshape(-1, shape[-1])
        if rows.stride(-1) != 1:
            rows = rows.contiguous()
        dropped, bits = _dropout(rows, _draw_seed(), dropout_p) if dropout_p > 0.0 else (rows, None)
        down = dropped @ lora_a.t()
        out = down @ lora_b.t()
        out.addmm_(rows, weight.t(), beta=scaling)
        ctx.save_for_backward(dropped, bits, down, weight, lora_a, lora_b)
        ctx.scaling, ctx.dropout_p = scaling, dropout_p
        return out.view(*shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        dropped, bits, down, weight, lora_a, lora_b = ctx.saved_tensors
        scaling, dropout_p = ctx.scaling, ctx.dropout_p
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        through_b = grad @ lora_b
        dx = da = db = None
        if ctx.needs_input_grad[0]:
            if dropout_p > 0.0:
                dx = _masked_low_rank(through_b, lora_a, bits, dropout_p, scaling)
            else:
                dx = (through_b * scaling) @ lora_a
            dx.addmm_(grad, weight)
            dx = dx.view(*grad_out.shape[:-1], weight.shape[1])
        if ctx.needs_input_grad[2]:
            da = (through_b.t() @ dropped).mul_(scaling)
        if ctx.needs_input_grad[3]:
            db = (grad.t() @ down).mul_(scaling)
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
    if x.shape[-1] % LORA_INPUT_WIDTH_MULTIPLE:
        raise ValueError(
            f"lora_linear packs its dropout mask {LORA_INPUT_WIDTH_MULTIPLE} columns to a word; an input "
            f"{x.shape[-1]} wide is not a multiple of that."
        )
    if x.numel() >= _MAX_ELEMENTS:
        raise ValueError(
            f"lora_linear counts its dropout's Philox draws in 32 bits; {x.numel()} elements exceed them."
        )
    return _LoraLinear.apply(x, weight, lora_a, lora_b, scaling, dropout_p)


def warm_lora_linear_kernels(device: torch.device, dtype: torch.dtype, in_features: int) -> None:
    """Compile the dropout and its backward for inputs ``in_features`` wide, at any adapter rank. Rank-local; the seed
    it draws leaves the CPU generator as it found it."""
    options = {"device": device, "dtype": dtype}
    x = torch.zeros(16, in_features, requires_grad=True, **options)
    lora_a = torch.zeros(16, in_features, requires_grad=True, **options)
    lora_b = torch.zeros(32, 16, requires_grad=True, **options)
    with torch.random.fork_rng(devices=[]):
        lora_linear(x, torch.zeros(32, in_features, **options), lora_a, lora_b, 2.0, 0.5).sum().backward()
