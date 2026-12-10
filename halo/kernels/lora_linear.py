"""A LoRA linear, ``x @ W.T + s * (dropout(x) @ A.T) @ B.T``, as one autograd function over GEMMs. The dropout keeps
the mask torch's would draw from the same generator state, rebuilt from that state in the kernels that read it, so no
dropped input or mask is stored between the passes; each low-rank term accumulates in the epilogue of the full-width
GEMM instead of in passes of its own. The base weight takes no gradient. Given its known output, it and a frozen plain
linear compute only what their backward reads, and given its low-rank activation too, a LoRA linear computes nothing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.dropout_mask import (
    DropoutDraw,
    draw_dropout,
    dropout_keep_mask,
    dropout_row_origin,
    dropout_state,
    supports_dropout_draw,
)
from halo.kernels.triton_launch import launch

# Tiles of the fused dropout and A product. Its column tile and split count set the order its sums run in, so they
# are fixed: every call on a shape rounds alike, whichever passes run it.
_DOWN_BLOCK_M = 64
_DOWN_BLOCK_K = 64
_DOWN_SPLITS = 8
# Tiles of the fused backward; only its split count orders A's gradient sums.
_GRAD_BLOCK_M = 64
_GRAD_BLOCK_N = 64
# The largest adapter rank the fused kernels hold in registers.
_MAX_FUSED_RANK = 128
_SUM_BLOCK = 1024
# A kernel's arguments from DropoutDraw.kernel_args that change from call to call, never specialized on.
_DRAW_ARGS = ("from_buffer", "seed_lo", "seed_hi", "offset_lo", "offset_hi", "threads", "threshold")


def uses_fused_dropout() -> bool:
    """Read per call: ``HALO_LORA_FUSED_DROPOUT=0`` runs torch's dropout and stores its mask and dropped input."""
    return env_flag("HALO_LORA_FUSED_DROPOUT", True)


def supports_fused_dropout(rows: int, in_features: int, rank: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether :func:`lora_linear`'s kernels rebuild the dropout mask of a call on a contiguous, 16-byte aligned input
    of ``rows`` rows ``in_features`` wide, of ``dtype`` on ``device``, under an adapter of ``rank``, the knob on and
    the rate in (0, 1)."""
    return rank <= _MAX_FUSED_RANK and supports_dropout_draw(rows * in_features, in_features, dtype, device)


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


@triton.jit(do_not_specialize=["m", "span_tiles", "dropout_scale", *_DRAW_ARGS])
def _dropout_down_kernel(
    x_ptr,
    a_ptr,
    part_ptr,
    m,
    k,
    rank,
    span_tiles,
    dropout_scale,
    buffer_ptr,
    from_buffer,
    seed_lo,
    seed_hi,
    offset_lo,
    offset_hi,
    threads,
    threshold,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Partial sums of ``dropout(x) @ a.T`` for ``x [m, k]`` and ``a [rank, k]``, over the column tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``, into ``part[split]``, ``[m, rank]``
    fp32, on the mask torch draws from the draw's state. The keep scale multiplies each sum of the kept elements, not
    each element, so an fp16 element the scale would take past the format's range does not overflow as in torch's
    dropout. The product runs as ``a @ dropped.T``, so the masked tile is the operand read from shared memory."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < m
    split = tl.program_id(1)
    seed, counter = dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    thread0, passes = dropout_row_origin(rows, k, threads)
    ranks = tl.arange(0, RANK)
    rank_ok = ranks < rank
    acc = tl.zeros((RANK, BLOCK_M), dtype=tl.float32)
    first = split * span_tiles
    for tile in tl.range(first, tl.minimum(first + span_tiles, tl.cdiv(k, BLOCK_K)), num_stages=3):
        cols = tile * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * k + cols[None, :],
            mask=row_ok[:, None] & (cols < k)[None, :],
            other=0.0,
        )
        keep = dropout_keep_mask(
            thread0, passes, tile * (BLOCK_K // 8), threads, seed, counter, threshold, BLOCK_K // 8
        )
        a = tl.load(a_ptr + ranks[:, None] * k + cols[None, :], mask=rank_ok[:, None] & (cols < k)[None, :], other=0.0)
        # x * 0 keeps a dropped inf or NaN's NaN, as torch's dropout multiplies it by a zero.
        acc = tl.dot(a, tl.trans(tl.where(keep, x, x * 0)), acc)
    tl.store(
        part_ptr + (split * m + rows[None, :].to(tl.int64)) * rank + ranks[:, None],
        acc * dropout_scale,
        mask=rank_ok[:, None] & row_ok[None, :],
    )


@triton.jit(do_not_specialize=["m", "span_tiles", "low_rank_scale", "dropout_scale", *_DRAW_ARGS])
def _dropout_grad_kernel(
    g_ptr,
    a_ptr,
    x_ptr,
    dx_ptr,
    part_ptr,
    m,
    k,
    rank,
    span_tiles,
    low_rank_scale,
    dropout_scale,
    buffer_ptr,
    from_buffer,
    seed_lo,
    seed_hi,
    offset_lo,
    offset_hi,
    threads,
    threshold,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Over column tile ``program_id(0)`` of the dropout's input ``x [m, k]`` and the row tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``: ``dx = dropout'(low_rank_scale *
    g @ a)`` for ``g [m, rank]`` and ``a [rank, k]``, and the partial sum ``g.T @ dropout(x)`` into ``part[split]``,
    ``[rank, k]`` fp32, on the forward's mask drawn again from its state."""
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_ok = cols < k
    split = tl.program_id(1)
    seed, counter = dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    ranks = tl.arange(0, RANK)
    rank_ok = ranks < rank
    a = tl.load(a_ptr + ranks[:, None] * k + cols[None, :], mask=rank_ok[:, None] & col_ok[None, :], other=0.0)
    acc = tl.zeros((RANK, BLOCK_N), dtype=tl.float32)
    dtype = dx_ptr.dtype.element_ty
    first = split * span_tiles
    for tile in tl.range(first, tl.minimum(first + span_tiles, tl.cdiv(m, BLOCK_M)), num_stages=3):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = rows < m
        g = tl.load(
            g_ptr + rows[:, None].to(tl.int64) * rank + ranks[None, :],
            mask=row_ok[:, None] & rank_ok[None, :],
            other=0.0,
        )
        in_tile = row_ok[:, None] & col_ok[None, :]
        offsets = rows[:, None].to(tl.int64) * k + cols[None, :]
        x = tl.load(x_ptr + offsets, mask=in_tile, other=0.0)
        thread0, passes = dropout_row_origin(rows, k, threads)
        keep = dropout_keep_mask(
            thread0, passes, tl.program_id(0) * (BLOCK_N // 8), threads, seed, counter, threshold, BLOCK_N // 8
        )
        factor = tl.where(keep, dropout_scale, 0.0)
        # The eager form rounds the low-rank product before the dropout's backward scales it.
        product = (tl.dot(g, a) * low_rank_scale).to(dtype).to(tl.float32)
        tl.store(dx_ptr + offsets, (product * factor).to(dtype), mask=in_tile)
        acc = tl.dot(tl.trans(g), (x.to(tl.float32) * factor).to(dtype), acc)
    tl.store(
        part_ptr + (split * rank + ranks[:, None]).to(tl.int64) * k + cols[None, :],
        acc,
        mask=rank_ok[:, None] & col_ok[None, :],
    )


@triton.jit(do_not_specialize=["n", "splits", "scale"])
def _sum_splits_kernel(part_ptr, out_ptr, n, splits, scale, BLOCK: tl.constexpr):
    """``out = scale * (part[0] + part[1] + ...)`` over ``splits`` flat parts of ``n`` elements, summed in order."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offsets < n
    acc = tl.load(part_ptr + offsets, mask=in_range, other=0.0)
    for split in range(1, splits):
        acc += tl.load(part_ptr + split.to(tl.int64) * n + offsets, mask=in_range, other=0.0)
    tl.store(out_ptr + offsets, (acc * scale).to(out_ptr.dtype.element_ty), mask=in_range)


def _rank_block(rank: int) -> int:
    return max(16, triton.next_power_of_2(rank))


def _sum_splits(part: torch.Tensor, out: torch.Tensor, scale: float) -> None:
    n = out.numel()
    launch(_sum_splits_kernel, (triton.cdiv(n, _SUM_BLOCK),), part, out, n, part.shape[0], scale, BLOCK=_SUM_BLOCK)


def _dropout_down(rows: torch.Tensor, lora_a: torch.Tensor, draw: DropoutDraw) -> torch.Tensor:
    """``dropout(rows) @ lora_a.T`` on the draw's mask."""
    m, k = rows.shape
    rank = lora_a.shape[0]
    tiles = triton.cdiv(k, _DOWN_BLOCK_K)
    span = triton.cdiv(tiles, _DOWN_SPLITS)
    splits = triton.cdiv(tiles, span)
    part = torch.empty(splits, m, rank, device=rows.device, dtype=torch.float32)
    launch(
        _dropout_down_kernel,
        (triton.cdiv(m, _DOWN_BLOCK_M), splits),
        rows,
        lora_a,
        part,
        m,
        k,
        rank,
        span,
        draw.scale,
        *draw.kernel_args(),
        RANK=_rank_block(rank),
        BLOCK_M=_DOWN_BLOCK_M,
        BLOCK_K=_DOWN_BLOCK_K,
        num_warps=8,
    )
    down = torch.empty(m, rank, device=rows.device, dtype=rows.dtype)
    _sum_splits(part, down, 1.0)
    return down


def _grad_splits(m: int, k: int) -> int:
    """Row splits of the fused backward: enough programs to fill the device on a narrow input, few partial sums of A's
    gradient on a wide one."""
    return min(8, triton.cdiv(m, 512 if k <= 8192 else 2048))


def _dropout_grad(
    g: torch.Tensor, lora_a: torch.Tensor, rows: torch.Tensor, draw: DropoutDraw, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The low-rank term's input gradient ``dropout'(scale * g @ lora_a)`` and A's gradient
    ``scale * g.T @ dropout(rows)``, on the draw's mask drawn again."""
    m, rank = g.shape
    k = lora_a.shape[1]
    row_tiles = triton.cdiv(m, _GRAD_BLOCK_M)
    span = triton.cdiv(row_tiles, _grad_splits(m, k))
    splits = triton.cdiv(row_tiles, span)
    dx = torch.empty(m, k, device=g.device, dtype=g.dtype)
    part = torch.empty(splits, rank, k, device=g.device, dtype=torch.float32)
    launch(
        _dropout_grad_kernel,
        (triton.cdiv(k, _GRAD_BLOCK_N), splits),
        g,
        lora_a,
        rows,
        dx,
        part,
        m,
        k,
        rank,
        span,
        scale,
        draw.scale,
        *draw.kernel_args(),
        RANK=_rank_block(rank),
        BLOCK_M=_GRAD_BLOCK_M,
        BLOCK_N=_GRAD_BLOCK_N,
        num_warps=8,
    )
    da = torch.empty(rank, k, device=g.device, dtype=g.dtype)
    _sum_splits(part, da, scale)
    return dx, da


def _check_known(name: str, given: torch.Tensor | None, shape: tuple, x: torch.Tensor) -> None:
    if given is not None and (given.shape != shape or given.dtype != x.dtype or given.device != x.device):
        raise ValueError(
            f"lora_linear was given a known {name} {tuple(given.shape)} {given.dtype} on {given.device} where the call "
            f"makes {tuple(shape)} {x.dtype} on {x.device}: it must be this call's own."
        )


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        lora_a,
        lora_b,
        scaling: float,
        dropout_p: float,
        known: torch.Tensor | None,
        known_low_rank: torch.Tensor | None,
    ):
        shape = x.shape
        contiguous = x.is_contiguous()
        rows = x.view(-1, shape[-1]) if contiguous else x.reshape(-1, shape[-1]).contiguous()
        _check_known("output", known, (*shape[:-1], weight.shape[0]), x)
        _check_known("low-rank activation", known_low_rank, (rows.shape[0], lora_a.shape[0]), x)
        draw = None
        if (
            dropout_p > 0.0
            and uses_fused_dropout()
            and supports_fused_dropout(rows.shape[0], shape[-1], lora_a.shape[0], x.dtype, x.device)
        ):
            # On x as PEFT's dropout takes it: torch's kernel draws by element count, address and layout.
            draw = draw_dropout(x, dropout_p)
        source, mask = rows, None
        if draw is None and dropout_p > 0.0:
            # On the memory PEFT's dropout takes, so the call reads the generator as that one does: torch's kernel
            # draws by element count, address and layout, which a contiguous x and its view of rows share.
            source, mask = torch.native_dropout(rows if contiguous else x, dropout_p, True)
            if not contiguous:
                source, mask = source.reshape(rows.shape).contiguous(), mask.reshape(rows.shape).contiguous()
        if known_low_rank is not None:
            down = known_low_rank
        elif draw is not None:
            down = _dropout_down(rows, lora_a, draw)
        else:
            down = torch.nn.functional.linear(source, lora_a)
        # With a draw, the input alone; otherwise the dropped input and torch's mask.
        ctx.save_for_backward(source, mask, down)
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks.
        ctx.weights = (weight, lora_a, lora_b)
        ctx.scaling, ctx.dropout_p, ctx.draw = scaling, dropout_p, draw
        ctx.mark_non_differentiable(down)
        ctx.set_materialize_grads(False)
        if known is not None:
            return known, down
        out = torch.nn.functional.linear(down, lora_b)
        out.addmm_(rows, weight.t(), beta=scaling)
        return out.view(*shape[:-1], weight.shape[0]), down

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None, _grad_low_rank: None):
        if grad_out is None:
            return (None,) * 8
        source, mask, down = ctx.saved_tensors
        weight, lora_a, lora_b = ctx.weights
        scaling, dropout_p, draw = ctx.scaling, ctx.dropout_p, ctx.draw
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        through_b = torch.mm(grad, lora_b)
        needs_dx, needs_da = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        dx = da = db = None
        if draw is not None and (needs_dx or needs_da):
            dx, da = _dropout_grad(through_b, lora_a, source, draw, scaling)
        elif draw is None:
            if needs_dx:
                if mask is not None:
                    dx = _masked_low_rank(through_b, lora_a, mask, dropout_p, scaling)
                else:
                    dx = torch.mm(through_b * scaling, lora_a)
            # beta=0 takes only the shape and dtype of the first argument.
            if needs_da:
                da = torch.addmm(lora_a, through_b.t(), source, beta=0, alpha=scaling)
        if needs_dx:
            dx.addmm_(grad, weight)
            dx = dx.view(*grad_out.shape[:-1], weight.shape[1])
        if ctx.needs_input_grad[3]:
            db = torch.addmm(lora_b, grad.t(), down, beta=0, alpha=scaling)
        return dx if needs_dx else None, None, da if needs_da else None, db, None, None, None, None


def lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    known: torch.Tensor | None = None,
    known_low_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x @ weight.T + scaling * (dropout(x) @ lora_a.T) @ lora_b.T`` for a frozen ``weight`` and an inverted dropout
    of rate ``dropout_p`` (0 for none), in ``x``'s dtype, which all three weights share, and the low-rank activation
    ``dropout(x) @ lora_a.T`` as ``[tokens, rank]``. ``known`` and ``known_low_rank`` are those results of an earlier
    call on the same input at the same generator state, as a checkpoint's recompute makes: the call then returns them
    and computes only what its backward reads."""
    return _LoraLinear.apply(x, weight, lora_a, lora_b, scaling, dropout_p, known, known_low_rank)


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
    """Compile the dropout's kernels for inputs ``in_features`` wide under an adapter of ``rank``: the backward on
    torch's mask, and, where the call can rebuild the mask, the fused forward and backward. Rank-local, and draws
    nothing from a generator."""
    options = {"device": device, "dtype": dtype}
    mask = torch.zeros(16, in_features, device=device, dtype=torch.bool)
    _masked_low_rank(torch.zeros(16, rank, **options), torch.zeros(rank, in_features, **options), mask, 0.5, 2.0)
    if not supports_fused_dropout(16, in_features, rank, dtype, device):
        return
    rows = torch.zeros(16, in_features, **options)
    # A state of the warm-up's own: no generator moves.
    buffer = torch.zeros(2, dtype=torch.int64, device=device)
    draw = DropoutDraw(seed=0, offset=0, buffer=buffer, from_buffer=False, threads=4096, threshold=1 << 31, scale=2.0)
    lora_a = torch.zeros(rank, in_features, **options)
    _dropout_down(rows, lora_a, draw)
    _dropout_grad(torch.zeros(16, rank, **options), lora_a, rows, draw, 2.0)
