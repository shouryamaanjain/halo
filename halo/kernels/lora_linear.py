"""Linears on one input, each ``x @ W.T + s * (dropout(x) @ A.T) @ B.T`` or its frozen first term, as one autograd
function over GEMMs, so their input gradients sum in one buffer. The dropout keeps the mask torch's would draw from the
same generator state, rebuilt from that state in the kernels that read it, so no dropped input or mask is stored between
the passes; each low-rank term accumulates in the epilogue of its full-width GEMM. Given its known output, a linear
computes only what its backward reads, and given its low-rank activation too, a LoRA linear computes nothing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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
# The most adapters one launch of the dropout's forward kernel takes, one per grid row: its A pointers.
_LAUNCH_ADAPTERS = 3
# The tensors _SharedInputLinears takes per linear after the input: its weight, A and B, and its known output and
# low-rank activation, each a tensor or None.
_PER_LINEAR = 5


@dataclass(frozen=True)
class LinearWeights:
    """One bias-free linear of :func:`shared_input_linears`: its frozen ``weight`` ``[out, in]`` and, for a LoRA
    linear, the adapter's ``lora_a`` ``[rank, in]`` and ``lora_b`` ``[out, rank]``, its ``scaling`` and the rate
    ``dropout_p`` of the inverted dropout before A, 0 for none."""

    weight: torch.Tensor
    lora_a: torch.Tensor | None = None
    lora_b: torch.Tensor | None = None
    scaling: float = 1.0
    dropout_p: float = 0.0

    def __post_init__(self):
        if (self.lora_a is None) != (self.lora_b is None):
            raise ValueError("A LoRA linear takes both lora_a and lora_b, a frozen one neither.")


def uses_fused_dropout() -> bool:
    """Read per call: ``HALO_LORA_FUSED_DROPOUT=0`` runs torch's dropout and stores its mask and dropped input."""
    return env_flag("HALO_LORA_FUSED_DROPOUT", True)


def supports_fused_dropout(rows: int, in_features: int, rank: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether :func:`shared_input_linears`' kernels rebuild the dropout mask of a call on a contiguous, 16-byte
    aligned input of ``rows`` rows ``in_features`` wide, of ``dtype`` on ``device``, under an adapter of ``rank``, the
    knob on and the rate in (0, 1)."""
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


@triton.jit(
    do_not_specialize=[
        "m",
        "span_tiles",
        "linears",
        "first_linear",
        "dropout_scale",
        *_DRAW_ARGS,
        "offset1_lo",
        "offset1_hi",
        "offset2_lo",
        "offset2_hi",
    ]
)
def _dropout_down_kernel(
    x_ptr,
    a_ptr,
    a1_ptr,
    a2_ptr,
    part_ptr,
    m,
    k,
    rank,
    span_tiles,
    linears,
    first_linear,
    dropout_scale,
    buffer_ptr,
    from_buffer,
    seed_lo,
    seed_hi,
    offset_lo,
    offset_hi,
    threads,
    threshold,
    offset1_lo,
    offset1_hi,
    offset2_lo,
    offset2_hi,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Partial sums of ``dropout(x) @ a.T`` for ``x [m, k]`` and ``a [rank, k]``, over the column tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``, into ``part[split, linear]``,
    ``[m, rank]`` fp32 of ``[splits, linears, m, rank]``, on the mask torch draws from the draw's state. Grid row
    ``program_id(2)`` takes linear ``first_linear + program_id(2)``, the adapter ``a_ptr``, ``a1_ptr`` or ``a2_ptr``
    on a draw at its own offset. The keep scale multiplies each sum of the kept elements, not each element, so an fp16
    element the scale would take past the format's range does not overflow as in torch's dropout. The product runs as
    ``a @ dropped.T``, so the masked tile is the operand read from shared memory."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < m
    split = tl.program_id(1)
    if tl.program_id(2) == 1:
        a_ptr, offset_lo, offset_hi = a1_ptr, offset1_lo, offset1_hi
    elif tl.program_id(2) == 2:
        a_ptr, offset_lo, offset_hi = a2_ptr, offset2_lo, offset2_hi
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
    linear = (split * linears + first_linear + tl.program_id(2)).to(tl.int64)
    tl.store(
        part_ptr + (linear * m + rows[None, :]) * rank + ranks[:, None],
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
    ACCUMULATE: tl.constexpr,
):
    """Over column tile ``program_id(0)`` of the dropout's input ``x [m, k]`` and the row tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``: ``dx = dropout'(low_rank_scale *
    g @ a)`` for ``g [m, rank]`` and ``a [rank, k]``, added to what ``dx`` holds with ``ACCUMULATE``, and the partial
    sum ``g.T @ dropout(x)`` into ``part[split]``, ``[rank, k]`` fp32, on the forward's mask drawn again from its
    state."""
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
        dropped = (product * factor).to(dtype)
        if ACCUMULATE:
            # Rounded as torch adds the term's own gradient to the sum: each rounded first.
            held = tl.load(dx_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
            dropped = (held + dropped.to(tl.float32)).to(dtype)
        tl.store(dx_ptr + offsets, dropped, mask=in_tile)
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


def _dropout_down(rows: torch.Tensor, lora_as: Sequence[torch.Tensor], draws: Sequence[DropoutDraw]) -> torch.Tensor:
    """``dropout(rows) @ lora_a.T`` for each adapter of ``lora_as``, all of one rank, on its draw of ``draws``, all of
    one rate on ``rows``' generator state, as ``[adapters, rows, rank]``; up to three adapters a launch, one each grid
    row. Raises ``ValueError`` on adapters of two ranks, or draws of two rates or generator states."""
    m, k = rows.shape
    count, rank = len(lora_as), lora_as[0].shape[0]
    draw = draws[0]
    shared = (draw.seed, draw.from_buffer, draw.threads, draw.threshold, draw.scale)
    if any(a.shape[0] != rank for a in lora_as) or any(
        d.buffer is not draw.buffer or (d.seed, d.from_buffer, d.threads, d.threshold, d.scale) != shared
        for d in draws
    ):
        raise ValueError("_dropout_down takes adapters of one rank on draws of one rate from one generator state.")
    tiles = triton.cdiv(k, _DOWN_BLOCK_K)
    span = triton.cdiv(tiles, _DOWN_SPLITS)
    splits = triton.cdiv(tiles, span)
    part = torch.empty(splits, count, m, rank, device=rows.device, dtype=torch.float32)
    for first in range(0, count, _LAUNCH_ADAPTERS):
        launched = range(first, min(first + _LAUNCH_ADAPTERS, count))
        # A grid row past the launch's adapters never runs, so the first stands in for them.
        adapters = [lora_as[i] for i in launched] + [lora_as[first]] * (_LAUNCH_ADAPTERS - len(launched))
        offsets = [draws[i].offset_args() for i in launched[1:]] + [(0, 0)] * (_LAUNCH_ADAPTERS - len(launched))
        launch(
            _dropout_down_kernel,
            (triton.cdiv(m, _DOWN_BLOCK_M), splits, len(launched)),
            rows,
            *adapters,
            part,
            m,
            k,
            rank,
            span,
            count,
            first,
            draw.scale,
            *draws[first].kernel_args(),
            *(word for pair in offsets for word in pair),
            RANK=_rank_block(rank),
            BLOCK_M=_DOWN_BLOCK_M,
            BLOCK_K=_DOWN_BLOCK_K,
            num_warps=8,
        )
    down = torch.empty(count, m, rank, device=rows.device, dtype=rows.dtype)
    _sum_splits(part, down, 1.0)
    return down


def _grad_splits(m: int, k: int) -> int:
    """Row splits of the fused backward, the fastest of 1 to 16 on an H100 at the reference row's input widths, 4,096,
    6,656 and 19,968, over 1,024 to 8,192 rows: four on a narrow input, two on a short batch or a wide input under
    4,096 rows, five otherwise."""
    if k <= 4096:
        return 4
    return 2 if m <= 1024 or (k > 16384 and m < 4096) else 5


def _dropout_grad(
    g: torch.Tensor,
    lora_a: torch.Tensor,
    rows: torch.Tensor,
    draw: DropoutDraw,
    scale: float,
    into: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The low-rank term's input gradient ``dropout'(scale * g @ lora_a)``, added in place to ``into`` where given, and
    A's gradient ``scale * g.T @ dropout(rows)``, on the draw's mask drawn again."""
    m, rank = g.shape
    k = lora_a.shape[1]
    row_tiles = triton.cdiv(m, _GRAD_BLOCK_M)
    span = triton.cdiv(row_tiles, _grad_splits(m, k))
    splits = triton.cdiv(row_tiles, span)
    dx = torch.empty(m, k, device=g.device, dtype=g.dtype) if into is None else into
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
        ACCUMULATE=into is not None,
        num_warps=8,
    )
    da = torch.empty(rank, k, device=g.device, dtype=g.dtype)
    _sum_splits(part, da, scale)
    return dx, da


def _check_known(name: str, given: torch.Tensor | None, shape: tuple, x: torch.Tensor) -> None:
    if given is not None and (given.shape != shape or given.dtype != x.dtype or given.device != x.device):
        raise ValueError(
            f"shared_input_linears was given a known {name} {tuple(given.shape)} {given.dtype} on {given.device} where "
            f"the call makes {tuple(shape)} {x.dtype} on {x.device}: it must be this call's own."
        )


class _SharedInputLinears(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rates: tuple[tuple[float, float], ...], *tensors):
        shape = x.shape
        contiguous = x.is_contiguous()
        rows = x.view(-1, shape[-1]) if contiguous else x.reshape(-1, shape[-1]).contiguous()
        count = len(rates)
        sources, masks, downs, draws = [None] * count, [None] * count, [None] * count, [None] * count
        # Adapters whose low-rank activation the fused dropout makes, by rank and rate: one launch takes each group.
        pending: dict[tuple, list[int]] = {}
        for index, (_, dropout_p) in enumerate(rates):
            weight, lora_a, _, known, known_low_rank = tensors[index * _PER_LINEAR : (index + 1) * _PER_LINEAR]
            _check_known("output", known, (*shape[:-1], weight.shape[0]), x)
            if lora_a is None:
                continue
            _check_known("low-rank activation", known_low_rank, (rows.shape[0], lora_a.shape[0]), x)
            if (
                dropout_p > 0.0
                and uses_fused_dropout()
                and supports_fused_dropout(rows.shape[0], shape[-1], lora_a.shape[0], x.dtype, x.device)
            ):
                # On x as PEFT's dropout takes it: torch's kernel draws by element count, address and layout.
                draws[index] = draw_dropout(x, dropout_p)
            sources[index] = rows
            if draws[index] is None and dropout_p > 0.0:
                # On the memory PEFT's dropout takes, so the call reads the generator as that one does: torch's kernel
                # draws by element count, address and layout, which a contiguous x and its view of rows share.
                source, mask = torch.native_dropout(rows if contiguous else x, dropout_p, True)
                if not contiguous:
                    source, mask = source.reshape(rows.shape).contiguous(), mask.reshape(rows.shape).contiguous()
                sources[index], masks[index] = source, mask
            if known_low_rank is not None:
                downs[index] = known_low_rank
            elif draws[index] is not None:
                pending.setdefault((lora_a.shape[0], dropout_p), []).append(index)
            else:
                downs[index] = torch.nn.functional.linear(sources[index], lora_a)
        for indices in pending.values():
            made = _dropout_down(rows, [tensors[i * _PER_LINEAR + 1] for i in indices], [draws[i] for i in indices])
            for index, down in zip(indices, made, strict=True):
                downs[index] = down
        outs = []
        for index, (scaling, _) in enumerate(rates):
            weight, lora_a, lora_b, known = tensors[index * _PER_LINEAR : index * _PER_LINEAR + 4]
            if known is None:
                if lora_a is None:
                    known = torch.mm(rows, weight.t())
                else:
                    known = torch.nn.functional.linear(downs[index], lora_b)
                    known.addmm_(rows, weight.t(), beta=scaling)
                known = known.view(*shape[:-1], weight.shape[0])
            outs.append(known)
        # With a draw, the input alone; otherwise the dropped input and torch's mask.
        ctx.save_for_backward(*(t for index in range(count) for t in (sources[index], masks[index], downs[index])))
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks.
        ctx.weights = [tensors[start : start + 3] for start in range(0, len(tensors), _PER_LINEAR)]
        ctx.shape, ctx.rates, ctx.draws = shape, rates, draws
        low_ranks = [down for down in downs if down is not None]
        ctx.mark_non_differentiable(*low_ranks)
        ctx.set_materialize_grads(False)
        return (*outs, *low_ranks)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        saved = ctx.saved_tensors
        needs_dx = ctx.needs_input_grad[0]
        dx = None
        weight_grads = []
        for index, ((scaling, dropout_p), (weight, lora_a, lora_b), draw) in enumerate(
            zip(ctx.rates, ctx.weights, ctx.draws, strict=True)
        ):
            first = 2 + index * _PER_LINEAR
            needs_da, needs_db = ctx.needs_input_grad[first + 1 : first + 3]
            grad_out, da, db = grads[index], None, None
            if grad_out is None:
                weight_grads += (None,) * _PER_LINEAR
                continue
            grad = grad_out.reshape(-1, grad_out.shape[-1])
            if grad.stride(-1) != 1:
                grad = grad.contiguous()
            if lora_a is not None:
                source, mask, down = saved[3 * index : 3 * index + 3]
                through_b = torch.mm(grad, lora_b)
                if draw is not None and (needs_dx or needs_da):
                    # Into the sum of the earlier linears' input gradients, which stays None without needs_dx.
                    low_rank_dx, da = _dropout_grad(through_b, lora_a, source, draw, scaling, dx)
                    dx = low_rank_dx if needs_dx else None
                    del low_rank_dx
                elif draw is None:
                    if needs_dx:
                        if mask is not None:
                            low_rank_dx = _masked_low_rank(through_b, lora_a, mask, dropout_p, scaling)
                        else:
                            low_rank_dx = torch.mm(through_b * scaling, lora_a)
                        dx = low_rank_dx if dx is None else dx.add_(low_rank_dx)
                        del low_rank_dx
                    # beta=0 takes only the shape and dtype of the first argument.
                    if needs_da:
                        da = torch.addmm(lora_a, through_b.t(), source, beta=0, alpha=scaling)
                if needs_db:
                    db = torch.addmm(lora_b, grad.t(), down, beta=0, alpha=scaling)
            if needs_dx:
                dx = torch.mm(grad, weight) if dx is None else dx.addmm_(grad, weight)
            weight_grads += (None, da, db, None, None)
        return None if dx is None else dx.view(ctx.shape), None, *weight_grads


def shared_input_linears(
    x: torch.Tensor,
    linears: Sequence[LinearWeights],
    known: Sequence[torch.Tensor | None] | None = None,
    known_low_ranks: Sequence[torch.Tensor | None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Each of ``linears`` on ``x``, ``x @ weight.T + scaling * (dropout(x) @ lora_a.T) @ lora_b.T`` or, without an
    adapter, ``x @ weight.T``, in ``x``'s dtype, which every weight shares; and each LoRA linear's low-rank activation
    ``dropout(x) @ lora_a.T`` as ``[tokens, rank]``, ``None`` for a frozen one. The dropouts draw in the order of
    ``linears``, and the input gradients of all of them sum in one buffer. ``known`` and ``known_low_ranks``, by linear,
    are those results of an earlier call on the same input at the same generator state, as a checkpoint's recompute
    makes: a linear given them returns them and computes only what its backward reads. Raises on a known result of
    another shape, dtype or device, or a known low-rank activation for a frozen linear."""
    count = len(linears)
    known = (None,) * count if known is None else known
    known_low_ranks = (None,) * count if known_low_ranks is None else known_low_ranks
    tensors = []
    for linear, given, given_low_rank in zip(linears, known, known_low_ranks, strict=True):
        if linear.lora_a is None and given_low_rank is not None:
            raise ValueError("shared_input_linears was given a known low-rank activation for a frozen linear.")
        tensors += (linear.weight, linear.lora_a, linear.lora_b, given, given_low_rank)
    rates = tuple((linear.scaling, linear.dropout_p) for linear in linears)
    results = _SharedInputLinears.apply(x, rates, *tensors)
    made = iter(results[count:])
    return list(results[:count]), [None if linear.lora_a is None else next(made) for linear in linears]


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
    _dropout_down(rows, [lora_a], [draw])
    # Alone, and adding into the input gradient of the linears before it on the same input.
    for into in (None, torch.zeros_like(rows)):
        _dropout_grad(torch.zeros(16, rank, **options), lora_a, rows, draw, 2.0, into)
