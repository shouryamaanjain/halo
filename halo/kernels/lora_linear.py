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
from halo.kernels.projection_gemm import folds_lora_at, projection_product
from halo.kernels.triton_launch import launch

# Tiles of the fused dropout and A product. Its column tile and split count set the order its sums run in, so they
# are fixed: every call on a shape rounds alike, whichever passes run it.
_DOWN_BLOCK_M = 64
_DOWN_BLOCK_K = 64
_DOWN_SPLITS = 8
# The largest adapter rank the fused kernels hold in registers.
_MAX_FUSED_RANK = 128
# Counters of a launch's output tiles, by which the last split of each tile to finish sums the splits' partial sums,
# made once per device and left at zero by every launch. 2**16 hold a launch of three adapters over 1.39 million rows.
_TILE_COUNTERS = 1 << 16
_counters: dict[torch.device, torch.Tensor] = {}
# A kernel's arguments from DropoutDraw.kernel_args that change from call to call, never specialized on.
_DRAW_ARGS = ("from_buffer", "seed_lo", "seed_hi", "offset_lo", "offset_hi", "threads", "threshold")
# The most adapters one launch of the dropout's forward or backward kernel takes: its A pointers.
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


@triton.jit
def _last_split(counter_ptr, splits):
    """Whether the program is the last of the ``splits`` programs of its output tile to take a ticket from the tile's
    counter, after storing its partial sum; the last returns the counter to zero. The barrier puts every thread's
    stores before the ticket, whose release and acquire put the other programs' stores before the last one's loads."""
    tl.debug_barrier()
    last = tl.atomic_add(counter_ptr, 1, sem="acq_rel") == splits - 1
    if last:
        tl.atomic_xchg(counter_ptr, 0)
    return last


@triton.jit
def _sum_parts(part_ptr, offsets, mask, n, splits):
    """``part[0] + part[1] + ...`` at ``offsets`` over ``splits`` parts ``n`` elements apart, added in split order
    whichever split finished last. The loads skip the L1 cache, which holds no other program's stores."""
    total = tl.load(part_ptr + offsets, mask=mask, other=0.0, cache_modifier=".cg")
    for split in range(1, splits):
        total += tl.load(part_ptr + split * n + offsets, mask=mask, other=0.0, cache_modifier=".cg")
    return total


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
    out_ptr,
    counter_ptr,
    m,
    k,
    rank,
    x_row,
    out_linear,
    out_row,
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
    """``dropout(x) @ a.T`` for ``x [m, k]``, its rows ``x_row`` apart, and ``a [rank, k]``, times ``dropout_scale``,
    into ``[m, rank]`` at ``out_ptr + linear * out_linear``, its rows ``out_row`` apart, on the mask torch draws from
    the draw's state for a contiguous ``x``. Split ``program_id(1)`` sums the column
    tiles ``[split * span_tiles, (split + 1) * span_tiles)`` into ``part[split, linear]``, fp32 of
    ``[splits, linears, m, rank]``, and the last split of a row tile to finish adds the splits' sums in split order on
    the tile's counter in ``counter_ptr``; a single split writes its sum. Grid row ``program_id(2)`` takes linear
    ``first_linear + program_id(2)``, the adapter ``a_ptr``, ``a1_ptr`` or ``a2_ptr`` on a draw at its own offset. The
    keep scale multiplies each split's sum of the kept elements, not each element, so an fp16 element the scale would
    take past the format's range does not overflow as in torch's dropout. The product runs as ``a @ dropped.T``, so
    the masked tile is the operand read from shared memory."""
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
            x_ptr + rows[:, None].to(tl.int64) * x_row + cols[None, :],
            mask=row_ok[:, None] & (cols < k)[None, :],
            other=0.0,
        )
        keep = dropout_keep_mask(
            thread0, passes, tile * (BLOCK_K // 8), threads, seed, counter, threshold, BLOCK_K // 8
        )
        a = tl.load(a_ptr + ranks[:, None] * k + cols[None, :], mask=rank_ok[:, None] & (cols < k)[None, :], other=0.0)
        # x * 0 keeps a dropped inf or NaN's NaN, as torch's dropout multiplies it by a zero.
        acc = tl.dot(a, tl.trans(tl.where(keep, x, x * 0)), acc)
    linear = (first_linear + tl.program_id(2)).to(tl.int64)
    offsets = (linear * m + rows[None, :]) * rank + ranks[:, None]
    out_offsets = linear * out_linear + rows[None, :].to(tl.int64) * out_row + ranks[:, None]
    in_tile = rank_ok[:, None] & row_ok[None, :]
    splits = tl.num_programs(1)
    if splits == 1:
        tl.store(out_ptr + out_offsets, (acc * dropout_scale).to(out_ptr.dtype.element_ty), mask=in_tile)
    else:
        n = linears.to(tl.int64) * m * rank
        tl.store(part_ptr + split * n + offsets, acc * dropout_scale, mask=in_tile)
        if _last_split(counter_ptr + tl.program_id(2) * tl.num_programs(0) + tl.program_id(0), splits):
            total = _sum_parts(part_ptr, offsets, in_tile, n, splits)
            tl.store(out_ptr + out_offsets, total.to(out_ptr.dtype.element_ty), mask=in_tile)


@triton.jit
def _adapter_input_grad(g, a, keep, low_rank_scale, dropout_scale, DTYPE: tl.constexpr):
    """One adapter's input gradient on a row tile, ``dropout'(low_rank_scale * g @ a)`` rounded, under the mask
    ``keep`` its draw rebuilds, and the factor that mask scales the input by."""
    factor = tl.where(keep, dropout_scale, 0.0)
    # The eager form rounds the low-rank product before the dropout's backward scales it.
    product = (tl.dot(g, a) * low_rank_scale).to(DTYPE).to(tl.float32)
    return (product * factor).to(DTYPE), factor


@triton.jit
def _adapter_a_grad(g, x, factor, acc, DTYPE: tl.constexpr):
    """``acc`` plus one adapter's partial sum ``g.T @ dropout(x)`` on a row tile. The kernel takes it after the tile's
    input gradient is summed, an order that ran the three-adapter launch up to 13% faster than taking it before."""
    return tl.dot(tl.trans(g), (x.to(tl.float32) * factor).to(DTYPE), acc)


@triton.jit(
    do_not_specialize=[
        "m",
        "span_tiles",
        "low_rank_scale",
        "dropout_scale",
        *_DRAW_ARGS,
        "offset1_lo",
        "offset1_hi",
        "offset2_lo",
        "offset2_hi",
    ]
)
def _dropout_grad_kernel(
    g_ptr,
    g1_ptr,
    g2_ptr,
    a_ptr,
    a1_ptr,
    a2_ptr,
    x_ptr,
    dx_ptr,
    part_ptr,
    da_ptr,
    counter_ptr,
    m,
    k,
    rank,
    g_row,
    x_row,
    dx_row,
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
    offset1_lo,
    offset1_hi,
    offset2_lo,
    offset2_hi,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    ADAPTERS: tl.constexpr,
):
    """Over column tile ``program_id(0)`` of the dropout's input ``x [m, k]``, whose rows, ``dx``'s and each ``g``'s
    sit ``x_row``, ``dx_row`` and ``g_row`` apart, and the row tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``, for each of ``ADAPTERS`` adapters,
    ``g [m, rank]`` and ``a [rank, k]`` from ``g_ptr``, ``g1_ptr``, ``g2_ptr`` and ``a_ptr``, ``a1_ptr``, ``a2_ptr``
    on a draw at its own offset: ``dx = dropout'(low_rank_scale * g @ a)``, each adapter's term rounded and added in
    turn to what ``dx`` holds with ``ACCUMULATE``, as one launch an adapter adds them; and the A gradient
    ``low_rank_scale * g.T @ dropout(x)`` into ``da[adapter]``, ``[rank, k]`` of ``[ADAPTERS, rank, k]``, on the
    forward's mask drawn again from its state. Each split sums its rows into ``part[split, adapter]``, fp32 of
    ``[splits, ADAPTERS, rank, k]``, and the last split of a column tile to finish adds the splits' sums in split order
    on the tile's counter in ``counter_ptr``; a single split writes its sum."""
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_ok = cols < k
    split = tl.program_id(1)
    ranks = tl.arange(0, RANK)
    rank_ok = ranks < rank
    a_mask = rank_ok[:, None] & col_ok[None, :]
    a_offsets = ranks[:, None] * k + cols[None, :]
    seed, counter = dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    a = tl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)
    acc = tl.zeros((RANK, BLOCK_N), dtype=tl.float32)
    if ADAPTERS > 1:
        _, counter1 = dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset1_lo, offset1_hi)
        a1 = tl.load(a1_ptr + a_offsets, mask=a_mask, other=0.0)
        acc1 = tl.zeros((RANK, BLOCK_N), dtype=tl.float32)
    if ADAPTERS > 2:
        _, counter2 = dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset2_lo, offset2_hi)
        a2 = tl.load(a2_ptr + a_offsets, mask=a_mask, other=0.0)
        acc2 = tl.zeros((RANK, BLOCK_N), dtype=tl.float32)
    dtype = dx_ptr.dtype.element_ty
    group = tl.program_id(0) * (BLOCK_N // 8)
    first = split * span_tiles
    for tile in tl.range(first, tl.minimum(first + span_tiles, tl.cdiv(m, BLOCK_M)), num_stages=3):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = rows < m
        g_offsets = rows[:, None].to(tl.int64) * g_row + ranks[None, :]
        g_mask = row_ok[:, None] & rank_ok[None, :]
        in_tile = row_ok[:, None] & col_ok[None, :]
        x = tl.load(x_ptr + rows[:, None].to(tl.int64) * x_row + cols[None, :], mask=in_tile, other=0.0)
        offsets = rows[:, None].to(tl.int64) * dx_row + cols[None, :]
        thread0, passes = dropout_row_origin(rows, k, threads)
        g = tl.load(g_ptr + g_offsets, mask=g_mask, other=0.0)
        keep = dropout_keep_mask(thread0, passes, group, threads, seed, counter, threshold, BLOCK_N // 8)
        dropped, factor = _adapter_input_grad(g, a, keep, low_rank_scale, dropout_scale, dtype)
        if ACCUMULATE:
            # Rounded as torch adds the term's own gradient to the sum: each rounded first.
            held = tl.load(dx_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
            dropped = (held + dropped.to(tl.float32)).to(dtype)
        acc = _adapter_a_grad(g, x, factor, acc, dtype)
        if ADAPTERS > 1:
            g1 = tl.load(g1_ptr + g_offsets, mask=g_mask, other=0.0)
            keep1 = dropout_keep_mask(thread0, passes, group, threads, seed, counter1, threshold, BLOCK_N // 8)
            term1, factor1 = _adapter_input_grad(g1, a1, keep1, low_rank_scale, dropout_scale, dtype)
            dropped = (dropped.to(tl.float32) + term1.to(tl.float32)).to(dtype)
            acc1 = _adapter_a_grad(g1, x, factor1, acc1, dtype)
        if ADAPTERS > 2:
            g2 = tl.load(g2_ptr + g_offsets, mask=g_mask, other=0.0)
            keep2 = dropout_keep_mask(thread0, passes, group, threads, seed, counter2, threshold, BLOCK_N // 8)
            term2, factor2 = _adapter_input_grad(g2, a2, keep2, low_rank_scale, dropout_scale, dtype)
            dropped = (dropped.to(tl.float32) + term2.to(tl.float32)).to(dtype)
            acc2 = _adapter_a_grad(g2, x, factor2, acc2, dtype)
        tl.store(dx_ptr + offsets, dropped, mask=in_tile)
    # One adapter's [rank, k] of da and of each split's part.
    slab = tl.cast(rank, tl.int64) * k
    splits = tl.num_programs(1)
    if splits == 1:
        tl.store(da_ptr + a_offsets, (acc * low_rank_scale).to(dtype), mask=a_mask)
        if ADAPTERS > 1:
            tl.store(da_ptr + slab + a_offsets, (acc1 * low_rank_scale).to(dtype), mask=a_mask)
        if ADAPTERS > 2:
            tl.store(da_ptr + 2 * slab + a_offsets, (acc2 * low_rank_scale).to(dtype), mask=a_mask)
    else:
        n = slab * ADAPTERS
        tl.store(part_ptr + split * n + a_offsets, acc, mask=a_mask)
        if ADAPTERS > 1:
            tl.store(part_ptr + split * n + slab + a_offsets, acc1, mask=a_mask)
        if ADAPTERS > 2:
            tl.store(part_ptr + split * n + 2 * slab + a_offsets, acc2, mask=a_mask)
        if _last_split(counter_ptr + tl.program_id(0), splits):
            total = _sum_parts(part_ptr, a_offsets, a_mask, n, splits)
            tl.store(da_ptr + a_offsets, (total * low_rank_scale).to(dtype), mask=a_mask)
            if ADAPTERS > 1:
                total = _sum_parts(part_ptr + slab, a_offsets, a_mask, n, splits)
                tl.store(da_ptr + slab + a_offsets, (total * low_rank_scale).to(dtype), mask=a_mask)
            if ADAPTERS > 2:
                total = _sum_parts(part_ptr + 2 * slab, a_offsets, a_mask, n, splits)
                tl.store(da_ptr + 2 * slab + a_offsets, (total * low_rank_scale).to(dtype), mask=a_mask)


def _rank_block(rank: int) -> int:
    return max(16, triton.next_power_of_2(rank))


def _launches(count: int) -> list[range]:
    """The adapters of each launch of the fused dropout's kernels over ``count`` adapters, in order."""
    return [range(first, min(first + _LAUNCH_ADAPTERS, count)) for first in range(0, count, _LAUNCH_ADAPTERS)]


def _launch_slots(items: Sequence, launched: range) -> list:
    """``items`` of a launch's adapters, its first standing in for the slots past them, which the kernels never read."""
    return [items[i] for i in launched] + [items[launched[0]]] * (_LAUNCH_ADAPTERS - len(launched))


def _launch_offsets(draws: Sequence[DropoutDraw], launched: range) -> list[int]:
    """The offset words of a launch's draws after its first, as the kernels take them, zeros past them."""
    pairs = [draws[i].offset_args() for i in launched[1:]] + [(0, 0)] * (_LAUNCH_ADAPTERS - len(launched))
    return [word for pair in pairs for word in pair]


def _tile_counters(device: torch.device, tiles: int) -> torch.Tensor:
    """The zeroed counters of a launch's ``tiles`` output tiles on ``device``, made by the first call there. Raises
    ``RuntimeError`` where that call is a CUDA graph's capture, which would make them in the graph's own memory, and
    ``ValueError`` past the counters made."""
    counters = _counters.get(device)
    if counters is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "The fused dropout's kernels count their splits on buffers made outside a CUDA graph's capture: run "
                "warm_lora_linear_kernels on the device before capturing them."
            )
        counters = _counters[device] = torch.zeros(_TILE_COUNTERS, device=device, dtype=torch.int32)
    if tiles > counters.numel():
        raise ValueError(
            f"A launch of the fused dropout's kernels over {tiles} tiles needs more than {counters.numel()}."
        )
    return counters


def _check_group(rank: int, lora_as: Sequence[torch.Tensor], draws: Sequence[DropoutDraw], name: str) -> None:
    draw = draws[0]
    shared = (draw.seed, draw.from_buffer, draw.threads, draw.threshold, draw.scale)
    if any(a.shape[0] != rank for a in lora_as) or any(
        d.buffer is not draw.buffer or (d.seed, d.from_buffer, d.threads, d.threshold, d.scale) != shared
        for d in draws
    ):
        raise ValueError(f"{name} takes adapters of one rank on draws of one rate from one generator state.")


def _dropout_down(
    rows: torch.Tensor,
    lora_as: Sequence[torch.Tensor],
    draws: Sequence[DropoutDraw],
    scale: float = 1.0,
    into: Sequence[torch.Tensor] | None = None,
) -> Sequence[torch.Tensor]:
    """``scale * dropout(rows) @ lora_a.T`` for each adapter of ``lora_as``, all of one rank, on its draw of ``draws``,
    all of one rate on ``rows``' generator state, the scale taken before the one rounding; as ``[adapters, rows,
    rank]``, or written into ``into``, one ``[rows, rank]`` view per adapter, row-major at one row stride and one
    distance apart. ``rows`` is row-major, its rows possibly apart by more than its width. Up to three adapters a launch,
    one each grid row. Raises ``ValueError`` on adapters of two ranks, or draws of two rates or generator states."""
    m, k = rows.shape
    count, rank = len(lora_as), lora_as[0].shape[0]
    _check_group(rank, lora_as, draws, "_dropout_down")
    draw = draws[0]
    tiles = triton.cdiv(k, _DOWN_BLOCK_K)
    span = triton.cdiv(tiles, _DOWN_SPLITS)
    splits = triton.cdiv(tiles, span)
    part = torch.empty(splits, count, m, rank, device=rows.device, dtype=torch.float32)
    down = into if into is not None else torch.empty(count, m, rank, device=rows.device, dtype=rows.dtype)
    out_linear, out_row = _out_strides(down, m, rank)
    row_tiles = triton.cdiv(m, _DOWN_BLOCK_M)
    counters = _tile_counters(rows.device, row_tiles * min(count, _LAUNCH_ADAPTERS))
    for launched in _launches(count):
        first = launched[0]
        launch(
            _dropout_down_kernel,
            (row_tiles, splits, len(launched)),
            rows,
            *_launch_slots(lora_as, launched),
            part,
            down[0],
            counters,
            m,
            k,
            rank,
            rows.stride(0),
            out_linear,
            out_row,
            span,
            count,
            first,
            draw.scale * scale,
            *draws[first].kernel_args(),
            *_launch_offsets(draws, launched),
            RANK=_rank_block(rank),
            BLOCK_M=_DOWN_BLOCK_M,
            BLOCK_K=_DOWN_BLOCK_K,
            num_warps=8,
        )
    return down


def _out_strides(outs: Sequence[torch.Tensor], m: int, rank: int) -> tuple[int, int]:
    """The distance from one adapter's output of :func:`_dropout_down` to the next and their row stride, in elements:
    ``[m, rank]`` views, row-major at one row stride, each the same distance past the one before. Raises ``ValueError``
    on any other layout."""
    first = outs[0]
    row = first.stride(0) if first.dim() == 2 else -1
    gaps = {(b.data_ptr() - a.data_ptr()) // first.element_size() for a, b in zip(outs, outs[1:], strict=False)}
    if (
        any(out.shape != (m, rank) or out.stride() != (row, 1) or out.dtype != first.dtype for out in outs)
        or row < rank
        or len(gaps) > 1
        or (gaps and next(iter(gaps)) <= 0)
    ):
        raise ValueError(
            f"_dropout_down writes [{m}, {rank}] row-major views at one row stride, each the same distance past the one "
            f"before; got shapes {[tuple(out.shape) for out in outs]} and strides {[out.stride() for out in outs]}."
        )
    return (next(iter(gaps)) if gaps else 0), row


def _grad_splits(m: int, k: int) -> int:
    """Row splits of the fused backward, the fastest of 1 to 16 on an H100 at the reference row's input widths, 4,096,
    6,656 and 19,968, over 1,024 to 8,192 rows: four on a narrow input, two on a short batch or a wide input under
    4,096 rows, five otherwise."""
    if k <= 4096:
        return 4
    return 2 if m <= 1024 or (k > 16384 and m < 4096) else 5


def _grad_launch(m: int, k: int, adapters: int) -> tuple[int, int, int, int]:
    """Row tile, column tile, warps and row splits of a launch of the fused backward over ``adapters`` adapters of an
    input ``m`` rows ``k`` wide. One adapter takes 64 x 64 tiles on eight warps and :func:`_grad_splits`. Each adapter of
    a launch holds its A tile and the sums of its gradient in registers, so two adapters take 32-row tiles and three
    32-column tiles, on four warps, split once or twice up to 1,024 rows and five times above: the fastest of tiles 32
    to 128 rows or columns, four or eight warps and 1 to 8 splits on an H100, timed by CUDA graph replay at the
    reference row's 6,656-wide input over 1,024 to 8,192 rows."""
    if adapters == 1:
        return 64, 64, 8, _grad_splits(m, k)
    if adapters == 2:
        return 32, 64, 4, 2 if m <= 1024 else 5
    return 64, 32, 4, 1 if m <= 1024 else 5


def _dropout_grads(
    gs: Sequence[torch.Tensor],
    lora_as: Sequence[torch.Tensor],
    rows: torch.Tensor,
    draws: Sequence[DropoutDraw],
    scale: float,
    into: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The low-rank terms' input gradient, ``dropout'(scale * g @ lora_a)`` of each adapter's ``g`` and ``lora_a`` on
    its draw of ``draws``, added in place to ``into`` where given, each term rounded and added in turn; and the A
    gradients ``scale * g.T @ dropout(rows)`` as ``[adapters, rank, k]``, on each draw's mask drawn again. The adapters
    share a rank, and the draws a rate and ``rows``' generator state; up to three adapters a launch. ``rows``, ``into``
    and the ``gs`` are row-major, each tensor's rows possibly apart by more than its width, the ``gs`` all alike.
    Raises ``ValueError`` on adapters of two ranks, draws of two rates or generator states, or ``gs`` laid out apart."""
    m, k = rows.shape
    count, rank = len(lora_as), lora_as[0].shape[0]
    _check_group(rank, lora_as, draws, "_dropout_grads")
    if any(g.stride() != gs[0].stride() or g.stride(1) != 1 for g in gs):
        raise ValueError(f"_dropout_grads takes row-major gs at one row stride, not {[g.stride() for g in gs]}.")
    dx = torch.empty(m, k, device=rows.device, dtype=rows.dtype) if into is None else into
    da = torch.empty(count, rank, k, device=rows.device, dtype=rows.dtype)
    for launched in _launches(count):
        first = launched[0]
        block_m, block_n, warps, splits = _grad_launch(m, k, len(launched))
        row_tiles = triton.cdiv(m, block_m)
        span = triton.cdiv(row_tiles, splits)
        splits = triton.cdiv(row_tiles, span)
        part = torch.empty(splits, len(launched), rank, k, device=rows.device, dtype=torch.float32)
        col_tiles = triton.cdiv(k, block_n)
        launch(
            _dropout_grad_kernel,
            (col_tiles, splits),
            *_launch_slots(gs, launched),
            *_launch_slots(lora_as, launched),
            rows,
            dx,
            part,
            da[first],
            _tile_counters(rows.device, col_tiles),
            m,
            k,
            rank,
            gs[0].stride(0),
            rows.stride(0),
            dx.stride(0),
            span,
            scale,
            draws[first].scale,
            *draws[first].kernel_args(),
            *_launch_offsets(draws, launched),
            RANK=_rank_block(rank),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            ACCUMULATE=into is not None or first > 0,
            ADAPTERS=len(launched),
            num_warps=warps,
        )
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
                    known = projection_product(rows, weight.t())
                else:
                    known = projection_product(
                        rows, weight.t(), torch.nn.functional.linear(downs[index], lora_b), scaling
                    )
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
        count = len(ctx.rates)
        dx = None
        flat, das, dbs = [None] * count, [None] * count, [None] * count
        # Adapters whose dropout's backward the fused kernel runs, by rank, rate and scale: one launch takes each group.
        pending: dict[tuple, list[tuple[int, torch.Tensor]]] = {}
        for index, ((scaling, dropout_p), (_, lora_a, lora_b), draw) in enumerate(
            zip(ctx.rates, ctx.weights, ctx.draws, strict=True)
        ):
            if grads[index] is None:
                continue
            grad = grads[index].reshape(-1, grads[index].shape[-1])
            flat[index] = grad if grad.stride(-1) == 1 else grad.contiguous()
            if lora_a is None:
                continue
            first = 2 + index * _PER_LINEAR
            needs_da, needs_db = ctx.needs_input_grad[first + 1 : first + 3]
            source, mask, down = saved[3 * index : 3 * index + 3]
            through_b = torch.mm(flat[index], lora_b)
            if draw is not None and (needs_dx or needs_da):
                pending.setdefault((lora_a.shape[0], dropout_p, scaling), []).append((index, through_b))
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
                    das[index] = torch.addmm(lora_a, through_b.t(), source, beta=0, alpha=scaling)
            if needs_db:
                dbs[index] = torch.addmm(lora_b, flat[index].t(), down, beta=0, alpha=scaling)
        for (_, _, scaling), members in pending.items():
            indices = [index for index, _ in members]
            # Into the sum of the input gradients so far, which stays None without needs_dx.
            low_rank_dx, group_das = _dropout_grads(
                [through_b for _, through_b in members],
                [ctx.weights[index][1] for index in indices],
                saved[3 * indices[0]],
                [ctx.draws[index] for index in indices],
                scaling,
                dx,
            )
            dx = low_rank_dx if needs_dx else None
            del low_rank_dx
            for index, da in zip(indices, group_das, strict=True):
                das[index] = da if ctx.needs_input_grad[3 + index * _PER_LINEAR] else None
        if needs_dx:
            for grad, (weight, _, _) in zip(flat, ctx.weights, strict=True):
                if grad is not None:
                    dx = projection_product(grad, weight, dx)
        weight_grads = [grad for index in range(count) for grad in (None, das[index], dbs[index], None, None)]
        return None if dx is None else dx.view(ctx.shape), None, *weight_grads


def uses_lora_fold() -> bool:
    """Read per call: ``HALO_LORA_FOLD=0`` keeps the LoRA B products of a gate and up pair and of a lone projection
    apart from their base GEMMs."""
    return env_flag("HALO_LORA_FOLD", True)


def fold_window(weight: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """The buffer a folded base weight is a column window of, ``[out, in + rank]`` row-major over the weight's whole
    storage, and the column the window starts at; ``None`` for a weight laid out any other way."""
    if weight.dim() != 2 or weight.stride(1) != 1:
        return None
    rows, cols = weight.shape
    width, column = weight.stride(0), weight.storage_offset()
    nbytes = weight.untyped_storage().nbytes()
    if width <= cols or column + cols > width or nbytes != rows * width * weight.element_size():
        return None
    return torch.as_strided(weight.data, (rows, width), (width, 1), 0), column


def _foldable(p: torch.nn.Parameter) -> bool:
    """A whole contiguous frozen CUDA weight with a storage of its own, which the fold can lay out."""
    return (
        p.is_cuda
        and p.dim() == 2
        and not p.requires_grad
        and p.is_contiguous()
        and p.storage_offset() == 0
        and p.untyped_storage().nbytes() == p.nbytes
    )


def _lay_out(p: torch.nn.Parameter, rank: int, column: int) -> None:
    out, width = p.shape
    buffer = torch.zeros(out, width + rank, device=p.device, dtype=p.dtype)
    buffer[:, column : column + width].copy_(p.data)
    p.data = buffer[:, column : column + width]


def fold_base_weights(gate: torch.nn.Parameter, up: torch.nn.Parameter, rank: int) -> bool:
    """Lay out the frozen base weights of a gate and up pair, ``[out, in]`` each, for the fold: ``gate`` as the window
    past the first ``rank`` columns of an ``[out, in + rank]`` buffer and ``up`` as the window before its last
    ``rank``, the columns beside each left for its adapter's B, which each folded call copies in. Each keeps its shape
    and values. Returns whether it laid them out: both whole contiguous CUDA weights of one shape and dtype, each with
    a storage of its own."""
    if (
        gate.untyped_storage().data_ptr() == up.untyped_storage().data_ptr()
        or not (_foldable(gate) and _foldable(up))
        or up.shape != gate.shape
        or up.dtype != gate.dtype
    ):
        return False
    _lay_out(gate, rank, rank)
    _lay_out(up, rank, 0)
    return True


def fold_base_weight(weight: torch.nn.Parameter, rank: int) -> bool:
    """Lay out the frozen base weight of a lone LoRA projection, ``[out, in]``, for the fold: the window before the last
    ``rank`` columns of an ``[out, in + rank]`` buffer, the columns after it left for the adapter's B. It keeps its
    shape and values. Returns whether it laid it out: a whole contiguous CUDA weight with a storage of its own."""
    if not _foldable(weight):
        return False
    _lay_out(weight, rank, 0)
    return True


def _fold_rank(like: torch.Tensor, linears: Sequence[LinearWeights]) -> int | None:
    """The adapters' rank where the fold takes ``linears`` on an input shaped as ``like``: a gate and up pair laid out by
    :func:`fold_base_weights` or a lone projection laid out by :func:`fold_base_weight`, LoRA linears of one shape,
    rank, scale and rate in (0, 1), at a row count the fold runs faster at, on the fused dropout's kernels; ``None``
    otherwise."""
    count = len(linears)
    if count not in (1, 2) or not (uses_lora_fold() and uses_fused_dropout()) or like.dim() < 2:
        return None
    if any(linear.lora_a is None for linear in linears):
        return None
    first = linears[0]
    rank = first.lora_a.shape[0]
    out, width = first.weight.shape
    rows = like.numel() // width if width else 0
    windows = [fold_window(linear.weight) for linear in linears]
    if (
        like.shape[-1] != width
        or any(
            linear.weight.shape != first.weight.shape
            or linear.lora_a.shape[0] != rank
            or (linear.scaling, linear.dropout_p) != (first.scaling, first.dropout_p)
            or linear.lora_b.shape != (out, rank)
            or any(
                t.dtype != like.dtype or t.device != like.device for t in (linear.weight, linear.lora_a, linear.lora_b)
            )
            for linear in linears
        )
        or not 0.0 < first.dropout_p < 1.0
        or any(window is None or window[0].shape != (out, width + rank) for window in windows)
        or tuple(window[1] for window in windows) != _FOLD_COLUMNS[count](rank)
        or not supports_fused_dropout(rows, width, rank, like.dtype, like.device)
        or not folds_lora_at(rows, like.device, count)
    ):
        return None
    return rank


# Where each folded projection's base weight starts in its buffer: a pair's gate after its B and up before its own, a
# lone projection's before its B.
_FOLD_COLUMNS = {2: lambda rank: (rank, 0), 1: lambda rank: (0,)}


def folded_input(like: torch.Tensor, linears: Sequence[LinearWeights]) -> torch.Tensor | None:
    """Where :func:`shared_input_linears` folds ``linears`` on an input shaped as ``like``, an empty input of that shape
    laid out beside the columns the adapters' low-rank activations take, for the call before to write its output into:
    a pair's rows between them in an ``[rows, in + 2 * rank]`` buffer, a lone projection's before them in an
    ``[rows, in + rank]`` one; ``None`` where the fold does not take them."""
    rank = _fold_rank(like, linears)
    if rank is None:
        return None
    width, count = like.shape[-1], len(linears)
    buffer = torch.empty(*like.shape[:-1], width + count * rank, device=like.device, dtype=like.dtype)
    lead = rank if count == 2 else 0
    return buffer[..., lead : lead + width]


def _fold_rows(x: torch.Tensor, rank: int, count: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``x`` as ``[rows, in]`` and the buffer :func:`folded_input` laid it out in for ``count`` projections; ``None``
    where it sits any other way."""
    width = x.shape[-1] + count * rank
    lead = rank if count == 2 else 0
    try:
        rows = x.view(-1, x.shape[-1])
    except RuntimeError:
        return None
    start = rows.storage_offset() - lead
    nbytes = (start + rows.shape[0] * width) * x.element_size()
    if (
        rows.stride() != (width, 1)
        or start < 0
        or x.untyped_storage().nbytes() < nbytes
        or (rows.data_ptr() - lead * x.element_size()) % 16
    ):
        return None
    return rows, torch.as_strided(rows, (rows.shape[0], width), (width, 1), start)


class _Folded(torch.autograd.Function):
    """LoRA projections of :func:`shared_input_linears` with each B product folded into its base GEMM along the inner
    dimension: a gate and up pair on an input laid out as ``[s * low_gate | x | s * low_up]`` and weights as
    ``[B_gate | W_gate]`` and ``[W_up | B_up]``, or a lone projection on ``[x | s * low]`` and ``[W | B]``. Each output
    is one GEMM, with no product of the low-rank activation stored and read back: 6,720 inner columns for gate and up
    at the reference row's widths. The backward writes each product's input gradient into one buffer of the input's
    layout, a pair's ``grad_gate @ [B_gate | W_gate]`` over its first columns and ``grad_up @ [W_up | B_up]`` added
    over its last, which leaves each adapter's ``grad @ B`` in its low-rank columns and the base weights' input
    gradient beside them."""

    @staticmethod
    def forward(ctx, x, rank, rate, *tensors):
        scaling, dropout_p = rate
        count = len(tensors) // _PER_LINEAR
        shape = x.shape
        width = shape[-1]
        rows, padded = _fold_rows(x, rank, count)
        linears = [tensors[i * _PER_LINEAR : (i + 1) * _PER_LINEAR] for i in range(count)]
        for weight, _, _, known, low in linears:
            _check_known("output", known, (*shape[:-1], weight.shape[0]), x)
            _check_known("low-rank activation", low, (rows.shape[0], rank), x)
        given = [low for *_, low in linears]
        if any(low is None for low in given) and any(low is not None for low in given):
            raise ValueError("Folded LoRA projections take known low-rank activations for all of them or none.")
        # Upstream's order, on the contiguous input upstream's dropout takes.
        draws = [draw_dropout(rows, dropout_p, strided=True) for _ in range(count)]
        if any(draw is None for draw in draws):
            raise RuntimeError(
                "Folded LoRA projections could not draw their dropout, as during a CUDA graph capture outside "
                "drawing_into_graph. HALO_LORA_FOLD=0 keeps them unfolded."
            )
        if count == 2:
            slots = (padded[:, :rank], padded[:, width + rank :])
            inputs = (padded[:, : width + rank], padded[:, rank:])
        else:
            slots, inputs = (padded[:, width:],), (padded,)
        buffers = [fold_window(weight)[0] for weight, *_ in linears]
        # The optimizer steps B in place between calls: each call copies it beside the base weight its GEMM reads.
        for (_, _, b, _, _), buffer, column in zip(linears, buffers, _B_COLUMNS[count](width), strict=True):
            buffer[:, column : column + rank].copy_(b)
        if given[0] is None:
            _dropout_down(rows, [a for _, a, *_ in linears], draws, scaling, slots)
            lows = slots
        else:
            if any(known is None for *_, known, _ in linears):
                for slot, low in zip(slots, given, strict=True):
                    slot.copy_(low)
            lows = tuple(given)
        outs = [
            known if known is not None else projection_product(inputs_, buffer.t()).view(*shape[:-1], -1)
            for (_, _, _, known, _), inputs_, buffer in zip(linears, inputs, buffers, strict=True)
        ]
        ctx.save_for_backward(rows, *lows)
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks, and the buffers
        # found again from the base weights, which the recompute stash may point elsewhere in between.
        ctx.weights = tuple((weight, a, b) for weight, a, b, _, _ in linears)
        ctx.shape, ctx.rank, ctx.scaling, ctx.draws = shape, rank, scaling, draws
        ctx.mark_non_differentiable(*lows)
        ctx.set_materialize_grads(False)
        return (*outs, *lows)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        rows, *lows = ctx.saved_tensors
        count, rank, scaling = len(ctx.weights), ctx.rank, ctx.scaling
        m, width = rows.shape
        flat = []
        for grad, (weight, _, _) in zip(grads[:count], ctx.weights, strict=True):
            if grad is None:
                grad = torch.zeros(m, weight.shape[0], device=rows.device, dtype=rows.dtype)
            grad = grad.reshape(-1, grad.shape[-1])
            flat.append(grad if grad.stride(-1) == 1 else grad.contiguous())
        buffers = [fold_window(weight)[0] for weight, _, _ in ctx.weights]
        padded = torch.empty(m, width + count * rank, device=rows.device, dtype=rows.dtype)
        if count == 2:
            # Gate's product writes the first width + rank columns, up's adds over the last, the rank past gate's
            # zeroed.
            padded[:, width + rank :].zero_()
            projection_product(flat[0], buffers[0], padded[:, : width + rank], beta=0.0)
            projection_product(flat[1], buffers[1], padded[:, rank:], beta=1.0)
            gs, into = [padded[:, :rank], padded[:, width + rank :]], padded[:, rank : width + rank]
        else:
            projection_product(flat[0], buffers[0], padded, beta=0.0)
            gs, into = [padded[:, width:]], padded[:, :width]
        dx, das = _dropout_grads(gs, [a for _, a, _ in ctx.weights], rows, ctx.draws, scaling, into)
        # The low-rank activations hold the scale already.
        needs = ctx.needs_input_grad
        out = []
        for index, ((_, _, b), grad, low) in enumerate(zip(ctx.weights, flat, lows, strict=True)):
            first = 3 + index * _PER_LINEAR
            db = torch.addmm(b, grad.t(), low, beta=0) if needs[first + 2] else None
            out += [None, das[index] if needs[first + 1] else None, db, None, None]
        return dx.view(ctx.shape) if needs[0] else None, None, None, *out


# The column of each folded projection's buffer its B takes, for an input ``width`` wide: a pair's gate B first and up
# B after its weight, a lone projection's B after its weight.
_B_COLUMNS = {2: lambda width: (0, width), 1: lambda width: (width,)}


def shared_input_linears(
    x: torch.Tensor,
    linears: Sequence[LinearWeights],
    known: Sequence[torch.Tensor | None] | None = None,
    known_low_ranks: Sequence[torch.Tensor | None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Each of ``linears`` on ``x``, ``x @ weight.T + scaling * (dropout(x) @ lora_a.T) @ lora_b.T`` or, without an
    adapter, ``x @ weight.T``, in ``x``'s dtype, which every weight shares; and each LoRA linear's low-rank activation
    ``dropout(x) @ lora_a.T`` as ``[tokens, rank]``, ``None`` for a frozen one; a gate and up pair or a lone LoRA
    projection on an input :func:`folded_input` laid out runs folded, its low-rank activations times the scale. The
    dropouts draw in the order of ``linears``, and the input gradients of all of them sum in one buffer. ``known`` and
    ``known_low_ranks``, by linear, are those results of an earlier call on the same input at the same generator state,
    as a checkpoint's recompute makes: a linear given them returns them and computes only what its backward reads.
    Raises on a known result of another shape, dtype or device, a known low-rank activation for a frozen linear, or
    known low-rank activations on an input laid out for a fold that does not run, which may hold the scale."""
    count = len(linears)
    known = (None,) * count if known is None else known
    known_low_ranks = (None,) * count if known_low_ranks is None else known_low_ranks
    tensors = []
    for linear, given, given_low_rank in zip(linears, known, known_low_ranks, strict=True):
        if linear.lora_a is None and given_low_rank is not None:
            raise ValueError("shared_input_linears was given a known low-rank activation for a frozen linear.")
        tensors += (linear.weight, linear.lora_a, linear.lora_b, given, given_low_rank)
    rates = tuple((linear.scaling, linear.dropout_p) for linear in linears)
    rank = _fold_rank(x, linears)
    if (
        rank is not None
        and _fold_rows(x, rank, count) is not None
        and len({low_rank is None for low_rank in known_low_ranks}) == 1
    ):
        results = _Folded.apply(x, rank, rates[0], *tensors)
        return list(results[:count]), list(results[count:])
    if (
        count in (1, 2)
        and linears[0].lora_a is not None
        and _fold_rows(x, linears[0].lora_a.shape[0], count) is not None
    ):
        if any(low_rank is not None for low_rank in known_low_ranks):
            raise RuntimeError(
                "A recompute was given low-rank activations for LoRA projections whose input is laid out for a fold "
                "that does not take them: its forward may have folded them, scale and all. Something changed between "
                "the forward and its backward. HALO_LORA_FOLD=0 lays out nothing."
            )
        # Laid out for a fold that does not run: upstream's dropout takes the contiguous input the buffer stands for.
        x = x.contiguous()
    results = _SharedInputLinears.apply(x, rates, *tensors)
    made = iter(results[count:])
    return list(results[:count]), [None if linear.lora_a is None else next(made) for linear in linears]


def warm_lora_linear_kernels(device: torch.device, dtype: torch.dtype, in_features: int, rank: int) -> None:
    """Compile the dropout's kernels for inputs ``in_features`` wide under an adapter of ``rank``: the backward on
    torch's mask, and, where the call can rebuild the mask, the fused forward and backward, which make the device's
    tile counters before any CUDA graph captures them. Rank-local, and draws nothing from a generator."""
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
    # Adapters a launch takes together sit a row count's ranks apart, a distance the kernel specializes on: under a
    # rank that is no multiple of 16, an odd row count runs another binary.
    _dropout_down(torch.zeros(17, in_features, **options), [lora_a] * 2, [draw] * 2)
    # The fold's layouts: the input between a pair's low-rank activations or before a lone projection's, in one wider
    # buffer, and the adapters' input gradients read from and added into another.
    for count, lead in ((2, rank), (1, 0)):
        width = in_features + count * rank
        padded, grads = torch.zeros(16, width, **options), torch.zeros(16, width, **options)
        window = padded[:, lead : lead + in_features]
        edges = [slice(0, rank), slice(rank + in_features, width)] if count == 2 else [slice(in_features, width)]
        _dropout_down(window, [lora_a] * count, [draw] * count, 2.0, [padded[:, edge] for edge in edges])
        _dropout_grads(
            [grads[:, edge] for edge in edges],
            [lora_a] * count,
            window,
            [draw] * count,
            2.0,
            grads[:, lead : lead + in_features],
        )
    # Each count of adapters a launch takes, alone and adding into the input gradient of the linears before it.
    for adapters in range(1, _LAUNCH_ADAPTERS + 1):
        for into in (None, torch.zeros_like(rows)):
            _dropout_grads(
                [torch.zeros(16, rank, **options)] * adapters, [lora_a] * adapters, rows, [draw] * adapters, 2.0, into
            )
