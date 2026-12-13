"""Linears on one input, each ``x @ W.T + s * (dropout(x) @ A.T) @ B.T`` or its frozen first term, as one autograd
function over GEMMs, so their input gradients sum in one buffer. The dropout keeps the mask torch's would draw from the
same generator state, rebuilt from that state in the kernels that read it, so no dropped input or mask is stored between
the passes; each low-rank term accumulates in the epilogue of its full-width GEMM. Given its known output, a linear
computes only what its backward reads, and given its low-rank activation too, a LoRA linear computes nothing."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)
from triton.language.extra.cuda import gdc_wait

from halo.env import env_flag
from halo.kernels.dropout_mask import (
    DropoutDraw,
    draw_dropout,
    dropout_keep_bits,
    dropout_keep_mask,
    dropout_row_origin,
    dropout_state,
    dropout_word_keep,
    gluon_dropout_state,
    gluon_dropout_words,
    gluon_keep_byte,
    keep_bits,
    keeps_dropout_bits,
    stores_dropout_bits,
    supports_dropout_draw,
    supports_dropout_draw_now,
    take_kept_bits,
)
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gated_attention import sigmoid_gate
from halo.kernels.projection_gemm import folds_lora_at, projection_glu_product, projection_product
from halo.kernels.triton_launch import launch, waits_on_grid

# The row counts past which a launch of the fused backward or the fused dropout and A product takes other tiles; the
# warm-up compiles each range's.
_TILE_ROW_BOUNDS = (1024, 2048)
# The row count whose tiles _grad_launch picks in place of a call's own, set only while the warm-up compiles them.
_tile_rows: int | None = None
# The largest adapter rank the fused kernels hold in registers.
_MAX_FUSED_RANK = 128
# Elements of the splits' partial sums each program of _sum_splits_kernel adds.
_SUM_BLOCK = 1024
# A kernel's arguments from DropoutDraw.kernel_args that change from call to call, never specialized on.
_DRAW_ARGS = ("from_buffer", "seed_lo", "seed_hi", "offset_lo", "offset_hi", "threads", "threshold")
# The most adapters one launch of the dropout's forward or backward kernel takes: its A pointers.
_LAUNCH_ADAPTERS = 3
# The tensors _SharedInputLinears takes per linear after the input: its weight, A and B, and its known output and
# low-rank activation, each a tensor or None.
_PER_LINEAR = 5
# Inside writing_grads_into, the views it gave that no backward has taken, by the id of the tensor whose gradient each
# takes, with that tensor; None outside.
_grad_views: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None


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


@waits_on_grid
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
    gdc_wait()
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


@waits_on_grid
@triton.jit(do_not_specialize=["n", "splits", "scale", "inner", "outer", "out_linear", "out_row"])
def _sum_splits_kernel(part_ptr, out_ptr, n, splits, scale, inner, outer, out_linear, out_row, BLOCK: tl.constexpr):
    """``out = scale * (part[0] + part[1] + ...)`` over ``splits`` parts of ``n`` fp32 elements, added in split order.
    Each part is ``[linears, outer, inner]`` row-major; ``out`` holds each linear's ``[outer, inner]`` ``out_linear``
    elements past the one before, its rows ``out_row`` apart."""
    gdc_wait()
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = offsets < n
    total = tl.load(part_ptr + offsets, mask=in_range, other=0.0)
    for split in range(1, splits):
        total += tl.load(part_ptr + split.to(tl.int64) * n + offsets, mask=in_range, other=0.0)
    row = offsets // inner
    target = (row // outer) * out_linear + (row % outer) * out_row + offsets % inner
    tl.store(out_ptr + target, (total * scale).to(out_ptr.dtype.element_ty), mask=in_range)


@waits_on_grid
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
    bits_ptr,
    bits1_ptr,
    bits2_ptr,
    m,
    k,
    rank,
    x_row,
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
    STORE_BITS: tl.constexpr,
):
    """Partial sums of ``dropout(x) @ a.T`` times ``dropout_scale``, for ``x [m, k]``, its rows ``x_row`` apart, and
    ``a [rank, k]``, on the mask torch draws from the draw's state for a contiguous ``x``: over the column tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``, into ``part[split, linear]``,
    ``[m, rank]`` fp32 of ``[splits, linears, m, rank]``. Grid row ``program_id(2)`` takes linear
    ``first_linear + program_id(2)``, the adapter ``a_ptr``, ``a1_ptr`` or ``a2_ptr`` on a draw at its own offset. The
    keep scale multiplies each split's sum of the kept elements, not each element, so an fp16 element the scale would
    take past the format's range does not overflow as in torch's dropout. The product runs as ``a @ dropped.T``, so
    the masked tile is the operand read from shared memory. With ``STORE_BITS``, the adapter's mask also goes to
    ``bits_ptr``, ``bits1_ptr`` or ``bits2_ptr``, ``[m, k // 8]`` bytes of :func:`dropout_keep_bits`."""
    gdc_wait()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < m
    split = tl.program_id(1)
    if tl.program_id(2) == 1:
        a_ptr, bits_ptr, offset_lo, offset_hi = a1_ptr, bits1_ptr, offset1_lo, offset1_hi
    elif tl.program_id(2) == 2:
        a_ptr, bits_ptr, offset_lo, offset_hi = a2_ptr, bits2_ptr, offset2_lo, offset2_hi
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
        if STORE_BITS:
            keep, packed = dropout_keep_bits(
                thread0, passes, tile * (BLOCK_K // 8), threads, seed, counter, threshold, BLOCK_K // 8
            )
            vectors = tile * (BLOCK_K // 8) + tl.arange(0, BLOCK_K // 8)
            tl.store(
                bits_ptr + rows[:, None].to(tl.int64) * (k // 8) + vectors[None, :],
                packed,
                mask=row_ok[:, None] & (vectors < k // 8)[None, :],
            )
        else:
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


@gluon.jit
def _gluon_drop_words(x, byte):
    """``x``, 8-element bf16 vectors as ``[rows, vectors, 4]`` int32 words, with the elements whose bit of their
    vector's ``byte`` is clear times zero, which keeps a dropped inf or NaN's NaN as torch's dropout does. The low
    nibble times 0x10204080, or the high one times 0x01020408, puts bit ``i`` of it at bit ``8 * i + 7``; a byte
    permute copies that bit over a half, and the half comes from ``x`` or from ``x * 0`` through the mask."""
    spread = gl.expand_dims(byte, 2) + gl.full(x.shape, 0, gl.int32, x.type.layout)
    return gl.inline_asm_elementwise(
        """
        {
        .reg .b32 t0, t1, m, z, w;
        and.b32 t0, $8, 15;
        mul.lo.u32 t0, t0, 0x10204080;
        and.b32 t1, $8, 240;
        mul.lo.u32 t1, t1, 0x01020408;
        mov.b32 w, 0;
        prmt.b32 m, t0, 0, 0x9988;
        mul.rn.bf16x2 z, $4, w;
        lop3.b32 $0, $4, z, m, 0xE4;
        prmt.b32 m, t0, 0, 0xBBAA;
        mul.rn.bf16x2 z, $5, w;
        lop3.b32 $1, $5, z, m, 0xE4;
        prmt.b32 m, t1, 0, 0x9988;
        mul.rn.bf16x2 z, $6, w;
        lop3.b32 $2, $6, z, m, 0xE4;
        prmt.b32 m, t1, 0, 0xBBAA;
        mul.rn.bf16x2 z, $7, w;
        lop3.b32 $3, $7, z, m, 0xE4;
        }
        """,
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r",
        [x, spread],
        dtype=gl.int32,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _gluon_down_tile(acc, x_s, a_s, x_words, a_words, bits, row_ok, tile, start, passes, threads, seed, counter_lo,
                     counter_hi, limit, STORE_BITS: gl.constexpr, WORDS: gl.constexpr,
                     WORDS_SHARED: gl.constexpr):  # fmt: skip
    """One column tile of :func:`_dropout_down_gluon_kernel`: x's and A's words loaded, x's dropped elements zeroed
    in registers by the masks drawn there, both stored to the ring slot ``x_s``, ``a_s``, then, once every thread's
    stores are in and the MMA before has retired, the slot's MMA issued. A vector's Philox thread is ``start`` plus
    the vectors of the tiles before, less ``threads`` where that reaches it, which also moves its row's pass
    ``passes`` on by one: a row wraps at most once. Drawing from that, not from per-row counters held across the loop,
    ran faster."""
    BLOCK_M: gl.constexpr = x_s.shape[0]
    BLOCK_K: gl.constexpr = x_s.shape[1]
    RANK: gl.constexpr = a_s.shape[0]
    x = gl.load(x_words + tile * (BLOCK_K // 2))
    a = gl.load(a_words + tile * (BLOCK_K // 2))
    first = tile * (BLOCK_K // 8)
    thread = start + first
    wrapped = thread >= threads
    thread = gl.where(wrapped, thread - threads, thread).to(gl.uint32)
    c0 = counter_lo + ((passes + wrapped.to(gl.int32)) * 2).to(gl.uint32)
    c1 = counter_hi + (c0 < counter_lo).to(gl.uint32)
    d0 = c0 + 1
    byte = gluon_keep_byte(seed, c0, c1, d0, c1 + (d0 < c0).to(gl.uint32), thread, limit)
    dropped = gl.convert_layout(gl.reshape(_gluon_drop_words(x, byte), [BLOCK_M, BLOCK_K // 2]), WORDS)
    x_s._reinterpret(gl.int32, [BLOCK_M, BLOCK_K // 2], WORDS_SHARED).store(dropped)
    a_s._reinterpret(gl.int32, [RANK, BLOCK_K // 2], WORDS_SHARED).store(a)
    if STORE_BITS:
        gl.store(bits + first, byte.to(gl.uint8), mask=row_ok)
    fence_async_shared()
    acc = warpgroup_mma_wait(0, deps=[acc])
    gl.barrier()
    return warpgroup_mma(a_s, x_s.permute((1, 0)), acc, is_async=True)


@waits_on_grid
@gluon.jit(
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
def _dropout_down_gluon_kernel(
    x_ptr,
    a_ptr,
    a1_ptr,
    a2_ptr,
    part_ptr,
    bits_ptr,
    bits1_ptr,
    bits2_ptr,
    m,
    k,
    rank,
    x_row,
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
    BLOCK_M: gl.constexpr,
    STORE_BITS: gl.constexpr,
):
    """:func:`_dropout_down_kernel` on Hopper at rank 64 in bf16 on 64-column tiles, with the same sums in the same
    order and the same bits. A thread draws whole 8-element vectors of x and zeroes their dropped elements in
    registers, where the Triton kernel draws tiles of keep flags and interleaves them. Tiles alternate between two
    shared slots, and a tile's MMA runs while the threads draw the next. The loop runs whole pairs of tiles and an odd
    last tile after it, so Triton's shared-memory barrier analysis sees each slot's last MMA retired at the barrier
    before its next stores and adds no barrier of its own: one barrier a tile. Rows past ``m`` read row ``m - 1``;
    their sums and bits are never stored."""
    gdc_wait()
    RANK: gl.constexpr = 64
    BLOCK_K: gl.constexpr = 64
    WARPS: gl.constexpr = gl.num_warps()
    VECTORS: gl.constexpr = BLOCK_K // 8
    MMA: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, WARPS // 4], instr_shape=[16, BLOCK_M // (WARPS // 4), 16]
    )
    # Each thread holds one vector's four words of each of its rows, then one word quad of the tile's rows.
    VECTOR_WORDS: gl.constexpr = gl.BlockedLayout([1, 1, 4], [32 // VECTORS, VECTORS, 1], [WARPS, 1, 1], [2, 1, 0])
    WORDS: gl.constexpr = gl.BlockedLayout([1, 4], [32 // VECTORS, VECTORS], [WARPS, 1], [1, 0])
    WORDS_SHARED: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
    VECTOR: gl.constexpr = gl.SliceLayout(2, VECTOR_WORDS)
    lin = gl.program_id(2)
    if lin == 1:
        a_ptr, bits_ptr, offset_lo, offset_hi = a1_ptr, bits1_ptr, offset1_lo, offset1_hi
    elif lin == 2:
        a_ptr, bits_ptr, offset_lo, offset_hi = a2_ptr, bits2_ptr, offset2_lo, offset2_hi
    seed, counter = gluon_dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    row0 = gl.program_id(0) * BLOCK_M
    split = gl.program_id(1)
    rows = gl.expand_dims(row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, VECTOR)), 1)
    vectors = gl.expand_dims(gl.arange(0, VECTORS, layout=gl.SliceLayout(0, VECTOR)), 0)
    first_vector = rows * (k // 8)
    passes = first_vector // threads
    start = first_vector - passes * threads + vectors
    counter_lo = (counter & 0xFFFFFFFF).to(gl.uint32)
    counter_hi = ((counter >> 32) & 0xFFFFFFFF).to(gl.uint32)
    words = gl.expand_dims(gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, VECTOR_WORDS))), 0)
    x_words = (
        x_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
        + gl.expand_dims(gl.minimum(rows, m - 1).to(gl.int64) * (x_row // 2) + vectors * 4, 2)
        + gl.expand_dims(words, 1)
    )
    a_words = (
        a_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
        + gl.expand_dims(gl.arange(0, RANK, layout=gl.SliceLayout(1, WORDS)) * (k // 2), 1)
        + gl.expand_dims(gl.arange(0, BLOCK_K // 2, layout=gl.SliceLayout(0, WORDS)), 0)
    )
    bits = bits_ptr + rows.to(gl.int64) * (k // 8) + vectors
    row_ok = rows < m
    X_SHARED: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.bfloat16)
    A_SHARED: gl.constexpr = gl.NVMMASharedLayout.get_default_for([RANK, BLOCK_K], gl.bfloat16)
    x_s0 = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BLOCK_K], X_SHARED)
    x_s1 = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BLOCK_K], X_SHARED)
    a_s0 = gl.allocate_shared_memory(gl.bfloat16, [RANK, BLOCK_K], A_SHARED)
    a_s1 = gl.allocate_shared_memory(gl.bfloat16, [RANK, BLOCK_K], A_SHARED)
    limit = threshold.to(gl.uint32)
    first = split * span_tiles
    last = gl.minimum(first + span_tiles, gl.cdiv(k, BLOCK_K))
    acc = warpgroup_mma_init(gl.zeros([RANK, BLOCK_M], gl.float32, MMA))
    for pair in range(0, (last - first) // 2):
        tile = first + 2 * pair
        acc = _gluon_down_tile(acc, x_s0, a_s0, x_words, a_words, bits, row_ok, tile, start, passes, threads, seed,
                               counter_lo, counter_hi, limit, STORE_BITS, WORDS, WORDS_SHARED)  # fmt: skip
        acc = _gluon_down_tile(acc, x_s1, a_s1, x_words, a_words, bits, row_ok, tile + 1, start, passes, threads, seed,
                               counter_lo, counter_hi, limit, STORE_BITS, WORDS, WORDS_SHARED)  # fmt: skip
    if (last - first) % 2 == 1:
        acc = _gluon_down_tile(acc, x_s0, a_s0, x_words, a_words, bits, row_ok, last - 1, start, passes, threads, seed,
                               counter_lo, counter_hi, limit, STORE_BITS, WORDS, WORDS_SHARED)  # fmt: skip
    acc = warpgroup_mma_wait(0, deps=[acc])
    ranks = gl.arange(0, RANK, layout=gl.SliceLayout(1, MMA))
    rows_out = row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, MMA))
    linear = (split * linears + first_linear + lin).to(gl.int64)
    gl.store(
        part_ptr + (linear * m + gl.expand_dims(rows_out, 0)) * rank + gl.expand_dims(ranks, 1),
        acc * dropout_scale,
        mask=gl.expand_dims(rows_out < m, 0),
    )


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


@waits_on_grid
@triton.jit(
    do_not_specialize=[
        "m",
        "span_tiles",
        "splits",
        "da_ptr",
        "da1_ptr",
        "da2_ptr",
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
    da1_ptr,
    da2_ptr,
    words_ptr,
    words1_ptr,
    words2_ptr,
    m,
    k,
    rank,
    g_row,
    x_row,
    dx_row,
    span_tiles,
    splits,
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
    MASK_BITS: tl.constexpr,
):
    """Over column tile ``program_id(0)`` of the dropout's input ``x [m, k]``, whose rows, ``dx``'s and each ``g``'s
    sit ``x_row``, ``dx_row`` and ``g_row`` apart, and the row tiles
    ``[split * span_tiles, (split + 1) * span_tiles)`` of split ``program_id(1)``, for each of ``ADAPTERS`` adapters,
    ``g [m, rank]`` and ``a [rank, k]`` from ``g_ptr``, ``g1_ptr``, ``g2_ptr`` and ``a_ptr``, ``a1_ptr``, ``a2_ptr``
    on a draw at its own offset: ``dx = dropout'(low_rank_scale * g @ a)``, each adapter's term rounded and added in
    turn to what ``dx`` holds with ``ACCUMULATE``, as one launch an adapter adds them; and the partial sum
    ``g.T @ dropout(x)`` into ``part[split, adapter]``, ``[rank, k]`` fp32 of ``[splits, ADAPTERS, rank, k]``, on the
    forward's mask drawn again from its state; a launch of one split of ``splits`` rounds its sums times
    ``low_rank_scale`` into each adapter's ``da [rank, k]``, at ``da_ptr``, ``da1_ptr`` and ``da2_ptr``, itself. With
    ``MASK_BITS``, each adapter's mask is read from the bits its forward stored, as ``[m, k // BLOCK_N]`` words at
    ``words_ptr``, ``words1_ptr`` and ``words2_ptr``, in place of drawn again."""
    gdc_wait()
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
        if MASK_BITS:
            keep = dropout_word_keep(words_ptr, rows, row_ok, k // BLOCK_N, BLOCK_N)
        else:
            keep = dropout_keep_mask(thread0, passes, group, threads, seed, counter, threshold, BLOCK_N // 8)
        dropped, factor = _adapter_input_grad(g, a, keep, low_rank_scale, dropout_scale, dtype)
        if ACCUMULATE:
            # Rounded as torch adds the term's own gradient to the sum: each rounded first.
            held = tl.load(dx_ptr + offsets, mask=in_tile, other=0.0).to(tl.float32)
            dropped = (held + dropped.to(tl.float32)).to(dtype)
        acc = _adapter_a_grad(g, x, factor, acc, dtype)
        if ADAPTERS > 1:
            g1 = tl.load(g1_ptr + g_offsets, mask=g_mask, other=0.0)
            if MASK_BITS:
                keep1 = dropout_word_keep(words1_ptr, rows, row_ok, k // BLOCK_N, BLOCK_N)
            else:
                keep1 = dropout_keep_mask(thread0, passes, group, threads, seed, counter1, threshold, BLOCK_N // 8)
            term1, factor1 = _adapter_input_grad(g1, a1, keep1, low_rank_scale, dropout_scale, dtype)
            dropped = (dropped.to(tl.float32) + term1.to(tl.float32)).to(dtype)
            acc1 = _adapter_a_grad(g1, x, factor1, acc1, dtype)
        if ADAPTERS > 2:
            g2 = tl.load(g2_ptr + g_offsets, mask=g_mask, other=0.0)
            if MASK_BITS:
                keep2 = dropout_word_keep(words2_ptr, rows, row_ok, k // BLOCK_N, BLOCK_N)
            else:
                keep2 = dropout_keep_mask(thread0, passes, group, threads, seed, counter2, threshold, BLOCK_N // 8)
            term2, factor2 = _adapter_input_grad(g2, a2, keep2, low_rank_scale, dropout_scale, dtype)
            dropped = (dropped.to(tl.float32) + term2.to(tl.float32)).to(dtype)
            acc2 = _adapter_a_grad(g2, x, factor2, acc2, dtype)
        tl.store(dx_ptr + offsets, dropped, mask=in_tile)
    if splits == 1:
        tile_offsets = ranks[:, None] * k + cols[None, :]
        da_dtype = da_ptr.dtype.element_ty
        tl.store(da_ptr + tile_offsets, (acc * low_rank_scale).to(da_dtype), mask=a_mask)
        if ADAPTERS > 1:
            tl.store(da1_ptr + tile_offsets, (acc1 * low_rank_scale).to(da_dtype), mask=a_mask)
        if ADAPTERS > 2:
            tl.store(da2_ptr + tile_offsets, (acc2 * low_rank_scale).to(da_dtype), mask=a_mask)
    else:
        linear = (split * ADAPTERS).to(tl.int64)
        tl.store(part_ptr + (linear * rank + ranks[:, None]) * k + cols[None, :], acc, mask=a_mask)
        if ADAPTERS > 1:
            tl.store(part_ptr + ((linear + 1) * rank + ranks[:, None]) * k + cols[None, :], acc1, mask=a_mask)
        if ADAPTERS > 2:
            tl.store(part_ptr + ((linear + 2) * rank + ranks[:, None]) * k + cols[None, :], acc2, mask=a_mask)


@waits_on_grid
@triton.jit(do_not_specialize=["m", "span_tiles", "splits", "da_ptr", "low_rank_scale", "dropout_scale", *_DRAW_ARGS])
def _glu_dropout_grad_kernel(
    g_ptr,
    a_ptr,
    gate_ptr,
    up_ptr,
    dh_ptr,
    dgate_ptr,
    dup_ptr,
    part_ptr,
    da_ptr,
    words_ptr,
    m,
    k,
    rank,
    g_row,
    gate_row,
    up_row,
    dh_row,
    dgate_row,
    dup_row,
    span_tiles,
    splits,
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
    MASK_BITS: tl.constexpr,
    GATE: tl.constexpr,
):
    """:func:`_dropout_grad_kernel` of one adapter whose input is the SiLU GLU of ``gate`` and ``up`` ``[m, k]``,
    made on each tile from them in the instructions of fused_glu's kernel, as that kernel stores it; its input gradient
    added to the base product's ``dh`` and rounded as that kernel adds it with ``ACCUMULATE``, and the GLU's backward
    taken on the sum in the instructions of fused_glu's kernel, into ``dgate`` and ``dup``. Each tensor's rows sit its
    own ``*_row`` apart. With ``MASK_BITS`` the mask is read from the words its forward stored, as that kernel reads
    them. With ``GATE`` the input is gated_attention's sigmoid gate ``gate * sigmoid(up)`` in place of the GLU, made
    and its backward taken as that module's kernels round them, into ``dgate`` and ``dup``."""
    gdc_wait()
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_ok = cols < k
    split = tl.program_id(1)
    ranks = tl.arange(0, RANK)
    rank_ok = ranks < rank
    a_mask = rank_ok[:, None] & col_ok[None, :]
    seed, counter = dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    a = tl.load(a_ptr + ranks[:, None] * k + cols[None, :], mask=a_mask, other=0.0)
    acc = tl.zeros((RANK, BLOCK_N), dtype=tl.float32)
    dtype = dh_ptr.dtype.element_ty
    group = tl.program_id(0) * (BLOCK_N // 8)
    first = split * span_tiles
    for tile in tl.range(first, tl.minimum(first + span_tiles, tl.cdiv(m, BLOCK_M)), num_stages=3):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = rows < m
        lines = rows[:, None].to(tl.int64)
        in_tile = row_ok[:, None] & col_ok[None, :]
        gate = tl.load(gate_ptr + lines * gate_row + cols[None, :], mask=in_tile, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + lines * up_row + cols[None, :], mask=in_tile, other=0.0).to(tl.float32)
        if GATE:
            # gated_attention's kernels round the sigmoid of the gate, here up, and the gated input.
            sigmoid = tl.sigmoid(up).to(dtype).to(tl.float32)
            x = (gate * sigmoid).to(dtype)
        else:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            x = (activated * up).to(dtype)
        thread0, passes = dropout_row_origin(rows, k, threads)
        g = tl.load(g_ptr + lines * g_row + ranks[None, :], mask=row_ok[:, None] & rank_ok[None, :], other=0.0)
        if MASK_BITS:
            keep = dropout_word_keep(words_ptr, rows, row_ok, k // BLOCK_N, BLOCK_N)
        else:
            keep = dropout_keep_mask(thread0, passes, group, threads, seed, counter, threshold, BLOCK_N // 8)
        dropped, factor = _adapter_input_grad(g, a, keep, low_rank_scale, dropout_scale, dtype)
        held = tl.load(dh_ptr + lines * dh_row + cols[None, :], mask=in_tile, other=0.0).to(tl.float32)
        dout = (held + dropped.to(tl.float32)).to(dtype).to(tl.float32)
        acc = _adapter_a_grad(g, x, factor, acc, dtype)
        if GATE:
            # torch's sigmoid backward runs each of its three ops in the input's dtype, as gated_attention's does.
            dgate = dout * sigmoid
            dgated = (dout * gate).to(dtype).to(tl.float32)
            dup = (dgated * (1.0 - sigmoid).to(dtype).to(tl.float32)).to(dtype).to(tl.float32) * sigmoid
        else:
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        tl.store(dgate_ptr + lines * dgate_row + cols[None, :], dgate, mask=in_tile)
        tl.store(dup_ptr + lines * dup_row + cols[None, :], dup, mask=in_tile)
    if splits == 1:
        tl.store(
            da_ptr + ranks[:, None] * k + cols[None, :],
            (acc * low_rank_scale).to(da_ptr.dtype.element_ty),
            mask=a_mask,
        )
    else:
        tl.store(part_ptr + (split.to(tl.int64) * rank + ranks[:, None]) * k + cols[None, :], acc, mask=a_mask)


@gluon.jit
def _gluon_issue_tile(
    stage,
    tile,
    last,
    m,
    g_row,
    x_row,
    dx_row,
    cols_t,
    ranks_g,
    x_ptr,
    dx_ptr,
    g_ptr,
    g1_ptr,
    g2_ptr,
    x_s,
    held_s,
    g_s,
    g1_s,
    g2_s,
    BLOCK_M: gl.constexpr,
    ACCUMULATE: gl.constexpr,
    ADAPTERS: gl.constexpr,
    TILE_L: gl.constexpr,
    G_L: gl.constexpr,
):
    """Copies row tile ``tile``'s x, held dx and ``g`` into ring slot ``stage``, nothing at or past tile ``last`` and no
    row past ``m``, as one commit group."""
    row0 = tile * BLOCK_M
    live = tile < last
    rows_t = row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, TILE_L))
    ok_t = gl.expand_dims((rows_t < m) & live, 1)
    rows_t = gl.expand_dims(rows_t.to(gl.int64), 1)
    async_copy.async_copy_global_to_shared(x_s.index(stage), x_ptr + rows_t * x_row + cols_t, mask=ok_t)
    if ACCUMULATE:
        async_copy.async_copy_global_to_shared(held_s.index(stage), dx_ptr + rows_t * dx_row + cols_t, mask=ok_t)
    rows_g = row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, G_L))
    ok_g = gl.expand_dims((rows_g < m) & live, 1)
    g_offsets = gl.expand_dims(rows_g.to(gl.int64), 1) * g_row + ranks_g
    async_copy.async_copy_global_to_shared(g_s.index(stage), g_ptr + g_offsets, mask=ok_g)
    if ADAPTERS > 1:
        async_copy.async_copy_global_to_shared(g1_s.index(stage), g1_ptr + g_offsets, mask=ok_g)
    if ADAPTERS > 2:
        async_copy.async_copy_global_to_shared(g2_s.index(stage), g2_ptr + g_offsets, mask=ok_g)
    async_copy.commit_group()


@gluon.jit
def _gluon_stored_word(
    words_ptr, row0, m, k, col_tile, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, MMA: gl.constexpr
):
    """Each row's mask word of row tile ``row0``'s column tile ``col_tile`` as its forward stored it, ``k // BLOCK_N``
    words a row, in the MMA layout's row slice."""
    rows = row0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, MMA))
    return gl.load(words_ptr + rows.to(gl.int64) * (k // BLOCK_N) + col_tile, mask=rows < m, other=0)


@gluon.jit
def _gluon_factor(
    word,
    row0,
    k,
    col_tile,
    threads,
    seed,
    counter,
    threshold,
    shifts,
    dropout_scale,
    MASK_BITS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    V_L: gl.constexpr,
    MMA: gl.constexpr,
):
    """The dropout's backward factor of each element of row tile ``row0``'s column tile ``col_tile``, in the MMA
    layout, from each row's mask word: with ``MASK_BITS``, ``word``, as :func:`_gluon_stored_word` loads it; else
    drawn again."""
    if not MASK_BITS:
        word = gl.convert_layout(
            gluon_dropout_words(row0, k, col_tile, threads, seed, counter, threshold, BLOCK_M, BLOCK_N, V_L),
            gl.SliceLayout(1, MMA),
        )
    return gl.where(((gl.expand_dims(word, 1) >> shifts) & 1) != 0, dropout_scale, 0.0)


@waits_on_grid
@gluon.jit(
    do_not_specialize=[
        "m",
        "span_tiles",
        "splits",
        "da_ptr",
        "da1_ptr",
        "da2_ptr",
        "low_rank_scale",
        "dropout_scale",
        *_DRAW_ARGS,
        "offset1_lo",
        "offset1_hi",
        "offset2_lo",
        "offset2_hi",
    ]
)
def _dropout_grad_gluon_kernel(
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
    da1_ptr,
    da2_ptr,
    words_ptr,
    words1_ptr,
    words2_ptr,
    m,
    k,
    rank,
    g_row,
    x_row,
    dx_row,
    span_tiles,
    splits,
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
    RANK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    ACCUMULATE: gl.constexpr,
    ADAPTERS: gl.constexpr,
    STAGES: gl.constexpr,
    MASK_BITS: gl.constexpr,
):
    """:func:`_dropout_grad_kernel` on Hopper's asynchronous copies and MMAs: its arguments, ``BLOCK_M`` and ``RANK``
    64, the same sums in the same order. Each row tile's inputs come through a ring of ``STAGES`` shared buffers, and
    its MMAs run while the threads make its masks: the input gradient's products while they draw them, or read the
    words loaded as the tile starts, the A gradients' while they round and store the input gradient, where the Triton
    kernel waits for each MMA."""
    gdc_wait()
    gl.static_assert(BLOCK_M == 64)
    gl.static_assert(RANK == 64)
    gl.static_assert(STAGES >= 2)
    WARPS: gl.constexpr = gl.num_warps()
    WORD: gl.constexpr = gl.int64 if BLOCK_N == 64 else gl.int32
    MMA: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, WARPS // 4], instr_shape=[16, BLOCK_N // (WARPS // 4), 16]
    )
    TILE_L: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (BLOCK_N // 8), BLOCK_N // 8], [WARPS, 1], [1, 0])
    G_L: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (RANK // 8), RANK // 8], [WARPS, 1], [1, 0])
    # One row's 8-element vectors of the column tile over four threads.
    V_L: gl.constexpr = gl.BlockedLayout([1, BLOCK_N // 32], [8, 4], [WARPS, 1], [1, 0])
    T_SH: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.bfloat16)
    G_SH: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, RANK], gl.bfloat16)
    A_SH: gl.constexpr = gl.NVMMASharedLayout.get_default_for([RANK, BLOCK_N], gl.bfloat16)
    col_tile = gl.program_id(0)
    split = gl.program_id(1)
    dtype = dx_ptr.dtype.element_ty
    col0 = col_tile * BLOCK_N
    seed, counter = gluon_dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    counter1, counter2 = counter, counter
    if ADAPTERS > 1:
        _, counter1 = gluon_dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset1_lo, offset1_hi)
    if ADAPTERS > 2:
        _, counter2 = gluon_dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset2_lo, offset2_hi)
    ranks_a = gl.arange(0, RANK, layout=gl.SliceLayout(1, TILE_L))
    a_mask = gl.expand_dims(ranks_a < rank, 1)
    a_offsets = gl.expand_dims(ranks_a, 1) * k + gl.expand_dims(
        col0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, TILE_L)), 0
    )
    a_s = gl.allocate_shared_memory(
        gl.bfloat16, [RANK, BLOCK_N], A_SH, gl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)
    )
    x_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, BLOCK_N], T_SH)
    g_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, RANK], G_SH)
    xp_s = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BLOCK_N], T_SH)
    # Unused slots alias the first adapter's buffers.
    held_s, a1_s, g1_s, xp1_s, a2_s, g2_s, xp2_s = x_s, a_s, g_s, xp_s, a_s, g_s, xp_s
    if ACCUMULATE:
        held_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, BLOCK_N], T_SH)
    if ADAPTERS > 1:
        a1_s = gl.allocate_shared_memory(
            gl.bfloat16, [RANK, BLOCK_N], A_SH, gl.load(a1_ptr + a_offsets, mask=a_mask, other=0.0)
        )
        g1_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, RANK], G_SH)
        xp1_s = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BLOCK_N], T_SH)
    if ADAPTERS > 2:
        a2_s = gl.allocate_shared_memory(
            gl.bfloat16, [RANK, BLOCK_N], A_SH, gl.load(a2_ptr + a_offsets, mask=a_mask, other=0.0)
        )
        g2_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, RANK], G_SH)
        xp2_s = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BLOCK_N], T_SH)
    cols_t = gl.expand_dims(col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, TILE_L)), 0)
    ranks_g = gl.expand_dims(gl.arange(0, RANK, layout=gl.SliceLayout(0, G_L)), 0)
    first = split * span_tiles
    last = gl.minimum(first + span_tiles, gl.cdiv(m, BLOCK_M))
    for ahead in gl.static_range(STAGES - 1):
        _gluon_issue_tile(
            ahead, first + ahead, last, m, g_row, x_row, dx_row, cols_t, ranks_g, x_ptr, dx_ptr, g_ptr, g1_ptr,
            g2_ptr, x_s, held_s, g_s, g1_s, g2_s, BLOCK_M, ACCUMULATE, ADAPTERS, TILE_L, G_L,
        )  # fmt: skip
    shifts = gl.expand_dims(gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMA)).to(WORD), 0)
    rows_t = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, TILE_L))
    cols_m = gl.expand_dims(col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMA)), 0)
    zero = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, MMA)
    acc = warpgroup_mma_init(gl.zeros([RANK, BLOCK_N], gl.float32, MMA))
    acc1 = warpgroup_mma_init(gl.zeros([RANK, BLOCK_N], gl.float32, MMA))
    acc2 = warpgroup_mma_init(gl.zeros([RANK, BLOCK_N], gl.float32, MMA))
    for step in range(last - first):
        tile = first + step
        stage = step % STAGES
        row0 = tile * BLOCK_M
        word, word1, word2 = 0, 0, 0
        if MASK_BITS:
            word = _gluon_stored_word(words_ptr, row0, m, k, col_tile, BLOCK_M, BLOCK_N, MMA)
            if ADAPTERS > 1:
                word1 = _gluon_stored_word(words1_ptr, row0, m, k, col_tile, BLOCK_M, BLOCK_N, MMA)
            if ADAPTERS > 2:
                word2 = _gluon_stored_word(words2_ptr, row0, m, k, col_tile, BLOCK_M, BLOCK_N, MMA)
        async_copy.wait_group(STAGES - 2)
        fence_async_shared()
        gl.barrier()
        product = warpgroup_mma(g_s.index(stage), a_s, zero, use_acc=False, is_async=True)
        if ADAPTERS > 1:
            product1 = warpgroup_mma(g1_s.index(stage), a1_s, zero, use_acc=False, is_async=True)
        if ADAPTERS > 2:
            product2 = warpgroup_mma(g2_s.index(stage), a2_s, zero, use_acc=False, is_async=True)
        # The tile before's A-gradient MMAs are done once no more than this tile's input-gradient MMAs remain.
        if ADAPTERS == 1:
            acc = warpgroup_mma_wait(1, deps=[acc])
        elif ADAPTERS == 2:
            acc, acc1 = warpgroup_mma_wait(2, deps=[acc, acc1])
        else:
            acc, acc1, acc2 = warpgroup_mma_wait(3, deps=[acc, acc1, acc2])
        # Into the tile before's slot: every warpgroup's MMAs on its g are done past this barrier.
        gl.barrier()
        _gluon_issue_tile(
            (step + STAGES - 1) % STAGES, tile + STAGES - 1, last, m, g_row, x_row, dx_row, cols_t, ranks_g, x_ptr,
            dx_ptr, g_ptr, g1_ptr, g2_ptr, x_s, held_s, g_s, g1_s, g2_s, BLOCK_M, ACCUMULATE, ADAPTERS, TILE_L, G_L,
        )  # fmt: skip
        x = x_s.index(stage).load(MMA).to(gl.float32)
        factor = _gluon_factor(
            word, row0, k, col_tile, threads, seed, counter, threshold, shifts, dropout_scale, MASK_BITS, BLOCK_M,
            BLOCK_N, V_L, MMA,
        )  # fmt: skip
        xp_s.store((x * factor).to(dtype))
        if ADAPTERS > 1:
            factor1 = _gluon_factor(
                word1, row0, k, col_tile, threads, seed, counter1, threshold, shifts, dropout_scale, MASK_BITS,
                BLOCK_M, BLOCK_N, V_L, MMA,
            )  # fmt: skip
            xp1_s.store((x * factor1).to(dtype))
        if ADAPTERS > 2:
            factor2 = _gluon_factor(
                word2, row0, k, col_tile, threads, seed, counter2, threshold, shifts, dropout_scale, MASK_BITS,
                BLOCK_M, BLOCK_N, V_L, MMA,
            )  # fmt: skip
            xp2_s.store((x * factor2).to(dtype))
        fence_async_shared()
        gl.barrier()
        acc = warpgroup_mma(g_s.index(stage).permute([1, 0]), xp_s, acc, is_async=True)
        if ADAPTERS > 1:
            acc1 = warpgroup_mma(g1_s.index(stage).permute([1, 0]), xp1_s, acc1, is_async=True)
        if ADAPTERS > 2:
            acc2 = warpgroup_mma(g2_s.index(stage).permute([1, 0]), xp2_s, acc2, is_async=True)
        if ADAPTERS == 1:
            product = warpgroup_mma_wait(1, deps=[product])
        elif ADAPTERS == 2:
            product, product1 = warpgroup_mma_wait(2, deps=[product, product1])
        else:
            product, product1, product2 = warpgroup_mma_wait(3, deps=[product, product1, product2])
        # The eager form rounds each low-rank product before the dropout's backward scales it, and each sum.
        dropped = ((product * low_rank_scale).to(dtype).to(gl.float32) * factor).to(dtype)
        if ACCUMULATE:
            held = held_s.index(stage).load(MMA).to(gl.float32)
            dropped = (held + dropped.to(gl.float32)).to(dtype)
        if ADAPTERS > 1:
            term = ((product1 * low_rank_scale).to(dtype).to(gl.float32) * factor1).to(dtype)
            dropped = (dropped.to(gl.float32) + term.to(gl.float32)).to(dtype)
        if ADAPTERS > 2:
            term = ((product2 * low_rank_scale).to(dtype).to(gl.float32) * factor2).to(dtype)
            dropped = (dropped.to(gl.float32) + term.to(gl.float32)).to(dtype)
        # Each thread of the MMA layout holds two adjacent columns, so its stores fill half a 32-byte sector each;
        # the loads' blocked layout stores whole 16-byte vectors.
        rows = row0 + rows_t
        dx_offsets = gl.expand_dims(rows.to(gl.int64), 1) * dx_row + cols_t
        gl.store(dx_ptr + dx_offsets, gl.convert_layout(dropped, TILE_L), mask=gl.expand_dims(rows < m, 1))
    if ADAPTERS == 1:
        acc = warpgroup_mma_wait(0, deps=[acc])
    elif ADAPTERS == 2:
        acc, acc1 = warpgroup_mma_wait(0, deps=[acc, acc1])
    else:
        acc, acc1, acc2 = warpgroup_mma_wait(0, deps=[acc, acc1, acc2])
    async_copy.wait_group(0)
    ranks_m = gl.arange(0, RANK, layout=gl.SliceLayout(1, MMA))
    part_mask = gl.expand_dims(ranks_m < rank, 1)
    part_offsets = gl.expand_dims(ranks_m, 1) * k + cols_m
    slab = rank.to(gl.int64) * k
    if splits == 1:
        da_dtype = da_ptr.dtype.element_ty
        gl.store(da_ptr + part_offsets, (acc * low_rank_scale).to(da_dtype), mask=part_mask)
        if ADAPTERS > 1:
            gl.store(da1_ptr + part_offsets, (acc1 * low_rank_scale).to(da_dtype), mask=part_mask)
        if ADAPTERS > 2:
            gl.store(da2_ptr + part_offsets, (acc2 * low_rank_scale).to(da_dtype), mask=part_mask)
    else:
        linear = (split * ADAPTERS).to(gl.int64)
        gl.store(part_ptr + linear * slab + part_offsets, acc, mask=part_mask)
        if ADAPTERS > 1:
            gl.store(part_ptr + (linear + 1) * slab + part_offsets, acc1, mask=part_mask)
        if ADAPTERS > 2:
            gl.store(part_ptr + (linear + 2) * slab + part_offsets, acc2, mask=part_mask)


@gluon.jit
def _gluon_issue_glu_tile(
    stage,
    tile,
    last,
    m,
    g_row,
    gate_row,
    up_row,
    dh_row,
    cols_t,
    ranks_g,
    g_ptr,
    gate_ptr,
    up_ptr,
    dh_ptr,
    g_s,
    gate_s,
    up_s,
    held_s,
    BLOCK_M: gl.constexpr,
    TILE_L: gl.constexpr,
    G_L: gl.constexpr,
):
    """:func:`_gluon_issue_tile` of one adapter whose input is the GLU of ``gate`` and ``up``: copies row tile
    ``tile``'s up beside its gate, held dh and ``g`` into ring slot ``stage``, all four one commit group."""
    rows_t = tile * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, TILE_L))
    ok_t = gl.expand_dims((rows_t < m) & (tile < last), 1)
    up_offsets = gl.expand_dims(rows_t.to(gl.int64), 1) * up_row + cols_t
    async_copy.async_copy_global_to_shared(up_s.index(stage), up_ptr + up_offsets, mask=ok_t)
    _gluon_issue_tile(
        stage, tile, last, m, g_row, gate_row, dh_row, cols_t, ranks_g, gate_ptr, dh_ptr, g_ptr, g_ptr, g_ptr, gate_s,
        held_s, g_s, g_s, g_s, BLOCK_M, True, 1, TILE_L, G_L,
    )  # fmt: skip


@waits_on_grid
@gluon.jit(do_not_specialize=["m", "span_tiles", "splits", "da_ptr", "low_rank_scale", "dropout_scale", *_DRAW_ARGS])
def _glu_dropout_grad_gluon_kernel(
    g_ptr,
    a_ptr,
    gate_ptr,
    up_ptr,
    dh_ptr,
    dgate_ptr,
    dup_ptr,
    part_ptr,
    da_ptr,
    words_ptr,
    m,
    k,
    rank,
    g_row,
    gate_row,
    up_row,
    dh_row,
    dgate_row,
    dup_row,
    span_tiles,
    splits,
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
    RANK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    STAGES: gl.constexpr,
    MASK_BITS: gl.constexpr,
    GATE: gl.constexpr,
):
    """:func:`_glu_dropout_grad_kernel` on Hopper's asynchronous copies and MMAs as :func:`_dropout_grad_gluon_kernel`
    runs one adapter added into a held gradient: its arguments, ``BLOCK_M`` and ``RANK`` 64, the same sums in the same
    order. Each row tile's gate, up, ``dh`` and ``g`` come
    through the ring, the GLU and its backward run in the instructions of the Triton kernel, and the input gradient's
    product runs while the threads make the GLU and draw the mask. With ``GATE`` the sigmoid gate takes the GLU's
    place, as in the Triton kernel."""
    gdc_wait()
    gl.static_assert(BLOCK_M == 64)
    gl.static_assert(RANK == 64)
    gl.static_assert(STAGES >= 2)
    WARPS: gl.constexpr = gl.num_warps()
    WORD: gl.constexpr = gl.int64 if BLOCK_N == 64 else gl.int32
    MMA: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, WARPS // 4], instr_shape=[16, BLOCK_N // (WARPS // 4), 16]
    )
    TILE_L: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (BLOCK_N // 8), BLOCK_N // 8], [WARPS, 1], [1, 0])
    G_L: gl.constexpr = gl.BlockedLayout([1, 8], [32 // (RANK // 8), RANK // 8], [WARPS, 1], [1, 0])
    V_L: gl.constexpr = gl.BlockedLayout([1, BLOCK_N // 32], [8, 4], [WARPS, 1], [1, 0])
    T_SH: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.bfloat16)
    G_SH: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, RANK], gl.bfloat16)
    A_SH: gl.constexpr = gl.NVMMASharedLayout.get_default_for([RANK, BLOCK_N], gl.bfloat16)
    col_tile = gl.program_id(0)
    split = gl.program_id(1)
    dtype = dgate_ptr.dtype.element_ty
    col0 = col_tile * BLOCK_N
    seed, counter = gluon_dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi)
    ranks_a = gl.arange(0, RANK, layout=gl.SliceLayout(1, TILE_L))
    a_offsets = gl.expand_dims(ranks_a, 1) * k + gl.expand_dims(
        col0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, TILE_L)), 0
    )
    a_s = gl.allocate_shared_memory(
        gl.bfloat16,
        [RANK, BLOCK_N],
        A_SH,
        gl.load(a_ptr + a_offsets, mask=gl.expand_dims(ranks_a < rank, 1), other=0.0),
    )
    gate_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, BLOCK_N], T_SH)
    up_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, BLOCK_N], T_SH)
    held_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, BLOCK_N], T_SH)
    g_s = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BLOCK_M, RANK], G_SH)
    xp_s = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, BLOCK_N], T_SH)
    cols_t = gl.expand_dims(col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, TILE_L)), 0)
    ranks_g = gl.expand_dims(gl.arange(0, RANK, layout=gl.SliceLayout(0, G_L)), 0)
    first = split * span_tiles
    last = gl.minimum(first + span_tiles, gl.cdiv(m, BLOCK_M))
    for ahead in gl.static_range(STAGES - 1):
        _gluon_issue_glu_tile(
            ahead, first + ahead, last, m, g_row, gate_row, up_row, dh_row, cols_t, ranks_g, g_ptr, gate_ptr, up_ptr,
            dh_ptr, g_s, gate_s, up_s, held_s, BLOCK_M, TILE_L, G_L,
        )  # fmt: skip
    shifts = gl.expand_dims(gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMA)).to(WORD), 0)
    rows_t = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, TILE_L))
    cols_m = gl.expand_dims(col0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, MMA)), 0)
    zero = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, MMA)
    acc = warpgroup_mma_init(gl.zeros([RANK, BLOCK_N], gl.float32, MMA))
    for step in range(last - first):
        tile = first + step
        stage = step % STAGES
        row0 = tile * BLOCK_M
        word = 0
        if MASK_BITS:
            word = _gluon_stored_word(words_ptr, row0, m, k, col_tile, BLOCK_M, BLOCK_N, MMA)
        async_copy.wait_group(STAGES - 2)
        fence_async_shared()
        gl.barrier()
        product = warpgroup_mma(g_s.index(stage), a_s, zero, use_acc=False, is_async=True)
        # The tile before's A-gradient MMA is done once no more than this tile's input-gradient MMA remains.
        acc = warpgroup_mma_wait(1, deps=[acc])
        # Into the tile before's slot: every warpgroup's MMAs on its g are done past this barrier.
        gl.barrier()
        _gluon_issue_glu_tile(
            (step + STAGES - 1) % STAGES, tile + STAGES - 1, last, m, g_row, gate_row, up_row, dh_row, cols_t,
            ranks_g, g_ptr, gate_ptr, up_ptr, dh_ptr, g_s, gate_s, up_s, held_s, BLOCK_M, TILE_L, G_L,
        )  # fmt: skip
        gate = gate_s.index(stage).load(MMA).to(gl.float32)
        up = up_s.index(stage).load(MMA).to(gl.float32)
        # tl.sigmoid's expression, which compiles to the same instructions here.
        if GATE:
            sigmoid = (1 / (1 + gl.exp(-up))).to(dtype).to(gl.float32)
            x = (gate * sigmoid).to(dtype)
        else:
            sigmoid = 1 / (1 + gl.exp(-gate))
            activated = gate * sigmoid
            x = (activated * up).to(dtype)
        factor = _gluon_factor(
            word, row0, k, col_tile, threads, seed, counter, threshold, shifts, dropout_scale, MASK_BITS, BLOCK_M,
            BLOCK_N, V_L, MMA,
        )  # fmt: skip
        xp_s.store((x.to(gl.float32) * factor).to(dtype))
        fence_async_shared()
        gl.barrier()
        acc = warpgroup_mma(g_s.index(stage).permute([1, 0]), xp_s, acc, is_async=True)
        product = warpgroup_mma_wait(1, deps=[product])
        dropped = ((product * low_rank_scale).to(dtype).to(gl.float32) * factor).to(dtype)
        held = held_s.index(stage).load(MMA).to(gl.float32)
        dout = (held + dropped.to(gl.float32)).to(dtype).to(gl.float32)
        if GATE:
            dgate = dout * sigmoid
            dgated = (dout * gate).to(dtype).to(gl.float32)
            dup = (dgated * (1.0 - sigmoid).to(dtype).to(gl.float32)).to(dtype).to(gl.float32) * sigmoid
        else:
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        # Stored as _dropout_grad_gluon_kernel stores its input gradient.
        rows = row0 + rows_t
        ok = gl.expand_dims(rows < m, 1)
        lines = gl.expand_dims(rows.to(gl.int64), 1)
        gl.store(dgate_ptr + lines * dgate_row + cols_t, gl.convert_layout(dgate.to(dtype), TILE_L), mask=ok)
        gl.store(dup_ptr + lines * dup_row + cols_t, gl.convert_layout(dup.to(dtype), TILE_L), mask=ok)
    acc = warpgroup_mma_wait(0, deps=[acc])
    async_copy.wait_group(0)
    ranks_m = gl.arange(0, RANK, layout=gl.SliceLayout(1, MMA))
    # Offsets in 64 bits built on the loop's columns give a split of no tiles a block of its own that writes the
    # accumulator's zeros before the wait above, and ptxas then serializes every MMA of the kernel (warning C7515).
    part_offsets = gl.expand_dims(ranks_m, 1) * k + cols_m
    in_rank = gl.expand_dims(ranks_m < rank, 1)
    if splits == 1:
        gl.store(da_ptr + part_offsets, (acc * low_rank_scale).to(da_ptr.dtype.element_ty), mask=in_rank)
    else:
        gl.store(part_ptr + split.to(gl.int64) * rank * k + part_offsets, acc, mask=in_rank)


def _rank_block(rank: int) -> int:
    return max(16, triton.next_power_of_2(rank))


def _launches(count: int) -> list[range]:
    """The adapters of each launch of the fused dropout's kernels over ``count`` adapters, in order."""
    return [range(first, min(first + _LAUNCH_ADAPTERS, count)) for first in range(0, count, _LAUNCH_ADAPTERS)]


def _launch_slots(items: Sequence, launched: range) -> list:
    """``items`` of a launch's adapters, its first standing in for the slots past them, which the kernels never read."""
    return [items[i] for i in launched] + [items[launched[0]]] * (_LAUNCH_ADAPTERS - len(launched))


# Rows of a B each program of _fold_b_copy_kernel copies.
_COPY_ROWS = 64
# Widths whose dropout masks a forward stores as bits: a row's bytes then fill whole 16-byte words, so each adapter's
# bits start as aligned as the kernels specialize on.
_BITS_ALIGN = 128
# Inside keeping_mask_bits: the bits each fused dropout stored, in call order.
_kept_bits: list[torch.Tensor] | None = None
# Inside given_mask_bits: the bits the next fused dropouts given their low-rank activations take, in call order.
_given_bits: list[torch.Tensor] | None = None


@contextlib.contextmanager
def keeping_mask_bits() -> Iterator[list[torch.Tensor]]:
    """Inside, each fused dropout that makes its low-rank activations on an input :func:`stores_mask_bits_at` takes
    also stores its masks as bits and appends them to the list it yields, in call order, for a checkpoint's recompute
    of the same calls to hand back through :func:`given_mask_bits`. Raises ``RuntimeError`` inside either."""
    global _kept_bits
    if _kept_bits is not None or _given_bits is not None:
        raise RuntimeError("keeping_mask_bits runs inside neither keeping_mask_bits nor given_mask_bits.")
    _kept_bits = []
    try:
        yield _kept_bits
    finally:
        _kept_bits = None


@contextlib.contextmanager
def given_mask_bits(bits: Sequence[torch.Tensor]) -> Iterator[None]:
    """Inside, each fused dropout given its low-rank activations on an input :func:`stores_mask_bits_at` takes the next
    of ``bits``, which the same call kept under :func:`keeping_mask_bits` at the same generator state, and its backward
    reads its masks there in place of drawing them again. Raises ``RuntimeError`` inside either, where the calls take
    more bits than given, and at exit where they left some."""
    global _given_bits
    if _kept_bits is not None or _given_bits is not None:
        raise RuntimeError("given_mask_bits runs inside neither keeping_mask_bits nor given_mask_bits.")
    _given_bits = list(bits)
    try:
        yield
        if _given_bits:
            raise RuntimeError(
                f"A recompute left {len(_given_bits)} of the dropout masks' bits its forward kept untaken: something "
                "changed the layer between the forward and its backward. HALO_RECOMPUTE_STASH=0 stashes nothing."
            )
    finally:
        _given_bits = None


def stores_mask_bits_at(width: int) -> bool:
    """Whether a fused dropout on an input ``width`` wide can store its masks as bits: a row's bits then fill whole
    16-byte words."""
    return width % _BITS_ALIGN == 0


def _mask_bits(rows: torch.Tensor, count: int) -> torch.Tensor | None:
    """Bytes for ``count`` adapters' dropout masks on ``rows [m, k]``, ``[count, m, k // 8]``, where the forward stores
    them (:func:`stores_dropout_bits`), keeps them (:func:`keeps_dropout_bits`) or hands them to its recompute
    (:func:`keeping_mask_bits`) and ``k`` is a multiple of 128; ``None`` otherwise."""
    m, k = rows.shape
    if not stores_mask_bits_at(k) or not (stores_dropout_bits() or keeps_dropout_bits() or _kept_bits is not None):
        return None
    return torch.empty(count, m, k // 8, device=rows.device, dtype=torch.uint8)


def _saved_bits(shape: Sequence[int], draws: Sequence[DropoutDraw], bits: torch.Tensor | None) -> torch.Tensor | None:
    """``bits`` of :func:`_mask_bits`, the masks of ``draws`` on rows of ``shape``, where the forward saves them for its
    backward; where it keeps them, kept past the saved tensors for its backward to take (:func:`take_kept_bits`), and
    ``None``. Inside :func:`keeping_mask_bits` they also go to its list, and a forward that saves none keeps none: no
    recompute runs it, and its recompute takes them back."""
    if bits is None:
        return None
    if _kept_bits is not None:
        _kept_bits.append(bits)
    if stores_dropout_bits():
        return bits
    if _kept_bits is None:
        keep_bits(shape, draws, bits)
    return None


def _given_saved_bits(shape: Sequence[int], draws: Sequence[DropoutDraw], device: torch.device) -> torch.Tensor | None:
    """For a fused dropout given its low-rank activations, of ``draws`` on rows of ``shape``: the next bits of
    :func:`given_mask_bits`, handed on as :func:`_saved_bits` hands the bits a forward stores, where some are given
    and the width takes bits; ``None`` otherwise. Raises ``RuntimeError`` where none is left and ``ValueError`` on bits
    of another shape, dtype, layout or device than the masks'."""
    m, k = shape
    if _given_bits is None or not stores_mask_bits_at(k):
        return None
    if not _given_bits:
        raise RuntimeError(
            "A recompute's fused dropouts take more of the dropout masks' bits than their forward kept: something "
            "changed the layer between the forward and its backward. HALO_RECOMPUTE_STASH=0 stashes nothing."
        )
    bits = _given_bits.pop(0)
    want = (len(draws), m, k // 8)
    if tuple(bits.shape) != want or bits.dtype != torch.uint8 or not bits.is_contiguous() or bits.device != device:
        raise ValueError(
            f"A recompute was given dropout masks' bits {tuple(bits.shape)} {bits.dtype} on {bits.device} for masks "
            f"taking {want} torch.uint8, contiguous, on {device}: its forward kept them for other calls."
        )
    return _saved_bits(shape, draws, bits)


@waits_on_grid
@triton.jit(do_not_specialize=["rows0", "rows1", "rows2", "stride0", "stride1", "stride2", "rank"])
def _fold_b_copy_kernel(
    src0,
    dst0,
    rows0,
    stride0,
    src1,
    dst1,
    rows1,
    stride1,
    src2,
    dst2,
    rows2,
    stride2,
    rank,
    RANK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """Rows ``[program_id(0) * BLOCK_ROWS, ...)`` of copy ``program_id(1)``: the row-major ``[rows_i, rank]`` at
    ``src_i`` into ``dst_i``, whose rows sit ``stride_i`` apart."""
    gdc_wait()
    which = tl.program_id(1)
    if which == 0:
        src, dst, rows, stride = src0, dst0, rows0, stride0
    elif which == 1:
        src, dst, rows, stride = src1, dst1, rows1, stride1
    else:
        src, dst, rows, stride = src2, dst2, rows2, stride2
    lines = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, RANK)
    mask = (lines < rows)[:, None] & (cols < rank)[None, :]
    lines = lines.to(tl.int64)[:, None]
    tl.store(dst + lines * stride + cols[None, :], tl.load(src + lines * rank + cols[None, :], mask=mask), mask=mask)


def copy_into_folds(sources: Sequence[torch.Tensor], targets: Sequence[torch.Tensor]) -> None:
    """Copy each of ``sources``, row-major ``[rows, rank]``, into its ``targets``, a ``[rows, rank]`` column window of a
    row-major buffer: each adapter's B beside the base weight its folded GEMM reads, up to three in one launch, where
    ``Tensor.copy_`` runs a strided copy for each. Any other layout, or more than three, copies with ``copy_``."""
    rank = sources[0].shape[-1] if sources else 0
    if not 1 <= len(sources) <= _LAUNCH_ADAPTERS or any(
        source.dim() != 2
        or source.stride() != (rank, 1)
        or target.shape != source.shape
        or target.stride(1) != 1
        or target.dtype != source.dtype
        or target.device != source.device
        or not source.is_cuda
        for source, target in zip(sources, targets, strict=True)
    ):
        for source, target in zip(sources, targets, strict=True):
            target.copy_(source)
        return
    slots = [
        (source, target, source.shape[0], target.stride(0)) for source, target in zip(sources, targets, strict=True)
    ]
    slots += [slots[0]] * (_LAUNCH_ADAPTERS - len(slots))
    launch(
        _fold_b_copy_kernel,
        (triton.cdiv(max(source.shape[0] for source in sources), _COPY_ROWS), len(sources)),
        *(item for slot in slots for item in slot),
        rank,
        RANK=_rank_block(rank),
        BLOCK_ROWS=_COPY_ROWS,
        num_warps=4,
    )


def _launch_offsets(draws: Sequence[DropoutDraw], launched: range) -> list[int]:
    """The offset words of a launch's draws after its first, as the kernels take them, zeros past them."""
    pairs = [draws[i].offset_args() for i in launched[1:]] + [(0, 0)] * (_LAUNCH_ADAPTERS - len(launched))
    return [word for pair in pairs for word in pair]


def _sum_splits(
    part: torch.Tensor, out: torch.Tensor, outer: int, inner: int, out_linear: int, out_row: int, scale: float
) -> None:
    """Add ``part``'s splits, ``[splits, linears, outer, inner]`` fp32, in split order, times ``scale``, into ``out``:
    each linear's ``[outer, inner]`` ``out_linear`` elements past the one before, its rows ``out_row`` apart."""
    n = part[0].numel()
    launch(
        _sum_splits_kernel,
        (triton.cdiv(n, _SUM_BLOCK),),
        part,
        out,
        n,
        part.shape[0],
        scale,
        inner,
        outer,
        out_linear,
        out_row,
        BLOCK=_SUM_BLOCK,
    )


def _check_group(rank: int, lora_as: Sequence[torch.Tensor], draws: Sequence[DropoutDraw], name: str) -> None:
    draw = draws[0]
    shared = (draw.seed, draw.from_buffer, draw.threads, draw.threshold, draw.scale)
    if any(a.shape[0] != rank for a in lora_as) or any(
        d.buffer is not draw.buffer or (d.seed, d.from_buffer, d.threads, d.threshold, d.scale) != shared
        for d in draws
    ):
        raise ValueError(f"{name} takes adapters of one rank on draws of one rate from one generator state.")


def _gluon_down_launch(m: int, k: int, adapters: int) -> tuple[int, int] | None:
    """Row tile and warps of :func:`_dropout_down_gluon_kernel` on a launch of the fused dropout and A product over
    ``adapters`` adapters of an input ``m`` rows ``k`` wide that stores its masks as bits, which takes its column tile
    and splits from :func:`_down_launch`; ``None`` where the Triton kernel runs it. Three adapters, as q, k and v's
    launch holds, take 64-row tiles on four warps, and the rest 64-row tiles on eight warps. Under CUDA graph replay on
    the H100 at the reference row's widths, a launch storing bits took 12% to 23% less time than the Triton kernel's
    at 1,000 to 2,048 rows, the graph points' rows, over two runs. There four warps took 7% to 15% less time than eight
    for three adapters and eight took 2% to 13% less than four for the rest. A launch storing none keeps the Triton
    kernel: on these tiles it took up to 33% more time than the Triton kernel's at 4,096 rows, and on the best tile for
    each group a layer's launches took 1% more at 4,096 rows and 2% less at 6,144 (one run)."""
    del m, k
    return (64, 4) if adapters == 3 else (64, 8)


def _supports_gluon_down(rows: torch.Tensor, lora_as: Sequence[torch.Tensor], rank: int, block_k: int) -> bool:
    """Whether :func:`_dropout_down_gluon_kernel` can run a launch of the fused forward: on Hopper, the input and each A
    in bf16, at rank 64 on 64-column tiles that cover the columns whole, the input's rows and each A 16-byte aligned
    and A's rows contiguous."""
    m, k = rows.shape
    if rank != 64 or block_k != 64 or rows.dtype != torch.bfloat16 or k % block_k != 0:
        return False
    if torch.cuda.get_device_capability(rows.device) != (9, 0):
        return False
    if rows.data_ptr() % 16 != 0 or rows.stride(0) % 8 != 0 or rows.stride(1) != 1:
        return False
    return all(a.dtype == torch.bfloat16 and a.data_ptr() % 16 == 0 and a.stride() == (k, 1) for a in lora_as)


def _down_launch(m: int, k: int, adapters: int) -> tuple[int, int, int, int]:
    """Row tile, column tile, warps and column splits of a launch of the fused dropout and A product over ``adapters``
    adapters of an input ``m`` rows ``k`` wide. The column tile and split count set the order its sums run in, so they
    follow from the input's shape alone: every call on a shape rounds alike, whichever passes run it and however many
    adapters share its launch. Every launch takes 64-column tiles. An input up to 4,096 wide, as the attention's output
    projection's is, splits eight times up to 2,048 rows and four times above; one up to 16,384 wide, as the 6,656-wide
    input to q, k, v, gate and up is, eight times up to 1,024 rows and four times above; a wider one, as the MLP's down
    projection's is, sixteen times up to 1,024 rows and eight times above. A launch of one adapter up to 4,096 wide
    takes 32-row tiles on four warps, and so do one of one adapter over 16,384 wide and one of two adapters up to 2,048
    rows; the rest take 64-row tiles on eight warps. On an H100 at the reference row's widths over 1,024 to 6,144 rows,
    among tiles 32 to 128 rows or columns on four or eight warps and 2 to 16 splits, each config is the fastest a call
    or within 1% of it, measured as :func:`_grad_launch`'s were. Against 64 x 64 tiles on eight warps split eight
    times, the output projection's launches took 3% to 10% less time a call, gate and up's 6% less at 1,024 rows and 2%
    to 3% less at 2,048 and 4,096, and the down projection's 17% less at 1,024 rows and 2% less at 2,048; over 1,024
    rows eight splits of the 6,656-wide input fell outside the six fastest configs. The tiles are those of
    ``_tile_rows`` rows where the warm-up sets it."""
    rows = m if _tile_rows is None else _tile_rows
    if k <= 4096:
        splits = 8 if m <= 2048 else 4
    elif k <= 16384:
        splits = 8 if m <= 1024 else 4
    else:
        splits = 16 if m <= 1024 else 8
    if adapters == 1 and k <= 4096:
        return 32, 64, 4, splits
    narrow = rows <= 2048 and (adapters == 2 or (adapters == 1 and k > 16384))
    return (32, 64, 4, splits) if narrow else (64, 64, 8, splits)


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


def _dropout_down(
    rows: torch.Tensor,
    lora_as: Sequence[torch.Tensor],
    draws: Sequence[DropoutDraw],
    scale: float = 1.0,
    into: Sequence[torch.Tensor] | None = None,
    bits: torch.Tensor | None = None,
) -> Sequence[torch.Tensor]:
    """``scale * dropout(rows) @ lora_a.T`` for each adapter of ``lora_as``, all of one rank, on its draw of ``draws``,
    all of one rate on ``rows``' generator state, the scale taken before the one rounding; as ``[adapters, rows,
    rank]``, or written into ``into``, one ``[rows, rank]`` view per adapter, row-major at one row stride and one
    distance apart. ``rows`` is row-major, its rows possibly apart by more than its width. With ``bits``, ``[adapters,
    rows, width // 8]`` uint8 of :func:`_mask_bits`, also stores each adapter's mask there as
    :func:`dropout_keep_bits` packs it. Up to three adapters a launch, one each grid row. Raises ``ValueError`` on
    adapters of two ranks, or draws of two rates or generator states."""
    m, k = rows.shape
    count, rank = len(lora_as), lora_as[0].shape[0]
    _check_group(rank, lora_as, draws, "_dropout_down")
    draw = draws[0]
    block_m, block_k, warps, splits = _down_launch(m, k, count)
    tiles = triton.cdiv(k, block_k)
    span = triton.cdiv(tiles, splits)
    splits = triton.cdiv(tiles, span)
    part = torch.empty(splits, count, m, rank, device=rows.device, dtype=torch.float32)
    down = into if into is not None else torch.empty(count, m, rank, device=rows.device, dtype=rows.dtype)
    out_linear, out_row = _out_strides(down, m, rank)
    takes_gluon = bits is not None and _supports_gluon_down(rows, lora_as, rank, block_k)
    gluon = _gluon_down_launch(m, k, count) if takes_gluon else None
    kernel, meta = _dropout_down_kernel, {"RANK": _rank_block(rank), "BLOCK_K": block_k}
    if gluon is not None:
        (block_m, warps), kernel, meta = gluon, _dropout_down_gluon_kernel, {}
    row_tiles = triton.cdiv(m, block_m)
    # Without bits the kernel reads none: the partial sums stand in, one buffer at one alignment.
    planes = [part] * count if bits is None else list(bits)
    for launched in _launches(count):
        first = launched[0]
        launch(
            kernel,
            (row_tiles, splits, len(launched)),
            rows,
            *_launch_slots(lora_as, launched),
            part,
            *_launch_slots(planes, launched),
            m,
            k,
            rank,
            rows.stride(0),
            span,
            count,
            first,
            draw.scale * scale,
            *draws[first].kernel_args(),
            *_launch_offsets(draws, launched),
            **meta,
            BLOCK_M=block_m,
            STORE_BITS=bits is not None,
            num_warps=warps,
        )
    _sum_splits(part, down[0], m, rank, out_linear, out_row, 1.0)
    return down


def _grad_launch(m: int, k: int, adapters: int, stored: bool) -> tuple[int, int, int, int]:
    """Row tile, column tile, warps and row splits of a launch of the fused backward over ``adapters`` adapters of an
    input ``m`` rows ``k`` wide, which reads its masks from stored bits where ``stored``. Each adapter of a launch
    holds its A tile and the sums of its gradient in registers. One adapter up to 4,096 wide, the attention's output
    projection, takes 64 x 32 tiles on four warps split three times, 10% to 17% faster a call than 64 x 64 tiles on
    eight warps split four times. One over 16,384 wide, the MLP's down projection, takes 64 x 32 tiles on four warps
    split three times up to 4,096 rows and five times above, 16% to 21% faster than 64 x 64 tiles on eight warps split
    twice or five times; one between keeps 64 x 64 tiles on eight warps, split twice up to 1,024 rows and five times
    above. Two adapters take 64 x 64 tiles on eight warps unsplit up to 1,024 rows, 6% faster than 32 x 64 tiles on
    four warps split twice, and those split five times up to 2,048 rows; above, 64-row tiles split five times, the
    row tiles of :func:`_dropout_grad_gluon_kernel`, which takes these launches on Hopper. Three take 64 x 64 tiles on
    eight warps unsplit up to 1,024 rows, 4% faster than 64 x 32 tiles on four warps, 32 x 64 tiles on four warps split
    five times up to 2,048 rows, 14% faster than 64 x 32 tiles split five times, and those 64 x 32 tiles above. On an
    H100 at the reference row's widths over 1,024 to 6,144 rows, among tiles 32 to 128 rows or columns on four or eight
    warps and 1 to 8 splits, each config is the fastest a call or within 1.2% of it, but for one adapter up to 4,096
    wide on 1,025 to 2,048 rows, where 128 x 64 tiles on eight warps split twice ran 5% faster (CUDA graph replay, each
    config sustained on its own, the three fastest of a screen against the earlier config in six paired rounds).

    Up to 2,048 rows, the graph points' row counts, two or three adapters reading stored bits take 64 x 64 tiles on
    eight warps unsplit: on the fold's layout at 2,048 rows they took 37% and 12% less time a call than on 32 x 64
    tiles split five times. One adapter over 16,384 wide takes 64 x 32 tiles on eight warps unsplit, the fastest of
    twelve configs for :func:`_glu_dropout_grads` on the down projection's fold, on stored bits and drawing the mask
    again at 1,024 and 2,048 rows. There that call took 28% less time than the unfused backward on 32 x 64 tiles on
    four warps on stored bits, and 36% and 37% less drawing the mask again (CUDA graph replay on the H100, one run
    each). The tiles are those of ``_tile_rows`` rows where the warm-up sets it."""
    rows = m if _tile_rows is None else _tile_rows
    if adapters == 1:
        if k <= 4096:
            return 64, 32, 4, 3
        if k > 16384:
            return (64, 32, 8, 1) if rows <= 2048 else (64, 32, 4, 3 if m <= 4096 else 5)
        return 64, 64, 8, 2 if m <= 1024 else 5
    if rows <= (2048 if stored else 1024):
        return 64, 64, 8, 1
    return (32, 64, 4, 5) if rows <= 2048 else (64, 32, 4, 5)


def _gluon_launch(m: int, k: int, adapters: int, stored: bool) -> tuple[int, int, int, int | None] | None:
    """Column tile, warps, ring depth and register cap of :func:`_dropout_grad_gluon_kernel` on a launch over the masks
    of ``adapters`` adapters of an input ``m`` rows ``k`` wide, drawn again or ``stored``, which takes its row tiles
    and splits from :func:`_grad_launch`; ``None`` where the Triton kernel runs it. Each launch it takes runs 64 x 32
    tiles on four warps: one reading stored bits at any row count, and one drawing the masks over 2,048 rows, the
    reference row's eager points. Drawing the masks, three adapters, q, k and v,
    with two buffers ran 25% and 26% faster a call than the Triton kernel at 4,096 and 6,144 rows, two, gate and up,
    22% and 23% faster, and one up to 4,096 wide, o, with three buffers 10% to 11% faster. On 64 x 64 tiles on eight
    warps with three buffers three adapters ran 24% and 23% faster than the Triton kernel; three buffers ran them 4% to
    6% slower than it and two adapters 1% to 2% slower than two buffers, one adapter on two buffers ran 4% to 6% slower
    than the Triton kernel, and eight warps on 32-column tiles ran every count slower than four (CUDA graph replay on
    the H100, nine interleaved rounds, each config bit for bit the Triton kernel's). Reading stored bits, every count
    takes two buffers: q, k and v's launch took 17% and 18% less time than the Triton kernel on bits, gate and up's 16%
    and 18% less and o's 11% and 17% less. At 4,096 rows three buffers ran three adapters 15% slower than the Triton
    kernel, two 6% faster and one within 1% of two buffers, and 64 x 64 tiles on eight warps ran from 2% slower than it
    to 5% faster (the same replay). At the graph points' 1,024 and 2,048 rows, where the layer graphs store every
    mask, q, k and v's launch took 12% and 13% less time than the Triton kernel on bits, gate and up's 6% less and as
    much, and o's 7% and 4% less. There three buffers ran q, k and v 23% and 24% slower than the Triton kernel and
    the others from 1% slower to 3% faster than two buffers, and 64 x 64 tiles on eight warps ran from as fast as the
    Triton kernel to 22% slower (the same replay). One adapter wider than 4,096 keeps the Triton kernel. The tiles
    are those of ``_tile_rows`` rows where the warm-up sets it."""
    rows = m if _tile_rows is None else _tile_rows
    if adapters == 1 and k > 4096:
        return None
    if stored:
        return 32, 4, 2, None
    if rows <= 2048:
        return None
    return (32, 4, 3, None) if adapters == 1 else (32, 4, 2, None)


def _gluon_glu_launch(m: int, k: int, stored: bool) -> tuple[int, int, int, int | None] | None:
    """Column tile, warps, ring depth and register cap of :func:`_glu_dropout_grad_gluon_kernel` on a call of
    :func:`_glu_dropout_grads` over an input ``m`` rows ``k`` wide, drawing its mask again or reading it ``stored``,
    which takes its row tiles and splits from :func:`_grad_launch`; ``None`` where the Triton kernel runs it. A call
    it takes runs 64 x 32 tiles on four warps: one reading stored bits at any row count, and one drawing the mask over
    2,048 rows, the down projection at the reference row's eager points.
    Drawing the mask, three buffers ran 27.6% faster a call than the Triton kernel at 4,096 rows and 27.0% faster at
    6,144. Two buffers ran 22.9% and 22.8% faster, four 28.3% and 25.0%, and eight warps with three buffers 28.6% and
    26.6% (CUDA graph replay on the H100, nine interleaved rounds, each config bit for bit the Triton kernel's);
    64-column tiles on four or eight warps with two buffers ran 0.2% to 3% slower than 32-column ones with two (plain
    launches, nine rounds). Reading stored bits, two buffers took 9% and 7% less time than the Triton kernel on bits
    and three 8% and 6% less, and 64 x 64 tiles on eight warps with two buffers ran 11% and 7% slower than it (the same
    replay). At the graph points' 1,024 and 2,048 rows two buffers took 4% and 5% less time than the Triton kernel on
    bits, three 3% and 5% less, and 64 x 64 tiles on eight warps with two buffers 22% more (the same replay). The
    tiles are those of ``_tile_rows`` rows where the warm-up sets it."""
    rows = m if _tile_rows is None else _tile_rows
    if stored:
        return 32, 4, 2, None
    if rows <= 2048:
        return None
    return 32, 4, 3, None


def _supports_gluon_grads(
    rows: torch.Tensor, others: Sequence[torch.Tensor], rank: int, block_m: int, block_n: int
) -> bool:
    """Whether a Gluon backward kernel can run a launch on ``rows`` whose tiles its launch config picked: on Hopper,
    in bf16 at rank 64 on 64-row tiles that cover the columns whole, each row of ``rows`` and ``others`` its copies
    read or write 16-byte aligned."""
    if rank != 64 or block_m != 64 or rows.dtype != torch.bfloat16 or rows.shape[1] % block_n != 0:
        return False
    if torch.cuda.get_device_capability(rows.device) != (9, 0):
        return False
    return all(t.data_ptr() % 16 == 0 and t.stride(0) % 8 == 0 for t in (rows, *others))


@contextlib.contextmanager
def _picking_tiles_for(rows: int | None) -> Iterator[None]:
    """Inside, :func:`_grad_launch` picks the tiles of ``rows`` rows, whatever a call's own count, so that the warm-up
    compiles every tile a later call takes."""
    global _tile_rows
    saved, _tile_rows = _tile_rows, rows
    try:
        yield
    finally:
        _tile_rows = saved


def _check_a_grads(name: str, given: Sequence[torch.Tensor] | None, count: int, rank: int, rows: torch.Tensor) -> None:
    """Raise ``ValueError`` unless ``given`` is ``None`` or ``count`` contiguous ``[rank, k]`` tensors of ``rows``'
    dtype and device, ``k`` its width: the A gradients a fused backward writes."""
    shape = (rank, rows.shape[1])
    if given is not None and (
        len(given) != count
        or any(
            t.shape != shape or t.dtype != rows.dtype or t.device != rows.device or not t.is_contiguous()
            for t in given
        )
    ):
        raise ValueError(
            f"{name} writes {count} A gradients {shape} {rows.dtype} on {rows.device}, each contiguous, not "
            f"{[(tuple(t.shape), t.stride(), t.dtype, str(t.device)) for t in given]}."
        )


def _mask_words(bits: torch.Tensor | None, block_n: int, stand_in: torch.Tensor, count: int) -> Sequence[torch.Tensor]:
    """Each adapter's stored bits as the words a backward kernel reads, one a row per ``block_n``-column tile; without
    bits the kernels read none, and ``stand_in`` takes the slots."""
    if bits is None:
        return [stand_in] * count
    return [plane.view(torch.int32 if block_n == 32 else torch.int64) for plane in bits]


def _dropout_grads(
    gs: Sequence[torch.Tensor],
    lora_as: Sequence[torch.Tensor],
    rows: torch.Tensor,
    draws: Sequence[DropoutDraw],
    scale: float,
    into: torch.Tensor | None = None,
    bits: torch.Tensor | None = None,
    da_into: Sequence[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, Sequence[torch.Tensor]]:
    """The low-rank terms' input gradient, ``dropout'(scale * g @ lora_a)`` of each adapter's ``g`` and ``lora_a`` on
    its draw of ``draws``, added in place to ``into`` where given, each term rounded and added in turn; and the A
    gradients ``scale * g.T @ dropout(rows)`` as ``[adapters, rank, k]``, or written into ``da_into``, one contiguous
    ``[rank, k]`` tensor each, on each draw's mask drawn again, or read from ``bits``, the ``[adapters, m, k // 8]``
    its forward's :func:`_dropout_down` stored. The adapters share a rank, and the draws a rate and ``rows``' generator
    state; up to three adapters a launch. ``rows``, ``into`` and the ``gs`` are row-major, each tensor's rows possibly
    apart by more than its width, the ``gs`` all alike. Raises ``ValueError`` on adapters of two ranks, draws of two
    rates or generator states, ``gs`` laid out apart, or a tensor of ``da_into`` that is not one contiguous A gradient
    of ``rows``' dtype."""
    m, k = rows.shape
    count, rank = len(lora_as), lora_as[0].shape[0]
    _check_group(rank, lora_as, draws, "_dropout_grads")
    if any(g.stride() != gs[0].stride() or g.stride(1) != 1 for g in gs):
        raise ValueError(f"_dropout_grads takes row-major gs at one row stride, not {[g.stride() for g in gs]}.")
    _check_a_grads("_dropout_grads", da_into, count, rank, rows)
    dx = torch.empty(m, k, device=rows.device, dtype=rows.dtype) if into is None else into
    da = torch.empty(count, rank, k, device=rows.device, dtype=rows.dtype) if da_into is None else da_into
    for launched in _launches(count):
        first = launched[0]
        block_m, block_n, warps, splits = _grad_launch(m, k, len(launched), bits is not None)
        row_tiles = triton.cdiv(m, block_m)
        span = triton.cdiv(row_tiles, splits)
        splits = triton.cdiv(row_tiles, span)
        part = torch.empty(splits, len(launched), rank, k, device=rows.device, dtype=torch.float32)
        col_tiles = triton.cdiv(k, block_n)
        accumulate = into is not None or first > 0
        gluon = _gluon_launch(m, k, len(launched), bits is not None)
        if gluon is not None and _supports_gluon_grads(rows, [dx, *gs], rank, block_m, gluon[0]):
            gluon_n, gluon_warps, stages, registers = gluon
            launch(
                _dropout_grad_gluon_kernel,
                (triton.cdiv(k, gluon_n), splits),
                *_launch_slots(gs, launched),
                *_launch_slots(lora_as, launched),
                rows,
                dx,
                part,
                *_launch_slots(da, launched),
                *_launch_slots(_mask_words(bits, gluon_n, part, count), launched),
                m,
                k,
                rank,
                gs[0].stride(0),
                rows.stride(0),
                dx.stride(0),
                span,
                splits,
                scale,
                draws[first].scale,
                *draws[first].kernel_args(),
                *_launch_offsets(draws, launched),
                RANK=rank,
                BLOCK_M=block_m,
                BLOCK_N=gluon_n,
                ACCUMULATE=accumulate,
                ADAPTERS=len(launched),
                STAGES=stages,
                MASK_BITS=bits is not None,
                num_warps=gluon_warps,
                maxnreg=registers,
            )
        else:
            launch(
                _dropout_grad_kernel,
                (col_tiles, splits),
                *_launch_slots(gs, launched),
                *_launch_slots(lora_as, launched),
                rows,
                dx,
                part,
                *_launch_slots(da, launched),
                *_launch_slots(_mask_words(bits, block_n, part, count), launched),
                m,
                k,
                rank,
                gs[0].stride(0),
                rows.stride(0),
                dx.stride(0),
                span,
                splits,
                scale,
                draws[first].scale,
                *draws[first].kernel_args(),
                *_launch_offsets(draws, launched),
                RANK=_rank_block(rank),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                ACCUMULATE=accumulate,
                ADAPTERS=len(launched),
                MASK_BITS=bits is not None,
                num_warps=warps,
            )
        if splits > 1:
            # Given tensors lie apart: the splits add up in a buffer of the launch's own first.
            summed = da[first] if da_into is None else torch.empty_like(part[0], dtype=rows.dtype)
            _sum_splits(part, summed, rank, k, rank * k, k, scale)
            if da_into is not None:
                for index, total in zip(launched, summed, strict=True):
                    da_into[index].copy_(total)
    return dx, da


def _glu_dropout_grads(
    gate: torch.Tensor,
    up: torch.Tensor,
    g: torch.Tensor,
    lora_a: torch.Tensor,
    dh: torch.Tensor,
    draw: DropoutDraw,
    scale: float,
    bits: torch.Tensor | None = None,
    da_into: torch.Tensor | None = None,
    sigmoid_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`_dropout_grads` of one adapter ``lora_a`` on the SiLU GLU of ``gate`` and ``up`` ``[m, k]``, made again
    from them as fused_glu's kernel makes it, its input gradient added to ``dh``, the base product's, as that function
    adds it to ``into``; then fused_glu's SiLU backward on the sum. Returns ``dgate``, ``dup`` and the A gradient
    ``[rank, k]``, written into ``da_into`` where given, which equals that function's on the GLU's output bit for bit.
    Every tensor is row-major, its rows possibly apart by more than its width. The mask is drawn again, or read from
    ``bits``, the ``[1, m, k // 8]`` its forward's :func:`_dropout_down` stored. Given ``sigmoid_gate``, the input is
    gated_attention's sigmoid gate of ``gate`` by ``up``, ``gate * sigmoid(up)``, made again as that module's kernel
    makes it, and the backward on the sum is that module's: the gradients returned are then ``gate``'s and ``up``'s
    of the gate, each equal to that module's backward on the summed input gradient bit for bit."""
    m, k = gate.shape
    rank = lora_a.shape[0]
    _check_group(rank, [lora_a], [draw], "_glu_dropout_grads")
    if any(t.stride(1) != 1 for t in (gate, up, g, dh)) or up.shape != gate.shape or dh.shape != gate.shape:
        raise ValueError(
            f"_glu_dropout_grads takes row-major gate, up and dh of one shape and a row-major g, not "
            f"{[(tuple(t.shape), t.stride()) for t in (gate, up, g, dh)]}."
        )
    _check_a_grads("_glu_dropout_grads", None if da_into is None else [da_into], 1, rank, gate)
    dgate = torch.empty(m, k, device=gate.device, dtype=gate.dtype)
    dup = torch.empty(m, k, device=gate.device, dtype=gate.dtype)
    da = torch.empty(rank, k, device=gate.device, dtype=gate.dtype) if da_into is None else da_into
    block_m, block_n, warps, splits = _grad_launch(m, k, 1, bits is not None)
    span = triton.cdiv(triton.cdiv(m, block_m), splits)
    splits = triton.cdiv(triton.cdiv(m, block_m), span)
    part = torch.empty(splits, 1, rank, k, device=gate.device, dtype=torch.float32)
    tensors = (g, lora_a, gate, up, dh, dgate, dup, part, da)
    strides = (g.stride(0), gate.stride(0), up.stride(0), dh.stride(0), dgate.stride(0), dup.stride(0))
    gluon = _gluon_glu_launch(m, k, bits is not None)
    if gluon is not None and _supports_gluon_grads(gate, [up, dh, g], rank, block_m, gluon[0]):
        gluon_n, gluon_warps, stages, registers = gluon
        launch(
            _glu_dropout_grad_gluon_kernel,
            (triton.cdiv(k, gluon_n), splits),
            *tensors,
            _mask_words(bits, gluon_n, part, 1)[0],
            m,
            k,
            rank,
            *strides,
            span,
            splits,
            scale,
            draw.scale,
            *draw.kernel_args(),
            RANK=rank,
            BLOCK_M=block_m,
            BLOCK_N=gluon_n,
            STAGES=stages,
            MASK_BITS=bits is not None,
            GATE=sigmoid_gate,
            num_warps=gluon_warps,
            maxnreg=registers,
        )
    else:
        launch(
            _glu_dropout_grad_kernel,
            (triton.cdiv(k, block_n), splits),
            *tensors,
            _mask_words(bits, block_n, part, 1)[0],
            m,
            k,
            rank,
            *strides,
            span,
            splits,
            scale,
            draw.scale,
            *draw.kernel_args(),
            RANK=_rank_block(rank),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            MASK_BITS=bits is not None,
            GATE=sigmoid_gate,
            num_warps=warps,
        )
    if splits > 1:
        _sum_splits(part, da, rank, k, rank * k, k, scale)
    return dgate, dup, da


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
        # Those given it, with a draw, group alike, and take the bits their forward's launch stored.
        pending: dict[tuple, list[int]] = {}
        given: dict[tuple, list[int]] = {}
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
                if draws[index] is not None:
                    given.setdefault((lora_a.shape[0], dropout_p), []).append(index)
            elif draws[index] is not None:
                pending.setdefault((lora_a.shape[0], dropout_p), []).append(index)
            else:
                downs[index] = torch.nn.functional.linear(sources[index], lora_a)
        # Each launch group's masks as bits, where the forward stores them, by the adapters that drew them.
        stored = []
        for indices in pending.values():
            bits = _mask_bits(rows, len(indices))
            made = _dropout_down(
                rows, [tensors[i * _PER_LINEAR + 1] for i in indices], [draws[i] for i in indices], bits=bits
            )
            for index, down in zip(indices, made, strict=True):
                downs[index] = down
            bits = _saved_bits(rows.shape, [draws[i] for i in indices], bits)
            if bits is not None:
                stored.append((tuple(indices), bits))
        for indices in given.values():
            bits = _given_saved_bits(rows.shape, [draws[i] for i in indices], rows.device)
            if bits is not None:
                stored.append((tuple(indices), bits))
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
        # With a draw, the input alone; otherwise the dropped input and torch's mask. Then any stored bits.
        ctx.save_for_backward(
            *(t for index in range(count) for t in (sources[index], masks[index], downs[index])),
            *(bits for _, bits in stored),
        )
        ctx.stored_bits = tuple(indices for indices, _ in stored)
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
        # A group the backward launches as its forward did reads the masks the forward stored.
        bits_of = dict(zip(ctx.stored_bits, saved[3 * count :], strict=True))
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
            group_draws = [ctx.draws[index] for index in indices]
            bits = bits_of.get(tuple(indices))
            if bits is None:
                bits = take_kept_bits(saved[3 * indices[0]].shape, group_draws)
            # Into the sum of the input gradients so far, which stays None without needs_dx.
            low_rank_dx, group_das = _dropout_grads(
                [through_b for _, through_b in members],
                [ctx.weights[index][1] for index in indices],
                saved[3 * indices[0]],
                group_draws,
                scaling,
                dx,
                bits,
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


class _SiluGluLinear(torch.autograd.Function):
    """One LoRA linear of :func:`silu_glu_linear` that the fold does not take, on the SiLU GLU of ``gate`` and ``up``,
    as fused_glu's SiLU combine and :class:`_SharedInputLinears` run them. The forward makes the GLU only where it
    computes the linear's output or low-rank activation, from up's GEMM where ``written`` holds it, and saves ``gate``
    and ``up`` in its place. The backward runs the base weight's input gradient, then :func:`_glu_dropout_grads`, which
    makes the GLU again on each tile, adds the low-rank term's input gradient and takes the GLU's backward."""

    @staticmethod
    def forward(ctx, gate, up, written, rate, weight, lora_a, lora_b, known, known_low_rank):
        scaling, dropout_p = rate
        shape = gate.shape
        width = shape[-1]
        _check_known("output", known, (*shape[:-1], weight.shape[0]), gate)
        _check_known("low-rank activation", known_low_rank, (gate.numel() // width, lora_a.shape[0]), gate)
        hidden = None
        if known is None or known_low_rank is None:
            # The function runs without grad, so the combine makes the GLU's output alone.
            hidden = GluCombine.silu()(gate, up) if written is None else written
        # Upstream's draw on the GLU's output, whose size, dtype and layout gate shares where the call makes none.
        draw = draw_dropout(gate if hidden is None else hidden, dropout_p)
        if draw is None:
            raise RuntimeError(
                f"silu_glu_linear could not draw its dropout on {tuple(shape)} {gate.dtype}, strides {gate.stride()}: "
                "supports_silu_glu_linear refuses the call."
            )
        rows = None if hidden is None else hidden.reshape(-1, width)
        if known_low_rank is None:
            bits = _mask_bits(rows, 1)
            low = _dropout_down(rows, [lora_a], [draw], bits=bits)[0]
            bits = _saved_bits(rows.shape, [draw], bits)
        else:
            low = known_low_rank
            bits = _given_saved_bits((gate.numel() // width, width), [draw], gate.device)
        if known is None:
            low_product = torch.nn.functional.linear(low, lora_b)
            known = projection_product(rows, weight.t(), low_product, scaling).view(*shape[:-1], weight.shape[0])
        ctx.save_for_backward(gate, up, low, *(() if bits is None else (bits,)))
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks.
        ctx.weights = (weight, lora_a, lora_b)
        ctx.scaling, ctx.draw = scaling, draw
        ctx.mark_non_differentiable(low)
        ctx.set_materialize_grads(False)
        return known, low

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _):
        if grad is None:
            return (None,) * 9
        gate, up, low, *saved_bits = ctx.saved_tensors
        width = gate.shape[-1]
        bits = saved_bits[0] if saved_bits else take_kept_bits((gate.numel() // width, width), [ctx.draw])
        weight, lora_a, lora_b = ctx.weights
        flat = grad.reshape(-1, grad.shape[-1])
        flat = flat if flat.stride(-1) == 1 else flat.contiguous()
        through_b = torch.mm(flat, lora_b)
        # beta=0 takes only the shape and dtype of the first argument.
        db = torch.addmm(lora_b, flat.t(), low, beta=0, alpha=ctx.scaling) if ctx.needs_input_grad[6] else None
        dgate, dup, da = _glu_dropout_grads(
            gate.reshape(-1, width),
            up.reshape(-1, width),
            through_b,
            lora_a,
            projection_product(flat, weight),
            ctx.draw,
            ctx.scaling,
            bits,
        )
        da = da if ctx.needs_input_grad[5] else None
        return dgate.view(gate.shape), dup.view(up.shape), None, None, None, da, db, None, None


def uses_lora_fold() -> bool:
    """Read per call: ``HALO_LORA_FOLD=0`` keeps every LoRA B product apart from its base GEMM."""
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


def relayable(p: torch.nn.Parameter) -> bool:
    """A whole contiguous frozen CUDA weight, a plain tensor with a storage of its own, which :func:`relay_weights` can
    move."""
    return (
        type(p.data) is torch.Tensor
        and p.is_cuda
        and not p.requires_grad
        and p.is_contiguous()
        and p.storage_offset() == 0
        and p.untyped_storage().nbytes() == p.nbytes
    )


def _foldable(p: torch.nn.Parameter) -> bool:
    """A 2-D :func:`relayable` weight, which the fold can lay out."""
    return p.dim() == 2 and relayable(p)


def _lay_out(p: torch.nn.Parameter, extra: int, column: int) -> None:
    """``p`` moved into a zeroed buffer ``extra`` columns wider than it, as the window at ``column``."""
    out, width = p.shape
    buffer = torch.zeros(out, width + extra, device=p.device, dtype=p.dtype)
    buffer[:, column : column + width].copy_(p.data)
    p.data = buffer[:, column : column + width]


def _distinct_foldable(weights: Sequence[torch.nn.Parameter]) -> bool:
    """Weights the fold can lay out together: each :func:`_foldable` with a storage of its own, of one input width and
    dtype."""
    first = weights[0]
    return (
        all(_foldable(p) for p in weights)
        and len({p.untyped_storage().data_ptr() for p in weights}) == len(weights)
        and all(p.shape[1] == first.shape[1] and p.dtype == first.dtype for p in weights)
    )


# A weight's fold layout: the parameter, the columns its buffer adds, and the column the weight starts at.
FoldMove = tuple[torch.nn.Parameter, int, int]


def plan_base_fold(gate: torch.nn.Parameter, up: torch.nn.Parameter, rank: int) -> tuple[FoldMove, ...] | None:
    """Where :func:`fold_base_weights` lays out a gate and up pair, without moving them; ``None`` where it would not."""
    if up.shape != gate.shape or not _distinct_foldable((gate, up)):
        return None
    return ((gate, rank, rank), (up, rank, 0))


def fold_base_weights(gate: torch.nn.Parameter, up: torch.nn.Parameter, rank: int) -> bool:
    """Lay out the frozen base weights of a gate and up pair, ``[out, in]`` each, for the fold: ``gate`` as the window
    past the first ``rank`` columns of an ``[out, in + rank]`` buffer and ``up`` as the window before its last
    ``rank``, the columns beside each left for its adapter's B, which each folded call copies in. Each keeps its shape
    and values. Returns whether it laid them out: both whole contiguous CUDA weights of one shape and dtype, each with
    a storage of its own."""
    plan = plan_base_fold(gate, up, rank)
    for p, extra, column in plan or ():
        _lay_out(p, extra, column)
    return plan is not None


def plan_trailing_fold(weights: Sequence[torch.nn.Parameter], rank: int) -> tuple[FoldMove, ...] | None:
    """Where :func:`fold_trailing_weights` lays out ``weights``, without moving them; ``None`` where it would not."""
    if not 1 <= len(weights) <= _LAUNCH_ADAPTERS or not _distinct_foldable(weights):
        return None
    return tuple((p, (index + 1) * rank, 0) for index, p in enumerate(weights))


def fold_trailing_weights(weights: Sequence[torch.nn.Parameter], rank: int) -> bool:
    """Lay out the frozen base weights of one to three LoRA projections on one input, ``[out_i, in]`` each, for the
    fold of their B products after the input: weight ``i`` as the window at the start of an ``[out_i, in + (i + 1) *
    rank]`` buffer, its last ``rank`` columns left for its adapter's B, which each folded call copies in, and zeros
    between. Each keeps its shape and values. Returns whether it laid them out: whole contiguous CUDA weights of one
    input width and dtype, each with a storage of its own."""
    plan = plan_trailing_fold(weights, rank)
    for p, extra, column in plan or ():
        _lay_out(p, extra, column)
    return plan is not None


def relay_weights(moves: Sequence[FoldMove], others: Sequence[torch.nn.Parameter]) -> None:
    """Lay out each weight of ``moves`` for its fold and copy each of ``others``, :func:`relayable` weights, into a
    storage of its own, one weight at a time in the order their memory lies on the device. The memory each weight
    leaves then joins the free run behind the weights before it, which the caching allocator hands the next buffers
    that fit, so the weights stay packed. Laid out in place, each wider buffer would leave its old weight's memory as a
    gap between weights that stay where they are, which a step's tensors then fill in pieces, raising the memory the
    allocator reserves above what they use."""
    planned = {id(p) for p, _, _ in moves}
    if len(planned) != len(moves) or any(id(p) in planned or not relayable(p) for p in others):
        raise ValueError("relay_weights takes each weight once, and others only relayable weights.")
    for p, extra, column in sorted([*moves, *((p, 0, 0) for p in others)], key=lambda move: move[0].data_ptr()):
        if extra:
            _lay_out(p, extra, column)
        else:
            p.data = p.data.clone()


@dataclass(frozen=True)
class _FoldLayout:
    """Where a fold lays out an input ``width`` wide beside the low-rank activations of its LoRA projections: the input
    ``lead`` columns into a buffer ``total`` wide; for each LoRA projection in order, the buffer's columns its GEMM
    reads, ``[start, stop)``, its base weight's buffer being as wide with the base weight at ``lead - start``, and the
    column its low-rank activation starts at, which its B faces in that GEMM; and the order of the backward's products
    into a gradient buffer of the same layout. ``key`` names the layout for the row counts it folds at."""

    key: tuple[str, int]
    lead: int
    total: int
    windows: tuple[tuple[int, int], ...]
    slots: tuple[int, ...]
    backward: tuple[int, ...]


def _pair_layout(width: int, rank: int) -> _FoldLayout:
    """A gate and up pair: ``[low_gate | x | low_up]``, gate over the first ``width + rank`` columns and up over the
    last, gate's product first in the backward."""
    return _FoldLayout(
        ("pair", 2), rank, width + 2 * rank, ((0, width + rank), (rank, width + 2 * rank)), (0, width + rank), (0, 1)
    )


def _trailing_layout(width: int, rank: int, count: int) -> _FoldLayout:
    """``count`` projections: ``[x | low_0 | low_1 | ...]``, projection ``i`` over the first ``width + (i + 1) * rank``
    columns, the zeros of its base weight's buffer facing the low-rank activations before its own; the widest's product
    first in the backward."""
    return _FoldLayout(
        ("trailing", count),
        0,
        width + count * rank,
        tuple((0, width + (index + 1) * rank) for index in range(count)),
        tuple(width + index * rank for index in range(count)),
        tuple(reversed(range(count))),
    )


def _lies_in(weight: torch.Tensor, layout: _FoldLayout, index: int) -> bool:
    """Whether ``weight`` sits where ``layout`` puts the base weight of its LoRA projection ``index``."""
    found = fold_window(weight)
    if found is None:
        return False
    buffer, column = found
    start, stop = layout.windows[index]
    return buffer.shape[1] == stop - start and column == layout.lead - start


def _layout_of(linears: Sequence[LinearWeights], width: int) -> tuple[int, _FoldLayout] | None:
    """The adapters' rank and the layout the base weights of ``linears``' LoRA projections lie in, by
    :func:`fold_base_weights` or :func:`fold_trailing_weights`, for an input ``width`` wide: one to three LoRA linears of
    one rank, scale and rate, frozen linears only beside a trailing layout's; ``None`` for weights in no fold's
    layout."""
    lora = [linear for linear in linears if linear.lora_a is not None]
    if not 1 <= len(lora) <= _LAUNCH_ADAPTERS:
        return None
    first = lora[0]
    rank = first.lora_a.shape[0]
    if any(
        linear.lora_a.shape[0] != rank or (linear.scaling, linear.dropout_p) != (first.scaling, first.dropout_p)
        for linear in lora
    ):
        return None
    layouts = [_trailing_layout(width, rank, len(lora))]
    if len(lora) == 2 == len(linears):
        layouts.insert(0, _pair_layout(width, rank))
    for layout in layouts:
        if all(_lies_in(linear.weight, layout, index) for index, linear in enumerate(lora)):
            return rank, layout
    return None


def _on_fold_layout(x: torch.Tensor, linears: Sequence[LinearWeights]) -> bool:
    """Whether ``x`` sits in a buffer :func:`folded_input` laid out for ``linears``, whose weights lie in a fold's
    layout."""
    laid_out = _layout_of(linears, x.shape[-1]) if x.dim() >= 2 else None
    return laid_out is not None and _fold_rows(x, laid_out[1]) is not None


def _fold_layout(like: torch.Tensor, linears: Sequence[LinearWeights]) -> tuple[int, _FoldLayout] | None:
    """The adapters' rank and the layout where the fold takes ``linears`` on an input shaped as ``like``: LoRA
    projections laid out for it (see :func:`_layout_of`) at a rate in (0, 1), every weight and adapter of ``like``'s
    width, dtype and device, at a row count the fold runs faster at in that layout, on the fused dropout's kernels;
    ``None`` otherwise."""
    if not (uses_lora_fold() and uses_fused_dropout()) or like.dim() < 2:
        return None
    width = like.shape[-1]
    found = _layout_of(linears, width)
    if found is None:
        return None
    rank, layout = found
    rows = like.numel() // width if width else 0
    lora = [linear for linear in linears if linear.lora_a is not None]
    if (
        any(linear.weight.dim() != 2 or linear.weight.shape[1] != width for linear in linears)
        or any(
            linear.lora_a.shape != (rank, width) or linear.lora_b.shape != (linear.weight.shape[0], rank)
            for linear in lora
        )
        or any(
            t.dtype != like.dtype or t.device != like.device
            for linear in linears
            for t in (linear.weight, linear.lora_a, linear.lora_b)
            if t is not None
        )
        or not 0.0 < lora[0].dropout_p < 1.0
        or not supports_fused_dropout(rows, width, rank, like.dtype, like.device)
        or not folds_lora_at(rows, like.device, layout.key, width)
    ):
        return None
    return rank, layout


def folded_input(like: torch.Tensor, linears: Sequence[LinearWeights]) -> torch.Tensor | None:
    """Where :func:`shared_input_linears` folds ``linears`` on an input shaped as ``like``, an empty input of that shape
    laid out beside the columns the adapters' low-rank activations take, as the fold's layout puts it, for the call
    before to write its output into; ``None`` where the fold does not take them."""
    found = _fold_layout(like, linears)
    if found is None:
        return None
    _, layout = found
    width = like.shape[-1]
    buffer = torch.empty(*like.shape[:-1], layout.total, device=like.device, dtype=like.dtype)
    return buffer[..., layout.lead : layout.lead + width]


def _fold_rows(x: torch.Tensor, layout: _FoldLayout) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``x`` as ``[rows, in]`` and the buffer :func:`folded_input` laid it out in for ``layout``; ``None`` where it sits
    any other way."""
    try:
        rows = x.view(-1, x.shape[-1])
    except RuntimeError:
        return None
    start = rows.storage_offset() - layout.lead
    nbytes = (start + rows.shape[0] * layout.total) * x.element_size()
    if (
        rows.stride() != (layout.total, 1)
        or start < 0
        or x.untyped_storage().nbytes() < nbytes
        or (rows.data_ptr() - layout.lead * x.element_size()) % 16
    ):
        return None
    return rows, torch.as_strided(rows, (rows.shape[0], layout.total), (layout.total, 1), start)


def _glu_product(
    a: torch.Tensor, b: torch.Tensor, gate: torch.Tensor, then: Sequence[LinearWeights]
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """The SiLU GLU of ``gate`` and ``a @ b``, written into an input :func:`folded_input` lays out for ``then`` or a
    new one, and the product, where ``projection_glu_product`` runs them; ``(None, None)`` otherwise."""
    hidden = folded_input(gate, then) if then else None
    hidden = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype) if hidden is None else hidden
    width = gate.shape[-1]
    up = projection_glu_product(a, b, gate.reshape(-1, width), hidden.view(-1, width))
    return (None, None) if up is None else (hidden, up)


@contextlib.contextmanager
def writing_grads_into(params: Sequence[torch.Tensor], views: Sequence[torch.Tensor]) -> Iterator[None]:
    """Inside, a folded projection's backward writes the gradient it makes of each of ``params`` into that tensor's
    view of ``views`` and returns the view, where it would make a tensor of its own: a layer graph's backward, which
    leaves its parameters' gradients in one buffer, then copies none of them there. Each view takes one gradient, so
    another gradient of the same tensor, which autograd adds to the first out of place, gets a tensor of its own.
    Raises ``ValueError`` on a view not contiguous or not of its tensor's shape, dtype and device, and ``RuntimeError``
    inside another."""
    global _grad_views
    if _grad_views is not None:
        raise RuntimeError("writing_grads_into does not nest: each view must take one gradient.")
    for p, view in zip(params, views, strict=True):
        if view.shape != p.shape or view.dtype != p.dtype or view.device != p.device or not view.is_contiguous():
            raise ValueError(
                f"writing_grads_into takes a contiguous view of each tensor's shape, dtype and device: "
                f"{tuple(view.shape)} {view.stride()} {view.dtype} on {view.device} for {tuple(p.shape)} {p.dtype} "
                f"on {p.device}."
            )
    _grad_views = {id(p): (p, view) for p, view in zip(params, views, strict=True)}
    try:
        yield
    finally:
        _grad_views = None


def _take_grad_view(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
    """The view :func:`writing_grads_into` gave ``t``'s gradient, taken, where no backward took it yet and the
    backward makes that gradient in its ``dtype``; else ``None``."""
    entry = None if _grad_views is None else _grad_views.get(id(t))
    if entry is None or entry[0] is not t or entry[1].dtype != dtype:
        return None
    del _grad_views[id(t)]
    return entry[1]


class _Folded(torch.autograd.Function):
    """The linears of :func:`shared_input_linears` with each LoRA B product folded into its base GEMM along the inner
    dimension, on an input :func:`folded_input` laid out: a gate and up pair on ``[s * low_gate | x | s * low_up]``
    over weights ``[B_gate | W_gate]`` and ``[W_up | B_up]``, or one to three projections on ``[x | s * low_0 | ...]``
    over ``[W_i | 0 | B_i]``, frozen linears beside them reading ``x`` alone. Each LoRA output is one GEMM, with no
    product of the low-rank activation stored and read back. The backward writes every product's input gradient into
    one buffer of the input's layout, the first product over all of it and the rest added over their own columns, which
    leaves each adapter's ``grad @ B`` in its low-rank columns and the input gradient beside them. Given ``glu_then``,
    the linears the pair's GLU feeds, up's GEMM also writes the SiLU GLU of gate's output and its own where
    :func:`_glu_product` runs it, returned last, else ``None`` there. Given ``gate`` and ``up``, the input is their
    SiLU GLU under one LoRA projection, and the backward takes the GLU's backward with the dropout's in
    :func:`_glu_dropout_grads`, which makes the GLU again from them, returning their gradients in place of the
    input's. Inside :func:`writing_grads_into`, the backward writes each adapter's A and B gradients into their
    views."""

    @staticmethod
    def forward(ctx, x, rank, layout, rate, glu_then, gate, up, *tensors):
        scaling, dropout_p = rate
        linears = [tensors[start : start + _PER_LINEAR] for start in range(0, len(tensors), _PER_LINEAR)]
        if gate is not None and len(linears) != 1:
            raise ValueError(f"A folded GLU's backward takes one LoRA projection on the GLU, not {len(linears)}.")
        lora = [index for index, (_, a, *_) in enumerate(linears) if a is not None]
        shape = x.shape
        rows, padded = _fold_rows(x, layout)
        for weight, _, _, known, low in linears:
            _check_known("output", known, (*shape[:-1], weight.shape[0]), x)
            _check_known("low-rank activation", low, (rows.shape[0], rank), x)
        given = [linears[index][4] for index in lora]
        if any(low is None for low in given) and any(low is not None for low in given):
            raise ValueError("Folded LoRA projections take known low-rank activations for all of them or none.")
        # Upstream's order, on the contiguous input upstream's dropout takes.
        draws = [draw_dropout(rows, dropout_p, strided=True) for _ in lora]
        if any(draw is None for draw in draws):
            raise RuntimeError(
                "Folded LoRA projections could not draw their dropout, as during a CUDA graph capture outside "
                "drawing_into_graph. HALO_LORA_FOLD=0 keeps them unfolded."
            )
        slots = [padded[:, column : column + rank] for column in layout.slots]
        buffers = [fold_window(linears[index][0])[0] for index in lora]
        # The optimizer steps B in place between calls: each call copies it beside the base weight its GEMM reads.
        copy_into_folds(
            [linears[index][2] for index in lora],
            [
                buffer[:, column - start : column - start + rank]
                for buffer, (start, _), column in zip(buffers, layout.windows, layout.slots, strict=True)
            ],
        )
        if given[0] is None:
            bits = _mask_bits(rows, len(lora))
            _dropout_down(rows, [linears[index][1] for index in lora], draws, scaling, slots, bits)
            bits = _saved_bits(rows.shape, draws, bits)
            lows = tuple(slots)
        else:
            bits = _given_saved_bits(rows.shape, draws, rows.device)
            if any(linears[index][3] is None for index in lora):
                for slot, low in zip(slots, given, strict=True):
                    slot.copy_(low)
            lows = tuple(given)
        folded = dict(zip(lora, zip(buffers, layout.windows, strict=True), strict=True))
        outs = []
        hidden = None
        for index, (weight, _, _, known, _) in enumerate(linears):
            if known is not None:
                outs.append(known)
            elif index in folded:
                buffer, (start, stop) = folded[index]
                out = None
                if glu_then is not None and index == 1:
                    hidden, out = _glu_product(padded[:, start:stop], buffer.t(), outs[0], glu_then)
                if out is None:
                    out = projection_product(padded[:, start:stop], buffer.t())
                outs.append(out.view(*shape[:-1], -1))
            else:
                outs.append(projection_product(rows, weight.t()).view(*shape[:-1], -1))
        # The GLU's backward reads gate's and up's outputs in place of the input.
        ctx.save_for_backward(*((rows,) if gate is None else (gate, up)), *lows, *(() if bits is None else (bits,)))
        ctx.stored_bits, ctx.glu, ctx.sigmoid_gate = bits is not None, gate is not None, False
        # Frozen or updated only after the backward: held as they are, past the saved-tensor hooks, and the buffers
        # found again from the base weights, which the recompute stash may point elsewhere in between.
        ctx.weights = tuple((weight, a, b) for weight, a, b, _, _ in linears)
        ctx.lora, ctx.layout, ctx.shape, ctx.rank, ctx.scaling, ctx.draws = lora, layout, shape, rank, scaling, draws
        ctx.mark_non_differentiable(*lows, *(() if hidden is None else (hidden,)))
        ctx.set_materialize_grads(False)
        return (*outs, *lows, *(() if glu_then is None else (hidden,)))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        saved = ctx.saved_tensors
        # The input's rows, or gate's and up's outputs as rows where the input is their GLU.
        inputs = [t.reshape(-1, t.shape[-1]) for t in saved[: 2 if ctx.glu else 1]]
        lows = list(saved[len(inputs) :])
        bits = lows.pop() if ctx.stored_bits else take_kept_bits(inputs[0].shape, ctx.draws)
        layout, lora, rank = ctx.layout, ctx.lora, ctx.rank
        like = inputs[0]
        m, width = like.shape
        flat = {}
        for index, (grad, (weight, a, _)) in enumerate(zip(grads[: len(ctx.weights)], ctx.weights, strict=True)):
            if grad is None:
                if a is None:
                    continue
                grad = torch.zeros(m, weight.shape[0], device=like.device, dtype=like.dtype)
            grad = grad.reshape(-1, grad.shape[-1])
            flat[index] = grad if grad.stride(-1) == 1 else grad.contiguous()
        padded = torch.empty(m, layout.total, device=like.device, dtype=like.dtype)
        for order, position in enumerate(layout.backward):
            index = lora[position]
            start, stop = layout.windows[position]
            if order == 0:
                # Columns the first product does not write start at zero.
                padded[:, :start].zero_()
                padded[:, stop:].zero_()
            buffer = fold_window(ctx.weights[index][0])[0]
            projection_product(flat[index], buffer, padded[:, start:stop], beta=1.0 if order else 0.0)
        into = padded[:, layout.lead : layout.lead + width]
        for index, (weight, a, _) in enumerate(ctx.weights):
            if a is None and index in flat:
                projection_product(flat[index], weight, into, beta=1.0)
        gs = [padded[:, column : column + rank] for column in layout.slots]
        lora_as = [ctx.weights[index][1] for index in lora]
        needs = ctx.needs_input_grad
        a_views = [
            _take_grad_view(a, like.dtype) if needs[8 + index * _PER_LINEAR] else None
            for a, index in zip(lora_as, lora, strict=True)
        ]
        if ctx.glu:
            dgate, dup, da = _glu_dropout_grads(
                *inputs, gs[0], lora_as[0], into, ctx.draws[0], ctx.scaling, bits, a_views[0], ctx.sigmoid_gate
            )
            dx, das = None, [da]
            glu_grads = (dgate.view(ctx.shape) if needs[5] else None, dup.view(ctx.shape) if needs[6] else None)
        else:
            da_into = None
            if any(view is not None for view in a_views):
                da_into = [
                    torch.empty(rank, width, device=like.device, dtype=like.dtype) if view is None else view
                    for view in a_views
                ]
            dx, das = _dropout_grads(gs, lora_as, like, ctx.draws, ctx.scaling, into, bits, da_into)
            dx, glu_grads = dx.view(ctx.shape) if needs[0] else None, (None, None)
        # The low-rank activations hold the scale already.
        out = []
        for index, (_, _, b) in enumerate(ctx.weights):
            first = 7 + index * _PER_LINEAR
            if index not in lora:
                out += [None] * _PER_LINEAR
                continue
            position = lora.index(index)
            db = None
            if needs[first + 2]:
                db = torch.addmm(b, flat[index].t(), lows[position], beta=0, out=_take_grad_view(b, b.dtype))
            out += [None, das[position] if needs[first + 1] else None, db, None, None]
        return dx, None, None, None, None, *glu_grads, *out


def _shared_input(
    x: torch.Tensor,
    linears: Sequence[LinearWeights],
    known: Sequence[torch.Tensor | None] | None,
    known_low_ranks: Sequence[torch.Tensor | None] | None,
    glu_then: tuple[LinearWeights, ...] | None,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None], torch.Tensor | None]:
    count = len(linears)
    known = (None,) * count if known is None else known
    known_low_ranks = (None,) * count if known_low_ranks is None else known_low_ranks
    tensors = []
    for linear, given, given_low_rank in zip(linears, known, known_low_ranks, strict=True):
        if linear.lora_a is None and given_low_rank is not None:
            raise ValueError("shared_input_linears was given a known low-rank activation for a frozen linear.")
        tensors += (linear.weight, linear.lora_a, linear.lora_b, given, given_low_rank)
    rates = tuple((linear.scaling, linear.dropout_p) for linear in linears)
    on_layout = _on_fold_layout(x, linears)
    found = _fold_layout(x, linears) if on_layout else None
    lora = [index for index, linear in enumerate(linears) if linear.lora_a is not None]
    written = None
    if found is not None and len({known_low_ranks[index] is None for index in lora}) == 1:
        rank, layout = found
        first = linears[lora[0]]
        # The pair's up GEMM runs after gate's, whose output its epilogue reads.
        glu = glu_then if layout.key == ("pair", 2) and lora == [0, 1] else None
        results = _Folded.apply(x, rank, layout, (first.scaling, first.dropout_p), glu, None, None, *tensors)
        if glu is not None:
            *results, written = results
    else:
        if on_layout:
            if any(low_rank is not None for low_rank in known_low_ranks):
                raise RuntimeError(
                    "A recompute was given low-rank activations for LoRA projections whose input is laid out for a "
                    "fold that does not take them: its forward may have folded them, scale and all. Something changed "
                    "between the forward and its backward. HALO_LORA_FOLD=0 lays out nothing."
                )
            # Laid out for a fold that does not run: upstream's dropout takes the contiguous input the buffer stands
            # for.
            x = x.contiguous()
        results = _SharedInputLinears.apply(x, rates, *tensors)
    made = iter(results[count:])
    return list(results[:count]), [None if linear.lora_a is None else next(made) for linear in linears], written


def shared_input_linears(
    x: torch.Tensor,
    linears: Sequence[LinearWeights],
    known: Sequence[torch.Tensor | None] | None = None,
    known_low_ranks: Sequence[torch.Tensor | None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Each of ``linears`` on ``x``, ``x @ weight.T + scaling * (dropout(x) @ lora_a.T) @ lora_b.T`` or, without an
    adapter, ``x @ weight.T``, in ``x``'s dtype, which every weight shares; and each LoRA linear's low-rank activation
    ``dropout(x) @ lora_a.T`` as ``[tokens, rank]``, ``None`` for a frozen one; LoRA projections on an input
    :func:`folded_input` laid out run folded, frozen linears beside them, their low-rank activations times the scale. The
    dropouts draw in the order of ``linears``, and the input gradients of all of them sum in one buffer. ``known`` and
    ``known_low_ranks``, by linear, are those results of an earlier call on the same input at the same generator state,
    as a checkpoint's recompute makes: a linear given them returns them and computes only what its backward reads.
    Raises on a known result of another shape, dtype or device, a known low-rank activation for a frozen linear, or
    known low-rank activations on an input laid out for a fold that does not run, which may hold the scale."""
    outs, low_ranks, _ = _shared_input(x, linears, known, known_low_ranks, None)
    return outs, low_ranks


def shared_input_silu_glu(
    x: torch.Tensor,
    linears: Sequence[LinearWeights],
    then: Sequence[LinearWeights],
    known: Sequence[torch.Tensor | None] | None = None,
    known_low_ranks: Sequence[torch.Tensor | None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None], torch.Tensor | None]:
    """:func:`shared_input_linears` on a gate and an up linear, and the SiLU GLU of their outputs where up's GEMM wrote
    it beside its output (``projection_glu_product``), into an input :func:`folded_input` lays out for the linears
    ``then`` or a new one: where the pair fold runs both and computes up's output. ``None`` otherwise, for the caller's
    own combine. The GLU is fused_glu's SiLU combine bit for bit, which takes it as written."""
    return _shared_input(x, linears, known, known_low_ranks, tuple(then))


def supports_silu_glu_linear(gate: torch.Tensor, linear: LinearWeights) -> bool:
    """Whether :func:`silu_glu_linear` runs ``linear`` on the SiLU GLU of a gate output shaped as ``gate`` and an up
    output of its shape: a LoRA linear whose dropout the fused kernels draw, as :func:`shared_input_linears` would run
    it on the GLU's output, folded or not, on fused_glu's kernels, its weights of ``gate``'s dtype and device, ``gate``
    contiguous and 16-byte aligned and its width a multiple of 64, so a row's stored mask bits fill the backward's
    words, where a draw can draw at this point. Draws nothing."""
    if linear.lora_a is None or gate.dim() < 2 or not gate.is_cuda:
        return False
    width = gate.shape[-1]
    rank = linear.lora_a.shape[0]
    return (
        fused_glu_enabled()
        and uses_fused_dropout()
        and 0.0 < linear.dropout_p < 1.0
        and gate.is_contiguous()
        and gate.data_ptr() % 16 == 0
        and width % 64 == 0
        and linear.weight.dim() == 2
        and linear.weight.shape[1] == width
        and linear.lora_a.shape == (rank, width)
        and linear.lora_b.shape == (linear.weight.shape[0], rank)
        and all(
            t.dtype == gate.dtype and t.device == gate.device for t in (linear.weight, linear.lora_a, linear.lora_b)
        )
        and supports_fused_dropout(gate.numel() // width, width, rank, gate.dtype, gate.device)
        and supports_dropout_draw_now(gate.device)
    )


def silu_glu_linear(
    gate: torch.Tensor,
    up: torch.Tensor,
    written: torch.Tensor | None,
    linear: LinearWeights,
    known: torch.Tensor | None = None,
    known_low_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`shared_input_linears` of the LoRA ``linear`` on fused_glu's SiLU GLU of ``gate`` and ``up``, its output
    and low-rank activation, the GLU's output made only where the call computes either, which ``known`` and
    ``known_low_rank`` give. ``written`` is that GLU where up's GEMM wrote it (``shared_input_silu_glu``), into the
    input the fold lays out where the fold takes ``linear``. Unfolded, the GLU's output is not kept; folded, the call
    runs on the fold's buffer, as that call does on the GLU's output there, and the low-rank activation holds the
    scale. An input the fold cannot read as rows of its buffer, as on a single row, runs unfolded, as that call runs
    it. The forward equals the combine and that call bit for bit, and so do the low-rank weights' gradients; the
    backward takes the base weight's input gradient first and adds the low-rank term's to it in one rounding, as the
    fold's backward does, then the GLU's backward on the sum, without storing the GLU's input gradient. Raises where
    :func:`supports_silu_glu_linear` refuses the call, or on a ``written`` or ``up`` of another shape, dtype or device
    than ``gate``."""
    if not supports_silu_glu_linear(gate, linear):
        raise ValueError(
            f"silu_glu_linear does not run a linear {tuple(linear.weight.shape)} on a GLU {tuple(gate.shape)} "
            f"{gate.dtype} on {gate.device}: supports_silu_glu_linear refuses it."
        )
    for name, t in (("up", up), ("written", written)):
        if t is not None and (t.shape != gate.shape or t.dtype != gate.dtype or t.device != gate.device):
            raise ValueError(
                f"silu_glu_linear takes {name} {tuple(t.shape)} {t.dtype} on {t.device} of the gate's "
                f"{tuple(gate.shape)} {gate.dtype} on {gate.device}."
            )
    rate = (linear.scaling, linear.dropout_p)
    tensors = (linear.weight, linear.lora_a, linear.lora_b, known, known_low_rank)
    found = _fold_layout(gate, [linear])
    hidden = None
    if found is not None:
        hidden = folded_input(gate, [linear]) if written is None else written
    # The fold reads its input as rows of its buffer, which a single row's view, contiguous, does not show.
    if hidden is None or not _on_fold_layout(hidden, [linear]):
        return _SiluGluLinear.apply(gate, up, written, rate, *tensors)
    if written is None and (known is None or known_low_rank is None):
        # Outside autograd: the fold's backward takes the GLU's backward from gate and up.
        with torch.no_grad():
            GluCombine.silu()(gate, up, hidden)
    rank, layout = found
    return _Folded.apply(hidden, rank, layout, rate, None, gate, up, *tensors)


class _GateFolded(_Folded):
    """:class:`_Folded` of one LoRA projection on gated_attention's sigmoid gate of ``gate`` by ``up``, passed in
    their places: its input the gate's output, which the caller wrote into the fold's buffer, or left unwritten where
    the call computes neither the output nor the low-rank activation. The backward takes the gate's backward with the
    dropout's in :func:`_glu_dropout_grads`, which makes the gate's output again from them."""

    @staticmethod
    def forward(ctx, x, rank, layout, rate, glu_then, gate, up, *tensors):
        results = _Folded.forward(ctx, x, rank, layout, rate, glu_then, gate, up, *tensors)
        ctx.sigmoid_gate = True
        return results


def uses_gate_fold() -> bool:
    """Read per call: ``HALO_GATE_FOLD=0`` keeps the attention's sigmoid gate an autograd node of its own before the
    fold of the projection after it."""
    return env_flag("HALO_GATE_FOLD", True)


def sigmoid_gate_input(x: torch.Tensor, gate: torch.Tensor, linear: LinearWeights) -> torch.Tensor | None:
    """Where :func:`sigmoid_gate_linear` runs ``linear`` on gated_attention's sigmoid gate of ``x`` by ``gate``, the
    empty input :func:`folded_input` lays out for its fold, shaped as ``x``, for that call; ``None`` where it does not,
    and the caller gates ``x`` itself. It runs a LoRA linear the fold takes alone on ``x``, where the fold reads that
    input as rows of its buffer, on ``x`` and ``gate`` of one shape, dtype and device, both contiguous and 16-byte
    aligned, of a width a multiple of 64, so a row's stored mask bits fill the backward's words, under
    ``HALO_GATE_FOLD`` unset or 1, where a draw can draw at this point. The backward makes the gate's output again from
    ``x`` and ``gate``, which it saves, so neither may be an inference tensor, which autograd does not save, or sit in
    the storage of ``linear``'s weight, which the fold's copy of B writes after the gate. Draws nothing."""
    if (
        not uses_gate_fold()
        or linear.lora_a is None
        or x.dim() < 2
        or not x.is_cuda
        or gate.shape != x.shape
        or gate.dtype != x.dtype
        or gate.device != x.device
        or not x.is_contiguous()
        or not gate.is_contiguous()
        or x.data_ptr() % 16
        or gate.data_ptr() % 16
        or x.shape[-1] % 64
        or x.is_inference()
        or gate.is_inference()
        or linear.weight.untyped_storage().data_ptr() in {t.untyped_storage().data_ptr() for t in (x, gate)}
        or not supports_dropout_draw_now(x.device)
    ):
        return None
    hidden = folded_input(x, [linear])
    # The fold reads its input as rows of its buffer, which a single row's view, contiguous, does not show.
    return hidden if hidden is not None and _on_fold_layout(hidden, [linear]) else None


def sigmoid_gate_linear(
    x: torch.Tensor,
    gate: torch.Tensor,
    hidden: torch.Tensor,
    linear: LinearWeights,
    known: torch.Tensor | None = None,
    known_low_rank: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`shared_input_linears` of the LoRA ``linear`` on gated_attention's ``sigmoid_gate(x, gate)``, folded on
    ``hidden``, the input :func:`sigmoid_gate_input` laid out: its output and low-rank activation, which holds the
    scale. The gate writes ``hidden`` only where the call computes either, which ``known`` and ``known_low_rank``
    give, and the call saves ``x`` and ``gate`` in its place. The backward takes the base weight's input gradient and
    adds the low-rank term's in one rounding, as the fold's backward does, then the gate's backward on the sum in the
    same kernel, without storing the gate's output gradient. The output, low-rank activation, generator state and every
    gradient equal those of ``sigmoid_gate`` into ``hidden`` and that call bit for bit. Raises ``ValueError`` on a
    ``hidden`` the fold does not read for ``linear`` on ``x``, or a ``gate`` of another shape, dtype or device."""
    found = _fold_layout(x, [linear])
    if (
        found is None
        or (gate.shape, gate.dtype, gate.device) != (x.shape, x.dtype, x.device)
        or hidden.shape != x.shape
        or not _on_fold_layout(hidden, [linear])
    ):
        raise ValueError(
            f"sigmoid_gate_linear runs on the input sigmoid_gate_input lays out for a linear "
            f"{tuple(linear.weight.shape)} on {tuple(x.shape)} {x.dtype} and a gate like it, not on "
            f"{tuple(hidden.shape)} {hidden.stride()} with a gate {tuple(gate.shape)} {gate.dtype} on {gate.device}."
        )
    if known is None or known_low_rank is None:
        # Outside autograd: the fold's backward takes the gate's backward from x and gate.
        with torch.no_grad():
            sigmoid_gate(x, gate, hidden)
    rank, layout = found
    rate = (linear.scaling, linear.dropout_p)
    tensors = (linear.weight, linear.lora_a, linear.lora_b, known, known_low_rank)
    return _GateFolded.apply(hidden, rank, layout, rate, None, x, gate, *tensors)


def warm_lora_linear_kernels(device: torch.device, dtype: torch.dtype, in_features: int, rank: int) -> None:
    """Compile the dropout's kernels for inputs ``in_features`` wide under an adapter of ``rank``: the backward on
    torch's mask, and, where the call can rebuild the mask, the fused forward and backward, each also on the masks as
    bits where the width stores them. Rank-local, and draws nothing from a generator."""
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
    stores = (False, True) if in_features % _BITS_ALIGN == 0 else (False,)
    # Each launch also on the tiles launches over more rows than the warm-up's take, which their launches pick by rows.
    for store, tile_rows in itertools.product(stores, (None, *(bound + 1 for bound in _TILE_ROW_BOUNDS))):
        with _picking_tiles_for(tile_rows):

            def bits(m: int, count: int, store: bool = store) -> torch.Tensor | None:
                return torch.zeros(count, m, in_features // 8, device=device, dtype=torch.uint8) if store else None

            _dropout_down(rows, [lora_a], [draw], bits=bits(16, 1))
            # Adapters a launch takes together sit a row count's ranks apart, a distance the kernel specializes on:
            # under a rank that is no multiple of 16, an odd row count runs another binary.
            _dropout_down(torch.zeros(17, in_features, **options), [lora_a] * 2, [draw] * 2, bits=bits(17, 2))
            # The fold's layouts: the input beside its adapters' low-rank activations in one wider buffer, and their
            # input gradients read from and added into another.
            trailing = (_trailing_layout(in_features, rank, count) for count in range(1, _LAUNCH_ADAPTERS + 1))
            for layout in (_pair_layout(in_features, rank), *trailing):
                count = len(layout.slots)
                padded, grads = torch.zeros(16, layout.total, **options), torch.zeros(16, layout.total, **options)
                window = slice(layout.lead, layout.lead + in_features)
                slots = [slice(column, column + rank) for column in layout.slots]
                stored = bits(16, count)
                _dropout_down(
                    padded[:, window],
                    [lora_a] * count,
                    [draw] * count,
                    2.0,
                    [padded[:, slot] for slot in slots],
                    stored,
                )
                # Each B beside its base weight, as a folded call copies it, into a buffer as wide as the weight's
                # window.
                targets = [
                    torch.zeros(16, stop - start, **options)[:, column - start : column - start + rank]
                    for (start, stop), column in zip(layout.windows, layout.slots, strict=True)
                ]
                copy_into_folds([torch.zeros(16, rank, **options)] * count, targets)
                _dropout_grads(
                    [grads[:, slot] for slot in slots],
                    [lora_a] * count,
                    padded[:, window],
                    [draw] * count,
                    2.0,
                    grads[:, window],
                    stored,
                )
            # Each count of adapters a launch takes, alone and adding into the input gradient of the linears before it.
            for adapters in range(1, _LAUNCH_ADAPTERS + 1):
                for into in (None, torch.zeros_like(rows)):
                    _dropout_grads(
                        [torch.zeros(16, rank, **options)] * adapters,
                        [lora_a] * adapters,
                        rows,
                        [draw] * adapters,
                        2.0,
                        into,
                        bits(16, adapters),
                    )


def warm_silu_glu_linear_kernels(device: torch.device, dtype: torch.dtype, width: int, rank: int) -> None:
    """Compile :func:`silu_glu_linear`'s backward kernel for a GLU ``width`` wide under an adapter of ``rank``, on
    every tile a launch picks by its rows, unfolded and folded, where the fused dropout takes that width. Draws nothing
    from a generator."""
    if not supports_fused_dropout(16, width, rank, dtype, device):
        return
    options = {"device": device, "dtype": dtype}
    # A state of the warm-up's own, as warm_lora_linear_kernels draws.
    buffer = torch.zeros(2, dtype=torch.int64, device=device)
    draw = DropoutDraw(seed=0, offset=0, buffer=buffer, from_buffer=False, threads=4096, threshold=1 << 31, scale=2.0)
    gate = torch.zeros(16, width, **options)
    # The low-rank term's gradient and the base product's input gradient alone, and as the fold's backward writes them:
    # columns of one wider buffer.
    layout = _trailing_layout(width, rank, 1)
    padded = torch.zeros(16, layout.total, **options)
    grads = (
        (torch.zeros(16, rank, **options), torch.zeros_like(gate)),
        (padded[:, layout.slots[0] : layout.slots[0] + rank], padded[:, layout.lead : layout.lead + width]),
    )
    stores = (False, True) if width % _BITS_ALIGN == 0 else (False,)
    tiles = (None, *(bound + 1 for bound in _TILE_ROW_BOUNDS))
    for store, tile_rows, (g, dh) in itertools.product(stores, tiles, grads):
        with _picking_tiles_for(tile_rows):
            _glu_dropout_grads(
                gate,
                torch.zeros_like(gate),
                g,
                torch.zeros(rank, width, **options),
                dh,
                draw,
                2.0,
                torch.zeros(1, 16, width // 8, device=device, dtype=torch.uint8) if store else None,
            )


def warm_sigmoid_gate_linear_kernels(device: torch.device, dtype: torch.dtype, width: int, rank: int) -> None:
    """Compile :func:`sigmoid_gate_linear`'s backward kernel for a gate ``width`` wide under an adapter of ``rank``, on
    every tile a launch picks by its rows, on the gradients the fold lays out, where the fused dropout takes that
    width. Draws nothing from a generator."""
    if not supports_fused_dropout(16, width, rank, dtype, device):
        return
    options = {"device": device, "dtype": dtype}
    # A state of the warm-up's own, as warm_lora_linear_kernels draws.
    buffer = torch.zeros(2, dtype=torch.int64, device=device)
    draw = DropoutDraw(seed=0, offset=0, buffer=buffer, from_buffer=False, threads=4096, threshold=1 << 31, scale=2.0)
    x = torch.zeros(16, width, **options)
    layout = _trailing_layout(width, rank, 1)
    padded = torch.zeros(16, layout.total, **options)
    g, dx = padded[:, layout.slots[0] : layout.slots[0] + rank], padded[:, layout.lead : layout.lead + width]
    stores = (False, True) if width % _BITS_ALIGN == 0 else (False,)
    for store, tile_rows in itertools.product(stores, (None, *(bound + 1 for bound in _TILE_ROW_BOUNDS))):
        with _picking_tiles_for(tile_rows):
            _glu_dropout_grads(
                x,
                torch.zeros_like(x),
                g,
                torch.zeros(rank, width, **options),
                dx,
                draw,
                2.0,
                torch.zeros(1, 16, width // 8, device=device, dtype=torch.uint8) if store else None,
                sigmoid_gate=True,
            )
