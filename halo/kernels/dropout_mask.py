"""torch's CUDA dropout mask, rebuilt inside a kernel from the generator state ``torch.native_dropout`` draws it from,
so a kernel makes the mask where it reads it instead of loading a stored one. :func:`draw_dropout` advances the
generator as that call would and returns the state; a draw during a CUDA graph capture inside :func:`drawing_into_graph`
reads the state from a buffer the graph's owner fills before each replay. Inside :func:`storing_dropout_bits`, a forward
whose saved tensors last to its backward stores the masks it rebuilds as bits, one per element, for its backward to
read in place of drawing them again."""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

from halo.env import env_flag

# torch's dropout launches blocks of this many threads, each taking 16 bytes of the input per pass: 8 elements of a
# 2-byte dtype, the only vector the rebuild covers.
_BLOCK = 256
_VECTOR = 8
# Elements one Philox draw covers: one curand_uniform4.
_DRAW = 4


def _signed(word: int) -> int:
    return word - (1 << 32) if word >= 1 << 31 else word


def _words(value: int) -> tuple[int, int]:
    return _signed(value & 0xFFFFFFFF), _signed((value >> 32) & 0xFFFFFFFF)


@dataclass(frozen=True)
class DropoutDraw:
    """The Philox stream of one dropout call. Eager, ``seed`` and ``offset`` are the generator's and ``buffer`` goes
    unread; captured, ``buffer`` holds the ``[seed, offset]`` of the replay and ``offset`` counts from it. ``threads`` is
    the launch's thread count, ``threshold`` the 32-bit draw at and above which an element drops, and ``scale``
    multiplies a kept element."""

    seed: int
    offset: int
    buffer: torch.Tensor
    from_buffer: bool
    threads: int
    threshold: int
    scale: float

    def kernel_args(self) -> tuple:
        """``buffer, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi, threads, threshold`` for a kernel reading
        them through :func:`dropout_state` and :func:`dropout_keep_mask`, each integer a signed 32-bit word, so one
        compiled kernel takes every draw, eager or captured."""
        return (
            self.buffer,
            int(self.from_buffer),
            *_words(self.seed),
            *self.offset_args(),
            self.threads,
            _signed(self.threshold),
        )

    def offset_args(self) -> tuple[int, int]:
        """``offset_lo, offset_hi`` of :meth:`kernel_args`, for a kernel that reads several draws of one state."""
        return _words(self.offset)


class _GraphDraws:
    """A capture's draws: the buffer its kernels read and the offset they add up to so far."""

    def __init__(self, buffer: torch.Tensor):
        self.buffer = buffer
        self.drawn = 0


class _Scope:
    def __init__(self):
        self.current: _GraphDraws | None = None
        # Open storing_dropout_bits scopes.
        self.storing = 0


_scope = _Scope()


@functools.cache
def _rate_constants(p: float) -> tuple[int, float]:
    """The drop threshold on a raw 32-bit draw and the keep scale, as torch computes them: a draw ``r`` keeps where its
    uniform ``float(r) * 2**-32 + 2**-33`` in fp32 falls below the fp32 keep probability, and a kept element is
    multiplied by the fp32 rounding of that probability's double reciprocal."""
    keep = np.float32(1.0 - p)
    lo, hi = 0, 1 << 32
    while lo < hi:
        mid = (lo + hi) // 2
        uniform = np.float32(np.float32(mid) * np.float32(2.0**-32)) + np.float32(2.0**-33)
        if uniform >= keep:
            hi = mid
        else:
            lo = mid + 1
    return lo, float(np.float32(1.0 / np.float64(keep)))


@functools.cache
def _unread_buffer(device_index: int) -> torch.Tensor:
    """The int64 pair an eager draw hands a kernel in the buffer's place."""
    return torch.zeros(2, dtype=torch.int64, device=torch.device("cuda", device_index))


@functools.cache
def _max_threads(device_index: int) -> int:
    properties = torch.cuda.get_device_properties(device_index)
    return properties.multi_processor_count * (properties.max_threads_per_multi_processor // _BLOCK) * _BLOCK


def supports_dropout_draw(numel: int, width: int, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether :func:`draw_dropout` draws for a contiguous, 16-byte aligned input of ``numel`` elements in rows
    ``width`` wide, of ``dtype`` on ``device``, at a rate in (0, 1): where torch runs its vectorized kernel over whole
    16-byte vectors of rows, under 2**31 elements, and a row's vectors wrap past the launch's last thread at most once,
    as :func:`dropout_keep_mask` counts them."""
    return (
        device.type == "cuda"
        and dtype.itemsize * _VECTOR == 16
        and width % _VECTOR == 0
        and 0 < numel < 2**31
        and width // _VECTOR <= _max_threads(device.index)
    )


def draw_dropout(x: torch.Tensor, p: float, strided: bool = False) -> DropoutDraw | None:
    """The state ``torch.native_dropout(x, p, True)`` would draw its mask from, the generator advanced as that call
    advances it. ``None``, drawing nothing, where :func:`supports_dropout_draw` refuses ``x``'s shape, dtype or
    device, for an ``x`` not contiguous or not 16-byte aligned, for a rate outside (0, 1), and during a CUDA graph
    capture outside :func:`drawing_into_graph`. With ``strided``, a 2-D ``x`` whose rows sit apart in a wider buffer,
    each 16-byte aligned, draws as its contiguous copy would: the state of a call on the input it stands for, which
    the kernels index by row and column."""
    numel = x.numel()
    if strided:
        laid_out = x.dim() == 2 and x.stride(1) == 1 and (x.stride(0) * x.element_size()) % 16 == 0
    else:
        laid_out = x.is_contiguous()
    if (
        not supports_dropout_draw(numel, x.shape[-1], x.dtype, x.device)
        or not laid_out
        or x.data_ptr() % 16
        or not 0.0 < p < 1.0
    ):
        return None
    threads = min(_max_threads(x.device.index), -(-numel // _BLOCK) * _BLOCK)
    # torch reserves _DRAW counters of offset per thread for every _DRAW elements a thread may take.
    increment = ((numel - 1) // (threads * _DRAW) + 1) * _DRAW
    threshold, scale = _rate_constants(p)
    if torch.cuda.is_current_stream_capturing():
        draws = _scope.current
        if draws is None or draws.buffer.device != x.device:
            return None
        offset, draws.drawn = draws.drawn, draws.drawn + increment
        return DropoutDraw(0, offset, draws.buffer, True, threads, threshold, scale)
    generator = torch.cuda.default_generators[x.device.index]
    seed, offset = generator.initial_seed(), generator.get_offset()
    generator.set_offset(offset + increment)
    return DropoutDraw(seed, offset, _unread_buffer(x.device.index), False, threads, threshold, scale)


@contextlib.contextmanager
def drawing_into_graph(buffer: torch.Tensor):
    """Inside, a draw during a CUDA graph capture reads its seed and offset from ``buffer``, an int64 ``[seed, offset]``
    on the device that the graph's owner fills through :func:`fill_draw_buffer` before each replay, plus the draws
    before it. Yields the scope, whose ``drawn`` is then the offset the capture's draws add up to, by which
    :func:`finish_graph_draws` advances the generator after each replay."""
    previous, _scope.current = _scope.current, _GraphDraws(buffer)
    try:
        yield _scope.current
    finally:
        _scope.current = previous


@contextlib.contextmanager
def storing_dropout_bits():
    """Inside, a fused dropout's forward also stores the masks it rebuilds as bits, an eighth of a byte per element, and
    saves them for its backward, which reads them in place of drawing the masks again: for a forward whose saved
    tensors last to its backward, as a layer graph captures it. A checkpoint's recompute of a forward run inside must
    run inside too, drawing its own low-rank activations: one given them stores no bits, so it saves other tensors
    than the forward did, and the checkpoint raises."""
    _scope.storing += 1
    try:
        yield
    finally:
        _scope.storing -= 1


def stores_dropout_bits() -> bool:
    """Whether a fused dropout's forward stores its masks as bits: inside :func:`storing_dropout_bits`, the knob
    ``HALO_DROPOUT_BITS`` on (default), read per call."""
    return _scope.storing > 0 and env_flag("HALO_DROPOUT_BITS", True)


def fill_draw_buffer(buffer: torch.Tensor) -> int:
    """Write the generator's seed and offset into ``buffer`` on the current stream and return the offset."""
    generator = torch.cuda.default_generators[buffer.device.index]
    seed, offset = generator.initial_seed(), generator.get_offset()
    buffer[0].fill_(seed - (1 << 64) if seed >= 1 << 63 else seed)
    buffer[1].fill_(offset)
    return offset


def finish_graph_draws(buffer: torch.Tensor, offset: int, drawn: int) -> None:
    """After a replay of a graph whose draws read ``buffer`` and add up to ``drawn``, from the ``offset``
    :func:`fill_draw_buffer` returned before it, advance the generator past them as the eager draws would. Raises where
    the replay moved the generator itself: torch's own draws inside the graph counted from the same offset."""
    generator = torch.cuda.default_generators[buffer.device.index]
    if generator.get_offset() != offset:
        raise RuntimeError(
            "A CUDA graph whose dropout masks are rebuilt from the generator state also drew from torch's generator "
            "itself, so both drew from the same offsets. HALO_LORA_FUSED_DROPOUT=0 leaves every mask to torch."
        )
    generator.set_offset(offset + drawn)


@triton.jit
def _word_pair(lo, hi):
    return (hi.to(tl.uint32).to(tl.uint64) << 32) | lo.to(tl.uint32).to(tl.uint64)


@triton.jit
def dropout_state(buffer_ptr, from_buffer, seed_lo, seed_hi, offset_lo, offset_hi):
    """A draw's seed and first Philox counter, as uint64, from :meth:`DropoutDraw.kernel_args`."""
    seed = _word_pair(seed_lo, seed_hi)
    offset = _word_pair(offset_lo, offset_hi)
    if from_buffer != 0:
        seed = tl.load(buffer_ptr).to(tl.uint64, bitcast=True)
        offset += tl.load(buffer_ptr + 1).to(tl.uint64, bitcast=True)
    return seed, offset >> 2


@triton.jit
def _philox(seed, c0, c1, c2, c3):
    """Philox4x32-10 of counter ``(c0, c1, c2, c3)`` under key ``seed``, as ``tl.philox`` computes it, with each round's
    two products taken whole from one 64-bit multiply instead of a high and a low multiply each."""
    k0 = (seed & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    for _ in tl.static_range(10):
        b = c2.to(tl.uint64) * 0xCD9E8D57
        a = c0.to(tl.uint64) * 0xD2511F53
        c0 = (b >> 32).to(tl.uint32) ^ c1 ^ k0
        c1 = b.to(tl.uint32)
        c2 = (a >> 32).to(tl.uint32) ^ c3 ^ k1
        c3 = a.to(tl.uint32)
        k0 = tl.add(k0, 0x9E3779B9, sanitize_overflow=False)
        k1 = tl.add(k1, 0xBB67AE85, sanitize_overflow=False)
    return c0, c1, c2, c3


@triton.jit
def dropout_row_origin(rows, width, threads):
    """The launch thread and pass that take the first 8-element vector of each of ``rows`` of a contiguous tensor
    ``width`` wide."""
    first = rows * (width // 8)
    passes = first // threads
    return first - passes * threads, passes


@triton.jit
def _keeps(thread0, passes, first_vector, threads, seed, counter, threshold, BLOCK_V: tl.constexpr):
    """Whether torch's vectorized dropout keeps element ``j``, 0 to 7, of 8-element vectors ``[first_vector,
    first_vector + BLOCK_V)`` of the rows whose :func:`dropout_row_origin` is ``thread0, passes``: eight ``[rows,
    BLOCK_V]`` flags, by ``j``. Thread ``i`` of the launch takes vector ``i``, then ``i + threads`` and so on, and per
    pass draws two Philox outputs, subsequence ``i``, from counters ``counter + 2 * pass`` and the one after, the first
    for elements 0 to 3 and the second for 4 to 7."""
    thread = thread0[:, None] + (first_vector + tl.arange(0, BLOCK_V))[None, :]
    # A row is narrower than the launch, so its vectors wrap past the last thread at most once.
    wrapped = thread >= threads
    thread = tl.where(wrapped, thread - threads, thread).to(tl.uint32)
    step = ((passes[:, None] + wrapped.to(tl.int32)) * 2).to(tl.uint32)
    counter_lo = (counter & 0xFFFFFFFF).to(tl.uint32)
    c0 = tl.add(counter_lo, step, sanitize_overflow=False)
    c1 = tl.add((counter >> 32).to(tl.uint32), (c0 < counter_lo).to(tl.uint32), sanitize_overflow=False)
    d0 = tl.add(c0, 1, sanitize_overflow=False)
    d1 = tl.add(c1, (d0 < c0).to(tl.uint32), sanitize_overflow=False)
    zero = tl.zeros_like(c0)
    limit = threshold.to(tl.uint32)
    r0, r1, r2, r3 = _philox(seed, c0, c1, thread, zero)
    r4, r5, r6, r7 = _philox(seed, d0, d1, thread, zero)
    return r0 < limit, r1 < limit, r2 < limit, r3 < limit, r4 < limit, r5 < limit, r6 < limit, r7 < limit


@triton.jit
def _in_element_order(k0, k1, k2, k3, k4, k5, k6, k7):
    """Eight ``[rows, vectors]`` flags of :func:`_keeps` as ``[rows, vectors * 8]`` in element order."""
    # Each join interleaves its halves, so these nest elements 0..7 of a vector in order along the last axis.
    keep = tl.join(tl.join(tl.join(k0, k4), tl.join(k2, k6)), tl.join(tl.join(k1, k5), tl.join(k3, k7)))
    return tl.reshape(keep, (k0.shape[0], k0.shape[1] * 8))


@triton.jit
def dropout_keep_mask(thread0, passes, first_vector, threads, seed, counter, threshold, BLOCK_V: tl.constexpr):
    """Where torch's vectorized dropout keeps the elements of 8-element vectors ``[first_vector, first_vector +
    BLOCK_V)`` of the rows whose :func:`dropout_row_origin` is ``thread0, passes``, as ``[rows, BLOCK_V * 8]`` in
    element order."""
    k0, k1, k2, k3, k4, k5, k6, k7 = _keeps(thread0, passes, first_vector, threads, seed, counter, threshold, BLOCK_V)
    return _in_element_order(k0, k1, k2, k3, k4, k5, k6, k7)


@triton.jit
def dropout_keep_bits(thread0, passes, first_vector, threads, seed, counter, threshold, BLOCK_V: tl.constexpr):
    """:func:`dropout_keep_mask`, and the same flags as one byte a vector, bit ``j`` for element ``j``: ``[rows,
    BLOCK_V]`` uint8, so a row's bytes in order are its mask as little-endian words, bit ``b`` for element ``b`` of the
    word's span, which :func:`dropout_word_keep` reads back."""
    k0, k1, k2, k3, k4, k5, k6, k7 = _keeps(thread0, passes, first_vector, threads, seed, counter, threshold, BLOCK_V)
    packed = (
        k0.to(tl.int32)
        | (k1.to(tl.int32) << 1)
        | (k2.to(tl.int32) << 2)
        | (k3.to(tl.int32) << 3)
        | (k4.to(tl.int32) << 4)
        | (k5.to(tl.int32) << 5)
        | (k6.to(tl.int32) << 6)
        | (k7.to(tl.int32) << 7)
    )
    return _in_element_order(k0, k1, k2, k3, k4, k5, k6, k7), packed.to(tl.uint8)


@triton.jit
def dropout_word_keep(words_ptr, rows, row_ok, words_per_row, BLOCK_N: tl.constexpr):
    """The keep flags of elements ``[program_id(0) * BLOCK_N, ...)`` of ``rows``, ``[rows, BLOCK_N]``, from the
    bits :func:`dropout_keep_bits` stored: one 32- or 64-bit word a row, of ``words_per_row``, at ``words_ptr``,
    whose element type is that word."""
    word = tl.load(words_ptr + rows.to(tl.int64) * words_per_row + tl.program_id(0), mask=row_ok, other=0)
    return ((word[:, None] >> tl.arange(0, BLOCK_N).to(word.dtype)[None, :]) & 1) != 0
