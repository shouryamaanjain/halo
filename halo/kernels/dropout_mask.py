"""torch's CUDA dropout mask, rebuilt inside a kernel from the generator state ``torch.native_dropout`` draws it from,
so a kernel makes the mask where it reads it instead of loading a stored one. :func:`draw_dropout` advances the
generator as that call would and returns the state; a draw during a CUDA graph capture inside :func:`drawing_into_graph`
reads the state from a buffer the graph's owner fills before each replay."""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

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
        them through :func:`dropout_state` and :func:`dropout_keep_bits`, each integer a signed 32-bit word, so one
        compiled kernel takes every draw, eager or captured."""
        return (
            self.buffer,
            int(self.from_buffer),
            *_words(self.seed),
            *_words(self.offset),
            self.threads,
            _signed(self.threshold),
        )


class _GraphDraws:
    """A capture's draws: the buffer its kernels read and the offset they add up to so far."""

    def __init__(self, buffer: torch.Tensor):
        self.buffer = buffer
        self.drawn = 0


class _Scope:
    def __init__(self):
        self.current: _GraphDraws | None = None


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
    as :func:`dropout_keep_bits` counts them."""
    return (
        device.type == "cuda"
        and dtype.itemsize * _VECTOR == 16
        and width % _VECTOR == 0
        and 0 < numel < 2**31
        and width // _VECTOR <= _max_threads(device.index)
    )


def draw_dropout(x: torch.Tensor, p: float) -> DropoutDraw | None:
    """The state ``torch.native_dropout(x, p, True)`` would draw its mask from, the generator advanced as that call
    advances it. ``None``, drawing nothing, where :func:`supports_dropout_draw` refuses ``x``'s shape, dtype or
    device, for an ``x`` not contiguous or not 16-byte aligned, for a rate outside (0, 1), and during a CUDA graph
    capture outside :func:`drawing_into_graph`."""
    numel = x.numel()
    if (
        not supports_dropout_draw(numel, x.shape[-1], x.dtype, x.device)
        or not x.is_contiguous()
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
def _keep_nibble(r0, r1, r2, r3, threshold, shift: tl.constexpr):
    return (
        ((r0 < threshold).to(tl.int32) << shift)
        | ((r1 < threshold).to(tl.int32) << (shift + 1))
        | ((r2 < threshold).to(tl.int32) << (shift + 2))
        | ((r3 < threshold).to(tl.int32) << (shift + 3))
    )


@triton.jit
def dropout_keep_bits(rows, first_vector, width, threads, seed, counter, threshold, BLOCK_V: tl.constexpr):
    """The keep bits torch's vectorized dropout draws for 8-element vectors ``[first_vector, first_vector + BLOCK_V)``
    of ``rows`` of a contiguous tensor ``width`` wide, a multiple of 8: an int32 per vector whose bit ``j`` keeps
    element ``j``. Thread ``i`` of the launch takes vector ``i``, then ``i + threads`` and so on, and per pass draws two
    Philox outputs, subsequence ``i``, from counters ``counter + 2 * pass`` and the one after."""
    first = rows * (width // 8)
    passes = first // threads
    thread0 = first - passes * threads
    thread = thread0[:, None] + (first_vector + tl.arange(0, BLOCK_V))[None, :]
    # A row is narrower than the launch, so its vectors wrap past the last thread at most once.
    wrapped = thread >= threads
    thread = tl.where(wrapped, thread - threads, thread).to(tl.uint32)
    step = ((passes[:, None] + wrapped.to(tl.int32)) * 2).to(tl.uint32)
    counter_lo = (counter & 0xFFFFFFFF).to(tl.uint32)
    c0 = counter_lo + step
    c1 = (counter >> 32).to(tl.uint32) + (c0 < counter_lo).to(tl.uint32)
    d0 = c0 + 1
    d1 = c1 + (d0 < c0).to(tl.uint32)
    zero = tl.zeros_like(c0)
    limit = threshold.to(tl.uint32)
    r0, r1, r2, r3 = tl.philox(seed, c0, c1, thread, zero, n_rounds=10)
    bits = _keep_nibble(r0, r1, r2, r3, limit, 0)
    r0, r1, r2, r3 = tl.philox(seed, d0, d1, thread, zero, n_rounds=10)
    return bits | _keep_nibble(r0, r1, r2, r3, limit, 4)


@triton.jit
def expand_keep_bits(bits, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """``[BLOCK_M, BLOCK_K // 8]`` keep bits as the ``[BLOCK_M, BLOCK_K]`` keep mask."""
    return tl.reshape(((bits[:, :, None] >> tl.arange(0, 8)[None, None, :]) & 1) != 0, (BLOCK_M, BLOCK_K))
