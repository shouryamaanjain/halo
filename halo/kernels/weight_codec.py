"""A lossless 12-bit form of bf16 tensors for copies from host to device. Each element keeps its sign and seven mantissa
bits as one byte and its exponent as four bits above a base, the lowest of the sixteen consecutive exponents that hold
the most of the tensor's elements. An element whose exponent falls outside those sixteen is kept apart with all its 16
bits. Trained weights' exponents sit in a narrow band: in Muse Glimmer's frozen projections 1.2e-4 of the elements fall
outside, so a tensor's planes take 0.75 of its bytes plus 10 bytes for each such element. A copy of the planes moves 4/3
as many weights over the host link in the same time, and a kernel on the device rebuilds every bit of them.

The copy and the decode are queued apart: :func:`stage_planes` on a side stream, ahead of time, and
:func:`decode_staged` on the stream that reads the tensor, once that stream has waited for the copy. A decode queued on
a side stream to wait there for its copy would stall every kernel queued after it on any stream, since the image runs
CUDA with one hardware queue (``CUDA_DEVICE_MAX_CONNECTIONS=1``)."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import launch

# Every part of a tensor's planes and of its staging buffer starts at a multiple of this many bytes, so each pointer a
# decode or a patch takes is 16-byte aligned, the one specialization the warm-up compiles.
_ALIGN = 16
# Elements of one encode pass on the device, which bounds its temporaries to about 20 bytes an element.
_ENCODE_CHUNK = 1 << 22
# A tensor with more of its elements outside the window copies its raw bytes instead: each such element takes 10 bytes.
_MAX_OUTSIDE_SHARE = 1 / 64
# Element pairs a decode program rebuilds, and outliers a patch program writes.
_DECODE_BLOCK = 2048
_PATCH_BLOCK = 1024


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGN) * _ALIGN


def planes_bytes(numel: int) -> int:
    """Bytes of the planes of ``numel`` elements, without the elements kept apart: their sign-and-mantissa bytes,
    padded to 16 bytes, then their exponent nibbles two to a byte."""
    return _aligned(numel) + numel // 2


def encodable(tensor: torch.Tensor) -> bool:
    """Whether :func:`encode_bf16` takes ``tensor``: a contiguous bf16 CUDA tensor with an even, nonzero number of
    elements, fewer than 2**32 of them."""
    return (
        tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and 0 < tensor.numel() < 1 << 32
        and tensor.numel() % 2 == 0
    )


class Bf16Planes(NamedTuple):
    """A bf16 tensor of ``numel`` elements in pinned host memory: ``planes``, its elements' sign-and-mantissa bytes
    then their exponent nibbles above ``base`` (:func:`planes_bytes`), and the flat ``index`` and the 16 ``bits`` of
    each element whose exponent the nibbles cannot hold."""

    planes: torch.Tensor
    base: int
    index: torch.Tensor
    bits: torch.Tensor
    numel: int


def _staged_parts(encoded: Bf16Planes) -> tuple[int, int, int]:
    """Byte offsets of the index, the bits and the end in a staging buffer of ``encoded``, whose planes start it."""
    index_at = _aligned(encoded.planes.numel())
    bits_at = _aligned(index_at + encoded.index.nbytes)
    return index_at, bits_at, _aligned(bits_at + encoded.bits.nbytes)


def staged_bytes(encoded: Bf16Planes) -> int:
    """Bytes of the device buffer :func:`stage_planes` copies ``encoded`` into, a multiple of 16."""
    return _staged_parts(encoded)[2]


def stage_planes(encoded: Bf16Planes, buffer: torch.Tensor) -> None:
    """Queue on the current stream the copies of ``encoded``'s planes and kept-apart elements from pinned host memory
    into ``buffer``, a uint8 device tensor of :func:`staged_bytes` bytes at a 16-byte aligned address."""
    index_at, bits_at, end = _staged_parts(encoded)
    if buffer.dtype != torch.uint8 or buffer.numel() != end or buffer.data_ptr() % _ALIGN:
        raise ValueError(f"Planes stage into {end} aligned uint8 bytes, not {buffer.numel()} {buffer.dtype}.")
    buffer[: encoded.planes.numel()].copy_(encoded.planes, non_blocking=True)
    if encoded.index.numel():
        buffer[index_at : index_at + encoded.index.nbytes].copy_(encoded.index.view(torch.uint8), non_blocking=True)
        buffer[bits_at : bits_at + encoded.bits.nbytes].copy_(encoded.bits.view(torch.uint8), non_blocking=True)


def decode_staged(buffer: torch.Tensor, encoded: Bf16Planes, target: torch.Tensor) -> None:
    """Rebuild into ``target``, a contiguous bf16 tensor of ``encoded.numel`` elements at a 16-byte aligned address, the
    tensor :func:`stage_planes` copied into ``buffer``, on the current stream, which must have waited for that copy."""
    if target.dtype != torch.bfloat16 or not target.is_contiguous() or target.numel() != encoded.numel:
        raise ValueError(f"Planes of {encoded.numel} elements decode into as many contiguous bf16 elements.")
    if target.data_ptr() % _ALIGN:
        raise ValueError("Planes decode into a 16-byte aligned tensor.")
    index_at, bits_at, _ = _staged_parts(encoded)
    numel, low_bytes = encoded.numel, _aligned(encoded.numel)
    flat = target.view(-1)
    _decode(
        buffer[:numel].view(torch.int16),
        buffer[low_bytes : low_bytes + numel // 2],
        flat.view(torch.int32),
        numel // 2,
        encoded.base,
    )
    count = encoded.index.numel()
    if count:
        _patch(
            buffer[index_at : index_at + 8 * count].view(torch.int64),
            buffer[bits_at : bits_at + 2 * count].view(torch.int16),
            flat.view(torch.int16),
        )


@triton.jit
def _rebuilt(low, nibble, base):
    return ((low & 0x80) << 8) | ((nibble + base) << 7) | (low & 0x7F)


@triton.jit(do_not_specialize=["pairs", "base"])
def _decode_kernel(low_ptr, high_ptr, out_ptr, pairs, base, BLOCK: tl.constexpr, MASKED: tl.constexpr):
    """Rebuild ``2 * pairs`` bf16 bit patterns, two to an int32 of ``out``, from their sign-and-mantissa bytes, two to a
    16-bit word of ``low``, and their exponent nibbles above ``base``, two to a byte of ``high``. Unmasked, every
    program's block lies inside ``pairs``."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if MASKED:
        in_range = offsets < pairs
        low = tl.load(low_ptr + offsets, mask=in_range, other=0)
        high = tl.load(high_ptr + offsets, mask=in_range, other=0)
    else:
        low = tl.load(low_ptr + offsets)
        high = tl.load(high_ptr + offsets)
    low = low.to(tl.int32) & 0xFFFF
    high = high.to(tl.int32) & 0xFF
    word = _rebuilt(low & 0xFF, high & 15, base) | (_rebuilt(low >> 8, high >> 4, base) << 16)
    if MASKED:
        tl.store(out_ptr + offsets, word, mask=in_range)
    else:
        tl.store(out_ptr + offsets, word)


@triton.jit(do_not_specialize=["count"])
def _patch_kernel(index_ptr, bits_ptr, out_ptr, count, BLOCK: tl.constexpr):
    """Write each of ``count`` elements' 16 ``bits`` at its flat ``index`` of ``out``."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offsets < count
    index = tl.load(index_ptr + offsets, mask=in_range, other=0)
    bits = tl.load(bits_ptr + offsets, mask=in_range, other=0)
    tl.store(out_ptr + index, bits, mask=in_range)


def _decode(low: torch.Tensor, high: torch.Tensor, words: torch.Tensor, pairs: int, base: int) -> None:
    """Rebuild ``pairs`` element pairs into ``words`` on the current stream: the whole blocks unmasked, then the rest."""
    whole = pairs // _DECODE_BLOCK * _DECODE_BLOCK
    if whole:
        launch(
            _decode_kernel, (whole // _DECODE_BLOCK,), low, high, words, whole, base, BLOCK=_DECODE_BLOCK, MASKED=False
        )
    if pairs > whole:
        launch(
            _decode_kernel,
            (1,),
            low[whole:],
            high[whole:],
            words[whole:],
            pairs - whole,
            base,
            BLOCK=_DECODE_BLOCK,
            MASKED=True,
        )


def _patch(index: torch.Tensor, bits: torch.Tensor, halves: torch.Tensor) -> None:
    if index.numel():
        grid = (triton.cdiv(index.numel(), _PATCH_BLOCK),)
        launch(_patch_kernel, grid, index, bits, halves, index.numel(), BLOCK=_PATCH_BLOCK)


def encode_bf16(tensor: torch.Tensor) -> Bf16Planes | None:
    """``tensor``'s planes, built on its device a chunk at a time and each chunk decoded back and compared before it is
    kept: raises where one would not rebuild bit for bit. ``None`` where more than ``_MAX_OUTSIDE_SHARE`` of its
    elements fall outside the best sixteen exponents. Synchronizes with the device. ``tensor`` must be
    :func:`encodable`."""
    if not encodable(tensor):
        raise ValueError(
            f"encode_bf16 takes a contiguous bf16 CUDA tensor of an even size below 2**32, not {tensor.dtype} "
            f"{tuple(tensor.shape)} on {tensor.device}."
        )
    flat = tensor.detach().view(-1).view(torch.int16)
    numel = flat.numel()
    counts = torch.zeros(256, dtype=torch.int64, device=flat.device)
    for start in range(0, numel, _ENCODE_CHUNK):
        counts += torch.bincount((flat[start : start + _ENCODE_CHUNK].to(torch.int32) >> 7) & 0xFF, minlength=256)
    totals = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    kept = totals[16:] - totals[:-16]
    base = int(kept.argmax())
    outside = numel - int(kept[base])
    if outside > numel * _MAX_OUTSIDE_SHARE:
        return None
    planes = torch.zeros(planes_bytes(numel), dtype=torch.uint8, pin_memory=True)
    index = torch.empty(outside, dtype=torch.int64, pin_memory=True)
    bits = torch.empty(outside, dtype=torch.int16, pin_memory=True)
    high_at, found = _aligned(numel), 0
    for first in range(0, numel, _ENCODE_CHUNK):
        chunk = flat[first : first + _ENCODE_CHUNK]
        values = chunk.to(torch.int32) & 0xFFFF
        exponent = (values >> 7) & 0xFF
        low = (((values >> 8) & 0x80) | (values & 0x7F)).to(torch.uint8)
        nibble = (exponent - base).clamp_(0, 15).to(torch.uint8)
        high = nibble[0::2] | (nibble[1::2] << 4)
        apart = ((exponent < base) | (exponent > base + 15)).nonzero().squeeze(1)
        check = torch.empty_like(chunk)
        _decode(low.view(torch.int16), high, check.view(torch.int32), chunk.numel() // 2, base)
        _patch(apart, chunk[apart], check)
        if not torch.equal(check, chunk):
            raise RuntimeError(
                f"The 12-bit planes of a bf16 tensor of {numel} elements did not rebuild elements {first} to "
                f"{first + chunk.numel()} bit for bit. HALO_HOST_WEIGHT_CODEC=0 copies held weights raw."
            )
        planes[first : first + chunk.numel()].copy_(low)
        planes[high_at + first // 2 : high_at + (first + chunk.numel()) // 2].copy_(high)
        index[found : found + apart.numel()].copy_(apart + first)
        bits[found : found + apart.numel()].copy_(chunk[apart])
        found += apart.numel()
    if found != outside:
        raise RuntimeError(
            f"Encoding found {found} elements outside the exponent window where its count said {outside}."
        )
    return Bf16Planes(planes, base, index, bits, numel)


def warm_weight_codec_kernels(device: torch.device) -> None:
    """Compile the decode, both its variants, and the patch kernel on ``device``, and load the torch kernels an encode
    runs, as a layer's first hold of its weights would. Draws no random numbers."""
    values = torch.linspace(-0.05, 0.05, 4 * _DECODE_BLOCK + 6, device=device).to(torch.bfloat16)
    values[:2] = torch.tensor([0.0, 3.0e38], device=device)
    if encode_bf16(values) is None:
        raise RuntimeError("The codec's warm-up tensor kept too many elements apart to encode.")
