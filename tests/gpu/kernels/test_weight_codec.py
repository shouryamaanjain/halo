#!/usr/bin/env python
"""The 12-bit planes of bf16 tensors, staged from pinned host memory onto the device and decoded there, against the
tensors bit for bit: every bf16 bit pattern beside a bulk of weight-like values, whose count ends the last decode block
part way and is no multiple of 16, so the padding between the planes shows; a stage queued on a side stream held back by
a sleep, which the decode waits for on its own stream, over a staging buffer filled with other bits first, so a decode
that ran before its copy would show; staging buffers and targets of the wrong size, type or address, which raise; a
tensor whose exponents spread too wide to encode; and the inputs the encoder refuses."""

import torch

from halo.kernels.weight_codec import decode_staged, encode_bf16, planes_bytes, stage_planes, staged_bytes
from tests.common.harness import gpu_test_main, record_check

# Device cycles a held stream sleeps, about 50 ms at the H100's capped clock, far longer than the copies it holds back.
HOLD_CYCLES = 70_000_000


def _weightlike(numel: int, std: float = 0.02) -> torch.Tensor:
    """``numel`` bf16 values spread as a trained weight's are, from a CPU generator seeded by ``numel``."""
    generator = torch.Generator().manual_seed(numel)
    return (torch.randn(numel, generator=generator) * std).to(torch.bfloat16).cuda()


def _every_pattern_among(bulk: torch.Tensor) -> torch.Tensor:
    """``bulk`` with all 65,536 bf16 bit patterns in its middle: zeros, subnormals, infinities and NaNs among them."""
    patterns = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    half = bulk.numel() // 2
    return torch.cat((bulk[:half], patterns, bulk[half:]))


def _round_trip(tensor: torch.Tensor, hold: bool = False) -> torch.Tensor:
    """``tensor`` encoded, staged on a side stream into a buffer of other bits, and decoded on the current stream
    after it waits for the stage, the kept-apart elements staged with the planes; with ``hold`` the side stream sleeps
    before it copies."""
    encoded = encode_bf16(tensor)
    assert encoded is not None, "a weight-like tensor kept too many elements apart to encode"
    assert encoded.index.numel(), "the tensor kept no element apart, so the patch went untested"
    compute, side = torch.cuda.current_stream(), torch.cuda.Stream()
    buffer = torch.full((staged_bytes(encoded),), 0xA5, dtype=torch.uint8, device=tensor.device)
    side.wait_stream(compute)
    with torch.cuda.stream(side):
        if hold:
            torch.cuda._sleep(HOLD_CYCLES)
        stage_planes(encoded, buffer)
        staged = torch.cuda.Event()
        staged.record()
    compute.wait_event(staged)
    target = torch.empty_like(tensor)
    decode_staged(buffer, encoded, target)
    return target


def _same_bits(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    differ = int((a.view(torch.int16) != b.view(torch.int16)).sum())
    assert differ == 0, f"{what}: {differ} of {a.numel()} elements came back with other bits"


def test_every_bit_pattern_comes_back() -> None:
    """All 65,536 patterns among 8 Mi weight-like values and six more, which end the last block part way and leave
    the sign-and-mantissa plane padded before the nibbles: every element's bits come back, from a staging buffer of the
    planes' bytes and the kept-apart elements' ten each."""
    tensor = _every_pattern_among(_weightlike((1 << 23) + 6))
    assert tensor.numel() % 16, "the element count is a multiple of 16, so the padding went untested"
    encoded = encode_bf16(tensor)
    assert encoded is not None and encoded.planes.numel() == planes_bytes(tensor.numel()), encoded
    assert staged_bytes(encoded) >= planes_bytes(tensor.numel()) + 10 * encoded.index.numel()
    _same_bits(_round_trip(tensor), tensor, "every pattern")


def test_a_held_stage_comes_back_whole() -> None:
    """A stage the side stream sleeps before: the decode waits for it and rebuilds every bit, where a decode that ran
    first would read the buffer's filler; then a second tensor of another size the same way."""
    for numel in ((1 << 21) + 4100, 3 * (1 << 18) + 2):
        tensor = _weightlike(numel)
        _same_bits(_round_trip(tensor, hold=True), tensor, f"{numel} elements, stage held")


def test_staging_and_targets_are_checked() -> None:
    """A staging buffer of the wrong size, type or alignment, and a target of the wrong size, type or alignment, or
    not contiguous, raise."""
    tensor = _weightlike(8192)
    encoded = encode_bf16(tensor)
    assert encoded is not None
    size = staged_bytes(encoded)
    spare = torch.empty(size + 32, dtype=torch.uint8, device=tensor.device)
    for buffer in (spare[: size - 16], spare[:size].view(torch.int16), spare[1 : size + 1]):
        try:
            stage_planes(encoded, buffer)
        except ValueError:
            continue
        raise AssertionError(f"stage_planes took {buffer.numel()} {buffer.dtype} at {buffer.data_ptr() % 16}")
    buffer = spare[:size]
    stage_planes(encoded, buffer)
    room = torch.empty(2 * 8192 + 8, dtype=torch.bfloat16, device=tensor.device)
    for target in (room[:8190], room[:8192].float(), room[1:8193], room[: 2 * 8192].view(2, 8192)[:, ::2]):
        try:
            decode_staged(buffer, encoded, target)
        except ValueError:
            continue
        raise AssertionError(f"decode_staged took {target.dtype} {tuple(target.shape)} {target.stride()}")


def test_a_wide_spread_does_not_encode() -> None:
    """Every bit pattern four times over leaves most elements outside any sixteen exponents: no planes."""
    tensor = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda().repeat(4)
    assert encode_bf16(tensor) is None


def test_encode_refuses_what_it_cannot_take() -> None:
    """An fp32 tensor, an odd size, a CPU tensor and a column window that is not contiguous raise."""
    good = _weightlike(8192)
    for tensor in (good.float(), good[:8191], good.cpu(), good.view(64, 128)[:, :64]):
        try:
            encode_bf16(tensor)
        except ValueError:
            continue
        raise AssertionError(f"encode_bf16 took {tensor.dtype} {tuple(tensor.shape)} on {tensor.device}")


@gpu_test_main(exact_world_size=1, prefix="weight_codec", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "every_bit_pattern", test_every_bit_pattern_comes_back)
    record_check(checks, "held_stage_comes_back_whole", test_a_held_stage_comes_back_whole)
    record_check(checks, "staging_and_targets_checked", test_staging_and_targets_are_checked)
    record_check(checks, "wide_spread_does_not_encode", test_a_wide_spread_does_not_encode)
    record_check(checks, "refuses_what_it_cannot_take", test_encode_refuses_what_it_cannot_take)
    return {"checks": checks}


if __name__ == "__main__":
    run()
