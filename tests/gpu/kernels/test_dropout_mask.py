#!/usr/bin/env python
"""torch's dropout mask rebuilt from the generator state, by the forward kernel and the backward kernel, against
``torch.native_dropout``'s own, bit for bit: over widths and row counts that end a launch's threads mid-row and loop
them, rates, and counters carried into the high word; the generator advanced as torch's call advances it; several
adapters' masks and gradients in one call; the splits of the A product and of A's gradient summed in split order; no
draw where torch would run another kernel; and a captured graph reading the state from its buffer replaying the eager
masks, which refuses a graph that also drew from torch."""

import contextlib
import dataclasses
from unittest import mock

import torch
import triton

from halo.kernels import dropout_mask, lora_linear
from halo.kernels.dropout_mask import drawing_into_graph, fill_draw_buffer, finish_graph_draws
from halo.kernels.lora_linear import _MAX_FUSED_RANK, _dropout_down, _dropout_grads
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# (rows, width): one row narrower than a block, rows ending mid-block, rows an odd number of vectors wide, and two
# release-sized inputs, over which each of a launch's threads loops several times.
SHAPES = ((1, 8), (3, 264), (300, 1000), (2048, 6656), (1024, 19968))
RATES = (0.05, 0.5, 0.9)
# A Philox counter (offset / 4) a few draws short of 2**32, so the draws of a later pass carry into the high word.
HIGH_WORD_OFFSET = 4 * (2**32 - 3)
# Each output's partial sums over the kernels' eight splits. Added in split order, each 2**-24 rounds away in fp32 and
# the sum rounds to 1 in bf16; added two of them first, as in reverse order, it rounds up to 1 + 2**-7.
SPLIT_SUMS = (1.0, 2.0**-8, *[2.0**-24] * 6)


def _generator() -> torch.Generator:
    return torch.cuda.default_generators[torch.cuda.current_device()]


def _rebuilt_mask(x: torch.Tensor, draw: dropout_mask.DropoutDraw) -> torch.Tensor:
    """The mask the fused backward rebuilds from ``draw``: its input gradient under a low-rank product of 16 everywhere
    is nonzero exactly where the mask keeps."""
    ones = torch.ones(x.shape[0], 16, device=x.device, dtype=x.dtype)
    dx, _ = _dropout_grads([ones], [torch.ones(16, x.shape[-1], device=x.device, dtype=x.dtype)], x, [draw], 1.0)
    return dx != 0


def _rebuilt_masks(x: torch.Tensor, draws: list[dropout_mask.DropoutDraw]) -> list[torch.Tensor]:
    """The masks the fused backward rebuilds from each of ``draws`` in one call. At keep scale 1, adapter ``i``'s
    low-rank product of ``16 * 2**i`` everywhere adds that where its mask keeps, so bit ``i`` of the input gradient
    over 16 is its keep flag, the sums exact in bf16."""
    unscaled = [dataclasses.replace(draw, scale=1.0) for draw in draws]
    gs = [torch.full((x.shape[0], 16), 2.0**i, device=x.device, dtype=x.dtype) for i in range(len(draws))]
    ones = torch.ones(16, x.shape[-1], device=x.device, dtype=x.dtype)
    dx, _ = _dropout_grads(gs, [ones] * len(draws), x, unscaled, 1.0)
    sums = (dx.float() / 16).to(torch.int32)
    return [((sums >> i) & 1).bool() for i in range(len(draws))]


def _forward_masks(x: torch.Tensor, draws: list[dropout_mask.DropoutDraw]) -> list[torch.Tensor]:
    """The masks the fused forward draws from each of ``draws`` in one call, one adapter each. At keep scale 1 over an
    input of ones, a row of A holding 1, 2, ..., 128 over 8 columns and 0 elsewhere sums their kept elements to a byte
    whose bits are their keep flags, exact in bf16; each call reads the bytes of as many groups of 8 columns as A has
    rows. Each adapter's A holds those rows rolled by its index, so an adapter multiplied by another's A reads wrong
    bytes."""
    rows, width = x.shape
    ones, unscaled = torch.ones_like(x), [dataclasses.replace(draw, scale=1.0) for draw in draws]
    a = torch.zeros(_MAX_FUSED_RANK, width, device=x.device, dtype=x.dtype)
    shifts = torch.arange(8, device=x.device, dtype=torch.int32)
    keeps = [torch.empty(rows, width, device=x.device, dtype=torch.bool) for _ in draws]
    for start in range(0, width, 8 * _MAX_FUSED_RANK):
        cols = torch.arange(start, min(start + 8 * _MAX_FUSED_RANK, width), device=x.device)
        groups = (cols - start) // 8
        a[groups, cols] = (2.0 ** (cols % 8)).to(x.dtype)
        sums = _dropout_down(ones, [a.roll(i, 0) for i in range(len(draws))], unscaled)
        for i, (keep, adapter_sums) in enumerate(zip(keeps, sums, strict=True)):
            adapter_sums = adapter_sums.roll(-i, -1)[:, : len(cols) // 8].to(torch.int32)
            keep[:, cols] = ((adapter_sums[:, :, None] >> shifts) & 1).reshape(rows, -1).bool()
        a[groups, cols] = 0
    return keeps


def _forward_mask(x: torch.Tensor, draw: dropout_mask.DropoutDraw) -> torch.Tensor:
    return _forward_masks(x, [draw])[0]


def test_the_rebuilt_mask_is_torchs(rows: int, width: int, p: float, offset: int) -> None:
    x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    generator = _generator()
    generator.set_offset(offset)
    draw = dropout_mask.draw_dropout(x, p)
    advanced = generator.get_offset()
    generator.set_offset(offset)
    dropped, mask = torch.native_dropout(x, p, True)
    assert advanced == generator.get_offset(), f"the draw advanced to {advanced}, torch to {generator.get_offset()}"
    rebuilt = _rebuilt_mask(x, draw)
    assert torch.equal(rebuilt, mask), f"{(~(rebuilt == mask)).sum().item()} of {mask.numel()} elements differ"
    forward = _forward_mask(x, draw)
    assert torch.equal(forward, mask), f"the forward's: {(forward != mask).sum().item()} of {mask.numel()} differ"
    scaled = torch.where(rebuilt, x.float() * draw.scale, x.float() * 0.0).to(x.dtype)
    assert torch.equal(scaled.view(torch.int16), dropped.view(torch.int16)), "the keep scale differs from torch's"


def test_another_offset_draws_another_mask() -> None:
    """Negative control: the comparison above sees a mask drawn one offset step later."""
    x = torch.randn(300, 1000, device="cuda", dtype=torch.bfloat16)
    generator = _generator()
    generator.set_offset(64)
    draw = dropout_mask.draw_dropout(x, 0.05)
    generator.set_offset(68)
    _, mask = torch.native_dropout(x, 0.05, True)
    assert not torch.equal(_rebuilt_mask(x, draw), mask)
    assert not torch.equal(_forward_mask(x, draw), mask)


def test_one_call_draws_each_adapters_mask() -> None:
    """Four adapters on one input, one more than a launch takes, each draw the mask of their own draw in one call,
    forward and backward: the masks torch draws one after another from the generator."""
    x = torch.randn(300, 1000, device="cuda", dtype=torch.bfloat16)
    generator = _generator()
    generator.set_offset(0)
    draws = [dropout_mask.draw_dropout(x, 0.5) for _ in range(4)]
    generator.set_offset(0)
    masks = [torch.native_dropout(x, 0.5, True)[1] for _ in range(4)]
    for kind, rebuilt in (("forward", _forward_masks(x, draws)), ("backward", _rebuilt_masks(x, draws))):
        for index, (got, want) in enumerate(zip(rebuilt, masks, strict=True)):
            assert torch.equal(got, want), (
                f"{kind}, adapter {index}: {(got != want).sum().item()} of {want.numel()} elements differ"
            )


def test_one_backward_call_is_the_calls_of_each_adapter(rank: int) -> None:
    """Two and four adapters' backward in one call, adding into an input gradient, against the calls of one adapter
    each adding in turn. On the tiles of the call's first launch, which takes two or three adapters, each A's gradient
    and the input gradient equal theirs bit for bit. On the tiles each launch picks, A's gradients sum the rows over
    other splits, and they and the input gradient sit within two roundings of bf16 of theirs."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(300, 1000, generator=generator, device="cuda").to(torch.bfloat16)
    gs = [torch.randn(300, rank, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(4)]
    lora_as = [(torch.randn(rank, 1000, generator=generator, device="cuda") / 32).to(torch.bfloat16) for _ in range(4)]
    into = torch.randn(300, 1000, generator=generator, device="cuda").to(torch.bfloat16)
    _generator().set_offset(0)
    draws = [dropout_mask.draw_dropout(x, 0.1) for _ in range(4)]
    for count in (2, 4):
        tiles = lora_linear._grad_launch(300, 1000, min(count, 3))
        for pinned in (True, False):
            pin = mock.patch.object(lora_linear, "_grad_launch", lambda m, k, adapters, tiles=tiles: tiles)
            with pin if pinned else contextlib.nullcontext():
                dx, das = _dropout_grads(gs[:count], lora_as[:count], x, draws[:count], 2.0, into.clone())
                alone_dx, alone_das = into.clone(), []
                for g, lora_a, draw in zip(gs[:count], lora_as[:count], draws[:count], strict=True):
                    alone_dx, (alone_da,) = _dropout_grads([g], [lora_a], x, [draw], 2.0, alone_dx)
                    alone_das.append(alone_da)
            where = f"{count} adapters on {'the first launch' if pinned else 'each launch'}'s tiles"
            pairs = zip(das, alone_das, strict=True)
            results = [("input gradient", dx, alone_dx)] + [("an A gradient", *pair) for pair in pairs]
            for name, got, want in results:
                if pinned:
                    assert torch.equal(got, want), f"{where}: {name} differs from the calls alone"
                else:
                    assert (error := fro_rel_err(got, want)) < 2**-7, f"{where}: {name} {error:.2e} from them"


def _in_split_order(values) -> torch.Tensor:
    """``values`` added in order in fp32, rounded to bf16."""
    total = torch.zeros((), dtype=torch.float32)
    for value in values:
        total += value
    return total.to(torch.bfloat16)


def _one_kept_element_a_split(shape: tuple[int, int], dim: int, span: int, p: float):
    """An input of ``shape`` and the scale-1 draw of the mask torch draws for it at rate ``p``. For each index along
    ``dim``, the first kept element of each ``span`` of indices along the other dimension holds the next of
    :data:`SPLIT_SUMS`, and every other element zero."""
    generator = _generator()
    generator.set_offset(0)
    zeros = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    draw = dataclasses.replace(dropout_mask.draw_dropout(zeros, p), scale=1.0)
    generator.set_offset(0)
    _, keep = torch.native_dropout(zeros, p, True)
    x = zeros.clone()
    across = 1 - dim
    for split, value in enumerate(SPLIT_SUMS):
        block = keep.narrow(across, split * span, min(span, shape[across] - split * span))
        assert bool(block.any(across).all()), "a span kept no element"
        first = block.int().argmax(across, keepdim=True) + split * span
        x.scatter_(across, first, value)
    return x, draw


def test_split_sums_add_in_split_order() -> None:
    """The forward's A product and the backward's A gradients add their splits' partial sums in split order, as one
    kernel over the finished splits adds them, whichever split finishes last, eager and replayed from a CUDA graph,
    and leave the tile counters at zero. One to three adapters a launch, adapter ``i`` scaled by ``2**i``; each
    output's partial sums are :data:`SPLIT_SUMS`."""
    want = _in_split_order(SPLIT_SUMS)
    assert want != _in_split_order(reversed(SPLIT_SUMS)), "the partial sums round alike in reverse order"
    rank, k = 16, 1000
    # The forward splits the columns in eight, the backward the rows in eight pinned below: 64 rows each.
    span = lora_linear._DOWN_BLOCK_K * triton.cdiv(triton.cdiv(k, lora_linear._DOWN_BLOCK_K), lora_linear._DOWN_SPLITS)
    rows, draw = _one_kept_element_a_split((300, k), 0, span, 0.5)
    grad_rows, grad_draw = _one_kept_element_a_split((8 * 64, k), 1, 64, 0.5)
    real = lora_linear._grad_launch
    pin = mock.patch.object(lora_linear, "_grad_launch", lambda m, k, adapters: (*real(m, k, adapters)[:3], 8))
    for count in (1, 2, 3):
        scales = [2.0**i for i in range(count)]
        lora_as = [torch.full((rank, k), scale, device="cuda", dtype=torch.bfloat16) for scale in scales]
        gs = [torch.full((grad_rows.shape[0], rank), scale, device="cuda", dtype=torch.bfloat16) for scale in scales]

        def calls(lora_as=lora_as, gs=gs, count=count):
            down = _dropout_down(rows, lora_as, [draw] * count)
            _, da = _dropout_grads(gs, [torch.zeros_like(a) for a in lora_as], grad_rows, [grad_draw] * count, 1.0)
            return down, da

        with pin:
            eager = calls()
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.capture_begin()
                captured = calls()
                graph.capture_end()
            torch.cuda.current_stream().wait_stream(stream)
            for replay in range(2):
                graph.replay()
                torch.cuda.synchronize()
                for kind, results in (("eager", eager), (f"replay {replay}", captured)):
                    for name, out in zip(("A product", "A gradient"), results, strict=True):
                        for index, scale in enumerate(scales):
                            assert bool((out[index] == want * scale).all()), (
                                f"{count} adapters, {kind}: adapter {index}'s {name} summed its splits in another order"
                            )
        counters = lora_linear._counters[rows.device]
        assert not bool(counters.any()), (
            f"{count} adapters: {int(counters.count_nonzero())} tile counters left nonzero"
        )


def test_no_draw_where_torch_runs_another_kernel() -> None:
    """fp32, a strided input, one off 16 bytes, rows off a multiple of 8, a row of more vectors than a launch has
    threads, a host tensor and rates 0 and 1 draw nothing and leave the generator where it was."""
    base = torch.randn(8, 272, device="cuda", dtype=torch.bfloat16)
    threads = dropout_mask._max_threads(base.device.index)
    refused = {
        "row past the threads": (torch.zeros(1, 8 * (threads + 1), device="cuda", dtype=torch.bfloat16), 0.1),
        "fp32": (base.float(), 0.1),
        "strided": (base[:, ::2], 0.1),
        "misaligned": (base.view(-1)[1:2169], 0.1),
        "width": (base[:, :12].contiguous(), 0.1),
        "host": (base.cpu(), 0.1),
        "rate 0": (base, 0.0),
        "rate 1": (base, 1.0),
    }
    generator = _generator()
    for name, (x, p) in refused.items():
        before = generator.get_offset()
        assert dropout_mask.draw_dropout(x, p) is None, f"{name}: drew"
        assert generator.get_offset() == before, f"{name}: moved the generator"


def _captured_masks(x: torch.Tensor, rates: tuple[float, ...], with_torch_draw: bool):
    """A graph rebuilding a mask per rate from its draw buffer, the masks it writes and the offset its draws add up
    to; with ``with_torch_draw`` it also draws from torch's generator."""
    # As a run warms its kernels before capturing them: their split counters are made outside the capture.
    lora_linear.warm_lora_linear_kernels(x.device, x.dtype, x.shape[-1], 16)
    buffer = torch.zeros(2, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), drawing_into_graph(buffer) as scope:
        graph.capture_begin()
        masks = [_rebuilt_mask(x, dropout_mask.draw_dropout(x, p)) for p in rates]
        if with_torch_draw:
            torch.rand(4, device="cuda")
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, buffer, masks, scope.drawn


def test_a_captured_graph_replays_the_eager_masks() -> None:
    """Replayed from two generator states, the graph writes the masks the eager draws make from each, and leaves the
    generator where they do."""
    x = torch.randn(300, 1000, device="cuda", dtype=torch.bfloat16)
    rates = (0.05, 0.5)
    graph, buffer, masks, drawn = _captured_masks(x, rates, with_torch_draw=False)
    generator = _generator()
    for seed in (11, 12):
        generator.manual_seed(seed)
        eager = [_rebuilt_mask(x, dropout_mask.draw_dropout(x, p)) for p in rates]
        after = generator.get_offset()
        generator.manual_seed(seed)
        offset = fill_draw_buffer(buffer)
        graph.replay()
        finish_graph_draws(buffer, offset, drawn)
        assert all(torch.equal(m, e) for m, e in zip(masks, eager, strict=True)), f"seed {seed}: other masks"
        assert generator.get_offset() == after, f"seed {seed}: the replay left the generator elsewhere"


def test_a_graph_that_also_draws_from_torch_raises() -> None:
    x = torch.randn(64, 264, device="cuda", dtype=torch.bfloat16)
    graph, buffer, _, drawn = _captured_masks(x, (0.05,), with_torch_draw=True)
    offset = fill_draw_buffer(buffer)
    graph.replay()
    try:
        finish_graph_draws(buffer, offset, drawn)
    except RuntimeError:
        return
    raise AssertionError("a replay whose graph drew from torch's generator went through")


@gpu_test_main(exact_world_size=1, prefix="dropout_mask", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for rows, width in SHAPES:
        for p in RATES:
            for offset in (0, 4 * 12345, HIGH_WORD_OFFSET):
                record_check(
                    checks,
                    f"torchs_mask[{rows}x{width}, p={p}, offset={offset}]",
                    lambda r=rows, w=width, p=p, o=offset: test_the_rebuilt_mask_is_torchs(r, w, p, o),
                )
    # The widest row the rebuild takes: as many vectors as the launch has threads.
    widest = 8 * dropout_mask._max_threads(torch.cuda.current_device())
    record_check(checks, f"torchs_mask[1x{widest}]", lambda: test_the_rebuilt_mask_is_torchs(1, widest, 0.05, 0))
    record_check(checks, "negative_control", test_another_offset_draws_another_mask)
    record_check(checks, "one_call_several_adapters", test_one_call_draws_each_adapters_mask)
    # 64 the reference row's rank, and _MAX_FUSED_RANK the widest the grouped launches hold in registers.
    for rank in (64, _MAX_FUSED_RANK):
        record_check(
            checks,
            f"one_backward_call_several_adapters[rank {rank}]",
            lambda r=rank: test_one_backward_call_is_the_calls_of_each_adapter(r),
        )
    record_check(checks, "split_sums_in_split_order", test_split_sums_add_in_split_order)
    record_check(checks, "no_draw", test_no_draw_where_torch_runs_another_kernel)
    record_check(checks, "captured_graph", test_a_captured_graph_replays_the_eager_masks)
    record_check(checks, "torch_draw_in_graph_raises", test_a_graph_that_also_draws_from_torch_raises)
    return {"checks": checks}


if __name__ == "__main__":
    run()
