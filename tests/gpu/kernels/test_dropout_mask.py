#!/usr/bin/env python
"""torch's dropout mask rebuilt from the generator state, by the forward kernel and the backward kernel, against
``torch.native_dropout``'s own, bit for bit: over widths and row counts that end a launch's threads mid-row and loop
them, rates, and counters carried into the high word; the generator advanced as torch's call advances it; several
adapters' masks and gradients in one call, the A gradients also written into given tensors; the splits of the A product
and of A's gradient summed in split order; no draw where torch would run another kernel; and a captured graph reading
the state from its buffer replaying the eager masks, which refuses a graph that also drew from torch."""

import contextlib
import dataclasses
import itertools
from unittest import mock

import torch
import triton

from halo.kernels import dropout_mask, lora_linear, triton_launch
from halo.kernels.dropout_mask import (
    drawing_into_graph,
    fill_draw_buffer,
    finish_graph_draws,
    storing_dropout_bits,
)
from halo.kernels.lora_linear import _MAX_FUSED_RANK, _dropout_down, _dropout_grads
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# (rows, width): one row narrower than a block, rows ending mid-block, rows an odd number of vectors wide, and two
# release-sized inputs, over which each of a launch's threads loops several times.
SHAPES = ((1, 8), (3, 264), (300, 1000), (2048, 6656), (1024, 19968))
RATES = (0.05, 0.5, 0.9)
# A Philox counter (offset / 4) a few draws short of 2**32, so the draws of a later pass carry into the high word.
HIGH_WORD_OFFSET = 4 * (2**32 - 3)
# (rows, width, adapters) of backward calls the Gluon kernel takes on Hopper: the reference row's q, k and v, its gate
# and up and its o at its eager points' row counts, and rows ending mid-tile.
GLUON_SHAPES = ((4096, 6656, 3), (6144, 6656, 2), (4096, 4096, 1), (3000, 6656, 3), (2049, 6656, 2), (3000, 4096, 1))
# (rows, width, adapters) of backward calls at 2,048 rows or fewer, the reference row's graph points', which the Gluon
# kernel takes on Hopper only where they read stored bits: q, k and v's, gate and up's, and o's on rows ending
# mid-tile.
GLUON_STORED_SHAPES = ((2048, 6656, 3), (1024, 6656, 2), (1000, 4096, 1))
# (rows, width, adapters) of forward calls the Gluon kernel takes on Hopper: the reference row's q, k and v, gate and up,
# o and down, on rows ending mid-tile.
# The last two: rows under one row tile at one column tile a split, and sixteen splits of which the last runs 12
# tiles where the others run 20.
GLUON_FORWARD_SHAPES = (
    (1000, 6656, 3),
    (2049, 6656, 2),
    (1000, 4096, 1),
    (3000, 19968, 1),
    (40, 128, 2),
    (1000, 19968, 1),
)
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


def _rebuilt_masks(x: torch.Tensor, draws: list[dropout_mask.DropoutDraw], rank: int = 16) -> list[torch.Tensor]:
    """The masks the fused backward rebuilds from each of ``draws`` in one call at ``rank``. At keep scale 1, adapter
    ``i``'s low-rank product of ``rank * 2**i`` everywhere adds that where its mask keeps, so bit ``i`` of the input
    gradient over ``rank`` is its keep flag, the sums exact in bf16."""
    unscaled = [dataclasses.replace(draw, scale=1.0) for draw in draws]
    gs = [torch.full((x.shape[0], rank), 2.0**i, device=x.device, dtype=x.dtype) for i in range(len(draws))]
    ones = torch.ones(rank, x.shape[-1], device=x.device, dtype=x.dtype)
    dx, _ = _dropout_grads(gs, [ones] * len(draws), x, unscaled, 1.0)
    sums = (dx.float() / rank).to(torch.int32)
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
        tiles = lora_linear._grad_launch(300, 1000, min(count, 3), False)
        for pinned in (True, False):
            pin = mock.patch.object(lora_linear, "_grad_launch", lambda m, k, adapters, stored, tiles=tiles: tiles)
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


def _gluon_runs(launches) -> int:
    return sum(call.args[0] is lora_linear._dropout_grad_gluon_kernel for call in launches.call_args_list)


def _hopper() -> bool:
    return torch.cuda.get_device_capability() == (9, 0)


def _rank64_case(rows: int, width: int, adapters: int):
    """bf16 inputs of a rank-64 backward call over ``adapters`` adapters and their draws at rate 0.05, from an offset
    whose draws carry into Philox's high counter word."""
    generator = torch.Generator(device="cuda").manual_seed(rows + width + adapters)
    x = torch.randn(rows, width, generator=generator, device="cuda").to(torch.bfloat16)
    gs = [torch.randn(rows, 64, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(adapters)]
    lora_as = [
        (torch.randn(64, width, generator=generator, device="cuda") / 32).to(torch.bfloat16) for _ in range(adapters)
    ]
    held = torch.randn(rows, width, generator=generator, device="cuda").to(torch.bfloat16)
    _generator().set_offset(HIGH_WORD_OFFSET)
    draws = [dropout_mask.draw_dropout(x, 0.05) for _ in range(adapters)]
    return x, gs, lora_as, held, draws


def test_the_gluon_backward_is_the_triton_kernels(rows: int, width: int, adapters: int, drawing: bool = True) -> None:
    """A call the Gluon kernel takes against the Triton kernel on the same row tiles and splits: the input gradient,
    fresh and added into a held one, and each A's gradient equal bit for bit, drawing the masks again and reading them
    from stored bits, on the call's own splits and on one split, whose launch stores the A gradients itself. On Hopper
    a call reading stored bits runs the Gluon kernel, once, and so does one drawing the masks where ``drawing``; one
    that does not runs the Triton kernel alone. The stored bits are random, about half of them set, so a kernel that
    drew the masks in place of reading them would differ."""
    x, gs, lora_as, held, draws = _rank64_case(rows, width, adapters)
    generator = torch.Generator(device="cuda").manual_seed(rows + adapters)
    random_bits = torch.randint(0, 256, (adapters, rows, width // 8), generator=generator, device="cuda")
    real = lora_linear._grad_launch
    for bits, splits, into in itertools.product((None, random_bits.to(torch.uint8)), (None, 1), (None, held)):
        mode = "fresh" if into is None else "added into"
        masks = "drawn" if bits is None else "stored"
        where = f"{rows}x{width}, {adapters} adapters, {masks}, {splits or 'own'} splits, {mode}"
        pin = mock.patch.object(
            lora_linear, "_grad_launch", lambda m, k, count, s, splits=splits: (*real(m, k, count, s)[:3], splits)
        )
        with pin if splits else contextlib.nullcontext():
            with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
                got = _dropout_grads(gs, lora_as, x, draws, 2.0, None if into is None else into.clone(), bits)
            runs = int(_hopper() and (bits is not None or drawing))
            assert _gluon_runs(launches) == runs, f"{where}: the Gluon kernel ran {_gluon_runs(launches)} times"
            with mock.patch.object(lora_linear, "_gluon_launch", lambda m, k, adapters, stored: None):
                want = _dropout_grads(gs, lora_as, x, draws, 2.0, None if into is None else into.clone(), bits)
            if bits is not None:
                drawn = _dropout_grads(gs, lora_as, x, draws, 2.0, None if into is None else into.clone())
                assert not torch.equal(got[0], drawn[0]), f"{where}: the stored bits left the drawn input gradient"
        assert torch.equal(got[0], want[0]), f"{where}: the input gradient differs from the Triton kernel's"
        assert torch.equal(got[1], want[1]), f"{where}: an A gradient differs from the Triton kernel's"


def test_the_gluon_backward_on_forward_bits_is_the_drawn_one(rows: int, width: int, adapters: int) -> None:
    """On the bits the fused forward stores for its draws, as a checkpoint's recompute keeps them, a call the Gluon
    kernel takes gives the input gradient, fresh and added into a held one, and each A's gradient of the call that
    draws the masks again, bit for bit."""
    x, gs, lora_as, held, draws = _rank64_case(rows, width, adapters)
    with storing_dropout_bits():
        bits = lora_linear._mask_bits(x, adapters)
    _dropout_down(x, lora_as, draws, bits=bits)
    for into in (None, held):
        where = f"{rows}x{width}, {adapters} adapters, {'fresh' if into is None else 'added into'}"
        with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
            got = _dropout_grads(gs, lora_as, x, draws, 2.0, None if into is None else into.clone(), bits)
        assert _gluon_runs(launches) == int(_hopper()), f"{where}: the Gluon kernel ran other than once on Hopper"
        want = _dropout_grads(gs, lora_as, x, draws, 2.0, None if into is None else into.clone())
        assert torch.equal(got[0], want[0]), f"{where}: the input gradient on the bits differs from the drawn one"
        for index, (a, b) in enumerate(zip(got[1], want[1], strict=True)):
            assert torch.equal(a, b), f"{where}: adapter {index}'s A gradient on the bits differs from the drawn one"


def test_the_a_gradients_go_into_given_tensors() -> None:
    """Given a tensor for each adapter's A gradient, apart in one buffer in reverse order, the backward writes there
    the gradients it returns without and returns those tensors, bit for bit: one to four adapters, on one split and on
    eight, drawing the masks again, which two and three adapters do on the Gluon kernel on Hopper, and reading them
    from stored bits."""
    rows, width = 3000, 6656
    real = lora_linear._grad_launch
    gluon = 0
    for adapters, splits, stored in itertools.product((1, 2, 3, 4), (1, 8), (False, True)):
        x, gs, lora_as, _, draws = _rank64_case(rows, width, adapters)
        bits = None
        if stored:
            with storing_dropout_bits():
                bits = lora_linear._mask_bits(x, adapters)
            _dropout_down(x, lora_as, draws, bits=bits)
        # Each adapter's tensor in the buffer's row after the next adapter's, 16 bytes into it.
        buffer = torch.full((adapters, 64 * width + 8), float("nan"), device="cuda", dtype=torch.bfloat16)
        given = [buffer[adapters - 1 - index, 8:].view(64, width) for index in range(adapters)]
        pin = mock.patch.object(
            lora_linear, "_grad_launch", lambda m, k, count, s, splits=splits: (*real(m, k, count, s)[:3], splits)
        )
        with pin:
            _, want = _dropout_grads(gs, lora_as, x, draws, 2.0, None, bits)
            with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
                _, got = _dropout_grads(gs, lora_as, x, draws, 2.0, None, bits, given)
        gluon += _gluon_runs(launches)
        where = f"{adapters} adapters, {splits} splits, {'stored bits' if stored else 'drawn'}"
        assert got is given, f"{where}: the backward returned other tensors than the given ones"
        for index in range(adapters):
            assert torch.equal(given[index], want[index]), f"{where}: adapter {index}'s A gradient differs"
    assert gluon > 0 or not _hopper(), "no call ran the Gluon kernel on Hopper"


def test_the_gluon_backward_draws_torchs_masks() -> None:
    """Two and three adapters at rank 64 over 2,112 rows, which the Gluon kernel takes on Hopper, rebuild the masks
    torch draws one after another, from an offset whose draws carry into Philox's high counter word; from an offset a
    draw later the comparison fails."""
    x = torch.randn(2112, 6656, device="cuda", dtype=torch.bfloat16)
    generator = _generator()
    for count in (2, 3):
        generator.set_offset(HIGH_WORD_OFFSET)
        draws = [dropout_mask.draw_dropout(x, 0.5) for _ in range(count)]
        generator.set_offset(HIGH_WORD_OFFSET)
        masks = [torch.native_dropout(x, 0.5, True)[1] for _ in range(count)]
        with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
            rebuilt = _rebuilt_masks(x, draws, rank=64)
        assert _gluon_runs(launches) == int(_hopper()), f"{count} adapters: the Gluon kernel ran other than once"
        for index, (got, want) in enumerate(zip(rebuilt, masks, strict=True)):
            assert torch.equal(got, want), (
                f"{count} adapters, adapter {index}: {(got != want).sum().item()} of {want.numel()} elements differ"
            )
        later = [dataclasses.replace(draw, offset=draw.offset + 4) for draw in draws]
        assert not torch.equal(_rebuilt_masks(x, later, rank=64)[0], masks[0]), "a later draw rebuilt the same mask"


def test_a_captured_gluon_backward_replays_the_eager_masks() -> None:
    """The Gluon kernel in a captured graph reads the draw state from the graph's buffer: replayed from two generator
    states, it rebuilds the masks the eager calls rebuild from each, and the replay leaves the generator where they
    do."""
    x = torch.randn(2112, 6656, device="cuda", dtype=torch.bfloat16)

    def rebuild() -> list[torch.Tensor]:
        return _rebuilt_masks(x, [dropout_mask.draw_dropout(x, 0.5) for _ in range(2)], rank=64)

    rebuild()
    buffer = torch.zeros(2, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
        with torch.cuda.stream(stream), drawing_into_graph(buffer) as scope:
            graph.capture_begin()
            masks = rebuild()
            graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    assert _gluon_runs(launches) == int(_hopper()), "the captured call ran the Gluon kernel other than once on Hopper"
    generator = _generator()
    for seed in (11, 12):
        generator.manual_seed(seed)
        eager = rebuild()
        after = generator.get_offset()
        generator.manual_seed(seed)
        offset = fill_draw_buffer(buffer)
        graph.replay()
        finish_graph_draws(buffer, offset, scope.drawn)
        assert all(torch.equal(m, e) for m, e in zip(masks, eager, strict=True)), f"seed {seed}: other masks"
        assert generator.get_offset() == after, f"seed {seed}: the replay left the generator elsewhere"


def _gluon_forward_runs(launches) -> int:
    return sum(call.args[0] is lora_linear._dropout_down_gluon_kernel for call in launches.call_args_list)


def _triton_forward_runs(launches) -> int:
    return sum(call.args[0] is lora_linear._dropout_down_kernel for call in launches.call_args_list)


def _forward_case(rows: int, width: int, adapters: int):
    """:func:`_rank64_case`'s input, A's and draws, the same input in a buffer 128 columns wider at column 64, where a
    fold of a gate and up pair lays it out, and the adapter and row indices of the activations that must be NaN. Row
    ``r`` holds an inf, a -inf or a NaN in turn at a column where adapter ``r % adapters``'s mask drops it, so that
    adapter's activations of the row are NaN only where the kernel multiplies a dropped element by 0, as torch does."""
    x, _, lora_as, _, draws = _rank64_case(rows, width, adapters)
    _generator().set_offset(HIGH_WORD_OFFSET)
    keeps = torch.stack([torch.native_dropout(x, 0.05, True)[1] for _ in range(adapters)])
    at = torch.arange(rows, device="cuda")
    dropped = ~keeps[at % adapters, at]
    held = at[dropped.any(dim=1)]
    assert len(held) >= rows // 2, f"only {len(held)} of {rows} rows drop an element"
    values = torch.tensor([float("inf"), -float("inf"), float("nan")], device="cuda", dtype=x.dtype)
    x[held, dropped[held].int().argmax(dim=1)] = values[held % 3]
    padded = torch.zeros(rows, width + 128, device="cuda", dtype=x.dtype)
    padded[:, 64 : 64 + width] = x
    return x, padded[:, 64 : 64 + width], lora_as, draws, (held % adapters, held)


def test_the_gluon_forward_is_the_triton_kernels(rows: int, width: int, adapters: int) -> None:
    """A forward the Gluon kernel takes against the Triton kernel on the same column tiles and splits: the low-rank
    activations equal bit for bit on the input alone and in a wider buffer, and so do the masks' bits where the call
    stores them. A row's activations come out NaN for the adapter whose mask drops its inf or NaN. On Hopper a call
    storing bits runs the Gluon kernel, once, and one storing none runs the Triton kernel, as the reference does."""
    x, padded, lora_as, draws, nan_rows = _forward_case(rows, width, adapters)
    for rows_in, stored in itertools.product((x, padded), (False, True)):
        where = f"{rows}x{width}, {adapters} adapters, {'padded' if rows_in is padded else 'alone'}, bits {stored}"
        bits = [torch.full((adapters, rows, width // 8), 7, device="cuda", dtype=torch.uint8) for _ in range(2)]
        with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
            got = _dropout_down(rows_in, lora_as, draws, 2.0, bits=bits[0] if stored else None)
        runs = int(_hopper() and stored)
        assert _gluon_forward_runs(launches) == runs, f"{where}: the Gluon kernel ran other than {runs} times"
        no_gluon = mock.patch.object(lora_linear, "_gluon_down_launch", lambda m, k, adapters: None)
        with no_gluon, mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as reference:
            want = _dropout_down(rows_in, lora_as, draws, 2.0, bits=bits[1] if stored else None)
        assert _gluon_forward_runs(reference) == 0 < _triton_forward_runs(reference), (
            f"{where}: the reference ran other than the Triton kernel"
        )
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"{where}: the activations differ"
        assert got[nan_rows].isnan().all(), f"{where}: a row whose mask drops an inf or NaN came out finite"
        if stored:
            assert torch.equal(bits[0], bits[1]), f"{where}: the stored bits differ"


def test_the_gluon_forward_stores_torchs_masks() -> None:
    """One, two and three adapters at rank 64 over 2,112 rows, which the Gluon kernel takes on Hopper, store as bits
    the masks torch draws one after another, from an offset whose draws carry into Philox's high counter word; from an
    offset a draw later the comparison fails."""
    x = torch.randn(2112, 6656, device="cuda", dtype=torch.bfloat16)
    shifts = torch.arange(8, device="cuda", dtype=torch.int32)
    lora_a = torch.zeros(64, 6656, device="cuda", dtype=torch.bfloat16)

    def stored(draws: list[dropout_mask.DropoutDraw]) -> list[torch.Tensor]:
        bits = torch.empty(len(draws), 2112, 6656 // 8, device="cuda", dtype=torch.uint8)
        _dropout_down(x, [lora_a] * len(draws), draws, bits=bits)
        return [((plane.to(torch.int32)[..., None] >> shifts) & 1).reshape(x.shape).bool() for plane in bits]

    generator = _generator()
    for count in (1, 2, 3):
        generator.set_offset(HIGH_WORD_OFFSET)
        draws = [dropout_mask.draw_dropout(x, 0.5) for _ in range(count)]
        generator.set_offset(HIGH_WORD_OFFSET)
        masks = [torch.native_dropout(x, 0.5, True)[1] for _ in range(count)]
        with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
            got = stored(draws)
        assert _gluon_forward_runs(launches) == int(_hopper()), (
            f"{count} adapters: the Gluon kernel ran other than once"
        )
        for index, (keep, want) in enumerate(zip(got, masks, strict=True)):
            assert torch.equal(keep, want), (
                f"{count} adapters, adapter {index}: {(keep != want).sum().item()} of {want.numel()} elements differ"
            )
        later = [dataclasses.replace(draw, offset=draw.offset + 4) for draw in draws]
        assert not torch.equal(stored(later)[0], masks[0]), "a later draw stored the same mask"


def test_a_captured_gluon_forward_replays_the_eager_masks() -> None:
    """The Gluon forward in a captured graph reads the draw state from the graph's buffer: replayed from two generator
    states, it stores the bits and gives the activations the eager calls give from each, and the replay leaves the
    generator where they do."""
    x = torch.randn(2112, 6656, device="cuda", dtype=torch.bfloat16)
    lora_as = [(torch.randn(64, 6656, device="cuda") / 32).to(torch.bfloat16) for _ in range(2)]
    bits = torch.empty(2, 2112, 6656 // 8, device="cuda", dtype=torch.uint8)
    eager_bits = torch.empty_like(bits)

    def forward(into: torch.Tensor) -> torch.Tensor:
        return _dropout_down(x, lora_as, [dropout_mask.draw_dropout(x, 0.5) for _ in range(2)], 2.0, bits=into)

    forward(bits)
    buffer = torch.zeros(2, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with mock.patch.object(lora_linear, "launch", wraps=lora_linear.launch) as launches:
        with torch.cuda.stream(stream), drawing_into_graph(buffer) as scope:
            graph.capture_begin()
            captured = forward(bits)
            graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    assert _gluon_forward_runs(launches) == int(_hopper()), "the captured call ran the Gluon kernel other than once"
    generator = _generator()
    for seed in (11, 12):
        generator.manual_seed(seed)
        eager = forward(eager_bits)
        after = generator.get_offset()
        generator.manual_seed(seed)
        offset = fill_draw_buffer(buffer)
        graph.replay()
        finish_graph_draws(buffer, offset, scope.drawn)
        assert torch.equal(bits, eager_bits), f"seed {seed}: other bits"
        assert torch.equal(captured.view(torch.int16), eager.view(torch.int16)), f"seed {seed}: other activations"
        assert generator.get_offset() == after, f"seed {seed}: the replay left the generator elsewhere"


def test_the_warm_up_compiles_every_gluon_kernel_a_call_takes() -> None:
    """After the warm-up for an input 6,656 wide at rank 64, backward calls of two and three adapters over 1,000 to
    6,144 rows, fresh and added into, drawing their masks and reading them as bits, and forward calls of one to three
    adapters over 1,000 to 6,144 rows, storing bits and not, compile no binary of either Gluon kernel."""
    device = torch.cuda.current_device()
    kernels = (lora_linear._dropout_grad_gluon_kernel, lora_linear._dropout_down_gluon_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    triton_launch._compiled.clear()
    lora_linear.warm_lora_linear_kernels(torch.device("cuda", device), torch.bfloat16, 6656, 64)
    warm = [len(kernel.device_caches[device][0]) for kernel in kernels]
    assert min(warm) > 0 or not _hopper(), f"the warm-up compiled {warm} binaries of the Gluon kernels"
    for rows, adapters in itertools.product((1000, 2048, 2049, 3000, 6144), (2, 3)):
        x, gs, lora_as, held, draws = _rank64_case(rows, 6656, adapters)
        bits = torch.zeros(adapters, rows, 6656 // 8, device="cuda", dtype=torch.uint8)
        for into, stored in itertools.product((None, held), (None, bits)):
            _dropout_grads(gs, lora_as, x, draws, 2.0, into, stored)
    for rows, adapters in itertools.product((1000, 2049, 6144), (1, 2, 3)):
        x, _, lora_as, _, draws = _rank64_case(rows, 6656, adapters)
        for bits in (None, torch.empty(adapters, rows, 6656 // 8, device="cuda", dtype=torch.uint8)):
            _dropout_down(x, lora_as, draws, 2.0, bits=bits)
    compiled = [len(kernel.device_caches[device][0]) - count for kernel, count in zip(kernels, warm, strict=True)]
    assert compiled == [0, 0], f"{compiled} binaries of the Gluon backward and forward compiled after the warm-up"


def test_each_gluon_backward_binary_waits_for_all_its_mmas_once() -> None:
    """Each binary of the two Gluon backward kernels that the warm-ups for a width of 6,656 at rank 64 and the sigmoid
    gate's for 4,096 build on Hopper waits for all its MMAs in flight once, after its loop. Where ptxas finds an MMA's
    accumulator written by another instruction before the MMA's wait (its warning C7515), it serializes every MMA of
    the kernel, and the binary waits for all of them after each one."""
    device = torch.cuda.current_device()
    lora_linear.warm_lora_linear_kernels(torch.device("cuda", device), torch.bfloat16, 6656, 64)
    lora_linear.warm_silu_glu_linear_kernels(torch.device("cuda", device), torch.bfloat16, 6656, 64)
    lora_linear.warm_sigmoid_gate_linear_kernels(torch.device("cuda", device), torch.bfloat16, 4096, 64)
    for kernel in (lora_linear._dropout_grad_gluon_kernel, lora_linear._glu_dropout_grad_gluon_kernel):
        binaries = list(kernel.device_caches[device][0].values())
        assert binaries or not _hopper(), f"the warm-ups built no binary of {kernel.fn.__name__}"
        waits = [binary.asm["sass"].count("WARPGROUP.DEPBAR.LE gsb0, 0x0") for binary in binaries]
        assert all(count == 1 for count in waits), f"{kernel.fn.__name__}: binaries wait for all MMAs {waits} times"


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
    """The forward's A product and the backward's A gradients add their splits' partial sums in split order, eager and
    replayed from a CUDA graph. One to three adapters a launch, adapter ``i`` scaled by ``2**i``; each output's partial
    sums are :data:`SPLIT_SUMS`."""
    want = _in_split_order(SPLIT_SUMS)
    assert want != _in_split_order(reversed(SPLIT_SUMS)), "the partial sums round alike in reverse order"
    rank, k = 16, 1000
    # The forward splits the columns in eight at this shape on 64-column tiles, the backward the rows in eight pinned
    # below: 64 rows each.
    for count in (1, 2, 3):
        _, block_k, _, splits = lora_linear._down_launch(300, k, count)
        assert (block_k, splits) == (64, len(SPLIT_SUMS)), "the forward splits this shape other than in eight"
    span = 64 * triton.cdiv(triton.cdiv(k, 64), len(SPLIT_SUMS))
    rows, draw = _one_kept_element_a_split((300, k), 0, span, 0.5)
    grad_rows, grad_draw = _one_kept_element_a_split((8 * 64, k), 1, 64, 0.5)
    real = lora_linear._grad_launch
    pin = mock.patch.object(
        lora_linear, "_grad_launch", lambda m, k, adapters, stored: (*real(m, k, adapters, stored)[:3], 8)
    )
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
    for rows, width, adapters in GLUON_SHAPES:
        record_check(
            checks,
            f"gluon_backward_is_triton[{rows}x{width}, {adapters} adapters]",
            lambda r=rows, w=width, a=adapters: test_the_gluon_backward_is_the_triton_kernels(r, w, a),
        )
    for rows, width, adapters in GLUON_STORED_SHAPES:
        record_check(
            checks,
            f"gluon_backward_is_triton[{rows}x{width}, {adapters} adapters, stored]",
            lambda r=rows, w=width, a=adapters: test_the_gluon_backward_is_the_triton_kernels(r, w, a, False),
        )
    for rows, width, adapters in GLUON_SHAPES:
        record_check(
            checks,
            f"gluon_backward_forward_bits[{rows}x{width}, {adapters} adapters]",
            lambda r=rows, w=width, a=adapters: test_the_gluon_backward_on_forward_bits_is_the_drawn_one(r, w, a),
        )
    record_check(checks, "a_gradients_into_given_tensors", test_the_a_gradients_go_into_given_tensors)
    record_check(checks, "gluon_backward_torchs_masks", test_the_gluon_backward_draws_torchs_masks)
    record_check(checks, "gluon_captured_graph", test_a_captured_gluon_backward_replays_the_eager_masks)
    for rows, width, adapters in GLUON_FORWARD_SHAPES:
        record_check(
            checks,
            f"gluon_forward_is_triton[{rows}x{width}, {adapters} adapters]",
            lambda r=rows, w=width, a=adapters: test_the_gluon_forward_is_the_triton_kernels(r, w, a),
        )
    record_check(checks, "gluon_forward_torchs_masks", test_the_gluon_forward_stores_torchs_masks)
    record_check(checks, "gluon_forward_captured_graph", test_a_captured_gluon_forward_replays_the_eager_masks)
    record_check(checks, "gluon_kernel_warm", test_the_warm_up_compiles_every_gluon_kernel_a_call_takes)
    record_check(checks, "gluon_backward_mmas_in_flight", test_each_gluon_backward_binary_waits_for_all_its_mmas_once)
    record_check(checks, "split_sums_in_split_order", test_split_sums_add_in_split_order)
    record_check(checks, "no_draw", test_no_draw_where_torch_runs_another_kernel)
    record_check(checks, "captured_graph", test_a_captured_graph_replays_the_eager_masks)
    record_check(checks, "torch_draw_in_graph_raises", test_a_graph_that_also_draws_from_torch_raises)
    return {"checks": checks}


if __name__ == "__main__":
    run()
