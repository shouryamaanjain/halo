#!/usr/bin/env python
"""The projection GEMM against cuBLAS's ``mm`` and ``addmm_``: a pinned cuBLASLt algorithm and a QuACK tile, each from
a table entry, over each epilogue (none, the output added, the output scaled and added) and the weight as stored and
transposed, within one bf16 rounding of cuBLAS's result at a row count off the tile, and on operands whose rows sit apart
in wider buffers, the output at beta 0 never read; cuBLAS bit for bit before an entry's first row count,
off the table, on operands neither kernel takes and with the knob off; both kernels replayed by a CUDA graph on new
inputs; from empty in-memory caches, no QuACK kernel built after the warm-up at new row counts and another scale, where
a tile it never built adds one; each entry of the measured table run by its kernel within one rounding of cuBLAS on the
H100 SXM; and a LoRA and a frozen linear on one input running their products through it, within one rounding of
cuBLAS's outputs and as close to fp64 in the input's gradient."""

import os
import sys
from unittest import mock

import quack.gemm
import quack.gemm_interface
import quack.gemm_runtime.host
import torch

from halo.hardware import is_hopper_gpu
from halo.kernels import fused_glu, projection_gemm
from halo.kernels.fused_glu import GluCombine
from halo.kernels.glu_epilogue import silu_glu_up
from halo.kernels.lora_linear import LinearWeights, shared_input_linears
from halo.kernels.pinned_gemm import heuristic_configs
from halo.kernels.projection_gemm import (
    QuackTile,
    projection_glu_product,
    projection_product,
    warm_projection_gemm_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEVICE = torch.device("cuda")
# Muse Glimmer's hidden size, a multiple of the 208 columns of the tile below, and an inner size.
WIDTH, INNER = 6656, 1024
TILE = QuackTile(256, 208)
# Every tile the GLU product's table runs, each checked on its own.
GLU_TILES = tuple(
    dict.fromkeys(tile for entries in projection_gemm._GLU_TABLE.values() for _, tile in entries if tile is not None)
)
# The input's gradient against fp64 holds within this many times cuBLAS's error. Its second product adds to the first at
# beta 1, where cuBLAS's in-place addmm_ rounds the product to bf16 before adding it: a rounding QuACK's epilogue,
# which adds in fp32, does not make.
CUBLAS_ERROR_RATIO = 1.15
DROPOUT = 0.05


def _operands(rows: int, inner: int, width: int, stored: bool, seed: int = 0):
    """``a`` ``[rows, inner]``, ``b`` ``[inner, width]`` (the weight as stored, or a transposed ``[width, inner]``
    weight) and an output to accumulate into, in bf16."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    a = torch.randn(rows, inner, device=DEVICE, generator=generator).to(torch.bfloat16)
    if stored:
        b = (torch.randn(inner, width, device=DEVICE, generator=generator) * 0.02).to(torch.bfloat16)
    else:
        b = (torch.randn(width, inner, device=DEVICE, generator=generator) * 0.02).to(torch.bfloat16).t()
    out = torch.randn(rows, width, device=DEVICE, generator=generator).to(torch.bfloat16)
    return a, b, out


# cuBLAS's fp32 sums landed about 2^-23 of their products' summed sizes from the fp64 sums on the H100; a kernel that
# sums in another order may land as far the other way, and 2^-16 leaves room for that.
ORDER_GAP = 2.0**-16


def _within_one_rounding(
    got: torch.Tensor, want: torch.Tensor, a: torch.Tensor, b: torch.Tensor, rounds_product: bool = False
) -> None:
    """Each element within one bf16 rounding of cuBLAS's, plus the gap another order of the same fp32 products may leave
    and, where cuBLAS rounds the product to bf16 before adding the output (its in-place ``addmm_`` at beta 1), one
    rounding of the product."""
    assert got.shape == want.shape and got.dtype == want.dtype
    gap = (got.float() - want.float()).abs()
    bound = want.float().abs() * 2**-7 + ORDER_GAP * (a.float().abs() @ b.float().abs()) + 1e-6
    if rounds_product:
        bound += torch.mm(a, b).float().abs() * 2**-7
    assert bool((gap <= bound).all()), f"max gap {gap.max().item():.3e} beyond one bf16 rounding"


class _Calls:
    """Patches both kernels the projection GEMM runs with mocks that count their calls and run them."""

    def __enter__(self):
        self._patches = [
            mock.patch.object(projection_gemm, name, mock.Mock(wraps=getattr(projection_gemm, name)))
            for name in ("pinned_product", "_quack_product")
        ]
        self.pinned, self.quack = (patch.start() for patch in self._patches)
        return self

    def __exit__(self, *exc):
        for patch in self._patches:
            patch.stop()

    def counts(self) -> tuple[int, int]:
        return self.pinned.call_count, self.quack.call_count


def _table(entries: dict):
    """The projection GEMM on ``entries`` as its table, on any Hopper GPU."""
    return mock.patch.multiple(projection_gemm, _TABLE=entries, _on_table_gpu=mock.Mock(return_value=True))


def _lt_config(rows: int, inner: int, stored: bool):
    return heuristic_configs(DEVICE, rows, WIDTH, inner, stored, torch.bfloat16)[0]


def test_each_kernel_matches_cublas(stored: bool) -> None:
    """From a table entry, a pinned algorithm and a QuACK tile each run every epilogue within one rounding of cuBLAS."""
    a, b, out = _operands(1000, INNER, WIDTH, stored)
    for kernel, counts in ((_lt_config(1000, INNER, stored), (3, 0)), (TILE, (0, 3))):
        with _table({(WIDTH, INNER, stored): ((512, kernel),)}), _Calls() as calls:
            _within_one_rounding(projection_product(a, b), torch.mm(a, b), a, b)
            added = projection_product(a, b, out.clone())
            _within_one_rounding(added, out.clone().addmm_(a, b), a, b, rounds_product=True)
            scaled = projection_product(a, b, out.clone(), 2.0)
            _within_one_rounding(scaled, out.clone().addmm_(a, b, beta=2.0), a, b)
        assert calls.counts() == counts, f"{kernel} ran as {calls.counts()} (pinned, QuACK)"


def test_cublas_runs_the_rest() -> None:
    """Before an entry's first row count, off the table, on an operand neither kernel takes, with an entry of None and
    with the knob off, the product is cuBLAS's, bit for bit."""
    a, b, out = _operands(1024, INNER, WIDTH, stored=True)
    shifted = a.view(-1)[8 : 8 + 1000 * INNER].view(1000, INNER)
    cases = (
        ({(WIDTH, INNER, True): ((2048, TILE),)}, a, "1"),
        ({(WIDTH, 2 * INNER, True): ((1, TILE),)}, a, "1"),
        ({(WIDTH, INNER, True): ((1, _lt_config(1000, INNER, True)),)}, shifted, "1"),
        ({(WIDTH, INNER, True): ((1, None),)}, a, "1"),
        ({(WIDTH, INNER, True): ((1, TILE),)}, a, "0"),
    )
    for table, rows, knob in cases:
        o = out[: rows.shape[0]]
        with _table(table), _Calls() as calls, mock.patch.dict(os.environ, {"HALO_PROJECTION_GEMM": knob}):
            assert torch.equal(projection_product(rows, b), torch.mm(rows, b))
            assert torch.equal(projection_product(rows, b, o.clone(), 2.0), o.clone().addmm_(rows, b, beta=2.0))
        assert calls.counts() == (0, 0), f"{table} with the knob at {knob} ran {calls.counts()} (pinned, QuACK)"


def test_replays_in_a_cuda_graph() -> None:
    """Captured into a CUDA graph and replayed on new inputs, each kernel gives what an eager call gives on them."""
    for kernel in (_lt_config(1024, INNER, False), TILE):
        a, b, out = _operands(1024, INNER, WIDTH, stored=False)
        with _table({(WIDTH, INNER, False): ((1, kernel),)}):
            static_a, static_out = a.clone(), out.clone()
            projection_product(static_a, b, static_out.clone(), 2.0)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with _Calls() as calls, torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                projection_product(static_a, b, static_out, 2.0)
            torch.cuda.current_stream().wait_stream(stream)
            assert sum(calls.counts()) == 1, f"the captured product did not run on {kernel}"
            fresh_a, _, fresh_out = _operands(1024, INNER, WIDTH, stored=False, seed=1)
            static_a.copy_(fresh_a)
            static_out.copy_(fresh_out)
            graph.replay()
            want = projection_product(fresh_a, b, fresh_out.clone(), 2.0)
        assert torch.equal(static_out, want), f"the replay on {kernel} differs from an eager call on its inputs"


def _built_kernels() -> int:
    """The kernels QuACK's GEMM holds in memory, each compiled or loaded from its disk cache on its first call."""
    return quack.gemm._compile_gemm.cache_info().currsize


def test_no_compile_after_the_warm_up() -> None:
    """From caches as empty as at a run's load, the warm-up's kernels serve every product of the model's widths, at
    new row counts and another scale; a tile it never built adds a kernel to the count this reads."""
    quack.gemm._compile_gemm.cache_clear()
    quack.gemm._gemm_plan_cache.clear()
    quack.gemm_interface._gemm_iface_plan_cache.clear()
    table = {(WIDTH, INNER, True): ((512, TILE),), (WIDTH, INNER, False): ((512, TILE),)}
    with _table(table):
        warm_projection_gemm_kernels(DEVICE, torch.bfloat16, {WIDTH, INNER})
        built = _built_kernels()
        with _Calls() as calls:
            for rows in (768, 1536, 3072):
                for stored in (True, False):
                    a, b, out = _operands(rows, INNER, WIDTH, stored)
                    projection_product(a, b)
                    projection_product(a, b, out)
                    projection_product(a, b, out, 0.5)
        assert calls.counts() == (0, 18), f"the products ran as {calls.counts()} (pinned, QuACK), not on QuACK"
        assert _built_kernels() == built, f"{_built_kernels() - built} kernels built after the warm-up"
        a, b, out = _operands(1024, INNER, WIDTH, stored=True)
        projection_gemm._quack_product(QuackTile(128, 208, pingpong=True), a, b, out, 2.0)
    assert _built_kernels() == built + 1, "a product on a tile the warm-up never built added no kernel"


def test_strided_operands_take_the_kernels() -> None:
    """A weight whose rows sit apart in a wider buffer is the weight as stored, and QuACK takes it, with an input and an
    output laid out so too, on the kernels the warm-up built for contiguous ones; at beta 0 neither QuACK nor cuBLAS
    reads the output, whose NaNs stay out of the product, and the columns beside it keep theirs."""
    pad = 64
    a, b, out = _operands(1024, INNER, WIDTH, stored=True)
    wide_a = torch.zeros(1024, INNER + 2 * pad, device=DEVICE, dtype=torch.bfloat16)
    wide_b = torch.zeros(INNER, WIDTH + pad, device=DEVICE, dtype=torch.bfloat16)
    strided_a, strided_b = wide_a[:, pad : pad + INNER], wide_b[:, pad:]
    strided_a.copy_(a)
    strided_b.copy_(b)
    with _table({(WIDTH, INNER, True): ((1, TILE),)}):
        warm_projection_gemm_kernels(DEVICE, torch.bfloat16, {WIDTH, INNER})
        built = _built_kernels()
        for knob, counts in (("1", (0, 3)), ("0", (0, 0))):
            wide_out = torch.full((1024, WIDTH + 2 * pad), float("nan"), device=DEVICE, dtype=torch.bfloat16)
            strided_out = wide_out[:, pad : pad + WIDTH]
            with _Calls() as calls, mock.patch.dict(os.environ, {"HALO_PROJECTION_GEMM": knob}):
                _within_one_rounding(projection_product(strided_a, strided_b), torch.mm(a, b), a, b)
                got = projection_product(strided_a, strided_b, strided_out, 0.0)
                assert got.data_ptr() == strided_out.data_ptr(), f"knob {knob}: the product went elsewhere"
                _within_one_rounding(got, torch.mm(a, b), a, b)
                strided_out.copy_(out)
                added = projection_product(strided_a, strided_b, strided_out, 1.0)
                _within_one_rounding(added, out.clone().addmm_(a, b), a, b, rounds_product=True)
            assert calls.counts() == counts, f"knob {knob}: ran {calls.counts()} (pinned, QuACK), not {counts}"
            beside = torch.cat([wide_out[:, :pad], wide_out[:, pad + WIDTH :]], dim=1)
            assert bool(beside.isnan().all()), f"knob {knob}: a product wrote past its output's columns"
        assert _built_kernels() == built, f"strided operands built {_built_kernels() - built} kernels past the warm-up"


def test_the_fold_rows_go_by_width() -> None:
    """On the H100 SXM a lone trailing fold looks its rows up by its input's width: Muse Glimmer's down projection,
    19,968 wide, folds below 3,072 rows alone, and its output projection, 4,096 wide in that layout, at every row count
    to 8,192."""
    if not projection_gemm._on_table_gpu(torch.cuda.current_device()):
        log("SKIP: the table was measured on the H100 SXM")
        return
    rows = (1, 1024, 3071, 3072, 4096, 6144, 8191)
    trailing = ("trailing", 1)
    down = [projection_gemm.folds_lora_at(m, DEVICE, trailing, 19968) for m in rows]
    assert down == [True, True, True, False, False, False, False], down
    o = [projection_gemm.folds_lora_at(m, DEVICE, trailing, 4096) for m in rows]
    assert all(o), o


def test_each_table_takes_an_entry_from_its_first_row_count() -> None:
    """The kernel table's lookup and the GLU table's take each entry at its first row count, and a row earlier the
    entry before it, or nothing before the first."""
    lookups = (
        (projection_gemm._TABLE, lambda rows, key: projection_gemm._kernel(rows, *key)),
        (projection_gemm._GLU_TABLE, lambda rows, key: projection_gemm._glu_tile(rows, *key)),
    )
    for table, lookup in lookups:
        for key, entries in table.items():
            for index, (first, value) in enumerate(entries):
                before = entries[index - 1][1] if index else None
                assert lookup(first, key) == value and lookup(first - 1, key) == before, (key, first)


def test_the_measured_table() -> None:
    """On the H100 SXM, each entry of the table runs its kernel, within one rounding of cuBLAS at its first row count
    on the epilogue its projections run, and the warm-up builds each one of a model's widths and none of another's."""
    if not projection_gemm._on_table_gpu(torch.cuda.current_device()):
        log("SKIP: the table was measured on the H100 SXM")
        return
    assert projection_gemm._TABLE, "the table pins no kernel"
    for (n, k, stored), entries in projection_gemm._TABLE.items():
        for rows, kernel in entries:
            a, b, out = _operands(rows, k, n, stored)
            beta = 1.0 if stored else 2.0
            with _Calls() as calls:
                got = projection_product(a, b, out.clone(), beta)
            want = out.clone().addmm_(a, b, beta=beta)
            expected = (
                int(not isinstance(kernel, QuackTile) and kernel is not None),
                int(isinstance(kernel, QuackTile)),
            )
            assert calls.counts() == expected, (n, k, stored, rows, kernel, calls.counts())
            _within_one_rounding(got, want, a, b, rounds_product=beta == 1.0)
    widths = {n for n, _, _ in projection_gemm._TABLE} | {k for _, k, _ in projection_gemm._TABLE}
    with _Calls() as calls:
        warm_projection_gemm_kernels(DEVICE, torch.bfloat16, {1, 2, 3})
        assert calls.counts() == (0, 0), calls.counts()
        warm_projection_gemm_kernels(DEVICE, torch.bfloat16, widths)
    pinned = [kernel for entries in projection_gemm._TABLE.values() for _, kernel in entries]
    expected = (
        2 * sum(not isinstance(p, QuackTile) and p is not None for p in pinned),
        3 * sum(isinstance(p, QuackTile) for p in pinned),
    )
    assert calls.counts() == expected, f"the warm-up ran {calls.counts()} (pinned, QuACK), not {expected}"


def _linears_run(x: torch.Tensor, linears: list[LinearWeights], cotangents: list[torch.Tensor]) -> list[torch.Tensor]:
    """The outputs, the input's gradient and the first linear's adapter gradients."""
    x = x.detach().clone().requires_grad_()
    lora = linears[0]
    lora.lora_a.grad = lora.lora_b.grad = None
    torch.cuda.manual_seed(5)
    outs, _ = shared_input_linears(x, linears)
    torch.autograd.backward(outs, cotangents)
    return [*outs, x.grad, lora.lora_a.grad, lora.lora_b.grad]


def _fp64_input_grad(x: torch.Tensor, linears: list[LinearWeights], cotangents: list[torch.Tensor]) -> torch.Tensor:
    """The input's gradient in fp64, on the mask torch's dropout draws on ``x`` from the generator state the linears
    drew from."""
    torch.cuda.manual_seed(5)
    keep = torch.nn.functional.dropout(torch.ones_like(x), DROPOUT) != 0
    lora, frozen = linears
    # Detached, so the backward leaves the adapters' gradients the runs above returned as they are.
    lora_a, lora_b = (w.detach().double() for w in (lora.lora_a, lora.lora_b))
    x64 = x.double().requires_grad_()
    dropped = x64 * keep / (1 - DROPOUT)
    outs = [
        x64 @ lora.weight.double().t() + lora.scaling * (dropped @ lora_a.t()) @ lora_b.t(),
        x64 @ frozen.weight.double().t(),
    ]
    torch.autograd.backward(outs, [c.double() for c in cotangents])
    return x64.grad


def test_shared_input_linears_run_it() -> None:
    """A LoRA linear 416 wide into 624 and a frozen one into 208, on one input of rows off the tile, with QuACK tiles
    for their forward and input-gradient products: all four run on QuACK, each output within one rounding of cuBLAS's,
    the input's gradient as close to fp64, and the adapter's gradients, which no base product reaches, equal."""
    generator = torch.Generator(device=DEVICE).manual_seed(3)

    def bf16(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator, device=DEVICE) * scale).to(torch.bfloat16)

    x = bf16(300, 416)
    lora = LinearWeights(
        bf16(624, 416, scale=0.05),
        bf16(64, 416, scale=0.05).requires_grad_(),
        bf16(624, 64, scale=0.05).requires_grad_(),
        2.0,
        DROPOUT,
    )
    linears = [lora, LinearWeights(bf16(208, 416, scale=0.05))]
    cotangents = [bf16(300, 624), bf16(300, 208)]
    table = {
        (624, 416, False): ((1, TILE),),
        (208, 416, False): ((1, TILE),),
        (416, 624, True): ((1, TILE),),
        (416, 208, True): ((1, TILE),),
    }
    with _table(table), _Calls() as calls:
        on_table = _linears_run(x, linears, cotangents)
    assert calls.counts() == (0, 4), f"the 4 base products ran as {calls.counts()} (pinned, QuACK)"
    with mock.patch.dict(os.environ, {"HALO_PROJECTION_GEMM": "0"}):
        on_cublas = _linears_run(x, linears, cotangents)
    for got, cublas, linear in zip(on_table[:2], on_cublas[:2], linears, strict=True):
        _within_one_rounding(got, cublas, x, linear.weight.t())
    exact = _fp64_input_grad(x, linears, cotangents)
    error, bound = fro_rel_err(on_table[2], exact), CUBLAS_ERROR_RATIO * fro_rel_err(on_cublas[2], exact)
    assert error <= bound, f"dx: {error:.2e} > {bound:.2e}"
    for name, got, cublas in zip(("dA", "dB"), on_table[3:], on_cublas[3:], strict=True):
        assert torch.equal(got, cublas), f"{name} differs where no base product reaches it"


def _glu_table(entries: dict):
    """The GLU product on ``entries`` as its table, on any Hopper GPU."""
    return mock.patch.multiple(projection_gemm, _GLU_TABLE=entries, _on_table_gpu=mock.Mock(return_value=True))


def _gate(rows: int, width: int, seed: int = 5) -> torch.Tensor:
    """A bf16 gate wide enough in range to reach the sigmoid's tails."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    return (torch.randn(rows, width, device=DEVICE, generator=generator) * 4).to(torch.bfloat16)


def _built_glu_kernels() -> int:
    """The epilogue GEMMs QuACK holds in memory, each compiled or loaded from its disk cache on its first call."""
    return quack.gemm_runtime.host._compile_gemm_epi.cache_info().currsize


def test_the_glu_product_writes_the_kernels_combine_bit_for_bit(tile: QuackTile) -> None:
    """Over every bf16 gate, NaNs, infinities and subnormals among them, against ups from zero and the smallest
    subnormal to the largest finite bf16 of both signs, the GLU ``tile`` writes beside the product is fused_glu's SiLU
    combine of the gate and the product as stored, bit for bit, and the product is the up it was built to be: a one-hot
    ``a`` makes each row's product one weight. The 256 columns end in a partial column tile on each tile the table
    runs, whose loads and stores the epilogue masks. No up is -0.0: a sum of -0.0 products comes out +0.0 from QuACK's
    GEMMs and cuBLAS's alike."""
    ups = [0.0, 2.0**-133, -(2.0**-126), 1.0, -1.0, 3.140625, -2.5e-3, 6.5e4, -1e20, 3.3895e38, -3.3895e38]
    up_values = torch.tensor(ups, device=DEVICE).to(torch.bfloat16)
    count, inner, width = len(ups), 64, 256
    patterns = torch.arange(-(2**15), 2**15, device=DEVICE, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = patterns.view(width, width).repeat(count, 1)
    a = torch.zeros(count * width, inner, device=DEVICE, dtype=torch.bfloat16)
    a[torch.arange(count * width, device=DEVICE), torch.arange(count, device=DEVICE).repeat_interleave(width)] = 1.0
    weight = torch.zeros(width, inner, device=DEVICE, dtype=torch.bfloat16)
    weight[:, :count] = up_values
    hidden = torch.empty_like(gate)
    with _glu_table({(width, inner): ((1, tile),)}):
        up = projection_glu_product(a, weight.t(), gate, hidden)
    assert up is not None, "the GLU product declined a table entry"
    assert torch.equal(
        up.view(torch.int16), up_values.repeat_interleave(width)[:, None].expand_as(up).view(torch.int16)
    )
    want = GluCombine.silu()(gate, up)
    differs = hidden.view(torch.int16) != want.view(torch.int16)
    assert not bool(differs.any()), (
        f"{int(differs.sum())} GLU elements differ from the kernel's, first at gate "
        f"{gate[differs][0].item()!r} and up {up[differs][0].item()!r}"
    )


def test_the_glu_product_is_its_tiles_product_with_the_combine_beside_it(tile: QuackTile) -> None:
    """On a table entry of ``tile`` the product is the tile's plain product bit for bit, over a partial last row tile,
    and the GLU the kernel's combine of the gate and it, written into rows of a wider buffer as into a buffer of its
    own with the columns beside it kept, from a gate whose rows sit apart too."""
    a, b, _ = _operands(1000, INNER, WIDTH, stored=False)
    gate = _gate(1000, WIDTH)
    want_up = projection_gemm._quack_product(tile, a, b, None, 1.0)
    want_hidden = GluCombine.silu()(gate, want_up)
    wide_gate = torch.zeros(1000, WIDTH + 64, device=DEVICE, dtype=torch.bfloat16)
    wide_gate[:, 16 : 16 + WIDTH] = gate
    with _glu_table({(WIDTH, INNER): ((512, tile),)}):
        hidden = torch.empty_like(gate)
        assert torch.equal(projection_glu_product(a, b, gate, hidden), want_up)
        assert torch.equal(hidden, want_hidden)
        wide = torch.full((1000, WIDTH + 64), float("nan"), device=DEVICE, dtype=torch.bfloat16)
        assert torch.equal(projection_glu_product(a, b, wide_gate[:, 16 : 16 + WIDTH], wide[:, :WIDTH]), want_up)
    assert torch.equal(wide[:, :WIDTH], want_hidden)
    assert bool(wide[:, WIDTH:].isnan().all()), "the GLU product wrote past its rows' width"


def test_the_glu_product_declines_what_its_kernels_do_not_take() -> None:
    """Before an entry's first row count, at an entry of None, off the table, in fp16, on a weight as stored, on a gate
    or a buffer of another shape, column-major or off 16 bytes, and with the knob off, it returns None and writes
    nothing."""
    a, b, _ = _operands(1024, INNER, WIDTH, stored=False)
    gate = _gate(1024, WIDTH)
    stored = b.contiguous()
    wide = torch.zeros(1024, WIDTH + 64, device=DEVICE, dtype=torch.bfloat16)
    tall = torch.zeros(WIDTH, 1024, device=DEVICE, dtype=torch.bfloat16)
    entry = {(WIDTH, INNER): ((1, TILE),)}
    cases = (
        ({(WIDTH, INNER): ((2048, TILE),)}, a, b, gate, None, "1"),
        ({(WIDTH, INNER): ((1, None),)}, a, b, gate, None, "1"),
        ({(WIDTH, 2 * INNER): ((1, TILE),)}, a, b, gate, None, "1"),
        (entry, a.half(), b.half(), gate.half(), torch.float16, "1"),
        (entry, a, stored, gate, None, "1"),
        (entry, a, b, gate[:, :-8], None, "1"),
        (entry, a, b, tall.t(), None, "1"),
        (entry, a, b, wide[:, 1 : 1 + WIDTH], None, "1"),
        (entry, a, b, gate, None, "0"),
    )
    for table, a_case, b_case, gate_case, dtype, knob in cases:
        hidden = torch.full_like(gate, float("nan"), dtype=dtype or torch.bfloat16)
        with _glu_table(table), mock.patch.dict(os.environ, {"HALO_PROJECTION_GEMM": knob}):
            got = projection_glu_product(a_case, b_case, gate_case, hidden)
        assert got is None and bool(hidden.isnan().all()), f"the GLU product took case {table}, knob {knob}"
    misaligned = torch.full_like(wide, float("nan"))[:, 1 : 1 + WIDTH]
    with _glu_table(entry):
        assert projection_glu_product(a, b, gate, misaligned) is None and bool(misaligned.isnan().all())


def test_no_glu_kernel_built_after_the_warm_up() -> None:
    """From caches as empty as at a run's load, the warm-up's GLU kernels serve every GLU product of the table's
    widths, on each entry's tile, at new row counts and into rows of a wider buffer; a tile it never built adds a kernel
    to the count this reads. With the fused GLU off the warm-up builds none."""
    quack.gemm_runtime.host._compile_gemm_epi.cache_clear()
    silu_glu_up._plan_cache.clear()
    projection_gemm._silu_glu_gemm.cache_clear()
    with _table({}), _glu_table({(WIDTH, INNER): ((512, TILE), (2048, QuackTile(128, 208, pingpong=True)))}):
        with mock.patch.object(fused_glu, "_FUSED_GLU_ENABLED", False):
            warm_projection_gemm_kernels(DEVICE, torch.bfloat16, {WIDTH, INNER})
        assert _built_glu_kernels() == 0, "the warm-up built a GLU kernel with the fused GLU off"
        warm_projection_gemm_kernels(DEVICE, torch.bfloat16, {WIDTH, INNER})
        built = _built_glu_kernels()
        assert built >= 2, f"the warm-up built {built} GLU kernels for the table's two tiles"
        # The first entry's tile on the first two, the second's on the last.
        for rows in (768, 1536, 3072):
            a, b, _ = _operands(rows, INNER, WIDTH, stored=False)
            gate = _gate(rows, WIDTH)
            wide = torch.empty(rows, WIDTH + 64, device=DEVICE, dtype=torch.bfloat16)
            assert projection_glu_product(a, b, gate, torch.empty_like(gate)) is not None
            assert projection_glu_product(a, b, gate, wide[:, :WIDTH]) is not None
        assert _built_glu_kernels() == built, f"{_built_glu_kernels() - built} GLU kernels built after the warm-up"
        hidden = torch.empty_like(gate)
        projection_gemm._silu_glu_gemm(QuackTile(128, 192, pingpong=True))(a, b, torch.empty_like(gate), gate, hidden)
    assert _built_glu_kernels() == built + 1, "a GLU product on a tile the warm-up never built added no kernel"


def test_the_glu_product_replays_in_a_cuda_graph() -> None:
    """Captured into a CUDA graph and replayed on new inputs, the GLU product gives what an eager call gives on them."""
    a, b, _ = _operands(1024, INNER, WIDTH, stored=False)
    gate = _gate(1024, WIDTH)
    with _glu_table({(WIDTH, INNER): ((1, TILE),)}):
        static_a, static_gate = a.clone(), gate.clone()
        static_hidden = torch.empty_like(gate)
        projection_glu_product(static_a, b, static_gate, static_hidden)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            static_up = projection_glu_product(static_a, b, static_gate, static_hidden)
        torch.cuda.current_stream().wait_stream(stream)
        fresh_a, _, _ = _operands(1024, INNER, WIDTH, stored=False, seed=1)
        fresh_gate = _gate(1024, WIDTH, seed=6)
        static_a.copy_(fresh_a)
        static_gate.copy_(fresh_gate)
        graph.replay()
        hidden = torch.empty_like(gate)
        want_up = projection_glu_product(fresh_a, b, fresh_gate, hidden)
    assert torch.equal(static_up, want_up) and torch.equal(static_hidden, hidden), (
        "the replay differs from an eager call"
    )


@gpu_test_main(exact_world_size=1, prefix="projection_gemm", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        log("SKIP: the projection GEMM's kernels are SM90's")
        sys.exit(0)
    checks: dict[str, bool] = {}
    for stored in (True, False):
        name = f"each_kernel_matches_cublas_{'stored' if stored else 'transposed'}"
        record_check(checks, name, lambda s=stored: test_each_kernel_matches_cublas(s))
    record_check(checks, "cublas_runs_the_rest", test_cublas_runs_the_rest)
    record_check(checks, "replays_in_a_cuda_graph", test_replays_in_a_cuda_graph)
    record_check(checks, "no_compile_after_the_warm_up", test_no_compile_after_the_warm_up)
    record_check(checks, "strided_operands", test_strided_operands_take_the_kernels)
    record_check(checks, "the_measured_table", test_the_measured_table)
    record_check(checks, "fold_rows_by_width", test_the_fold_rows_go_by_width)
    record_check(checks, "tables_from_first_row", test_each_table_takes_an_entry_from_its_first_row_count)
    record_check(checks, "shared_input_linears_run_it", test_shared_input_linears_run_it)
    for tile in GLU_TILES:
        name = f"{tile.tile_m}x{tile.tile_n}{' pingpong' if tile.pingpong else ''}"
        record_check(
            checks,
            f"glu_product_writes_the_kernels_combine[{name}]",
            lambda tile=tile: test_the_glu_product_writes_the_kernels_combine_bit_for_bit(tile),
        )
        record_check(
            checks,
            f"glu_product_is_its_tiles_product[{name}]",
            lambda tile=tile: test_the_glu_product_is_its_tiles_product_with_the_combine_beside_it(tile),
        )
    record_check(checks, "glu_product_declines", test_the_glu_product_declines_what_its_kernels_do_not_take)
    record_check(checks, "no_glu_kernel_built_after_the_warm_up", test_no_glu_kernel_built_after_the_warm_up)
    record_check(checks, "glu_product_replays_in_a_cuda_graph", test_the_glu_product_replays_in_a_cuda_graph)
    return {"checks": checks}


if __name__ == "__main__":
    run()
