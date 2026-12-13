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
import torch

from halo.hardware import is_hopper_gpu
from halo.kernels import projection_gemm
from halo.kernels.lora_linear import LinearWeights, shared_input_linears
from halo.kernels.pinned_gemm import heuristic_configs
from halo.kernels.projection_gemm import QuackTile, projection_product, warm_projection_gemm_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEVICE = torch.device("cuda")
# Muse Glimmer's hidden size, a multiple of the 208 columns of the tile below, and an inner size.
WIDTH, INNER = 6656, 1024
TILE = QuackTile(256, 208)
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
    record_check(checks, "shared_input_linears_run_it", test_shared_input_linears_run_it)
    return {"checks": checks}


if __name__ == "__main__":
    run()
