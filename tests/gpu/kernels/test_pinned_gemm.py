#!/usr/bin/env python
"""cuBLASLt GEMMs on a pinned algorithm against cuBLAS's ``mm`` and ``addmm_``: every candidate the heuristic offers for a
shape, over the weight as stored and transposed and each epilogue (none, the output added, the output scaled and
added), within one bf16 rounding of cuBLAS's result, the same bits on each call and from a CUDA graph replaying it on
new inputs; a configuration that splits the sum, needs a workspace or that the library lacks raising; and operands off
the alignment or layout refused."""

from unittest import mock

import torch

from halo.kernels import pinned_gemm
from halo.kernels.pinned_gemm import LtConfig, heuristic_configs, pinned_product, takes_pinned
from tests.common.harness import gpu_test_main, record_check

DEVICE = torch.device("cuda")
# A row count off every tile and two widths of Muse Glimmer's projections.
ROWS, INNER, WIDTH = 1000, 4096, 6656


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


def _epilogues(a, b, out):
    """Each epilogue's pinned call and cuBLAS's, as ``(name, product(config), reference, whether cuBLAS rounds the
    product before adding the output)``."""
    return (
        ("none", lambda config: pinned_product(a, b, config), torch.mm(a, b), False),
        ("added", lambda config: pinned_product(a, b, config, out.clone()), out.clone().addmm_(a, b), True),
        (
            "scaled",
            lambda config: pinned_product(a, b, config, out.clone(), 2.0),
            out.clone().addmm_(a, b, beta=2.0),
            False,
        ),
    )


def test_every_candidate_matches_cublas() -> None:
    """Each candidate of either layout gives cuBLAS's results within one rounding, and the same bits on each call."""
    for stored in (False, True):
        a, b, out = _operands(ROWS, INNER, WIDTH, stored)
        configs = heuristic_configs(DEVICE, ROWS, WIDTH, INNER, stored, torch.bfloat16)
        assert len(configs) > 1, configs
        for config in configs:
            for name, product, want, rounds_product in _epilogues(a, b, out):
                got = product(config)
                _within_one_rounding(got, want, a, b, rounds_product)
                assert torch.equal(product(config), got), (config, name)


def test_a_graph_replays_the_pinned_call() -> None:
    """Captured into a CUDA graph and replayed on new inputs, a pinned call gives what it gives eagerly on them."""
    a, b, out = _operands(ROWS, INNER, WIDTH, stored=False)
    config = heuristic_configs(DEVICE, ROWS, WIDTH, INNER, False, torch.bfloat16)[0]
    static_a, static_out = a.clone(), out.clone()
    pinned_product(static_a, b, config, static_out.clone(), 2.0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pinned_product(static_a, b, config, static_out, 2.0)
    fresh_a, _, fresh_out = _operands(ROWS, INNER, WIDTH, stored=False, seed=1)
    static_a.copy_(fresh_a)
    static_out.copy_(fresh_out)
    graph.replay()
    assert torch.equal(static_out, pinned_product(fresh_a, b, config, fresh_out.clone(), 2.0))


def test_a_configuration_it_cannot_run_raises() -> None:
    """A split sum, a workspace or an algorithm the library lacks raises at the first call, naming the configuration."""
    a, b, _ = _operands(ROWS, INNER, WIDTH, stored=False)
    config = heuristic_configs(DEVICE, ROWS, WIDTH, INNER, False, torch.bfloat16)[0]
    for bad, says in (
        (LtConfig(**{**config.__dict__, "splitk": 2}), "splits the sum"),
        (LtConfig(**{**config.__dict__, "algo": 1 << 20}), "does not take"),
    ):
        try:
            pinned_product(a, b, bad)
        except ValueError as e:
            assert says in str(e), e
        else:
            raise AssertionError(f"{bad} ran")
    library = pinned_gemm._library()
    pinned_gemm._algo.cache_clear()
    try:
        with mock.patch.object(pinned_gemm, "_library", lambda: _ReportingWorkspace(library)):
            pinned_product(a, b, config)
    except ValueError as e:
        assert "workspace" in str(e), e
    else:
        raise AssertionError("a configuration needing a workspace ran")
    finally:
        pinned_gemm._algo.cache_clear()


class _ReportingWorkspace:
    """cuBLASLt, but its check of an algorithm reports a workspace of 1 MiB."""

    def __init__(self, library):
        self._library = library

    def __getattr__(self, name):
        return getattr(self._library, name)

    def cublasLtMatmulAlgoCheck(self, *args):
        status = self._library.cublasLtMatmulAlgoCheck(*args)
        args[-1]._obj.workspace_size = 1 << 20
        return status


def test_operands_off_its_layout_are_refused() -> None:
    """An operand off the 256-byte alignment, a strided input, an fp32 one or a strided output is not taken."""
    a, b, out = _operands(ROWS + 1, INNER, WIDTH, stored=True)
    assert takes_pinned(a[:ROWS], b, out[:ROWS]) and takes_pinned(a[:ROWS], b.t().contiguous().t(), None)
    # Eight elements, 16 bytes, past an aligned start.
    shifted = a.view(-1)[8 : 8 + ROWS * INNER].view(ROWS, INNER)
    for refused in (
        (shifted, b, None),
        (a[:, :-8], b[:-8], None),
        (a[:ROWS].float(), b.float(), None),
        (a[:ROWS], b[:, :-64], out[:ROWS, :-64]),
    ):
        assert not takes_pinned(*refused), [tuple(t.shape) for t in refused if t is not None]


@gpu_test_main(exact_world_size=1, prefix="pinned_gemm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "every_candidate_matches_cublas", test_every_candidate_matches_cublas)
    record_check(checks, "graph_replays_pinned_call", test_a_graph_replays_the_pinned_call)
    record_check(checks, "unrunnable_configuration_raises", test_a_configuration_it_cannot_run_raises)
    record_check(checks, "off_layout_refused", test_operands_off_its_layout_are_refused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
