"""The launch tables of the fused LoRA dropout kernels (``halo/kernels/lora_linear.py``): every tile a launch takes is
one the warm-up compiles, and the forward's summation order follows from the input's shape alone."""

import itertools

import pytest

from halo.kernels import lora_linear

# The reference row's input widths, 6,656 to q, k, v, gate and up, 4,096 to o and 19,968 to down, and the tiny
# model's.
_WIDTHS = (128, 256, 4096, 6656, 19968)


def _drawn_gluon_glu_launch(m: int, k: int, adapters: int):
    """The Gluon GLU backward's launch drawing its mask again, which runs one adapter."""
    return lora_linear._gluon_glu_launch(m, k, False) if adapters == 1 else None


def _stored_gluon_glu_launch(m: int, k: int, adapters: int):
    """The Gluon GLU backward's launch reading its mask from stored bits."""
    return lora_linear._gluon_glu_launch(m, k, True) if adapters == 1 else None


def _drawn_gluon_launch(m: int, k: int, adapters: int):
    """The Gluon backward's launch drawing its masks again."""
    return lora_linear._gluon_launch(m, k, adapters, False)


def _stored_gluon_launch(m: int, k: int, adapters: int):
    """The Gluon backward's launch reading its masks from stored bits."""
    return lora_linear._gluon_launch(m, k, adapters, True)


def _drawn_grad_launch(m: int, k: int, adapters: int):
    """The fused backward's launch drawing its masks again."""
    return lora_linear._grad_launch(m, k, adapters, False)


def _stored_grad_launch(m: int, k: int, adapters: int):
    """The fused backward's launch reading its masks from stored bits."""
    return lora_linear._grad_launch(m, k, adapters, True)


_LAUNCHES = (
    _drawn_grad_launch,
    _stored_grad_launch,
    lora_linear._down_launch,
    _drawn_gluon_launch,
    _stored_gluon_launch,
    lora_linear._gluon_down_launch,
    _drawn_gluon_glu_launch,
    _stored_gluon_glu_launch,
)


def _tiles(pick, m: int, k: int, adapters: int):
    """What a launch compiles: a Triton launch's row tile, column tile and warps, whose split count is an argument,
    or every field a Gluon launch picks."""
    picked = pick(m, k, adapters)
    if picked is None:
        return None
    return picked[:3] if pick in (_drawn_grad_launch, _stored_grad_launch, lora_linear._down_launch) else picked


@pytest.mark.parametrize("adapters", (1, 2, 3))
@pytest.mark.parametrize("k", _WIDTHS)
def test_the_warm_up_takes_every_tile_a_launch_takes(k: int, adapters: int) -> None:
    """The warm-up launches 16 rows once as itself and once past each of ``_TILE_ROW_BOUNDS``; on 1 to 32,768 rows
    every launch's row tile, column tile and warps, and each Gluon kernel's tiles, are among those, so no launch
    compiles after it."""
    warmed = set()
    for rows in (None, *(bound + 1 for bound in lora_linear._TILE_ROW_BOUNDS)):
        with lora_linear._picking_tiles_for(rows):
            warmed.update((pick, _tiles(pick, 16, k, adapters)) for pick in _LAUNCHES)
    for m, pick in itertools.product(range(1, 32769), _LAUNCHES):
        assert (pick, _tiles(pick, m, k, adapters)) in warmed, (pick.__name__, m, k, adapters)


@pytest.mark.parametrize("k", (*_WIDTHS, 4097, 16384, 16385))
def test_the_forwards_column_tile_and_splits_follow_from_the_shape(k: int) -> None:
    """A launch of one, two or three adapters takes one column tile and split count on a shape, so a call rounds alike
    whether its adapters share a launch or not."""
    for m in range(1, 32769):
        orders = {lora_linear._down_launch(m, k, adapters)[1::2] for adapters in (1, 2, 3)}
        assert len(orders) == 1, (m, k, orders)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
