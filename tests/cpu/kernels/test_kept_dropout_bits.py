"""The mask bits a checkpoint's recompute keeps for its backward (``halo/kernels/dropout_mask.py``): each goes once to
the backward that takes it by its draws and input shape, and bits no backward took go when later ones are kept."""

import os
from unittest import mock

import pytest
import torch

from halo.kernels import dropout_mask
from halo.kernels.dropout_mask import DropoutDraw, keep_bits, take_kept_bits

_SHAPE = (4, 128)


@pytest.fixture(autouse=True)
def _nothing_kept():
    dropout_mask._kept.clear()
    yield
    dropout_mask._kept.clear()


def _draw(offset: int, seed: int = 42) -> DropoutDraw:
    return DropoutDraw(seed, offset, torch.zeros(2, dtype=torch.int64), False, 4096, 1 << 31, 2.0)


def _bits() -> torch.Tensor:
    return torch.zeros(1, *_SHAPE[:1], _SHAPE[1] // 8, dtype=torch.uint8)


def test_kept_bits_go_once_to_the_draws_and_shape_they_were_kept_for() -> None:
    bits = _bits()
    keep_bits(_SHAPE, [_draw(8)], bits)
    assert take_kept_bits(_SHAPE, [_draw(12)]) is None, "another draw took the bits"
    assert take_kept_bits((8, 128), [_draw(8)]) is None, "another input shape took the bits"
    assert take_kept_bits(_SHAPE, [_draw(8, seed=7)]) is None, "another seed's draw took the bits"
    assert take_kept_bits(_SHAPE, [_draw(8), _draw(12)]) is None, "a group of other draws took the bits"
    assert take_kept_bits(_SHAPE, [_draw(8)]) is bits, "the draws they were kept for did not take them"
    assert take_kept_bits(_SHAPE, [_draw(8)]) is None, "the bits were taken twice"


def test_bits_no_backward_took_go_when_later_ones_are_kept() -> None:
    """In one backward, keeping bits drops those kept for a later draw on the same seed, as a layer's recompute keeps
    its draws after the next layer's backward ran; an earlier draw's and another seed's stay. Keeping bits in another
    backward drops every bits kept in the one before."""
    with mock.patch.object(dropout_mask, "_graph_task", return_value=3):
        keep_bits(_SHAPE, [_draw(40)], _bits())
        keep_bits(_SHAPE, [_draw(60, seed=7)], _bits())
        keep_bits(_SHAPE, [_draw(8)], _bits())
        keep_bits(_SHAPE, [_draw(16)], _bits())
        assert take_kept_bits(_SHAPE, [_draw(40)]) is None, "a later draw's bits stayed"
        assert take_kept_bits(_SHAPE, [_draw(8)]) is not None, "an earlier draw's bits went"
    with mock.patch.object(dropout_mask, "_graph_task", return_value=4):
        keep_bits(_SHAPE, [_draw(100)], _bits())
        assert take_kept_bits(_SHAPE, [_draw(16)]) is None, "bits kept in the backward before stayed"
        assert take_kept_bits(_SHAPE, [_draw(60, seed=7)]) is None, "bits kept in the backward before stayed"
        assert take_kept_bits(_SHAPE, [_draw(100)]) is not None, "the bits just kept went"


def test_bits_are_kept_only_in_a_backward() -> None:
    """Under HALO_KEEP_DROPOUT_BITS=1, a recompute keeps bits. Outside a backward no forward is a recompute, so none
    keeps bits; nor does a recompute under a CUDA graph capture, inside storing_dropout_bits, under
    HALO_KEEP_DROPOUT_BITS=0 or with the knob unset."""
    with mock.patch.dict("os.environ", {"HALO_KEEP_DROPOUT_BITS": "1"}):
        assert not dropout_mask.keeps_dropout_bits(), "a forward outside a backward keeps bits"
        with mock.patch.object(dropout_mask, "_graph_task", return_value=3):
            with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                assert not dropout_mask.keeps_dropout_bits(), "a recompute under a CUDA graph capture keeps bits"
            with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
                assert dropout_mask.keeps_dropout_bits(), "a recompute keeps no bits"
                with mock.patch.dict("os.environ", {"HALO_KEEP_DROPOUT_BITS": "0"}):
                    assert not dropout_mask.keeps_dropout_bits(), "HALO_KEEP_DROPOUT_BITS=0 keeps bits"
                with dropout_mask.storing_dropout_bits():
                    assert not dropout_mask.keeps_dropout_bits(), "a forward storing its bits also keeps them"
    with (
        mock.patch.dict("os.environ"),
        mock.patch.object(dropout_mask, "_graph_task", return_value=3),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        os.environ.pop("HALO_KEEP_DROPOUT_BITS", None)
        assert not dropout_mask.keeps_dropout_bits(), "a recompute keeps bits with the knob unset"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
