"""The low-rank activations a stashing Muse Glimmer layer records go into one flat buffer in call order, whatever their
strides (``_LowRanks`` in ``halo/models/families/muse_glimmer.py``), and its recompute takes each back whole."""

import pytest
import torch

from halo.models.families.muse_glimmer import _LowRanks


def _recorded(widths: tuple[int, int, int, int]) -> list[torch.Tensor]:
    """Activations as the folds leave them: two column windows of one wider buffer, a window of a batched one, and a
    contiguous activation."""
    generator = torch.Generator().manual_seed(0)
    qkv = torch.randn(6, 5 + widths[0] + widths[1], generator=generator)
    glu = torch.randn(2, 3, 7 + widths[2], generator=generator)
    alone = torch.randn(6, widths[3], generator=generator)
    return [qkv[:, 5 : 5 + widths[0]], qkv[:, 5 + widths[0] :], glu[..., -widths[2] :], alone]


@pytest.mark.parametrize("widths", [(4, 4, 4, 4), (4, 2, 4, 3)], ids=["one width", "mixed widths"])
def test_the_buffer_holds_each_activation_whole_in_call_order(widths):
    recorded = _recorded(widths)
    forward = _LowRanks([], record=True)
    for low_rank in recorded:
        forward.record(low_rank)
    buffer = forward.buffer(recorded[0])
    assert torch.equal(buffer, torch.cat([low_rank.reshape(-1) for low_rank in recorded]))
    recompute = _LowRanks([], stashed=buffer)
    for low_rank in recorded:
        rank = low_rank.shape[-1]
        rows = low_rank.numel() // rank
        assert torch.equal(recompute.take(rows, rank), low_rank.reshape(rows, rank))
    recompute.verify_taken()


def test_a_call_without_activations_stashes_an_empty_buffer_in_the_input_dtype():
    buffer = _LowRanks([], record=True).buffer(torch.zeros(2, 3, dtype=torch.bfloat16))
    assert buffer.numel() == 0 and buffer.dtype == torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
