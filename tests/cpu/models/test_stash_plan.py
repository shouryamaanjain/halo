"""The stash plan of a forward whose earliest calls hold their frozen weights on the host (``_Budget._weight_plan`` in
``halo/models/recompute_stash.py``): every call keeps its first output, the latest calls every output but their last,
one call before them what is left of those, and the latest calls their last with the room that remains. As many of the
earliest calls hold their weights as the link copies back in a share of the measured forward's time."""

from unittest import mock

import pytest
import torch

from halo.models import recompute_stash

# One call's outputs at 6,144 rows of the release's layer, in MiB: down with the seven low-rank activations, gate, up,
# q, k, v, the attention's gate and o.
RELEASE_SIZES = (83, 234, 234, 48, 3, 3, 48, 78)


def _plan(calls: int, sizes: tuple[int, ...], limit: int, weight: int, held: int) -> tuple[tuple[int, bool], ...]:
    """The plan for ``calls`` calls offering outputs of ``sizes`` bytes under a stash budget of ``limit`` bytes, each
    call's frozen weights ``weight`` bytes, and a link that copies ``held`` calls' weights back in its share of a
    forward of one second."""
    rate = (held + 0.5) * weight / recompute_stash.FORWARD_COPY_SHARE
    return _measured_plan(calls, sizes, limit, (weight, weight), rate, 1.0)


def _measured_plan(
    calls: int, sizes: tuple[int, ...], limit: int, weight: tuple[int, int], rate: float, forward: float
) -> tuple[tuple[int, bool], ...]:
    """The plan for ``calls`` calls offering outputs of ``sizes`` bytes under a stash budget of ``limit`` bytes, each
    call's frozen weights and their planes ``weight`` bytes, a link that copies ``rate`` bytes a second in and a
    measured forward of ``forward`` seconds."""
    budget = recompute_stash._Budget()
    budget.calls_per_forward, budget.sizes, budget.limit = calls, sizes, limit
    budget.weight_bytes, budget.link_bytes = weight
    with (
        mock.patch.object(recompute_stash, "_copy_in_rate", lambda device: rate),
        mock.patch.object(recompute_stash, "_HostWeights", mock.Mock()),
        mock.patch.object(recompute_stash, "uses_host_weight_codec", lambda: True),
        mock.patch.object(recompute_stash._Budget, "_forward_seconds", lambda budget: forward),
    ):
        return budget._weight_plan(torch.device("cpu"))


@pytest.mark.parametrize(
    ("weight", "held", "expected"),
    [(10, 2, (1, 2, 3, 3)), (12, 3, (3, 3, 4, 4))],
    ids=["one call between", "the last outputs"],
)
def test_the_latest_calls_keep_every_output_but_their_last_first(weight, held, expected):
    # Room for 21 and 37 bytes beyond the first outputs: two calls' inner 8 bytes and 4 of the 5 left to the call
    # before them, or every call's inner 8 bytes and the 2-byte last output of the latest two.
    plan = _plan(4, (10, 4, 4, 2), 4 * 10 + 1, weight, held)
    assert plan == tuple((count, index < held) for index, count in enumerate(expected)), plan


def test_no_call_keeps_its_last_output_while_another_lacks_an_inner_one():
    # The release's budget at 1,024 x 6: 17.99 GiB, and 13 of 52 calls holding their 0.91 GiB of weights.
    plan = _plan(52, RELEASE_SIZES, 18421, 932, 13)
    counts = [count for count, _ in plan]
    assert sum(holds for _, holds in plan) == 13, plan
    assert counts == sorted(counts) and min(counts) >= 1, counts
    assert max(counts) < len(RELEASE_SIZES) or min(counts) >= len(RELEASE_SIZES) - 1, counts
    room = 18421 + 13 * 932
    assert sum(sum(RELEASE_SIZES[:count]) for count in counts) <= room, counts
    # No call could keep one more output: neither the call before the latest ones its next inner output, nor one of the
    # latest that lacks its last that output.
    spare = room - sum(sum(RELEASE_SIZES[:count]) for count in counts)
    latest = next(index for index, count in enumerate(counts) if count >= len(RELEASE_SIZES) - 1)
    assert latest == 0 or RELEASE_SIZES[counts[latest - 1]] > spare, (counts, spare)
    assert RELEASE_SIZES[-1] > spare or len(RELEASE_SIZES) - 1 not in counts, (counts, spare)


# The release's outputs a call, its stash budget, a layer's frozen weights and their planes in half MiB, and its
# forward in seconds, as runs of the row on the H100 logged them, beside the link's 14.47 GB/s.
@pytest.mark.parametrize(
    ("sizes", "limit", "forward", "held"),
    [
        (tuple(2 * size for size in RELEASE_SIZES), 36720, 0.508, 12),
        ((111, 312, 312, 64, 4, 4, 64, 225), 41185, 0.332, 8),
    ],
    ids=["6,144 rows", "4,096 x 1"],
)
def test_the_release_holds_the_counts_its_runs_found_fastest(sizes, limit, forward, held):
    # Forced to 12 held calls, a step took 2.5% and 3.1% less time at 1,024 x 6 and 2.0% and 1.1% less at 2,048 x 3
    # than the 13 that 64% of the measured backward gave, and at 4,096 x 1, 8 ran faster than 9 and as fast as 7.
    plan = _measured_plan(52, sizes, limit, (1864, 1395), 14.47e9 / 2**19, forward)
    assert sum(holds for _, holds in plan) == held and all(holds for _, holds in plan[:held]), plan


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
