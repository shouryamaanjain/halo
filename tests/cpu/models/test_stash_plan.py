"""The stash plan of a forward whose earliest calls hold their frozen weights on the host (``_Budget._weight_plan`` in
``halo/models/recompute_stash.py``): every call keeps its first output, the latest calls every output but their last,
one call before them what is left of those, and the latest calls their last with the room that remains. As many of the
earliest calls hold their weights as the link's fastest probe copies back in a share of the measured forward's time,
and the calls after them keep only their planes on the device until every call keeps every output but its last."""

import types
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
    calls: int,
    sizes: tuple[int, ...],
    limit: int,
    weight: tuple[int, int],
    rate: float,
    forward: float,
    resident: bool = False,
) -> tuple[tuple[int, bool], ...]:
    """The plan for ``calls`` calls offering outputs of ``sizes`` bytes under a stash budget of ``limit`` bytes, each
    call's frozen weights and their planes ``weight`` bytes, a link that copies ``rate`` bytes a second in and a
    measured forward of ``forward`` seconds; ``resident`` lets the calls after the held ones keep their planes."""
    return _plan_and_store(calls, sizes, limit, weight, rate, forward, resident)[0]


def _plan_and_store(
    calls: int,
    sizes: tuple[int, ...],
    limit: int,
    weight: tuple[int, int],
    rate: float,
    forward: float,
    resident: bool,
    measured: float = 0.0,
) -> tuple[tuple[tuple[int, bool], ...], mock.Mock]:
    """:func:`_measured_plan`'s plan and the mock its host weights were made with; ``measured`` is the fastest rate
    the measured steps' probes read."""
    budget = recompute_stash._Budget()
    budget.calls_per_forward, budget.sizes, budget.limit = calls, sizes, limit
    budget.rate = measured
    budget.weight_bytes, budget.link_bytes = weight
    store = mock.Mock()
    with (
        mock.patch.object(recompute_stash, "_copy_in_rate", lambda device: rate),
        mock.patch.object(recompute_stash, "_HostWeights", store),
        mock.patch.object(recompute_stash, "uses_host_weight_codec", lambda: True),
        mock.patch.object(recompute_stash, "uses_resident_planes", lambda: resident),
        mock.patch.object(recompute_stash._Budget, "_forward_seconds", lambda budget: forward),
    ):
        return budget._weight_plan(torch.device("cpu")), store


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


def _measure(
    budget: recompute_stash._Budget, steps: int, readings: list[float], host_weights: bool = True, reserves: int = 0
) -> list:
    """``steps`` optimizer steps of ``budget``, each of which made a call that could stash on a device, beside a link
    whose probes read ``readings`` in turn, each probe reserving ``reserves`` more bytes; the devices probed."""
    probed, rates, reserved = [], iter(readings), [0]

    def probe(device):
        probed.append(device)
        reserved[0] += reserves
        return next(rates)

    with (
        mock.patch.object(recompute_stash, "_copy_in_rate", probe),
        mock.patch.object(recompute_stash, "uses_host_weights", lambda: host_weights),
        mock.patch.object(torch.cuda, "max_memory_reserved", lambda: reserved[0]),
    ):
        for _ in range(steps):
            budget.seen, budget.device = True, torch.device("cpu")
            budget._on_optimizer_step(None, (), {})
    return probed


def test_the_plan_takes_the_fastest_probe_of_the_measured_steps():
    # On the H100's link, which copies 14.5 GB/s, all five copies of the plan's probe read 4.1 or 4.2 GB/s in some runs
    # of the row, which then held 2 or 3 calls' weights where 8 or 12 fit. A probe at the end of each measured step
    # spreads the readings over seconds, and the plan counts from the fastest of them and its own.
    budget = recompute_stash._Budget()
    probed = _measure(budget, recompute_stash.MEASURED_STEPS, [4.2e9, 14.47e9, 4.2e9])
    assert len(probed) == recompute_stash.MEASURED_STEPS and budget.rate == 14.47e9, (probed, budget.rate)
    # The release at 6,144 rows: a plan that reads 4.2 GB/s itself holds 12 calls as at 14.47, and 3 on its own.
    sizes, limit, weight = tuple(2 * size for size in RELEASE_SIZES), 36720, (1864, 1395)
    slow, fast = 4.2e9 / 2**19, 14.47e9 / 2**19
    plan, store = _plan_and_store(52, sizes, limit, weight, slow, 0.508, resident=False, measured=fast)
    assert sum(holds for _, holds in plan) == 12 and store.call_args.args[2] == fast, store.call_args
    plan, store = _plan_and_store(52, sizes, limit, weight, slow, 0.508, resident=False)
    assert sum(holds for _, holds in plan) == 3 and store.call_args.args[2] == slow, store.call_args
    # The plan's own probe counts where it is the fastest.
    plan, store = _plan_and_store(52, sizes, limit, weight, fast, 0.508, resident=False, measured=slow)
    assert sum(holds for _, holds in plan) == 12 and store.call_args.args[2] == fast, store.call_args


def test_the_link_is_probed_only_in_measured_steps_of_a_budget_that_may_hold_weights():
    # A probe waits on the device, which past the measured steps would land inside a timed step.
    budget = recompute_stash._Budget()
    steps = recompute_stash.MEASURED_STEPS
    probed = _measure(budget, steps + 2, [14.47e9] * steps, reserves=64)
    assert len(probed) == steps and budget.steps == steps, probed
    # Each step's peak is read after its probe, so memory the probes reserved counts against the stash.
    assert budget.peak == 64 * steps, budget.peak
    # None without host weights, once stashing stopped, or in a step that made no call that could stash.
    assert _measure(recompute_stash._Budget(), recompute_stash.MEASURED_STEPS, [], host_weights=False) == []
    stopped = recompute_stash._Budget()
    stopped.stopped = "a test stops the stash"
    assert _measure(stopped, recompute_stash.MEASURED_STEPS, []) == []
    idle = recompute_stash._Budget()
    idle.device = torch.device("cpu")
    with mock.patch.object(recompute_stash, "_copy_in_rate", mock.Mock(side_effect=AssertionError("probed"))):
        idle._on_optimizer_step(None, (), {})
    assert idle.steps == 0 and idle.rate == 0.0, (idle.steps, idle.rate)


def test_resident_calls_let_the_held_calls_keep_more_than_their_first_output():
    # The release at 6,144 rows: 12 calls hold their weights, which leaves 8 calls their first output alone. Each call
    # after them that keeps only its planes leaves 469 of its 1,864 half MiB. 15 such calls leave all calls but two
    # every output but their last and the second call its gate's too; 16 would not fit their planes beside the stashes
    # of the 13 earliest calls at the backward's last decode.
    sizes, limit, weight = tuple(2 * size for size in RELEASE_SIZES), 36720, (1864, 1395)
    rate = 14.47e9 / 2**19
    held = _measured_plan(52, sizes, limit, weight, rate, 0.508)
    assert [count for count, _ in held].count(1) == 8 and sum(holds for _, holds in held) == 12, held
    plan, store = _plan_and_store(52, sizes, limit, weight, rate, 0.508, resident=True)
    assert [count for count, _ in plan] == [1, 2] + [len(sizes) - 1] * 50, plan
    assert [holds for _, holds in plan] == [index < 12 + 15 for index in range(52)], plan
    # The planes' budget: what the last decode leaves of the stash's 36,720 half MiB beside 15,166 of stashes.
    assert store.call_args.args[1] == 12 and store.call_args.args[5:] == (15, 36720 - 15166), store.call_args
    # At 4,096 x 1 the 8 held calls already leave every call all but its last.
    sizes, limit = (111, 312, 312, 64, 4, 4, 64, 225), 41185
    plan, store = _plan_and_store(52, sizes, limit, weight, rate, 0.332, resident=True)
    assert plan == _measured_plan(52, sizes, limit, weight, rate, 0.332), plan
    assert store.call_args.args[5] == 0, store.call_args


@pytest.mark.parametrize("limit", [36720, 24000, 18000, 14116])
def test_the_last_decode_of_planes_fits_the_budget(limit):
    # The backward's last decode of planes, the earliest resident call's, leaves every weight back on the device beside
    # all the planes and the stashes of the calls up to that one: they fit the budget, and one more resident call's
    # would not.
    sizes, (weight, link), rate = tuple(2 * size for size in RELEASE_SIZES), (1864, 1395), 14.47e9 / 2**19
    plan, store = _plan_and_store(52, sizes, limit, (weight, link), rate, 0.508, resident=True)
    held, resident = store.call_args.args[1], store.call_args.args[5]
    assert 0 < resident < 52 - 1 - held, (held, resident)

    def last_decode(counts, resident):
        return sum(sum(sizes[:count]) for count in counts[: held + 1]) + resident * link

    assert last_decode([count for count, _ in plan], resident) <= limit, plan
    assert store.call_args.args[6] == limit - last_decode([count for count, _ in plan], 0), store.call_args
    room = limit + held * weight + (resident + 1) * (weight - link) - 52 * sizes[0]
    assert last_decode(recompute_stash._stash_counts(52, sizes, room), resident + 1) > limit, resident


def test_planes_stay_on_the_device_only_where_they_are_smaller_than_the_weights():
    # Without the codec's gain, as where no held weight is bf16, a call keeping its planes would leave no room.
    sizes, rate = tuple(2 * size for size in RELEASE_SIZES), 14.47e9 / 2**19
    plan, store = _plan_and_store(52, sizes, 36720, (1864, 1864), rate, 0.508, resident=True)
    assert store.call_args.args[5] == 0 and sum(holds for _, holds in plan) == store.call_args.args[1], plan


@pytest.mark.parametrize(("planes", "expected"), [(4, 3), (5, 1)], ids=["fits", "one byte short"])
def test_the_planes_kept_on_the_device_take_from_a_calls_room(planes, expected):
    # 10 bytes of budget, 10 of weights away and 6 already stashed: a call's 10 bytes of outputs fit beside 4 bytes of
    # planes kept on the device, and beside 5 only its first output does, the next call's first reserved.
    budget = recompute_stash._Budget()
    budget.steps, budget.limit, budget.largest, budget.held = recompute_stash.MEASURED_STEPS, 10, 4, 6
    budget.calls_per_forward, budget.plan = 2, ((3, True), (3, True))
    budget.host = types.SimpleNamespace(away=10, resident_bytes=planes, calls=1)
    key = torch.empty(4)
    assert budget.stash_count(key, (4, 4, 2), 8, 6) == (expected, True, False)
    assert budget.stash_count(key, (4, 4, 2), 8, 6)[1:] == (True, True)


@pytest.mark.parametrize(("planes", "copies"), [(4, 1), (5, 0)], ids=["fits", "one byte short"])
def test_a_copy_back_ahead_leaves_room_for_the_planes_kept_on_the_device(planes, copies):
    # 8 bytes of held weights copy back while the 6 bytes stashed, the planes and they fit the budget of 10 beside the
    # 8 bytes away.
    copied = []
    held = types.SimpleNamespace(arrived=None, nbytes=8)
    store = types.SimpleNamespace(pending=[held], away=8, resident_bytes=planes, copy_back=copied.append)
    recompute_stash._HostWeights.copy_back_ahead(store, types.SimpleNamespace(held=6, limit=10))
    assert copied == [held] * copies, copied


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
