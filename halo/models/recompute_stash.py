"""Outputs a gradient-checkpointed layer's forward keeps for the recompute in its backward, which then skips the work
that made them. A family's layer forward plans a stash under the call's input, the tensor its checkpoint saves, from the
sizes of its outputs ordered by the recompute each saves per byte, stashes the leading ones the plan allows, and the
recompute takes them back. Stashing starts after three optimizer steps and fills the memory the largest of their reserved
peaks leaves free beyond a headroom. ``HALO_RECOMPUTE_STASH=0`` turns it off."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import weakref
from collections.abc import Callable, Sequence

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.utils.checkpoint import checkpoint, noop_context_fn
from torch.utils.weak import WeakIdKeyDictionary

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_STASH_ATTR = "_halo_recompute_stash"
# Optimizer steps measured before the first stash: a checkpointing plan applied at the end of one changes the next.
MEASURED_STEPS = 3
# Share of the device the stashes leave free beyond the reserved peak they are measured against, of steps that ran the
# same calls without them.
HEADROOM_FRACTION = 0.015


def uses_recompute_stash() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_RECOMPUTE_STASH", True)


def spare_bytes(reserved: int, headroom_fraction: float) -> int:
    """Bytes of the device still free once torch's allocator reserves ``reserved`` bytes, beyond ``headroom_fraction``
    of the device and what the driver and other users of the device hold outside the allocator; negative where
    ``reserved`` does not fit."""
    free, total = torch.cuda.mem_get_info()
    outside = (total - free) - torch.cuda.memory_reserved()
    return total - outside - int(total * headroom_fraction) - reserved


def resolve_stash_count(sizes: Sequence[int], reserve: int, fits: Callable[[int], bool]) -> int:
    """How many leading outputs of ``sizes`` bytes a call stashes: the most whose bytes ``fits``, beside the ``reserve``
    bytes the calls after it need once it stashes more than its first output."""
    for count in range(len(sizes), 0, -1):
        if fits(sum(sizes[:count]) + (reserve if count > 1 else 0)):
            return count
    return 0


def checkpoints_on_device(layer: torch.nn.Module) -> bool:
    """Whether the layer checkpoints through ``torch.utils.checkpoint.checkpoint`` itself, without reentry, recomputing
    every op from the generator state its forward drew from, read through the wrappers around it. transformers'
    ``offload`` saves the layer's input on the host, which a tensor held on the device for the backward would undo, and
    a selective checkpoint's ``context_fn`` replays saved ops by their order, which a skipped one would shift."""
    function = getattr(layer, "_gradient_checkpointing_func", None)
    if function is None:
        return False
    function = inspect.unwrap(function)
    return (
        isinstance(function, functools.partial)
        and function.func is checkpoint
        and function.keywords.get("use_reentrant") is False
        and function.keywords.get("preserve_rng_state", True) is not False
        and function.keywords.get("context_fn", noop_context_fn) is noop_context_fn
    )


class _Budget:
    """Process-wide: how many optimizer steps made a call that could stash, their largest reserved peak, the largest
    call's input and the bytes of the outputs it offered, the most calls one forward made, the calls of the forward
    under way, the bytes the stashes may hold once those steps ran, the bytes they hold, and why stashing stopped, once
    it has."""

    def __init__(self):
        self.steps = 0
        self.seen = False
        self.peak = 0
        self.largest = 0
        self.sizes: tuple[int, ...] = ()
        self.calls_per_forward = 0
        self.forward_calls = 0
        self.limit: int | None = None
        self.held = 0
        self.stopped: str | None = None
        self.owners: weakref.WeakSet = weakref.WeakSet()
        self._hook = None

    def track(self, layer: torch.nn.Module) -> None:
        """Clear ``layer``'s stash at the end of each optimizer step."""
        if self._hook is None:
            self._hook = register_optimizer_step_post_hook(self._on_optimizer_step)
        self.owners.add(layer)

    def stash_count(self, key: torch.Tensor, sizes: Sequence[int]) -> int:
        """How many leading outputs of ``sizes`` bytes a call on ``key`` stashes: the most that fit, leaving each later
        call of the forward room for its first; while the first steps run, none, and the call is recorded."""
        self.forward_calls += 1
        if self.steps < MEASURED_STEPS:
            self.seen = True
            if key.numel() >= self.largest:
                self.largest, self.sizes = key.numel(), tuple(sizes)
            self.calls_per_forward = max(self.calls_per_forward, self.forward_calls)
            return 0
        if self.limit is None:
            self.limit = spare_bytes(self.peak, HEADROOM_FRACTION)
            if is_global_main_process():
                logger.info(
                    f"Checkpointed layers may stash {max(self.limit, 0) / 2**30:.2f} GiB of outputs for their "
                    f"recompute beside a {self.peak / 2**30:.2f} GiB reserved peak."
                )
        # A larger call than any measured would raise the peak past the one the limit was taken from.
        if key.numel() > self.largest:
            return 0
        # Each later call of the forward stashes its first output.
        reserve = max(self.calls_per_forward - self.forward_calls, 0) * sizes[0]
        return resolve_stash_count(sizes, reserve, lambda nbytes: self.held + nbytes <= self.limit)

    def _on_optimizer_step(self, optimizer, args, kwargs) -> None:
        if self.seen and self.steps < MEASURED_STEPS:
            self.peak = max(self.peak, torch.cuda.max_memory_reserved())
            self.steps += 1
        self.seen = False
        self.forward_calls = 0
        # What a forward stashed and no backward took back.
        for owner in list(self.owners):
            owner.__dict__.pop(_STASH_ATTR, None)
        self.held = 0


_budget = _Budget()


class _GraphCapture:
    """A layer graph's capture the stash serves: of a forward, which may stash ``count`` outputs, plans ``planned`` of
    them and stashes ``held``, tensors the forward graph rewrites at each replay; or, given ``held``, of a recompute
    that takes them back."""

    def __init__(self, held: tuple[torch.Tensor, ...] | None, count: int):
        self.held = held
        self.count = count
        self.planned = 0
        self.recompute = held is not None


class _Captures:
    """The capture under way, if any."""

    def __init__(self):
        self.current: _GraphCapture | None = None


_captures = _Captures()


def _stashes_for(layer: torch.nn.Module) -> bool:
    """A training call of ``layer`` that its checkpoint will recompute on the device."""
    return (
        layer.training
        and getattr(layer, "gradient_checkpointing", False)
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
        and checkpoints_on_device(layer)
    )


class _Planned:
    """A stash a forward under way planned, of ``nbytes``, which its outputs take the place of once made."""

    def __init__(self, nbytes: int):
        self.nbytes = nbytes


def _nbytes(entry: _Planned | tuple[torch.Tensor, ...]) -> int:
    return entry.nbytes if isinstance(entry, _Planned) else sum(t.nbytes for t in entry)


def plan_stash(layer: torch.nn.Module, key: torch.Tensor, sizes: Sequence[int]) -> int:
    """How many leading outputs of ``sizes`` bytes the forward of ``layer``'s call on ``key`` (the input its checkpoint
    saves) stashes, the family ordering them by the recompute each saves per byte: as many as the budget or a layer
    graph's capture fits, where the forward runs under a checkpoint on the device, and none inside a recompute. The
    forward hands :func:`stash_output` tensors of those bytes in all once it made them. A family calls it for every
    such forward, one offering nothing included, so a second forward on ``key`` drops the first one's stash."""
    if (capture := _captures.current) is not None:
        if capture.recompute:
            return 0
        capture.planned = min(capture.count, len(sizes))
        return capture.planned
    if not uses_recompute_stash() or in_backward_pass() or not _stashes_for(layer):
        return 0
    stashes = layer.__dict__.setdefault(_STASH_ATTR, WeakIdKeyDictionary())
    _budget.track(layer)
    if key in stashes:
        # A second forward on the same input before the first one's backward: neither recompute can tell its own.
        if (previous := stashes[key]) is not None:
            _budget.held -= _nbytes(previous)
        stashes[key] = None
        return 0
    count = _budget.stash_count(key, sizes) if sizes and _budget.stopped is None and key.is_cuda else 0
    # Planned or not, a later forward on the same input must find this one.
    stashes[key] = _Planned(sum(sizes[:count])) if count else None
    _budget.held += sum(sizes[:count])
    return count


def stash_output(layer: torch.nn.Module, key: torch.Tensor, outputs: Sequence[torch.Tensor]) -> None:
    """Keep ``outputs``, the bytes :func:`plan_stash` planned for ``layer``'s call on ``key``, for the recompute of that
    call."""
    if (capture := _captures.current) is not None:
        capture.held = tuple(t.detach() for t in outputs)
        return
    stashes = layer.__dict__.get(_STASH_ATTR)
    planned = stashes.get(key) if stashes is not None else None
    if not isinstance(planned, _Planned) or planned.nbytes != sum(t.nbytes for t in outputs):
        raise RuntimeError(
            f"{type(layer).__name__} stashed {len(outputs)} outputs of {sum(t.nbytes for t in outputs)} bytes where no "
            f"plan_stash of the same call planned them: the forward must stash exactly the outputs its plan counted."
        )
    stashes[key] = tuple(t.detach() for t in outputs)


def take_stashed_output(layer: torch.nn.Module, key: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
    """Inside the recompute of ``layer``'s call on ``key``, the leading outputs its forward stashed, removed from the
    stash; ``None`` elsewhere and for a call nothing was stashed for."""
    if (capture := _captures.current) is not None:
        return capture.held
    if not in_backward_pass():
        return None
    # A recompute: the forward that stashed has ended.
    _budget.forward_calls = 0
    stashes = layer.__dict__.get(_STASH_ATTR)
    if stashes is None:
        return None
    entry = stashes.pop(key, None)
    if entry is None:
        return None
    _budget.held -= _nbytes(entry)
    # A plan whose forward never stashed leaves nothing to take.
    return None if isinstance(entry, _Planned) else entry


def held_bytes() -> int:
    """The bytes the stashes hold now."""
    return _budget.held


def stash_sizes() -> tuple[int, ...]:
    """The bytes of each output the largest call of the measured steps offered to stash, in the family's order."""
    return _budget.sizes


def restart_peak_measurement() -> None:
    """Measure the reserved peak again over the next ``MEASURED_STEPS`` optimizer steps, stashing nothing meanwhile:
    memory the measured steps had free was taken since, as by weights that came back to the device."""
    if _budget.steps >= MEASURED_STEPS:
        _budget.steps, _budget.limit = 0, None


def stop_stashing(reason: str) -> None:
    """Make no stash from here on, as when another user of the free memory takes it; stashes held still serve their
    recompute."""
    if _budget.stopped is None:
        _budget.stopped = reason
        if is_global_main_process():
            logger.info(f"Checkpointed layers stash nothing from here on: {reason}.")


@contextlib.contextmanager
def capturing_into_graph(held: tuple[torch.Tensor, ...] | None = None, count: int = 0):
    """Route the stash through a layer graph's capture. Without ``held``, the forward's plan stashes up to ``count``
    outputs, the context yielding how many it planned as ``.planned`` and the tensors it stashed as ``.held``: the
    forward graph rewrites those at each replay. With it, ``take_stashed_output`` returns ``held`` to the recompute
    being captured."""
    previous, _captures.current = _captures.current, _GraphCapture(held, count)
    try:
        yield _captures.current
    finally:
        _captures.current = previous
