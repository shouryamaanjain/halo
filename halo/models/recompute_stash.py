"""Outputs a gradient-checkpointed layer's forward keeps for its recompute, which then skips the work that made them,
in the memory three optimizer steps' reserved peaks leave free. Where that leaves most calls their first output alone,
the earliest calls hold their frozen weights in pinned host memory until their recompute, copied back as 12-bit planes
(:mod:`halo.kernels.weight_codec`), and the next calls keep only the planes on the device. ``HALO_RECOMPUTE_STASH``,
``HALO_HOST_WEIGHTS``, ``HALO_HOST_WEIGHT_CODEC`` and ``HALO_RESIDENT_PLANES`` set to 0 turn each off."""

from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import logging
import weakref
from collections.abc import Callable, Sequence

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.utils.checkpoint import checkpoint, noop_context_fn
from torch.utils.weak import WeakIdKeyDictionary

from halo.env import env_flag
from halo.kernels.weight_codec import (
    Bf16Planes,
    decode_staged,
    encodable,
    encode_bf16,
    planes_bytes,
    stage_planes,
    staged_bytes,
)
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_STASH_ATTR = "_halo_recompute_stash"
# On a layer whose frozen weights the stash held on the host: their pinned copies, made once.
_WEIGHTS_ATTR = "_halo_stash_host_weights"
# Optimizer steps measured before the first stash: a checkpointing plan applied at the end of one changes the next.
MEASURED_STEPS = 3
# Share of the device the stashes leave free beyond the reserved peak they are measured against, of steps that ran the
# same calls without them. A stashing step reserves more beyond the memory it uses than those steps do: at the reference
# row's eager points, 1.8 to 2.0 GiB against about 1.0 GiB. At 1.5% the allocator then reserved to within 0.15 GiB of
# the device, and two of eight runs at 4,096 x 1 ran out of memory at their first stashing step.
HEADROOM_FRACTION = 0.025
# Multiple of a measured forward's time on the device that copying back the weights a forward held on the host may
# take, at the link's measured rate. A backward whose stash spares most of the recompute runs about 1.3 forwards, as
# the frozen weights take no gradient of their own, and the copies run from its first recompute to the last held
# call's.
FORWARD_COPY_SHARE = 1.25
# Bytes the link's rate is timed over, the copies it takes the fastest of, and the alignment of each weight in pinned
# host memory.
_PROBE_BYTES = 64 << 20
_PROBE_COPIES = 5
_HOST_ALIGN = 4096


def uses_recompute_stash() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_RECOMPUTE_STASH", True)


def uses_host_weights() -> bool:
    """``HALO_HOST_WEIGHTS`` (default on), read where the budget is set."""
    return env_flag("HALO_HOST_WEIGHTS", True)


def uses_host_weight_codec() -> bool:
    """``HALO_HOST_WEIGHT_CODEC`` (default on), read where the budget is set."""
    return env_flag("HALO_HOST_WEIGHT_CODEC", True)


def uses_resident_planes() -> bool:
    """``HALO_RESIDENT_PLANES`` (default on), read where the budget is set."""
    return env_flag("HALO_RESIDENT_PLANES", True)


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


def _stash_counts(calls: int, sizes: Sequence[int], room: int) -> list[int]:
    """How many leading outputs of ``sizes`` bytes each of a forward's ``calls`` calls stashes with ``room`` bytes
    beyond every call's first output: the latest calls all but their last, since the backward takes those back first,
    one call before them what is left of those, and the latest calls their last with what remains. The family orders a
    call's outputs by the recompute each saves per byte, so the last saves the least."""
    inner = sum(sizes[1:-1])
    whole = min(room // inner, calls) if inner else calls
    counts = [1] * (calls - whole) + [len(sizes) - 1] * whole
    spare = room - whole * inner
    if whole < calls:
        extra = resolve_stash_count(sizes[1:-1], 0, lambda nbytes: nbytes <= spare)
        counts[calls - whole - 1] += extra
        spare -= sum(sizes[1 : 1 + extra])
    for index in range(calls - min(spare // sizes[-1], whole), calls):
        counts[index] += 1
    return counts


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
    call's input with the bytes of the outputs it offered, of the weights it named and of their copy back, the most
    calls one forward made, the calls of the forward under way, the bytes the stashes may hold once those steps ran,
    the bytes they hold, and why stashing stopped, once it has; the marks timing those steps' forward on the device,
    the device and the fastest rate the link copied in at the end of each of those steps, and the plan and host weights
    of a budget that holds some calls' weights on the host."""

    def __init__(self):
        self.steps = 0
        self.seen = False
        self.peak = 0
        self.largest = 0
        self.sizes: tuple[int, ...] = ()
        self.weight_bytes = 0
        self.link_bytes = 0
        self.calls_per_forward = 0
        self.forward_calls = 0
        self.limit: int | None = None
        self.held = 0
        self.stopped: str | None = None
        self.owners: weakref.WeakSet = weakref.WeakSet()
        self.marks: list[torch.cuda.Event | None] = [None] * 2
        self.device: torch.device | None = None
        self.rate = 0.0
        self.plan: tuple[tuple[int, bool], ...] | None = None
        self.host: _HostWeights | None = None
        self._hook = None

    def track(self, layer: torch.nn.Module) -> None:
        """Clear ``layer``'s stash at the end of each optimizer step."""
        if self._hook is None:
            self._hook = register_optimizer_step_post_hook(self._on_optimizer_step)
        self.owners.add(layer)

    def stash_count(
        self, key: torch.Tensor, sizes: Sequence[int], weight_bytes: int, link_bytes: int
    ) -> tuple[int, bool, bool]:
        """How many leading outputs of ``sizes`` bytes a call on ``key`` stashes, whether it holds its frozen
        weights of ``weight_bytes`` off the device until its recompute, whose copy back moves ``link_bytes`` with the
        codec, and whether only their planes stay on the device: the plan's for the call's place in the forward, its
        outputs where they fit, otherwise the most that fit, leaving each later call of the forward room for its
        first. The weights away from the device add to the room, and the planes kept on it take from it. While the
        first steps run, none, and the call is recorded."""
        self.forward_calls += 1
        if self.steps < MEASURED_STEPS:
            self.seen = True
            self.device = key.device
            if key.numel() >= self.largest:
                self.largest, self.sizes = key.numel(), tuple(sizes)
                self.weight_bytes, self.link_bytes = weight_bytes, link_bytes
            self.calls_per_forward = max(self.calls_per_forward, self.forward_calls)
            self._mark(0 if self.forward_calls == 1 else 1)
            return 0, False, False
        if self.limit is None:
            self.limit = spare_bytes(self.peak, HEADROOM_FRACTION)
            self.plan = self._weight_plan(key.device) if uses_host_weights() else None
            if is_global_main_process():
                logger.info(
                    f"Checkpointed layers may stash {max(self.limit, 0) / 2**30:.2f} GiB of outputs for their "
                    f"recompute beside a {self.peak / 2**30:.2f} GiB reserved peak."
                )
                if self.host is not None:
                    host = self.host
                    moved = (
                        f", each call's copy back moving {self.link_bytes / 2**30:.2f} GiB of 12-bit planes"
                        if host.codec
                        else ""
                    )
                    logger.info(
                        f"The first {host.calls} of a forward's {self.calls_per_forward} checkpointed calls hold their "
                        f"{self.weight_bytes / 2**30:.2f} GiB of frozen weights each in pinned host memory from their "
                        f"forward to their recompute, and the stash may hold that much more: the link copied "
                        f"{host.rate / 1e9:.1f} GB/s in, beside a {host.forward * 1e3:.0f} ms forward{moved}."
                    )
                    if host.resident:
                        logger.info(
                            f"The next {host.resident} calls keep only their weights' planes on the device from their "
                            f"forward to their recompute, which decodes them there."
                        )
        # A larger call than any measured would raise the peak past the one the limit was taken from.
        if key.numel() > self.largest:
            return 0, False, False
        host = self.host
        room = self.limit + (host.away - host.resident_bytes if host is not None else 0)
        index = self.forward_calls - 1
        count, holds = self.plan[index] if self.plan is not None and index < len(self.plan) else (0, False)
        holds = holds and weight_bytes > 0
        resident = holds and host is not None and index >= host.calls
        if count and self.held + sum(sizes[: min(count, len(sizes))]) <= room:
            return min(count, len(sizes)), holds, resident
        # Each later call of the forward stashes its first output.
        reserve = max(self.calls_per_forward - self.forward_calls, 0) * sizes[0]
        return resolve_stash_count(sizes, reserve, lambda nbytes: self.held + nbytes <= room), holds, resident

    def _mark(self, index: int) -> None:
        """Record mark ``index``: a measured forward's first call at 0 and its latest at 1."""
        if self.marks[index] is None:
            self.marks[index] = torch.cuda.Event(enable_timing=True)
        self.marks[index].record()

    def _forward_seconds(self) -> float | None:
        """The time on the device of the last measured forward from its first call to its latest, scaled to all its
        calls; ``None`` where a measured forward left either unmarked."""
        start, end = self.marks
        if start is None or end is None:
            return None
        end.synchronize()
        return start.elapsed_time(end) / 1e3 * self.calls_per_forward / (self.calls_per_forward - 1)

    def _weight_plan(self, device: torch.device) -> tuple[tuple[int, bool], ...] | None:
        """For each call of a forward, how many leading outputs it stashes (:func:`_stash_counts`) and whether it
        holds its weights off the device. The earliest calls hold theirs on the host: as many as the link copies back,
        at the fastest rate its probes read, in ``FORWARD_COPY_SHARE`` times the last measured forward, as 12-bit
        planes where the codec is on and some of the weights are bf16, and no more than leave every call but one its
        whole stash. With the codec, the calls after them keep only those planes on the device, each leaving the
        weights' bytes less the planes': as many as leave every call every output but its last, fewer where the
        backward's last decode of planes, the earliest such call's, would not fit the budget with every weight back on
        the device beside all the planes and the stashes of the calls up to that one. ``None`` where all but one call
        keep their whole stash without, the measured steps timed no forward, or no call would hold its weights; the
        budget then stashes what fits. A weight whose planes would keep too many elements apart copies its raw bytes,
        more than the plan counted, and its recompute may wait for it."""
        calls, sizes, weights, limit = self.calls_per_forward, self.sizes, self.weight_bytes, self.limit
        if calls < 2 or len(sizes) < 2 or not weights or limit < calls * sizes[0]:
            return None
        rest = sum(sizes[1:])
        whole = (limit - calls * sizes[0]) // rest
        forward = self._forward_seconds()
        if whole >= calls - 1 or forward is None:
            return None
        rate = max(self.rate, _copy_in_rate(device))
        codec = uses_host_weight_codec() and 0 < self.link_bytes < weights
        link = self.link_bytes if codec else weights
        held = min(
            int(FORWARD_COPY_SHARE * rate * forward // link), -(-(calls - 1 - whole) * rest // weights), calls - 1
        )
        if held < 1:
            return None

        def counts(resident: int) -> list[int]:
            return _stash_counts(calls, sizes, limit + held * weights + resident * (weights - link) - calls * sizes[0])

        def planes_budget(resident: int) -> int:
            # The backward's last decode of planes leaves every weight on the device beside all the planes and the
            # stashes of the calls up to the earliest resident one, the others' taken back.
            return limit - sum(sum(sizes[:count]) for count in counts(resident)[: held + 1])

        resident = 0
        if codec and uses_resident_planes():
            # Each call keeping every output but its last needs this much more room than the held weights leave.
            short = calls * (rest - sizes[-1]) - (limit + held * weights - calls * sizes[0])
            resident = max(min(-(-short // (weights - link)), calls - 1 - held), 0)
            while resident and resident * link > planes_budget(resident):
                resident -= 1
        budget = planes_budget(resident) if resident else 0
        self.host = _HostWeights(device, held, rate, forward, codec, resident, budget)
        return tuple((count, index < held + resident) for index, count in enumerate(counts(resident)))

    def _on_optimizer_step(self, optimizer, args, kwargs) -> None:
        if self.seen and self.steps < MEASURED_STEPS:
            # The link can copy at under a third of its rate for longer than one probe's five copies; a probe at the
            # end of each measured step and one at the plan span seconds, and the plan takes the fastest. The peak is
            # read after the probe, so memory its copies reserved counts as well.
            if self.device is not None and self.stopped is None and uses_host_weights():
                self.rate = max(self.rate, _copy_in_rate(self.device))
            self.peak = max(self.peak, torch.cuda.max_memory_reserved())
            self.steps += 1
        self.seen = False
        self.forward_calls = 0
        # What a forward stashed and no backward took back; weights a forward held stay away until the next call that
        # reads them.
        for owner in list(self.owners):
            owner.__dict__.pop(_STASH_ATTR, None)
        self.held = 0


def _copy_in_rate(device: torch.device) -> float:
    """Bytes a second pinned host memory copies to ``device``, timed over the fastest of ``_PROBE_COPIES`` copies of
    ``_PROBE_BYTES`` after an untimed one: on a link that copies 14.5 GB/s, a single timed copy read 5.5 to 7.6 GB/s in
    6 of 375 runs of the release."""
    source = torch.empty(_PROBE_BYTES, dtype=torch.uint8, pin_memory=True)
    target = torch.empty(_PROBE_BYTES, dtype=torch.uint8, device=device)
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(_PROBE_COPIES + 1)]
    target.copy_(source, non_blocking=True)
    marks[0].record()
    for mark in marks[1:]:
        target.copy_(source, non_blocking=True)
        mark.record()
    marks[-1].synchronize()
    fastest = min(start.elapsed_time(end) for start, end in zip(marks[:-1], marks[1:], strict=True))
    return _PROBE_BYTES / (fastest / 1e3)


class _HostArray:
    """A pinned host tensor's bytes as a CUDA array: under unified addressing a pinned host pointer is valid on the
    device, and torch wraps an object with ``__cuda_array_interface__`` as a CUDA tensor without a copy, holding the
    object, and so the host tensor, for the tensor's life."""

    def __init__(self, host: torch.Tensor):
        self.host = host
        self.__cuda_array_interface__ = {
            "shape": (host.nbytes,),
            "typestr": "|u1",
            "data": (host.data_ptr(), False),
            "version": 3,
            "strides": None,
        }


def _extent(p: torch.Tensor) -> torch.Tensor | None:
    """``p``'s whole storage as one tensor: ``p`` where it fills its storage, or the row-major ``[rows, row stride]``
    buffer a row-major ``p`` is a column window of, as a folded LoRA base weight is; ``None`` for any other layout."""
    storage = p.untyped_storage().nbytes()
    if p.is_contiguous() and p.storage_offset() == 0 and storage == p.nbytes:
        return p.data
    if p.dim() != 2 or p.stride(1) != 1:
        return None
    rows, cols = p.shape
    width, column = p.stride(0), p.storage_offset()
    if width <= cols or column + cols > width or storage != rows * width * p.element_size():
        return None
    return torch.as_strided(p.data, (rows, width), (width, 1), 0)


def _window(extent: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """``p``'s place in ``extent``, a copy of its whole storage."""
    return torch.as_strided(extent, p.shape, p.stride(), p.storage_offset())


class _LayerWeights:
    """A layer's frozen ``weights``, each with the whole storage it sits in, copied once into pinned host memory that
    the device reads in place while they are away from it, which ``store`` copies back. Where ``store`` uses the codec,
    each bf16 storage is also encoded once, its planes and kept-apart elements in pinned host memory, which the copy
    back moves in place of its bytes into a staging buffer of its own on the device: a buffer no larger than the
    storage fits where the stash freed memory, as one buffer of the layer's planes would not. Once ``arrived``
    completes, ``back`` holds the copies of the raw storages, and ``staging`` the planes of the rest, which the layer's
    next call decodes into new memory. A ``resident`` layer's planes stay on the device in ``planes``, made at its
    first hold, which the decode reads in place; its weights the codec does not take never leave the device."""

    def __init__(self, store: _HostWeights, weights: tuple[torch.nn.Parameter, ...], resident: bool = False):
        self.store = store
        self.weights = weights
        self.resident = resident
        extents = [_extent(p) for p in weights]
        slots = [-(-extent.nbytes // _HOST_ALIGN) * _HOST_ALIGN for extent in extents]
        buffer = torch.empty(sum(slots), dtype=torch.uint8, pin_memory=True)
        host, offset = [], 0
        for extent, slot in zip(extents, slots, strict=True):
            view = buffer[offset : offset + extent.nbytes]
            view.view(extent.dtype).view(extent.shape).copy_(extent)
            host.append(view)
            offset += slot
        self.host = tuple(view.view(e.dtype).view(e.shape) for view, e in zip(host, extents, strict=True))
        self.mapped = tuple(
            torch.as_tensor(_HostArray(view), device=e.device).view(e.dtype).view(e.shape)
            for view, e in zip(host, extents, strict=True)
        )
        self.encoded: tuple[Bf16Planes | None, ...] = tuple(
            encode_bf16(extent) if store.codec and encodable(extent) else None for extent in extents
        )
        self.staged = tuple(0 if planes is None else staged_bytes(planes) for planes in self.encoded)
        self.nbytes = sum(extent.nbytes for extent in extents)
        # The bytes a hold takes off the device: a resident layer's encoded storages alone.
        self.leaving = (
            sum(e.nbytes for e, planes in zip(extents, self.encoded, strict=True) if planes is not None)
            if resident
            else self.nbytes
        )
        self.planes: tuple[torch.Tensor | None, ...] | None = None
        self.away = False
        self.back: tuple[torch.Tensor | None, ...] | None = None
        self.staging: tuple[torch.Tensor | None, ...] | None = None
        self.arrived: torch.cuda.Event | None = None


class _HostWeights:
    """The frozen weights a forward's earliest ``calls`` calls hold in pinned host memory from their forward to their
    recompute: the side stream that copies them back, the layers whose weights are away in the order they left, and
    the device bytes those weights left free. ``rate`` and ``forward`` are what the plan measured: the link's bytes a
    second in and the forward's seconds. With ``codec``, each bf16 storage the codec takes moves as 12-bit planes, and
    the ``resident`` calls after those keep their planes on the device, ``resident_bytes`` in all and no more than
    ``planes_budget``, decoding them in place at their recompute; once stashing stops, each frees its planes with its
    weights on the device."""

    def __init__(
        self,
        device: torch.device,
        calls: int,
        rate: float,
        forward: float,
        codec: bool = False,
        resident: int = 0,
        planes_budget: int = 0,
    ):
        self.calls, self.rate, self.forward, self.codec, self.resident = calls, rate, forward, codec, resident
        self.planes_budget = planes_budget
        self.stream = torch.cuda.Stream(device)
        self.pending: list[_LayerWeights] = []
        self.away = 0
        self.residents: list[_LayerWeights] = []
        self.resident_bytes = 0
        self.releasing = False

    def hold(self, layer: torch.nn.Module, weights: tuple[torch.nn.Parameter, ...], resident: bool = False) -> None:
        """Point ``weights`` at their pinned host copies, made at the layer's first hold, and give the device back
        their memory: the calls queued on the device's stream that read them run before any later use of it. A
        ``resident`` layer gives back only its encoded storages', its planes staged on the device at its first hold,
        and keeps its weights where those planes would take the resident layers past ``planes_budget``, as when a
        forward's calls came in another order, or the planes came out larger than the plan counted."""
        held = layer.__dict__.get(_WEIGHTS_ATTR)
        if (
            held is None
            or held.store is not self
            or tuple(map(id, held.weights)) != tuple(map(id, weights))
            or held.resident != resident
        ):
            if held is not None and held.store is self:
                self._free_planes(held)
            held = _LayerWeights(self, weights, resident)
            layer.__dict__[_WEIGHTS_ATTR] = held
        if held.away:
            return
        if held.resident and held.planes is None and self.resident_bytes + sum(held.staged) > self.planes_budget:
            return
        for p, mapped, planes in zip(held.weights, held.mapped, held.encoded, strict=True):
            if planes is not None or not held.resident:
                p.data = _window(mapped, p)
        held.away = True
        self.away += held.leaving
        if not held.resident:
            self.pending.append(held)
        elif held.planes is None:
            self._stage_resident(held)

    def _stage_resident(self, held: _LayerWeights) -> None:
        """Copy ``held``'s planes from pinned host memory into one buffer of its own on the device, which it keeps, on
        the side stream once the work queued before ran: the buffer may reuse the memory of the weights it read. A
        buffer per weight left seven blocks per layer standing between the blocks the allocator reuses every step: at
        1,024 x 6 it then reserved up to 3.1 GiB beyond its allocation peak, against 1.6 GiB without resident planes,
        and ran out of device memory."""
        device = held.weights[0].device
        whole = torch.empty(sum(held.staged), dtype=torch.uint8, device=device)
        starts = itertools.accumulate(held.staged, initial=0)
        held.planes = tuple(
            whole[start : start + staged] if staged else None
            for start, staged in zip(starts, held.staged, strict=False)
        )
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            for planes, buffer in zip(held.encoded, held.planes, strict=True):
                if planes is not None:
                    stage_planes(planes, buffer)
            held.arrived = torch.cuda.Event()
            held.arrived.record()
        self.residents.append(held)
        self.resident_bytes += sum(held.staged)

    def _free_planes(self, held: _LayerWeights) -> None:
        """Free a resident layer's planes, whose decodes the compute stream queued after their staging."""
        if held.planes is not None:
            held.planes = None
            self.resident_bytes -= sum(held.staged)
            self.residents = [other for other in self.residents if other is not held]

    def release_planes(self) -> None:
        """Free the planes of every resident layer whose weights are on the device, and of each other one once its
        weights come back: no forward holds weights again."""
        self.releasing = True
        for held in list(self.residents):
            if not held.away:
                self._free_planes(held)

    def copy_back(self, held: _LayerWeights) -> None:
        """Start copying ``held``'s weights back on the side stream, after the device ran the work queued before: each
        raw storage into new device memory, and the planes of each other one into a staging buffer, which
        :meth:`bring_back` decodes. Only copies run on the side stream: with the image's one hardware queue, a kernel
        there that waited for a copy would hold back every kernel queued after it."""
        device = held.weights[0].device
        # Allocated on the compute stream, whose queued work may still use the memory they reuse.
        held.back = tuple(
            torch.empty(host.shape, dtype=host.dtype, device=device) if planes is None else None
            for host, planes in zip(held.host, held.encoded, strict=True)
        )
        held.staging = tuple(
            torch.empty(staged, dtype=torch.uint8, device=device) if staged else None for staged in held.staged
        )
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            for back, host, planes, staging in zip(held.back, held.host, held.encoded, held.staging, strict=True):
                if planes is None:
                    back.copy_(host, non_blocking=True)
                else:
                    stage_planes(planes, staging)
            held.arrived = torch.cuda.Event()
            held.arrived.record()
        # The decode allocates the rest while the staging buffers live, so the copy counts the weights' whole bytes.
        self.away -= held.nbytes

    def copy_back_ahead(self, budget: _Budget) -> None:
        """Copy back the weights that left latest and are not on their way back yet, which the backward reads next,
        while their bytes fit the budget beside what the stash holds: all of them, as the decode of staged planes
        allocates the weights whole."""
        for held in reversed(self.pending):
            if held.arrived is not None:
                continue
            if budget.held + held.nbytes > budget.limit + self.away - self.resident_bytes:
                return
            self.copy_back(held)

    def bring_back(self, held: _LayerWeights) -> None:
        """Point ``held``'s weights at their copies on the device, copying them back first if no copy started: the
        compute stream waits for the copy and decodes the planes it staged into new device memory, the largest weight
        first, freeing each staging buffer as its decode is queued. A resident layer decodes the planes it keeps."""
        if held.resident:
            self._decode_resident(held)
            return
        if held.arrived is None:
            self.copy_back(held)
        device = held.weights[0].device
        torch.cuda.current_stream(device).wait_event(held.arrived)
        back, staging = list(held.back), list(held.staging)
        held.staging = None
        # The largest first, each staging buffer freed once decoded, where the smaller weights after it may land.
        for i in sorted(range(len(back)), key=lambda i: -held.host[i].nbytes):
            if held.encoded[i] is not None:
                back[i] = torch.empty(held.host[i].shape, dtype=held.host[i].dtype, device=device)
                decode_staged(staging[i], held.encoded[i], back[i])
                staging[i] = None
        for p, copy in zip(held.weights, back, strict=True):
            p.data = _window(copy, p)
        held.back, held.arrived, held.away = None, None, False
        self.pending = [other for other in self.pending if other is not held]

    def _decode_resident(self, held: _LayerWeights) -> None:
        """Decode a resident layer's planes into new device memory on the compute stream, which waits for their
        staging once, the largest weight first, and point its encoded weights there."""
        device = held.weights[0].device
        if held.arrived is not None:
            torch.cuda.current_stream(device).wait_event(held.arrived)
            held.arrived = None
        for i in sorted(range(len(held.weights)), key=lambda i: -held.host[i].nbytes):
            if held.encoded[i] is not None:
                back = torch.empty(held.host[i].shape, dtype=held.host[i].dtype, device=device)
                decode_staged(held.planes[i], held.encoded[i], back)
                held.weights[i].data = _window(back, held.weights[i])
        held.away = False
        self.away -= held.leaving
        if self.releasing:
            self._free_planes(held)

    def bring_all_back(self) -> None:
        """Bring back every weight away and free the resident layers' planes."""
        for held in list(self.pending) + [held for held in self.residents if held.away]:
            self.bring_back(held)
        for held in list(self.residents):
            self._free_planes(held)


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
    """A stash a forward under way planned, of ``nbytes``, which its outputs take the place of once made, and the
    frozen ``weights`` its call holds off the device once it stashed them, ``resident`` where their planes stay."""

    def __init__(self, nbytes: int, weights: tuple[torch.nn.Parameter, ...] = (), resident: bool = False):
        self.nbytes = nbytes
        self.weights = weights
        self.resident = resident


def _holdable(layer: torch.nn.Module, weights: Sequence[torch.nn.Parameter]) -> tuple[torch.nn.Parameter, ...]:
    """The frozen CUDA parameters among ``weights`` that fill their storage or are a column window of it, as a folded
    LoRA base weight is, each storage once, which the stash may hold on the host with the rest of that storage; none
    where any of ``layer``'s held weights is still away."""
    held = layer.__dict__.get(_WEIGHTS_ATTR)
    if held is not None and held.away:
        return ()
    chosen: dict[int, torch.nn.Parameter] = {}
    for p in weights:
        if (
            type(p) is torch.nn.Parameter
            and p.is_cuda
            and p.numel() > 0
            and not p.requires_grad
            and _extent(p) is not None
        ):
            chosen.setdefault(p.untyped_storage().data_ptr(), p)
    return tuple(chosen.values())


def _nbytes(entry: _Planned | tuple[torch.Tensor, ...]) -> int:
    return entry.nbytes if isinstance(entry, _Planned) else sum(t.nbytes for t in entry)


def plan_stash(
    layer: torch.nn.Module, key: torch.Tensor, sizes: Sequence[int], weights: Sequence[torch.nn.Parameter] = ()
) -> int:
    """How many leading outputs of ``sizes`` bytes the forward of ``layer``'s call on ``key`` (the input its checkpoint
    saves) stashes, the family ordering them by the recompute each saves per byte: as many as the budget or a layer
    graph's capture fits, where the forward runs under a checkpoint on the device, and none inside a recompute. The
    forward hands :func:`stash_output` tensors of those bytes in all once it made them. ``weights`` are frozen
    parameters only the call's forward and its recompute read, which the budget may hold on the host between them; the
    family calls :func:`weights_on_device` before any forward of ``layer`` reads them. A family calls it for every such
    forward, one offering nothing included, so a second forward on ``key`` drops the first one's stash."""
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
    count, holds, resident, holdable = 0, False, False, ()
    if sizes and _budget.stopped is None and key.is_cuda:
        holdable = _holdable(layer, weights)
        weight_bytes = [p.untyped_storage().nbytes() for p in holdable]
        # A copy back with the codec moves the planes of each bf16 storage of an even size and the raw bytes of the rest.
        encoded = [
            nbytes // 2 if p.dtype == torch.bfloat16 and nbytes % 4 == 0 else 0
            for p, nbytes in zip(holdable, weight_bytes, strict=True)
        ]
        link_bytes = sum(
            planes_bytes(numel) if numel else nbytes for numel, nbytes in zip(encoded, weight_bytes, strict=True)
        )
        count, holds, resident = _budget.stash_count(key, sizes, sum(weight_bytes), link_bytes)
    # Planned or not, a later forward on the same input must find this one.
    stashes[key] = _Planned(sum(sizes[:count]), holdable if holds else (), resident) if count else None
    _budget.held += sum(sizes[:count])
    return count


def stash_output(layer: torch.nn.Module, key: torch.Tensor, outputs: Sequence[torch.Tensor]) -> None:
    """Keep ``outputs``, the bytes :func:`plan_stash` planned for ``layer``'s call on ``key``, for the recompute of that
    call, and hold on the host the weights the plan holds, which the forward read before."""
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
    if planned.weights and _budget.host is not None:
        _budget.host.hold(layer, planned.weights, planned.resident)


def weights_on_device(layer: torch.nn.Module) -> None:
    """Bring back to the device the weights the stash held on the host since ``layer``'s last forward, before any call
    of ``layer`` reads them; the compute stream waits for their copy back."""
    held = layer.__dict__.get(_WEIGHTS_ATTR)
    if held is not None and held.away:
        held.store.bring_back(held)


def take_stashed_output(layer: torch.nn.Module, key: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
    """Inside the recompute of ``layer``'s call on ``key``, the leading outputs its forward stashed, removed from the
    stash; ``None`` elsewhere and for a call nothing was stashed for. Starts copying back the weights the backward
    reads next, as the stash frees room for them."""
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
    if _budget.host is not None:
        _budget.host.copy_back_ahead(_budget)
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
        _budget.steps, _budget.limit, _budget.plan = 0, None, None
        if _budget.host is not None:
            _budget.host.bring_all_back()
            _budget.host = None


def stop_stashing(reason: str) -> None:
    """Make no stash from here on, as when another user of the free memory takes it; stashes held still serve their
    recompute."""
    if _budget.stopped is None:
        _budget.stopped = reason
        if _budget.host is not None:
            _budget.host.release_planes()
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
