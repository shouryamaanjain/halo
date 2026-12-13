"""Frozen weights a training run does not read, parked in pinned host memory that the GPU reads in place through
unified addressing. Each stays a CUDA parameter of its shape, values and own storage, so any read sees them, only
slower, while the device memory it held goes to the recompute stash and the layer graphs. A family names the weights
and when to park and bring them back. ``HALO_PARK_WEIGHTS=0`` keeps them on the device."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from halo.env import env_flag
from halo.kernels.row_gather import gather_rows
from halo.models.layer_graphs import restart_capture_count
from halo.models.recompute_stash import restart_peak_measurement
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_HOST_ATTR = "_halo_parked_host"
# Each parked tensor starts at a multiple of this in the host buffer, the CUDA caching allocator's alignment.
_ALIGNMENT = 512


def uses_weight_parking() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_PARK_WEIGHTS", True)


class _HostBytes:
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


def is_parked(parameter: torch.Tensor) -> bool:
    return _HOST_ATTR in parameter.__dict__


def lookup_rows(weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``weight``'s rows at ``indices``, as ``F.embedding`` reads them. A parked weight's distinct rows cross the host
    link once each, since a batch of text repeats most of its tokens, with no host read for int64 indices
    (:func:`gather_rows`); for others the host waits to learn how many there are. A CUDA graph capture reads every
    row."""
    if not is_parked(weight) or torch.cuda.is_current_stream_capturing():
        return F.embedding(indices, weight)
    if indices.dtype == torch.long:
        return gather_rows(weight, indices)
    distinct, inverse = torch.unique(indices, return_inverse=True)
    return F.embedding(distinct, weight)[inverse]


@torch.no_grad()
def park_row_map(
    weight: torch.Tensor, transform: Callable[[torch.Tensor], torch.Tensor], chunk_rows: int
) -> torch.Tensor:
    """``transform`` of ``weight``'s rows, in pinned host memory that the GPU reads in place, as a CUDA tensor that
    :func:`lookup_rows` reads as it reads a parked weight. Each chunk ``transform`` takes holds ``chunk_rows`` rows,
    the last one ending at the last row and so overlapping the one before, or every row where there are fewer; it must
    hand back rows of the chunk's shape and dtype."""
    rows = weight.shape[0]
    height = min(chunk_rows, rows)
    host = torch.empty(weight.nbytes, dtype=torch.uint8, pin_memory=True)
    table = host.view(weight.dtype).view(weight.shape)
    starts = [*range(0, rows - height, height), rows - height]
    for start in starts:
        chunk = transform(weight[start : start + height])
        if chunk.shape != (height, *weight.shape[1:]) or chunk.dtype != weight.dtype:
            raise ValueError(
                f"a row map hands back rows of its chunk's shape and dtype: got {chunk.dtype} {tuple(chunk.shape)} "
                f"for {weight.dtype} rows of shape {(height, *weight.shape[1:])}"
            )
        table[start : start + height].copy_(chunk)
    mapped = torch.as_tensor(_HostBytes(host), device=weight.device).view(weight.dtype).view(weight.shape)
    mapped.__dict__[_HOST_ATTR] = host
    return mapped


def _parkable(root: nn.Module, parameters: Sequence[nn.Parameter]) -> list[nn.Parameter]:
    """The frozen whole CUDA parameters among ``parameters`` whose storage no other tensor of ``root`` shares: a tied
    weight or a view into a shared buffer would keep its storage on the device or another user reading the host."""
    users = Counter(
        t.untyped_storage().data_ptr()
        for _, t in (*root.named_parameters(remove_duplicate=False), *root.named_buffers(remove_duplicate=False))
    )
    chosen: dict[int, nn.Parameter] = {}
    for p in parameters:
        storage = p.untyped_storage()
        if (
            type(p) is nn.Parameter
            and p.is_cuda
            and p.numel() > 0
            and not p.requires_grad
            and not is_parked(p)
            and p.is_contiguous()
            and p.storage_offset() == 0
            and storage.nbytes() == p.nbytes
            and users[storage.data_ptr()] == 1
        ):
            chosen[id(p)] = p
    return list(chosen.values())


def park_weights(root: nn.Module, parameters: Sequence[nn.Parameter]) -> int:
    """Park each of ``parameters`` that is frozen and owns a CUDA storage no other tensor of ``root`` shares, and
    return the bytes the device got back. The peak memory statistics restart, so the steps the stash and the layer
    graphs measure see the memory free."""
    chosen = _parkable(root, parameters)
    if not chosen:
        return 0
    offsets, total = [], 0
    for p in chosen:
        offsets.append(total)
        total += -(-p.nbytes // _ALIGNMENT) * _ALIGNMENT
    host = torch.empty(total, dtype=torch.uint8, pin_memory=True)
    for p, offset in zip(chosen, offsets, strict=True):
        view = host[offset : offset + p.nbytes]
        view.view(p.dtype).view(p.shape).copy_(p.detach())
        mapped = torch.as_tensor(_HostBytes(view), device=p.device)
        p.data = mapped.view(p.dtype).view(p.shape)
        p.__dict__[_HOST_ATTR] = view
    freed = sum(p.nbytes for p in chosen)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if is_global_main_process():
        logger.info(
            f"Parked {freed / 2**30:.2f} GiB of frozen weights ({len(chosen)} tensors) in pinned host memory, which "
            "the GPU reads in place; HALO_PARK_WEIGHTS=0 keeps them on the device."
        )
    return freed


def restore_weights(parameters: Sequence[nn.Parameter], reason: str) -> int:
    """Copy each parked one of ``parameters`` back to device memory and return its bytes. The stash and the layer
    graphs measured the device without them, so the stash measures its peak again, and the layer graphs count their
    steady steps again or, once captured, close."""
    parked = [p for p in parameters if is_parked(p)]
    if not parked:
        return 0
    restart_peak_measurement()
    restart_capture_count(f"parked weights came back to the device: {reason}")
    for p in parked:
        device = torch.empty_like(p, memory_format=torch.contiguous_format)
        device.view(-1).view(torch.uint8).copy_(p.__dict__.pop(_HOST_ATTR))
        p.data = device
    restored = sum(p.nbytes for p in parked)
    if is_global_main_process():
        logger.info(f"{restored / 2**30:.2f} GiB of parked weights came back to the device: {reason}.")
    return restored
