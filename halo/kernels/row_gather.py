"""Rows of a table gathered as ``F.embedding`` gathers them, each distinct index's row read from the table once, as
``torch.unique`` and a gather of the distinct rows read them, but with no host read of how many there are. One kernel
names a position for each index present, a second reads the table's row at each named position, and a third copies
every other position's row from its index's named one."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import launch

# Positions a program of _name_kernel takes.
_NAME_BLOCK = 1024
# The widest row a program of _gather_kernel copies at a time.
_MAX_GATHER_BLOCK = 8192


# The indices may sit at any alignment, and the counts vary from call to call.
@triton.jit(do_not_specialize=["positions", "rows"], do_not_specialize_on_alignment=["indices_ptr"])
def _name_kernel(indices_ptr, named_ptr, positions, rows, BLOCK: tl.constexpr):
    """One of the positions holding each index present, in ``named_ptr`` at the index: of several stores to one
    index, one lands, and every read after the kernel sees that one. An index off the table's ``rows`` stores
    nothing."""
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = position < positions
    index = tl.load(indices_ptr + position, mask=inside, other=0)
    tl.store(named_ptr + index, position, mask=inside & (index >= 0) & (index < rows))


@triton.jit(do_not_specialize=["width", "rows"], do_not_specialize_on_alignment=["indices_ptr"])
def _gather_kernel(
    indices_ptr, named_ptr, table_ptr, out_ptr, width, rows, REPEATS: tl.constexpr, BLOCK: tl.constexpr
):
    """Without ``REPEATS``, each named position's row of the table, and NaN at an index off it; with it, each other
    position's row from the named position of its index, which the launch before wrote."""
    position = tl.program_id(0)
    index = tl.load(indices_ptr + position)
    valid = (index >= 0) & (index < rows)
    named = tl.load(named_ptr + index, mask=valid, other=position)
    cols = tl.arange(0, BLOCK)
    out = out_ptr + position.to(tl.int64) * width
    if REPEATS:
        if named != position:
            source = out_ptr + named.to(tl.int64) * width
            for start in range(0, width, BLOCK):
                in_row = start + cols < width
                tl.store(out + start + cols, tl.load(source + start + cols, mask=in_row), mask=in_row)
    elif named == position:
        source = table_ptr + index * width
        for start in range(0, width, BLOCK):
            in_row = start + cols < width
            row = tl.load(source + start + cols, mask=in_row & valid, other=float("nan"))
            tl.store(out + start + cols, row, mask=in_row)


def gather_rows(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``table``'s rows at ``indices``, bit for bit as ``F.embedding(indices, table)`` reads them, each distinct
    index's row read from ``table`` once, with no host read; a row of NaN at an index off the table, where
    ``F.embedding`` asserts. ``table`` is a contiguous 2-D floating CUDA tensor, which may be pinned host memory the
    device reads in place, and ``indices`` an int64 tensor on its device, fewer than 2**31."""
    if (
        table.dim() != 2
        or not table.is_cuda
        or not table.is_contiguous()
        or not table.is_floating_point()
        or indices.dtype != torch.long
        or indices.device != table.device
        or indices.numel() >= 2**31
    ):
        raise ValueError(
            f"gather_rows takes a contiguous 2-D floating CUDA table and int64 indices on its device, fewer than "
            f"2**31, got a {table.dtype} table {tuple(table.shape)} on {table.device} (contiguous "
            f"{table.is_contiguous()}) and {indices.dtype} indices {tuple(indices.shape)} on {indices.device}"
        )
    flat = indices.reshape(-1)
    positions, (rows, width) = flat.numel(), table.shape
    out = torch.empty(positions, width, device=table.device, dtype=table.dtype)
    if positions:
        named = torch.empty(rows, device=table.device, dtype=torch.int32)
        launch(_name_kernel, (triton.cdiv(positions, _NAME_BLOCK),), flat, named, positions, rows, BLOCK=_NAME_BLOCK)
        block = min(triton.next_power_of_2(width), _MAX_GATHER_BLOCK)
        for repeats in (False, True):
            launch(
                _gather_kernel,
                (positions,),
                flat,
                named,
                table,
                out,
                width,
                rows,
                REPEATS=repeats,
                BLOCK=block,
                num_warps=4,
            )
    return out.view(*indices.shape, width)


def warm_row_gather_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the kernels of :func:`gather_rows` for rows of ``width`` in ``dtype``. Rank-local."""
    gather_rows(torch.zeros(2, width, device=device, dtype=dtype), torch.tensor([0, 1, 0], device=device))
