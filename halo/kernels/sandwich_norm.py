"""Triton kernels for Gemma-2-style sandwich norms, ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` computed in fp32 and stored
in the input's dtype: the norm alone, or a post-norm fused with the residual add after it and with the pre-norm that
reads that sum. The norm alone can pass its input on, so the backward sums that input's later gradient into its own.
One program holds one whole row, so each tensor is read and written once, and every rounding to the input's dtype is
the eager form's. The weights are frozen: the backward returns no weight gradient."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import gdc_wait

from halo.kernels.triton_launch import launch, waits_on_grid

# The widest row one program holds in registers.
MAX_SANDWICH_HIDDEN = 16384


def _launch(hidden: int) -> dict:
    block = triton.next_power_of_2(hidden)
    return {"BLOCK": block, "num_warps": 16 if block >= 8192 else 8}


@triton.jit
def _normalize(x, weight_ptr, cols, in_col, hidden, eps):
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    return x * rstd * (1.0 + weight), rstd


@triton.jit
def _normalize_backward(grad, x, rstd, weight_ptr, cols, in_col, hidden):
    # y = x * r * (1 + w), r = rsqrt(mean(x^2) + eps): dx = r * (g - x * r * mean(g * x * r)) for g = dy * (1 + w).
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    scaled = grad * (1.0 + weight)
    normed = x * rstd
    return rstd * (scaled - normed * (tl.sum(scaled * normed, axis=0) / hidden))


@waits_on_grid
@triton.jit(do_not_specialize=["eps", "next_eps"])
def _sandwich_fwd_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    next_weight_ptr,
    out_ptr,
    next_out_ptr,
    rstd_ptr,
    next_rstd_ptr,
    hidden,
    returned_stride,
    eps,
    next_eps,
    HAS_RESIDUAL: tl.constexpr,
    HAS_NEXT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The rows of the output the call returns last, the next norm's or with none the sum's, ``returned_stride``
    apart; the sum's own rows ``hidden`` apart beside a next norm."""
    gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < hidden
    offsets = row * hidden + cols
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=in_col, other=0.0).to(tl.float32)
    normed, rstd = _normalize(x, weight_ptr, cols, in_col, hidden, eps)
    out = normed.to(dtype)
    tl.store(rstd_ptr + row, rstd)
    if HAS_RESIDUAL:
        residual = tl.load(residual_ptr + offsets, mask=in_col, other=0.0).to(tl.float32)
        out = (residual + out.to(tl.float32)).to(dtype)
    if HAS_NEXT:
        tl.store(out_ptr + offsets, out, mask=in_col)
        next_normed, next_rstd = _normalize(out.to(tl.float32), next_weight_ptr, cols, in_col, hidden, next_eps)
        tl.store(next_rstd_ptr + row, next_rstd)
        tl.store(next_out_ptr + row * returned_stride + cols, next_normed.to(dtype), mask=in_col)
    else:
        tl.store(out_ptr + row * returned_stride + cols, out, mask=in_col)


@waits_on_grid
@triton.jit
def _sandwich_bwd_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    next_weight_ptr,
    rstd_ptr,
    next_rstd_ptr,
    grad_out_ptr,
    grad_next_ptr,
    grad_input_ptr,
    dx_ptr,
    dsum_ptr,
    hidden,
    returned_stride,
    HAS_NEXT: tl.constexpr,
    ADDS_INPUT_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The gradient of the output the call returned last read at its rows ``returned_stride`` apart; the sum's beside a
    next norm at ``hidden``. With ``ADDS_INPUT_GRAD``, the gradient of the input the norm passed on, at ``hidden``,
    added into the input's."""
    gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < hidden
    offsets = row * hidden + cols
    dtype = dx_ptr.dtype.element_ty
    if HAS_NEXT:
        grad = tl.load(grad_out_ptr + offsets, mask=in_col, other=0.0).to(tl.float32)
        out = tl.load(out_ptr + offsets, mask=in_col, other=0.0).to(tl.float32)
        grad_next = tl.load(grad_next_ptr + row * returned_stride + cols, mask=in_col, other=0.0).to(tl.float32)
        next_rstd = tl.load(next_rstd_ptr + row)
        from_next = _normalize_backward(grad_next, out, next_rstd, next_weight_ptr, cols, in_col, hidden)
        # Autograd sums the sum's two gradients in the input's dtype, each rounded to it first.
        grad = (grad + from_next.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
        tl.store(dsum_ptr + offsets, grad.to(dtype), mask=in_col)
    else:
        grad = tl.load(grad_out_ptr + row * returned_stride + cols, mask=in_col, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dx = _normalize_backward(grad, x, rstd, weight_ptr, cols, in_col, hidden)
    if ADDS_INPUT_GRAD:
        # Autograd sums the input's two gradients in the input's dtype, each rounded to it first.
        passed = tl.load(grad_input_ptr + offsets, mask=in_col, other=0.0).to(tl.float32)
        dx = dx.to(dtype).to(tl.float32) + passed
    tl.store(dx_ptr + offsets, dx.to(dtype), mask=in_col)


def _rows(t: torch.Tensor, hidden: int) -> torch.Tensor:
    return t.contiguous().view(-1, hidden)


def _strided_rows(t: torch.Tensor, hidden: int) -> torch.Tensor:
    """``t`` as ``[rows, hidden]`` row-major, its rows possibly apart by more than ``hidden``, copied only where its
    layout has no such view or its rows are not 16-byte aligned."""
    if t.stride(-1) == 1 and t.dim() >= 2:
        try:
            rows = t.view(-1, hidden)
        except RuntimeError:
            rows = None
        if rows is not None and (rows.stride(0) * rows.element_size()) % 16 == 0 and rows.data_ptr() % 16 == 0:
            return rows
    return _rows(t, hidden)


# Inside writing_input_grad_into: the input whose norm's backward writes its gradient into the buffer beside it.
_input_grad_into: tuple[torch.Tensor, torch.Tensor] | None = None


@contextlib.contextmanager
def writing_input_grad_into(x: torch.Tensor, buffer: torch.Tensor) -> Iterator[None]:
    """Inside, the backward of the norm that passes ``x`` on writes ``x``'s gradient into ``buffer`` and returns it
    there, where it would make a tensor of its own: a layer graph's backward, where the gradient arriving at the
    layer's output and the one it leaves for the input share one buffer, then copies nothing there. The backward may
    read that buffer until that norm's: with the norm the layer's first call on ``x``, its backward runs after every
    other one of the layer's, and each row of its kernel reads all it needs before it writes. Raises ``ValueError`` on
    a buffer not contiguous or not of ``x``'s shape, dtype and device, and ``RuntimeError`` inside another."""
    global _input_grad_into
    if _input_grad_into is not None:
        raise RuntimeError("writing_input_grad_into does not nest: its buffer takes one gradient.")
    if buffer.shape != x.shape or buffer.dtype != x.dtype or buffer.device != x.device or not buffer.is_contiguous():
        raise ValueError(
            f"writing_input_grad_into takes a contiguous buffer of the input's shape, dtype and device: "
            f"{tuple(buffer.shape)} {buffer.stride()} {buffer.dtype} on {buffer.device} for {tuple(x.shape)} "
            f"{x.dtype} on {x.device}."
        )
    _input_grad_into = (x, buffer)
    try:
        yield
    finally:
        _input_grad_into = None


def _take_input_grad_into(rows: torch.Tensor) -> torch.Tensor | None:
    """The buffer :func:`writing_input_grad_into` gave the gradient of the input that ``rows`` views, as rows, taken;
    ``None`` for any other input."""
    global _input_grad_into
    if _input_grad_into is None:
        return None
    x, buffer = _input_grad_into
    if rows.data_ptr() != x.data_ptr() or rows.numel() != x.numel() or not rows.is_contiguous():
        return None
    _input_grad_into = None
    return buffer.view(rows.shape)


class _SandwichNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        eps: float,
        next_weight: torch.Tensor | None,
        next_eps: float,
        into: torch.Tensor | None,
        passes_input: bool,
        rstd: torch.Tensor | None,
        sum_unread: bool,
    ):
        hidden = weight.numel()
        if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype):
            raise ValueError(
                f"sandwich_residual adds a {residual.dtype} {tuple(residual.shape)} residual to a {x.dtype} "
                f"{tuple(x.shape)} input; the kernel takes one shape and dtype for both."
            )
        rows = _rows(x, hidden)
        if rstd is None:
            rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        elif (
            rstd.shape != (rows.shape[0],)
            or rstd.dtype != torch.float32
            or rstd.device != x.device
            or not rstd.is_contiguous()
        ):
            raise ValueError(
                f"sandwich_residual takes the norm's reciprocal standard deviations as {rows.shape[0]} contiguous "
                f"float32 values on {x.device}, not a {rstd.dtype} {tuple(rstd.shape)} tensor on {rstd.device}."
            )
        has_residual, has_next = residual is not None, next_weight is not None
        # The output returned last, the next norm's or with none the sum's, goes into ``into`` where given.
        if into is not None:
            _check_into(into, x)
        returned = into.view(-1, hidden) if into is not None else torch.empty_like(rows)
        out, next_out = (torch.empty_like(rows), returned) if has_next else (returned, returned)
        next_rstd = torch.empty_like(rstd) if has_next else rstd
        if not sum_unread:
            launch(
                _sandwich_fwd_kernel,
                (rows.shape[0],),
                rows,
                _rows(residual, hidden) if has_residual else rows,
                weight,
                next_weight if has_next else weight,
                out,
                next_out,
                rstd,
                next_rstd,
                hidden,
                returned.stride(0),
                eps,
                next_eps,
                HAS_RESIDUAL=has_residual,
                HAS_NEXT=has_next,
                **_launch(hidden),
            )
        ctx.has_residual, ctx.has_next, ctx.passes_input = has_residual, has_next, passes_input
        ctx.save_for_backward(rows, out if has_next else None, rstd, next_rstd)
        # Frozen: held as they are, past the saved-tensor hooks.
        ctx.weights = (weight, next_weight)
        shape = x.shape
        if has_next:
            return out.view(shape), next_out.view(shape)
        if passes_input:
            # Autograd hands on an input returned as is as a view of it, whose gradient comes back to this backward.
            return out.view(shape), x
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor, grad_second: torch.Tensor | None = None):
        rows, out, rstd, next_rstd = ctx.saved_tensors
        weight, next_weight = ctx.weights
        hidden = weight.numel()
        has_next = ctx.has_next
        grad_next = grad_second if has_next else None
        grad_input = _rows(grad_second, hidden) if ctx.passes_input else None
        # The output returned last arrives as its consumer laid it out; the sum beside a next norm, contiguous.
        grad_rows = _rows(grad_out, hidden) if has_next else _strided_rows(grad_out, hidden)
        grad_next_rows = _strided_rows(grad_next, hidden) if has_next else grad_rows
        # Into the buffer writing_input_grad_into gave for the gradient of the input this norm passes on.
        taken = _take_input_grad_into(rows) if ctx.passes_input else None
        dx = taken if taken is not None else torch.empty_like(rows)
        # The sum's gradient: the output's own, or with a next norm both of its consumers' summed.
        dsum = torch.empty_like(rows) if has_next else grad_rows
        launch(
            _sandwich_bwd_kernel,
            (rows.shape[0],),
            rows,
            out if has_next else rows,
            weight,
            next_weight if has_next else weight,
            rstd,
            next_rstd,
            grad_rows,
            grad_next_rows,
            grad_input if grad_input is not None else rows,
            dx,
            dsum,
            hidden,
            grad_next_rows.stride(0),
            HAS_NEXT=has_next,
            ADDS_INPUT_GRAD=grad_input is not None,
            **_launch(hidden),
        )
        shape = grad_out.shape
        unused = (None,) * 8
        return dx.view(shape), dsum.view(shape) if ctx.has_residual else None, *unused


def _check_into(into: torch.Tensor, x: torch.Tensor) -> None:
    """Raise unless ``into`` can take the output a call on ``x`` returns last: ``x``'s shape, dtype and device, rows
    row-major and 16-byte aligned, which a ``[rows, hidden]`` view reads."""
    if into.shape != x.shape or into.dtype != x.dtype or into.device != x.device:
        raise ValueError(
            f"sandwich_norm was given a {into.dtype} {tuple(into.shape)} buffer on {into.device} for its output on a "
            f"{x.dtype} {tuple(x.shape)} input on {x.device}."
        )
    rows = _strided_rows(into, x.shape[-1])
    if rows.data_ptr() != into.data_ptr() or rows.stride(0) < x.shape[-1]:
        raise ValueError(
            f"sandwich_norm writes its output into row-major rows 16-byte aligned, which a buffer of strides "
            f"{into.stride()} at {into.data_ptr() % 16} bytes past alignment does not lay out."
        )


def sandwich_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, into: torch.Tensor | None = None, *, passes_input: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` over the last dimension: written into ``into`` where given, a view
    of ``x``'s shape whose rows may sit apart in a wider buffer, which the backward then takes the gradient of as laid
    out. With ``passes_input``, the pair ``(normed, x)``, ``x`` as a view of it: a later use of that view sends its
    gradient to the norm's backward, which sums it into the input's gradient in its kernel, where autograd would add
    the two in a kernel of its own."""
    return _SandwichNorm.apply(x, None, weight, eps, None, 0.0, into, passes_input, None, False)


def sandwich_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    next_weight: torch.Tensor | None = None,
    next_eps: float = 0.0,
    next_into: torch.Tensor | None = None,
    *,
    rstd: torch.Tensor | None = None,
    sum_unread: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``residual + norm(x)``, and with ``next_weight`` also ``next_norm`` of that sum, as the pair ``(sum, normed)``:
    written into ``next_into`` where given, a view of ``x``'s shape whose rows may sit apart in a wider buffer, which the
    backward then takes the gradient of as laid out. The norm's reciprocal standard deviations, one float32 a row, go
    into ``rstd`` where given. With ``sum_unread`` they are the ones a call on the same ``x`` wrote there, as a
    recompute takes them from its forward, and no kernel runs: the backward reads them and ``x``, and the sum comes
    back unwritten, for a caller that reads only its gradient."""
    if next_into is not None and next_weight is None:
        raise ValueError(
            "sandwich_residual writes into a given buffer only the next norm's output, given next_weight."
        )
    if sum_unread and (rstd is None or next_weight is not None):
        raise ValueError(
            "sandwich_residual leaves the sum unwritten only given the norm's reciprocal standard deviations and no "
            "next norm, whose backward reads the sum."
        )
    return _SandwichNorm.apply(x, residual, weight, eps, next_weight, next_eps, next_into, False, rstd, sum_unread)


def warm_sandwich_norm_kernels(
    device: torch.device, dtype: torch.dtype, hidden: int, strides: Iterable[int] = ()
) -> None:
    """Compile every forward and backward variant for rows of ``hidden`` features in ``dtype``, and those whose output
    goes into a wider buffer, its rows each of ``strides`` apart. Rank-local."""
    options = {"device": device, "dtype": dtype}
    x = torch.zeros(16, hidden, requires_grad=True, **options)
    residual = torch.zeros(16, hidden, requires_grad=True, **options)
    weight = torch.zeros(hidden, **options)
    outputs = (
        sandwich_norm(x, weight, 1e-6),
        *sandwich_norm(x, weight, 1e-6, passes_input=True),
        sandwich_residual(x, residual, weight, 1e-6),
        *sandwich_residual(x, residual, weight, 1e-6, weight, 1e-6),
    )
    torch.autograd.backward(outputs, [torch.ones_like(o) for o in outputs])
    for stride in strides:
        wider = [torch.zeros(16, stride, **options)[:, :hidden] for _ in range(6)]
        outputs = (
            sandwich_norm(x, weight, 1e-6, wider[0]),
            *sandwich_norm(x, weight, 1e-6, wider[1], passes_input=True),
            *sandwich_residual(x, residual, weight, 1e-6, weight, 1e-6, wider[2]),
        )
        torch.autograd.backward(
            outputs, [wider[3], wider[4], torch.ones_like(x), torch.zeros_like(outputs[3]), wider[5]]
        )
