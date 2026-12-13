"""A Triton cross-entropy summed over a plane of logits in their own dtype, the value ``F.cross_entropy`` takes on their
fp32 upcast with ``reduction="sum"``, alone or fused with a causal-LM head's projection, logit scale and tanh softcap.
Each row's log-softmax is torch's, ``(x - max) - log(sum(exp(x - max)))`` in fp32, and the gradient rounds where the
eager backward rounds. No fp32 plane is held, and the fused head holds one chunk of rows of a plane of its dtype at a
time, making the hidden states' gradient in its forward."""

from __future__ import annotations

import itertools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_wait

from halo.kernels.projection_gemm import projection_product
from halo.kernels.triton_launch import launch, waits_on_grid

# Columns a program streams per iteration (forward) or writes (backward).
_FORWARD_BLOCK = 4096
_BACKWARD_BLOCK = 4096
# The most rows the fused head projects at a time, so the most rows of the logits plane it holds.
_HEAD_CHUNK_ROWS = 1536
# The head splits its rows into chunks of whole multiples of this many, and resolve_head_rows pads the scored rows to
# one, so a chunk takes one of the few row counts warm_softcapped_head_kernels loads the products' kernels for.
_HEAD_ROW_QUANTUM = 256
# The fewest rows resolve_head_rows asks for, and the fewest a chunk of a multiple of the quantum takes, since the
# chunks split at most _HEAD_CHUNK_ROWS rows as evenly as whole quanta allow: at some counts under 640 rows at the
# release's shapes, cuBLAS splits the vocabulary of the hidden states' gradient GEMM, which sums it in another order than
# the whole plane's GEMM does.
_HEAD_MIN_CHUNK_ROWS = 768
# The targets _head_targets_kernel's one program takes per iteration.
_TARGETS_BLOCK = 4096
# The smallest normal fp32: libdevice's tanh flushes an input below it to zero, where torch's returns the input.
_SMALLEST_NORMAL = tl.constexpr(1.1754943508222875e-38)


@triton.jit
def _softcap_tanh(raw, logit_scale, inv_softcap, dtype: tl.constexpr):
    """``tanh(raw * logit_scale / softcap)`` of the head's outputs ``raw`` (fp32 of ``dtype``), in ``dtype``, each op
    rounded where torch's eager ops round; torch divides by a scalar through its reciprocal."""
    scaled = (raw * logit_scale).to(dtype).to(tl.float32)
    scaled = (scaled * inv_softcap).to(dtype).to(tl.float32)
    return tl.where(tl.abs(scaled) < _SMALLEST_NORMAL, scaled, libdevice.tanh(scaled)).to(dtype)


@triton.jit
def _capped(tanh, softcap, dtype: tl.constexpr):
    """The capped logits ``tanh * softcap`` in ``dtype``, as fp32, rounded before any use: in fp32 the compiler would
    fuse the product into an fma with the subtraction of the row's max, which the eager logits are rounded for."""
    return libdevice.mul_rn(tanh, softcap).to(dtype).to(tl.float32)


@triton.jit
def _softcap_backward(grad, tanh, logit_scale, inv_softcap, softcap, dtype: tl.constexpr):
    """The gradient of the head's outputs from ``grad``, the capped logits' (fp32 of ``dtype``), and the forward's
    ``tanh``: torch's eager backward of each op, rounded where it rounds."""
    grad = (grad * softcap).to(dtype).to(tl.float32)
    if dtype == tl.float32:
        # tanh_backward's g * (1 - t * t) in fp32, which nvcc contracts to one fma.
        grad = grad * tl.fma(-tanh, tanh, 1.0)
    else:
        # In a narrower dtype each op of g * (1 - t * t) rounds; the explicitly rounded ops keep the compiler from
        # fusing 1 - t * t into one fma across the rounding between them.
        square = libdevice.mul_rn(tanh, tanh).to(dtype).to(tl.float32)
        grad = libdevice.mul_rn(grad, libdevice.sub_rn(1.0, square).to(dtype).to(tl.float32))
    grad = (grad.to(dtype).to(tl.float32) * inv_softcap).to(dtype).to(tl.float32)
    return grad * logit_scale


# The targets arrive as a view of a padded label tensor, 8 bytes into its storage, where the warm-up's are fresh: a
# specialization on their alignment would compile a second kernel at the first step.
@waits_on_grid
@triton.jit(do_not_specialize_on_alignment=["targets_ptr"])
def _cross_entropy_fwd_kernel(
    logits_ptr,
    targets_ptr,
    max_ptr,
    logsum_ptr,
    loss_ptr,
    hits_ptr,
    row_stride,
    vocab,
    logit_scale,
    inv_softcap,
    softcap,
    IGNORE_INDEX: tl.constexpr,
    SOFTCAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(targets_ptr + row)
    if target == IGNORE_INDEX:
        tl.store(loss_ptr + row, 0.0)
        if SOFTCAP:
            tl.store(hits_ptr + row, 0)
        return
    dtype = logits_ptr.dtype.element_ty
    base = logits_ptr + row * row_stride
    cols = tl.arange(0, BLOCK)
    top = tl.full([BLOCK], float("-inf"), tl.float32)
    # The first column holding each lane's largest logit, for the row's argmax.
    first = tl.zeros([BLOCK], tl.int32)
    for start in range(0, vocab, BLOCK):
        mask = start + cols < vocab
        if SOFTCAP:
            raw = tl.load(base + start + cols, mask=mask, other=0.0).to(tl.float32)
            tanh = _softcap_tanh(raw, logit_scale, inv_softcap, dtype)
            tl.store(base + start + cols, tanh, mask=mask)
            x = tl.where(mask, _capped(tanh.to(tl.float32), softcap, dtype), float("-inf"))
            first = tl.where(x > top, start + cols, first)
        else:
            x = tl.load(base + start + cols, mask=mask, other=float("-inf")).to(tl.float32)
        top = tl.maximum(top, x)
    row_max = tl.max(top, axis=0)
    if SOFTCAP:
        # The reads below take tanh values other threads of the program wrote.
        tl.debug_barrier()
    total = tl.zeros([BLOCK], tl.float32)
    for start in range(0, vocab, BLOCK):
        mask = start + cols < vocab
        if SOFTCAP:
            tanh = tl.load(base + start + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.where(mask, _capped(tanh, softcap, dtype), float("-inf"))
        else:
            x = tl.load(base + start + cols, mask=mask, other=float("-inf")).to(tl.float32)
        total += libdevice.exp(x - row_max)
    logsum = libdevice.log(tl.sum(total, axis=0))
    # A target off the vocabulary, which F.cross_entropy asserts on, makes the row's loss NaN.
    in_vocab = (target >= 0) & (target < vocab)
    picked = tl.load(base + target, mask=in_vocab, other=float("nan")).to(tl.float32)
    if SOFTCAP:
        picked = _capped(picked, softcap, dtype)
        # torch.argmax's: the first column of the largest logit.
        argmax = tl.min(tl.where(top == row_max, first, vocab), axis=0)
        tl.store(hits_ptr + row, (argmax == target).to(tl.int32))
    tl.store(max_ptr + row, row_max)
    tl.store(logsum_ptr + row, logsum)
    tl.store(loss_ptr + row, -((picked - row_max) - logsum))


@waits_on_grid
@triton.jit(do_not_specialize_on_alignment=["targets_ptr", "grad_total_ptr"])
def _cross_entropy_bwd_kernel(
    logits_ptr,
    targets_ptr,
    max_ptr,
    logsum_ptr,
    grad_total_ptr,
    grad_ptr,
    row_stride,
    vocab,
    logit_scale,
    inv_softcap,
    softcap,
    IGNORE_INDEX: tl.constexpr,
    SOFTCAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_vocab = cols < vocab
    out = grad_ptr + row * vocab + cols
    target = tl.load(targets_ptr + row)
    if target == IGNORE_INDEX:
        tl.store(out, tl.zeros([BLOCK], tl.float32).to(grad_ptr.dtype.element_ty), mask=in_vocab)
        return
    dtype = grad_ptr.dtype.element_ty
    x = tl.load(logits_ptr + row * row_stride + cols, mask=in_vocab, other=0.0).to(tl.float32)
    tanh = x
    if SOFTCAP:
        x = _capped(tanh, softcap, dtype)
    scale = tl.load(grad_total_ptr).to(tl.float32)
    softmax = libdevice.exp((x - tl.load(max_ptr + row)) - tl.load(logsum_ptr + row))
    # torch's log-softmax backward: grad_out - exp(out) * sum(grad_out), one fused multiply-add at the target.
    grad = tl.where(cols == target, tl.fma(softmax, scale, -scale), softmax * scale)
    # NaN where the forward's loss is, so the step's gradient norm is not finite either.
    grad = tl.where((target >= 0) & (target < vocab), grad, float("nan"))
    if SOFTCAP:
        grad = _softcap_backward(grad.to(dtype).to(tl.float32), tanh, logit_scale, inv_softcap, softcap, dtype)
    tl.store(out, grad.to(dtype), mask=in_vocab)


# One program for the whole batch, so its counts need no second kernel; the labels may sit at any alignment, and the
# token counts vary from call to call.
@triton.jit(do_not_specialize=["tokens", "length"], do_not_specialize_on_alignment=["labels_ptr", "mask_ptr"])
def _head_targets_kernel(
    labels_ptr,
    mask_ptr,
    targets_ptr,
    order_ptr,
    counts_ptr,
    tokens,
    length,
    IGNORE_INDEX: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The next-token targets of ``tokens`` labels in rows of ``length``, each row's last one ``IGNORE_INDEX``; the
    order of the targets' rows with the scored ones first, each group in order; and in ``counts_ptr`` the count of
    scored targets and, with ``HAS_MASK``, of zeros in the attention mask, laid out as the labels."""
    cols = tl.arange(0, BLOCK)
    scored = 0
    zeros = 0
    for start in range(0, tokens, BLOCK):
        index = start + cols
        inside = index < tokens
        target = tl.load(labels_ptr + index + 1, mask=inside & (index % length != length - 1), other=IGNORE_INDEX)
        tl.store(targets_ptr + index, target, mask=inside)
        scored += tl.sum((inside & (target != IGNORE_INDEX)).to(tl.int32), axis=0)
        if HAS_MASK:
            kept = tl.load(mask_ptr + index, mask=inside, other=1)
            zeros += tl.sum((inside & (kept == 0)).to(tl.int32), axis=0)
    before = 0
    for start in range(0, tokens, BLOCK):
        index = start + cols
        inside = index < tokens
        target = tl.load(labels_ptr + index + 1, mask=inside & (index % length != length - 1), other=IGNORE_INDEX)
        taken = (inside & (target != IGNORE_INDEX)).to(tl.int32)
        # The scored rows ahead of each row: a scored row goes there, an unscored one after every scored row and the
        # unscored rows ahead of it.
        ahead = before + tl.cumsum(taken, axis=0) - taken
        tl.store(order_ptr + tl.where(taken != 0, ahead, scored + index - ahead), index.to(tl.int64), mask=inside)
        before += tl.sum(taken, axis=0)
    tl.store(counts_ptr, scored)
    tl.store(counts_ptr + 1, zeros)


class _CrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int):
        rows, vocab = logits.shape
        row_max = torch.empty(rows, device=logits.device, dtype=torch.float32)
        logsum = torch.empty_like(row_max)
        losses = torch.empty_like(row_max)
        launch(
            _cross_entropy_fwd_kernel,
            (rows,),
            logits,
            targets,
            row_max,
            logsum,
            losses,
            losses,
            logits.stride(0),
            vocab,
            1.0,
            1.0,
            1.0,
            IGNORE_INDEX=ignore_index,
            SOFTCAP=False,
            BLOCK=_FORWARD_BLOCK,
            num_warps=8,
        )
        ctx.save_for_backward(logits, targets, row_max, logsum)
        ctx.ignore_index = ignore_index
        return losses.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_total):
        logits, targets, row_max, logsum = ctx.saved_tensors
        rows, vocab = logits.shape
        grad = torch.empty(rows, vocab, device=logits.device, dtype=logits.dtype)
        launch(
            _cross_entropy_bwd_kernel,
            (rows, triton.cdiv(vocab, _BACKWARD_BLOCK)),
            logits,
            targets,
            row_max,
            logsum,
            grad_total.contiguous(),
            grad,
            logits.stride(0),
            vocab,
            1.0,
            1.0,
            1.0,
            IGNORE_INDEX=ctx.ignore_index,
            SOFTCAP=False,
            BLOCK=_BACKWARD_BLOCK,
            num_warps=8,
        )
        return grad, None, None


def _head_chunks(rows: int) -> list[tuple[int, int]]:
    """``(start, stop)`` spans over ``rows``: the fewest of at most ``_HEAD_CHUNK_ROWS`` rows, as even as whole
    ``_HEAD_ROW_QUANTUM``s allow, with any rows past the last whole quantum in the last span."""
    count = max(1, triton.cdiv(rows, _HEAD_CHUNK_ROWS))
    quanta = rows // _HEAD_ROW_QUANTUM
    sizes = [(quanta // count + (index < quanta % count)) * _HEAD_ROW_QUANTUM for index in range(count)]
    sizes[-1] += rows - sum(sizes)
    stops = list(itertools.accumulate(sizes))
    return list(zip([0, *stops[:-1]], stops, strict=True))


class _SoftcappedHeadCrossEntropySum(torch.autograd.Function):
    """The head's projection, logit scale, softcap and cross-entropy of ``rows`` of the hidden states, every row without
    them, a chunk of rows at a time. The forward also makes the hidden states' gradient, for ``grad_scale``, the
    gradient the caller's loss sends the sum, so it holds one chunk's plane and keeps none for the backward."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, rows, grad_scale, ignore_index: int, logit_scale: float, softcap: float):
        count = targets.numel()
        flat = hidden.reshape(count, hidden.shape[-1])
        chunks = _head_chunks(count if rows is None else rows.numel())
        chunk, vocab = max(stop - start for start, stop in chunks), weight.shape[0]
        plane = torch.empty(chunk, vocab, device=flat.device, dtype=flat.dtype)
        row_max = torch.empty(chunk, device=flat.device, dtype=torch.float32)
        logsum, chunk_losses = torch.empty_like(row_max), torch.empty_like(row_max)
        chunk_hits = torch.empty(chunk, device=flat.device, dtype=torch.int32)
        losses = torch.zeros(count, device=flat.device, dtype=torch.float32)
        hits = torch.zeros(count, device=flat.device, dtype=torch.int32)
        grad = torch.empty_like(flat) if rows is None else torch.zeros_like(flat)
        for start, stop in chunks:
            index = slice(start, stop) if rows is None else rows[start:stop]
            chunk_targets = targets[index]
            # F.linear's own mm on a contiguous input, or the tile projection_gemm's table names for the chunk's rows,
            # which gives its bits: the same logits.
            raw = projection_product(flat[index], weight.t(), plane[: stop - start], beta=0.0)
            outputs = (row_max, logsum, chunk_losses, chunk_hits, raw.stride(0), vocab, logit_scale, 1.0 / softcap)
            launch(
                _cross_entropy_fwd_kernel,
                (stop - start,),
                raw,
                chunk_targets,
                *outputs,
                softcap,
                IGNORE_INDEX=ignore_index,
                SOFTCAP=True,
                BLOCK=_FORWARD_BLOCK,
                num_warps=8,
            )
            # The gradient of the head's outputs over their plane, then the GEMM of the hidden states' gradient.
            launch(
                _cross_entropy_bwd_kernel,
                (stop - start, triton.cdiv(vocab, _BACKWARD_BLOCK)),
                raw,
                chunk_targets,
                row_max,
                logsum,
                grad_scale,
                raw,
                raw.stride(0),
                vocab,
                logit_scale,
                1.0 / softcap,
                softcap,
                IGNORE_INDEX=ignore_index,
                SOFTCAP=True,
                BLOCK=_BACKWARD_BLOCK,
                num_warps=8,
            )
            losses[index] = chunk_losses[: stop - start]
            hits[index] = chunk_hits[: stop - start]
            # On projection_gemm's table, which names the kernel by the chunk's rows: cuBLAS's mm or a QuACK tile.
            if rows is None:
                projection_product(raw, weight, grad[index], beta=0.0)
            else:
                grad.index_copy_(0, index, projection_product(raw, weight))
        # Summed over every row in order, as the projection of every row sums.
        total = losses.sum()
        complete = None
        if rows is not None:
            # A scored row the index left out would drop its term unseen: the sum and the gradient turn NaN instead.
            complete = (targets != ignore_index).sum() == (targets[rows] != ignore_index).sum()
            total = torch.where(complete, total, float("nan"))
        ctx.save_for_backward(grad, grad_scale, complete)
        ctx.hidden_shape = hidden.shape
        ctx.mark_non_differentiable(hits)
        return total, hits

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_total, _grad_hits):
        grad, grad_scale, complete = ctx.saved_tensors
        # The forward's gradient as it is where the sum receives the gradient it was made for: x * 1.0 is x. A divisor
        # of 0 makes both infinite over a gradient of ignored rows only, which the eager head's backward leaves 0.
        ratio = torch.where(grad_scale.isfinite(), grad_total / grad_scale, 0.0)
        if complete is not None:
            ratio = torch.where(complete, ratio, float("nan"))
        return (grad * ratio).view(ctx.hidden_shape), None, None, None, None, None, None, None


def fused_cross_entropy_sum(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """The fp32 sum of every row's cross-entropy against its target, a row whose target is ``ignore_index`` adding 0
    and one whose target is off the vocabulary adding NaN. ``logits`` is ``[rows, vocab]`` on CUDA with unit column
    stride and at least one row; ``targets`` is int64. The gradient ``(softmax - onehot) * g`` rounds once to the
    logits' dtype."""
    if logits.dim() != 2 or logits.stride(1) != 1 or targets.shape != logits.shape[:1] or targets.dtype != torch.long:
        raise ValueError(
            f"fused_cross_entropy_sum takes [rows, vocab] logits with unit column stride and one int64 target a row, "
            f"got logits {tuple(logits.shape)} with strides {logits.stride()} and targets {tuple(targets.shape)} "
            f"{targets.dtype}"
        )
    return _CrossEntropySum.apply(logits, targets.contiguous(), ignore_index)


def _head_row_count(scored: int, tokens: int) -> int:
    """How many of ``tokens`` rows the head projects for ``scored`` of them: up to a multiple of
    ``_HEAD_ROW_QUANTUM`` and at least ``_HEAD_MIN_CHUNK_ROWS``."""
    return min(max(triton.cdiv(scored, _HEAD_ROW_QUANTUM) * _HEAD_ROW_QUANTUM, _HEAD_MIN_CHUNK_ROWS), tokens)


def resolve_head_rows(targets: torch.Tensor, ignore_index: int) -> torch.Tensor | None:
    """The rows of flat ``targets`` for :func:`softcapped_head_cross_entropy_sum` to project, as an int64 index: those
    scored, in order, then the first unscored ones up to a multiple of ``_HEAD_ROW_QUANTUM`` rows and at least
    ``_HEAD_MIN_CHUNK_ROWS``; ``None`` where that takes every row. Reads the count of scored rows on the host."""
    unscored = targets == ignore_index
    rows = _head_row_count(targets.numel() - int(unscored.sum()), targets.numel())
    if rows == targets.numel():
        return None
    # A stable sort keeps the scored rows, and the unscored ones after them, in order.
    return torch.sort(unscored.to(torch.uint8), stable=True).indices[:rows]


def takes_shifted_head_rows(labels: torch.Tensor | None, shift_labels: torch.Tensor | None, device) -> bool:
    """Whether :func:`resolve_shifted_head_rows` takes ``labels``: no ``shift_labels`` stand in for their shift, and
    they are a contiguous non-empty ``[rows, length]`` int64 tensor on ``device``."""
    return (
        shift_labels is None
        and type(labels) is torch.Tensor
        and labels.dim() == 2
        and labels.numel() > 0
        and labels.dtype == torch.long
        and labels.device == device
        and labels.is_contiguous()
    )


def resolve_shifted_head_rows(
    labels: torch.Tensor, ignore_index: int, attention_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None, bool | None]:
    """``ForCausalLMLoss``'s flat next-token targets of ``labels`` (see :func:`takes_shifted_head_rows`), each row's
    last one ``ignore_index``; :func:`resolve_head_rows`'s index over them; and whether ``attention_mask``, a
    contiguous int64 tensor of the labels' shape, holds a zero, ``None`` without one. One kernel, then one host read of
    the count of scored targets and of the mask's zeros together."""
    if attention_mask is not None and not (
        type(attention_mask) is torch.Tensor
        and attention_mask.shape == labels.shape
        and attention_mask.dtype == torch.long
        and attention_mask.device == labels.device
        and attention_mask.is_contiguous()
    ):
        raise ValueError(
            f"resolve_shifted_head_rows takes an attention mask as a contiguous int64 tensor of the labels' shape "
            f"{tuple(labels.shape)} on {labels.device}, got {type(attention_mask).__name__} "
            f"{getattr(attention_mask, 'shape', None)} {getattr(attention_mask, 'dtype', None)}"
        )
    tokens = labels.numel()
    targets = torch.empty(tokens, device=labels.device, dtype=torch.long)
    order = torch.empty_like(targets)
    counts = torch.empty(2, device=labels.device, dtype=torch.long)
    launch(
        _head_targets_kernel,
        (1,),
        labels,
        labels if attention_mask is None else attention_mask,
        targets,
        order,
        counts,
        tokens,
        labels.shape[-1],
        IGNORE_INDEX=ignore_index,
        HAS_MASK=attention_mask is not None,
        BLOCK=_TARGETS_BLOCK,
        num_warps=8,
    )
    scored, zeros = counts.tolist()
    rows = _head_row_count(scored, tokens)
    return targets, None if rows == tokens else order[:rows], None if attention_mask is None else zeros > 0


def softcapped_head_cross_entropy_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    logit_scale: float,
    softcap: float,
    grad_scale: torch.Tensor,
    rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`fused_cross_entropy_sum` of ``softcap * tanh(F.linear(hidden, weight) * logit_scale / softcap)``, each
    elementwise op and its gradient rounded where torch's eager ops round, and, a row, whether the logits' argmax is its
    target (``int32``, 0 for an ignored row). The forward makes ``hidden``'s gradient for ``grad_scale``, a 0-dim fp32
    tensor holding the gradient the caller's loss sends the sum, and the backward scales it by the gradient that arrives
    over ``grad_scale``. Where the two agree, the sum and the gradient are those of the eager head ahead of
    :func:`fused_cross_entropy_sum`, bit for bit, the products running on the same kernels; an infinite ``grad_scale``,
    which a divisor of 0 makes, gives a gradient of 0, as the eager head's does. ``rows``, an int64 index such as
    :func:`resolve_head_rows` returns, limits the projection to those rows; a scored row left out of it makes the sum and
    the gradient NaN. ``weight`` is a frozen ``[vocab, hidden]`` tensor in ``hidden``'s dtype on its CUDA device, and
    ``targets`` one int64 a row of ``hidden``."""
    if (
        weight.dim() != 2
        or hidden.shape[-1] != weight.shape[1]
        or weight.dtype != hidden.dtype
        or weight.requires_grad
        or targets.numel() * hidden.shape[-1] != hidden.numel()
        or targets.dtype != torch.long
        or not softcap > 0
        or grad_scale.shape != ()
        or grad_scale.dtype != torch.float32
        or grad_scale.device != hidden.device
        or (rows is not None and (rows.dim() != 1 or rows.dtype != torch.long or rows.device != hidden.device))
    ):
        raise ValueError(
            f"softcapped_head_cross_entropy_sum takes hidden states [..., hidden], a frozen [vocab, hidden] weight in "
            f"their dtype, one int64 target a row, a positive softcap, a 0-dim fp32 grad_scale on their device and "
            f"rows as None or a 1-D int64 index there, got hidden {tuple(hidden.shape)} {hidden.dtype}, weight "
            f"{tuple(weight.shape)} {weight.dtype} (requires_grad={weight.requires_grad}), targets "
            f"{tuple(targets.shape)} {targets.dtype}, softcap {softcap}, grad_scale {tuple(grad_scale.shape)} "
            f"{grad_scale.dtype} on {grad_scale.device} and rows "
            f"{None if rows is None else (tuple(rows.shape), rows.dtype, rows.device)}"
        )
    return _SoftcappedHeadCrossEntropySum.apply(
        hidden, weight, targets.reshape(-1).contiguous(), rows, grad_scale, ignore_index, logit_scale, softcap
    )


def warm_fused_cross_entropy_kernels(device: torch.device, dtype: torch.dtype, vocab: int, ignore_index: int) -> None:
    """Compile the forward and backward for ``vocab``-wide rows in ``dtype``, alone and in a softcapped head, and the
    kernel of :func:`resolve_shifted_head_rows` with and without a mask. Rank-local."""
    labels = torch.zeros(1, 2, device=device, dtype=torch.long)
    for mask in (None, torch.ones_like(labels)):
        resolve_shifted_head_rows(labels, ignore_index, mask)
    logits = torch.zeros(2, vocab, device=device, dtype=dtype, requires_grad=True)
    targets = torch.tensor([0, ignore_index], device=device)
    fused_cross_entropy_sum(logits, targets, ignore_index).backward()
    hidden = torch.zeros(2, 16, device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros(vocab, 16, device=device, dtype=dtype)
    one = torch.ones((), device=device, dtype=torch.float32)
    total, _ = softcapped_head_cross_entropy_sum(hidden, weight, targets, ignore_index, 1.0, 1.0, one)
    total.backward()


@torch.no_grad()
def warm_softcapped_head_kernels(weight: torch.Tensor) -> None:
    """Load the kernels of the fused head's two products over ``weight`` ``[vocab, hidden]`` at each row count a chunk
    takes over a multiple of ``_HEAD_ROW_QUANTUM`` rows, since cuBLAS and projection_gemm's table pick a kernel by the
    row count, and of :func:`resolve_head_rows`'s sort over a short and a long batch. Without autograd: a weight still
    requires grad at load, before training freezes it, and a product into ``out`` refuses one that does. Rank-local."""
    vocab, width = weight.shape
    counts = range(_HEAD_MIN_CHUNK_ROWS, _HEAD_CHUNK_ROWS + 1, _HEAD_ROW_QUANTUM)
    plane = torch.zeros(counts[-1], vocab, device=weight.device, dtype=weight.dtype)
    hidden = torch.zeros(counts[-1], width, device=weight.device, dtype=weight.dtype)
    for rows in counts:
        projection_product(hidden[:rows], weight.t(), plane[:rows], beta=0.0)
        projection_product(plane[:rows], weight)
    # Every target ignored, so the index takes a sort: torch sorts a short row and a long one on different kernels.
    for rows in (1024, 1 << 16):
        resolve_head_rows(torch.full((rows,), -1, device=weight.device, dtype=torch.long), -1)
