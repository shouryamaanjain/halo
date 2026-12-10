"""A Triton cross-entropy summed over a plane of logits in their own dtype, the value ``F.cross_entropy`` takes on their
fp32 upcast with ``reduction="sum"``, alone or fused with a causal-LM head's projection, logit scale and tanh softcap.
Each row's log-softmax is torch's, ``(x - max) - log(sum(exp(x - max)))`` in fp32, and the gradient rounds where the
eager backward rounds. No fp32 plane is held, and the fused head holds one plane of its dtype, the softcap's tanh,
which its backward overwrites with the head output's gradient."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.triton_launch import launch

# Columns a program streams per iteration (forward) or writes (backward).
_FORWARD_BLOCK = 4096
_BACKWARD_BLOCK = 4096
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


class _SoftcappedHeadCrossEntropySum(torch.autograd.Function):
    """The head's projection, logit scale, softcap and cross-entropy. The projection's output plane is the only one
    held: the forward writes the softcap's tanh over it and the backward the projection output's gradient."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index: int, logit_scale: float, softcap: float):
        rows = targets.numel()
        # F.linear's own product on a contiguous input: the same mm, so the same logits.
        raw = torch.mm(hidden.reshape(rows, hidden.shape[-1]), weight.t())
        row_max = torch.empty(rows, device=raw.device, dtype=torch.float32)
        logsum = torch.empty_like(row_max)
        losses = torch.empty_like(row_max)
        hits = torch.empty(rows, device=raw.device, dtype=torch.int32)
        launch(
            _cross_entropy_fwd_kernel,
            (rows,),
            raw,
            targets,
            row_max,
            logsum,
            losses,
            hits,
            raw.stride(0),
            raw.shape[1],
            logit_scale,
            1.0 / softcap,
            softcap,
            IGNORE_INDEX=ignore_index,
            SOFTCAP=True,
            BLOCK=_FORWARD_BLOCK,
            num_warps=8,
        )
        ctx.save_for_backward(raw, targets, row_max, logsum)
        ctx.weight, ctx.hidden_shape = weight, hidden.shape
        ctx.scalars = (ignore_index, logit_scale, softcap)
        ctx.overwritten = False
        ctx.mark_non_differentiable(hits)
        return losses.sum(), hits

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_total, _grad_hits):
        if ctx.overwritten:
            raise RuntimeError(
                "A second backward reached the fused softcapped head, whose first backward wrote its gradient over the "
                "plane it saved. HALO_MUSE_GLIMMER_FUSED_HEAD=0 runs the head eagerly for a graph backpropagated twice."
            )
        raw, targets, row_max, logsum = ctx.saved_tensors
        ctx.overwritten = True
        rows, vocab = raw.shape
        ignore_index, logit_scale, softcap = ctx.scalars
        launch(
            _cross_entropy_bwd_kernel,
            (rows, triton.cdiv(vocab, _BACKWARD_BLOCK)),
            raw,
            targets,
            row_max,
            logsum,
            grad_total.contiguous(),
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
        # F.linear's backward of its input: the same mm.
        return torch.mm(raw, ctx.weight).view(ctx.hidden_shape), None, None, None, None, None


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


def softcapped_head_cross_entropy_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    logit_scale: float,
    softcap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`fused_cross_entropy_sum` of ``softcap * tanh(F.linear(hidden, weight) * logit_scale / softcap)``, each
    elementwise op and its gradient rounded where torch's eager ops round, so the sum and ``hidden``'s gradient are
    those of the eager head ahead of :func:`fused_cross_entropy_sum`, bit for bit; and, a row, whether the logits'
    argmax is its target (``int32``, 0 for an ignored row). ``weight`` is a frozen ``[vocab, hidden]`` tensor in
    ``hidden``'s dtype on its CUDA device, ``targets`` one int64 a row of ``hidden``, and the graph is backpropagated
    once."""
    if (
        weight.dim() != 2
        or hidden.shape[-1] != weight.shape[1]
        or weight.dtype != hidden.dtype
        or weight.requires_grad
        or targets.numel() * hidden.shape[-1] != hidden.numel()
        or targets.dtype != torch.long
        or not softcap > 0
    ):
        raise ValueError(
            f"softcapped_head_cross_entropy_sum takes hidden states [..., hidden], a frozen [vocab, hidden] weight in "
            f"their dtype, one int64 target a row and a positive softcap, got hidden {tuple(hidden.shape)} "
            f"{hidden.dtype}, weight {tuple(weight.shape)} {weight.dtype} (requires_grad={weight.requires_grad}), "
            f"targets {tuple(targets.shape)} {targets.dtype} and softcap {softcap}"
        )
    return _SoftcappedHeadCrossEntropySum.apply(
        hidden, weight, targets.reshape(-1).contiguous(), ignore_index, logit_scale, softcap
    )


def warm_fused_cross_entropy_kernels(device: torch.device, dtype: torch.dtype, vocab: int, ignore_index: int) -> None:
    """Compile the forward and backward for ``vocab``-wide rows in ``dtype``, alone and in a softcapped head.
    Rank-local."""
    logits = torch.zeros(2, vocab, device=device, dtype=dtype, requires_grad=True)
    targets = torch.tensor([0, ignore_index], device=device)
    fused_cross_entropy_sum(logits, targets, ignore_index).backward()
    hidden = torch.zeros(2, 16, device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros(vocab, 16, device=device, dtype=dtype)
    total, _ = softcapped_head_cross_entropy_sum(hidden, weight, targets, ignore_index, 1.0, 1.0)
    total.backward()
