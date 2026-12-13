"""Triton kernels around a gated attention's core: the weightless per-head RMS norm of the queries and keys, the query
scale and the rotary embedding before it, and the ``x * sigmoid(gate)`` output gate after it. Each is one autograd
function whose roundings to the input's dtype are the eager form's, so its outputs and gradients match that form's. The
rotary tables themselves come from one kernel too, bit for bit those of upstream's default rope."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_wait

from halo.kernels.triton_launch import launch, waits_on_grid

_GATE_ROWS = 2
# Tokens a program of the rotary tables' kernel writes.
_ROTARY_ROWS = 16
_GATE_BLOCK = 1024
# Off, so no rounded product fuses into the add after it: contraction would skip a rounding the eager form takes.
_EAGER_ROUNDING = {"enable_fp_fusion": False}


@triton.jit
def _round(x, dtype: tl.constexpr):
    return x.to(dtype).to(tl.float32)


@triton.jit
def _head_tile(row, heads, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    head = tl.arange(0, HEADS)[:, None]
    col = tl.arange(0, HEAD_DIM)[None, :]
    half = HEAD_DIM // 2
    partner = (col + half) % HEAD_DIM
    in_head = (head < heads) & (col < HEAD_DIM)
    base = row * heads * HEAD_DIM + head * HEAD_DIM
    return base + col, base + partner, col, partner, in_head


@triton.jit
def _rotary(row, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, col, partner):
    offset = (row // seq_len) * cos_stride_b + (row % seq_len) * cos_stride_t
    cos = tl.load(cos_ptr + offset + col).to(tl.float32)
    sin = tl.load(sin_ptr + offset + col).to(tl.float32)
    sin_partner = tl.load(sin_ptr + offset + partner).to(tl.float32)
    return cos, sin, sin_partner


@triton.jit
def _qk_fwd(
    x_ptr,
    out_ptr,
    row,
    heads,
    seq_len,
    cos_ptr,
    sin_ptr,
    cos_stride_b,
    cos_stride_t,
    eps,
    scale,
    HAS_SCALE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    dtype = out_ptr.dtype.element_ty
    offsets, partner_offsets, col, partner, in_head = _head_tile(row, heads, HEADS, HEAD_DIM)
    x = tl.load(x_ptr + offsets, mask=in_head, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)[:, None]
    out = _round(x * rstd, dtype)
    if HAS_SCALE:
        out = _round(out * scale, dtype)
    if HAS_ROPE:
        other = _round(tl.load(x_ptr + partner_offsets, mask=in_head, other=0.0).to(tl.float32) * rstd, dtype)
        if HAS_SCALE:
            other = _round(other * scale, dtype)
        rotated = tl.where(col < HEAD_DIM // 2, -other, other)
        cos, sin, _ = _rotary(row, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, col, partner)
        out = _round(out * cos, dtype) + _round(rotated * sin, dtype)
    tl.store(out_ptr + offsets, out.to(dtype), mask=in_head)


@triton.jit
def _qk_bwd(
    x_ptr,
    grad_ptr,
    dx_ptr,
    row,
    heads,
    seq_len,
    cos_ptr,
    sin_ptr,
    cos_stride_b,
    cos_stride_t,
    eps,
    scale,
    HAS_SCALE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    dtype = dx_ptr.dtype.element_ty
    offsets, partner_offsets, col, partner, in_head = _head_tile(row, heads, HEADS, HEAD_DIM)
    grad = tl.load(grad_ptr + offsets, mask=in_head, other=0.0).to(tl.float32)
    if HAS_ROPE:
        cos, _, sin_partner = _rotary(row, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, col, partner)
        grad_partner = tl.load(grad_ptr + partner_offsets, mask=in_head, other=0.0).to(tl.float32)
        # rotate_half moves column c + d/2 onto c negated, and c onto c + d/2.
        through_rotation = _round(grad_partner * sin_partner, dtype)
        grad = _round(
            _round(grad * cos, dtype) + tl.where(col < HEAD_DIM // 2, through_rotation, -through_rotation), dtype
        )
    if HAS_SCALE:
        grad = _round(grad * scale, dtype)
    x = tl.load(x_ptr + offsets, mask=in_head, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)[:, None]
    normed = x * rstd
    dx = rstd * (grad - normed * (tl.sum(grad * normed, axis=1)[:, None] / HEAD_DIM))
    tl.store(dx_ptr + offsets, dx.to(dtype), mask=in_head)


@waits_on_grid
@triton.jit(do_not_specialize=["seq_len", "cos_stride_b", "cos_stride_t", "eps", "scale"])
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    q_heads,
    k_heads,
    seq_len,
    cos_stride_b,
    cos_stride_t,
    eps,
    scale,
    HAS_ROPE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    _qk_fwd(
        q_ptr, q_out_ptr, row, q_heads, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, eps, scale,
        True, HAS_ROPE, Q_HEADS, HEAD_DIM,
    )  # fmt: skip
    _qk_fwd(
        k_ptr, k_out_ptr, row, k_heads, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, eps, 1.0,
        False, HAS_ROPE, K_HEADS, HEAD_DIM,
    )  # fmt: skip


@waits_on_grid
@triton.jit(do_not_specialize=["seq_len", "cos_stride_b", "cos_stride_t", "eps", "scale"])
def _qk_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_ptr,
    dk_ptr,
    cos_ptr,
    sin_ptr,
    q_heads,
    k_heads,
    seq_len,
    cos_stride_b,
    cos_stride_t,
    eps,
    scale,
    HAS_ROPE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    _qk_bwd(
        q_ptr, dq_out_ptr, dq_ptr, row, q_heads, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, eps, scale,
        True, HAS_ROPE, Q_HEADS, HEAD_DIM,
    )  # fmt: skip
    _qk_bwd(
        k_ptr, dk_out_ptr, dk_ptr, row, k_heads, seq_len, cos_ptr, sin_ptr, cos_stride_b, cos_stride_t, eps, 1.0,
        False, HAS_ROPE, K_HEADS, HEAD_DIM,
    )  # fmt: skip


def _rope_args(cos: torch.Tensor | None, sin: torch.Tensor | None, q: torch.Tensor) -> tuple:
    if cos is None:
        return q, q, 0, 0
    # [batch or 1, seq, head_dim]: a batch of 1 broadcasts over the rows' batch.
    cos, sin = cos.contiguous(), sin.contiguous()
    return cos, sin, cos.stride(0) if cos.shape[0] > 1 else 0, cos.stride(1)


def _qk_launch(q: torch.Tensor, k: torch.Tensor) -> dict:
    return {
        "Q_HEADS": triton.next_power_of_2(q.shape[2]),
        "K_HEADS": triton.next_power_of_2(k.shape[2]),
        "HEAD_DIM": q.shape[3],
        "num_warps": 8,
        **_EAGER_ROUNDING,
    }


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, eps: float, scale: float):
        q, k = q.contiguous(), k.contiguous()
        q_out, k_out = torch.empty_like(q), torch.empty_like(k)
        cos_t, sin_t, stride_b, stride_t = _rope_args(cos, sin, q)
        batch, seq_len = q.shape[0], q.shape[1]
        launch(
            _qk_norm_rope_fwd_kernel, (batch * seq_len,),
            q, k, q_out, k_out, cos_t, sin_t, q.shape[2], k.shape[2], seq_len, stride_b, stride_t, eps, scale,
            HAS_ROPE=cos is not None, **_qk_launch(q, k),
        )  # fmt: skip
        ctx.save_for_backward(q, k, cos_t, sin_t)
        ctx.rope = (cos is not None, stride_b, stride_t)
        ctx.eps, ctx.scale = eps, scale
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_out, dk_out):
        q, k, cos_t, sin_t = ctx.saved_tensors
        has_rope, stride_b, stride_t = ctx.rope
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        batch, seq_len = q.shape[0], q.shape[1]
        launch(
            _qk_norm_rope_bwd_kernel, (batch * seq_len,),
            q, k, dq_out.contiguous(), dk_out.contiguous(), dq, dk, cos_t, sin_t, q.shape[2], k.shape[2], seq_len,
            stride_b, stride_t, ctx.eps, ctx.scale, HAS_ROPE=has_rope, **_qk_launch(q, k),
        )  # fmt: skip
        return dq, dk, None, None, None, None


@triton.jit
def _gate_tile(n_rows, width, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    return rows[:, None].to(tl.int64), cols[None, :], (rows < n_rows)[:, None] & (cols < width)[None, :]


@waits_on_grid
@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_gate_fwd_kernel(
    x_ptr, gate_ptr, out_ptr, n_rows, width, out_row, ROWS: tl.constexpr, BLOCK: tl.constexpr
):
    """``x * sigmoid(gate)`` over ``[n_rows, width]``, into rows ``out_row`` apart."""
    gdc_wait()
    rows, cols, mask = _gate_tile(n_rows, width, ROWS, BLOCK)
    offsets = rows * width + cols
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = _round(tl.sigmoid(tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)), dtype)
    tl.store(out_ptr + rows * out_row + cols, (x * gate).to(dtype), mask=mask)


@waits_on_grid
@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_gate_bwd_kernel(
    x_ptr, gate_ptr, grad_ptr, dx_ptr, dgate_ptr, n_rows, width, grad_row, ROWS: tl.constexpr, BLOCK: tl.constexpr
):
    """The gradients of ``x * sigmoid(gate)`` from ``grad``, its rows ``grad_row`` apart."""
    gdc_wait()
    rows, cols, mask = _gate_tile(n_rows, width, ROWS, BLOCK)
    offsets = rows * width + cols
    dtype = dx_ptr.dtype.element_ty
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = _round(tl.sigmoid(tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)), dtype)
    grad = tl.load(grad_ptr + rows * grad_row + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(dx_ptr + offsets, (grad * gate).to(dtype), mask=mask)
    # torch's sigmoid backward runs each of its three ops in the input's dtype.
    dgated = _round(grad * x, dtype)
    tl.store(dgate_ptr + offsets, (_round(dgated * _round(1.0 - gate, dtype), dtype) * gate).to(dtype), mask=mask)


@waits_on_grid
@triton.jit(do_not_specialize=["tokens"])
def _rotary_tables_kernel(
    positions_ptr, inv_freq_ptr, cos_ptr, sin_ptr, tokens, scaling, ROWS: tl.constexpr, HALF: tl.constexpr
):
    """Each token's position times each inverse frequency, its cosine and sine scaled and rounded to the tables' dtype,
    the two halves of a row alike: torch's ops for upstream's default rope, which round there too."""
    gdc_wait()
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, HALF)
    in_rows = rows < tokens
    positions = tl.load(positions_ptr + rows, mask=in_rows, other=0).to(tl.float32)
    freqs = positions[:, None] * tl.load(inv_freq_ptr + cols)[None, :]
    cos = (libdevice.cos(freqs) * scaling).to(cos_ptr.dtype.element_ty)
    sin = (libdevice.sin(freqs) * scaling).to(sin_ptr.dtype.element_ty)
    offsets = rows[:, None].to(tl.int64) * (2 * HALF) + cols[None, :]
    mask = in_rows[:, None]
    tl.store(cos_ptr + offsets, cos, mask=mask)
    tl.store(cos_ptr + offsets + HALF, cos, mask=mask)
    tl.store(sin_ptr + offsets, sin, mask=mask)
    tl.store(sin_ptr + offsets + HALF, sin, mask=mask)


def rotary_tables(
    position_ids: torch.Tensor, inv_freq: torch.Tensor, scaling: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cos and sin tables, ``[*position_ids.shape, 2 * len(inv_freq)]`` in ``dtype``, of upstream's default rope:
    ``emb = cat((freqs, freqs), -1)`` for ``freqs = position_ids[..., None].float() * inv_freq`` (fp32), then
    ``(emb.cos() * scaling).to(dtype)`` and the same with ``sin``. ``position_ids`` is int64 on CUDA and ``inv_freq`` a
    contiguous fp32 vector there, both 16-byte aligned."""
    positions = position_ids.contiguous()
    shape = (*positions.shape, 2 * inv_freq.numel())
    cos = torch.empty(shape, dtype=dtype, device=positions.device)
    sin = torch.empty(shape, dtype=dtype, device=positions.device)
    tokens = positions.numel()
    launch(
        _rotary_tables_kernel, (triton.cdiv(tokens, _ROTARY_ROWS),),
        positions, inv_freq, cos, sin, tokens, scaling, ROWS=_ROTARY_ROWS, HALF=inv_freq.numel(), **_EAGER_ROUNDING,
    )  # fmt: skip
    return cos, sin


def takes_rotary_tables(position_ids: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether :func:`rotary_tables` takes these: some int64 positions and a contiguous fp32 vector of a power-of-two
    count of inverse frequencies on one CUDA device, each starting 16-byte aligned, as the warm-up compiled for, and
    tables in bf16, fp16 or fp32."""
    half = inv_freq.numel()
    return (
        position_ids.is_cuda
        and position_ids.numel() > 0
        and position_ids.dtype == torch.long
        and position_ids.is_contiguous()
        and position_ids.data_ptr() % 16 == 0
        and inv_freq.device == position_ids.device
        and inv_freq.dtype == torch.float32
        and inv_freq.dim() == 1
        and inv_freq.is_contiguous()
        and inv_freq.data_ptr() % 16 == 0
        and half > 0
        and half & (half - 1) == 0
        and dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def _gate_launch(x: torch.Tensor) -> tuple[tuple[int, int], dict]:
    n_rows, width = x.shape
    return (triton.cdiv(n_rows, _GATE_ROWS), triton.cdiv(width, _GATE_BLOCK)), {
        "ROWS": _GATE_ROWS,
        "BLOCK": _GATE_BLOCK,
        **_EAGER_ROUNDING,
    }


def _row_major(t: torch.Tensor, width: int) -> torch.Tensor | None:
    """``t`` as ``[rows, width]`` rows in its own memory, possibly apart by more than ``width``, each 16-byte aligned;
    ``None`` where its layout has no such view."""
    if t.dim() < 2 or t.stride(-1) != 1:
        return None
    try:
        rows = t.view(-1, width)
    except RuntimeError:
        return None
    if rows.stride(0) < width or (rows.stride(0) * rows.element_size()) % 16 or rows.data_ptr() % 16:
        return None
    return rows


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, into: torch.Tensor | None) -> torch.Tensor:
        shape = x.shape
        x, gate = x.reshape(-1, shape[-1]).contiguous(), gate.reshape(-1, shape[-1]).contiguous()
        if into is None:
            out = torch.empty_like(x)
        else:
            out = _row_major(into, shape[-1])
            if into.shape != shape or into.dtype != x.dtype or into.device != x.device or out is None:
                raise ValueError(
                    f"sigmoid_gate writes into a buffer of its input's shape, dtype and device whose rows are row-major "
                    f"and 16-byte aligned, not a {into.dtype} {tuple(into.shape)} one of strides {into.stride()}."
                )
        grid, options = _gate_launch(x)
        launch(_sigmoid_gate_fwd_kernel, grid, x, gate, out, *x.shape, out.stride(0), **options)
        ctx.save_for_backward(x, gate)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, gate = ctx.saved_tensors
        dx, dgate = torch.empty_like(x), torch.empty_like(gate)
        grid, options = _gate_launch(x)
        grad = _row_major(grad_out, x.shape[-1])
        if grad is None:
            grad = grad_out.reshape(x.shape).contiguous()
        launch(_sigmoid_gate_bwd_kernel, grid, x, gate, grad, dx, dgate, *x.shape, grad.stride(0), **options)
        return dx.view(grad_out.shape), dgate.view(grad_out.shape), None


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """For ``[batch, seq, heads, head_dim]`` queries and keys: each head RMS-normalized without a weight (``x *
    rsqrt(mean(x^2) + eps)``), the queries then multiplied by ``q_scale``, and both rotated by ``cos`` and ``sin``
    (``[batch or 1, seq, head_dim]``, rotate-half form) unless those are ``None``. Returns ``[batch, seq, heads,
    head_dim]`` contiguous tensors."""
    return _QKNormRope.apply(q, k, cos, sin, eps, q_scale)


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor, into: torch.Tensor | None = None) -> torch.Tensor:
    """``x * sigmoid(gate)`` for two tensors of one shape: written into ``into`` where given, a view of that shape
    whose rows may sit apart in a wider buffer, which the backward then takes the gradient of as laid out."""
    return _SigmoidGate.apply(x, gate, into)


def warm_gated_attention_kernels(
    device: torch.device,
    dtype: torch.dtype,
    q_heads: int,
    k_heads: int,
    head_dim: int,
    fold_ranks: Iterable[int] = (),
) -> None:
    """Compile the forward and backward of both kernels, the q/k one with and without the rotary embedding, and the
    gate's into rows and from gradient rows each rank of ``fold_ranks`` wider, as the fold of the projection after it
    lays them out, and the rotary tables' kernel for ``head_dim``. Rank-local."""
    options = {"device": device, "dtype": dtype}
    rotary_tables(
        torch.zeros(16, dtype=torch.long, device=device), torch.ones(head_dim // 2, device=device), 1.0, dtype
    )
    q = torch.zeros(1, 16, q_heads, head_dim, requires_grad=True, **options)
    k = torch.zeros(1, 16, k_heads, head_dim, requires_grad=True, **options)
    cos = torch.ones(1, 16, head_dim, **options)
    width = q_heads * head_dim
    gate = torch.zeros(1, 16, width, requires_grad=True, **options)
    outputs = [*qk_norm_rope(q, k, cos, torch.zeros_like(cos), 1e-6, 2.0), *qk_norm_rope(q, k, None, None, 1e-6, 2.0)]
    outputs.append(sigmoid_gate(q.view(1, 16, -1), gate))
    grads = [torch.ones_like(o) for o in outputs]
    for rank in fold_ranks:
        outputs.append(sigmoid_gate(q.view(1, 16, -1), gate, torch.zeros(1, 16, width + rank, **options)[..., :width]))
        grads.append(torch.ones(1, 16, width + rank, **options)[..., :width])
    torch.autograd.backward(outputs, grads)
