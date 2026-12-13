"""FA3's varlen entry point as one autograd function over the compiled ``flash_attn_3`` ops, installed where
flash_attn_interface and transformers keep it. FA3's own entry runs each call through ``torch.library`` custom ops,
about 80 µs of host time per forward and per backward on an AMD EPYC 7R13. This one hands the ops the arguments FA3's
entry would, so outputs and gradients are FA3's bit for bit; a call with an argument it does not take runs FA3's.
A call may keep its output and log-sum-exp, and a recompute of it hand them back in place of running the forward."""

from __future__ import annotations

import contextlib
import functools
import logging
from collections.abc import Iterator, Sequence

import torch
from torch.autograd.function import once_differentiable
from transformers import modeling_flash_attention_utils as flash_utils

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_INSTALLED_ATTR = "_halo_fa3_direct_varlen"
# Inside keeping_attention_outputs: each forward's output and softmax log-sum-exp, in call order.
_kept: list[tuple[torch.Tensor, torch.Tensor]] | None = None
# Inside given_attention_outputs: the outputs and log-sum-exps the next forwards take in place of running FA3's.
_given: list[tuple[torch.Tensor, torch.Tensor]] | None = None


def _contiguous_last(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


@contextlib.contextmanager
def keeping_attention_outputs() -> Iterator[list[tuple[torch.Tensor, torch.Tensor]]]:
    """Inside, each forward of the direct call appends detached aliases of its output and softmax log-sum-exp to the
    list it yields, for a recompute of the same call to hand back through :func:`given_attention_outputs`. Raises
    ``RuntimeError`` inside another."""
    global _kept
    if _kept is not None:
        raise RuntimeError("keeping_attention_outputs does not nest: each list takes its own calls' outputs.")
    _kept = []
    try:
        yield _kept
    finally:
        _kept = None


@contextlib.contextmanager
def given_attention_outputs(outputs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> Iterator[None]:
    """Inside, each forward of the direct call takes the next of ``outputs``, an output and softmax log-sum-exp that
    :func:`keeping_attention_outputs` kept from a forward on the same inputs, in place of running FA3's forward. That
    forward, on one split, makes the same bits each time, so the backward reads what it would have made. Raises
    ``ValueError`` on a pair not of the call's output shape and dtype, and ``RuntimeError`` inside another or where a
    pair is left untaken, as by a call that ran FA3's own entry."""
    global _given
    if _given is not None:
        raise RuntimeError("given_attention_outputs does not nest: each pair goes to one forward.")
    _given = list(outputs)
    try:
        yield
        if _given:
            raise RuntimeError(
                f"{len(_given)} attention outputs given to a recompute were left untaken: its attention ran FA3's own "
                "entry, not the direct call that takes them."
            )
    finally:
        _given = None


def _take_given(q: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The next pair :func:`given_attention_outputs` holds, checked against the call on ``q`` and ``v``; else
    ``None``."""
    if not _given:
        return None
    out, lse = _given.pop(0)
    shape, lse_shape = (*q.shape[:-1], v.shape[-1]), (q.shape[1], q.shape[0])
    if (
        out.shape != shape
        or out.dtype != q.dtype
        or out.device != q.device
        or lse.shape != lse_shape
        or lse.dtype != torch.float32
        or lse.device != q.device
        or not lse.is_contiguous()
    ):
        raise ValueError(
            f"An attention output given to a recompute is {out.dtype} {tuple(out.shape)} beside a {lse.dtype} "
            f"log-sum-exp {tuple(lse.shape)} of strides {lse.stride()}, where the call makes {q.dtype} {shape} and a "
            f"contiguous float32 {lse_shape}, heads first, as FA3's backward reads it."
        )
    return out, lse


def direct_varlen_installed() -> bool:
    """Whether FA3's varlen entry is the direct call, the one that keeps and takes outputs."""
    try:
        import flash_attn_interface  # noqa: PLC0415 — optional, Hopper-only; registers torch.ops.flash_attn_3
    except ImportError:
        return False
    return getattr(flash_attn_interface.flash_attn_varlen_func, _INSTALLED_ATTR, False)


class _VarlenFlashAttention3(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        window,
        deterministic,
    ):
        # flash_attn_interface's layout fix-ups, so the kernels read what it would hand them.
        q, k, cu_seqlens_q, cu_seqlens_k = (_contiguous_last(t) for t in (q, k, cu_seqlens_q, cu_seqlens_k))
        if v.stride(-1) != 1 and v.stride(-3) != 1:
            v = v.contiguous()
        given = _take_given(q, v)
        if given is not None:
            # A fresh alias, so the output's autograd history never lands on the tensor handed in.
            out, softmax_lse = given[0].detach(), given[1]
        else:
            # FA3's entry asks for one split where the op's own default lets a heuristic choose.
            out, softmax_lse, *_ = torch.ops.flash_attn_3.fwd(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                is_causal=causal,
                window_size_left=window[0],
                window_size_right=window[1],
                num_splits=1,
            )
        if _kept is not None:
            _kept.append((out.detach(), softmax_lse))
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k)
        ctx.args = (max_seqlen_q, max_seqlen_k, softmax_scale, causal, window, deterministic)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        max_seqlen_q, max_seqlen_k, softmax_scale, causal, window, deterministic = ctx.args
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        torch.ops.flash_attn_3.bwd(
            *(_contiguous_last(t) for t in (grad_out, q, k, v, out)),
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            is_causal=causal,
            window_size_left=window[0],
            window_size_right=window[1],
            deterministic=deterministic,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


def _direct_varlen(original):
    """``original``'s parameters, so transformers forwards it the same arguments; any other keyword, such as a sink
    tensor a later FA3 build takes, goes to ``original``."""

    @functools.wraps(original)
    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        seqused_q=None,
        seqused_k=None,
        softmax_scale=None,
        causal=False,
        qv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_attn_probs=False,
        **extra,
    ):
        unsupported = (
            extra
            or any(t is not None for t in (seqused_q, seqused_k, qv, q_descale, k_descale, v_descale, pack_gqa))
            or attention_chunk
            or softcap
            or num_splits != 1
            or sm_margin
            or return_attn_probs
        )
        # FA3's custom ops also carry it through torch.compile and fake tensors.
        if unsupported or q.device.type != "cuda" or torch.compiler.is_compiling():
            return original(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                softmax_scale=softmax_scale,
                causal=causal,
                qv=qv,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                window_size=window_size,
                attention_chunk=attention_chunk,
                softcap=softcap,
                num_splits=num_splits,
                pack_gqa=pack_gqa,
                deterministic=deterministic,
                sm_margin=sm_margin,
                return_attn_probs=return_attn_probs,
                **extra,
            )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        return _VarlenFlashAttention3.apply(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal,
            tuple(window_size),
            deterministic,
        )

    return flash_attn_varlen_func


def install_flash_attention_3_direct_varlen() -> bool:
    """Replace FA3's varlen entry point, and transformers' cached reference to it, once per process. ``False`` with
    ``HALO_FA3_DIRECT_VARLEN`` off or where no FA3 build imports."""
    if not env_flag("HALO_FA3_DIRECT_VARLEN", True):
        return False
    try:
        import flash_attn_interface  # noqa: PLC0415 — optional, Hopper-only; registers torch.ops.flash_attn_3
    except ImportError:
        return False
    original = flash_attn_interface.flash_attn_varlen_func
    if getattr(original, _INSTALLED_ATTR, False):
        return True
    direct = _direct_varlen(original)
    setattr(direct, _INSTALLED_ATTR, True)
    flash_attn_interface.flash_attn_varlen_func = direct
    if flash_utils._flash_varlen_fn is original:
        flash_utils._flash_varlen_fn = direct
    if is_global_main_process():
        logger.info("FA3's varlen calls run its compiled kernels directly, outside its torch.library custom ops")
    return True
