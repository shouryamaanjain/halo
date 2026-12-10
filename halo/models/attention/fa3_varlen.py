"""FA3's varlen entry point as one autograd function over the compiled ``flash_attn_3`` ops, installed where
flash_attn_interface and transformers keep it. FA3's own entry runs each call through ``torch.library`` custom ops,
about 80 µs of host time per forward and per backward on an AMD EPYC 7R13. This one hands the ops the arguments FA3's
entry would, so outputs and gradients are FA3's bit for bit; a call with an argument it does not take runs FA3's."""

from __future__ import annotations

import functools
import logging

import torch
from torch.autograd.function import once_differentiable
from transformers import modeling_flash_attention_utils as flash_utils

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_INSTALLED_ATTR = "_halo_fa3_direct_varlen"


def _contiguous_last(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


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
