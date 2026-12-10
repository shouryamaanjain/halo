"""Muse Glimmer's decoder layer on Triton kernels, behind ``HALO_MUSE_GLIMMER_KERNELS``: the four sandwich norms with
the residual adds between them (``halo/kernels/sandwich_norm.py``), the attention's q/k norm, scale, rotary and output
gate (``halo/kernels/gated_attention.py``), the MLP's fused GLU, and each vanilla LoRA projection as one GEMM chain
around torch's dropout (``halo/kernels/lora_linear.py``). A module or call the kernels cannot take runs upstream's
forward, saved here as the reference."""

from __future__ import annotations

import logging

import torch
from peft.tuners.lora import layer as lora_layer
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.gated_attention import qk_norm_rope, sigmoid_gate, warm_gated_attention_kernels
from halo.kernels.lora_linear import lora_linear, warm_lora_linear_kernels
from halo.kernels.sandwich_norm import (
    MAX_SANDWICH_HIDDEN,
    sandwich_norm,
    sandwich_residual,
    warm_sandwich_norm_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_DECODER_LAYER_FORWARD = glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_MLP_FORWARD = glimmer.MuseGlimmerTextMLP.forward

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FORWARD_ATTR = "_halo_muse_glimmer_kernels"
_GLU_ATTR = "_halo_glu_combine"
# The reason of a call off CUDA or empty: expected, so never logged.
_EXPECTED_FALLBACK = "input off CUDA or empty"
_warned_fallbacks: set[str] = set()


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _has_hooks(*modules: nn.Module) -> bool:
    return any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in modules)


def _holds_plain_parameters(*modules: nn.Module) -> bool:
    """A sharded DTensor parameter is a subclass of Tensor the kernels cannot read."""
    return all(type(p) is nn.Parameter for m in modules for p in m._parameters.values() if p is not None)


def _input_reason(x: torch.Tensor, kwargs: dict) -> str | None:
    if kwargs.get("past_key_values") is not None:
        return "a cache passed as past_key_values, the name upstream's forward renames"
    if type(x) is not torch.Tensor:
        return f"hidden states of type {type(x).__name__}, a tensor subclass"
    if not x.is_cuda or x.numel() == 0:
        return _EXPECTED_FALLBACK
    if x.dtype not in _SUPPORTED_DTYPES:
        return f"hidden states in {x.dtype} (bf16, fp16 or fp32)"
    if torch.is_autocast_enabled("cuda") and x.dtype != torch.get_autocast_dtype("cuda"):
        return f"hidden states in {x.dtype} under {torch.get_autocast_dtype('cuda')} autocast"
    return None


def _layer_reason(layer: nn.Module, x: torch.Tensor, kwargs: dict) -> str | None:
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.post_feedforward_layernorm,
    )
    if any(type(norm) is not glimmer.MuseGlimmerTextCenteredRMSNorm for norm in norms):
        return "a sandwich norm that is not MuseGlimmerTextCenteredRMSNorm"
    if _has_hooks(*norms):
        return "a forward or backward hook on a sandwich norm"
    if not _holds_plain_parameters(*norms):
        return "sandwich norm weights that are not plain tensors, as sharded DTensors are"
    if any(norm.weight.requires_grad for norm in norms):
        return "a trained sandwich norm weight, whose gradient the kernels do not compute"
    if norms[0].weight.numel() > MAX_SANDWICH_HIDDEN:
        return f"a hidden size over {MAX_SANDWICH_HIDDEN}"
    return _input_reason(x, kwargs)


def _attention_reason(attn: nn.Module, x: torch.Tensor, position_embeddings, kwargs: dict) -> str | None:
    norm, head_dim = attn.qk_norm, attn.head_dim
    if type(norm) is not glimmer.MuseGlimmerRMSNorm or norm.with_scale or _has_hooks(norm):
        return "a q/k norm that is not the weightless, hook-free MuseGlimmerRMSNorm"
    if head_dim & (head_dim - 1):
        return f"head_dim={head_dim}, not a power of two"
    reason = _input_reason(x, kwargs)
    if reason is not None or position_embeddings is None:
        return reason
    cos, sin = position_embeddings
    if cos.dtype != x.dtype or sin.dtype != x.dtype:
        return f"rotary tables in {cos.dtype} where the hidden states are {x.dtype}"
    batch, seq_len = x.shape[:2]
    if (
        cos.shape != sin.shape
        or cos.dim() != 3
        or cos.shape[0] not in (1, batch)
        or cos.shape[1:] != (seq_len, head_dim)
    ):
        return (
            f"rotary tables of shape {tuple(cos.shape)} for {batch} rows of {seq_len} tokens and head_dim {head_dim}"
        )
    return None


def _lora_reason(module: nn.Module, x: torch.Tensor) -> str | None:
    """Why a PEFT LoRA linear cannot run on ``lora_linear``, or ``None``: an input the layer's kernels take, and one
    active vanilla adapter, unmerged, over a frozen bias-free ``nn.Linear``, with plain weights in ``x``'s dtype and no
    hooks."""
    # The MLP reaches here on upstream's layer too, which takes the calls the layer's kernels refuse.
    if (reason := _input_reason(x, {})) is not None:
        return reason
    if module.disable_adapters or module.merged or len(module.active_adapters) != 1:
        return "a LoRA linear with its adapters disabled or merged, or several active"
    (name,) = module.active_adapters
    if name not in module.lora_A or name in module.lora_variant or module.lora_bias.get(name) or module.fan_in_fan_out:
        return "a LoRA variant (DoRA and the like), a LoRA bias or fan_in_fan_out"
    base, lora_a, lora_b = module.base_layer, module.lora_A[name], module.lora_B[name]
    if any(type(linear) is not nn.Linear or linear.bias is not None for linear in (base, lora_a, lora_b)):
        return "a LoRA linear over a layer other than a bias-free nn.Linear"
    if base.weight.requires_grad:
        return "a LoRA linear whose base weight trains"
    dropout = module.lora_dropout[name]
    if (
        type(dropout) not in (nn.Dropout, nn.Identity)
        or getattr(dropout, "inplace", False)
        or getattr(dropout, "p", 0) >= 1
    ):
        return f"a LoRA dropout other than an out-of-place nn.Dropout below rate 1 or an nn.Identity: {dropout!r}"
    if _has_hooks(module, base, lora_a, lora_b, dropout):
        return "a forward or backward hook on a LoRA linear"
    if not _holds_plain_parameters(base, lora_a, lora_b):
        return "LoRA weights that are not plain tensors, as sharded DTensors are"
    if not base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype == x.dtype:
        return f"LoRA weights in {lora_a.weight.dtype} and {base.weight.dtype} where the input is {x.dtype}"
    return None


def _is_fusable(reason: str | None) -> bool:
    """Whether a call with ``reason`` against the kernels runs on them; a reason worth a warning logs once on rank 0."""
    if reason is None:
        return True
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(logger, _warned_fallbacks, reason, "Muse Glimmer runs upstream's forward where it meets %s.", reason)
    return False


def _project(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``module(x)``, on ``lora_linear`` for a PEFT LoRA linear it takes."""
    if type(module) is not lora_layer.Linear or not _is_fusable(_lora_reason(module, x)):
        return module(x)
    (name,) = module.active_adapters
    dropout = module.lora_dropout[name]
    p = dropout.p if type(dropout) is nn.Dropout and dropout.training else 0.0
    weights = (module.base_layer.weight, module.lora_A[name].weight, module.lora_B[name].weight)
    return lora_linear(x, *weights, module.scaling[name], p)


def _glu_combine(mlp: nn.Module) -> GluCombine | None:
    """Latched on the module: resolving probes the activation on the CPU."""
    if _GLU_ATTR not in mlp.__dict__:
        mlp.__dict__[_GLU_ATTR] = resolve_fused_glu_mul(mlp.act_fn)
    return mlp.__dict__[_GLU_ATTR]


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if not (uses_muse_glimmer_kernels() and _is_fusable(_layer_reason(self, hidden_states, kwargs))):
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs
        )
    norm, post_attention, pre_feedforward, post_feedforward = (
        self.input_layernorm,
        self.post_attention_layernorm,
        self.pre_feedforward_layernorm,
        self.post_feedforward_layernorm,
    )
    attn_output, _ = self.self_attn(
        hidden_states=sandwich_norm(hidden_states, norm.weight, norm.eps),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states, normed = sandwich_residual(
        attn_output,
        hidden_states,
        post_attention.weight,
        post_attention.eps,
        pre_feedforward.weight,
        pre_feedforward.eps,
    )
    return sandwich_residual(self.mlp(normed), hidden_states, post_feedforward.weight, post_feedforward.eps)


def _attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    reason = _attention_reason(self, hidden_states, position_embeddings, kwargs)
    if not (uses_muse_glimmer_kernels() and _is_fusable(reason)):
        return UPSTREAM_ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
    input_shape = hidden_states.shape[:-1]
    head_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    # [batch, seq, heads, head_dim], which the attention interface reads as the [batch, heads, seq, head_dim] views.
    query, key = qk_norm_rope(
        _project(self.q_proj, hidden_states).view(head_shape),
        _project(self.k_proj, hidden_states).view(head_shape),
        cos,
        sin,
        self.qk_norm.eps,
        self.qk_scale_factor,
    )
    key, value = key.transpose(1, 2), _project(self.v_proj, hidden_states).view(head_shape).transpose(1, 2)
    if cache is not None:
        key, value = cache.update(key, value, self.layer_idx, kwargs=kwargs)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query.transpose(1, 2),
        key,
        value,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    gated = sigmoid_gate(attn_output.reshape(*input_shape, -1), _project(self.gate_proj, hidden_states))
    return _project(self.o_proj, gated), attn_weights


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not uses_muse_glimmer_kernels():
        return UPSTREAM_MLP_FORWARD(self, x)
    gate, up = _project(self.gate_proj, x), _project(self.up_proj, x)
    combine = _glu_combine(self)
    return _project(self.down_proj, combine(gate, up) if combine is not None else self.act_fn(gate) * up)


def _glimmer_layouts(model: nn.Module) -> set[tuple]:
    """``(device, dtype, hidden, intermediate, q heads, kv heads, head_dim, GLU combine)`` of each decoder layer of
    ``model``, and ``(device, dtype, in_features, rank)`` of each adapter of a LoRA linear in one."""
    layouts = set()
    for layer in model.modules():
        if not isinstance(layer, glimmer.MuseGlimmerTextDecoderLayer):
            continue
        config, weight = layer.config, layer.input_layernorm.weight
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        layouts.add(
            (
                weight.device,
                weight.dtype,
                config.hidden_size,
                config.intermediate_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                head_dim,
                _glu_combine(layer.mlp),
            )
        )
        for module in layer.modules():
            if type(module) is lora_layer.Linear:
                weight = module.base_layer.weight
                layouts.update((weight.device, weight.dtype, module.in_features, rank) for rank in module.r.values())
    return layouts


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile the kernels each CUDA decoder layer of ``model`` runs, in its weights' dtype, so no step compiles one.
    Rank-local, no collective; a no-op with the knob off."""
    if not uses_muse_glimmer_kernels() or not torch.cuda.is_available():
        return
    for device, dtype, *layout in sorted(_glimmer_layouts(model), key=str):
        if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
            continue
        if len(layout) == 2:
            warm_lora_linear_kernels(device, dtype, *layout)
            continue
        hidden, intermediate, q_heads, kv_heads, head_dim, combine = layout
        warm_sandwich_norm_kernels(device, dtype, hidden)
        if not head_dim & (head_dim - 1):
            warm_gated_attention_kernels(device, dtype, q_heads, kv_heads, head_dim)
        if combine is not None:
            gate = torch.zeros(16, intermediate, device=device, dtype=dtype, requires_grad=True)
            combine(gate, torch.zeros_like(gate, requires_grad=True)).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the decoder layer's, attention's and MLP's forwards with the kernel forwards that fall back
    to upstream's, and register their warm-up; a moved upstream signature raises."""
    layer_cls, attention_cls, mlp_cls = (
        glimmer.MuseGlimmerTextDecoderLayer,
        glimmer.MuseGlimmerTextAttention,
        glimmer.MuseGlimmerTextMLP,
    )
    if getattr(layer_cls.forward, _FORWARD_ATTR, False):
        return
    patch = "apply_muse_glimmer_patches"
    layer_parameters = ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache")
    verify_upstream_parameters(layer_cls.forward, (*layer_parameters, "kwargs"), patch)
    attention_parameters = ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs")
    verify_upstream_parameters(attention_cls.forward, attention_parameters, patch)
    verify_upstream_parameters(mlp_cls.forward, ("self", "x"), patch)
    verify_upstream_parameters(glimmer.MuseGlimmerTextCenteredRMSNorm.forward, ("self", "x"), patch)
    verify_upstream_parameters(glimmer.MuseGlimmerRMSNorm.forward, ("self", "hidden_states"), patch)
    for forward in (_decoder_layer_forward, _attention_forward, _mlp_forward):
        setattr(forward, _FORWARD_ATTR, True)
    patch_layer_forward(attention_cls, _attention_forward)
    patch_layer_forward(mlp_cls, _mlp_forward)
    patch_layer_forward(layer_cls, _decoder_layer_forward)
    register_kernel_warmup(warm_muse_glimmer_kernels)
