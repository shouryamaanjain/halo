"""Muse Glimmer on Halo's kernels, behind ``HALO_MUSE_GLIMMER_KERNELS``: the decoder layer's sandwich norms, gated
attention, fused GLU and LoRA projections on Triton kernels, the key saying when the layer may replay CUDA graphs
(``halo/models/layer_graphs.py``), and the composite's head and causal-LM loss on a cross-entropy that holds no fp32
copy of the logits. A text-only training run parks the vision modules in host memory. A module or call the kernels
cannot take runs upstream's forward, saved here as the reference."""

from __future__ import annotations

import contextlib
import logging
from collections import Counter
from dataclasses import dataclass

import torch
from peft.tuners.lora import layer as lora_layer
from torch import nn
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple

from halo.env import env_flag
from halo.kernels.cross_entropy import (
    fused_cross_entropy_sum,
    resolve_head_rows,
    resolve_shifted_head_rows,
    softcapped_head_cross_entropy_sum,
    takes_shifted_head_rows,
    warm_fused_cross_entropy_kernels,
    warm_softcapped_head_kernels,
)
from halo.kernels.dropout_mask import uses_dropout_bits
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.gated_attention import (
    qk_norm_rope,
    rotary_tables,
    sigmoid_gate,
    takes_rotary_tables,
    warm_gated_attention_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_linear import (
    LinearWeights,
    folded_input,
    given_mask_bits,
    keeping_mask_bits,
    plan_base_fold,
    plan_trailing_fold,
    relay_weights,
    relayable,
    shared_input_linears,
    shared_input_silu_glu,
    sigmoid_gate_input,
    sigmoid_gate_linear,
    silu_glu_linear,
    stores_mask_bits_at,
    supports_fused_dropout,
    supports_silu_glu_linear,
    uses_fused_dropout,
    uses_gate_fold,
    uses_lora_fold,
    warm_lora_linear_kernels,
    warm_sigmoid_gate_linear_kernels,
    warm_silu_glu_linear_kernels,
)
from halo.kernels.projection_gemm import warm_projection_gemm_kernels
from halo.kernels.row_gather import warm_row_gather_kernels
from halo.kernels.sandwich_norm import (
    MAX_SANDWICH_HIDDEN,
    sandwich_norm,
    sandwich_residual,
    warm_sandwich_norm_kernels,
)
from halo.kernels.weight_codec import warm_weight_codec_kernels
from halo.log import warn_once
from halo.models.attention.fa3_varlen import (
    direct_varlen_installed,
    given_attention_outputs,
    keeping_attention_outputs,
)
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import MuseHeadTransform
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.layer_graphs import build_graphed_forward
from halo.models.parked_weights import (
    is_parked,
    lookup_rows,
    park_row_map,
    park_weights,
    restore_weights,
    uses_weight_parking,
)
from halo.models.recompute_stash import (
    plan_stash,
    stash_output,
    take_stashed_output,
    uses_host_weight_codec,
    uses_host_weights,
    uses_recompute_stash,
    weights_on_device,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_DECODER_LAYER_FORWARD = glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_MLP_FORWARD = glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_COMPOSITE_FORWARD = glimmer.MuseGlimmerForConditionalGeneration.forward
UPSTREAM_GET_IMAGE_FEATURES = glimmer.MuseGlimmerModel.get_image_features
UPSTREAM_NORMED_EMBEDDING_FORWARD = glimmer.MuseGlimmerTextNormedEmbedding.forward
UPSTREAM_ROTARY_FORWARD = glimmer.MuseGlimmerTextRotaryEmbedding.forward

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The fused head makes the hidden states' gradient in its forward, at the loss's 1/divisor scale. fp16's range
# cannot hold it there, where a GradScaler's scale would have kept it in range, so an fp16 head stays eager.
_FUSED_HEAD_DTYPES = (torch.bfloat16, torch.float32)
_FORWARD_ATTR = "_halo_muse_glimmer_kernels"
_GLU_ATTR = "_halo_glu_combine"
# On a MuseGlimmerModel: whether its vision modules are parked; ``False`` once they came back, never to park again.
# A parked input embedding stays parked: every call reads it.
_PARKED_ATTR = "_halo_vision_parked"
# On a parked MuseGlimmerTextNormedEmbedding: its normed rows, parked too, with the weight's address and the norm's eps
# they were made for.
_NORMED_ATTR = "_halo_normed_rows"
# torch reduces each row of the weightless norm in one warp wherever a call holds 16 rows or more, so each row rounds
# alike in any such call and in the normed rows' chunks of 4,096 (both checked as the rows are made).
_NORMED_MIN_TOKENS = 16
_NORMED_CHUNK_ROWS = 4096
_FOLDED_ATTR = "_halo_lora_folded"
# The caching allocator serves requests of up to this many bytes from its small pool, apart from the memory of the
# large weights the fold packs, so the fold leaves weights this small where they are.
_SMALL_POOL_BYTES = 1 << 20
# The reason of a call off CUDA or empty: expected, so never logged.
_EXPECTED_FALLBACK = "input off CUDA or empty"
# Where transformers' flash attention reads a row's document bounds; without them it infers them on the host.
_VARLEN_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
_warned_fallbacks: set[str] = set()


@dataclass
class MuseGlimmerFusedHeadOutput(glimmer.MuseGlimmerCausalLMOutputWithPast):
    """The composite's output when the fused head took the loss: no logits, and the share of the targets their argmax
    hits, which the SFT trainer's metrics read in their place, as they read Liger's."""

    token_accuracy: torch.Tensor | None = None


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def uses_fused_head() -> bool:
    """Read per call: ``HALO_MUSE_GLIMMER_FUSED_HEAD=0`` keeps the logits of a training call with labels."""
    return env_flag("HALO_MUSE_GLIMMER_FUSED_HEAD", True)


def _has_hooks(*modules: nn.Module) -> bool:
    return any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in modules)


def _has_global_hooks() -> bool:
    """Hooks ``register_module_forward_hook`` and its siblings put on every module's call."""
    hooks = nn.modules.module
    return bool(
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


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
    """Why a PEFT LoRA linear cannot run on ``shared_input_linears``, or ``None``: an input the layer's kernels take,
    and one active vanilla adapter, unmerged, over a frozen bias-free ``nn.Linear``, with plain weights in ``x``'s dtype
    and no hooks."""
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


def _is_frozen_linear(module: nn.Module, x: torch.Tensor) -> bool:
    """Whether ``shared_input_linears`` runs ``module`` on ``x`` as a frozen linear: a hook-free bias-free ``nn.Linear``
    with a frozen plain weight in ``x``'s dtype, on an input the layer's kernels take."""
    if type(module) is not nn.Linear:
        return False
    weight = module.weight
    return (
        _input_reason(x, {}) is None
        and module.bias is None
        and type(weight) is nn.Parameter
        and not weight.requires_grad
        and weight.dtype == x.dtype
        and not _has_hooks(module)
    )


def _takes_known_output(module: nn.Module, x: torch.Tensor) -> bool:
    """Whether ``module``, given the output of an earlier call on ``x``, computes only what its backward reads: a frozen
    linear or a PEFT LoRA linear on ``shared_input_linears``."""
    return _is_frozen_linear(module, x) or (type(module) is lora_layer.Linear and _lora_reason(module, x) is None)


class _LowRanks:
    """The low-rank activations of the LoRA projections among ``modules`` in one layer call, in call order: recorded by
    a forward that stashes them, or handed back one by one to its recompute from the flat buffer that forward stashed."""

    def __init__(self, modules: list[nn.Module], stashed: torch.Tensor | None = None, record: bool = False):
        self.modules = modules if stashed is not None or record else []
        self.stashed = stashed
        self.taken = 0
        self.recorded: list[torch.Tensor] = []

    def passes(self, module: nn.Module) -> bool:
        return any(module is other for other in self.modules)

    def take(self, rows: int, rank: int) -> torch.Tensor | None:
        """The next stashed activation, ``[rows, rank]``; ``None`` in the forward that records them."""
        if self.stashed is None:
            return None
        end = self.taken + rows * rank
        if end > self.stashed.numel():
            raise RuntimeError(
                "A recompute's LoRA projections take more low-rank activations than their forward stashed: something "
                "changed the layer between the forward and its backward. HALO_RECOMPUTE_STASH=0 stashes nothing."
            )
        taken, self.taken = self.stashed[self.taken : end].view(rows, rank), end
        return taken

    def record(self, low_rank: torch.Tensor) -> None:
        if self.stashed is None:
            self.recorded.append(low_rank)

    def buffer(self, like: torch.Tensor) -> torch.Tensor:
        """The recorded activations as one flat tensor, empty in ``like``'s dtype without any. Activations of one width
        concatenate along their rows in one launch, the column windows of the fold buffers among them; flattening each
        first would copy each window in a launch of its own and then the whole again."""
        if not self.recorded:
            return like.new_empty(0)
        if len({low_rank.shape[-1] for low_rank in self.recorded}) == 1:
            return torch.cat([low_rank.reshape(-1, low_rank.shape[-1]) for low_rank in self.recorded]).view(-1)
        return torch.cat([low_rank.reshape(-1) for low_rank in self.recorded])

    def verify_taken(self) -> None:
        """Raise where a recompute left stashed activations its projections did not take."""
        if self.stashed is not None and self.taken != self.stashed.numel():
            raise RuntimeError(
                "A recompute's LoRA projections took fewer low-rank activations than their forward stashed: something "
                "changed the layer between the forward and its backward. HALO_RECOMPUTE_STASH=0 stashes nothing."
            )


def _linear_weights(module: nn.Module, x: torch.Tensor) -> LinearWeights | None:
    """``module`` as ``shared_input_linears`` runs it on ``x``: a frozen linear, or a LoRA linear the kernels take with
    its adapter and, in training, its dropout's rate; ``None`` for any other."""
    if _is_frozen_linear(module, x):
        return LinearWeights(module.weight)
    if type(module) is not lora_layer.Linear or not _is_fusable(_lora_reason(module, x)):
        return None
    (name,) = module.active_adapters
    dropout = module.lora_dropout[name]
    p = dropout.p if type(dropout) is nn.Dropout and dropout.training else 0.0
    return LinearWeights(
        module.base_layer.weight, module.lora_A[name].weight, module.lora_B[name].weight, module.scaling[name], p
    )


def _given_low_ranks(
    modules: tuple[nn.Module, ...], linears: list[LinearWeights], x: torch.Tensor, low_ranks: _LowRanks | None
) -> tuple[list[bool], list[torch.Tensor | None]]:
    """Which of the LoRA ``linears`` of ``modules`` on ``x`` pass their low-rank activations through ``low_ranks``,
    and the stashed activation each takes, ``None`` in the forward that records them."""
    rows = x.numel() // x.shape[-1]
    passing = [
        linear.lora_a is not None and low_ranks is not None and low_ranks.passes(module)
        for module, linear in zip(modules, linears, strict=True)
    ]
    given = [
        low_ranks.take(rows, linear.lora_a.shape[0]) if passes else None
        for linear, passes in zip(linears, passing, strict=True)
    ]
    return passing, given


def _record_low_ranks(low_ranks: _LowRanks | None, passing: list[bool], made: list[torch.Tensor | None]) -> None:
    for passes, low_rank in zip(passing, made, strict=True):
        if passes:
            low_ranks.record(low_rank)


def _project(
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
    known: tuple[torch.Tensor | None, ...],
    low_ranks: _LowRanks | None = None,
    glu_into: nn.Module | None = None,
) -> list[torch.Tensor | None]:
    """``module(x)`` for each of ``modules``: in one ``shared_input_linears`` call where it runs all of them, so their
    input gradients sum in one buffer, otherwise each on its own. Given its entry of ``known``, the output of an earlier
    call on ``x`` at the same generator state, a linear that call runs returns it, computing only what its backward
    reads; any other module raises, as its forward stashed an output the recompute cannot use. A LoRA linear passes its
    low-rank activation through ``low_ranks``. Given ``glu_into``, the projection a gate and an up module's SiLU GLU
    feeds, the GLU follows their outputs where up's GEMM wrote it (``shared_input_silu_glu``), else ``None``."""
    linears = [_linear_weights(module, x) for module in modules]
    if any(linear is None for linear in linears):
        if len(modules) > 1:
            outs = [
                _project((module,), x, (given,), low_ranks)[0] for module, given in zip(modules, known, strict=True)
            ]
            return outs if glu_into is None else [*outs, None]
        if known[0] is not None:
            raise RuntimeError(
                f"A recompute was given the output its forward stashed for a {type(modules[0]).__name__} that now runs "
                "its own forward, which cannot take it: something changed the module between the forward and its "
                "backward. HALO_RECOMPUTE_STASH=0 stashes nothing."
            )
        return [modules[0](x)]
    passing, given = _given_low_ranks(modules, linears, x, low_ranks)
    if glu_into is None:
        outs, made = shared_input_linears(x, linears, known, given)
    else:
        # The GLU's output is the input of glu_into, of x's type, device and dtype.
        then = _linear_weights(glu_into, x)
        outs, made, written = shared_input_silu_glu(x, linears, () if then is None else (then,), known, given)
        outs = [*outs, written]
    _record_low_ranks(low_ranks, passing, made)
    return outs


def _project_silu_glu(
    module: nn.Module,
    gate: torch.Tensor,
    up: torch.Tensor,
    written: torch.Tensor | None,
    known: torch.Tensor | None,
    low_ranks: _LowRanks | None,
) -> torch.Tensor | None:
    """``module`` on the SiLU GLU of ``gate`` and ``up`` through ``silu_glu_linear``, as :func:`_project` runs it on
    the GLU's output, given ``written`` where up's GEMM wrote the GLU; ``None``, running nothing, where that does not
    take the module."""
    linear = _linear_weights(module, gate)
    if linear is None or not supports_silu_glu_linear(gate, linear):
        return None
    passing, given = _given_low_ranks((module,), [linear], gate, low_ranks)
    out, made = silu_glu_linear(gate, up, written, linear, known, given[0])
    _record_low_ranks(low_ranks, passing, [made])
    return out


def _project_sigmoid_gate(
    module: nn.Module, x: torch.Tensor, gate: torch.Tensor, known: torch.Tensor | None, low_ranks: _LowRanks | None
) -> torch.Tensor | None:
    """``module`` on the sigmoid gate of ``x`` by ``gate`` through ``sigmoid_gate_linear``, as :func:`_project` runs it
    on the gate's output; ``None``, running nothing, where that does not take the module."""
    linear = _linear_weights(module, x)
    hidden = None if linear is None else sigmoid_gate_input(x, gate, linear)
    if hidden is None:
        return None
    passing, given = _given_low_ranks((module,), [linear], x, low_ranks)
    out, made = sigmoid_gate_linear(x, gate, hidden, linear, known, given[0])
    _record_low_ranks(low_ranks, passing, [made])
    return out


def _glu_combine(mlp: nn.Module) -> GluCombine | None:
    """Latched on the module: resolving probes the activation on the CPU."""
    if _GLU_ATTR not in mlp.__dict__:
        mlp.__dict__[_GLU_ATTR] = resolve_fused_glu_mul(mlp.act_fn)
    return mlp.__dict__[_GLU_ATTR]


class _Projections:
    """One call's projections by their place in a block's stash order: each given the output ``known`` holds there, an
    earlier call's on the same input at the same generator state, the first ``keep`` of them kept as ``kept``, and the
    LoRA ones' low-rank activations passed through ``low_ranks``."""

    def __init__(self, known: tuple[torch.Tensor, ...] = (), keep: int = 0, low_ranks: _LowRanks | None = None):
        self.known = known
        self.kept: list[torch.Tensor | None] = [None] * keep
        self.low_ranks = low_ranks

    def __call__(
        self, x: torch.Tensor, *members: tuple[nn.Module, int], glu_into: nn.Module | None = None
    ) -> list[torch.Tensor | None]:
        """The outputs of the ``(module, place)`` ``members`` on ``x``, through one ``_project`` call, and given
        ``glu_into`` the SiLU GLU it returns after them."""
        modules = tuple(module for module, _ in members)
        known = tuple(self.known[index] if index < len(self.known) else None for _, index in members)
        outs = _project(modules, x, known, self.low_ranks, glu_into)
        for (_, index), out in zip(members, outs[: len(members)], strict=True):
            self._keep(index, out)
        return outs

    def silu_glu_into(
        self, gate: torch.Tensor, up: torch.Tensor, written: torch.Tensor | None, member: tuple[nn.Module, int]
    ) -> torch.Tensor | None:
        """The output of the ``(module, place)`` ``member`` on the SiLU GLU of ``gate`` and ``up``, given
        ``written`` where up's GEMM wrote the GLU, through one ``_project_silu_glu`` call; ``None`` where that does not
        take the module."""
        module, index = member
        known = self.known[index] if index < len(self.known) else None
        out = _project_silu_glu(module, gate, up, written, known, self.low_ranks)
        if out is not None:
            self._keep(index, out)
        return out

    def sigmoid_gate_into(
        self, x: torch.Tensor, gate: torch.Tensor, member: tuple[nn.Module, int]
    ) -> torch.Tensor | None:
        """The output of the ``(module, place)`` ``member`` on the sigmoid gate of ``x`` by ``gate``, through one
        ``_project_sigmoid_gate`` call; ``None`` where that does not take the module."""
        module, index = member
        known = self.known[index] if index < len(self.known) else None
        out = _project_sigmoid_gate(module, x, gate, known, self.low_ranks)
        if out is not None:
            self._keep(index, out)
        return out

    def _keep(self, index: int, out: torch.Tensor | None) -> None:
        if index < len(self.kept):
            self.kept[index] = out


def _stash_modules(layer: nn.Module, x: torch.Tensor, position_embeddings, kwargs: dict) -> list[nn.Module]:
    """The projections whose outputs ``layer``'s call on ``x`` may stash for its recompute, in the order of the
    recompute each saves per byte: the MLP's down, gate and up projections, then the attention's q, k, v, gate and o,
    each block's projections in its :class:`_Projections` order. A block whose module has hooks, or a projection that
    takes no known output, ends the list; a hook on every module's call empties it, since a stashing call runs each
    block's parts."""
    mlp, attn = layer.mlp, layer.self_attn
    if (
        _has_global_hooks()
        or type(mlp) is not glimmer.MuseGlimmerTextMLP
        or _has_hooks(mlp)
        or not _takes_known_output(mlp.down_proj, x)
    ):
        return []
    modules = [mlp.down_proj]
    if _takes_known_output(mlp.gate_proj, x) and _takes_known_output(mlp.up_proj, x):
        modules += [mlp.gate_proj, mlp.up_proj]
        projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj)
        if (
            type(attn) is glimmer.MuseGlimmerTextAttention
            and not _has_hooks(attn)
            and _attention_reason(attn, x, position_embeddings, kwargs) is None
            and all(_takes_known_output(module, x) for module in projections)
        ):
            modules += projections
    return modules


def _stash_sizes(modules: list[nn.Module], x: torch.Tensor, beside_o: int = 0) -> tuple[int, ...]:
    """Bytes of the outputs of ``modules`` on ``x``, the first with the low-rank activations of the LoRA ones and the
    last norm's reciprocal standard deviations, which a stashing call keeps whatever else it stashes: they spare its
    recompute the dropout and the A product of each, and the last norm. The last with the ``beside_o`` bytes o's stash
    keeps beside it: the attention's output and log-sum-exp, which spare the recompute FA3's forward, and the dropout
    masks' bits, which spare the backward drawing the masks again."""
    rows = x.numel() // x.shape[-1]
    sizes = [rows * module.out_features * x.element_size() for module in modules]
    if sizes:
        ranks = (module.r[module.active_adapters[0]] for module in modules if type(module) is lora_layer.Linear)
        sizes[0] += sum(rows * rank * x.element_size() for rank in ranks) + _rstd_bytes(rows)
        sizes[-1] += beside_o
    return tuple(sizes)


def _attention_stash_bytes(
    attn: nn.Module, x: torch.Tensor, attention_mask: torch.Tensor | None, kwargs: dict, modules: list[nn.Module]
) -> int:
    """Bytes of the output and softmax log-sum-exp of ``attn``'s FA3 forward on ``x``, which a call stashing o's output
    keeps beside it, where ``modules`` hold all eight projections, o last, and the attention runs FA3's direct varlen
    call on every row, the one call that keeps and takes them: no softcap or sink, which leave it to FA3's entry; else
    0."""
    if (
        len(modules) != 8
        or attention_mask is not None
        or attn.config._attn_implementation != "flash_attention_3"
        or any(kwargs.get(name) is None for name in _VARLEN_KWARGS)
        or kwargs.get("softcap")
        or kwargs.get("s_aux") is not None
        or not direct_varlen_installed()
    ):
        return 0
    rows, heads = x.numel() // x.shape[-1], attn.config.num_attention_heads
    return rows * heads * (attn.head_dim * x.element_size() + torch.float32.itemsize)


def _mask_bits_bytes(modules: list[nn.Module], x: torch.Tensor) -> int:
    """Bytes of the dropout masks of the LoRA projections among ``modules`` as bits, a bit an input element of ``x``'s
    rows, which a call stashing o's output keeps beside it: where each with a dropout draws it in the fused kernels on
    an input whose width takes bits, and ``HALO_DROPOUT_BITS`` is on; else 0."""
    if not (uses_dropout_bits() and uses_fused_dropout()):
        return 0
    rows, total = x.numel() // x.shape[-1], 0
    for module in modules:
        linear = _linear_weights(module, x)
        if linear is None:
            return 0
        if linear.lora_a is None or linear.dropout_p == 0.0:
            continue
        rank, width = linear.lora_a.shape
        if not stores_mask_bits_at(width) or not supports_fused_dropout(rows, width, rank, x.dtype, x.device):
            return 0
        total += rows * width // 8
    return total


def _mask_bits_scope(keep: bool, given: tuple[torch.Tensor, ...]) -> contextlib.AbstractContextManager:
    """:func:`keeping_mask_bits` where a call stashing o's output keeps its dropout masks' bits, yielding their list,
    :func:`given_mask_bits` where its recompute was given them, else nothing; the last two yield ``None``."""
    if keep:
        return keeping_mask_bits()
    return given_mask_bits(given) if given else contextlib.nullcontext()


def _rstd_bytes(rows: int) -> int:
    """Bytes of the stashed reciprocal standard deviations of ``rows`` rows: whole 512-byte blocks of the caching
    allocator, so the stash's bytes are the memory it holds."""
    return -(-rows * torch.float32.itemsize // 512) * 512


def _frozen_weights(layer: nn.Module) -> list[torch.Tensor]:
    """The frozen weights of ``layer``'s attention and MLP projections, a LoRA projection's base weight, which only the
    layer's own calls read."""
    attn, mlp = layer.self_attn, layer.mlp
    modules = (
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.gate_proj,
        attn.o_proj,
        mlp.gate_proj,
        mlp.up_proj,
        mlp.down_proj,
    )
    return [module.base_layer.weight if type(module) is lora_layer.Linear else module.weight for module in modules]


def _mlp_folded_input(mlp: nn.Module, like: torch.Tensor) -> torch.Tensor | None:
    """An empty input for ``mlp`` shaped as ``like``, laid out for its gate and up projections' fold where
    :func:`shared_input_linears` folds them on it (see ``folded_input``), for the norm before to write into."""
    if type(mlp) is not glimmer.MuseGlimmerTextMLP or _has_hooks(mlp):
        return None
    linears = [_linear_weights(module, like) for module in (mlp.gate_proj, mlp.up_proj)]
    if any(linear is None for linear in linears):
        return None
    return folded_input(like, linears)


def _attention_folded_input(
    attn: nn.Module, like: torch.Tensor, position_embeddings, kwargs: dict
) -> torch.Tensor | None:
    """An empty input for ``attn`` shaped as ``like``, laid out for the fold of its q, k and v projections where
    :func:`_attention_parts` runs them with its frozen gate in one call, which :func:`shared_input_linears` folds on it
    (see ``folded_input``), for the norm before to write into. Upstream's forward, a hook or a gate that draws a dropout
    would read the input elsewhere, so none of them lays one out."""
    if (
        type(attn) is not glimmer.MuseGlimmerTextAttention
        or _has_hooks(attn)
        or _has_global_hooks()
        or _attention_reason(attn, like, position_embeddings, kwargs) is not None
    ):
        return None
    linears = [_linear_weights(module, like) for module in (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)]
    if any(linear is None for linear in linears) or linears[3].dropout_p != 0.0:
        return None
    return folded_input(like, linears)


def _lone_folded_input(module: nn.Module, like: torch.Tensor) -> torch.Tensor | None:
    """An empty input for the projection ``module`` shaped as ``like``, laid out for its fold where
    :func:`shared_input_linears` folds it alone on it (see ``folded_input``), for the call before to write into."""
    linear = _linear_weights(module, like)
    return None if linear is None else folded_input(like, [linear])


def _mlp_parts(mlp: nn.Module, x: torch.Tensor, project: _Projections) -> torch.Tensor:
    """``mlp``'s output on ``x``, its down, gate and up projections at places 0, 1 and 2 of ``project``, the gate and
    up projections in one call. Up's GEMM writes the GLU's output where its fold runs it and the combine is the fused
    SiLU one. With that combine, the down projection runs on gate's and up's outputs where ``silu_glu_linear`` takes
    it, which reads the GLU's output only where it computes the projection. Otherwise the GLU's output goes into the
    input the down projection's fold lays out, where the fold takes it, from up's GEMM or the combine's kernel."""
    combine = _glu_combine(mlp)
    silu = combine == GluCombine.silu() and fused_glu_enabled()
    gate, up, *written = project(x, (mlp.gate_proj, 1), (mlp.up_proj, 2), glu_into=mlp.down_proj if silu else None)
    written = written[0] if written else None
    if silu:
        out = project.silu_glu_into(gate, up, written, (mlp.down_proj, 0))
        if out is not None:
            return out
    if written is not None:
        hidden = combine(gate, up, written, written=True)
    elif combine is not None:
        # The eager combine, under HALO_FUSED_GLU=0, returns a tensor of its own and writes no buffer.
        hidden = combine(gate, up, _lone_folded_input(mlp.down_proj, gate) if fused_glu_enabled() else None)
    else:
        hidden = mlp.act_fn(gate) * up
    # An output the plan does not stash goes back to the allocator before the down projection allocates.
    del gate, up
    (out,) = project(hidden, (mlp.down_proj, 0))
    return out


def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    # Weights the recompute stash held on the host since the layer's last forward come back before any call reads them.
    weights_on_device(self)
    if not (uses_muse_glimmer_kernels() and _is_fusable(_layer_reason(self, hidden_states, kwargs))):
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs
        )
    layer_input = hidden_states
    # A recompute given the outputs its forward stashed computes only what the layer's backward reads around them.
    known = take_stashed_output(self, layer_input) or ()
    norm, post_attention, pre_feedforward, post_feedforward = (
        self.input_layernorm,
        self.post_attention_layernorm,
        self.pre_feedforward_layernorm,
        self.post_feedforward_layernorm,
    )
    attention_kwargs = {"position_ids": position_ids, **kwargs}
    folded = _attention_folded_input(self.self_attn, hidden_states, position_embeddings, attention_kwargs)
    # The norm passes its input on to the residual add after the attention, so its backward sums the input's two
    # gradients.
    normed, hidden_states = sandwich_norm(hidden_states, norm.weight, norm.eps, folded, passes_input=True)
    modules = _stash_modules(self, normed, position_embeddings, attention_kwargs)
    count, attention, bits = 0, 0, 0
    if not known and cache is None:
        attention = _attention_stash_bytes(self.self_attn, normed, attention_mask, attention_kwargs, modules)
        bits = _mask_bits_bytes(modules, normed) if attention else 0
        count = plan_stash(self, layer_input, _stash_sizes(modules, normed, attention + bits), _frozen_weights(self))
    # The stash holds the outputs, the MLP's three projections before the attention's five, with o's the attention's
    # output and log-sum-exp and the dropout masks' bits, then the low-rank activations of every LoRA projection
    # among the modules and the last norm's reciprocal standard deviations.
    outputs, stashed_low_ranks, stashed_rstd = (known[:-2], known[-2], known[-1]) if known else ((), None, None)
    outputs, given_attention, given_bits = outputs[:8], tuple(outputs[8:10]), tuple(outputs[10:])
    kept_attention = [] if count == 8 and attention else None
    low_ranks = _LowRanks(modules, stashed_low_ranks, record=count > 0)
    mlp_projections = _Projections(outputs[:3], min(count, 3), low_ranks)
    attention_projections = _Projections(outputs[3:], max(count - 3, 0), low_ranks)
    with _mask_bits_scope(count == 8 and bits > 0, given_bits) as kept_bits:
        if len(modules) > 3 and (known or count):
            attn_output, _ = _attention_parts(
                self.self_attn,
                normed,
                position_embeddings,
                attention_mask,
                cache,
                attention_projections,
                attention_kwargs,
                kept_attention,
                given_attention,
            )
        else:
            attn_output, _ = self.self_attn(
                hidden_states=normed,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **attention_kwargs,
            )
        hidden_states, normed = sandwich_residual(
            attn_output,
            hidden_states,
            post_attention.weight,
            post_attention.eps,
            pre_feedforward.weight,
            pre_feedforward.eps,
            _mlp_folded_input(self.mlp, hidden_states),
        )
        mlp_output = _mlp_parts(self.mlp, normed, mlp_projections) if known or count else self.mlp(normed)
    rows = normed.numel() // normed.shape[-1]
    rstd = None
    if count:
        kept = (*mlp_projections.kept, *attention_projections.kept)
        if kept_bits is not None and sum(t.nbytes for t in kept_bits) != bits:
            raise RuntimeError(
                f"A layer call's fused dropouts kept {sum(t.nbytes for t in kept_bits)} bytes of their masks' bits "
                f"where its plan counted {bits}: _mask_bits_bytes must count every one that stores them. "
                "HALO_DROPOUT_BITS=0 stashes none."
            )
        # Its first rows written by the last norm below, after the stash took the buffer.
        buffer = torch.empty(_rstd_bytes(rows) // torch.float32.itemsize, device=normed.device, dtype=torch.float32)
        beside_o = (*(kept_attention or ()), *(kept_bits or ()))
        stash_output(self, layer_input, (*kept, *beside_o, low_ranks.buffer(normed), buffer))
        rstd = buffer[:rows]
    low_ranks.verify_taken()
    if stashed_rstd is not None:
        # The recompute's backward reads the norm's input, the down output stashed beside these, and never the sum:
        # the layer's next call holds that as its input.
        return sandwich_residual(
            mlp_output,
            hidden_states,
            post_feedforward.weight,
            post_feedforward.eps,
            rstd=stashed_rstd[:rows],
            sum_unread=True,
        )
    return sandwich_residual(mlp_output, hidden_states, post_feedforward.weight, post_feedforward.eps, rstd=rstd)


def _attention_parts(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    attention_mask: torch.Tensor | None,
    cache,
    project: _Projections,
    kwargs: dict,
    kept_attention: list[torch.Tensor] | None = None,
    given_attention: tuple[torch.Tensor, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The kernel attention's output and weights, its q, k, v, gate and o projections at places 0 to 4 of ``project``:
    q, k and v in one call, with the gate where it runs on the kernels and draws nothing, since only then does running
    it before the attention, not after as upstream does, leave every dropout draw and hook in upstream's order. Given
    ``kept_attention``, the FA3 forward's output and log-sum-exp go into it; given ``given_attention``, an earlier
    forward's, FA3 runs no forward."""
    input_shape = hidden_states.shape[:-1]
    head_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    gate_linear = _linear_weights(self.gate_proj, hidden_states)
    early_gate = gate_linear is not None and gate_linear.dropout_p == 0.0
    members = ((self.q_proj, 0), (self.k_proj, 1), (self.v_proj, 2), *(((self.gate_proj, 3),) if early_gate else ()))
    query, key, value, *gate = project(hidden_states, *members)
    # [batch, seq, heads, head_dim], which the attention interface reads as the [batch, heads, seq, head_dim] views.
    query, key = qk_norm_rope(
        query.view(head_shape), key.view(head_shape), cos, sin, self.qk_norm.eps, self.qk_scale_factor
    )
    key, value = key.transpose(1, 2), value.view(head_shape).transpose(1, 2)
    if cache is not None:
        key, value = cache.update(key, value, self.layer_idx, kwargs=kwargs)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, glimmer.eager_attention_forward
    )
    keeping = keeping_attention_outputs() if kept_attention is not None else contextlib.nullcontext([])
    giving = given_attention_outputs([given_attention]) if given_attention else contextlib.nullcontext()
    with keeping as kept, giving:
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
    if kept_attention is not None:
        if len(kept) != 1:
            raise RuntimeError(
                f"{type(self).__name__}'s stash planned the attention's output beside o's, but the call ran "
                f"{len(kept)} forwards of FA3's direct varlen call, not one."
            )
        kept_attention.extend(kept[0])
    (gate,) = gate if early_gate else project(hidden_states, (self.gate_proj, 3))
    attn_output = attn_output.reshape(*input_shape, -1)
    # o folded on the gate takes the gate's backward in its own; a recompute given o's results runs no gate.
    out = project.sigmoid_gate_into(attn_output, gate, (self.o_proj, 4))
    if out is None:
        gated = sigmoid_gate(attn_output, gate, _lone_folded_input(self.o_proj, attn_output))
        (out,) = project(gated, (self.o_proj, 4))
    return out, attn_weights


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
    return _attention_parts(self, hidden_states, position_embeddings, attention_mask, cache, _Projections(), kwargs)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not uses_muse_glimmer_kernels():
        return UPSTREAM_MLP_FORWARD(self, x)
    return _mlp_parts(self, x, _Projections())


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
    for module in model.modules():
        if isinstance(module, glimmer.MuseGlimmerForConditionalGeneration):
            weight = module.lm_head.weight
            if weight.is_cuda and weight.dtype in _SUPPORTED_DTYPES:
                vocab = module.config.text_config.vocab_size
                warm_fused_cross_entropy_kernels(weight.device, weight.dtype, vocab, LABEL_IGNORE_INDEX)
                takes_head = type(weight) is nn.Parameter and weight.shape[0] == vocab
                if uses_fused_head() and takes_head and weight.dtype in _FUSED_HEAD_DTYPES:
                    warm_softcapped_head_kernels(weight)
                # lookup_rows's gather of the parked embedding's rows, as wide as the head's.
                warm_row_gather_kernels(weight.device, weight.dtype, weight.shape[1])
    layouts = _glimmer_layouts(model)
    # The recompute stash encodes a layer's bf16 weights at their first hold and decodes them at each copy back.
    if uses_recompute_stash() and uses_host_weights() and uses_host_weight_codec():
        for device in sorted(
            {entry[0] for entry in layouts if entry[0].type == "cuda" and entry[1] == torch.bfloat16}, key=str
        ):
            warm_weight_codec_kernels(device)
    for device, dtype, *layout in sorted(layouts, key=str):
        if device.type != "cuda" or dtype not in _SUPPORTED_DTYPES:
            continue
        if len(layout) == 2:
            warm_lora_linear_kernels(device, dtype, *layout)
            continue
        hidden, intermediate, q_heads, kv_heads, head_dim, combine = layout
        widths = {hidden, intermediate, q_heads * head_dim, kv_heads * head_dim}
        # The fold's adapter ranks by input width: a gate and up pair's and q, k and v's on the hidden input, which the
        # norms before write into the wider buffers, o's on the attention's output, which the sigmoid gate does, and
        # down's on the MLP's hidden activation, which the GLU does. Each folded GEMM's inner width is the input's and
        # one to three ranks.
        fold_ranks = {
            width: {entry[3] for entry in layouts if len(entry) == 4 and entry[:3] == (device, dtype, width)}
            for width in ((hidden, q_heads * head_dim, intermediate) if uses_lora_fold() else ())
        }
        widths.update(
            width + count * rank for width, ranks in fold_ranks.items() for rank in ranks for count in (1, 2, 3)
        )
        warm_projection_gemm_kernels(device, dtype, widths)
        hidden_ranks = fold_ranks.get(hidden, ())
        warm_sandwich_norm_kernels(
            device, dtype, hidden, sorted({hidden + count * r for r in hidden_ranks for count in (2, 3)})
        )
        if not head_dim & (head_dim - 1):
            o_ranks = fold_ranks.get(q_heads * head_dim, ())
            warm_gated_attention_kernels(device, dtype, q_heads, kv_heads, head_dim, sorted(o_ranks))
        if uses_gate_fold():
            # sigmoid_gate_linear's backward, under each adapter rank of o's fold.
            for rank in sorted(fold_ranks.get(q_heads * head_dim, ())):
                warm_sigmoid_gate_linear_kernels(device, dtype, q_heads * head_dim, rank)
        if combine is not None:
            gate = torch.zeros(16, intermediate, device=device, dtype=dtype, requires_grad=True)
            combine(gate, torch.zeros_like(gate, requires_grad=True)).sum().backward()
            # Into rows a rank wider, and from gradient rows as wide, as the down projection's fold lays them out.
            for rank in sorted(fold_ranks.get(intermediate, ())):
                wider = torch.zeros(16, intermediate + rank, device=device, dtype=dtype)
                hidden_rows = combine(gate, torch.zeros_like(gate, requires_grad=True), wider[:, :intermediate])
                hidden_rows.backward(torch.zeros_like(wider)[:, :intermediate])
            # silu_glu_linear's backward, under each adapter rank of a LoRA linear on the GLU's output.
            if combine == GluCombine.silu() and fused_glu_enabled():
                down_ranks = {
                    entry[3] for entry in layouts if len(entry) == 4 and entry[:3] == (device, dtype, intermediate)
                }
                for rank in sorted(down_ranks):
                    warm_silu_glu_linear_kernels(device, dtype, intermediate, rank)


def _shifted_targets(
    labels: torch.Tensor, shift_labels: torch.Tensor | None, ignore_index: int, device: torch.device
) -> torch.Tensor:
    """The flat int64 next-token targets ``ForCausalLMLoss`` scores: ``shift_labels``, else ``labels`` shifted left."""
    if shift_labels is None:
        shift_labels = nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    return shift_labels.reshape(-1).to(device=device, dtype=torch.long)


def _loss_divisor(
    targets: torch.Tensor, ignore_index: int, num_items_in_batch: torch.Tensor | int | None
) -> torch.Tensor | int:
    """What ``ForCausalLMLoss`` divides a summed cross-entropy by: ``num_items_in_batch``, else the targets scored."""
    if num_items_in_batch is None:
        return (targets != ignore_index).sum()
    if torch.is_tensor(num_items_in_batch):
        return num_items_in_batch.to(targets.device)
    return num_items_in_batch


def _causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """transformers' ``ForCausalLMLoss`` with its cross-entropy on ``fused_cross_entropy_sum``, which holds no fp32
    copy of the logits: the upcast and the saved log-softmax are each four bytes a logit. Off CUDA, on an empty or
    sharded plane, or with the kernels off, ``ForCausalLMLoss`` itself."""
    if not (
        uses_muse_glimmer_kernels()
        and type(logits) is torch.Tensor
        and logits.is_cuda
        and logits.dtype in _SUPPORTED_DTYPES
        and logits.numel() > 0
    ):
        return ForCausalLMLoss(
            logits,
            labels,
            vocab_size,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            shift_labels=shift_labels,
            **kwargs,
        )
    targets = _shifted_targets(labels, shift_labels, ignore_index, logits.device)
    total = fused_cross_entropy_sum(logits.reshape(-1, vocab_size), targets, ignore_index)
    return total / _loss_divisor(targets, ignore_index, num_items_in_batch)


def _vision_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The parameters of a ``MuseGlimmerModel``'s vision tower, adapter and projection."""
    modules = (model.vision_tower, model.vision_adapter, model.vision_projection)
    return [p for module in modules for p in module.parameters()]


def _input_embedding_weights(model: nn.Module) -> list[nn.Parameter]:
    """The weight of a ``MuseGlimmerModel``'s input embedding where it is an ``nn.Embedding``, which a forward reads
    only in one gather of its tokens' rows."""
    embedding = model.get_input_embeddings()
    return [embedding.weight] if isinstance(embedding, nn.Embedding) else []


def _fold_layers(model: nn.Module) -> int:
    """Lay out the frozen base weights of each decoder layer in ``model`` for the fold of its LoRA projections, the
    MLP's gate and up pair (see ``fold_base_weights``), its down projection, the attention's q, k and v and its o
    projection (see ``fold_trailing_weights``), and move them with each other frozen weight of ``model`` on the device
    that is past the allocator's small pool and owns its storage alone, in the order their memory lies (see
    ``relay_weights``); returns how many weights it laid out."""
    moves = []
    for layer in model.modules():
        if not isinstance(layer, glimmer.MuseGlimmerTextDecoderLayer):
            continue
        mlp, attn = layer.mlp, layer.self_attn
        if type(mlp) is glimmer.MuseGlimmerTextMLP:
            gate, up = mlp.gate_proj, mlp.up_proj
            rank = _adapter_rank(gate)
            if rank is not None and rank == _adapter_rank(up) and gate.active_adapters == up.active_adapters:
                moves += plan_base_fold(gate.base_layer.weight, up.base_layer.weight, rank) or ()
            if (rank := _adapter_rank(mlp.down_proj)) is not None:
                moves += plan_trailing_fold([mlp.down_proj.base_layer.weight], rank) or ()
        if type(attn) is not glimmer.MuseGlimmerTextAttention:
            continue
        for group in ((attn.q_proj, attn.k_proj, attn.v_proj), (attn.o_proj,)):
            ranks = {_adapter_rank(module) for module in group}
            names = {tuple(module.active_adapters) for module in group if _adapter_rank(module) is not None}
            if len(ranks) != 1 or None in ranks or len(names) != 1:
                continue
            moves += plan_trailing_fold([module.base_layer.weight for module in group], ranks.pop()) or ()
    if not moves:
        return 0
    planned = {id(p) for p, _, _ in moves}
    users = Counter(
        t.untyped_storage().data_ptr()
        for _, t in (*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False))
    )
    others = [
        p
        for p in model.parameters()
        if id(p) not in planned
        and p.nbytes > _SMALL_POOL_BYTES
        and not is_parked(p)
        and relayable(p)
        and users[p.untyped_storage().data_ptr()] == 1
    ]
    relay_weights(moves, others)
    torch.cuda.empty_cache()
    return len(moves)


def _adapter_rank(module: nn.Module) -> int | None:
    """The rank of a PEFT LoRA linear's one active adapter; ``None`` for any other module."""
    if type(module) is not lora_layer.Linear or len(module.active_adapters) != 1:
        return None
    (name,) = module.active_adapters
    return module.r[name]


def _fold_frozen_weights(composite: nn.Module) -> None:
    """Lay out the composite's text layers for the fold once, at its first training call."""
    model = composite.model
    if _FOLDED_ATTR in model.__dict__ or not uses_lora_fold():
        return
    model.__dict__[_FOLDED_ATTR] = True
    if folded := _fold_layers(composite):
        # The steps the stash and the layer graphs measure start from here.
        torch.cuda.reset_peak_memory_stats()
        if is_global_main_process():
            logger.info(
                f"Laid out {folded} q, k, v, o, gate, up and down base weights of the decoder layers to fold their "
                "LoRA B products into their GEMMs; HALO_LORA_FOLD=0 keeps them apart."
            )


def _park_frozen_weights(composite: nn.Module) -> None:
    """Park, once, the frozen weights of the composite's vision modules, which a text-only training run never reads,
    and of its input embedding, in a single-rank run: another rank's collectives would read them through the host."""
    model = composite.model
    if _PARKED_ATTR in model.__dict__ or not uses_weight_parking() or is_multi_rank_run():
        return
    vision = _vision_parameters(model)
    park_weights(composite, [*vision, *_input_embedding_weights(model)])
    model.__dict__[_PARKED_ATTR] = any(is_parked(p) for p in vision)
    _park_normed_rows(model.get_input_embeddings())


def _takes_normed_rows(embedding: nn.Module) -> bool:
    """Whether ``embedding`` is upstream's normed embedding over a parked weight, its norm the hook-free weightless
    ``MuseGlimmerRMSNorm``, so each token's normed row is a function of the weight's row alone."""
    norm = getattr(embedding, "embed_norm", None)
    return (
        type(embedding) is glimmer.MuseGlimmerTextNormedEmbedding
        and embedding.max_norm is None
        and is_parked(embedding.weight)
        and type(norm) is glimmer.MuseGlimmerRMSNorm
        and not norm.with_scale
        and not _has_hooks(norm)
        and not _has_global_hooks()
    )


def _park_normed_rows(embedding: nn.Module) -> None:
    """Park the normed rows of a parked normed embedding with Halo's kernels on, so a call of 16 tokens or more reads
    each token's normed row and runs no norm: seven launches fewer at the head of each step, whose host time the step
    waits on. Each row is made in a chunk of 4,096 rows by the norm itself; a check that some rows read back as a call
    of 16, 1,000 and 4,133 tokens normalizes them leaves the rows unused where any differs by a bit. The peak memory
    statistics restart after, as parking's do."""
    if not uses_muse_glimmer_kernels() or not _takes_normed_rows(embedding):
        return
    weight, norm = embedding.weight, embedding.embed_norm
    rows = park_row_map(weight, norm, _NORMED_CHUNK_ROWS)
    generator = torch.Generator(device=weight.device).manual_seed(0)
    differs = None
    for tokens in (_NORMED_MIN_TOKENS, 1000, _NORMED_CHUNK_ROWS + 37):
        ids = torch.randint(weight.shape[0], (1, tokens), device=weight.device, generator=generator)
        with torch.no_grad():
            if differs is None and not torch.equal(lookup_rows(rows, ids), norm(lookup_rows(weight, ids))):
                differs = tokens
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if differs is not None:
        if is_global_main_process():
            logger.warning(f"The normed embedding rows differ from the norm's own on {differs} tokens: unused.")
        return
    embedding.__dict__[_NORMED_ATTR] = (rows, weight.data_ptr(), norm.eps)
    if is_global_main_process():
        logger.info(
            f"Parked the input embedding's normed rows ({rows.nbytes / 2**30:.2f} GiB) in pinned host memory: a call of "
            f"{_NORMED_MIN_TOKENS} tokens or more reads them and runs no norm."
        )


def _normed_embedding_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    """Upstream's, reading each distinct token's row of a parked weight from the host once: its normed row (see
    :func:`_park_normed_rows`) for a call of 16 tokens or more, while the weight and the norm are those it was made
    for."""
    if not is_parked(self.weight) or self.max_norm is not None:
        return UPSTREAM_NORMED_EMBEDDING_FORWARD(self, input_ids)
    normed = self.__dict__.get(_NORMED_ATTR)
    if (
        normed is not None
        and uses_muse_glimmer_kernels()
        and input_ids.numel() >= _NORMED_MIN_TOKENS
        and normed[1:] == (self.weight.data_ptr(), self.embed_norm.eps)
        and _takes_normed_rows(self)
    ):
        return lookup_rows(normed[0], input_ids)
    return self.embed_norm(lookup_rows(self.weight, input_ids))


def _rotary_forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's tables, from one kernel (:func:`rotary_tables`) where upstream's default rope makes them with Halo's
    kernels on: one launch in place of nine at the head of each step, whose host time the step waits on."""
    if self.rope_type != "default" or type(self.attention_scaling) is not float or not uses_muse_glimmer_kernels():
        return UPSTREAM_ROTARY_FORWARD(self, x, position_ids)
    inv_freq = self.inv_freq.to(device=x.device, dtype=torch.float)
    if not takes_rotary_tables(position_ids, inv_freq, x.dtype):
        return UPSTREAM_ROTARY_FORWARD(self, x, position_ids)
    return rotary_tables(position_ids, inv_freq, self.attention_scaling, x.dtype)


def _get_image_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor, **kwargs):
    """Upstream's, its vision weights brought back to the device first where they were parked."""
    if self.__dict__.get(_PARKED_ATTR):
        restore_weights(_vision_parameters(self), "a call asked for image features")
        self.__dict__[_PARKED_ATTR] = False
    return UPSTREAM_GET_IMAGE_FEATURES(self, pixel_values, image_grid_thw, **kwargs)


def _takes_fused_head(model: nn.Module, labels: torch.Tensor | None, logits_to_keep) -> bool:
    """Whether a composite call takes its loss on ``softcapped_head_cross_entropy_sum``: a training call with labels
    that keeps every logit and the composite's own loss, over a frozen, hook-free, bias-free ``nn.Linear`` head on CUDA
    in bf16 or fp32 as wide as the vocabulary, under no autocast but the head's dtype."""
    head, text = model.lm_head, model.config.text_config
    weight = head.weight
    return (
        labels is not None
        and model.training
        and torch.is_grad_enabled()
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and uses_muse_glimmer_kernels()
        and uses_fused_head()
        and model.loss_function is _causal_lm_loss
        and type(head) is nn.Linear
        and head.bias is None
        and head.out_features == text.vocab_size
        and type(weight) is nn.Parameter
        and not weight.requires_grad
        and weight.is_cuda
        and weight.dtype in _FUSED_HEAD_DTYPES
        and not _has_hooks(head)
        and not _has_global_hooks()
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == weight.dtype)
        and text.output_multiplier is not None
        and bool(text.final_logit_softcapping)
    )


def _flash_mask_mapping(
    text_config, attention_mask: torch.Tensor | None, cache, tokens: torch.Size | None, hides: bool | None = None
) -> dict | None:
    """With Halo's kernels on, the masks upstream's text model builds for a call with no cache under a flash backend,
    handed no mask or a mask of its ``tokens`` shape that hides none of them: no mask for any layer type. Handed in,
    they spare the text model building each mask type, each a host read whose answer a flash backend's mask ignores:
    without a mask the check for packed rows, with one whether it hides a token, which this call reads once unless
    ``hides`` holds the answer the caller read. ``None`` for any other call."""
    if (
        not uses_muse_glimmer_kernels()
        or cache is not None
        or not getattr(text_config, "is_causal", True)
        or getattr(text_config, "sliding_window", None) is None
        or ALL_MASK_ATTENTION_FUNCTIONS.get(text_config._attn_implementation) is not flash_attention_mask
    ):
        return None
    if attention_mask is not None and not (
        type(attention_mask) is torch.Tensor
        and attention_mask.shape == tokens
        and (bool(attention_mask.all()) if hides is None else not hides)
    ):
        return None
    return dict.fromkeys(text_config.layer_types)


@can_return_tuple
@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _composite_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs: dict | None = None,
    **kwargs,
):
    """Upstream's forward, where a training call without images parks the frozen weights first, one that
    :func:`_takes_fused_head` takes its loss on the fused head, returning no logits but their token accuracy, and the
    text model takes :func:`_flash_mask_mapping`'s masks where they apply."""
    if pixel_values is None and pixel_values_videos is None and self.training and torch.is_grad_enabled():
        # Parked first, so the fold's relay packs the weights left on the device into the memory parking gave back.
        _park_frozen_weights(self)
        _fold_frozen_weights(self)
    tokens = input_ids.shape if input_ids is not None else None if inputs_embeds is None else inputs_embeds.shape[:2]
    fused = _takes_fused_head(self, labels, logits_to_keep)
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    targets = rows = hides = None
    if fused and takes_shifted_head_rows(labels, kwargs.get("shift_labels"), self.lm_head.weight.device):
        # One kernel shifts the labels, orders the rows the head projects and counts the mask's zeros, and the host
        # reads both counts at once, before the layers run, where the device has little queued to finish first.
        reads_mask = (
            type(attention_mask) is torch.Tensor
            and attention_mask.shape == labels.shape
            and attention_mask.dtype == torch.long
            and attention_mask.device == labels.device
            and attention_mask.is_contiguous()
        )
        targets, rows, hides = resolve_shifted_head_rows(labels, ignore_index, attention_mask if reads_mask else None)
    masks = _flash_mask_mapping(self.model.language_model.config, attention_mask, cache, tokens, hides)
    inputs = {
        "input_ids": input_ids,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "pixel_values_videos": pixel_values_videos,
        "video_grid_thw": video_grid_thw,
        "attention_mask": attention_mask if masks is None else masks,
        "position_ids": position_ids,
        "cache": cache,
        "inputs_embeds": inputs_embeds,
        "use_cache": use_cache,
        "mm_encoder_outputs": mm_encoder_outputs,
    }
    if not fused:
        return UPSTREAM_COMPOSITE_FORWARD(self, **inputs, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
    weight, text = self.lm_head.weight, self.config.text_config
    if targets is None:
        targets = _shifted_targets(labels, kwargs.get("shift_labels"), ignore_index, weight.device)
        # Read on the host before the layers run, where the device has little queued to finish first.
        rows = resolve_head_rows(targets, ignore_index)
    outputs = self.model(**inputs, **kwargs)
    hidden = outputs.last_hidden_state
    fields = {
        "cache": outputs.cache,
        "hidden_states": outputs.hidden_states,
        "attentions": outputs.attentions,
        "image_outputs": outputs.image_outputs,
        "video_outputs": outputs.video_outputs,
    }
    if type(hidden) is not torch.Tensor or hidden.dtype != weight.dtype or hidden.device != weight.device:
        # Upstream's head, over hidden states the fused head does not take.
        logits = MuseHeadTransform.transform(self.config).scale_logits(self.lm_head(hidden))
        loss = self.loss_function(logits, labels, text.vocab_size, **kwargs)
        return glimmer.MuseGlimmerCausalLMOutputWithPast(loss=loss, logits=logits, **fields)
    divisor = _loss_divisor(targets, ignore_index, kwargs.get("num_items_in_batch"))
    # The gradient the division below sends the sum, as its backward computes it.
    grad_scale = torch.ones((), device=hidden.device, dtype=torch.float32) / divisor
    total, hits = softcapped_head_cross_entropy_sum(
        hidden, weight, targets, ignore_index, text.output_multiplier, text.final_logit_softcapping, grad_scale, rows
    )
    loss = total / divisor
    accuracy = hits.sum() / (targets != ignore_index).sum().clamp(min=1)
    return MuseGlimmerFusedHeadOutput(loss=loss, logits=None, token_accuracy=accuracy, **fields)


def _projection_key(module: nn.Module, x: torch.Tensor) -> tuple | None:
    """A LoRA linear on ``shared_input_linears`` as its adapter, scale, dropout rate and whether its kernels rebuild the
    dropout's mask, a hook-free ``nn.Linear`` as ``()``, anything else ``None``; ``x`` is the layer's input."""
    if type(module) is lora_layer.Linear and _lora_reason(module, x) is None:
        (name,) = module.active_adapters
        dropout = module.lora_dropout[name]
        p = dropout.p if type(dropout) is nn.Dropout and dropout.training else 0.0
        rows, rank = x.numel() // x.shape[-1], module.r[name]
        rebuilt = (
            0.0 < p < 1.0
            and uses_fused_dropout()
            and supports_fused_dropout(rows, module.in_features, rank, x.dtype, x.device)
        )
        return name, module.scaling[name], p, rebuilt
    if type(module) is nn.Linear and not _has_hooks(module):
        return ()
    return None


def _graph_key(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> tuple | None:
    """What a CUDA graph of the call holds fixed, or ``None`` where any part of the layer would leave the kernels, a
    hook would go unrun, attention would leave FA3's varlen call, the one graph-tested, or infer document bounds on the
    host, or Halo's kernels would rebuild some of its LoRA dropout masks and torch draw others: FA3's deterministic
    flag, the GLU combine, and each projection's adapter, scale, dropout rate and whether its mask is rebuilt."""
    if attention_mask is not None or cache is not None or not uses_muse_glimmer_kernels():
        return None
    attn, mlp = layer.self_attn, layer.mlp
    if type(attn) is not glimmer.MuseGlimmerTextAttention or type(mlp) is not glimmer.MuseGlimmerTextMLP:
        return None
    backend = attn.config._attn_implementation
    if backend != "flash_attention_3" or any(kwargs.get(name) is None for name in _VARLEN_KWARGS):
        return None
    if _has_hooks(attn, mlp, mlp.act_fn) or _has_global_hooks():
        return None
    if _layer_reason(layer, hidden_states, kwargs) or _attention_reason(
        attn, hidden_states, position_embeddings, kwargs
    ):
        return None
    modules = (
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.gate_proj,
        attn.o_proj,
        mlp.gate_proj,
        mlp.up_proj,
        mlp.down_proj,
    )
    projections = tuple(_projection_key(module, hidden_states) for module in modules)
    if None in projections:
        return None
    # Masks the kernels rebuild and masks torch's dropout draws in one graph would come from the same offsets.
    if len({key[3] for key in projections if key and key[2] > 0}) > 1:
        return None
    return flash_attention_deterministic(), _glu_combine(mlp), projections


_graphed_decoder_layer_forward = build_graphed_forward(_decoder_layer_forward, _graph_key)


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the decoder layer's, attention's and MLP's forwards with the kernel forwards that fall back
    to upstream's, give the composite the kernel loss (a loss set on a model instance still wins), the fused head and
    the vision modules' parking, and register their warm-up; a moved upstream signature raises."""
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
    loss_parameters = (
        "logits",
        "labels",
        "vocab_size",
        "num_items_in_batch",
        "ignore_index",
        "shift_labels",
        "kwargs",
    )
    verify_upstream_parameters(ForCausalLMLoss, loss_parameters, patch)
    composite_parameters = (
        "self",
        "input_ids",
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
        "attention_mask",
        "position_ids",
        "cache",
        "inputs_embeds",
        "labels",
        "use_cache",
        "logits_to_keep",
        "mm_encoder_outputs",
        "kwargs",
    )
    verify_upstream_parameters(glimmer.MuseGlimmerForConditionalGeneration.forward, composite_parameters, patch)
    image_parameters = ("self", "pixel_values", "image_grid_thw", "kwargs")
    verify_upstream_parameters(glimmer.MuseGlimmerModel.get_image_features, image_parameters, patch)
    verify_upstream_parameters(glimmer.MuseGlimmerTextNormedEmbedding.forward, ("self", "input_ids"), patch)
    verify_upstream_parameters(glimmer.MuseGlimmerTextRotaryEmbedding.forward, ("self", "x", "position_ids"), patch)
    for forward in (_graphed_decoder_layer_forward, _attention_forward, _mlp_forward):
        setattr(forward, _FORWARD_ATTR, True)
    patch_layer_forward(attention_cls, _attention_forward)
    patch_layer_forward(mlp_cls, _mlp_forward)
    patch_layer_forward(layer_cls, _graphed_decoder_layer_forward)
    # transformers' loss_function property returns a model's _loss_function where it has one.
    glimmer.MuseGlimmerForConditionalGeneration._loss_function = staticmethod(_causal_lm_loss)
    patch_layer_forward(glimmer.MuseGlimmerForConditionalGeneration, _composite_forward)
    glimmer.MuseGlimmerModel.get_image_features = _get_image_features
    patch_layer_forward(glimmer.MuseGlimmerTextNormedEmbedding, _normed_embedding_forward)
    patch_layer_forward(glimmer.MuseGlimmerTextRotaryEmbedding, _rotary_forward)
    register_kernel_warmup(warm_muse_glimmer_kernels)
