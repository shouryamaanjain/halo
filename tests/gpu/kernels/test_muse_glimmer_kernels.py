#!/usr/bin/env python
"""Muse Glimmer's decoder-layer kernels against what they replace: each LoRA projection against PEFT's eager linear and
an fp64 one on the mask PEFT's dropout drew, linears on one input in one call against each alone, a gate and up pair,
q, k and v beside a frozen gate and a lone projection with their LoRA B products folded into their GEMMs against them
unfolded, and writing their adapters' gradients into given views against returning their own, a LoRA linear on a SiLU
GLU taking its gradients from the GLU's inputs against the combine and the linear, the norm, the next norm and the
attention's sigmoid gate written into a wider buffer against each written alone, the tiny text model with the kernels
on and off under LoRA dropout, folded with the GLU from up's GEMM against the combine's kernel and with its down
projections on the GLU's inputs against them on its output, both checkpointing modes and an adapted gate beside a
dropping attention, a hooked module left to upstream's forward, nothing compiling after the warm-up, and the composite
handing its text model under a flash backend the masks upstream would build, without building them, on the fused head
reading its mask in the read of its targets' count. The rotary tables match upstream's bit for bit."""

import contextlib
import copy
import dataclasses
import itertools
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import layer as lora_layer
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels import dropout_mask, fused_glu, gated_attention, projection_gemm, sandwich_norm, triton_launch
from halo.kernels import lora_linear as lora_kernels
from halo.kernels.dropout_mask import (
    draw_dropout,
    drawing_into_graph,
    fill_draw_buffer,
    finish_graph_draws,
    storing_dropout_bits,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_linear import LinearWeights, shared_input_linears, shared_input_silu_glu
from halo.kernels.projection_gemm import QuackTile
from halo.models.families import muse_glimmer as family
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_MUSE_GLIMMER_KERNELS"
# A LoRA output or gradient holds under this or ``PEFT_ERROR_RATIO`` times PEFT's own error against fp64, whichever is
# larger.
FLOORS = {torch.float32: 1e-6, torch.bfloat16: 4e-3, torch.float16: 5e-4}
PEFT_ERROR_RATIO = 1.5
# (tokens, in_features, out_features): a row count and widths off every tile, and one row.
LORA_SHAPES = ((300, 1000, 520), (1, 264, 136))
# Under, at and over the rank one dropout tile holds whole.
RANKS = (8, 64, 128)
DROPOUT = 0.05
# The benchmark row's targets: every attention and MLP projection but the attention's gate, a plain frozen linear.
TARGETS = r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
# Every projection, the attention's gate too, as a list of names adapts them.
ALL_TARGETS = r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))"
MODEL_FP32_TOL = 1e-4
# What upstream's bf16 forward loses against its fp32 one, times this, bounds the kernels' bf16 forward.
MODEL_BF16_ERROR_RATIO = 1.5
_KERNELS = (
    sandwich_norm._sandwich_fwd_kernel,
    sandwich_norm._sandwich_bwd_kernel,
    gated_attention._qk_norm_rope_fwd_kernel,
    gated_attention._qk_norm_rope_bwd_kernel,
    gated_attention._sigmoid_gate_fwd_kernel,
    gated_attention._sigmoid_gate_bwd_kernel,
    lora_kernels._masked_low_rank_kernel,
    lora_kernels._dropout_down_kernel,
    lora_kernels._dropout_grad_kernel,
    lora_kernels._glu_dropout_grad_kernel,
    lora_kernels._sum_splits_kernel,
    lora_kernels._fold_b_copy_kernel,
    gated_attention._rotary_tables_kernel,
    fused_glu._glu_fwd_kernel,
    fused_glu._glu_bwd_kernel,
)
_ENTRY_POINTS = ("sandwich_norm", "sandwich_residual", "qk_norm_rope", "sigmoid_gate", "shared_input_linears")


@contextlib.contextmanager
def knob(value: str):
    with mock.patch.dict(os.environ, {KNOB: value}):
        yield


@contextlib.contextmanager
def counting_kernel_calls():
    """The calls of each kernel entry point the family's forwards reach, by name."""
    with contextlib.ExitStack() as stack:
        calls = {
            name: stack.enter_context(mock.patch.object(family, name, wraps=getattr(family, name)))
            for name in _ENTRY_POINTS
        }
        yield calls


def _peft_lora(in_features: int, out_features: int, rank: int, dropout: float, dtype: torch.dtype) -> nn.Module:
    torch.manual_seed(in_features + rank)
    holder = nn.Module()
    holder.proj = nn.Linear(in_features, out_features, bias=False)
    config = LoraConfig(target_modules=["proj"], r=rank, lora_alpha=2 * rank, lora_dropout=dropout)
    lora = get_peft_model(holder, config).base_model.model.proj
    nn.init.normal_(lora.lora_B["default"].weight, std=0.02)
    return lora.to("cuda", dtype).train()


def _lora_vjp(fn, x, cotangent, weights, seed: int = 5):
    """Output, input and adapter gradients of ``fn`` from one generator state, and the state it leaves."""
    for weight in weights:
        weight.grad = None
    x = x.detach().clone().requires_grad_()
    torch.cuda.manual_seed(seed)
    out = fn(x)
    out.backward(cotangent)
    return (out.detach(), x.grad, weights[1].grad, weights[2].grad), torch.cuda.get_rng_state()


def _fp64_lora_vjp(x, cotangent, weights, keep, scaling: float, dropout: float):
    x = x.double().requires_grad_()
    weight, lora_a, lora_b = (w.detach().double().requires_grad_() for w in weights)
    dropped = x * keep / (1 - dropout)
    out = x @ weight.t() + scaling * (dropped @ lora_a.t()) @ lora_b.t()
    out.backward(cotangent.double())
    return out.detach(), x.grad, lora_a.grad, lora_b.grad


def _lora_case(
    tokens: int,
    in_features: int,
    out_features: int,
    rank: int,
    dropout: float,
    dtype: torch.dtype,
    kernel_seed: int = 5,
):
    """The kernels', PEFT's and the fp64 results of one projection, and whether both left the generator alike; the
    kernels draw their mask from ``kernel_seed``, PEFT's from 5."""
    lora = _peft_lora(in_features, out_features, rank, dropout, dtype)
    weights = (lora.base_layer.weight, lora.lora_A["default"].weight, lora.lora_B["default"].weight)
    scaling = lora.scaling["default"]
    generator = torch.Generator(device="cuda").manual_seed(tokens + rank)
    x = torch.randn(tokens, in_features, generator=generator, device="cuda").to(dtype)
    cotangent = torch.randn(tokens, out_features, generator=generator, device="cuda").to(dtype)
    drawn = []
    lora.lora_dropout["default"].register_forward_hook(lambda module, inputs, out: drawn.append(out != 0))
    peft, peft_state = _lora_vjp(lora, x, cotangent, weights)
    linear = LinearWeights(*weights, scaling, dropout)
    fused, fused_state = _lora_vjp(
        lambda t: shared_input_linears(t, [linear])[0][0], x, cotangent, weights, kernel_seed
    )
    keep = drawn[0] if dropout else torch.ones_like(x, dtype=torch.bool)
    reference = _fp64_lora_vjp(x, cotangent, weights, keep, scaling, dropout)
    return fused, peft, reference, torch.equal(fused_state, peft_state)


def _lora_errors(candidate, peft, reference, dtype: torch.dtype) -> list[str]:
    misses = []
    for name, got, ours, exact in zip(("out", "dx", "dA", "dB"), candidate, peft, reference, strict=True):
        error, bound = fro_rel_err(got, exact), max(FLOORS[dtype], PEFT_ERROR_RATIO * fro_rel_err(ours, exact))
        if error > bound:
            misses.append(f"{name} {error:.2e} > {bound:.2e}")
    return misses


def test_lora_linear_matches_peft(dtype: torch.dtype, rank: int, dropout: float):
    """The dropout draws PEFT's mask from the same generator state, and every result is as close to fp64 as PEFT's."""
    for shape in LORA_SHAPES:
        fused, peft, reference, same_state = _lora_case(*shape, rank, dropout, dtype)
        assert same_state, f"{shape}: the dropout left the generator elsewhere than PEFT's"
        misses = _lora_errors(fused, peft, reference, dtype)
        assert not misses, f"{shape}: {', '.join(misses)}"


def test_a_wrong_mask_fails_the_bound():
    """Negative control: the kernels' gradients on another draw of the mask miss the bound the comparison holds."""
    other, peft, reference, _ = _lora_case(300, 1000, 520, 64, DROPOUT, torch.bfloat16, kernel_seed=6)
    assert _lora_errors(other, peft, reference, torch.bfloat16)


class _CountingProducts(TorchDispatchMode):
    """Counts the matrix products dispatched inside."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket in (torch.ops.aten.mm, torch.ops.aten.addmm, torch.ops.aten.addmm_):
            self.count += 1
        return func(*args, **(kwargs or {}))


def test_a_known_output_skips_the_projection_and_keeps_the_gradients(fused: bool):
    """Given the output its first call made, a second call from the same generator state returns it without the base
    and up products, draws the same mask and backpropagates the same gradients bit for bit; given the low-rank
    activation too, it runs no product at all, and with the fused dropout no kernel either. An output or activation of
    another shape raises."""
    lora = _peft_lora(1000, 520, 64, DROPOUT, torch.bfloat16)
    weights = (lora.base_layer.weight, lora.lora_A["default"].weight, lora.lora_B["default"].weight)
    scaling = lora.scaling["default"]
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(300, 1000, generator=generator, device="cuda").to(torch.bfloat16)
    cotangent = torch.randn(300, 520, generator=generator, device="cuda").to(torch.bfloat16)
    made = {}

    def call(t, **given):
        (out,), (made["low_rank"],) = shared_input_linears(
            t, [LinearWeights(*weights, scaling, DROPOUT)], [given.get("known")], [given.get("known_low_rank")]
        )
        return out

    with mock.patch.dict(os.environ, {"HALO_LORA_FUSED_DROPOUT": "1" if fused else "0"}):
        plain, plain_state = _lora_vjp(call, x, cotangent, weights)
        known, low_rank = plain[0].clone(), made["low_rank"].clone()
        for given in ({"known": known}, {"known_low_rank": low_rank}, {"known": known, "known_low_rank": low_rank}):
            taken, taken_state = _lora_vjp(lambda t, given=given: call(t, **given), x, cotangent, weights)
            assert taken[0].data_ptr() == known.data_ptr() or "known" not in given, "the call computed its output"
            for name, got, want in zip(("out", "dx", "dA", "dB"), taken, plain, strict=True):
                assert torch.equal(got, want), f"{sorted(given)}: {name} differs from the call that computed it"
            assert torch.equal(made["low_rank"], low_rank), f"{sorted(given)}: another low-rank activation"
            assert torch.equal(taken_state, plain_state), f"{sorted(given)}: the generator was left elsewhere"
        products = []
        for given in ({}, {"known": known}, {"known": known, "known_low_rank": low_rank}):
            with _CountingProducts() as counting:
                call(x, **given)
            products.append(counting.count)
        # The fused dropout makes the low-rank activation in a kernel of its own; torch's takes a product.
        want = [2, 0, 0] if fused else [3, 1, 0]
        assert products == want, f"products with nothing, the output, both given: {products}"
        for given in ({"known": known[:-1]}, {"known_low_rank": low_rank[:, :-1]}):
            try:
                call(x, **given)
            except ValueError:
                continue
            raise AssertionError(f"{sorted(given)} of another shape went through")


def _frozen(x: torch.Tensor, weight: torch.Tensor, known: torch.Tensor | None = None) -> torch.Tensor:
    return shared_input_linears(x, [LinearWeights(weight)], [known])[0][0]


def test_a_frozen_linear_runs_the_product_f_linear_runs():
    """Its output and input gradient are ``F.linear``'s bit for bit. Given its output, a call returns it without a
    product and backpropagates the same gradient; either way it saves nothing for its backward, so a checkpoint's
    recompute given the output saves what the forward saved. An output of another shape raises."""
    generator = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(3, 100, 264, generator=generator, device="cuda").to(torch.bfloat16)
    weight = torch.randn(136, 264, generator=generator, device="cuda").to(torch.bfloat16)
    cotangent = torch.randn(3, 100, 136, generator=generator, device="cuda").to(torch.bfloat16)
    known = torch.nn.functional.linear(x, weight)
    results, products, saved = [], [], []
    calls = (
        lambda t: torch.nn.functional.linear(t, weight),
        lambda t: _frozen(t, weight),
        lambda t: _frozen(t, weight, known),
    )
    for index, linear in enumerate(calls):
        t = x.clone().requires_grad_()
        with (
            _CountingProducts() as counting,
            torch.autograd.graph.saved_tensors_hooks(
                lambda packed: saved.append(index) or packed, lambda packed: packed
            ),
        ):
            out = linear(t)
        products.append(counting.count)
        out.backward(cotangent)
        results.append((out, t.grad))
    (want, want_dx), (got, got_dx), (taken, taken_dx) = results
    assert torch.equal(got, want) and torch.equal(got_dx, want_dx), "the frozen linear differs from F.linear"
    assert taken.data_ptr() == known.data_ptr() and torch.equal(taken_dx, want_dx), "the known call differs"
    assert products == [1, 1, 0], f"matrix products of F.linear, the frozen linear and it given its output: {products}"
    # F.linear saves its weight; the frozen linear holds it, and saves nothing either way.
    assert saved == [0], f"the calls that saved a tensor for their backward, by index: {saved}"
    try:
        _frozen(x, weight, known[:, :-1])
    except ValueError:
        return
    raise AssertionError("an output of another shape went through")


class _CountingAdds(TorchDispatchMode):
    """Counts the elementwise additions dispatched inside, the autograd engine's sums of gradients among them."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket in (torch.ops.aten.add, torch.ops.aten.add_):
            self.count += 1
        return func(*args, **(kwargs or {}))


def _shared_input_run(linears: list[LinearWeights], x: torch.Tensor, cotangents: list[torch.Tensor], together: bool):
    """Outputs, low-rank activations, the input's gradient, every adapter gradient, the generator state after and the
    additions the backward dispatched, of ``linears`` on ``x`` in one call or each in its own."""
    x = x.detach().clone().requires_grad_()
    adapters = [w for linear in linears for w in (linear.lora_a, linear.lora_b) if w is not None]
    for weight in adapters:
        weight.grad = None
    torch.cuda.manual_seed(5)
    if together:
        outs, low_ranks = shared_input_linears(x, linears)
    else:
        results = [shared_input_linears(x, [linear]) for linear in linears]
        outs, low_ranks = [out for (out,), _ in results], [low_rank for _, (low_rank,) in results]
    state = torch.cuda.get_rng_state()
    with _CountingAdds() as adds:
        torch.autograd.backward(outs, cotangents)
    return outs, low_ranks, x.grad, [w.grad for w in adapters], state, adds.count


def test_linears_on_one_input_match_each_alone(fused: bool):
    """Four LoRA linears of other widths and ranks, two of one rank, whose dropout's forward and backward then each run
    in one launch, and a frozen one on one input, in one call, draw the masks the calls of each alone draw in that
    order and leave the generator where they do. Each output, low-rank activation and adapter gradient equals theirs
    bit for bit, the backward on the tiles of one adapter, and the input's gradient sums theirs, to bf16 rounding, in
    one buffer: the backward adds nothing elementwise where the fused dropout runs, while the calls alone add their
    gradients."""
    generator = torch.Generator(device="cuda").manual_seed(13)
    linears = []
    for out_features, rank in ((520, 64), (136, 8), (264, 64), (136, 128)):
        lora = _peft_lora(1000, out_features, rank, DROPOUT, torch.bfloat16)
        weights = (lora.base_layer.weight, lora.lora_A["default"].weight, lora.lora_B["default"].weight)
        # _peft_lora seeds by rank, so the two of rank 64 would share an A.
        weights[1].data.normal_(std=0.03, generator=generator)
        linears.append(LinearWeights(*weights, lora.scaling["default"], DROPOUT))
    linears.append(LinearWeights(torch.randn(264, 1000, generator=generator, device="cuda").to(torch.bfloat16) / 32))
    x = torch.randn(300, 1000, generator=generator, device="cuda").to(torch.bfloat16)
    cotangents = [
        torch.randn(300, linear.weight.shape[0], generator=generator, device="cuda").to(torch.bfloat16)
        for linear in linears
    ]
    one_adapter = lora_kernels._grad_launch
    # A launch of several adapters takes other tiles, which split A's gradient sums over the rows elsewhere.
    with (
        mock.patch.dict(os.environ, {"HALO_LORA_FUSED_DROPOUT": "1" if fused else "0"}),
        mock.patch.object(lora_kernels, "_grad_launch", lambda m, k, adapters, stored: one_adapter(m, k, 1, stored)),
    ):
        alone = _shared_input_run(linears, x, cotangents, together=False)
        with mock.patch.object(lora_kernels, "launch", wraps=lora_kernels.launch) as launches:
            together = _shared_input_run(linears, x, cotangents, together=True)
    for name, index in (("output", 0), ("low-rank activation", 1), ("adapter gradient", 3)):
        pairs = [(got, want) for got, want in zip(together[index], alone[index], strict=True) if want is not None]
        assert pairs and all(torch.equal(got, want) for got, want in pairs), f"an {name} differs from the calls alone"
    assert torch.equal(together[4], alone[4]), "the generator was left elsewhere than by the calls alone"
    # Two roundings of bf16's 8-bit significand: the one call's sum rounds in other places than autograd's.
    assert (error := fro_rel_err(together[2], alone[2])) < 2**-7, f"input gradient {error:.2e} from the calls alone"
    assert alone[5] >= len(linears) - 1, f"the calls alone summed their input gradients in {alone[5]} additions"
    if fused:
        assert together[5] == 0, f"one call's backward ran {together[5]} elementwise additions"
        for kernel, kind in (
            (lora_kernels._dropout_down_kernel, "forward"),
            (lora_kernels._dropout_grad_kernel, "backward"),
        ):
            runs = sum(call.args[0] is kernel for call in launches.call_args_list)
            assert runs == 3, f"the dropout's {kind} ran {runs} launches for adapters of three ranks"


def _tiny_model(
    dtype: torch.dtype,
    dropout: float = DROPOUT,
    targets: str = TARGETS,
    attention_dropout: float = 0.0,
    hidden_activation: str = "silu",
) -> nn.Module:
    torch.manual_seed(0)
    config = MuseGlimmerTextConfig(
        **{
            **TINY_MUSE_GLIMMER_TEXT_CONFIG,
            "attention_dropout": attention_dropout,
            "hidden_activation": hidden_activation,
        }
    )
    config._attn_implementation = "sdpa"
    model = glimmer.MuseGlimmerTextModel(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "layernorm" in name:
                parameter.normal_(std=0.1)
    model = get_peft_model(model, LoraConfig(target_modules=targets, r=8, lora_alpha=16, lora_dropout=dropout))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    return model.to("cuda", dtype).train()


def _model_run(model: nn.Module, mode: str, tokens: torch.Tensor, seed: int = 1):
    """Loss, last hidden states and gradients of one step from a fixed generator state."""
    target = torch.randn(*tokens.shape, model.config.hidden_size, generator=torch.Generator().manual_seed(2))
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with knob(mode):
        out = model(input_ids=tokens, use_cache=False).last_hidden_state
        loss = (out.float() * target.cuda()).mean()
        loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), out.detach(), grads


def _worst(candidate, reference) -> float:
    loss, out, grads = candidate
    ref_loss, ref_out, ref_grads = reference
    assert grads.keys() == ref_grads.keys() and grads
    pairs = [(loss, ref_loss), (out, ref_out), *((grads[n], ref_grads[n]) for n in grads)]
    return max(fro_rel_err(a, b) for a, b in pairs if b.norm() > 0)


def _tokens(length: int) -> torch.Tensor:
    vocab = TINY_MUSE_GLIMMER_TEXT_CONFIG["vocab_size"]
    return torch.randint(vocab, (1, length), generator=torch.Generator().manual_seed(length)).cuda()


def test_model_matches_upstream_in_fp32(model):
    tokens = _tokens(70)
    with counting_kernel_calls() as calls:
        fused = _model_run(model, "1", tokens)
    assert all(calls[name].called for name in _ENTRY_POINTS), {name: c.call_count for name, c in calls.items()}
    upstream = _model_run(model, "0", tokens)
    assert (worst := _worst(fused, upstream)) < MODEL_FP32_TOL, f"{worst:.2e}"
    # Negative control: other dropout masks move the step far past the tolerance.
    assert _worst(_model_run(model, "1", tokens, seed=2), upstream) > 10 * MODEL_FP32_TOL


def test_checkpointing_matches_the_plain_backward(model, reentrant: bool):
    tokens = _tokens(70)
    plain = _model_run(model, "1", tokens)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    try:
        checkpointed = _model_run(model, "1", tokens)
    finally:
        model.base_model.model.gradient_checkpointing_disable()
    assert (worst := _worst(checkpointed, plain)) < MODEL_FP32_TOL, f"reentrant={reentrant}: {worst:.2e}"


def test_an_adapted_gate_draws_after_the_attention():
    """An attention gate under an adapter whose dropout draws, beside an attention whose dropout draws too, draws its
    mask after the attention's, as upstream's does, so the step matches upstream's."""
    model = _tiny_model(torch.float32, targets=ALL_TARGETS, attention_dropout=0.1)
    assert type(model.base_model.model.layers[0].self_attn.gate_proj) is lora_layer.Linear
    tokens = _tokens(70)
    with counting_kernel_calls() as calls:
        fused = _model_run(model, "1", tokens)
    assert all(calls[name].called for name in _ENTRY_POINTS), {name: c.call_count for name, c in calls.items()}
    assert (worst := _worst(fused, _model_run(model, "0", tokens))) < MODEL_FP32_TOL, f"{worst:.2e}"


def test_model_in_bf16_is_no_worse_than_upstream():
    """Without dropout, so the bf16 and fp32 steps see one input."""
    model = _tiny_model(torch.float32, dropout=0.0)
    tokens = _tokens(70)
    reference = _model_run(model, "0", tokens)
    model = model.to(torch.bfloat16)
    fused, upstream = _model_run(model, "1", tokens), _model_run(model, "0", tokens)
    bound = MODEL_BF16_ERROR_RATIO * _worst(upstream, reference)
    assert (worst := _worst(fused, reference)) <= bound, f"{worst:.2e} > {bound:.2e}"


def _same_step(candidate, reference) -> bool:
    loss, out, grads = candidate
    ref_loss, ref_out, ref_grads = reference
    assert grads.keys() == ref_grads.keys() and grads
    return (
        torch.equal(loss, ref_loss)
        and torch.equal(out, ref_out)
        and all(torch.equal(grads[n], ref_grads[n]) for n in grads)
    )


def test_the_folded_mlp_takes_its_glu_from_ups_gemm():
    """A bf16 step of the folded tiny model under checkpointing, on tables that name a QuACK tile for up's product,
    takes each layer's SiLU GLU from up's GEMM in its forward and its recompute, and gives the step whose GLU the
    combine's kernel makes from the same tile's product bit for bit. A model whose GLU is tanh-GELU takes none."""
    config = TINY_MUSE_GLIMMER_TEXT_CONFIG
    layers = config["num_hidden_layers"]
    # Up's folded GEMM reads the input and its own low-rank columns, rank 8.
    tile, key = QuackTile(256, 208), (config["intermediate_size"], config["hidden_size"] + 8)
    tables = {"_TABLE": {**projection_gemm._TABLE, (*key, False): ((1, tile),)}, "_GLU_TABLE": {key: ((1, tile),)}}
    tokens = _tokens(70)
    for activation, written in (("silu", 2 * layers), ("gelu_pytorch_tanh", 0)):
        model = _tiny_model(torch.bfloat16, hidden_activation=activation)
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert family._fold_layers(model) == 7 * layers, "the fold laid out fewer than each layer's seven projections"
        with (
            mock.patch.multiple(projection_gemm, **tables),
            mock.patch.object(projection_gemm, "_silu_glu_gemm", wraps=projection_gemm._silu_glu_gemm) as glu,
        ):
            fused = _model_run(model, "1", tokens)
            assert glu.call_count == written, f"{activation}: {glu.call_count} GLUs from up's GEMM, not {written}"
            with mock.patch.object(projection_gemm, "_GLU_TABLE", {}):
                plain = _model_run(model, "1", tokens)
        assert _same_step(fused, plain), f"{activation}: the step differs with the GLU from up's GEMM"


def test_a_hooked_module_runs_upstream(model):
    """A hook on one layer's norm takes that layer, alone, off the sandwich kernels, and the step still matches."""
    tokens = _tokens(70)
    with counting_kernel_calls() as calls:
        _model_run(model, "1", tokens)
    unhooked = calls["sandwich_residual"].call_count
    handle = model.base_model.model.layers[0].input_layernorm.register_forward_hook(lambda *args: None)
    try:
        with counting_kernel_calls() as calls:
            hooked = _model_run(model, "1", tokens)
    finally:
        handle.remove()
    # Two sandwich residuals a layer.
    assert calls["sandwich_residual"].call_count == unhooked - 2
    assert (worst := _worst(hooked, _model_run(model, "0", tokens))) < MODEL_FP32_TOL, f"{worst:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _KERNELS)


def _clear_kernel_caches() -> None:
    for kernel in _KERNELS:
        kernel.device_caches.clear()
    triton_launch._compiled.clear()


def test_the_rotary_tables_match_upstreams_bit_for_bit():
    """The family's rotary forward hands back upstream's default-rope tables bit for bit, from the kernel: every
    position up to past the reference row's 131,072, a packed batch's restarting positions, tables in bf16 and fp32,
    and inverse frequencies held in fp32 or rounded to bf16 as a model cast to bf16 holds them. Positions that start
    off a 16-byte boundary take upstream's forward."""
    release = {"head_dim": 128, "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}}
    rope = glimmer.MuseGlimmerTextRotaryEmbedding(
        MuseGlimmerTextConfig(**{**TINY_MUSE_GLIMMER_TEXT_CONFIG, **release, "max_position_embeddings": 131072})
    ).to("cuda")
    positions = [
        torch.arange(140_000, device="cuda").view(1, -1),
        torch.randint(1024, (6, 1024), device="cuda"),
        torch.arange(37, device="cuda").view(1, -1),
    ]
    with knob("1"), mock.patch.object(family, "rotary_tables", wraps=family.rotary_tables) as kernel:
        for held in (torch.float32, torch.bfloat16):
            rope.inv_freq = rope.inv_freq.float().to(held)
            for dtype in (torch.bfloat16, torch.float32):
                x = torch.zeros(1, device="cuda", dtype=dtype)
                for position_ids in positions:
                    want = family.UPSTREAM_ROTARY_FORWARD(rope, x, position_ids)
                    got = family._rotary_forward(rope, x, position_ids)
                    assert all(g.shape == w.shape and torch.equal(g, w) for g, w in zip(got, want, strict=True)), (
                        f"tables differ for {tuple(position_ids.shape)} positions in {dtype} from {held} frequencies"
                    )
        assert kernel.call_count == 12, kernel.call_count
        offset = torch.arange(1025, device="cuda")[1:].view(1, -1)
        got = family._rotary_forward(rope, x, offset)
        assert kernel.call_count == 12, "positions off a 16-byte boundary reached the kernel"
        assert all(
            torch.equal(g, w) for g, w in zip(got, family.UPSTREAM_ROTARY_FORWARD(rope, x, offset), strict=True)
        )


def test_no_compile_after_the_warm_up():
    lengths = (1, 37, 512, 1000, 1500, 2100)
    model = _tiny_model(torch.bfloat16)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    _clear_kernel_caches()
    with knob("1"):
        family.warm_muse_glimmer_kernels(model)
    device = torch.cuda.current_device()
    cold = [kernel.fn.__name__ for kernel in _KERNELS if not kernel.device_caches[device][0]]
    assert not cold, f"the warm-up compiled nothing of {cold}"
    warm = _compiled_binaries()
    # Each step also inside storing_dropout_bits, as a layer graph captures it, whose checkpoint recomputes inside it.
    # Over 1,024 and over 2,048 tokens the dropout's launches take other tiles.
    for length in lengths:
        _model_run(model, "1", _tokens(length))
        with storing_dropout_bits():
            _model_run(model, "1", _tokens(length))
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    # The q, k, v, o, gate, up and down projections folded, laid out as a composite's first training forward lays them
    # out.
    assert family._fold_layers(model) == 7 * TINY_MUSE_GLIMMER_TEXT_CONFIG["num_hidden_layers"]
    for length in lengths:
        _model_run(model, "1", _tokens(length))
        with storing_dropout_bits():
            _model_run(model, "1", _tokens(length))
    assert _compiled_binaries() == warm, (
        f"{_compiled_binaries() - warm} binaries compiled for the fold after the warm-up"
    )


def test_the_warm_up_builds_each_folded_gemms_width():
    """The warm-up hands the projection GEMMs every width a folded GEMM reads: the hidden input's, the attention
    output's and the GLU's, each one to three ranks wider, so a fold compiles nothing in a step where the table names a
    kernel for those widths, as it does for the reference row's."""
    config = TINY_MUSE_GLIMMER_TEXT_CONFIG
    model = _tiny_model(torch.bfloat16)
    with knob("1"), mock.patch.object(family, "warm_projection_gemm_kernels") as warm:
        family.warm_muse_glimmer_kernels(model)
    widths = set().union(*(set(call.args[2]) for call in warm.call_args_list))
    inputs = (config["hidden_size"], config["num_attention_heads"] * config["head_dim"], config["intermediate_size"])
    # The tiny model's adapters are rank 8.
    want = {width + count * 8 for width in inputs for count in (1, 2, 3)}
    assert want <= widths, f"the warm-up left out {sorted(want - widths)}"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    model = _tiny_model(torch.bfloat16)
    _clear_kernel_caches()
    _model_run(model, "1", _tokens(37))
    assert _compiled_binaries() > 0


class _TextModelReached(Exception):
    """Raised by the text model's stand-in once it holds the masks the composite handed it."""


def test_a_flash_composite_call_builds_no_masks():
    """A composite call under a flash backend with no cache, handed no mask or one that hides no token, hands its text
    model no mask for any layer type, which upstream's builders return there for a row of two documents too, so the
    text model builds none; with the kernels off, under SDPA or given a mask that hides a token, it hands on what it
    was given."""
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).to("cuda", torch.bfloat16).train()
    text_config = model.model.language_model.config
    tokens = torch.randint(text_config.vocab_size, (1, 64), generator=torch.Generator().manual_seed(4)).cuda()
    positions = torch.cat([torch.arange(40), torch.arange(24)])[None].cuda()
    mask = torch.ones_like(tokens)
    padded = mask.clone()
    padded[:, -8:] = 0
    handed = []

    def reached(self, *args, attention_mask=None, **kwargs):
        handed.append(attention_mask)
        raise _TextModelReached

    implementation = text_config._attn_implementation
    try:
        for backend, kernels, given in (
            ("flash_attention_3", "1", None),
            ("flash_attention_3", "0", None),
            ("sdpa", "1", None),
            ("flash_attention_3", "1", mask),
            ("flash_attention_3", "1", padded),
        ):
            text_config._attn_implementation = backend
            with knob(kernels), mock.patch.object(glimmer.MuseGlimmerTextModel, "forward", reached):
                try:
                    model(input_ids=tokens, position_ids=positions, attention_mask=given, use_cache=False)
                except _TextModelReached:
                    continue
            raise AssertionError(f"the composite never reached its text model under {backend}, knob {kernels}")
        text_config._attn_implementation = "flash_attention_3"
        built = {
            "config": text_config,
            "inputs_embeds": model.model.get_input_embeddings()(tokens),
            "cache": None,
            "position_ids": positions,
        }
        upstream = [
            (
                create_causal_mask(**built, attention_mask=given),
                create_sliding_window_causal_mask(**built, attention_mask=given),
            )
            for given in (None, mask, padded)
        ]
    finally:
        text_config._attn_implementation = implementation
    assert handed[0] == dict.fromkeys(text_config.layer_types) and handed[3] == handed[0], handed
    assert handed[1] is None and handed[2] is None and handed[4] is padded, handed[1:]
    assert upstream[0] == (None, None) and upstream[1] == (None, None), upstream[:2]
    assert all(built_mask is not None for built_mask in upstream[2]), upstream[2]


def test_a_fused_head_call_reads_its_mask_with_its_targets():
    """A training call of the composite on its fused head under a flash backend learns whether its mask hides a token
    from the kernel that shifts its labels, in the host read of its targets' count, and reads the mask nowhere else: a
    mask of ones hands the text model no mask, one hiding a token hands it on."""
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).to("cuda", torch.bfloat16).train()
    model.lm_head.weight.requires_grad_(False)
    text_config = model.model.language_model.config
    tokens = torch.randint(text_config.vocab_size, (2, 64), generator=torch.Generator().manual_seed(5)).cuda()
    labels = tokens.clone()
    labels[:, :20] = LABEL_IGNORE_INDEX
    mask = torch.ones_like(tokens)
    padded = mask.clone()
    padded[1, -8:] = 0
    handed, reads, calls = [], [], []
    every = torch.Tensor.all

    def reached(self, *args, attention_mask=None, **kwargs):
        handed.append(attention_mask)
        raise _TextModelReached

    def counted(self, *args, **kwargs):
        if self is mask or self is padded:
            reads.append(self)
        return every(self, *args, **kwargs)

    implementation = text_config._attn_implementation
    text_config._attn_implementation = "flash_attention_3"
    try:
        for given in (mask, padded):
            with (
                knob("1"),
                mock.patch.object(glimmer.MuseGlimmerTextModel, "forward", reached),
                mock.patch.object(torch.Tensor, "all", counted),
                mock.patch.object(family, "resolve_shifted_head_rows", wraps=family.resolve_shifted_head_rows) as one,
                mock.patch.object(family, "resolve_head_rows", wraps=family.resolve_head_rows) as eager,
                contextlib.suppress(_TextModelReached),
            ):
                model(input_ids=tokens, attention_mask=given, labels=labels, use_cache=False)
            calls.append((one.call_count, eager.call_count))
    finally:
        text_config._attn_implementation = implementation
    assert calls == [(1, 0), (1, 0)], calls
    assert len(handed) == 2 and handed[0] == dict.fromkeys(text_config.layer_types) and handed[1] is padded, handed
    assert not reads, f"the composite read its mask {len(reads)} more times"


# (rows, in_features, the LoRA projections' out_features, rank) of folded projections, by the call that folds them:
# the tiny model's widths, on cuBLAS, and the reference row's, on the GEMM table's tiles, of the MLP's gate and up pair,
# the attention's q, k and v beside its frozen gate, whose out_features comes last, the attention's o and the MLP's
# down, which folds below 3,072 rows of its width.
FOLD_SHAPES = {
    "gate_up": ((96, 128, (256, 256), 8), (1024, 6656, (19968, 19968), 64)),
    "qkv": ((96, 128, (128, 64, 64, 128), 8), (1024, 6656, (4096, 256, 256, 4096), 64)),
    "o": ((96, 128, (256,), 8), (1024, 4096, (6656,), 64)),
    "down": ((96, 256, (128,), 8), (1024, 19968, (6656,), 64), (2048, 19968, (6656,), 64)),
}


def test_the_down_fold_stops_where_its_gemms_ran_slower():
    """At the reference row's widths the down projection folds below 3,072 rows and o at every row count to 8,192."""
    for kind, in_features in (("down", 19968), ("o", 4096)):
        _, folded, _, _ = _fold_linears(kind, 16, in_features, (6656,), 64)
        for rows in (1024, 2048, 3071, 3072, 4096, 6144):
            like = torch.empty(rows, in_features, device="cuda", dtype=torch.bfloat16)
            taken = lora_kernels.folded_input(like, folded) is not None
            assert taken == (kind == "o" or rows < 3072), f"{kind} on {rows} rows: fold taken {taken}"


def _fold_linears(kind: str, rows: int, in_features: int, outs: tuple[int, ...], rank: int):
    """The bf16 linears of a call ``kind`` names on one input, LoRA ones at scale 2 and q, k and v's frozen gate, and
    the same with the LoRA ones' base weights laid out for the fold, on the same adapters; an input and the outputs'
    cotangents."""
    generator = torch.Generator(device="cuda").manual_seed(rows + rank + len(outs))

    def randn(*shape, std: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator, device="cuda") * std).to(torch.bfloat16)

    def frozen(out_features: int) -> nn.Parameter:
        return nn.Parameter(randn(out_features, in_features, std=in_features**-0.5), requires_grad=False)

    adapted = outs[:-1] if kind == "qkv" else outs
    unfolded = [
        LinearWeights(
            frozen(out_features),
            nn.Parameter(randn(rank, in_features, std=0.03)),
            nn.Parameter(randn(out_features, rank, std=0.03)),
            2.0,
            DROPOUT,
        )
        for out_features in adapted
    ]
    if kind == "qkv":
        unfolded.append(LinearWeights(frozen(outs[-1])))
    weights = [
        nn.Parameter(linear.weight.detach().clone(), requires_grad=False) for linear in unfolded[: len(adapted)]
    ]
    lay_out = lora_kernels.fold_base_weights if kind == "gate_up" else lora_kernels.fold_trailing_weights
    assert lay_out(*weights, rank) if kind == "gate_up" else lay_out(weights, rank), "the fold refused the weights"
    folded = [dataclasses.replace(linear, weight=weight) for linear, weight in zip(unfolded, weights, strict=False)]
    folded += unfolded[len(adapted) :]
    return unfolded, folded, randn(rows, in_features), [randn(rows, out_features) for out_features in outs]


def _fold_run(
    linears,
    x,
    cotangents,
    fold: bool,
    known=None,
    known_low_ranks=None,
    knob_off: bool = False,
    checkpointed: bool = False,
    stashed: bool = False,
):
    """Outputs, low-rank activations, the gradient of the input of the call before, the adapters' gradients and the
    generator state after, of ``linears`` on what that call writes, into a buffer laid out for the fold or alone: the
    next norm of a sandwich residual on ``x`` before a gate and up pair, as before the MLP, a sandwich norm before q,
    k and v, as before the attention, and ``x`` times a sigmoid gate before a lone projection, as before o.
    ``knob_off`` turns the fold off between the two calls; ``checkpointed`` runs both under a non-reentrant
    checkpoint, whose recompute runs them again in the backward; ``stashed`` too, the forward keeping its outputs,
    low-rank activations and masks' bits and the recompute given all three, as the recompute stash runs a layer."""
    for linear in linears:
        if linear.lora_a is not None:
            linear.lora_a.grad = linear.lora_b.grad = None
    x = x.detach().clone().requires_grad_()
    torch.cuda.manual_seed(5)
    kept = {}

    def project(written):
        if not stashed:
            return shared_input_linears(written, linears, known, known_low_ranks)
        if not kept:
            with lora_kernels.keeping_mask_bits() as bits:
                outs, low_ranks = shared_input_linears(written, linears)
            kept.update(outs=[o.detach() for o in outs], lows=[r if r is None else r.detach() for r in low_ranks])
            kept["bits"] = bits
            return outs, low_ranks
        with lora_kernels.given_mask_bits(kept["bits"]):
            return shared_input_linears(written, linears, kept["outs"], kept["lows"])

    def forward(x):
        into = lora_kernels.folded_input(x, linears)
        assert (into is not None) == fold, "the fold took the projections where it should not, or refused them"
        weight = torch.zeros(x.shape[-1], device="cuda", dtype=x.dtype)
        if len(linears) == 2:
            _, written = sandwich_norm.sandwich_residual(x, torch.zeros_like(x), weight, 1e-6, weight, 1e-6, into)
        elif len(linears) > 2:
            written = sandwich_norm.sandwich_norm(x, weight, 1e-6, into)
        else:
            gate = torch.linspace(-3.0, 3.0, x.numel(), device="cuda").view_as(x).to(x.dtype)
            written = gated_attention.sigmoid_gate(x, gate, into)
        assert into is None or written.data_ptr() == into.data_ptr(), "the call before wrote elsewhere than the buffer"
        with mock.patch.dict(os.environ, {"HALO_LORA_FOLD": "0"} if knob_off else {}):
            return project(written)

    if checkpointed or stashed:
        outs, low_ranks = checkpoint(forward, x, use_reentrant=False)
    else:
        outs, low_ranks = forward(x)
    state = torch.cuda.get_rng_state()
    torch.autograd.backward(outs, cotangents)
    grads = [w.grad.clone() for linear in linears if linear.lora_a is not None for w in (linear.lora_a, linear.lora_b)]
    low_ranks = [None if r is None else r.detach().clone() for r in low_ranks]
    return [o.detach().clone() for o in outs], low_ranks, x.grad, grads, state


def _glu_run(linears, x, cotangent, then, glu: bool):
    """The SiLU GLU of a folded gate and up pair on what the norm before writes, from up's GEMM with ``glu`` or else
    from the combine's kernel, into an input laid out for ``then`` where it lays one out; its backward on
    ``cotangent``. Returns the GLU, the outputs, the low-rank activations, the input's gradient, the adapters'
    gradients, the generator state after, and the GLU's buffer as up's GEMM wrote it."""
    for linear in linears:
        linear.lora_a.grad = linear.lora_b.grad = None
    x = x.detach().clone().requires_grad_()
    into = lora_kernels.folded_input(x, linears)
    torch.cuda.manual_seed(5)
    weight = torch.zeros(x.shape[-1], device="cuda", dtype=x.dtype)
    _, normed = sandwich_norm.sandwich_residual(x, torch.zeros_like(x), weight, 1e-6, weight, 1e-6, into)
    written = None
    if glu:
        outs, low_ranks, written = shared_input_silu_glu(normed, linears, then)
    else:
        outs, low_ranks = shared_input_linears(normed, linears)
    state = torch.cuda.get_rng_state()
    combine = GluCombine.silu()
    if written is not None:
        hidden = combine(*outs, written, written=True)
    else:
        hidden = combine(*outs, lora_kernels.folded_input(outs[0], then) if then else None)
    hidden.backward(cotangent)
    grads = [w.grad.clone() for linear in linears for w in (linear.lora_a, linear.lora_b)]
    low_ranks = [r.detach().clone() for r in low_ranks]
    return hidden.detach().clone(), [o.detach().clone() for o in outs], low_ranks, x.grad, grads, state, written


def test_the_pair_fold_writes_the_silu_glu_in_ups_gemm(rows: int, in_features: int, outs: tuple, rank: int):
    """A folded gate and up pair with their SiLU GLU written by up's GEMM returns the GLU, outputs, low-rank
    activations, generator state and gradients of the pair and the combine's kernel bit for bit, on one QuACK tile for
    up's product either way, the GLU written into the input down's fold lays out where it lays one out. Without a tile
    for it, the call returns no GLU."""
    unfolded, folded, x, _ = _fold_linears("gate_up", rows, in_features, outs, rank)
    generator = torch.Generator(device="cuda").manual_seed(13)
    cotangent = torch.randn(rows, outs[0], generator=generator, device="cuda").to(torch.bfloat16)
    down_weight = nn.Parameter(
        (torch.randn(in_features, outs[0], generator=generator, device="cuda") * 0.02).to(torch.bfloat16),
        requires_grad=False,
    )
    assert lora_kernels.fold_trailing_weights([down_weight], rank), "the fold refused down's weight"
    down = LinearWeights(
        down_weight,
        nn.Parameter(torch.zeros(rank, outs[0], device="cuda", dtype=torch.bfloat16)),
        nn.Parameter(torch.zeros(in_features, rank, device="cuda", dtype=torch.bfloat16)),
        2.0,
        DROPOUT,
    )
    tile, key = QuackTile(256, 208), (outs[1], in_features + rank)
    tables = {"_TABLE": {**projection_gemm._TABLE, (*key, False): ((1, tile),)}, "_GLU_TABLE": {key: ((1, tile),)}}
    with mock.patch.multiple(projection_gemm, **tables):
        for then in ((), (down,)):
            plain = _glu_run(folded, x, cotangent, then, glu=False)
            fused = _glu_run(folded, x, cotangent, then, glu=True)
            assert fused[6] is not None, "up's GEMM wrote no GLU on a table entry"
            if then:
                assert fused[6].stride(-2) == outs[0] + rank, "the GLU sits outside down's folded input"
            assert torch.equal(fused[0], plain[0]), "the GLU from up's GEMM differs from the kernel's"
            for name, index in (("output", 1), ("low-rank activation", 2), ("adapter gradient", 4)):
                for got, want in zip(fused[index], plain[index], strict=True):
                    assert torch.equal(got, want), f"an {name} differs with the GLU in up's GEMM"
            assert torch.equal(fused[3], plain[3]), "the input's gradient differs with the GLU in up's GEMM"
            assert torch.equal(fused[5], plain[5]), "the GLU in up's GEMM left the generator elsewhere"
    with mock.patch.object(projection_gemm, "_GLU_TABLE", {}):
        assert _glu_run(folded, x, cotangent, (), glu=True)[6] is None, "up's GEMM wrote a GLU without a tile for it"


# (rows, width, out_features, rank) of a LoRA linear on a SiLU GLU: the tiny model's widths, a width between, whose
# launches take other tiles, and the reference row's down projection at the row counts of its eager points, whose
# launches split three and five times.
# Down's width takes 32 x 64 tiles at 2,048 rows and 64 x 32 tiles above; 6,656 takes 64 x 64 tiles.
GLU_DOWN_SHAPES = (
    (96, 256, 128, 8),
    (1000, 6656, 512, 64),
    (2048, 19968, 6656, 64),
    (4096, 19968, 6656, 64),
    (6144, 19968, 6656, 64),
)


def _glu_down(rows: int, width: int, out_features: int, rank: int):
    """bf16 gate and up outputs ``[rows, width]``, a LoRA linear on their GLU at scale 2 under the test's dropout, and
    a cotangent of its output."""
    generator = torch.Generator(device="cuda").manual_seed(rows + width + rank)

    def randn(*shape, std: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator, device="cuda") * std).to(torch.bfloat16)

    linear = LinearWeights(
        nn.Parameter(randn(out_features, width, std=width**-0.5), requires_grad=False),
        nn.Parameter(randn(rank, width, std=0.03)),
        nn.Parameter(randn(out_features, rank, std=0.03)),
        2.0,
        DROPOUT,
    )
    return randn(rows, width, std=2.0), randn(rows, width), linear, randn(rows, out_features)


def _glu_down_run(linear, gate, up, cotangent, fused: bool, written=None, known=None, known_low_rank=None):
    """The output, low-rank activation, gate's and up's gradients, the adapter's gradients and the generator state
    after of ``linear`` on the SiLU GLU of ``gate`` and ``up``: through ``silu_glu_linear`` with ``fused``, else
    through fused_glu's combine, into the input the fold lays out where it takes ``linear``, and
    ``shared_input_linears``."""
    linear.lora_a.grad = linear.lora_b.grad = None
    gate, up = gate.detach().clone().requires_grad_(), up.detach().clone().requires_grad_()
    torch.cuda.manual_seed(5)
    if fused:
        out, low = lora_kernels.silu_glu_linear(gate, up, written, linear, known, known_low_rank)
    else:
        hidden = GluCombine.silu()(gate, up, lora_kernels.folded_input(gate, [linear]))
        (out,), (low,) = shared_input_linears(hidden, [linear], [known], [known_low_rank])
    state = torch.cuda.get_rng_state()
    out.backward(cotangent)
    grads = (linear.lora_a.grad.clone(), linear.lora_b.grad.clone())
    return out.detach().clone(), low.detach().clone(), gate.grad, up.grad, grads, state


def _glu_down_input_grads(linear, gate, up, cotangent):
    """Gate's and up's gradients as ``silu_glu_linear`` takes them: the combine kernel's backward on the base weight's
    input gradient plus the low-rank term's, each rounded, the low-rank term's from ``shared_input_linears`` on a
    zero base weight, whose product adds nothing to it."""
    zero = dataclasses.replace(linear, weight=torch.zeros_like(linear.weight))
    hidden = GluCombine.silu()(gate, up).detach().requires_grad_()
    torch.cuda.manual_seed(5)
    (out,), _ = shared_input_linears(hidden, [zero])
    out.backward(cotangent)
    linear.lora_a.grad = linear.lora_b.grad = None
    base = projection_gemm.projection_product(cotangent, linear.weight)
    dh = (base.float() + hidden.grad.float()).to(torch.bfloat16)
    gate, up = gate.detach().clone().requires_grad_(), up.detach().clone().requires_grad_()
    GluCombine.silu()(gate, up).backward(dh)
    return gate.grad, up.grad


def test_a_linear_on_a_silu_glu_takes_its_gradients_from_gate_and_up(rows, width, out_features, rank):
    """``silu_glu_linear`` returns the output, low-rank activation, generator state and adapter gradients of
    fused_glu's combine and ``shared_input_linears`` bit for bit: making the GLU, given it as up's GEMM writes it, and
    given the output and low-rank activation, when it makes no GLU at all; each also storing its mask as bits, which
    its backward reads where its forward drew the low-rank activation, and with those bits inverted gives other
    gradients. Gate's and up's gradients are the combine kernel's backward on the base weight's input gradient plus the
    low-rank term's, each rounded, bit for bit, and the unfused backward's where cuBLAS runs the base product."""
    gate, up, linear, cotangent = _glu_down(rows, width, out_features, rank)
    assert lora_kernels.supports_silu_glu_linear(gate, linear), "silu_glu_linear refused the call"
    plain = _glu_down_run(linear, gate, up, cotangent, fused=False)
    want = _glu_down_input_grads(linear, gate, up, cotangent)
    written = GluCombine.silu()(gate, up)
    cases = ((None, None, None, 1), (written, None, None, 0), (None, *plain[:2], 0))
    # cuBLAS rounds the base product before it adds the low-rank term, as silu_glu_linear does; a QuACK tile adds in
    # fp32.
    base_kernel = projection_gemm._kernel(rows, width, out_features, True)
    grads_of = lora_kernels._glu_dropout_grads

    def inverted(*args):
        return grads_of(*args[:7], ~args[7])

    for store, (given, known, low, combines) in itertools.product((False, True), cases):
        with (
            storing_dropout_bits() if store else contextlib.nullcontext(),
            mock.patch.object(GluCombine, "__call__", autospec=True, side_effect=GluCombine.__call__) as calls,
            mock.patch.object(lora_kernels, "_glu_dropout_grads", wraps=lora_kernels._glu_dropout_grads) as grads,
        ):
            fused = _glu_down_run(linear, gate, up, cotangent, True, given, known, low)
        case = f"written {given is not None}, known {known is not None}, bits {store}"
        assert calls.call_count == combines, f"{case}: {calls.call_count} combines, not {combines}"
        read = grads.call_args.args[7] is not None
        assert read == (store and low is None), f"{case}: the backward read bits {read}"
        if read:
            with storing_dropout_bits(), mock.patch.object(lora_kernels, "_glu_dropout_grads", inverted):
                other = _glu_down_run(linear, gate, up, cotangent, True, given, known, low)
            assert not torch.equal(other[4][0], fused[4][0]), f"{case}: A's gradient ignored the bits"
        assert torch.equal(fused[0], plain[0]) and torch.equal(fused[1], plain[1]), f"{case}: the forward differs"
        assert torch.equal(fused[5], plain[5]), f"{case}: the call left the generator elsewhere"
        for name, got, expected in zip(("A", "B"), fused[4], plain[4], strict=True):
            assert torch.equal(got, expected), f"{case}: {name}'s gradient differs"
        assert torch.equal(fused[2], want[0]) and torch.equal(fused[3], want[1]), f"{case}: gate's or up's gradient"
        if not isinstance(base_kernel, QuackTile):
            assert torch.equal(fused[2], plain[2]) and torch.equal(fused[3], plain[3]), (
                f"{case}: gate's or up's gradient differs from the unfused backward's on cuBLAS"
            )


# (rows, GLU width, down's out_features, rank) of down projections laid out for their fold at row counts it takes them:
# the tiny model's widths and the reference row's at both graph points.
GLU_FOLD_SHAPES = ((96, 256, 128, 8), (1024, 19968, 6656, 64), (2048, 19968, 6656, 64))


def test_a_folded_linear_on_a_silu_glu_takes_the_folds_gradients(rows, width, out_features, rank):
    """On a down projection laid out for its fold, at a row count the fold takes, ``silu_glu_linear`` returns the
    output, low-rank activation, generator state and every gradient of fused_glu's combine into the fold's input and
    ``shared_input_linears`` on it, bit for bit: making the GLU, given it where up's GEMM writes it, given the output,
    and given the output and low-rank activation, when it runs no combine; each also storing its mask as bits, which
    its backward reads where its forward drew the low-rank activation, and with those bits inverted gives another A
    gradient. Its backward runs ``_glu_dropout_grads`` once and ``_dropout_grads`` never."""
    gate, up, _, cotangent = _glu_down(rows, width, out_features, rank)
    _, (linear,), _, _ = _fold_linears("down", rows, width, (out_features,), rank)
    assert lora_kernels.supports_silu_glu_linear(gate, linear), "silu_glu_linear refused the folded call"
    plain = _glu_down_run(linear, gate, up, cotangent, fused=False)
    written = lora_kernels.folded_input(gate, [linear])
    assert written is not None, "the fold does not take the call"
    GluCombine.silu()(gate, up, written)
    cases = ((None, None, None, 1), (written, None, None, 0), (None, plain[0], None, 1), (None, *plain[:2], 0))
    grads_of = lora_kernels._glu_dropout_grads

    def inverted(*args):
        return grads_of(*args[:7], ~args[7])

    for store, (given, known, low, combines) in itertools.product((False, True), cases):
        with (
            storing_dropout_bits() if store else contextlib.nullcontext(),
            mock.patch.object(GluCombine, "__call__", autospec=True, side_effect=GluCombine.__call__) as calls,
            mock.patch.object(lora_kernels, "_glu_dropout_grads", wraps=grads_of) as fused_grads,
            mock.patch.object(lora_kernels, "_dropout_grads", wraps=lora_kernels._dropout_grads) as unfused_grads,
        ):
            fused = _glu_down_run(linear, gate, up, cotangent, True, given, known, low)
        case = f"written {given is not None}, known {known is not None}, low {low is not None}, bits {store}"
        assert calls.call_count == combines, f"{case}: {calls.call_count} combines, not {combines}"
        assert (fused_grads.call_count, unfused_grads.call_count) == (1, 0), f"{case}: the backward ran other kernels"
        read = fused_grads.call_args.args[7] is not None
        assert read == (store and low is None), f"{case}: the backward read bits {read}"
        if read:
            with storing_dropout_bits(), mock.patch.object(lora_kernels, "_glu_dropout_grads", inverted):
                other = _glu_down_run(linear, gate, up, cotangent, True, given, known, low)
            assert not torch.equal(other[4][0], fused[4][0]), f"{case}: A's gradient ignored the bits"
        for index, name in enumerate(("output", "low-rank activation", "gate's gradient", "up's gradient")):
            assert torch.equal(fused[index], plain[index]), f"{case}: the {name} differs from the fold's"
        for name, got, expected in zip(("A", "B"), fused[4], plain[4], strict=True):
            assert torch.equal(got, expected), f"{case}: {name}'s gradient differs from the fold's"
        assert torch.equal(fused[5], plain[5]), f"{case}: the call left the generator elsewhere"


def test_a_folded_linear_on_a_silu_glu_writes_its_gradients_into_given_views(rows, width, out_features, rank):
    """Inside ``writing_grads_into``, ``silu_glu_linear`` on a down projection laid out for its fold returns the
    adapter's A and B gradients in the views it gave, bit for bit the ones it returns outside."""
    gate, up, _, cotangent = _glu_down(rows, width, out_features, rank)
    _, (linear,), _, _ = _fold_linears("down", rows, width, (out_features,), rank)
    params = [linear.lora_a, linear.lora_b]

    def grads(views=None):
        torch.cuda.manual_seed(5)
        out, _ = lora_kernels.silu_glu_linear(gate.clone().requires_grad_(), up.clone().requires_grad_(), None, linear)
        writing = contextlib.nullcontext() if views is None else lora_kernels.writing_grads_into(params, views)
        with (
            writing,
            mock.patch.object(lora_kernels, "_glu_dropout_grads", wraps=lora_kernels._glu_dropout_grads) as fused,
        ):
            got = torch.autograd.grad(out, params, cotangent)
        assert fused.call_count == 1, f"{rows} rows: the backward ran the GLU's kernel {fused.call_count} times"
        return got

    want = grads()
    views = [torch.full_like(p, float("nan")) for p in params]
    for name, grad, view, expected in zip(("A", "B"), grads(views), views, want, strict=True):
        assert grad.data_ptr() == view.data_ptr(), f"{rows} rows: {name}'s gradient came back outside its view"
        assert torch.equal(grad, expected), f"{rows} rows: {name}'s gradient differs from the one returned outside"


def _rows_apart(t: torch.Tensor, pad: int) -> torch.Tensor:
    """``t`` as a view into a buffer ``pad`` columns wider each side, its rows apart by more than its width."""
    wide = torch.full((t.shape[0], t.shape[1] + 2 * pad), float("nan"), device=t.device, dtype=t.dtype)
    wide[:, pad : pad + t.shape[1]] = t
    return wide[:, pad : pad + t.shape[1]]


def test_the_glu_dropout_backward_reads_rows_apart():
    """The fused backward on gate, up, the low-rank term's gradient and the base product's input gradient, each with its
    rows apart by its own stride in a wider buffer, gives what it gives on them contiguous, bit for bit."""
    rows, width, rank = 1000, 512, 64
    gate, up, linear, _ = _glu_down(rows, width, 128, rank)
    generator = torch.Generator(device="cuda").manual_seed(7)
    low_grad = torch.randn(rows, rank, generator=generator, device="cuda").to(torch.bfloat16)
    dh = torch.randn(rows, width, generator=generator, device="cuda").to(torch.bfloat16)
    torch.cuda.manual_seed(5)
    draw = draw_dropout(gate, DROPOUT)
    want = lora_kernels._glu_dropout_grads(gate, up, low_grad, linear.lora_a, dh, draw, 2.0)
    apart = [_rows_apart(t, pad) for t, pad in ((gate, 8), (up, 16), (low_grad, 24), (dh, 32))]
    got = lora_kernels._glu_dropout_grads(*apart[:3], linear.lora_a, apart[3], draw, 2.0)
    for name, a, b in zip(("gate's", "up's", "A's"), got, want, strict=True):
        assert torch.equal(a, b), f"{name} gradient differs on rows apart"


# Rank-64 GLU backwards over 2,048 rows, which run the Gluon kernel on Hopper: one ending on a part tile at gate and
# up's width, and one at the reference row's down projection.
GLU_GLUON_SHAPES = ((2100, 6656), (4096, 19968))
# Rank-64 GLU backwards at 2,048 rows or fewer, the graph points', which run the Gluon kernel on Hopper only where
# they read stored bits: the reference row's down projection at a graph point's rows, and one ending mid-tile at gate
# and up's width.
GLU_GLUON_STORED_SHAPES = ((2048, 19968), (1000, 6656))
# The same in the sigmoid-gate mode at o's width on the reference row: drawing the mask over 2,048 rows, and on
# stored bits at a graph point's rows and on rows ending mid-tile.
GATE_GLUON_SHAPES = ((2100, 4096), (4096, 4096))
GATE_GLUON_STORED_SHAPES = ((2048, 4096), (1000, 4096))


def _hopper() -> bool:
    return torch.cuda.get_device_capability() == (9, 0)


def _glu_gluon_runs(launches) -> int:
    return sum(call.args[0] is lora_kernels._glu_dropout_grad_gluon_kernel for call in launches.call_args_list)


def _glu_grads_case(rows: int, width: int):
    """Gate, up, the low-rank term's gradient, A at rank 64 and the base product's input gradient of a fused backward
    call ``rows`` x ``width``, and its draw on gate."""
    gate, up, linear, _ = _glu_down(rows, width, 128, 64)
    generator = torch.Generator(device="cuda").manual_seed(7)
    low_grad = torch.randn(rows, 64, generator=generator, device="cuda").to(torch.bfloat16)
    dh = torch.randn(rows, width, generator=generator, device="cuda").to(torch.bfloat16)
    torch.cuda.manual_seed(5)
    return gate, up, low_grad, linear.lora_a.detach(), dh, draw_dropout(gate, DROPOUT)


def test_the_gluon_glu_dropout_backward_is_the_triton_kernels(
    rows: int, width: int, drawing: bool = True, sigmoid_gate: bool = False
):
    """A fused backward the Gluon kernel takes gives the Triton kernel's gate, up and A gradients on the same row tiles
    and splits bit for bit, drawing the mask again and reading it from stored bits, on its own splits and on one
    split, whose launch stores the A gradient itself, on its inputs contiguous and with their rows apart in wider
    buffers. On Hopper each call reading stored bits runs the Gluon kernel once, and so does each drawing the mask
    where ``drawing``; one that does not runs the Triton kernel alone. The stored bits are random, about half of them
    set, so a kernel that drew the mask in place of reading it would differ. Under ``sigmoid_gate`` each call takes
    the sigmoid gate of gate by up in place of the GLU, alike."""
    gate, up, low_grad, lora_a, dh, draw = _glu_grads_case(rows, width)
    apart = [_rows_apart(t, pad) for t, pad in ((gate, 8), (up, 16), (low_grad, 24), (dh, 32))]
    generator = torch.Generator(device="cuda").manual_seed(rows)
    random_bits = torch.randint(0, 256, (1, rows, width // 8), generator=generator, device="cuda").to(torch.uint8)
    real = lora_kernels._grad_launch
    for bits, splits in itertools.product((None, random_bits), (None, 1)):
        pin = mock.patch.object(
            lora_kernels, "_grad_launch", lambda m, k, count, s, splits=splits: (*real(m, k, count, s)[:3], splits)
        )
        with pin if splits else contextlib.nullcontext():
            with mock.patch.object(lora_kernels, "_gluon_glu_launch", lambda m, k, stored: None):
                want = lora_kernels._glu_dropout_grads(
                    gate, up, low_grad, lora_a, dh, draw, 2.0, bits, sigmoid_gate=sigmoid_gate
                )
            drawn = lora_kernels._glu_dropout_grads(
                gate, up, low_grad, lora_a, dh, draw, 2.0, sigmoid_gate=sigmoid_gate
            )
            for where, (gate_in, up_in, low_in, dh_in) in (
                ("contiguous", (gate, up, low_grad, dh)),
                ("rows apart", apart),
            ):
                masks = "drawn" if bits is None else "stored"
                where = f"{rows}x{width}, {masks}, {splits or 'own'} splits, {where}"
                with mock.patch.object(lora_kernels, "launch", wraps=lora_kernels.launch) as launches:
                    got = lora_kernels._glu_dropout_grads(
                        gate_in, up_in, low_in, lora_a, dh_in, draw, 2.0, bits, sigmoid_gate=sigmoid_gate
                    )
                runs = int(_hopper() and (bits is not None or drawing))
                assert _glu_gluon_runs(launches) == runs, (
                    f"{where}: the Gluon kernel ran {_glu_gluon_runs(launches)} times"
                )
                for name, a, b in zip(("gate's", "up's", "A's"), got, want, strict=True):
                    assert torch.equal(a, b), f"{where}: {name} gradient differs from the Triton kernel's"
                if bits is not None:
                    assert not torch.equal(got[0], drawn[0]), f"{where}: the stored bits left the drawn gradient"


def test_the_gluon_glu_backward_on_forward_bits_is_the_drawn_one(rows: int, width: int):
    """On the bits the fused forward stores for the GLU's draw, as a checkpoint's recompute keeps them, a fused
    backward the Gluon kernel takes gives the gate, up and A gradients of the call that draws the mask again, bit for
    bit."""
    gate, up, low_grad, lora_a, dh, draw = _glu_grads_case(rows, width)
    with storing_dropout_bits():
        bits = lora_kernels._mask_bits(gate, 1)
    lora_kernels._dropout_down(gate, [lora_a], [draw], bits=bits)
    with mock.patch.object(lora_kernels, "launch", wraps=lora_kernels.launch) as launches:
        got = lora_kernels._glu_dropout_grads(gate, up, low_grad, lora_a, dh, draw, 2.0, bits)
    assert _glu_gluon_runs(launches) == int(_hopper()), f"{rows}x{width}: the Gluon kernel ran other than once"
    want = lora_kernels._glu_dropout_grads(gate, up, low_grad, lora_a, dh, draw, 2.0)
    for name, a, b in zip(("gate's", "up's", "A's"), got, want, strict=True):
        assert torch.equal(a, b), f"{rows}x{width}: {name} gradient on the bits differs from the drawn one"


def test_a_captured_gluon_glu_dropout_backward_replays_the_eager_gradients():
    """The fused backward's Gluon kernel in a captured graph reads the draw state from the graph's buffer: replayed
    from two generator states, it gives the gradients the eager calls give from each, and leaves the generator where
    they do."""
    gate, up, low_grad, lora_a, dh, _ = _glu_grads_case(2100, 6656)

    def grads():
        return lora_kernels._glu_dropout_grads(gate, up, low_grad, lora_a, dh, draw_dropout(gate, DROPOUT), 2.0)

    grads()
    buffer = torch.zeros(2, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with mock.patch.object(lora_kernels, "launch", wraps=lora_kernels.launch) as launches:
        with torch.cuda.stream(stream), drawing_into_graph(buffer) as scope:
            graph.capture_begin()
            captured = grads()
            graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    assert _glu_gluon_runs(launches) == int(_hopper()), "the captured call ran the Gluon kernel other than once"
    generator = torch.cuda.default_generators[torch.cuda.current_device()]
    for seed in (11, 12):
        generator.manual_seed(seed)
        eager = grads()
        after = generator.get_offset()
        generator.manual_seed(seed)
        offset = fill_draw_buffer(buffer)
        graph.replay()
        finish_graph_draws(buffer, offset, scope.drawn)
        assert all(torch.equal(c, e) for c, e in zip(captured, eager, strict=True)), f"seed {seed}: other gradients"
        assert generator.get_offset() == after, f"seed {seed}: the replay left the generator elsewhere"


def test_the_glu_warm_up_builds_the_gluon_kernel_a_call_takes():
    """After ``warm_silu_glu_linear_kernels`` for a GLU 6,656 wide at rank 64, which builds the Gluon kernel on Hopper,
    fused backward calls over 1,000 to 6,144 rows, drawing the mask and reading it as bits, build no binary of it."""
    device = torch.cuda.current_device()
    kernel = lora_kernels._glu_dropout_grad_gluon_kernel
    kernel.device_caches.clear()
    triton_launch._compiled.clear()
    lora_kernels.warm_silu_glu_linear_kernels(torch.device("cuda", device), torch.bfloat16, 6656, 64)
    warm = len(kernel.device_caches[device][0])
    assert warm > 0 or not _hopper(), "the warm-up built no binary of the Gluon kernel"
    for rows in (1000, 2048, 2049, 3000, 6144):
        case = _glu_grads_case(rows, 6656)
        for bits in (None, torch.zeros(1, rows, 6656 // 8, device="cuda", dtype=torch.uint8)):
            lora_kernels._glu_dropout_grads(*case, 2.0, bits)
    built = len(kernel.device_caches[device][0]) - warm
    assert built == 0, f"calls built {built} binaries of the Gluon kernel after the warm-up"


def test_the_gate_warm_up_builds_the_gluon_kernel_a_call_takes():
    """After ``warm_sigmoid_gate_linear_kernels`` for a gate 4,096 wide at rank 64, which builds the Gluon kernel's
    sigmoid-gate mode on Hopper, fused backward calls on the gate over 1,000 to 6,144 rows, drawing the mask and
    reading it as bits, build no binary of it."""
    device = torch.cuda.current_device()
    kernel = lora_kernels._glu_dropout_grad_gluon_kernel
    kernel.device_caches.clear()
    triton_launch._compiled.clear()
    lora_kernels.warm_sigmoid_gate_linear_kernels(torch.device("cuda", device), torch.bfloat16, 4096, 64)
    warm = len(kernel.device_caches[device][0])
    assert warm > 0 or not _hopper(), "the warm-up built no binary of the Gluon kernel"
    for rows in (1000, 2048, 2049, 3000, 6144):
        case = _glu_grads_case(rows, 4096)
        for bits in (None, torch.zeros(1, rows, 4096 // 8, device="cuda", dtype=torch.uint8)):
            lora_kernels._glu_dropout_grads(*case, 2.0, bits, sigmoid_gate=True)
    built = len(kernel.device_caches[device][0]) - warm
    assert built == 0, f"calls built {built} binaries of the Gluon kernel after the warm-up"


def test_the_gate_fold_refuses_what_it_does_not_run():
    """``sigmoid_gate_input`` lays out no input for a frozen linear, a linear without dropout, an o not laid out for
    its fold, a gate of another shape or dtype, a gate not contiguous, inference tensors, an input or gate in the
    storage of o's weight, a CUDA graph capture outside ``drawing_into_graph``, where it lays one out inside, and under
    ``HALO_GATE_FOLD=0``. ``sigmoid_gate_linear`` raises on an input not laid out for the fold and on a gate of another
    dtype."""
    x, gate, linear, _ = _gate_o(96, 128, 256, 8)
    takes = lora_kernels.sigmoid_gate_input
    assert takes(x, gate, linear) is not None, "the fold refused the call"
    unfolded, _, _, _ = _fold_linears("o", 96, 128, (256,), 8)
    refused = {
        "frozen": takes(x, gate, LinearWeights(linear.weight)),
        "no dropout": takes(x, gate, dataclasses.replace(linear, dropout_p=0.0)),
        "unfolded": takes(x, gate, unfolded[0]),
        "gate of another shape": takes(x, gate[:-1], linear),
        "gate of another dtype": takes(x, gate.float(), linear),
        "strided gate": takes(x, torch.cat([gate, gate], dim=-1)[:, :128], linear),
    }
    with torch.inference_mode():
        inferred = x.clone(), gate.clone()
    refused["inference tensors"] = takes(*inferred, linear)
    # Views at the start of the weight's storage, which the fold's copy of B writes.
    in_weight = torch.empty(0, dtype=x.dtype, device=x.device).set_(linear.weight.untyped_storage(), 0, x.shape)
    refused["input in the weight's storage"] = takes(in_weight, gate, linear)
    refused["gate in the weight's storage"] = takes(x, in_weight, linear)
    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        refused["capture"] = takes(x, gate, linear)
        with drawing_into_graph(torch.zeros(2, device="cuda", dtype=torch.int64)):
            assert takes(x, gate, linear) is not None, "refused inside drawing_into_graph"
    with mock.patch.dict(os.environ, {"HALO_GATE_FOLD": "0"}):
        refused["knob off"] = takes(x, gate, linear)
    assert all(value is None for value in refused.values()), [k for k, v in refused.items() if v is not None]
    hidden = takes(x, gate, linear)
    for name, args in (
        ("an input not laid out for the fold", (x, gate, torch.empty_like(x), linear)),
        ("a gate of another dtype", (x, gate.float(), hidden, linear)),
    ):
        try:
            lora_kernels.sigmoid_gate_linear(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"sigmoid_gate_linear ran on {name}")


# (rows, width, o's out_features, rank) of o laid out for its fold on the sigmoid gate: the tiny model's widths and the
# reference row's at both graph points and at 4,096 rows.
GATE_FOLD_SHAPES = ((96, 128, 256, 8), (1024, 4096, 6656, 64), (2048, 4096, 6656, 64), (4096, 4096, 6656, 64))


def _gate_o(rows: int, width: int, out_features: int, rank: int):
    """o laid out for its fold, an attention output and a gate ``rows`` x ``width``, and a cotangent of o's output."""
    _, (linear,), x, (cotangent,) = _fold_linears("o", rows, width, (out_features,), rank)
    generator = torch.Generator(device="cuda").manual_seed(rows + width + rank)
    gate = (torch.randn(rows, width, generator=generator, device="cuda") * 2.0).to(torch.bfloat16)
    return x, gate, linear, cotangent


def _gate_o_run(linear, x, gate, cotangent, fused: bool, known=None, known_low_rank=None):
    """The output, low-rank activation, the attention output's and the gate's gradients, the adapter's gradients and
    the generator state after of ``linear`` on ``sigmoid_gate(x, gate)``: through ``sigmoid_gate_linear`` with
    ``fused``, on an input the fold lays out filled with NaN, else through ``sigmoid_gate`` into the input the fold
    lays out and ``shared_input_linears``."""
    linear.lora_a.grad = linear.lora_b.grad = None
    x, gate = x.detach().clone().requires_grad_(), gate.detach().clone().requires_grad_()
    torch.cuda.manual_seed(5)
    if fused:
        hidden = lora_kernels.sigmoid_gate_input(x, gate, linear)
        assert hidden is not None, "sigmoid_gate_input refused the call"
        # NaN until the gate writes it, so a call that reads the input without gating it differs.
        hidden.fill_(float("nan"))
        out, low = lora_kernels.sigmoid_gate_linear(x, gate, hidden, linear, known, known_low_rank)
    else:
        hidden = gated_attention.sigmoid_gate(x, gate, lora_kernels.folded_input(x, [linear]))
        (out,), (low,) = shared_input_linears(hidden, [linear], [known], [known_low_rank])
    state = torch.cuda.get_rng_state()
    out.backward(cotangent)
    grads = (linear.lora_a.grad.clone(), linear.lora_b.grad.clone())
    return out.detach().clone(), low.detach().clone(), x.grad, gate.grad, grads, state


def _launches_of(launches, kernel) -> int:
    return sum(call.args[0] is kernel for call in launches.call_args_list)


def test_o_on_the_sigmoid_gate_takes_its_gradients_from_the_gate(rows, width, out_features, rank):
    """On o laid out for its fold, ``sigmoid_gate_linear`` returns the output, low-rank activation, generator state and
    every gradient of ``sigmoid_gate`` into the fold's input and ``shared_input_linears`` on it, bit for bit: gating,
    given o's output, given its low-rank activation, and given both, when it runs no gate; each also storing its mask
    as bits, which its backward reads where its forward drew the low-rank activation, and with those bits inverted
    gives another A gradient. Its backward runs ``_glu_dropout_grads`` on the gate once and neither
    ``_dropout_grads`` nor the gate's own backward kernel."""
    x, gate, linear, cotangent = _gate_o(rows, width, out_features, rank)
    plain = _gate_o_run(linear, x, gate, cotangent, fused=False)
    cases = ((None, None, 1), (plain[0], None, 1), (None, plain[1], 1), (plain[0], plain[1], 0))
    grads_of = lora_kernels._glu_dropout_grads

    def inverted(*args):
        return grads_of(*args[:7], ~args[7], *args[8:])

    for store, (known, low, gates) in itertools.product((False, True), cases):
        with (
            storing_dropout_bits() if store else contextlib.nullcontext(),
            mock.patch.object(gated_attention, "launch", wraps=gated_attention.launch) as gate_launches,
            mock.patch.object(lora_kernels, "_glu_dropout_grads", wraps=grads_of) as fused_grads,
            mock.patch.object(lora_kernels, "_dropout_grads", wraps=lora_kernels._dropout_grads) as unfused_grads,
        ):
            fused = _gate_o_run(linear, x, gate, cotangent, True, known, low)
        case = f"{rows} rows, known {known is not None}, low {low is not None}, bits {store}"
        forwards = _launches_of(gate_launches, gated_attention._sigmoid_gate_fwd_kernel)
        backwards = _launches_of(gate_launches, gated_attention._sigmoid_gate_bwd_kernel)
        assert (forwards, backwards) == (gates, 0), f"{case}: {forwards} gates and {backwards} of their backwards"
        assert (fused_grads.call_count, unfused_grads.call_count) == (1, 0), f"{case}: the backward ran other kernels"
        assert fused_grads.call_args.args[9] is True, f"{case}: the backward took the GLU's backward"
        read = fused_grads.call_args.args[7] is not None
        assert read == (store and low is None), f"{case}: the backward read bits {read}"
        if read:
            with storing_dropout_bits(), mock.patch.object(lora_kernels, "_glu_dropout_grads", inverted):
                other = _gate_o_run(linear, x, gate, cotangent, True, known, low)
            assert not torch.equal(other[4][0], fused[4][0]), f"{case}: A's gradient ignored the bits"
        names = ("output", "low-rank activation", "attention output's gradient", "gate's gradient")
        for index, name in enumerate(names):
            assert torch.equal(fused[index], plain[index]), f"{case}: the {name} differs from the gate and fold's"
        for name, got, expected in zip(("A", "B"), fused[4], plain[4], strict=True):
            assert torch.equal(got, expected), f"{case}: {name}'s gradient differs from the fold's"
        assert torch.equal(fused[5], plain[5]), f"{case}: the call left the generator elsewhere"


def test_silu_glu_linear_refuses_what_it_does_not_run():
    """A frozen linear, a linear without dropout, a gate not contiguous, a width off a multiple of 64, a CUDA graph
    capture outside ``drawing_into_graph``, which runs inside it, the fused GLU's kernels off and torch's dropout on:
    refused, and the call on a frozen linear raises. A down projection laid out for its fold runs with the fold on or
    off, and unfolded on a single row or a GLU written outside the fold's input."""
    gate, up, linear, _ = _glu_down(96, 256, 128, 8)
    supports = lora_kernels.supports_silu_glu_linear
    assert supports(gate, linear)
    refused = {
        "frozen": supports(gate, LinearWeights(linear.weight)),
        "no dropout": supports(gate, dataclasses.replace(linear, dropout_p=0.0)),
        "strided gate": supports(torch.cat([gate, gate], dim=-1)[:, :256], linear),
        "width off 64": supports(*_glu_down(96, 200, 128, 8)[::2]),
    }
    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        refused["capture"] = supports(gate, linear)
        with drawing_into_graph(torch.zeros(2, device="cuda", dtype=torch.int64)):
            assert supports(gate, linear), "refused inside drawing_into_graph"
    with mock.patch.object(fused_glu, "_FUSED_GLU_ENABLED", False):
        refused["GLU kernels off"] = supports(gate, linear)
    with mock.patch.dict(os.environ, {"HALO_LORA_FUSED_DROPOUT": "0"}):
        refused["torch's dropout"] = supports(gate, linear)
    assert not any(refused.values()), refused
    _, folded, _, _ = _fold_linears("down", 96, 256, (128,), 8)
    for fold in ("1", "0"):
        with mock.patch.dict(os.environ, {"HALO_LORA_FOLD": fold}):
            assert supports(gate, folded[0]), f"the fold's layout refused under HALO_LORA_FOLD={fold}"
    # On a single row, whose view the fold cannot read as rows of its buffer, and on a GLU written outside the fold's
    # input, the call runs unfolded.
    one_gate, one_up, _, _ = _glu_down(1, 256, 128, 8)
    assert lora_kernels._fold_layout(one_gate, folded[:1]) is not None, "the fold does not take a single row"
    with mock.patch.object(lora_kernels._Folded, "apply", wraps=lora_kernels._Folded.apply) as folds:
        lora_kernels.silu_glu_linear(one_gate, one_up, None, folded[0])
        lora_kernels.silu_glu_linear(gate, up, GluCombine.silu()(gate, up), folded[0])
    assert folds.call_count == 0, f"{folds.call_count} calls folded an input the fold cannot read as rows"
    try:
        lora_kernels.silu_glu_linear(gate, up, None, LinearWeights(linear.weight))
    except ValueError:
        pass
    else:
        raise AssertionError("silu_glu_linear ran a frozen linear")


def test_the_mlp_runs_down_on_the_glus_inputs():
    """A bf16 step of the tiny model under dropout, its weights not yet laid out for the fold, runs each layer's down
    projection through ``silu_glu_linear``, also under checkpointing, and stays within bf16's rounding of the step
    through the combine and the linear."""
    model = _tiny_model(torch.bfloat16)
    tokens = _tokens(70)
    layers = TINY_MUSE_GLIMMER_TEXT_CONFIG["num_hidden_layers"]
    with mock.patch.object(family, "silu_glu_linear", wraps=lora_kernels.silu_glu_linear) as calls:
        fused = _model_run(model, "1", tokens)
        assert calls.call_count == layers, f"{calls.call_count} calls for {layers} layers"
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            checkpointed = _model_run(model, "1", tokens)
        finally:
            model.base_model.model.gradient_checkpointing_disable()
        assert calls.call_count == 3 * layers, f"{calls.call_count} calls for {layers} layers and their recomputes"
    with mock.patch.object(family, "supports_silu_glu_linear", return_value=False):
        plain = _model_run(model, "1", tokens)
    assert (worst := _worst(checkpointed, fused)) < MODEL_FP32_TOL, f"checkpointed: {worst:.2e}"
    assert (worst := _worst(fused, plain)) < FLOORS[torch.bfloat16], f"against the combine and the linear: {worst:.2e}"


def _close(fold, plain, name: str) -> None:
    """One rounding of each folded sum against two of the unfolded one, within two of bf16's 8-bit significand."""
    for index, what in ((0, "output"), (3, "adapter gradient")):
        for got, want in zip(fold[index], plain[index], strict=True):
            assert (error := fro_rel_err(got, want)) < 2**-7, f"{name}: {what} {error:.2e} from the unfolded ones"
    assert (error := fro_rel_err(fold[2], plain[2])) < 2**-7, f"{name}: input gradient {error:.2e} from unfolded"


def _same_low_ranks(got, want, scale: float = 1.0) -> bool:
    return all(
        (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b * scale))
        for a, b in zip(got, want, strict=True)
    )


def test_folded_projections_match_them_unfolded(kind: str, rows: int, in_features: int, outs: tuple, rank: int):
    """Projections whose LoRA B products fold into their base GEMMs, a gate and up pair, q, k and v beside a frozen
    gate, or a lone one, draw the masks the unfolded ones draw, their low-rank activations the unfolded ones times the
    scale bit for bit, leave the generator where those do, and match their outputs and gradients to bf16 rounding; only
    the folded call runs folded."""
    unfolded, folded, x, cotangents = _fold_linears(kind, rows, in_features, outs, rank)
    with mock.patch.object(lora_kernels._Folded, "apply", wraps=lora_kernels._Folded.apply) as fold_calls:
        plain = _fold_run(unfolded, x, cotangents, fold=False)
        assert not fold_calls.called, "the unfolded projections ran folded"
        fold = _fold_run(folded, x, cotangents, fold=True)
        assert fold_calls.call_count == 1, f"the folded projections ran folded {fold_calls.call_count} times"
    assert _same_low_ranks(fold[1], plain[1], 2.0), (
        "a folded low-rank activation is not the unfolded one times the scale"
    )
    assert torch.equal(fold[4], plain[4]), "the folded projections left the generator elsewhere"
    _close(fold, plain, f"{kind} on {rows} rows")


def _calls_grads(folded, x, cotangents, calls: int, params, views=None):
    """The gradients autograd returns for ``params`` of ``calls`` calls of ``folded``, each on ``x`` copied into an
    input the fold lays out and each output's cotangent of ``cotangents``, inside ``writing_grads_into`` on ``views``
    where given."""
    torch.cuda.manual_seed(5)
    outs = []
    for _ in range(calls):
        into = lora_kernels.folded_input(x, folded)
        into.copy_(x)
        outs += shared_input_linears(into, folded)[0]
    writing = contextlib.nullcontext() if views is None else lora_kernels.writing_grads_into(params, views)
    with writing:
        return torch.autograd.grad(outs, params, cotangents * calls)


def test_folded_projections_write_their_gradients_into_given_views(kind: str, rows, in_features, outs, rank):
    """Inside ``writing_grads_into``, folded projections return each adapter's A and B gradients in the views it gave,
    bit for bit the gradients they return outside, on one split and on several. Of two calls on the same adapters
    before one backward, the call whose backward runs first writes the views, and autograd's sums come out bit for bit
    as outside, in tensors of their own."""
    _, folded, x, cotangents = _fold_linears(kind, rows, in_features, outs, rank)
    params = [w for linear in folded if linear.lora_a is not None for w in (linear.lora_a, linear.lora_b)]
    for calls in (1, 2):
        want = _calls_grads(folded, x, cotangents, calls, params)
        views = [torch.full_like(p, float("nan")) for p in params]
        got = _calls_grads(folded, x, cotangents, calls, params, views)
        for index, (grad, view, expected) in enumerate(zip(got, views, want, strict=True)):
            where = f"{kind} on {rows} rows, {calls} calls, gradient {index}"
            assert torch.equal(grad, expected), f"{where}: differs from the one returned outside"
            assert (grad.data_ptr() == view.data_ptr()) == (calls == 1), f"{where}: returned in the wrong tensor"
            assert not view.isnan().any(), f"{where}: the backward left its view unwritten"


def test_folded_projections_read_b_after_an_update(kind: str):
    """B moves in place between calls, as the optimizer steps it: the next folded call reads it where it moved to."""
    unfolded, folded, x, cotangents = _fold_linears(kind, *FOLD_SHAPES[kind][0])
    _fold_run(folded, x, cotangents, fold=True)
    with torch.no_grad():
        for linear in unfolded:
            if linear.lora_b is not None:
                linear.lora_b.add_(0.5)
    _close(_fold_run(folded, x, cotangents, fold=True), _fold_run(unfolded, x, cotangents, fold=False), "updated B")


def test_folded_projections_given_their_results_keep_their_gradients(kind: str):
    """Given their outputs and low-rank activations, as a recompute after a full stash, their low-rank activations and
    the first output, as one after a stash of part of the layer, or their low-rank activations alone, folded
    projections return the first call's outputs and gradients bit for bit from the same generator state."""
    _, folded, x, cotangents = _fold_linears(kind, *FOLD_SHAPES[kind][0])
    first = _fold_run(folded, x, cotangents, fold=True)
    partly = [first[0][0], *(None for _ in first[0][1:])]
    for known, label in ((first[0], "all"), (partly, "the first"), (None, "no")):
        again = _fold_run(folded, x, cotangents, fold=True, known=known, known_low_ranks=first[1])
        label = f"given {label} outputs and the low-rank activations"
        assert all(torch.equal(a, b) for a, b in zip(again[0], first[0], strict=True)), f"{label}: outputs"
        assert torch.equal(again[2], first[2]), f"{label}: the input gradient differs"
        assert all(torch.equal(a, b) for a, b in zip(again[3], first[3], strict=True)), f"{label}: adapters"
        assert torch.equal(again[4], first[4]), f"{label}: the generator was left elsewhere"


def test_an_input_laid_out_for_a_refused_fold_draws_as_a_contiguous_one(kind: str):
    """An input written into the fold's buffer that reaches projections the fold then refuses takes upstream's masks,
    those of the contiguous input the buffer stands for, as the unfolded ones on a contiguous input draw them; given
    known low-rank activations there, which a folded forward scaled, the call raises."""
    unfolded, folded, x, cotangents = _fold_linears(kind, *FOLD_SHAPES[kind][0])
    refused = _fold_run(folded, x, cotangents, fold=True, knob_off=True)
    plain = _fold_run(unfolded, x, cotangents, fold=False)
    assert _same_low_ranks(refused[1], plain[1]), "another mask"
    assert torch.equal(refused[4], plain[4]), "the refused fold left the generator elsewhere"
    _close(refused, plain, "refused fold")
    # Known low-rank activations there may be a folded forward's, scale and all: the unfolded projections refuse them.
    laid_out = lora_kernels.folded_input(x, folded)
    laid_out.copy_(x)
    with mock.patch.dict(os.environ, {"HALO_LORA_FOLD": "0"}):
        try:
            shared_input_linears(laid_out, folded, None, refused[1])
        except RuntimeError as e:
            assert "HALO_LORA_FOLD" in str(e), e
        else:
            raise AssertionError("unfolded projections took known low-rank activations on an input laid out to fold")


class _CopyReads(TorchDispatchMode):
    """The address each copy or clone reads, in the order they run."""

    def __init__(self):
        super().__init__()
        self.sources: list[int] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.copy_.default:
            self.sources.append(args[1].data_ptr())
        elif func is torch.ops.aten.clone.default:
            self.sources.append(args[0].data_ptr())
        return func(*args, **(kwargs or {}))


def _bits_reads(run, store: bool, knob_value: str = "1"):
    """``run()``, inside storing_dropout_bits with ``store``, under ``HALO_DROPOUT_BITS=knob_value``; and whether each
    call of the fused dropout's backward read the masks as bits."""
    grads = mock.patch.object(lora_kernels, "_dropout_grads", wraps=lora_kernels._dropout_grads)
    with grads as calls, mock.patch.dict(os.environ, {"HALO_DROPOUT_BITS": knob_value}):
        with storing_dropout_bits() if store else contextlib.nullcontext():
            result = run()
    reads = [
        (call.args[6] if len(call.args) > 6 else call.kwargs.get("bits")) is not None for call in calls.call_args_list
    ]
    return result, reads


def _equal(got, want) -> bool:
    if isinstance(got, torch.Tensor) or got is None:
        return (got is None and want is None) or (want is not None and torch.equal(got, want))
    return len(got) == len(want) and all(_equal(a, b) for a, b in zip(got, want, strict=True))


def test_masks_stored_as_bits_change_no_result(kind: str, shape: tuple):
    """Inside storing_dropout_bits, folded projections and the same ones unfolded store their dropout masks as bits and
    their backward reads them in place of drawing them again: outputs, low-rank activations, gradients and the
    generator state after equal those of the calls that draw them, bit for bit. Outside it, or under
    HALO_DROPOUT_BITS=0, no backward reads bits."""
    unfolded, folded, x, cotangents = _fold_linears(kind, *shape)
    for linears, fold in ((folded, True), (unfolded, False)):
        name = f"{kind}{shape[:2]} {'folded' if fold else 'unfolded'}"
        drawn, reads = _bits_reads(lambda: _fold_run(linears, x, cotangents, fold=fold), store=False)
        assert reads and not any(reads), f"{name}: a backward outside the scope read bits"
        _, reads = _bits_reads(lambda: _fold_run(linears, x, cotangents, fold=fold), store=True, knob_value="0")
        assert reads and not any(reads), f"{name}: a backward under HALO_DROPOUT_BITS=0 read bits"
        stored, reads = _bits_reads(lambda: _fold_run(linears, x, cotangents, fold=fold), store=True)
        assert reads and all(reads), f"{name}: a backward inside the scope drew its masks again"
        what = ("outputs", "low-rank activations", "input gradient", "adapter gradients", "generator state")
        for index, label in enumerate(what):
            assert _equal(stored[index], drawn[index]), f"{name}: the {label} differ from the drawn masks' run"


# The fold's calls whose recompute keeps their masks: each kind at the tiny model's widths, on the Triton kernels,
# and q, k and v's, gate and up's and o's at 4,096 rows, an eager point's, on the Gluon kernels.
KEPT_FOLD_SHAPES = (
    *((kind, shapes[0]) for kind, shapes in FOLD_SHAPES.items()),
    ("qkv", (4096, 6656, (4096, 256, 256, 4096), 64)),
    ("gate_up", (4096, 6656, (19968, 19968), 64)),
    ("o", (4096, 4096, (6656,), 64)),
)


def test_a_folded_recompute_keeps_its_masks_for_the_backward(kind: str, shape: tuple):
    """Under a non-reentrant checkpoint, folded projections' recompute keeps the dropout masks it rebuilds as bits and
    their backward reads them in place of drawing them again: outputs, low-rank activations, gradients and the
    generator state after equal those of the calls that store their masks, bit for bit, and no bits stay kept, under
    HALO_KEEP_DROPOUT_BITS=1. Under HALO_KEEP_DROPOUT_BITS=0, the default, the backward draws them again."""
    _, folded, x, cotangents = _fold_linears(kind, *shape)
    name = f"{kind}{shape[:2]}"
    stored, reads = _bits_reads(lambda: _fold_run(folded, x, cotangents, fold=True), store=True)
    assert reads and all(reads), f"{name}: a backward inside storing_dropout_bits drew its masks again"
    with mock.patch.dict(os.environ, {"HALO_KEEP_DROPOUT_BITS": "0"}):
        _, reads = _bits_reads(lambda: _fold_run(folded, x, cotangents, fold=True, checkpointed=True), store=False)
    assert reads and not any(reads), f"{name}: a backward under HALO_KEEP_DROPOUT_BITS=0 read bits"
    with mock.patch.dict(os.environ, {"HALO_KEEP_DROPOUT_BITS": "1"}):
        kept, reads = _bits_reads(lambda: _fold_run(folded, x, cotangents, fold=True, checkpointed=True), store=False)
    assert reads and all(reads), f"{name}: a backward after the recompute drew its masks again"
    assert not dropout_mask._kept, f"{name}: bits stayed kept after the backward"
    what = ("outputs", "low-rank activations", "input gradient", "adapter gradients", "generator state")
    for index, label in enumerate(what):
        assert _equal(kept[index], stored[index]), f"{name}: the {label} differ from the stored masks' run"


def test_a_recompute_given_the_masks_bits_its_forward_kept_draws_no_mask(kind: str, shape: tuple):
    """Under a non-reentrant checkpoint whose forward keeps its outputs, low-rank activations and masks' bits and whose
    recompute is given all three, as the recompute stash runs a layer, folded projections' backward reads the masks
    from those bits and draws none: outputs, low-rank activations, gradients and the generator state after equal those
    of the calls that draw them, bit for bit, and no bits stay kept."""
    _, folded, x, cotangents = _fold_linears(kind, *shape)
    name = f"{kind}{shape[:2]}"
    drawn, reads = _bits_reads(lambda: _fold_run(folded, x, cotangents, fold=True), store=False)
    assert reads and not any(reads), f"{name}: a backward that stored no bits read some"
    stashed, reads = _bits_reads(lambda: _fold_run(folded, x, cotangents, fold=True, stashed=True), store=False)
    assert reads and all(reads), f"{name}: a backward after a recompute given the bits drew its masks again"
    assert not dropout_mask._kept, f"{name}: bits stayed kept after the backward"
    what = ("outputs", "low-rank activations", "input gradient", "adapter gradients", "generator state")
    for index, label in enumerate(what):
        assert _equal(stashed[index], drawn[index]), f"{name}: the {label} differ from the drawn masks' run"


# The down projection on the SiLU GLU whose forward keeps its mask's bits: folded at the tiny model's widths, and
# unfolded at 4,096 rows, an eager point's, on the Gluon kernels.
STASHED_GLU_SHAPES = ((96, 256, 128, 8), (4096, 19968, 6656, 64))


def test_a_glu_recompute_given_the_masks_bits_its_forward_kept_draws_no_mask(rows, width, out_features, rank):
    """``silu_glu_linear`` under a non-reentrant checkpoint whose forward keeps its output, low-rank activation and
    mask's bits and whose recompute is given all three: its backward reads the mask from those bits and draws none,
    and the output, low-rank activation, gate's and up's gradients, the adapter's gradients and the generator state
    after equal those of the call that draws it, bit for bit; no bits stay kept."""
    gate, up, linear, cotangent = _glu_down(rows, width, out_features, rank)
    name = f"silu_glu_linear{(rows, width)}"
    drawn, reads = _dropout_backward_reads(lambda: _glu_down_run(linear, gate, up, cotangent, fused=True))
    assert reads and not any(reads), f"{name}: a backward that stored no bits read some"
    kept = {}

    def forward(gate, up):
        if not kept:
            with lora_kernels.keeping_mask_bits() as bits:
                out, low = lora_kernels.silu_glu_linear(gate, up, None, linear)
            kept.update(out=out.detach(), low=low.detach(), bits=bits)
            return out, low
        with lora_kernels.given_mask_bits(kept["bits"]):
            return lora_kernels.silu_glu_linear(gate, up, None, linear, kept["out"], kept["low"])

    def stashed_run():
        linear.lora_a.grad = linear.lora_b.grad = None
        g, u = gate.detach().clone().requires_grad_(), up.detach().clone().requires_grad_()
        torch.cuda.manual_seed(5)
        out, low = checkpoint(forward, g, u, use_reentrant=False)
        state = torch.cuda.get_rng_state()
        out.backward(cotangent)
        grads = (linear.lora_a.grad.clone(), linear.lora_b.grad.clone())
        return out.detach().clone(), low.detach().clone(), g.grad, u.grad, grads, state

    stashed, reads = _dropout_backward_reads(stashed_run)
    assert len(kept["bits"]) == 1, f"{name}: the forward kept {len(kept['bits'])} bits tensors, not one"
    assert reads and all(reads), f"{name}: a backward after a recompute given the bits drew its mask again"
    assert not dropout_mask._kept, f"{name}: bits stayed kept after the backward"
    what = (
        "output",
        "low-rank activation",
        "gate's gradient",
        "up's gradient",
        "adapter gradients",
        "generator state",
    )
    for index, label in enumerate(what):
        assert _equal(stashed[index], drawn[index]), f"{name}: the {label} differ from the drawn mask's run"


def test_the_mask_bits_scopes_refuse_nesting_leftovers_and_strangers():
    """keeping_mask_bits and given_mask_bits refuse to run inside either; a recompute given more bits than it takes,
    fewer, or bits of another shape raises."""
    unfolded, _, x, _ = _fold_linears("o", *FOLD_SHAPES["o"][0])
    torch.cuda.manual_seed(5)
    with torch.no_grad(), lora_kernels.keeping_mask_bits() as bits:
        outs, lows = shared_input_linears(x, unfolded)
    assert len(bits) == 1, f"the forward kept {len(bits)} bits tensors, not one"
    refusals = (
        (RuntimeError, [bits[0], bits[0]]),
        (RuntimeError, []),
        (ValueError, [bits[0][:, 1:]]),
    )
    try:
        for error, given in refusals:
            torch.cuda.manual_seed(5)
            try:
                with torch.no_grad(), lora_kernels.given_mask_bits(given):
                    shared_input_linears(x, unfolded, outs, lows)
            except error:
                continue
            raise AssertionError(f"given_mask_bits raised no {error.__name__} on {len(given)} bits")
    finally:
        dropout_mask._kept.clear()
    for nested in (lora_kernels.keeping_mask_bits, lambda: lora_kernels.given_mask_bits([])):
        for inner in (lora_kernels.keeping_mask_bits, lambda: lora_kernels.given_mask_bits([])):
            with nested():
                try:
                    with inner():
                        pass
                except RuntimeError:
                    continue
            raise AssertionError("a scope of the masks' bits ran inside another")


def _dropout_backward_reads(run):
    """``run()``, and whether each call of the fused dropout's backward, plain or on a SiLU GLU, read its masks as
    bits."""
    plain = mock.patch.object(lora_kernels, "_dropout_grads", wraps=lora_kernels._dropout_grads)
    glu = mock.patch.object(lora_kernels, "_glu_dropout_grads", wraps=lora_kernels._glu_dropout_grads)
    with plain as plain_calls, glu as glu_calls:
        result = run()
    calls = [(call, 6) for call in plain_calls.call_args_list] + [(call, 7) for call in glu_calls.call_args_list]
    reads = [(call.args[at] if len(call.args) > at else call.kwargs.get("bits")) is not None for call, at in calls]
    return result, reads


def test_a_recompute_keeps_its_masks_for_the_backward():
    """Under non-reentrant gradient checkpointing and HALO_KEEP_DROPOUT_BITS=1, a layer's recompute keeps the dropout
    masks its fused forwards rebuild as bits, and the backward right after it reads them in place of drawing them
    again, wherever a backward inside storing_dropout_bits reads stored ones: the loss and output equal those of a
    step with the knob unset, which reads no bits, and every gradient those of the step that stores its masks, bit
    for bit; no bits stay kept after the step, and with the kept bits inverted the A gradients differ. The tiny
    model's rank runs the Triton kernels, whose binaries on bits and on drawn masks can round an element of an A
    gradient one bf16 step apart, so the gradients are held to the step that stores its masks."""
    model = _tiny_model(torch.bfloat16)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokens = _tokens(70)

    def step():
        return _model_run(model, "1", tokens)

    with mock.patch.dict(os.environ):
        os.environ.pop("HALO_KEEP_DROPOUT_BITS", None)
        drawn, drawn_reads = _dropout_backward_reads(step)
    with mock.patch.dict(os.environ, {"HALO_KEEP_DROPOUT_BITS": "1"}):
        kept, kept_reads = _dropout_backward_reads(step)
    assert not dropout_mask._kept, "bits stayed kept after the step"
    with storing_dropout_bits():
        stored, stored_reads = _dropout_backward_reads(step)
    assert drawn_reads and not any(drawn_reads), "a backward with HALO_KEEP_DROPOUT_BITS unset read bits"
    assert any(stored_reads) and kept_reads == stored_reads, f"reads of kept bits {kept_reads}, stored {stored_reads}"
    assert torch.equal(kept[0], drawn[0]) and torch.equal(kept[1], drawn[1]), "the loss or output differs"
    assert kept[2].keys() == stored[2].keys()
    for name, grad in kept[2].items():
        assert torch.equal(grad, stored[2][name]), f"{name}'s gradient differs from the stored masks' step"
    take = lora_kernels.take_kept_bits

    def inverted(shape, draws):
        bits = take(shape, draws)
        return None if bits is None else ~bits

    with (
        mock.patch.object(lora_kernels, "take_kept_bits", inverted),
        mock.patch.dict(os.environ, {"HALO_KEEP_DROPOUT_BITS": "1"}),
    ):
        other = step()
    assert any(not torch.equal(other[2][name], grad) for name, grad in kept[2].items() if "lora_A" in name), (
        "the A gradients ignored the kept bits"
    )


def test_the_fold_relays_every_frozen_weight_in_address_order():
    """The fold lays out the q, k, v, o, gate, up and down weights and copies each other frozen weight past the size it
    leaves alone into a storage of its own, reading them in the order their memory lies, not the modules', each
    keeping its values; the adapters stay where they are."""
    model = _tiny_model(torch.bfloat16)
    frozen = [p for p in model.parameters() if not p.requires_grad]
    # Copied last to first while the old copies stay, so their memory lies against the modules' order.
    copies = [p.data.clone() for p in reversed(frozen)]
    for p, moved in zip(reversed(frozen), copies, strict=True):
        p.data = moved
    del copies
    values = [p.detach().clone() for p in frozen]
    addresses = [p.data_ptr() for p in frozen]
    assert addresses != sorted(addresses), "the weights' memory lies in the modules' order, which tells nothing"
    adapters = {id(p): p.data_ptr() for p in model.parameters() if p.requires_grad}
    with mock.patch.object(family, "_SMALL_POOL_BYTES", 0), _CopyReads() as reads:
        assert family._fold_layers(model) == 7 * TINY_MUSE_GLIMMER_TEXT_CONFIG["num_hidden_layers"]
    assert reads.sources == sorted(addresses), "the relay read the weights out of the order their memory lies"
    for p, value, address in zip(frozen, values, addresses, strict=True):
        assert p.data_ptr() != address and torch.equal(p, value), "the relay left a weight or changed its values"
    assert all(p.data_ptr() == adapters[id(p)] for p in model.parameters() if p.requires_grad), "an adapter moved"
    storages = [p.untyped_storage().data_ptr() for p in model.parameters()]
    assert len(set(storages)) == len(storages), "two weights share a storage after the relay"


def test_the_relay_refuses_a_weight_twice_or_a_trainable_one():
    """Each refusal comes before the relay moves any weight."""
    weight = nn.Parameter(torch.randn(64, 32, device="cuda"), requires_grad=False)
    trainable = nn.Parameter(torch.randn(64, 32, device="cuda"))
    address = weight.data_ptr()
    for moves, others in (([(weight, 8, 0), (weight, 8, 0)], []), ([(weight, 8, 0)], [weight]), ([], [trainable])):
        try:
            lora_kernels.relay_weights(moves, others)
        except ValueError:
            continue
        raise AssertionError(f"the relay took {len(moves)} moves and {len(others)} others it should refuse")
    assert weight.data_ptr() == address, "a refused relay moved a weight"


def test_the_fold_copies_each_b_beside_its_weight():
    """One launch copies up to three Bs, of row counts off its tile, into their windows of wider buffers, as copy_ would,
    leaving every other column; a B laid out apart copies through copy_."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    for rank, rows in ((8, (300,)), (64, (4096, 256, 256)), (64, (19968, 19968)), (128, (65, 1))):
        sources = [torch.randn(n, rank, device="cuda", generator=generator).to(torch.bfloat16) for n in rows]
        buffers = [torch.randn(n, 1000 + rank, device="cuda", generator=generator).to(torch.bfloat16) for n in rows]
        columns = [(0, 1000, 504)[index] for index in range(len(rows))]
        want = [buffer.clone() for buffer in buffers]
        for buffer, source, column in zip(want, sources, columns, strict=True):
            buffer[:, column : column + rank].copy_(source)
        targets = [buffer[:, column : column + rank] for buffer, column in zip(buffers, columns, strict=True)]
        lora_kernels.copy_into_folds(sources, targets)
        assert all(torch.equal(got, wanted) for got, wanted in zip(buffers, want, strict=True)), (rank, rows)
    source = torch.randn(64, 32, device="cuda").to(torch.bfloat16).t()
    buffer = torch.zeros(32, 128, device="cuda", dtype=torch.bfloat16)
    lora_kernels.copy_into_folds([source], [buffer[:, 8:72]])
    assert torch.equal(buffer[:, 8:72], source) and not buffer[:, :8].any(), "a transposed B copied wrong"


def test_the_norm_writes_into_a_wider_buffer():
    """A sandwich norm written into a view of a wider buffer equals it written alone bit for bit, and so does the input
    gradient, the norm's taken as laid out in a wider buffer too; a buffer of another shape or of rows out of line
    raises."""
    generator = torch.Generator(device="cuda").manual_seed(6)
    x, cotangent = (torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(2))
    weight = (torch.randn(136, generator=generator, device="cuda") / 4).to(torch.bfloat16)
    results = []
    for wide in (False, True):
        inputs = x.detach().clone().requires_grad_()
        into = torch.empty(2, 48, 136 + 24, device="cuda", dtype=torch.bfloat16)[..., :136] if wide else None
        normed = sandwich_norm.sandwich_norm(inputs, weight, 1e-6, into)
        assert not wide or normed.data_ptr() == into.data_ptr(), "the norm went elsewhere than the buffer given"
        grad = cotangent
        if wide:
            grad = torch.zeros(2, 48, 136 + 40, device="cuda", dtype=torch.bfloat16)[..., 16:152]
            grad.copy_(cotangent)
        normed.backward(grad)
        results.append((normed.detach(), inputs.grad))
    for name, got, want in zip(("normed", "input grad"), results[1], results[0], strict=True):
        assert torch.equal(got, want), f"the norm's {name} differs written into a wider buffer"
    wider = torch.empty(2, 48, 136 + 24, device="cuda", dtype=torch.bfloat16)
    for bad in (wider[..., :128], wider[..., 1:137]):
        try:
            sandwich_norm.sandwich_norm(x, weight, 1e-6, bad)
        except ValueError:
            continue
        raise AssertionError(f"the norm wrote into a buffer of shape {tuple(bad.shape)} at strides {bad.stride()}")


def test_the_norm_passing_its_input_sums_both_gradients():
    """A sandwich norm that passes its input on hands on the input's own memory, and its backward sums the gradient of
    what it passed into the input's gradient bit for bit as autograd adds a norm's gradient and the input's own, written
    alone or into a wider buffer. Without the passed gradient the input's would differ."""
    generator = torch.Generator(device="cuda").manual_seed(9)
    x, cotangent, passed = (
        torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(3)
    )
    weight = (torch.randn(136, generator=generator, device="cuda") / 4).to(torch.bfloat16)
    for wide in (False, True):
        buffers = [torch.empty(2, 48, 136 + 24, device="cuda", dtype=torch.bfloat16)[..., :136] for _ in range(2)]
        inputs, reference = (x.detach().clone().requires_grad_() for _ in range(2))
        grad = cotangent
        if wide:
            # Laid out as the projections after the norm read a wider buffer.
            grad = torch.zeros(2, 48, 136 + 40, device="cuda", dtype=torch.bfloat16)[..., 16:152]
            grad.copy_(cotangent)
        normed, handed_on = sandwich_norm.sandwich_norm(
            inputs, weight, 1e-6, buffers[0] if wide else None, passes_input=True
        )
        assert handed_on.data_ptr() == inputs.data_ptr() and torch.equal(handed_on, x), "the norm passed on a copy"
        torch.autograd.backward((normed, handed_on), (grad, passed))
        want = sandwich_norm.sandwich_norm(reference, weight, 1e-6, buffers[1] if wide else None)
        torch.autograd.backward((want, reference), (grad, passed))
        assert torch.equal(normed, want), f"wide={wide}: the norm differs passing its input on"
        assert torch.equal(inputs.grad, reference.grad), f"wide={wide}: the input's summed gradient differs"
        alone = x.detach().clone().requires_grad_()
        sandwich_norm.sandwich_norm(alone, weight, 1e-6).backward(cotangent)
        assert not torch.equal(alone.grad, inputs.grad), "the passed gradient changed nothing: the check is blind"


def test_the_next_norm_writes_into_a_wider_buffer():
    """The next norm of a sandwich residual written into a view of a wider buffer equals it written alone bit for bit,
    and so do the gradients, the next norm's taken as laid out in a wider buffer too."""
    generator = torch.Generator(device="cuda").manual_seed(3)
    x, residual = (torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(2))
    weight, next_weight = (
        torch.randn(136, generator=generator, device="cuda").to(torch.bfloat16) / 4 for _ in range(2)
    )
    cotangent, next_cotangent = (
        torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(2)
    )
    results = []
    for wide in (False, True):
        inputs = [t.detach().clone().requires_grad_() for t in (x, residual)]
        into = torch.empty(2, 48, 136 + 24, device="cuda", dtype=torch.bfloat16)[..., 8:144] if wide else None
        out, normed = sandwich_norm.sandwich_residual(*inputs, weight, 1e-6, next_weight, 1e-6, into)
        assert not wide or normed.data_ptr() == into.data_ptr(), "the next norm went elsewhere than the buffer given"
        grad = next_cotangent
        if wide:
            grad = torch.zeros(2, 48, 136 + 40, device="cuda", dtype=torch.bfloat16)[..., 16:152]
            grad.copy_(next_cotangent)
        torch.autograd.backward((out, normed), (cotangent, grad))
        results.append((out.detach(), normed.detach(), *(t.grad for t in inputs)))
    for name, got, want in zip(("sum", "normed", "input grad", "residual grad"), results[1], results[0], strict=True):
        assert torch.equal(got, want), f"the {name} differs written into a wider buffer"


def test_the_last_norm_given_its_rstd_launches_nothing():
    """A sandwich residual given the reciprocal standard deviations a call on the same input wrote, its sum unread,
    launches no kernel, and its gradients equal that call's bit for bit. It refuses an unread sum without them, or
    beside a next norm, whose backward reads the sum."""
    generator = torch.Generator(device="cuda").manual_seed(4)
    x, residual, cotangent = (
        torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(3)
    )
    weight = torch.randn(136, generator=generator, device="cuda").to(torch.bfloat16) / 4
    rstd = torch.empty(96, device="cuda", dtype=torch.float32)
    grads = []
    for unread in (False, True):
        inputs = [t.detach().clone().requires_grad_() for t in (x, residual)]
        with mock.patch.object(sandwich_norm, "launch", wraps=sandwich_norm.launch) as launched:
            out = sandwich_norm.sandwich_residual(*inputs, weight, 1e-6, rstd=rstd, sum_unread=unread)
        assert launched.call_count == int(not unread), f"{launched.call_count} launches, the sum unread: {unread}"
        out.backward(cotangent)
        grads.append([t.grad for t in inputs])
    for name, got, want in zip(("input grad", "residual grad"), grads[1], grads[0], strict=True):
        assert torch.equal(got, want), f"the {name} differs given the reciprocal standard deviations"
    for kwargs in ({"sum_unread": True}, {"rstd": rstd, "sum_unread": True, "next_weight": weight}):
        try:
            sandwich_norm.sandwich_residual(x, residual, weight, 1e-6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"sandwich_residual left the sum unwritten given {sorted(kwargs)}")


def test_the_passing_norm_writes_its_input_grad_into_a_given_buffer():
    """Given a buffer for the gradient of the input it passes on, a norm's backward writes that gradient there and
    returns it there, equal bit for bit to the one it makes alone; a norm on another input leaves the buffer as it was.
    A buffer of another shape or dtype, or not contiguous, raises, and so does one given inside another."""
    generator = torch.Generator(device="cuda").manual_seed(4)
    x, cotangent, passed = (
        torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(3)
    )
    weight = torch.randn(136, generator=generator, device="cuda").to(torch.bfloat16) / 4

    def input_grad(leaf, given):
        normed, passed_on = sandwich_norm.sandwich_norm(leaf, weight, 1e-6, passes_input=True)
        with sandwich_norm.writing_input_grad_into(*given) if given else contextlib.nullcontext():
            (grad,) = torch.autograd.grad((normed, passed_on), leaf, (cotangent, passed))
        return grad

    alone = input_grad(x.detach().clone().requires_grad_(), None)
    leaf, buffer = x.detach().clone().requires_grad_(), torch.full_like(x, float("nan"))
    grad = input_grad(leaf, (leaf, buffer))
    assert grad.data_ptr() == buffer.data_ptr(), "the norm wrote the input's gradient elsewhere than the buffer given"
    assert torch.equal(grad, alone), "the input's gradient differs written into the buffer given"
    buffer = torch.full_like(x, float("nan"))
    grad = input_grad(x.detach().clone().requires_grad_(), (x, buffer))
    assert grad.data_ptr() != buffer.data_ptr() and buffer.isnan().all(), "a norm on another input took the buffer"
    assert torch.equal(grad, alone), "a norm on another input gave another gradient"
    wider = torch.empty(2, 48, 136 + 8, device="cuda", dtype=torch.bfloat16)
    for bad in (buffer[:1], buffer.float(), wider[..., :136]):
        try:
            with sandwich_norm.writing_input_grad_into(x, bad):
                pass
        except ValueError:
            continue
        raise AssertionError(f"writing_input_grad_into took a {bad.dtype} {tuple(bad.shape)} {bad.stride()} buffer")
    with sandwich_norm.writing_input_grad_into(x, buffer):
        try:
            with sandwich_norm.writing_input_grad_into(x, buffer):
                pass
        except RuntimeError:
            return
    raise AssertionError("writing_input_grad_into took a buffer inside another")


def test_the_sigmoid_gate_writes_into_a_wider_buffer():
    """The attention's sigmoid gate written into a view of a wider buffer equals it written alone bit for bit, and so
    do its gradients, taken as laid out in a wider buffer too; a buffer of another shape or of rows out of line raises."""
    generator = torch.Generator(device="cuda").manual_seed(4)
    x, gate, cotangent = (
        torch.randn(2, 48, 136, generator=generator, device="cuda").to(torch.bfloat16) for _ in range(3)
    )
    results = []
    for wide in (False, True):
        inputs = [t.detach().clone().requires_grad_() for t in (x, gate)]
        into = torch.empty(2, 48, 136 + 24, device="cuda", dtype=torch.bfloat16)[..., :136] if wide else None
        out = gated_attention.sigmoid_gate(*inputs, into)
        assert not wide or out.data_ptr() == into.data_ptr(), "the gate wrote elsewhere than the buffer given"
        grad = cotangent
        if wide:
            grad = torch.zeros(2, 48, 136 + 40, device="cuda", dtype=torch.bfloat16)[..., 16:152]
            grad.copy_(cotangent)
        out.backward(grad)
        results.append((out.detach(), *(t.grad for t in inputs)))
    for name, got, want in zip(("output", "input grad", "gate grad"), results[1], results[0], strict=True):
        assert torch.equal(got, want), f"the gate's {name} differs written into a wider buffer"
    wider = torch.empty(2, 48, 136 + 24, device="cuda", dtype=torch.bfloat16)
    for bad in (wider[..., :128], wider[..., 1:137]):
        try:
            gated_attention.sigmoid_gate(x, gate, bad)
        except ValueError:
            continue
        raise AssertionError(f"the gate wrote into a buffer of shape {tuple(bad.shape)} at strides {bad.stride()}")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    family.apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        for rank in RANKS:
            for dropout in (0.0, DROPOUT):
                record_check(
                    checks,
                    f"lora[{dtype}, rank={rank}, p={dropout}]",
                    lambda: test_lora_linear_matches_peft(dtype, rank, dropout),
                )
    record_check(checks, "lora_negative_control", test_a_wrong_mask_fails_the_bound)
    for fused in (True, False):
        record_check(
            checks,
            f"lora_known_output[fused={fused}]",
            lambda: test_a_known_output_skips_the_projection_and_keeps_the_gradients(fused),
        )
    record_check(checks, "frozen_linear", test_a_frozen_linear_runs_the_product_f_linear_runs)
    for fused in (True, False):
        record_check(
            checks,
            f"shared_input_linears[fused={fused}]",
            lambda: test_linears_on_one_input_match_each_alone(fused),
        )
    record_check(
        checks, "down_fold_stops_where_its_gemms_ran_slower", test_the_down_fold_stops_where_its_gemms_ran_slower
    )
    for shape in FOLD_SHAPES["gate_up"]:
        record_check(
            checks, f"pair_fold_silu_glu{shape}", lambda: test_the_pair_fold_writes_the_silu_glu_in_ups_gemm(*shape)
        )
    for shape in GLU_DOWN_SHAPES:
        record_check(
            checks,
            f"silu_glu_linear{shape}",
            lambda: test_a_linear_on_a_silu_glu_takes_its_gradients_from_gate_and_up(*shape),
        )
    for shape in GLU_FOLD_SHAPES:
        record_check(
            checks,
            f"silu_glu_linear_folded{shape}",
            lambda: test_a_folded_linear_on_a_silu_glu_takes_the_folds_gradients(*shape),
        )
    for shape in GLU_FOLD_SHAPES[:2]:
        record_check(
            checks,
            f"silu_glu_linear_folded{shape}_grads_into_views",
            lambda: test_a_folded_linear_on_a_silu_glu_writes_its_gradients_into_given_views(*shape),
        )
    record_check(checks, "glu_dropout_backward_rows_apart", test_the_glu_dropout_backward_reads_rows_apart)
    for rows, width in GLU_GLUON_SHAPES:
        record_check(
            checks,
            f"gluon_glu_backward_is_triton[{rows}x{width}]",
            lambda r=rows, w=width: test_the_gluon_glu_dropout_backward_is_the_triton_kernels(r, w),
        )
    for rows, width in GLU_GLUON_STORED_SHAPES:
        record_check(
            checks,
            f"gluon_glu_backward_is_triton[{rows}x{width}, stored]",
            lambda r=rows, w=width: test_the_gluon_glu_dropout_backward_is_the_triton_kernels(r, w, False),
        )
    for rows, width in GLU_GLUON_SHAPES:
        record_check(
            checks,
            f"gluon_glu_backward_forward_bits[{rows}x{width}]",
            lambda r=rows, w=width: test_the_gluon_glu_backward_on_forward_bits_is_the_drawn_one(r, w),
        )
    record_check(
        checks, "gluon_glu_backward_captured", test_a_captured_gluon_glu_dropout_backward_replays_the_eager_gradients
    )
    record_check(checks, "gluon_glu_backward_warm", test_the_glu_warm_up_builds_the_gluon_kernel_a_call_takes)
    for rows, width in GATE_GLUON_SHAPES:
        record_check(
            checks,
            f"gluon_gate_backward_is_triton[{rows}x{width}]",
            lambda r=rows, w=width: test_the_gluon_glu_dropout_backward_is_the_triton_kernels(r, w, True, True),
        )
    for rows, width in GATE_GLUON_STORED_SHAPES:
        record_check(
            checks,
            f"gluon_gate_backward_is_triton[{rows}x{width}, stored]",
            lambda r=rows, w=width: test_the_gluon_glu_dropout_backward_is_the_triton_kernels(r, w, False, True),
        )
    record_check(checks, "gluon_gate_backward_warm", test_the_gate_warm_up_builds_the_gluon_kernel_a_call_takes)
    record_check(checks, "gate_fold_refusals", test_the_gate_fold_refuses_what_it_does_not_run)
    for shape in GATE_FOLD_SHAPES:
        record_check(
            checks,
            f"sigmoid_gate_linear{shape}",
            lambda s=shape: test_o_on_the_sigmoid_gate_takes_its_gradients_from_the_gate(*s),
        )
    record_check(checks, "silu_glu_linear_refusals", test_silu_glu_linear_refuses_what_it_does_not_run)
    record_check(checks, "mlp_runs_down_on_the_glus_inputs", test_the_mlp_runs_down_on_the_glus_inputs)
    for kind, shapes in FOLD_SHAPES.items():
        for shape in shapes:
            record_check(
                checks, f"folded[{kind}]{shape}", lambda: test_folded_projections_match_them_unfolded(kind, *shape)
            )
        for shape in shapes:
            record_check(
                checks,
                f"folded[{kind}]{shape}_grads_into_views",
                lambda: test_folded_projections_write_their_gradients_into_given_views(kind, *shape),
            )
        record_check(
            checks, f"folded[{kind}]_reads_updated_b", lambda: test_folded_projections_read_b_after_an_update(kind)
        )
        record_check(
            checks,
            f"folded[{kind}]_given_results",
            lambda: test_folded_projections_given_their_results_keep_their_gradients(kind),
        )
        record_check(
            checks,
            f"refused_fold[{kind}]_draws_contiguous",
            lambda: test_an_input_laid_out_for_a_refused_fold_draws_as_a_contiguous_one(kind),
        )
        for shape in shapes:
            record_check(
                checks, f"bits[{kind}]{shape[:2]}", lambda: test_masks_stored_as_bits_change_no_result(kind, shape)
            )
    for kind, shape in KEPT_FOLD_SHAPES:
        record_check(
            checks,
            f"kept_bits[{kind}]{shape[:2]}",
            lambda k=kind, s=shape: test_a_folded_recompute_keeps_its_masks_for_the_backward(k, s),
        )
        record_check(
            checks,
            f"stashed_bits[{kind}]{shape[:2]}",
            lambda k=kind, s=shape: test_a_recompute_given_the_masks_bits_its_forward_kept_draws_no_mask(k, s),
        )
    for shape in STASHED_GLU_SHAPES:
        record_check(
            checks,
            f"stashed_bits[glu]{shape[:2]}",
            lambda s=shape: test_a_glu_recompute_given_the_masks_bits_its_forward_kept_draws_no_mask(*s),
        )
    record_check(checks, "mask_bits_scopes_refuse", test_the_mask_bits_scopes_refuse_nesting_leftovers_and_strangers)
    record_check(checks, "fold_relays_in_address_order", test_the_fold_relays_every_frozen_weight_in_address_order)
    record_check(checks, "relay_refusals", test_the_relay_refuses_a_weight_twice_or_a_trainable_one)
    record_check(checks, "fold_b_copies", test_the_fold_copies_each_b_beside_its_weight)
    record_check(checks, "norm_passing_input_sums_gradients", test_the_norm_passing_its_input_sums_both_gradients)
    record_check(checks, "rotary_tables_match_upstream", test_the_rotary_tables_match_upstreams_bit_for_bit)
    record_check(checks, "norm_into_wider_buffer", test_the_norm_writes_into_a_wider_buffer)
    record_check(checks, "next_norm_into_wider_buffer", test_the_next_norm_writes_into_a_wider_buffer)
    record_check(checks, "last_norm_given_rstd_launches_nothing", test_the_last_norm_given_its_rstd_launches_nothing)
    record_check(
        checks, "passing_norm_input_grad_into", test_the_passing_norm_writes_its_input_grad_into_a_given_buffer
    )
    record_check(checks, "sigmoid_gate_into_wider_buffer", test_the_sigmoid_gate_writes_into_a_wider_buffer)
    model = _tiny_model(torch.float32)
    record_check(checks, "model_fp32", lambda: test_model_matches_upstream_in_fp32(copy.deepcopy(model)))
    for reentrant in (True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: test_checkpointing_matches_the_plain_backward(copy.deepcopy(model), reentrant),
        )
    record_check(checks, "recompute_keeps_masks", test_a_recompute_keeps_its_masks_for_the_backward)
    record_check(checks, "model_bf16", test_model_in_bf16_is_no_worse_than_upstream)
    record_check(checks, "folded_mlp_glu_from_up", test_the_folded_mlp_takes_its_glu_from_ups_gemm)
    record_check(checks, "hooked_module", lambda: test_a_hooked_module_runs_upstream(copy.deepcopy(model)))
    record_check(checks, "adapted_gate_draw_order", test_an_adapted_gate_draws_after_the_attention)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up)
    record_check(checks, "no_warm_up_compiles", test_a_removed_warm_up_is_caught_by_the_count)
    record_check(checks, "warm_up_folded_widths", test_the_warm_up_builds_each_folded_gemms_width)
    record_check(checks, "flash_composite_builds_no_masks", test_a_flash_composite_call_builds_no_masks)
    record_check(checks, "fused_head_reads_mask_with_targets", test_a_fused_head_call_reads_its_mask_with_its_targets)
    return {"checks": checks}


if __name__ == "__main__":
    run()
