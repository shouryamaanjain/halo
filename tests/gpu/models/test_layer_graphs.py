#!/usr/bin/env python
"""Muse Glimmer's decoder layers replaying CUDA graphs, and recomputing around stashed MLP outputs, against the same
optimizer steps run eagerly under FA3's deterministic backward, losses and adapter weights bit for bit: captures after
three steps alike, kept activations, recompute graphs, the replay clock, each replay reading the last one's result in
place, gradient accumulation and two forwards before a backward; what closes or refuses captures; and the eager stash's
budget, keys and stand-down, and the frozen weights it holds on the host from a layer's forward to its recompute."""

import contextlib
import copy
import gc
import os
import types
import weakref
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels import gated_attention, lora_linear, projection_gemm, sandwich_norm, weight_codec
from halo.kernels.projection_gemm import QuackTile
from halo.models import layer_graphs, recompute_stash
from halo.models.attention.fa3_varlen import install_flash_attention_3_direct_varlen
from halo.models.families import muse_glimmer as family
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import fro_rel_err

# The benchmark row's targets: every attention and MLP projection but the attention's gate, a plain frozen linear.
TARGETS = r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
LAYERS = TINY_MUSE_GLIMMER_TEXT_CONFIG["num_hidden_layers"]
LENGTH = 96
# The optimizer step whose forward captures: three steps alike come first.
CAPTURE_STEP = layer_graphs.STABLE_STEPS
# The optimizer step whose forward first stashes eagerly.
STASH_STEP = recompute_stash.MEASURED_STEPS
# Bytes a held copy back moves from pinned host memory on the side stream ahead of each weight's planes, about 18 ms over
# the H100 host's link, so a decode that did not wait for its copy runs while the copy is under way.
DELAY_BYTES = 256 * 2**20
# FA3 has no kernel for the tiny config's head_dim of 32.
HEAD_DIM = 64
RANK = 8
# A layer's stashed outputs at LENGTH tokens in the stash's order: the MLP's down, gate and up projections, then the
# attention's q, k, v, gate and o, the first stashed with the low-rank activations of the seven LoRA projections and
# the last norm's reciprocal standard deviations, the last with the attention's output and log-sum-exp and the seven
# projections' dropout masks as bits, a bit an input element: q, k, v, gate's and up's on the hidden width, o's on
# the heads' and down's on the MLP's.
_LOW_RANK_BYTES = 7 * LENGTH * RANK * torch.bfloat16.itemsize + family._rstd_bytes(LENGTH)
_ATTENTION_BYTES = (
    LENGTH * TINY_MUSE_GLIMMER_TEXT_CONFIG["num_attention_heads"] * (HEAD_DIM * torch.bfloat16.itemsize + 4)
)
_BITS_BYTES = (
    LENGTH
    * (
        5 * TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"]
        + TINY_MUSE_GLIMMER_TEXT_CONFIG["num_attention_heads"] * HEAD_DIM
        + TINY_MUSE_GLIMMER_TEXT_CONFIG["intermediate_size"]
    )
    // 8
)
# The tensors those bits come in, one a launch of the fused dropout: q, k and v's, o's, gate and up's, and down's.
_BITS_TENSORS = 4
_WIDTHS = (
    TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"],
    TINY_MUSE_GLIMMER_TEXT_CONFIG["intermediate_size"],
    TINY_MUSE_GLIMMER_TEXT_CONFIG["intermediate_size"],
    TINY_MUSE_GLIMMER_TEXT_CONFIG["num_attention_heads"] * HEAD_DIM,
    TINY_MUSE_GLIMMER_TEXT_CONFIG["num_key_value_heads"] * HEAD_DIM,
    TINY_MUSE_GLIMMER_TEXT_CONFIG["num_key_value_heads"] * HEAD_DIM,
    TINY_MUSE_GLIMMER_TEXT_CONFIG["num_attention_heads"] * HEAD_DIM,
    TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"],
)
STASH_SIZES = tuple(
    LENGTH * width * torch.bfloat16.itemsize
    + _LOW_RANK_BYTES * (i == 0)
    + (_ATTENTION_BYTES + _BITS_BYTES) * (i == len(_WIDTHS) - 1)
    for i, width in enumerate(_WIDTHS)
)
FIRST_STASH_BYTES, FULL_STASH_BYTES = STASH_SIZES[0], sum(STASH_SIZES)
REST_STASH_BYTES = FULL_STASH_BYTES - FIRST_STASH_BYTES


def _model(rank_pattern: dict | None = None) -> torch.nn.Module:
    torch.manual_seed(0)
    config = MuseGlimmerTextConfig(**{**TINY_MUSE_GLIMMER_TEXT_CONFIG, "head_dim": HEAD_DIM})
    config._attn_implementation = "flash_attention_3"
    model = glimmer.MuseGlimmerTextModel(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "layernorm" in name:
                parameter.normal_(std=0.1)
    model = get_peft_model(
        model,
        LoraConfig(
            target_modules=TARGETS, r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, rank_pattern=rank_pattern or {}
        ),
        autocast_adapter_dtype=False,
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    model = model.to("cuda", torch.bfloat16)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model.train()


def _batch(length: int, seed: int) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(TINY_MUSE_GLIMMER_TEXT_CONFIG["vocab_size"], (1, length), generator=generator).cuda()
    bounds = torch.tensor([0, length], dtype=torch.int32, device="cuda")
    kwargs = {
        "position_ids": torch.arange(length, device="cuda")[None],
        "cu_seq_lens_q": bounds,
        "cu_seq_lens_k": bounds,
        "max_length_q": length,
        "max_length_k": length,
    }
    target = torch.randn(1, length, TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"], generator=generator).cuda()
    return tokens, kwargs, target


def _batches(count: int, length: int = LENGTH) -> list[list[tuple]]:
    """One batch an optimizer step."""
    return [[_batch(length, seed)] for seed in range(count)]


def _loss(model, batch) -> torch.Tensor:
    tokens, kwargs, target = batch
    out = model(input_ids=tokens, use_cache=False, **kwargs).last_hidden_state
    return (out.float() * target).mean()


def _first_adapter_weight(model) -> torch.nn.Parameter:
    return next(p for name, p in model.named_parameters() if name.endswith("lora_A.default.weight"))


def _layers(model) -> torch.nn.ModuleList:
    return model.base_model.model.layers


@contextlib.contextmanager
def _session(graphs: bool, host_weights: bool = False, codec: bool = True, resident: bool = False):
    """A fresh process-wide graph session and stash budget, the last ones' optimizer hooks removed, the knobs and FA3's
    deterministic backward. ``resident`` lets the calls after the held ones keep their planes on the device."""
    for hook in (layer_graphs._session._hook, recompute_stash._budget._hook):
        if hook is not None:
            hook.remove()
    layer_graphs._session = layer_graphs._Session()
    recompute_stash._budget = recompute_stash._Budget()
    env = {
        "HALO_LAYER_GRAPHS": "1" if graphs else "0",
        "HALO_HOST_WEIGHTS": "1" if host_weights else "0",
        "HALO_HOST_WEIGHT_CODEC": "1" if codec else "0",
        "HALO_RESIDENT_PLANES": "1" if resident else "0",
        "FLASH_ATTENTION_DETERMINISTIC": "1",
    }
    with mock.patch.dict(os.environ, env):
        yield layer_graphs._session


def _train(
    model,
    steps: list[list[tuple]],
    graphs: bool,
    seed: int = 1234,
    watch=None,
    accumulate: bool = False,
    before_backward=None,
    host_weights: bool = False,
    fold: bool = False,
    codec: bool = True,
    resident: bool = False,
):
    """One optimizer step per entry of ``steps``: its batches' losses summed before one backward, or with
    ``accumulate`` a backward each. Returns the losses, the adapter weights after and the session; ``watch(step,
    session)`` runs after each step, and ``before_backward(step)`` between a summed loss's forwards and its backward.
    ``host_weights`` lets the eager stash hold frozen weights on the host, copied back as 12-bit planes with ``codec``,
    the calls after those keeping their planes on the device with ``resident``, and ``fold`` lays out ``model``'s q, k,
    v, o, gate, up and down base weights for their fold first: a deepcopy lays them out contiguous again."""
    if fold:
        assert family._fold_layers(model) == 7 * LAYERS, "the fold laid out fewer than each layer's seven projections"
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    with _session(graphs, host_weights, codec, resident) as session:
        torch.cuda.manual_seed(seed)
        for index, batches in enumerate(steps):
            optimizer.zero_grad(set_to_none=True)
            if accumulate:
                loss = torch.zeros((), device="cuda")
                for batch in batches:
                    batch_loss = _loss(model, batch)
                    batch_loss.backward()
                    loss = loss + batch_loss.detach()
            else:
                loss = sum(_loss(model, batch) for batch in batches)
                if before_backward is not None:
                    before_backward(index)
                loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            if watch is not None:
                watch(index, session)
    weights = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    return losses, weights, session


def _captured_per_step(model, steps, **train) -> tuple[tuple, list[int]]:
    counts = []
    run = _train(model, steps, graphs=True, watch=lambda _, s: counts.append(len(s.captured)), **train)
    return run, counts


@contextlib.contextmanager
def _counting_replays():
    """Lists the forward and the recompute graphs' replays append to: a forward graph's at each call, and at each
    backward that found its activations or stashed output gone; a recompute graph's at each backward of a stashing
    layer."""
    replays = {"forward": [], "recompute": []}
    forward, recompute = layer_graphs._LayerGraphs.replay_forward, layer_graphs._LayerGraphs.replay_recompute

    def counted_forward(graphs, *args):
        replays["forward"].append(graphs.index)
        return forward(graphs, *args)

    def counted_recompute(graphs, *args):
        replays["recompute"].append(graphs.index)
        return recompute(graphs, *args)

    with (
        mock.patch.object(layer_graphs._LayerGraphs, "replay_forward", counted_forward),
        mock.patch.object(layer_graphs._LayerGraphs, "replay_recompute", counted_recompute),
    ):
        yield replays


def _replays_per_step(model, steps, **train) -> tuple[tuple, list[tuple[int, int]]]:
    """The run, and each step's forward and recompute graph replays."""
    with _counting_replays() as replays:
        totals = [(0, 0)]

        def watch(*_):
            totals.append((len(replays["forward"]), len(replays["recompute"])))

        run = _train(model, steps, graphs=True, watch=watch, **train)
    return run, [(f - pf, r - pr) for (pf, pr), (f, r) in zip(totals, totals[1:], strict=False)]


@contextlib.contextmanager
def _tracking_graphs():
    """Weak references to every layer's graphs captured inside, and the memory pools they were captured into."""
    built, pools = [], []
    capture = layer_graphs._LayerGraphs.capture

    def tracked(graphs, *args, **kwargs):
        built.append(weakref.ref(graphs))
        try:
            return capture(graphs, *args, **kwargs)
        finally:
            if (pool := layer_graphs._session.pool) is not None and pool not in pools:
                pools.append(pool)

    with mock.patch.object(layer_graphs._LayerGraphs, "capture", tracked):
        yield built, pools


def _graphs_of(session) -> list:
    return [layer.__dict__[layer_graphs._GRAPHS_ATTR] for layer in session.captured]


def _kept(session) -> int:
    return sum(graphs.keeps for graphs in _graphs_of(session))


def _stashing(session) -> int:
    return sum(graphs.stashes for graphs in _graphs_of(session))


def _same_run(eager, graphed) -> None:
    (eager_losses, eager_weights, _), (losses, weights, _) = eager, graphed
    assert len(losses) == len(eager_losses)
    for step, (got, want) in enumerate(zip(losses, eager_losses, strict=True)):
        assert torch.equal(got, want), f"step {step + 1}: loss {got.item()!r} where eager gave {want.item()!r}"
    assert weights.keys() == eager_weights.keys() and weights
    moved = [name for name in weights if not torch.equal(weights[name], eager_weights[name])]
    assert not moved, f"{len(moved)} adapter weights differ from the eager run's, {moved[0]} among them"


def _pool_segments(pool) -> list[dict]:
    """The segments of the graphs' memory pool ``pool`` the allocator still holds; none for no pool."""
    if pool is None:
        return []
    return [s for s in torch.cuda.memory._snapshot()["segments"] if tuple(s["segment_pool_id"]) == tuple(pool)]


def _live_in_pool(pool) -> int:
    """Bytes of the blocks in use in the graphs' memory pool ``pool``."""
    return sum(b["size"] for s in _pool_segments(pool) for b in s["blocks"] if b["state"] == "active_allocated")


def _freed(built: list, pools: list) -> None:
    """Every graph built is gone, and the allocator holds no memory of the pools they were captured into."""
    alive = sum(ref() is not None for ref in built)
    assert built and not alive, f"{alive} of {len(built)} layers' graphs outlived the close"
    left = [segment for pool in pools for segment in _pool_segments(pool)]
    assert pools and not left, (
        f"the close left {len(left)} segments of the graphs' pools, {sum(s['total_size'] for s in left)} bytes"
    )


def _eager(model, steps, **train) -> tuple:
    """The steps eagerly, with nothing stashed."""
    with mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}):
        return _train(copy.deepcopy(model), steps, graphs=False, **train)


def test_graphs_replay_the_eager_steps(model, **train) -> None:
    """Captures wait for three steps that made the same calls, then every layer replays, bit for bit."""
    steps = _batches(CAPTURE_STEP + 3)
    graphed, counts = _captured_per_step(copy.deepcopy(model), steps, **train)
    assert counts == [0] * CAPTURE_STEP + [LAYERS] * 3, counts
    assert graphed[2].closed is None, graphed[2].closed
    _same_run(_eager(model, steps, **train), graphed)


def test_each_backward_graph_writes_the_input_gradient_in_place(model) -> None:
    """The norm on each layer's input writes the input's gradient into the buffer the arriving gradient shares, and no
    backward graph's capture copies a gradient there, whether the layer keeps its activations, recomputes around its
    stash or replays its forward; bit for bit."""
    steps = _batches(CAPTURE_STEP + 3)
    eager = _eager(model, steps)
    capture, copy_ = layer_graphs._LayerGraphs.capture, torch.Tensor.copy_
    for env, kept, stashing in (
        ({}, LAYERS, 0),
        ({"HALO_LAYER_GRAPHS_KEEP": "0"}, 0, LAYERS),
        ({"HALO_LAYER_GRAPHS_KEEP": "0", "HALO_RECOMPUTE_STASH": "0"}, 0, 0),
    ):
        capturing, copied = [], []

        def tracked(graphs, *args, **kwargs):
            capturing.append(graphs)
            try:
                return capture(graphs, *args, **kwargs)
            finally:
                capturing.pop()

        def recorded(dst, src, *args, **kwargs):
            if capturing and dst.data_ptr() == capturing[-1].grad.tensor.data_ptr():
                copied.append(capturing[-1].index)
            return copy_(dst, src, *args, **kwargs)

        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(layer_graphs._LayerGraphs, "capture", tracked),
            mock.patch.object(torch.Tensor, "copy_", recorded),
        ):
            graphed, counts = _captured_per_step(copy.deepcopy(model), steps)
        session = graphed[2]
        assert counts == [0] * CAPTURE_STEP + [LAYERS] * 3, (env, counts)
        assert (_kept(session), _stashing(session)) == (kept, stashing), (env, _kept(session), _stashing(session))
        written = [graphs.grad_written for graphs in _graphs_of(session)]
        assert all(written) and not copied, (env, written, copied)
        _same_run(eager, graphed)


def test_a_layer_mixing_rebuilt_and_torch_masks_runs_eagerly() -> None:
    """A down projection whose adapter is too wide for the kernels to rebuild its dropout mask, beside projections
    whose masks they rebuild, keeps every layer eager, since one graph would draw both kinds from the same offsets; the
    steps match the eager ones bit for bit."""
    mixed = _model(rank_pattern={"down_proj": lora_linear._MAX_FUSED_RANK + 8})
    steps = _batches(CAPTURE_STEP + 2)
    graphed, counts = _captured_per_step(copy.deepcopy(mixed), steps)
    assert counts == [0] * len(steps), counts
    _same_run(_eager(mixed, steps), graphed)


def test_a_layer_with_a_backward_hook_runs_eagerly(model) -> None:
    """A full backward hook on a layer reads the gradient of its output once the layer's backward ran, where a replay
    writes the input's gradient over it, so that layer runs eagerly while the others replay; the hook reads the eager
    run's gradients and the steps match the eager ones bit for bit."""
    steps = _batches(CAPTURE_STEP + 2)

    def run(train_model, graphs: bool) -> tuple[tuple, list[int], list[torch.Tensor]]:
        seen, counts = [], []
        hook = _layers(train_model)[1].register_full_backward_hook(lambda m, gi, go: seen.append(go[0].clone()))
        try:
            if graphs:
                done, counts = _captured_per_step(train_model, steps)
            else:
                with mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}):
                    done = _train(train_model, steps, graphs=False)
        finally:
            hook.remove()
        return done, counts, seen

    eager, _, eager_seen = run(copy.deepcopy(model), graphs=False)
    graphed, counts, seen = run(copy.deepcopy(model), graphs=True)
    assert counts == [0] * CAPTURE_STEP + [LAYERS - 1] * 2, counts
    _same_run(eager, graphed)
    assert len(seen) == len(eager_seen) == len(steps), (len(seen), len(eager_seen))
    differ = [
        step for step, (got, want) in enumerate(zip(seen, eager_seen, strict=True)) if not torch.equal(got, want)
    ]
    assert not differ, f"the hook read another gradient of the layer's output at steps {differ}"


def test_another_step_restarts_the_count(model) -> None:
    """A step of another length between two alike breaks the run of steps a capture waits for."""
    lengths = [LENGTH, LENGTH, LENGTH + 32] + [LENGTH] * (CAPTURE_STEP + 1)
    steps = [[_batch(length, seed)] for seed, length in enumerate(lengths)]
    graphed, counts = _captured_per_step(copy.deepcopy(model), steps)
    assert counts == [0] * (len(lengths) - 1) + [LAYERS], counts
    _same_run(_eager(model, steps), graphed)


def test_each_backward_rebuilds_its_activations_as_the_capture_chose(model, **train) -> None:
    """Kept activations rebuild nothing; with the knob off every layer recomputes around its stashed MLP output; with
    the stash off too each one replays its forward."""
    steps = _batches(CAPTURE_STEP + 3)
    eager = _eager(model, steps, **train)
    kept, counts = _replays_per_step(copy.deepcopy(model), steps, **train)
    assert counts == [(0, 0)] * CAPTURE_STEP + [(LAYERS, 0)] * 3 and _kept(kept[2]) == LAYERS, counts
    _same_run(eager, kept)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}):
        stashed, counts = _replays_per_step(copy.deepcopy(model), steps, **train)
    assert counts == [(0, 0)] * CAPTURE_STEP + [(LAYERS, LAYERS)] * 3, counts
    assert _kept(stashed[2]) == 0 and _stashing(stashed[2]) == LAYERS, _stashing(stashed[2])
    _same_run(eager, stashed)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0", "HALO_RECOMPUTE_STASH": "0"}):
        replayed, counts = _replays_per_step(copy.deepcopy(model), steps, **train)
    assert counts == [(0, 0)] * CAPTURE_STEP + [(2 * LAYERS, 0)] * 3 and _stashing(replayed[2]) == 0, counts
    _same_run(eager, replayed)


def test_a_stashing_capture_holds_its_stash_alone(model) -> None:
    """Past their capture, layers that keep nothing hold nothing in the graphs' pool but each stashing layer's stashed
    outputs, all three where memory allows: none of the activations a forward graph's capture made, and no cuBLAS
    workspace."""
    steps = _batches(CAPTURE_STEP + 1)

    def held(stash: str) -> int:
        live = []
        with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0", "HALO_RECOMPUTE_STASH": stash}):
            watch = lambda _, session: live.append(_live_in_pool(session.pool))  # noqa: E731
            session = _train(copy.deepcopy(model), steps, graphs=True, watch=watch)[2]
        assert len(session.captured) == LAYERS and _stashing(session) == (LAYERS if stash == "1" else 0)
        return live[CAPTURE_STEP]

    assert (unstashed := held("0")) == 0, f"captures that keep nothing hold {unstashed} bytes in their pool"
    stashed = held("1")
    assert stashed == LAYERS * FULL_STASH_BYTES, f"stashing captures hold {stashed} bytes, not {LAYERS} full stashes'"


def test_each_capture_recomputes_around_the_outputs_it_stashed(model) -> None:
    """Captures stashing each count of outputs from one to all eight hold those alone in the pool and replay the eager
    steps bit for bit, the projections whose output is held skipping their product."""
    steps = _batches(CAPTURE_STEP + 2)
    live = []
    with (
        mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}),
        mock.patch.object(
            layer_graphs._Session, "stash_count", lambda session: 1 + len(session.captured) % len(STASH_SIZES)
        ),
    ):
        watch = lambda _, session: live.append(_live_in_pool(session.pool))  # noqa: E731
        graphed = _train(copy.deepcopy(model), steps, graphs=True, watch=watch)
    counts = [graphs.stashed_count for graphs in _graphs_of(graphed[2])]
    assert counts == [1 + index % len(STASH_SIZES) for index in range(LAYERS)], counts
    # The low-rank activations and the last norm's reciprocal standard deviations close each stash, in the first
    # output's bytes, and the attention's output and log-sum-exp and the masks' bits follow o's, in its bytes.
    closing = [count + 2 + (2 + _BITS_TENSORS) * (count == len(STASH_SIZES)) for count in counts]
    assert [len(graphs.stashed) for graphs in _graphs_of(graphed[2])] == closing
    want = sum(sum(STASH_SIZES[:count]) for count in counts)
    assert live[CAPTURE_STEP] == want, f"the captures hold {live[CAPTURE_STEP]} bytes in their pool, not {want}"
    _same_run(_eager(model, steps), graphed)


def _stand_in_capture(keeps: bool, count: int) -> types.SimpleNamespace:
    """A captured layer as the session's policies read it, its stash of ``count`` outputs closed by two other tensors,
    as the family's low-rank activations and last norm's reciprocal standard deviations close it."""
    layer = types.SimpleNamespace()
    graphs = types.SimpleNamespace(keeps=keeps, stashes=count > 0, stashed=(0,) * (count + 2), stashed_count=count)
    layer.__dict__[layer_graphs._GRAPHS_ATTR] = graphs
    return layer


def test_a_capture_stashes_what_fits_beside_each_later_ones_first(model) -> None:
    """The capture stashes all three outputs where they fit with each later capture's first beside them and the scratch
    a later recompute of the other two takes, fewer where only fewer do, and none where not even its first fits. Once a
    recompute graph took back its first output alone, the scratch is in the pool already. Until a capture stashed
    nothing, the first output's bytes stay free besides: that capture's recompute makes the first output in scratch."""
    sizes, later = (10, 40, 40), 5
    stashing, unstashed = _stand_in_capture(False, 1), _stand_in_capture(False, 0)
    for captured, scratch, margin in (([], 80, 10), ([stashing], 0, 10), ([stashing, unstashed], 0, 0)):
        session = layer_graphs._Session()
        session.previous = {("call", index) for index in range(len(captured) + later + 1)}
        session.captured = captured
        reserve = later * 10 + scratch + margin
        cases = ((90 + reserve, 3), (90 + reserve - 1, 2), (50 + reserve - 1, 1), (10 + margin - 1, 0))
        for budget, count in cases:
            with (
                mock.patch.object(layer_graphs, "stash_sizes", lambda: sizes),
                mock.patch.object(layer_graphs._Session, "fits", lambda _, extra=0, budget=budget: extra <= budget),
            ):
                assert session.stash_count() == count, (scratch, budget, session.stash_count(), count)


def test_kept_activations_leave_each_later_capture_its_whole_stash(model) -> None:
    """A capture keeps its activations only where two layers' fit beside every output each later capture may stash:
    the first capture's measured by an eager recompute before it, or tried where none was, and a later one's by the
    first capture that kept."""
    for kept, measured, asked_for in ((1000, 0, [2 * 1000 + 5 * 90]), (None, 700, [2 * 700 + 5 * 90]), (None, 0, [])):
        session = layer_graphs._Session()
        session.kept_bytes, session.activation_bytes = kept, measured
        session.previous = {("call", index) for index in range(6)}
        asked = []
        with (
            mock.patch.object(layer_graphs, "stash_sizes", lambda: (10, 40, 40)),
            mock.patch.object(layer_graphs._Session, "fits", lambda _, extra=0: asked.append(extra) or True),
        ):
            assert session.may_keep()
        assert asked == asked_for, (kept, measured, asked)


def test_an_eager_recompute_measures_a_layers_activations(model) -> None:
    """Before the first capture, each eager recompute's activations are measured: what the first capture keeps."""
    steps = _batches(CAPTURE_STEP + 1)
    measured = []
    watch = lambda index, session: measured.append((session.activation_bytes, session.kept_bytes))  # noqa: E731
    _train(copy.deepcopy(model), steps, graphs=True, watch=watch)
    activations, kept = measured[CAPTURE_STEP]
    assert measured[0][0] > 0 and activations == measured[CAPTURE_STEP - 1][0], measured
    assert kept is not None and abs(activations - kept) <= kept // 2, (activations, kept)


def test_a_budget_for_two_layers_keeps_two(model) -> None:
    """The gate's answer decides each capture: the first two keep, the rest recompute around their stash."""
    steps = _batches(CAPTURE_STEP + 3)
    with mock.patch.object(layer_graphs._Session, "may_keep", lambda session: _kept(session) < 2):
        graphed, counts = _replays_per_step(copy.deepcopy(model), steps)
    assert _kept(graphed[2]) == 2 and _stashing(graphed[2]) == LAYERS - 2, _kept(graphed[2])
    assert counts[CAPTURE_STEP:] == [(LAYERS, LAYERS - 2)] * 3, counts
    _same_run(_eager(model, steps), graphed)


def test_a_forward_that_stashes_nothing_replays_itself(model) -> None:
    """A capture the family's forward stashed no output in recomputes by replaying its forward graph."""
    steps = _batches(CAPTURE_STEP + 2)
    with (
        mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}),
        mock.patch.object(family, "_takes_known_output", lambda mlp, x: False),
    ):
        graphed, counts = _replays_per_step(copy.deepcopy(model), steps)
    assert counts[CAPTURE_STEP:] == [(2 * LAYERS, 0)] * 2 and _stashing(graphed[2]) == 0, counts
    _same_run(_eager(model, steps), graphed)


def _first_capture_pool(model, keep: bool) -> int:
    """The pool one capture alone takes, keeping its activations or not."""
    may_capture = layer_graphs._Session.may_capture

    def first_only(session, call):
        return may_capture(session, call) and not session.captured

    env = {"HALO_LAYER_GRAPHS_KEEP": "1" if keep else "0", "HALO_RECOMPUTE_STASH": "0"}
    with mock.patch.dict(os.environ, env), mock.patch.object(layer_graphs._Session, "may_capture", first_only):
        session = _train(copy.deepcopy(model), _batches(CAPTURE_STEP + 1), graphs=True)[2]
    assert len(session.captured) == 1 and _kept(session) == keep, (len(session.captured), _kept(session))
    return session.pool_bytes


def test_a_first_capture_too_large_to_keep_is_taken_again(model) -> None:
    """A gate on the pool that one kept capture overflows and one recomputing capture fits: the first capture, kept, is
    freed with its pool, taken again recomputing, and every capture after it recomputes."""
    kept_pool, recomputing_pool = _first_capture_pool(model, keep=True), _first_capture_pool(model, keep=False)
    assert kept_pool > recomputing_pool, (kept_pool, recomputing_pool)

    def fits(session, extra=0):
        return session.pool_bytes + extra < kept_pool

    steps = _batches(CAPTURE_STEP + 3)
    with (
        mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}),
        mock.patch.object(layer_graphs._Session, "fits", fits),
        _tracking_graphs() as (built, pools),
    ):
        graphed, counts = _replays_per_step(copy.deepcopy(model), steps)
    session = graphed[2]
    assert len(session.captured) == LAYERS and _kept(session) == 0 and not session.keeping, _kept(session)
    assert session.kept_bytes > 0 and counts[CAPTURE_STEP:] == [(2 * LAYERS, 0)] * 3, (session.kept_bytes, counts)
    assert len(built) == LAYERS + 1 and built[0]() is None, len(built)
    assert len(pools) == 2 and not _pool_segments(pools[0]), (pools, len(_pool_segments(pools[0])))
    _same_run(_eager(model, steps), graphed)


def test_gradient_accumulation(model) -> None:
    """Two forwards and backwards a step, each backward on what its own forward kept or stashed."""
    steps = [[_batch(LENGTH, 2 * seed), _batch(LENGTH, 2 * seed + 1)] for seed in range(CAPTURE_STEP + 3)]
    eager = _eager(model, steps, accumulate=True)
    graphed, counts = _replays_per_step(copy.deepcopy(model), steps, accumulate=True)
    assert counts[CAPTURE_STEP:] == [(2 * LAYERS, 0)] * 3 and _kept(graphed[2]) == LAYERS, counts
    _same_run(eager, graphed)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}):
        stashed, counts = _replays_per_step(copy.deepcopy(model), steps, accumulate=True)
    assert counts[CAPTURE_STEP:] == [(2 * LAYERS, 2 * LAYERS)] * 3, counts
    _same_run(eager, stashed)


def test_two_forwards_before_one_backward(model) -> None:
    """Each forward's output is a copy, so the second forward's replay leaves the first one's backward its inputs; the
    second forward overwrote what the first kept or stashed, so the first one's backward replays its forward first."""
    steps = [[_batch(LENGTH, 2 * seed), _batch(LENGTH, 2 * seed + 1)] for seed in range(CAPTURE_STEP + 3)]
    eager = _eager(model, steps)
    graphed, counts = _replays_per_step(copy.deepcopy(model), steps)
    assert len(graphed[2].captured) == LAYERS == _kept(graphed[2]), len(graphed[2].captured)
    assert counts[CAPTURE_STEP:] == [(3 * LAYERS, 0)] * 3, counts
    _same_run(eager, graphed)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}):
        stashed, counts = _replays_per_step(copy.deepcopy(model), steps)
    assert counts[CAPTURE_STEP:] == [(3 * LAYERS, 2 * LAYERS)] * 3, counts
    _same_run(eager, stashed)


def _copies_per_step(model, steps, **train) -> tuple[tuple, list[tuple[int, int]], list[bool]]:
    """The run, each step's copies of the hidden states and of their gradient into the graphs' buffers, which a buffer
    already holding the tensor skips, and whether each backward replay handed out the input's gradient in the memory of
    the buffer its graph wrote it to."""
    width = TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"]
    copied = []
    copy_from = layer_graphs._Buffer.copy_from
    replay_backward = layer_graphs._LayerGraphs.replay_backward
    in_place = []

    def counted(buffer, source):
        if buffer.tensor.shape[-1] == width and not buffer.holds(source):
            copied.append(buffer)
        return copy_from(buffer, source)

    def handed(graphs, grad_output):
        input_grad, param_grads = replay_backward(graphs, grad_output)
        in_place.append(input_grad.data_ptr() == graphs.grad.tensor.data_ptr())
        return input_grad, param_grads

    totals = [(0, 0)]

    def watch(_, session):
        grad = [buffer for (name, _), buffer in session.buffers.items() if name == "grad"]
        grads = sum(any(buffer is g for g in grad) for buffer in copied)
        totals.append((len(copied) - grads, grads))

    with (
        mock.patch.object(layer_graphs._Buffer, "copy_from", counted),
        mock.patch.object(layer_graphs._LayerGraphs, "replay_backward", handed),
    ):
        run = _train(model, steps, graphs=True, watch=watch, **train)
    return run, [(h - ph, g - pg) for (ph, pg), (h, g) in zip(totals, totals[1:], strict=False)], in_place


def test_each_replay_reads_the_last_ones_result_in_place(model) -> None:
    """A replayed layer reads the hidden states the previous layer's forward replay wrote, and the gradient the next
    layer's backward replay wrote, where they lie: a step of layers that keep their activations copies in the first
    layer's input and the last layer's incoming gradient alone, and every backward replay hands out its input's
    gradient in the buffer its graph wrote, copying none out. A layer that recomputes copies its input in again for its
    backward, as the next layer's forward wrote the shared buffer it reads, but the last one; bit for bit either way."""
    steps = _batches(CAPTURE_STEP + 3)
    eager = _eager(model, steps)
    kept, counts, in_place = _copies_per_step(copy.deepcopy(model), steps)
    assert _kept(kept[2]) == LAYERS and counts[CAPTURE_STEP + 1 :] == [(1, 1)] * 2, counts
    assert len(in_place) == 3 * LAYERS and all(in_place), in_place
    _same_run(eager, kept)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}):
        recomputed, counts, in_place = _copies_per_step(copy.deepcopy(model), steps)
    assert _kept(recomputed[2]) == 0 and counts[CAPTURE_STEP + 1 :] == [(LAYERS, 1)] * 2, counts
    assert len(in_place) == 3 * LAYERS and all(in_place), in_place
    _same_run(eager, recomputed)


def test_a_replay_of_an_earlier_capture_rebuilds_every_later_layer(model) -> None:
    """The first layer's forward runs once more between a forward and its backward. Its scratch may lie on what every
    later layer kept or stashed, so the clock sends each backward to its forward graph first, and the first layer's
    own backward finds another call's activations."""
    steps = _batches(CAPTURE_STEP + 2)
    first = {}

    def record(module, args, kwargs):
        first["call"] = (args, kwargs)

    def run(train_model, graphs: bool):
        def again(step):
            args, kwargs = first["call"]
            _layers(train_model)[0](*args, **kwargs)

        hook = _layers(train_model)[0].register_forward_pre_hook(record, with_kwargs=True)
        try:
            if graphs:
                return _replays_per_step(train_model, steps, before_backward=again)
            return _train(train_model, steps, graphs=False, before_backward=again)
        finally:
            hook.remove()

    with mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}):
        eager = run(copy.deepcopy(model), graphs=False)
    kept, counts = run(copy.deepcopy(model), graphs=True)
    assert _kept(kept[2]) == LAYERS and counts[CAPTURE_STEP:] == [(2 * LAYERS + 1, 0)] * 2, counts
    _same_run(eager, kept)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}):
        stashed, counts = run(copy.deepcopy(model), graphs=True)
    assert _stashing(stashed[2]) == LAYERS and counts[CAPTURE_STEP:] == [(2 * LAYERS + 1, LAYERS)] * 2, counts
    _same_run(eager, stashed)


def test_a_shape_change_closes_captures(model) -> None:
    """The close frees the graphs and the activations they kept, and hands the whole pool and the capture stream's
    BLAS workspaces back to the device."""
    lengths = [LENGTH] * (CAPTURE_STEP + 2) + [LENGTH + 32, LENGTH]
    steps = [[_batch(length, seed)] for seed, length in enumerate(lengths)]
    counts, pools, streams = [], [], set()

    def watch(step, session):
        counts.append(len(session.captured))
        if session.pool is not None:
            pools.append((session.pool, _live_in_pool(session.pool)))
            streams.add(session.stream.cuda_stream)

    with _tracking_graphs() as (built, captured_pools):
        graphed = _train(copy.deepcopy(model), steps, graphs=True, watch=watch)
    assert counts == [0] * CAPTURE_STEP + [LAYERS] * 2 + [0] * 2, counts
    assert "changed its shapes" in (graphed[2].closed or ""), graphed[2].closed
    (pool, kept), *_ = pools
    assert kept > 0, "the captures kept nothing in their pool, so the close had nothing to free"
    assert captured_pools == [pool], (captured_pools, pool)
    _freed(built, captured_pools)
    left = [s for s in torch.cuda.memory._snapshot()["segments"] if s["stream"] in streams]
    assert streams and not left, (
        f"the close left {len(left)} segments on the capture stream, its workspaces among them"
    )
    _same_run(_eager(model, steps), graphed)


def test_a_larger_eager_call_closes_captures(model) -> None:
    """An evaluation at two rows after the capture runs eagerly beside the pool, so it closes captures and frees it."""
    tokens = torch.randint(TINY_MUSE_GLIMMER_TEXT_CONFIG["vocab_size"], (2, LENGTH), device="cuda")

    def evaluating(train_model):
        def watch(step, session):
            if step == CAPTURE_STEP:
                train_model.eval()
                with torch.no_grad():
                    train_model(input_ids=tokens, use_cache=False)
                train_model.train()

        return watch

    steps = _batches(CAPTURE_STEP + 2)
    graphed_model, eager_model = copy.deepcopy(model), copy.deepcopy(model)
    with _tracking_graphs() as (built, pools):
        graphed = _train(graphed_model, steps, graphs=True, watch=evaluating(graphed_model))
    assert "larger than its capture" in (graphed[2].closed or ""), graphed[2].closed
    _freed(built, pools)
    with mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}):
        eager = _train(eager_model, steps, graphs=False, watch=evaluating(eager_model))
    _same_run(eager, graphed)


def test_a_moved_parameter_closes_captures(model) -> None:
    """An adapter weight given new storage after the capture closes captures at its layer's next call."""
    graphed_model = copy.deepcopy(model)

    def watch(step, session):
        if step == CAPTURE_STEP:
            weight = _first_adapter_weight(graphed_model)
            weight.data = weight.data.clone()

    steps = _batches(CAPTURE_STEP + 2)
    graphed = _train(graphed_model, steps, graphs=True, watch=watch)
    assert not graphed[2].captured and "moved" in (graphed[2].closed or ""), graphed[2].closed
    _same_run(_eager(model, steps), graphed)


def test_a_parameter_moved_before_its_backward_raises(model) -> None:
    """The backward graph would read the storage the weight left, so the backward raises."""
    graphed_model = copy.deepcopy(model)
    raised = []

    def watch(step, session):
        if step != CAPTURE_STEP:
            return
        loss = _loss(graphed_model, _batch(LENGTH, 99))
        weight = _first_adapter_weight(graphed_model)
        weight.data = weight.data.clone()
        try:
            loss.backward()
        except RuntimeError as e:
            raised.append(str(e))

    _train(graphed_model, _batches(CAPTURE_STEP + 1), graphs=True, watch=watch)
    assert raised and "replaced, moved" in raised[0], raised


def test_an_earlier_steps_peak_refuses_the_capture(model) -> None:
    """A reserved peak the second step reached bounds the capture, though the allocator gave it back since."""
    total = torch.cuda.mem_get_info()[1]
    extra = {"bytes": 0}
    peak = torch.cuda.max_memory_reserved

    def watch(step, session):
        extra["bytes"] = total if step == 0 else 0

    steps = _batches(CAPTURE_STEP + 1)
    with mock.patch.object(torch.cuda, "max_memory_reserved", lambda *a, **k: peak(*a, **k) + extra["bytes"]):
        graphed = _train(copy.deepcopy(model), steps, graphs=True, watch=watch)
    session = graphed[2]
    assert session.peak >= total and not session.captured and session.pool_bytes == 0, session.peak
    assert "reserved peak" in (session.closed or ""), session.closed


def test_a_peak_near_the_device_refuses_the_capture(model) -> None:
    steps = _batches(CAPTURE_STEP + 1)
    with mock.patch.object(layer_graphs, "HEADROOM_FRACTION", 1.0):
        graphed = _train(copy.deepcopy(model), steps, graphs=True)
    session = graphed[2]
    assert not session.captured and session.pool_bytes == 0 and "pool" in (session.closed or ""), session.closed
    _same_run(_eager(model, steps), graphed)


def test_a_pool_too_large_releases_the_capture(model) -> None:
    """The gate passes the peak alone and refuses it with the first capture's pool, kept and then recomputing, whose
    graphs are freed. The eager stash is off: where it runs, the kept capture's refusal closes the captures."""
    steps = _batches(CAPTURE_STEP + 1)
    with (
        mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}),
        _tracking_graphs() as (built, pools),
        mock.patch.object(layer_graphs._Session, "fits", lambda session, extra=0: session.pool_bytes == 0),
    ):
        graphed = _train(copy.deepcopy(model), steps, graphs=True)
    session = graphed[2]
    assert not session.captured and session.pool is None, session.captured
    assert session.pool_bytes > 0 and "pool beside" in (session.closed or ""), session.closed
    assert len(built) == 2 and len(pools) == 2, (len(built), pools)
    _freed(built, pools)
    _same_run(_eager(model, steps), graphed)


def test_a_close_mid_forward_leaves_pending_backwards_their_graphs(model) -> None:
    """The gate refuses the fourth layer: the three captured before it run their backward from the graphs the close
    let go of, on their kept activations, and those graphs are freed with the step."""
    steps = _batches(CAPTURE_STEP + 2)
    with (
        _tracking_graphs() as (built, pools),
        mock.patch.object(layer_graphs._Session, "fits", lambda session, extra=0: len(session.captured) < 3),
    ):
        graphed, counts = _replays_per_step(copy.deepcopy(model), steps)
    session = graphed[2]
    assert counts == [(0, 0)] * CAPTURE_STEP + [(3, 0), (0, 0)] and not session.captured, counts
    assert "pool beside" in (session.closed or ""), session.closed
    assert len(built) == 3, len(built)
    _freed(built, pools)
    _same_run(_eager(model, steps), graphed)


def test_running_out_of_memory_mid_capture_runs_eagerly(model) -> None:
    """An allocation failing inside the first capture, kept, ends it, and the run carries on eagerly on the eager
    stash."""
    record = layer_graphs._record

    def fail(graph, body):
        def failing_body():
            body()
            raise torch.OutOfMemoryError("allocation failed in a capture")

        return record(graph, failing_body)

    steps = _batches(CAPTURE_STEP + 1)
    with _tracking_graphs() as (built, pools), mock.patch.object(layer_graphs, "_record", fail):
        graphed = _train(copy.deepcopy(model), steps, graphs=True)
    assert not graphed[2].captured and "did not fit" in (graphed[2].closed or ""), graphed[2].closed
    _freed(built, pools)
    _same_run(_eager(model, steps), graphed)


def test_offloaded_checkpoints_run_eagerly(model) -> None:
    """transformers' ``offload`` saves each layer's input on the host, where a replayed layer would hold it on the
    device: its calls never count toward a capture, and none stashes."""
    offloaded = copy.deepcopy(model)
    offloaded.base_model.model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}, offload=True
    )
    graphed = _train(offloaded, _batches(CAPTURE_STEP + 2), graphs=True)
    session = graphed[2]
    assert not session.captured and session.streak == 0 and session.closed is None, (session.streak, session.closed)
    assert recompute_stash._budget.steps == 0 and recompute_stash._budget.held == 0, recompute_stash._budget.steps


def test_another_dropout_draw_fails_the_comparison(model) -> None:
    """Negative control: the bitwise comparison sees a step drawn from another generator state."""
    steps = _batches(CAPTURE_STEP + 1)
    eager = _eager(model, steps)
    other = _train(copy.deepcopy(model), steps, graphs=True, seed=4321)
    try:
        _same_run(eager, other)
    except AssertionError:
        return
    raise AssertionError("the comparison passed a run with other dropout masks")


@contextlib.contextmanager
def _counting_stashed_projections():
    """A list each projection given a known output appends to: a LoRA one, or the attention's plain gate, alone, as
    the gate and up pair whose up GEMM writes the GLU, as the down projection on the GLU's inputs, or as o on the
    sigmoid gate's."""
    taken = []
    linears, silu_glu, down = family.shared_input_linears, family.shared_input_silu_glu, family.silu_glu_linear
    gated = family.sigmoid_gate_linear

    def counted(x, weights, known=None, known_low_ranks=None):
        taken.extend(1 for given in known or () if given is not None)
        return linears(x, weights, known, known_low_ranks)

    def counted_glu(x, weights, then, known=None, known_low_ranks=None):
        taken.extend(1 for given in known or () if given is not None)
        return silu_glu(x, weights, then, known, known_low_ranks)

    def counted_down(gate, up, written, linear, known=None, known_low_rank=None):
        taken.extend(() if known is None else (1,))
        return down(gate, up, written, linear, known, known_low_rank)

    def counted_gate(x, gate, hidden, linear, known=None, known_low_rank=None):
        taken.extend(() if known is None else (1,))
        return gated(x, gate, hidden, linear, known, known_low_rank)

    with (
        mock.patch.object(family, "shared_input_linears", counted),
        mock.patch.object(family, "shared_input_silu_glu", counted_glu),
        mock.patch.object(family, "silu_glu_linear", counted_down),
        mock.patch.object(family, "sigmoid_gate_linear", counted_gate),
    ):
        yield taken


def _stashed_per_step(model, steps, graphs: bool = False, **train) -> tuple[tuple, list[int]]:
    """A run, eager by default, and each step's projections that took a stashed output eagerly."""
    with _counting_stashed_projections() as taken:
        totals = [0]
        run = _train(model, steps, graphs=graphs, watch=lambda *_: totals.append(len(taken)), **train)
    return run, [after - before for before, after in zip(totals, totals[1:], strict=False)]


def test_the_eager_stash_skips_the_stashed_projections(model) -> None:
    """From the fourth step each layer's recompute takes the eight projection outputs its forward stashed, bit for bit,
    and nothing stays stashed after a step; with the knob off none does."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    stashed, counts = _stashed_per_step(copy.deepcopy(model), steps)
    assert counts == [0] * STASH_STEP + [len(STASH_SIZES) * LAYERS] * 2, counts
    budget = recompute_stash._budget
    assert budget.held == 0 and budget.stopped is None and budget.limit > 0, (budget.held, budget.limit)
    _same_run(eager, stashed)
    with mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}):
        plain, counts = _stashed_per_step(copy.deepcopy(model), steps)
    assert counts == [0] * len(steps), counts
    _same_run(eager, plain)


def test_a_stashing_recompute_launches_no_last_norm(model) -> None:
    """From the fourth step each layer's recompute takes its last norm's reciprocal standard deviations from the stash
    and launches no kernel for that norm, so a step runs one sandwich norm kernel a layer fewer, bit for bit."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    launched = []
    launch = sandwich_norm.launch

    def counted(kernel, *args, **kwargs):
        launched.extend((1,) if kernel is sandwich_norm._sandwich_fwd_kernel else ())
        return launch(kernel, *args, **kwargs)

    totals = [0]
    with mock.patch.object(sandwich_norm, "launch", counted):
        run = _train(copy.deepcopy(model), steps, graphs=False, watch=lambda *_: totals.append(len(launched)))
    counts = [after - before for before, after in zip(totals, totals[1:], strict=False)]
    before = counts[STASH_STEP - 1]
    assert counts[STASH_STEP:] == [before - LAYERS] * 2 and before > LAYERS, counts
    _same_run(eager, run)


def test_a_recompute_given_o_runs_no_attention_forward(model) -> None:
    """From the fourth step each layer's recompute takes the attention's output and log-sum-exp its forward stashed
    beside o's output and runs no FA3 forward, so a step runs one a layer, not two, bit for bit."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    fwd, calls = torch.ops.flash_attn_3.fwd, []

    def counted(*args, **kwargs):
        calls.append(1)
        return fwd(*args, **kwargs)

    totals = [0]
    with mock.patch.object(torch.ops.flash_attn_3, "fwd", counted):
        run = _train(copy.deepcopy(model), steps, graphs=False, watch=lambda *_: totals.append(len(calls)))
    counts = [after - before for before, after in zip(totals, totals[1:], strict=False)]
    assert counts == [2 * LAYERS] * STASH_STEP + [LAYERS] * 2, counts
    _same_run(eager, run)


def test_a_recompute_given_o_runs_no_gate(model) -> None:
    """Each layer's o, folded, takes the sigmoid gate's backward in its own, so no step runs the gate's backward
    kernel, and from the fourth step each layer's recompute, given o's output and low-rank activation, runs no gate: a
    step gates once a layer, not twice, bit for bit."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps, fold=True)
    forward, backward = gated_attention._sigmoid_gate_fwd_kernel, gated_attention._sigmoid_gate_bwd_kernel
    launch, launched = gated_attention.launch, []

    def counted(kernel, *args, **kwargs):
        launched.append(kernel)
        return launch(kernel, *args, **kwargs)

    def tally() -> tuple[int, int]:
        return sum(kernel is forward for kernel in launched), sum(kernel is backward for kernel in launched)

    totals = [(0, 0)]
    with mock.patch.object(gated_attention, "launch", counted):
        run = _train(copy.deepcopy(model), steps, graphs=False, fold=True, watch=lambda *_: totals.append(tally()))
    gates = [after[0] - before[0] for before, after in zip(totals, totals[1:], strict=False)]
    backwards = [after[1] - before[1] for before, after in zip(totals, totals[1:], strict=False)]
    assert gates == [2 * LAYERS] * STASH_STEP + [LAYERS] * 2, gates
    assert backwards == [0] * len(steps), backwards
    _same_run(eager, run)


def _bits_reads(run) -> tuple:
    """``run()``, called with a hook to call after each step, and per step whether each call of the fused dropout's
    backward, plain or on a SiLU GLU, read its masks as bits."""
    reads, marks = [], [0]

    def reading(fn, at):
        def wrapped(*args, **kwargs):
            reads.append((args[at] if len(args) > at else kwargs.get("bits")) is not None)
            return fn(*args, **kwargs)

        return wrapped

    with (
        mock.patch.object(lora_linear, "_dropout_grads", reading(lora_linear._dropout_grads, 6)),
        mock.patch.object(lora_linear, "_glu_dropout_grads", reading(lora_linear._glu_dropout_grads, 7)),
    ):
        result = run(lambda *_: marks.append(len(reads)))
    return result, [reads[start:end] for start, end in zip(marks, marks[1:], strict=False)]


def test_a_recompute_given_the_masks_bits_draws_no_mask(model) -> None:
    """From the fourth step each layer's backward reads its dropout masks from the bits its forward stashed beside o's
    output and draws none, where every backward of the steps before drew them; under HALO_DROPOUT_BITS=0 the stash
    keeps no bits and each backward draws them. Bit for bit each time."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    for knob, stashed in (("1", True), ("0", False)):
        with mock.patch.dict(os.environ, {"HALO_DROPOUT_BITS": knob}):
            run, reads = _bits_reads(lambda watch: _train(copy.deepcopy(model), steps, graphs=False, watch=watch))
        assert len(reads) == len(steps) and all(reads), (knob, reads)
        assert not any(any(step) for step in reads[:STASH_STEP]), (knob, reads)
        assert all(all(step) if stashed else not any(step) for step in reads[STASH_STEP:]), (knob, reads)
        _same_run(eager, run)


def test_the_eager_budget_leaves_each_later_layer_its_first_output(model) -> None:
    """A budget of one layer's eight outputs beside every other layer's first stashes all eight in the first layer and
    the first in each other, where stashing all eight in each layer while they fit would leave the last ones nothing; a
    byte less stashes all but the last in the first layer, and in the second as many of its next outputs as the last
    one's bytes hold. Two layers' first outputs stash in two layers. Bit for bit each time."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    whole = FULL_STASH_BYTES + (LAYERS - 1) * FIRST_STASH_BYTES
    partial = max(n for n in range(len(STASH_SIZES) - 1) if sum(STASH_SIZES[1 : 1 + n]) < STASH_SIZES[-1])
    for limit, known in (
        (whole, len(STASH_SIZES) + LAYERS - 1),
        (whole - 1, len(STASH_SIZES) - 1 + LAYERS - 1 + partial),
        (2 * FIRST_STASH_BYTES, 2),
    ):
        with mock.patch.object(recompute_stash, "spare_bytes", lambda reserved, headroom, limit=limit: limit):
            stashed, counts = _stashed_per_step(copy.deepcopy(model), steps)
        assert counts == [0] * STASH_STEP + [known] * 2, (limit, counts)
        _same_run(eager, stashed)


def test_the_eager_stash_through_accumulation_and_two_forwards(model) -> None:
    """A backward after each forward, and two forwards before one backward: each recompute takes its own forward's
    output, keyed by the input its checkpoint saved."""
    steps = [[_batch(LENGTH, 2 * seed), _batch(LENGTH, 2 * seed + 1)] for seed in range(STASH_STEP + 2)]
    for accumulate in (True, False):
        stashed, counts = _stashed_per_step(copy.deepcopy(model), steps, accumulate=accumulate)
        assert counts == [0] * STASH_STEP + [2 * len(STASH_SIZES) * LAYERS] * 2, (accumulate, counts)
        _same_run(_eager(model, steps, accumulate=accumulate), stashed)


def test_graph_captures_stand_the_eager_stash_down(model) -> None:
    """Layers replaying graphs recompute around the outputs their forward graphs stash, and the eager stash, stopped at
    the first capture, never sets its budget."""
    steps = _batches(CAPTURE_STEP + 2)
    with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": "0"}):
        graphed = _train(copy.deepcopy(model), steps, graphs=True)
    budget = recompute_stash._budget
    assert _stashing(graphed[2]) == LAYERS and "replay CUDA graphs" in (budget.stopped or ""), budget.stopped
    assert budget.limit is None and budget.held == 0, budget.limit


def _stash_one(layer, key: torch.Tensor, value: torch.Tensor) -> None:
    """A forward's plan and stash of one output, ``value``."""
    if recompute_stash.plan_stash(layer, key, (value.nbytes,)):
        recompute_stash.stash_output(layer, key, (value,))


def test_a_second_forward_on_one_input_drops_the_stash(model) -> None:
    """Two forwards of one layer on the same input before a backward: neither recompute can tell which output is its
    own, so the stash holds none for that input."""
    layer = _layers(copy.deepcopy(model))[0]
    key = torch.randn(4, 8, device="cuda")
    with _session(graphs=False):
        budget = recompute_stash._budget
        budget.steps, budget.largest = recompute_stash.MEASURED_STEPS, key.numel()
        with mock.patch.object(recompute_stash, "in_backward_pass", lambda: False):
            _stash_one(layer, key, torch.ones(4, 8, device="cuda"))
            assert budget.held == key.nbytes, budget.held
            _stash_one(layer, key, torch.zeros(4, 8, device="cuda"))
            assert budget.held == 0, budget.held
        with mock.patch.object(recompute_stash, "in_backward_pass", lambda: True):
            assert recompute_stash.take_stashed_output(layer, key) is None
        assert budget.held == 0, budget.held


def test_a_refused_second_forward_on_one_input_drops_the_stash(model) -> None:
    """The second forward drops the first one's stash though the budget refuses its own output, stashing stopped in
    between, or it offers nothing, as when a hook came onto its MLP: either recompute would otherwise take the output
    the other forward wrote."""
    layer = _layers(copy.deepcopy(model))[0]
    key = torch.randn(4, 8, device="cuda")

    def budget_full(budget):
        budget.limit = budget.held

    def stashing_stopped(budget):
        recompute_stash.stop_stashing("a test stopped it")

    def nothing_offered(budget):
        pass

    for refuse in (budget_full, stashing_stopped, nothing_offered):
        with _session(graphs=False):
            budget = recompute_stash._budget
            budget.steps, budget.largest = recompute_stash.MEASURED_STEPS, key.numel()
            with mock.patch.object(recompute_stash, "in_backward_pass", lambda: False):
                _stash_one(layer, key, torch.ones(4, 8, device="cuda"))
                assert budget.held == key.nbytes, budget.held
                refuse(budget)
                if refuse is nothing_offered:
                    assert recompute_stash.plan_stash(layer, key, ()) == 0
                else:
                    _stash_one(layer, key, torch.zeros(4, 8, device="cuda"))
            with mock.patch.object(recompute_stash, "in_backward_pass", lambda: True):
                taken = recompute_stash.take_stashed_output(layer, key)
            assert taken is None and budget.held == 0, (refuse.__name__, taken, budget.held)


def test_a_stash_off_its_plan_raises(model) -> None:
    """A forward stashing outputs its plan did not count raises, and a plan whose forward never stashed gives its
    recompute nothing and gives back its bytes."""
    layer = _layers(copy.deepcopy(model))[0]
    key, value = torch.randn(4, 8, device="cuda"), torch.ones(4, 8, device="cuda")
    with _session(graphs=False):
        budget = recompute_stash._budget
        budget.steps, budget.largest = recompute_stash.MEASURED_STEPS, key.numel()
        with mock.patch.object(recompute_stash, "in_backward_pass", lambda: False):
            for stashed in ((value,), (value, value)):
                try:
                    recompute_stash.stash_output(layer, torch.randn(4, 8, device="cuda"), stashed)
                except RuntimeError as e:
                    assert "plan_stash" in str(e), e
                else:
                    raise AssertionError("a stash no plan counted went through")
            assert recompute_stash.plan_stash(layer, key, (value.nbytes, value.nbytes)) == 2
            try:
                recompute_stash.stash_output(layer, key, (value,))
            except RuntimeError:
                pass
            else:
                raise AssertionError("a stash of fewer outputs than its plan counted went through")
            assert budget.held == 2 * value.nbytes, budget.held
        with mock.patch.object(recompute_stash, "in_backward_pass", lambda: True):
            assert recompute_stash.take_stashed_output(layer, key) is None
        assert budget.held == 0, budget.held


def _held(layer) -> object | None:
    """The host copies of ``layer``'s weights the stash made, if it held them."""
    return layer.__dict__.get(recompute_stash._WEIGHTS_ATTR)


def _codec_takes(weight: torch.Tensor) -> bool:
    """Whether the codec keeps ``weight`` as planes, counted here on its own: no more than its share of the elements
    fall outside the sixteen consecutive exponents that hold the most of them. A folded buffer's zero columns count."""
    exponents = (weight.reshape(-1).view(torch.int16).to(torch.int32) >> 7) & 0xFF
    counts = torch.bincount(exponents.cpu(), minlength=256)
    best = max(int(counts[base : base + 16].sum()) for base in range(256 - 15))
    return weight.numel() - best <= weight.numel() * weight_codec._MAX_OUTSIDE_SHARE


@contextlib.contextmanager
def _staged_late(stages: list, decodes: list):
    """Each copy back's planes staged on the side stream behind a copy of ``DELAY_BYTES``, into a buffer the compute
    stream first overwrites with other bits, so a decode that ran before its copy would rebuild those bits and not
    planes an earlier encode or step left in that memory. Under the image's one hardware queue the copies queued ahead
    of a decode hold it back whether or not it waits, so each decode also checks that its stream waited for the event
    recorded on the side stream after its stage. Only copies run there: a kernel on the side stream ahead of the stage,
    a sleep say, would hold back every later command until it ended, the decode too. The streams each stage and each
    decode ran on are appended to ``stages`` and ``decodes``."""
    stage, decode = recompute_stash.stage_planes, recompute_stash.decode_staged
    record, wait_event = torch.cuda.Event.record, torch.cuda.Stream.wait_event
    compute = torch.cuda.current_stream()
    filler = torch.full((DELAY_BYTES,), 0xA5, dtype=torch.uint8).pin_memory()
    sink = torch.empty(DELAY_BYTES, dtype=torch.uint8, device="cuda")
    unrecorded, recorded_after, waited = [], {}, []

    def late(encoded, buffer):
        side = torch.cuda.current_stream()
        stages.append(side)
        with torch.cuda.stream(compute):
            buffer.fill_(0x5A)
        side.wait_stream(compute)
        sink.copy_(filler, non_blocking=True)
        stage(encoded, buffer)
        unrecorded.append((buffer.data_ptr(), side))

    def recorded(event, stream=None):
        record(event, stream)
        on = stream if stream is not None else torch.cuda.current_stream()
        for ptr, side in [item for item in unrecorded if item[1] == on]:
            recorded_after[ptr] = event
            unrecorded.remove((ptr, side))

    def waits(stream, event):
        waited.append((stream, event))
        return wait_event(stream, event)

    def watched(buffer, encoded, target):
        stream = torch.cuda.current_stream()
        decodes.append(stream)
        event = recorded_after.pop(buffer.data_ptr(), None)
        assert event is not None and any(s == stream and e is event for s, e in waited), (
            "a decode was queued without its stream waiting for the event after its stage"
        )
        decode(buffer, encoded, target)

    with (
        mock.patch.object(recompute_stash, "stage_planes", late),
        mock.patch.object(recompute_stash, "decode_staged", watched),
        mock.patch.object(torch.cuda.Event, "record", recorded),
        mock.patch.object(torch.cuda.Stream, "wait_event", waits),
    ):
        yield


@contextlib.contextmanager
def _host_link(limit: int, held_layers: float, measured: list):
    """A stash budget of ``limit`` bytes, and a link that copies ``held_layers`` layers' frozen weights back in its
    share of a forward of one second, as the 12-bit planes the codec moves where it is on; the measured forward's own
    time is appended to ``measured``."""
    seconds = recompute_stash._Budget._forward_seconds
    link_bytes = []

    def one_second(budget):
        measured.append(seconds(budget))
        codec = recompute_stash.uses_host_weight_codec() and 0 < budget.link_bytes < budget.weight_bytes
        link_bytes.append(budget.link_bytes if codec else budget.weight_bytes)
        return 1.0

    def rate(device):
        # A measured step's probe comes before the plan times the forward, and reads nothing.
        return held_layers * link_bytes[-1] / recompute_stash.FORWARD_COPY_SHARE if link_bytes else 0.0

    with (
        mock.patch.object(recompute_stash, "spare_bytes", lambda reserved, headroom: limit),
        mock.patch.object(recompute_stash, "_copy_in_rate", rate),
        mock.patch.object(recompute_stash._Budget, "_forward_seconds", one_second),
    ):
        yield


def _host_plan_known(weight_bytes: int, held_layers: int) -> int:
    """The projections a step's recomputes take stashed outputs for, under a budget of every layer's first output and
    one layer's other seven, with ``held_layers`` layers' weights away: the room they leave keeps the latest layers'
    outputs but their last, one layer before them what is left of those, and the latest layers' last outputs with what
    remains."""
    room = REST_STASH_BYTES + held_layers * weight_bytes
    inner = REST_STASH_BYTES - STASH_SIZES[-1]
    whole = room // inner
    spare = room - whole * inner
    partial = max(n for n in range(len(STASH_SIZES) - 1) if sum(STASH_SIZES[1 : 1 + n]) <= spare)
    lasts = min((spare - sum(STASH_SIZES[1 : 1 + partial])) // STASH_SIZES[-1], whole)
    return LAYERS - whole + partial + whole * (len(STASH_SIZES) - 1) + lasts


def test_held_weights_let_the_latest_layers_keep_their_outputs(model, fold: bool = False) -> None:
    """A budget of every layer's first output and one layer's other seven, and a link that copies two layers' weights
    back in its share of the forward: the first two layers hold their frozen weights on the host from their forward to
    their recompute, reading the pinned copies in place meanwhile, and the room they leave keeps the latest layers'
    outputs but their last, where the budget alone keeps one layer's outputs whole. The device holds the stash and
    gives up the weights' bytes, every weight is back on the device after each step, and the steps match the eager ones
    bit for bit; with the knob off the budget keeps one layer's outputs whole. The codec copies back as 12-bit planes
    each held storage with few enough elements outside its sixteen exponents, and the rest raw: only copies run on the
    side stream, each stage behind a long copy there, and the layer's next call decodes the planes on its own stream
    once the copy is in, every bit; with its knob off the weights come back raw. With ``fold`` the q, k, v, o, gate, up
    and down base weights sit in the buffers of their fold, and the stash holds each buffer whole, its B columns too:
    the tiny k and v buffers' zero columns come back raw."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps, fold=fold)
    probe = copy.deepcopy(model)
    if fold:
        family._fold_layers(probe)
    storages = [p.untyped_storage().nbytes() for p in family._frozen_weights(_layers(probe)[0])]
    weight_bytes = sum(storages)
    del probe
    limit = LAYERS * FIRST_STASH_BYTES + REST_STASH_BYTES
    known = _host_plan_known(weight_bytes, 2)
    assert LAYERS - 1 > known // len(STASH_SIZES) > 1, known
    originals = [p.detach().clone() for p in family._frozen_weights(_layers(model)[0])]
    memory = {}

    def held_run(host_weights: bool, codec: bool = True) -> None:
        # In a function of its own, so nothing of one run, such as its trained weights, is alive in the next's memory.
        # Earlier tests' models stay alive in reference cycles through their layer graphs until a collection frees
        # them, which here runs before the copy, never between two runs' measurements.
        gc.collect()
        trained = copy.deepcopy(model)
        layers = _layers(trained)
        first = family._frozen_weights(layers[0])

        def before_backward(step, host_weights=host_weights, codec=codec, layers=layers, first=first):
            if step < STASH_STEP:
                return
            budget = recompute_stash._budget
            away = budget.host.away if budget.host is not None else 0
            # Cyclic garbage of earlier checks, a deep-copied model's say, holds device memory until a collection
            # frees it, which would otherwise land between one run's reading and another's.
            gc.collect()
            memory[host_weights, codec] = (torch.cuda.memory_allocated(), budget.held, away)
            for index, layer in enumerate(layers):
                held = _held(layer)
                assert (held is not None and held.away) == (host_weights and index < 2), (step, index)
            if host_weights:
                held = _held(layers[0])
                encoded = [planes is not None for planes in held.encoded]
                assert encoded == [codec and _codec_takes(host) for host in held.host], (codec, encoded)
                assert any(encoded) == codec, (codec, encoded)
                raw = sum(host.nbytes for host, planes in zip(held.host, held.encoded, strict=True) if planes is None)
                staged = [(n, host.nbytes) for n, host in zip(held.staged, held.host, strict=True) if n]
                assert all(n < raw_bytes for n, raw_bytes in staged), staged
                inbound = sum(held.staged) + raw
                assert (inbound < held.nbytes) == codec, (codec, inbound, held.nbytes)
                for p, host, original in zip(first, held.host, originals, strict=True):
                    at = host.data_ptr() + p.storage_offset() * p.element_size()
                    assert p.data_ptr() == at and torch.equal(p, original), step

        def all_back(step, session, layers=layers):
            for layer in layers:
                held = _held(layer)
                assert held is None or not held.away, step
            budget = recompute_stash._budget
            assert budget.host is None or (budget.host.away == 0 and not budget.host.pending), step

        measured, stages, decodes = [], [], []
        with (
            _host_link(limit, 2.5, measured),
            _staged_late(stages, decodes),
            _counting_stashed_projections() as taken,
        ):
            totals = [0]

            def watch(step, session, all_back=all_back):
                all_back(step, session)
                totals.append(len(taken))

            run = _train(
                trained,
                steps,
                graphs=False,
                watch=watch,
                before_backward=before_backward,
                host_weights=host_weights,
                fold=fold,
                codec=codec,
            )
        counts = [after - before for before, after in zip(totals, totals[1:], strict=False)]
        whole_alone = len(STASH_SIZES) + LAYERS - 1
        expected = known if host_weights else whole_alone
        assert counts == [0] * STASH_STEP + [expected] * 2, (host_weights, codec, counts)
        if host_weights and codec:
            side = recompute_stash._budget.host.stream
            assert stages and all(stream == side for stream in stages), stages
            assert len(decodes) >= len(stages) and all(stream != side for stream in decodes), decodes
        else:
            assert not stages and not decodes, (stages, decodes)
        assert not host_weights or (measured and all(seconds > 0 for seconds in measured)), measured
        held = _held(layers[0])
        for index, (p, original) in enumerate(zip(first, originals, strict=True)):
            assert torch.equal(p, original) and (held is None or p.data_ptr() != held.host[index].data_ptr()), index
        _same_run(eager, run)

    for host_weights, codec in ((True, True), (True, False), (False, True)):
        held_run(host_weights, codec)
    off, held_off, _ = memory[False, True]
    for codec in (True, False):
        on, held_on, away_on = memory[True, codec]
        assert away_on == 2 * weight_bytes and on - off == held_on - held_off - away_on, (
            codec,
            on,
            off,
            held_on,
            held_off,
            away_on,
        )


def _step_grads(model, batch, seed: int = 1234, fold: bool = False) -> tuple[torch.Tensor, dict]:
    """One step's loss and adapter gradients from the generator at ``seed``, nothing stashed."""
    with _session(graphs=False), mock.patch.dict(os.environ, {"HALO_RECOMPUTE_STASH": "0"}):
        if fold:
            assert family._fold_layers(model) == 7 * LAYERS, (
                "the fold laid out fewer than each layer's seven projections"
            )
        torch.cuda.manual_seed(seed)
        loss = _loss(model, batch)
        loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _worst_step(candidate, reference) -> float:
    (loss, grads), (ref_loss, ref_grads) = candidate, reference
    assert grads.keys() == ref_grads.keys() and grads
    return max(fro_rel_err(a, b) for a, b in [(loss, ref_loss), *((grads[n], ref_grads[n]) for n in grads)])


def test_folded_layers_give_the_unfolded_gradients(model) -> None:
    """Every layer's q, k and v, its o projection, its gate and up pair and its down projection run folded in its
    forward and its recompute, and a step's loss and adapter gradients sit from the unfolded layers' at most 1.5 times
    as far as upstream's layers (kernels off, the same masks) do, and a quarter as far as a step on other masks. The
    tiny step carries bf16 rounding into its gradients at 10 to 20%, so rounding sets the bound."""
    batch = _batch(LENGTH, 0)
    plain = _step_grads(copy.deepcopy(model), batch)
    # o's fold on the sigmoid gate apart: a mock of _Folded's apply, which it inherits, would run its forward instead.
    folds, gate_folds = lora_linear._Folded.apply, lora_linear._GateFolded.apply
    with (
        mock.patch.object(lora_linear._GateFolded, "apply", wraps=gate_folds) as gate_calls,
        mock.patch.object(lora_linear._Folded, "apply", wraps=folds) as calls,
    ):
        folded = _step_grads(copy.deepcopy(model), batch, fold=True)
    # q, k and v, the pair and down, and o on the gate, in the forward and the recompute of each layer.
    counted = (calls.call_count, gate_calls.call_count)
    assert counted == (6 * LAYERS, 2 * LAYERS), f"{counted} folded calls in the forwards and recomputes"
    with mock.patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0"}):
        upstream = _step_grads(copy.deepcopy(model), batch)
    other = _step_grads(copy.deepcopy(model), batch, seed=99)
    worst = _worst_step(folded, plain)
    rounding, control = _worst_step(upstream, plain), _worst_step(other, plain)
    assert 0 < worst <= 1.5 * rounding and control > 4 * worst, (
        f"folded {worst:.2e}, upstream's layers {rounding:.2e}, other masks {control:.2e}"
    )


@contextlib.contextmanager
def _glu_from_up():
    """Tables that name a QuACK tile for the folded up's product at the tiny model's widths, with the GLU's epilogue,
    and a mock that counts the epilogue's calls."""
    config = TINY_MUSE_GLIMMER_TEXT_CONFIG
    tile, key = QuackTile(256, 208), (config["intermediate_size"], config["hidden_size"] + RANK)
    tables = {"_TABLE": {**projection_gemm._TABLE, (*key, False): ((1, tile),)}, "_GLU_TABLE": {key: ((1, tile),)}}
    with (
        mock.patch.multiple(projection_gemm, **tables),
        mock.patch.object(projection_gemm, "_silu_glu_gemm", wraps=projection_gemm._silu_glu_gemm) as glu,
    ):
        yield glu


def test_a_folded_backward_graph_copies_no_adapter_gradient(model) -> None:
    """A capture of folded layers takes each adapter's gradient where the folded projections' backward wrote it, in the
    buffer the replays hand out, and copies none there; one of unfolded layers copies every one."""
    adapters = sum(p.requires_grad for p in model.parameters()) // LAYERS
    real = torch._foreach_copy_

    def copies(fold: bool) -> list[int]:
        counted = []

        def copy_into(targets, sources, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                counted.append(len(targets))
            return real(targets, sources, *args, **kwargs)

        with mock.patch.object(torch, "_foreach_copy_", copy_into):
            _, counts = _captured_per_step(copy.deepcopy(model), _batches(CAPTURE_STEP + 1), fold=fold)
        assert counts[-1] == LAYERS, f"{counts[-1]} of {LAYERS} layers captured"
        return counted

    assert copies(fold=False) == [adapters] * LAYERS, "an unfolded capture copied other than its adapters' gradients"
    assert copies(fold=True) == [], "a folded capture copied an adapter's gradient"


def test_up_writing_the_glu_replays_and_recomputes_bit_for_bit(model) -> None:
    """Where up's folded GEMM writes the SiLU GLU, each eager forward and recompute takes it from there, so do the
    captures, kept and recomputing, and an eager recompute given gate's output from the stash runs up's GEMM on it; the
    steps match the eager ones bit for bit."""
    steps = _batches(CAPTURE_STEP + 2)
    with _glu_from_up() as glu:
        eager = _eager(model, steps, fold=True)
        assert glu.call_count == 2 * LAYERS * len(steps), f"{glu.call_count} GLUs from up's GEMM eagerly"
        for keep in ("1", "0"):
            glu.reset_mock()
            with mock.patch.dict(os.environ, {"HALO_LAYER_GRAPHS_KEEP": keep}):
                graphed, counts = _captured_per_step(copy.deepcopy(model), steps, fold=True)
            assert counts[CAPTURE_STEP:] == [LAYERS] * 2, (keep, counts)
            assert glu.call_count > 2 * LAYERS * CAPTURE_STEP, f"keep {keep}: no capture wrote the GLU in up's GEMM"
            _same_run(eager, graphed)
        # The first layer stashes down's and gate's outputs and every other layer down's alone.
        steps = _batches(STASH_STEP + 2)
        eager = _eager(model, steps, fold=True)
        limit = STASH_SIZES[0] + STASH_SIZES[1] + (LAYERS - 1) * FIRST_STASH_BYTES
        with mock.patch.object(recompute_stash, "spare_bytes", lambda reserved, headroom: limit):
            stashed, counts = _stashed_per_step(copy.deepcopy(model), steps, fold=True)
        assert counts == [0] * STASH_STEP + [LAYERS + 1] * 2, counts
        _same_run(eager, stashed)


def test_held_weights_come_back_ahead_or_at_their_recompute(model) -> None:
    """A layer's recompute starts copying back the held weights the backward reads next once the stash freed their
    room, so both held layers' copies start ahead of their recompute; copied back only at their recompute, the steps
    are the same bit for bit."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    limit = LAYERS * FIRST_STASH_BYTES + REST_STASH_BYTES
    copy_back, copy_back_ahead = recompute_stash._HostWeights.copy_back, recompute_stash._HostWeights.copy_back_ahead
    for ahead in (True, False):
        started, inside = [], []

        def counted_ahead(store, budget, ahead=ahead, inside=inside):
            if ahead:
                inside.append(True)
                try:
                    copy_back_ahead(store, budget)
                finally:
                    inside.pop()

        def counted_copy_back(store, held, started=started, inside=inside):
            started.append(bool(inside))
            copy_back(store, held)

        with (
            _host_link(limit, 2.5, []),
            mock.patch.object(recompute_stash._HostWeights, "copy_back_ahead", counted_ahead),
            mock.patch.object(recompute_stash._HostWeights, "copy_back", counted_copy_back),
        ):
            run = _train(copy.deepcopy(model), steps, graphs=False, host_weights=True)
        assert started == [ahead] * 4, (ahead, started)
        _same_run(eager, run)


def test_held_weights_through_accumulation_and_two_forwards(model) -> None:
    """A backward after each forward brings back what its forward held. Of two forwards before one backward, the
    second brings back what the first held before its own calls read it. Bit for bit, with every weight back after each
    step."""
    steps = [[_batch(LENGTH, 2 * seed), _batch(LENGTH, 2 * seed + 1)] for seed in range(STASH_STEP + 2)]
    for accumulate in (True, False):
        calls = LAYERS if accumulate else 2 * LAYERS
        trained = copy.deepcopy(model)
        layers, copies = _layers(trained), []

        def watch(step, session, layers=layers, copies=copies):
            assert all(_held(layer) is None or not _held(layer).away for layer in layers), step
            copies.append(sum(_held(layer) is not None for layer in layers))

        with _host_link(calls * FIRST_STASH_BYTES + REST_STASH_BYTES, 2.5, []):
            run = _train(trained, steps, graphs=False, accumulate=accumulate, watch=watch, host_weights=True)
        assert copies == [0] * STASH_STEP + [2] * 2, (accumulate, copies)
        _same_run(_eager(model, steps, accumulate=accumulate), run)


def test_a_call_between_forward_and_recompute_reads_held_weights(model) -> None:
    """A forward without grad between a step's forward and its backward brings the first layers' held weights back
    before reading them, and gives what the eager steps' model gives there, bit for bit, as do the steps."""
    steps = _batches(STASH_STEP + 2)
    tokens, kwargs, _ = _batch(LENGTH, 99)
    limit = LAYERS * FIRST_STASH_BYTES + REST_STASH_BYTES
    runs, outputs = [], {}
    for host_weights in (False, True):
        trained = copy.deepcopy(model)
        layers, got = _layers(trained), outputs.setdefault(host_weights, [])

        def before_backward(step, host_weights=host_weights, layers=layers, trained=trained, got=got):
            held = _held(layers[0])
            assert (held is not None and held.away) == (host_weights and step >= STASH_STEP), step
            with torch.no_grad():
                got.append(trained(input_ids=tokens, use_cache=False, **kwargs).last_hidden_state)
            assert held is None or not held.away, step

        stash = {"HALO_RECOMPUTE_STASH": "1" if host_weights else "0"}
        with _host_link(limit, 2.5, []), mock.patch.dict(os.environ, stash):
            runs.append(
                _train(trained, steps, graphs=False, before_backward=before_backward, host_weights=host_weights)
            )
    assert all(torch.equal(a, b) for a, b in zip(outputs[False], outputs[True], strict=True))
    _same_run(*runs)


def test_only_whole_frozen_weights_are_held(model) -> None:
    """The stash holds a frozen CUDA parameter that owns its storage, once however often it is named, and no trainable
    one, view into another's storage or strided one; none of a layer whose held weights are away."""
    layer = _layers(copy.deepcopy(model))[0]
    frozen = layer.mlp.down_proj.base_layer.weight
    trainable = layer.mlp.down_proj.lora_A.default.weight
    view = torch.nn.Parameter(frozen.detach()[:4], requires_grad=False)
    strided = torch.nn.Parameter(frozen.detach().t(), requires_grad=False)
    chosen = recompute_stash._holdable(layer, [frozen, trainable, view, strided, frozen])
    assert [id(p) for p in chosen] == [id(frozen)], [tuple(p.shape) for p in chosen]
    with _session(graphs=False, host_weights=True):
        store = recompute_stash._HostWeights(frozen.device, 1, 1.0, 1.0)
        store.hold(layer, chosen)
        assert recompute_stash._holdable(layer, [frozen]) == () and store.away == frozen.nbytes
        recompute_stash.weights_on_device(layer)
        assert [id(p) for p in recompute_stash._holdable(layer, [frozen])] == [id(frozen)] and store.away == 0


def test_a_copy_back_waits_for_room_for_the_whole_weights(model) -> None:
    """A copy back of planes starts only once the budget has room for the held weights' whole bytes, and takes them all
    off the bytes away: the layer's next call decodes into the weights' whole size while the staging buffers still
    hold the planes. Each stage is staged late on the side stream, and its decode queued on the compute stream right
    after it, so the weights come back bit for bit only if each decode waits for its copy."""
    layer = _layers(copy.deepcopy(model))[0]
    weights = recompute_stash._holdable(layer, family._frozen_weights(layer))
    originals = [p.detach().clone() for p in weights]
    stages, decodes = [], []
    with _session(graphs=False, host_weights=True), _staged_late(stages, decodes):
        store = recompute_stash._HostWeights(weights[0].device, 1, 1.0, 1.0, codec=True)
        store.hold(layer, weights)
        held = _held(layer)
        raw = sum(host.nbytes for host, planes in zip(held.host, held.encoded, strict=True) if planes is None)
        moved = sum(held.staged) + raw
        assert any(planes is not None for planes in held.encoded) and moved < held.nbytes - 1, (moved, held.nbytes)
        budget = recompute_stash._Budget()
        budget.held, budget.limit = 0, held.nbytes - 1 - store.away
        store.copy_back_ahead(budget)
        assert held.arrived is None and store.away == held.nbytes, (held.arrived, store.away, held.nbytes)
        budget.limit += 1
        store.copy_back_ahead(budget)
        assert held.arrived is not None and store.away == 0, (held.arrived, store.away)
        store.bring_back(held)
        assert store.away == 0 and not store.pending and not held.away, (store.away, store.pending)
        assert stages and all(stream == store.stream for stream in stages), stages
        assert len(decodes) == len(stages) and all(stream != store.stream for stream in decodes), decodes
        for p, host, original in zip(weights, held.host, originals, strict=True):
            assert p.is_cuda and p.data_ptr() != host.data_ptr() and torch.equal(p, original)


def test_a_resident_layer_keeps_its_planes_and_decodes_them_bit_for_bit(model) -> None:
    """A resident layer gives the device back only the storages the codec takes, staging their planes once, at its
    first hold, on the side stream into one buffer it keeps; each bring back decodes them on the compute stream, the
    first waiting for the staging, bit for bit. A storage the codec leaves raw stays on the device, and the whole layer
    does where its planes would take the resident layers past their budget. Once stashing stops, the layer frees its
    planes when its weights are back, at once where they already are."""
    layer = _layers(copy.deepcopy(model))[0]
    weights = recompute_stash._holdable(layer, family._frozen_weights(layer))
    originals = [p.detach().clone() for p in weights]
    stages, decodes = [], []
    with _session(graphs=False, host_weights=True, resident=True):
        store = recompute_stash._HostWeights(weights[0].device, 0, 1.0, 1.0, codec=True, resident=1)
        with _staged_late(stages, decodes):
            store.hold(layer, weights, resident=True)
            held = _held(layer)
            assert not held.away and held.planes is None and store.away == 0 and not stages, "a budget of 0 admitted"
            store.planes_budget = sum(held.staged)
            store.hold(layer, weights, resident=True)
            taken = [planes is not None for planes in held.encoded]
            assert any(taken) and held.resident and held.away and not store.pending, (taken, store.pending)
            leaving = sum(host.nbytes for host, took in zip(held.host, taken, strict=True) if took)
            assert store.away == held.leaving == leaving and store.resident_bytes == sum(held.staged) > 0, store.away
            for p, host, took in zip(weights, held.host, taken, strict=True):
                assert (p.untyped_storage().data_ptr() == host.data_ptr()) == took, "only taken storages leave"
            buffers = [buffer.data_ptr() for buffer in held.planes if buffer is not None]
            # The planes share one buffer of the layer's staged bytes.
            kept = {b.untyped_storage().data_ptr(): b.untyped_storage().nbytes() for b in held.planes if b is not None}
            assert len(buffers) > 1 and list(kept.values()) == [sum(held.staged)], (len(buffers), kept)
            store.bring_back(held)
        assert len(stages) == sum(taken) and all(stream == store.stream for stream in stages), stages
        assert len(decodes) == sum(taken) and all(stream != store.stream for stream in decodes), decodes
        assert not held.away and store.away == 0 and store.residents == [held], (store.away, store.residents)
        assert all(torch.equal(p, original) for p, original in zip(weights, originals, strict=True))
        # A later hold stages nothing: its decode reads the planes kept since the first.
        with mock.patch.object(recompute_stash, "stage_planes", mock.Mock(side_effect=AssertionError("staged"))):
            store.hold(layer, weights, resident=True)
            assert held.away and [buffer.data_ptr() for buffer in held.planes if buffer is not None] == buffers
            recompute_stash.weights_on_device(layer)
        assert not held.away and all(torch.equal(p, original) for p, original in zip(weights, originals, strict=True))
        store.hold(layer, weights, resident=True)
        store.release_planes()
        assert held.planes is not None and store.resident_bytes == sum(held.staged), store.resident_bytes
        recompute_stash.weights_on_device(layer)
        assert held.planes is None and store.resident_bytes == 0 and not store.residents, store.resident_bytes
        assert all(torch.equal(p, original) for p, original in zip(weights, originals, strict=True))
        # Stopping the stash frees the planes of a layer whose weights are on the device.
        fresh = recompute_stash._HostWeights(
            weights[0].device, 0, 1.0, 1.0, codec=True, resident=1, planes_budget=sum(held.staged)
        )
        fresh.hold(layer, weights, resident=True)
        recompute_stash.weights_on_device(layer)
        held = _held(layer)
        assert held.store is fresh and fresh.resident_bytes == sum(held.staged) > 0, fresh.resident_bytes
        budget, recompute_stash._budget = recompute_stash._budget, recompute_stash._Budget()
        try:
            recompute_stash._budget.host = fresh
            recompute_stash.stop_stashing("a test stops the stash")
            assert fresh.releasing and fresh.resident_bytes == 0 and held.planes is None, fresh.resident_bytes
        finally:
            recompute_stash._budget = budget
        assert all(torch.equal(p, original) for p, original in zip(weights, originals, strict=True))


def test_resident_planes_let_more_layers_keep_their_outputs(model, fold: bool = False) -> None:
    """A budget of every layer's first output, one layer's other seven and two layers' planes, and a link that copies
    one layer's weights back in its share of the forward: the first layer holds its weights on the host and the next
    keep only their planes on the device from their forward to their recompute, staged once. The room they leave keeps
    more of the outputs a recompute reads than the held layer's alone, every weight is back on the device after each
    step, bit for bit, and the steps match the eager ones bit for bit. With ``fold`` the planes are of the fold
    buffers, whose tiny k and v buffers' zero columns stay on the device raw."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps, fold=fold)
    probe = copy.deepcopy(model)
    if fold:
        family._fold_layers(probe)
    first = _layers(probe)[0]
    storages = [p.untyped_storage().nbytes() for p in recompute_stash._holdable(first, family._frozen_weights(first))]
    del probe, first
    link = sum(weight_codec.planes_bytes(nbytes // 2) if nbytes % 4 == 0 else nbytes for nbytes in storages)
    limit = LAYERS * FIRST_STASH_BYTES + REST_STASH_BYTES + 2 * link
    kept = {}

    def run_with(resident: bool):
        gc.collect()
        trained = copy.deepcopy(model)
        layers = _layers(trained)
        buffers = []

        def before_backward(step):
            if step < STASH_STEP:
                return
            store = recompute_stash._budget.host
            assert store is not None and store.calls == 1 and (store.resident > 0) == resident, store
            assert _held(layers[0]).away and not _held(layers[0]).resident
            residents = [_held(layer) for layer in layers[1 : 1 + store.resident]]
            assert all(held.resident and held.away and held.planes is not None for held in residents), residents
            assert store.residents == residents and store.resident_bytes == sum(sum(h.staged) for h in residents)
            assert store.away == _held(layers[0]).nbytes + sum(held.leaving for held in residents), store.away
            ptrs = [buffer.data_ptr() for held in residents for buffer in held.planes if buffer is not None]
            buffers.append(ptrs)
            assert ptrs == buffers[0], "a resident layer staged its planes again"

        def watch(step, session):
            assert all(_held(layer) is None or not _held(layer).away for layer in layers), step

        with _host_link(limit, 1.5, []), _counting_stashed_projections() as taken:
            run = _train(
                trained,
                steps,
                graphs=False,
                watch=watch,
                before_backward=before_backward,
                host_weights=True,
                fold=fold,
                resident=resident,
            )
        kept[resident] = len(taken)
        for layer, original in zip(layers, _layers(model), strict=True):
            for p, q in zip(family._frozen_weights(layer), family._frozen_weights(original), strict=True):
                assert torch.equal(p, q), "a frozen weight came back changed"
        return run

    _same_run(eager, run_with(True))
    run_with(False)
    assert kept[True] > kept[False], kept


def test_the_link_rate_is_its_fastest_copy() -> None:
    """The link's rate is timed over the fastest of its copies in, as a single copy can read half the link's rate; the
    device's own copies of 64 MiB in run at 1 to 1,000 GB/s."""
    rate = recompute_stash._copy_in_rate(torch.device("cuda"))
    assert 1e9 < rate < 1e12, rate
    times = iter([9.0, 4.5] + [6.0] * (recompute_stash._PROBE_COPIES - 2))
    with mock.patch.object(torch.cuda.Event, "elapsed_time", lambda start, end: next(times)):
        rate = recompute_stash._copy_in_rate(torch.device("cuda"))
    assert rate == recompute_stash._PROBE_BYTES / 4.5e-3 and next(times, None) is None, rate


def test_the_plan_takes_the_fastest_probe_of_the_measured_steps(model) -> None:
    """The link is probed at the end of each measured step and again at the plan, which counts its held layers from
    the fastest probe: a link that read a third of its rate at the plan and at all measured steps but the second still
    holds the two layers its full rate copies back in its share of the forward, where a third holds none. Nothing is
    probed once stashing starts, and the steps match the eager ones bit for bit."""
    steps = _batches(STASH_STEP + 2)
    first = _layers(copy.deepcopy(model))[0]
    storages = [p.untyped_storage().nbytes() for p in recompute_stash._holdable(first, family._frozen_weights(first))]
    del first
    link = sum(weight_codec.planes_bytes(nbytes // 2) if nbytes % 4 == 0 else nbytes for nbytes in storages)
    full = 2.5 * link / recompute_stash.FORWARD_COPY_SHARE
    readings = iter([full / 3, full] + [full / 3] * (STASH_STEP - 1))
    probes = []

    def probe(device):
        probes.append(device)
        return next(readings)

    def before_backward(step):
        if step >= STASH_STEP:
            store = recompute_stash._budget.host
            assert store is not None and store.calls == 2 and store.rate == full, store
            assert len(probes) == STASH_STEP + 1 and all(device.type == "cuda" for device in probes), probes

    trained = copy.deepcopy(model)
    limit = LAYERS * FIRST_STASH_BYTES + REST_STASH_BYTES
    with _host_link(limit, 2.5, []), mock.patch.object(recompute_stash, "_copy_in_rate", probe):
        run = _train(trained, steps, graphs=False, before_backward=before_backward, host_weights=True)
    assert len(probes) == STASH_STEP + 1 and next(readings, None) is None, probes
    _same_run(_eager(model, steps), run)


def test_a_restarted_measurement_brings_held_weights_back(model) -> None:
    """Weights the stash holds come back when its measurement restarts, as when parked weights return; the backward
    then takes what the forward stashed, the next steps measure again, and all match the eager steps bit for bit."""
    steps = _batches(STASH_STEP + 2)
    limit = LAYERS * FIRST_STASH_BYTES + REST_STASH_BYTES
    trained = copy.deepcopy(model)
    layers = _layers(trained)

    def before_backward(step):
        if step == STASH_STEP:
            assert _held(layers[0]).away
            recompute_stash.restart_peak_measurement()
            assert not _held(layers[0]).away and recompute_stash._budget.host is None

    with _host_link(limit, 2.5, []), _counting_stashed_projections() as taken:
        totals = [0]
        run = _train(
            trained,
            steps,
            graphs=False,
            watch=lambda *_: totals.append(len(taken)),
            before_backward=before_backward,
            host_weights=True,
        )
    counts = [after - before for before, after in zip(totals, totals[1:], strict=False)]
    weight_bytes = sum(p.nbytes for p in family._frozen_weights(_layers(model)[0]))
    assert counts == [0] * STASH_STEP + [_host_plan_known(weight_bytes, 2), 0], counts
    _same_run(_eager(model, steps), run)


def test_a_first_capture_that_cannot_keep_runs_eagerly_on_the_stash(model) -> None:
    """Where the first capture may not keep its activations, or keeps them in a pool the gate refuses, the captures
    close while the eager stash runs and the graphs are freed. From the fourth step every layer stashes its eight
    outputs eagerly, bit for bit. With the stash off that capture is taken again recomputing, as
    test_a_first_capture_too_large_to_keep_is_taken_again holds."""
    steps = _batches(STASH_STEP + 2)
    eager = _eager(model, steps)
    refusals = (
        ("may_keep", lambda session: False, "do not fit beside", 0),
        ("fits", lambda session, extra=0: session.pool_bytes == 0, "pool beside", 1),
    )
    for gate, answer, reason, captures in refusals:
        with _tracking_graphs() as (built, pools), mock.patch.object(layer_graphs._Session, gate, answer):
            graphed, counts = _stashed_per_step(copy.deepcopy(model), steps, graphs=True)
        closed = graphed[2].closed or ""
        assert not graphed[2].captured and reason in closed and "eager stash holds more" in closed, (gate, closed)
        assert len(built) == captures, (gate, len(built))
        if captures:
            _freed(built, pools)
        assert CAPTURE_STEP == STASH_STEP and counts == [0] * STASH_STEP + [len(STASH_SIZES) * LAYERS] * 2, counts
        _same_run(eager, graphed)


@gpu_test_main(exact_world_size=1, prefix="layer_graphs", partial_state=False)
def run(ctx) -> dict:
    family.apply_muse_glimmer_patches()
    if not install_flash_attention_3_direct_varlen():
        raise RuntimeError("layer graphs replay Muse Glimmer on FA3, which this GPU's image does not import")
    model = _model()
    checks: dict[str, bool] = {}
    record_check(checks, "replays_the_eager_steps", lambda: test_graphs_replay_the_eager_steps(model))
    record_check(
        checks, "input_grad_in_place", lambda: test_each_backward_graph_writes_the_input_gradient_in_place(model)
    )
    record_check(checks, "folded_unfolded_gradients", lambda: test_folded_layers_give_the_unfolded_gradients(model))
    record_check(checks, "folded_replays_eager", lambda: test_graphs_replay_the_eager_steps(model, fold=True))
    record_check(
        checks, "folded_copies_no_grads", lambda: test_a_folded_backward_graph_copies_no_adapter_gradient(model)
    )
    record_check(
        checks,
        "folded_rebuilds_as_captured",
        lambda: test_each_backward_rebuilds_its_activations_as_the_capture_chose(model, fold=True),
    )
    record_check(checks, "another_step_restarts_the_count", lambda: test_another_step_restarts_the_count(model))
    record_check(checks, "mixed_masks_run_eagerly", test_a_layer_mixing_rebuilt_and_torch_masks_runs_eagerly)
    record_check(checks, "backward_hook_runs_eagerly", lambda: test_a_layer_with_a_backward_hook_runs_eagerly(model))
    record_check(
        checks, "up_writes_the_glu", lambda: test_up_writing_the_glu_replays_and_recomputes_bit_for_bit(model)
    )
    record_check(
        checks, "rebuilds_as_captured", lambda: test_each_backward_rebuilds_its_activations_as_the_capture_chose(model)
    )
    record_check(checks, "stash_held_alone", lambda: test_a_stashing_capture_holds_its_stash_alone(model))
    record_check(
        checks,
        "recomputes_around_its_stash",
        lambda: test_each_capture_recomputes_around_the_outputs_it_stashed(model),
    )
    record_check(
        checks, "capture_stash_count", lambda: test_a_capture_stashes_what_fits_beside_each_later_ones_first(model)
    )
    record_check(
        checks,
        "keep_leaves_later_stashes",
        lambda: test_kept_activations_leave_each_later_capture_its_whole_stash(model),
    )
    record_check(
        checks, "eager_recompute_measures", lambda: test_an_eager_recompute_measures_a_layers_activations(model)
    )
    record_check(checks, "budget_keeps_two", lambda: test_a_budget_for_two_layers_keeps_two(model))
    record_check(checks, "nothing_stashed_replays", lambda: test_a_forward_that_stashes_nothing_replays_itself(model))
    record_check(
        checks, "too_large_to_keep_recaptures", lambda: test_a_first_capture_too_large_to_keep_is_taken_again(model)
    )
    record_check(checks, "gradient_accumulation", lambda: test_gradient_accumulation(model))
    record_check(checks, "two_forwards_one_backward", lambda: test_two_forwards_before_one_backward(model))
    record_check(checks, "clock", lambda: test_a_replay_of_an_earlier_capture_rebuilds_every_later_layer(model))
    record_check(checks, "replays_read_in_place", lambda: test_each_replay_reads_the_last_ones_result_in_place(model))
    record_check(checks, "shape_change_closes", lambda: test_a_shape_change_closes_captures(model))
    record_check(checks, "larger_eager_call_closes", lambda: test_a_larger_eager_call_closes_captures(model))
    record_check(checks, "moved_parameter_closes", lambda: test_a_moved_parameter_closes_captures(model))
    record_check(
        checks, "moved_before_backward_raises", lambda: test_a_parameter_moved_before_its_backward_raises(model)
    )
    record_check(checks, "earlier_peak_refuses", lambda: test_an_earlier_steps_peak_refuses_the_capture(model))
    record_check(checks, "peak_near_device_refuses", lambda: test_a_peak_near_the_device_refuses_the_capture(model))
    record_check(checks, "pool_too_large_releases", lambda: test_a_pool_too_large_releases_the_capture(model))
    record_check(
        checks,
        "close_with_backwards_pending",
        lambda: test_a_close_mid_forward_leaves_pending_backwards_their_graphs(model),
    )
    record_check(
        checks, "out_of_memory_mid_capture", lambda: test_running_out_of_memory_mid_capture_runs_eagerly(model)
    )
    record_check(checks, "offload_runs_eagerly", lambda: test_offloaded_checkpoints_run_eagerly(model))
    record_check(checks, "negative_control", lambda: test_another_dropout_draw_fails_the_comparison(model))
    record_check(checks, "eager_stash_skips", lambda: test_the_eager_stash_skips_the_stashed_projections(model))
    record_check(checks, "recompute_skips_last_norm", lambda: test_a_stashing_recompute_launches_no_last_norm(model))
    record_check(
        checks, "recompute_skips_attention", lambda: test_a_recompute_given_o_runs_no_attention_forward(model)
    )
    record_check(checks, "recompute_runs_no_gate", lambda: test_a_recompute_given_o_runs_no_gate(model))
    record_check(checks, "recompute_draws_no_mask", lambda: test_a_recompute_given_the_masks_bits_draws_no_mask(model))
    record_check(
        checks,
        "eager_budget_reserves_firsts",
        lambda: test_the_eager_budget_leaves_each_later_layer_its_first_output(model),
    )
    record_check(
        checks, "eager_stash_two_forwards", lambda: test_the_eager_stash_through_accumulation_and_two_forwards(model)
    )
    record_check(checks, "captures_stop_eager_stash", lambda: test_graph_captures_stand_the_eager_stash_down(model))
    record_check(checks, "same_input_drops_stash", lambda: test_a_second_forward_on_one_input_drops_the_stash(model))
    record_check(
        checks,
        "refused_same_input_drops_stash",
        lambda: test_a_refused_second_forward_on_one_input_drops_the_stash(model),
    )
    record_check(checks, "stash_off_its_plan_raises", lambda: test_a_stash_off_its_plan_raises(model))
    record_check(
        checks, "held_weights_keep_outputs", lambda: test_held_weights_let_the_latest_layers_keep_their_outputs(model)
    )
    record_check(
        checks,
        "folded_held_weights_keep_outputs",
        lambda: test_held_weights_let_the_latest_layers_keep_their_outputs(model, fold=True),
    )
    record_check(
        checks, "held_weights_come_back", lambda: test_held_weights_come_back_ahead_or_at_their_recompute(model)
    )
    record_check(
        checks, "held_weights_two_forwards", lambda: test_held_weights_through_accumulation_and_two_forwards(model)
    )
    record_check(
        checks, "call_reads_held_weights", lambda: test_a_call_between_forward_and_recompute_reads_held_weights(model)
    )
    record_check(checks, "holds_whole_frozen_weights", lambda: test_only_whole_frozen_weights_are_held(model))
    record_check(
        checks, "copy_back_room_for_whole", lambda: test_a_copy_back_waits_for_room_for_the_whole_weights(model)
    )
    record_check(
        checks,
        "resident_planes_decode",
        lambda: test_a_resident_layer_keeps_its_planes_and_decodes_them_bit_for_bit(model),
    )
    record_check(
        checks, "resident_planes_keep_more", lambda: test_resident_planes_let_more_layers_keep_their_outputs(model)
    )
    record_check(
        checks,
        "folded_resident_planes_keep_more",
        lambda: test_resident_planes_let_more_layers_keep_their_outputs(model, fold=True),
    )
    record_check(checks, "link_rate_fastest_copy", test_the_link_rate_is_its_fastest_copy)
    record_check(
        checks, "plan_takes_fastest_probe", lambda: test_the_plan_takes_the_fastest_probe_of_the_measured_steps(model)
    )
    record_check(
        checks, "restart_brings_weights_back", lambda: test_a_restarted_measurement_brings_held_weights_back(model)
    )
    record_check(
        checks,
        "no_kept_first_capture_runs_eagerly",
        lambda: test_a_first_capture_that_cannot_keep_runs_eagerly_on_the_stash(model),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
