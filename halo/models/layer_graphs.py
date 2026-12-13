"""CUDA graphs of a checkpointed decoder layer's training step. A family whose layer forward is graph-safe hands it to
:func:`build_graphed_forward` with a key saying when a call is. Once three optimizer steps made the same calls, each
layer's forward and backward are captured and replayed through one autograd function, which keeps, recomputes or
replays the forward's activations for the backward as memory allows. ``HALO_LAYER_GRAPHS=0`` turns it off."""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import weakref
from collections.abc import Callable, Hashable

import torch
from torch._utils import _unflatten_dense_tensors
from torch.autograd.function import once_differentiable
from torch.optim.optimizer import register_optimizer_step_post_hook

from halo.env import env_flag
from halo.kernels.dropout_mask import drawing_into_graph, fill_draw_buffer, finish_graph_draws, storing_dropout_bits
from halo.kernels.lora_linear import writing_grads_into
from halo.kernels.sandwich_norm import writing_input_grad_into
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.recompute_stash import (
    capturing_into_graph,
    checkpoints_on_device,
    held_bytes,
    resolve_stash_count,
    spare_bytes,
    stash_sizes,
    stop_stashing,
    uses_recompute_stash,
)
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

_GRAPHS_ATTR = "_halo_layer_graphs"
# Optimizer steps in a row that made the same calls before a capture. A checkpointing plan applied at the end of a step
# changes the calls of the next one, so its peak is among the steps a capture is budgeted against.
STABLE_STEPS = 3
# Share of the device the pool and the stashes leave free beyond the reserved peak of the eager steps the captures are
# budgeted against, which a step replaying graphs can pass.
HEADROOM_FRACTION = 0.02


def uses_layer_graphs() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LAYER_GRAPHS", True)


def uses_kept_activations() -> bool:
    """Read at each capture: ``HALO_LAYER_GRAPHS_KEEP=0`` recomputes every replayed layer's forward in its backward."""
    return env_flag("HALO_LAYER_GRAPHS_KEEP", True)


def _meta(t: torch.Tensor) -> tuple:
    return tuple(t.shape), t.stride(), t.dtype, t.device


def _detached(t: torch.Tensor) -> torch.Tensor:
    """A saved tensor as an alias without autograd history: a node saving its own output would otherwise hold itself
    through that output, so only a backward through it would free what it saved."""
    return t.detach()


def _unpacked(t: torch.Tensor) -> torch.Tensor:
    return t


def _flatten_arguments(args: tuple, kwargs: dict) -> tuple[Hashable, list] | None:
    """The arguments after the hidden states as a key and ``(slot, tensor)`` pairs, a tuple of tensors (the rotary
    tables) taking a slot per tensor; ``None`` where one is unhashable or a tensor that requires grad, whose gradient
    the graphs would not return."""
    key, tensors = [], []
    for name, value in [*enumerate(args), *sorted(kwargs.items())]:
        if isinstance(value, tuple) and value and all(isinstance(v, torch.Tensor) for v in value):
            key.append((name, tuple(_meta(v) for v in value)))
            tensors.extend(((name, index), v) for index, v in enumerate(value))
        elif isinstance(value, torch.Tensor):
            key.append((name, _meta(value)))
            tensors.append(((name, None), value))
        else:
            key.append((name, value))
    if any(t.requires_grad for _, t in tensors):
        return None
    try:
        hash(key := tuple(key))
    except TypeError:
        return None
    return key, tensors


def _substitute(args: tuple, kwargs: dict, replacements: dict) -> tuple[tuple, dict]:
    """``args`` and ``kwargs`` with each slot of ``replacements`` swapped in."""

    def swap(name, value):
        if (name, None) in replacements:
            return replacements[(name, None)]
        if (name, 0) in replacements:
            return tuple(replacements[(name, index)] for index in range(len(value)))
        return value

    return tuple(swap(i, v) for i, v in enumerate(args)), {k: swap(k, v) for k, v in kwargs.items()}


def _tensor_slots(layer: torch.nn.Module) -> list[tuple]:
    """Each parameter and buffer of ``layer`` as ``(owner's dict, name, tensor, address, requires_grad)``; a walk of
    the modules takes about 180 µs a call on a LoRA layer, where reading these back takes a few."""
    return [
        (slots, name, t, t.data_ptr(), t.requires_grad)
        for module in layer.modules()
        for slots in (module._parameters, module._buffers)
        for name, t in slots.items()
        if t is not None
    ]


def _ensure_blas_workspaces(stream: torch.cuda.Stream, like: torch.Tensor) -> None:
    """A GEMM's forward and backward on ``stream`` before any capture: cuBLAS allocates a workspace for each thread's
    handle at its first GEMM on a stream, the backward's on the autograd engine's thread, and one first allocated inside
    a capture comes from the graphs' pool and holds it past a close."""
    # Hooks of its own, as the capture's: the checkpoint around the layer would take the saved tensors as its own.
    hooks = torch.autograd.graph.saved_tensors_hooks(_detached, _unpacked)
    with torch.cuda.stream(stream), torch.enable_grad(), hooks:
        a = torch.ones(16, 16, device=like.device, dtype=like.dtype, requires_grad=True)
        torch.autograd.grad(torch.nn.functional.linear(a, a, a[0]).sum(), a)


class _Buffer:
    """A tensor graphs read or write at a fixed address: its own, or a kept capture's output in the pool. It notes, by a
    weak reference, the tensor whose values it holds, so a copy from that tensor unchanged (the same one at the same
    version) skips."""

    def __init__(self, like: torch.Tensor | None = None, *, tensor: torch.Tensor | None = None):
        self.tensor = torch.empty_like(like, memory_format=torch.contiguous_format) if tensor is None else tensor
        self._source: weakref.ref | None = None
        self._version = -1

    def holds(self, source: torch.Tensor) -> bool:
        return self._source is not None and self._source() is source and source._version == self._version

    def hold(self, source: torch.Tensor) -> None:
        """Note that the buffer holds ``source``'s values, which a copy or a clone between the two made."""
        self._source, self._version = weakref.ref(source), source._version

    def forget(self) -> None:
        """A graph wrote the buffer: it holds no noted tensor's values."""
        self._source = None

    def copy_from(self, source: torch.Tensor) -> None:
        if not self.holds(source):
            self.tensor.copy_(source)
            self.hold(source)

    def hand_out(self) -> torch.Tensor:
        """The buffer's memory as a tensor of its own, noted as held: for a reader done with it before a graph writes
        the buffer again."""
        alias = self.tensor.detach()
        self.hold(alias)
        return alias


class _Session:
    """Process-wide: the graphs' pool and capture stream, the buffers the layers share, the calls of the optimizer step
    under way and of the last one, how many steps in a row made them and their reserved peak, why captures closed, once
    they have, and a clock of the replays, which says whose kept activations or stashed outputs a replay may have
    overwritten."""

    def __init__(self):
        self.pool = None
        self.stream: torch.cuda.Stream | None = None
        self.buffers: dict[Hashable, _Buffer] = {}
        self.captured: list[torch.nn.Module] = []
        self.calls: set = set()
        self.previous: set = set()
        self.streak = 0
        self.closed: str | None = None
        # Every layer's graphs built, alive: the allocator frees a pool's memory only once no graph holds it.
        self.graphs: weakref.WeakSet = weakref.WeakSet()
        self.released = False
        self.peak = 0
        # The pool, and the input buffers of the layers that keep their activations in it.
        self.pool_bytes = 0
        # The BLAS workspaces of the capture stream, which the allocator holds beside the pool.
        self.stream_bytes = 0
        self.keeping = True
        self.kept_bytes: int | None = None
        # The most a layer's eager recompute left allocated for its backward before any capture: its activations.
        self.activation_bytes = 0
        self.replays = 0
        # By capture, in capture order: the clock at the last replay of its graphs.
        self.replayed_at: list[int] = []
        self._hook = None
        self._reported = 0

    def ensure_step_hook(self) -> None:
        if self._hook is None:
            self._hook = register_optimizer_step_post_hook(self._on_optimizer_step)

    def ensure_stream(self, like: torch.Tensor) -> None:
        """The capture stream, made once with the BLAS workspaces its captures use, so a capture taken again after a
        refusal finds them."""
        if self.stream is None:
            allocated = torch.cuda.memory_allocated()
            self.stream = torch.cuda.Stream()
            _ensure_blas_workspaces(self.stream, like)
            self.stream_bytes = torch.cuda.memory_allocated() - allocated

    def buffer(self, name: Hashable, like: torch.Tensor) -> _Buffer:
        key = (name, _meta(like))
        if key not in self.buffers:
            self.buffers[key] = _Buffer(like)
        return self.buffers[key]

    def handing_over(self, hidden_states: torch.Tensor) -> _LayerGraphs | None:
        """The last capture, where its output buffer still holds ``hidden_states``, the clone its last forward replay
        handed out: the call takes the previous layer's output."""
        if self.captured:
            last = self.captured[-1].__dict__[_GRAPHS_ATTR]
            if last.output.holds(hidden_states):
                return last
        return None

    def may_capture(self, call: tuple) -> bool:
        """``STABLE_STEPS`` optimizer steps in a row made the same calls, this one among them, so their reserved peak is
        the steady step's that a capture is budgeted against."""
        return self.closed is None and self.streak >= STABLE_STEPS and call in self.previous

    def fits(self, extra: int = 0) -> bool:
        """Whether ``extra`` bytes more fit beside the steady peak, the pool and the outputs stashed for an eager
        recompute, leaving the headroom free."""
        return (
            spare_bytes(self.peak + self.stream_bytes + self.pool_bytes + held_bytes() + extra, HEADROOM_FRACTION) >= 0
        )

    def later_captures(self) -> int:
        """The captures the steady step's calls leave after the next one."""
        return max(len(self.previous) - len(self.captured) - 1, 0)

    def may_keep(self) -> bool:
        """Whether the next capture keeps its activations: two layers' fit beside the pool and every output each later
        capture may stash, which saves more recompute per byte than kept activations do. The second layer's is the
        scratch of the first capture that keeps none, whose activations find the pool's free memory taken by the kept
        ones. Before the first capture a layer's activations are those an eager recompute left, and with none measured
        the first capture tries."""
        if not (self.keeping and uses_kept_activations()):
            return False
        activations = self.kept_bytes if self.kept_bytes is not None else self.activation_bytes
        if not activations:
            return True
        stashes = self.later_captures() * sum(stash_sizes()) if uses_recompute_stash() else 0
        return self.fits(2 * activations + stashes)

    def stash_count(self) -> int:
        """How many of its layer's outputs the next capture, which keeps no activations, stashes for a recompute graph:
        the most that fit, before the first capture that recomputes beside a layer's activations of scratch, leaving
        each later capture room for its first output and the scratch its recompute of the others takes, and, until a
        capture stashed nothing, the scratch the first output takes in that capture's recompute."""
        sizes = stash_sizes()
        if not uses_recompute_stash() or not sizes:
            return 0
        graphs = [layer.__dict__[_GRAPHS_ATTR] for layer in self.captured]
        recomputing = any(not g.keeps for g in graphs)
        scratch = 0 if recomputing or self.kept_bytes is None else self.kept_bytes
        if not scratch and all(g.keeps or g.stashes for g in graphs):
            scratch = sizes[0]
        later = self.later_captures()
        # The fewest outputs a recompute graph took back so far sized the scratch: one taking back fewer grows it.
        fewest = min((g.stashed_count for g in graphs if g.stashes), default=len(sizes))
        reserve = later * sizes[0] + sum(sizes[1:fewest]) if later else 0
        return resolve_stash_count(sizes, reserve, lambda nbytes: self.fits(nbytes + scratch))

    def tick(self, index: int) -> int:
        """The clock after a replay of capture ``index``."""
        self.replays += 1
        self.replayed_at[index] = self.replays
        return self.replays

    def memory_refusal(self) -> str:
        gib = 2**30
        return (
            f"their {(self.pool_bytes + self.stream_bytes) / gib:.2f} GiB pool beside the {self.peak / gib:.2f} GiB "
            f"reserved peak leaves under {HEADROOM_FRACTION:.0%} of the device free"
        )

    def close(self, reason: str) -> None:
        """Release every capture and allow no capture after. The call that closes, each backward still to run and any
        autograd graph kept past its backward hold the graphs they replay, so the pool's memory goes back to the device
        at the end of the first optimizer step that none is left."""
        if self.closed is not None:
            return
        self.closed = reason
        self.keeping = False
        for layer in self.captured:
            layer.__dict__.pop(_GRAPHS_ATTR, None)
        self.captured.clear()
        self.buffers.clear()
        self.pool = self.stream = None
        if is_global_main_process():
            logger.info(f"Decoder layers run eagerly from here on: {reason}.")

    def _on_optimizer_step(self, optimizer, args, kwargs) -> None:
        if self.closed is not None and not self.released and not self.graphs:
            # The capture stream's workspaces with the pool: the next GEMM on a stream allocates its own again.
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            self.released = True
        # Read before the first capture only: the pool's reservations count in pool_bytes.
        if self.pool is None:
            self.peak = max(self.peak, torch.cuda.max_memory_reserved())
        if self.captured and len(self.captured) != self._reported and is_global_main_process():
            gib = 2**30
            graphs = [layer.__dict__[_GRAPHS_ATTR] for layer in self.captured]
            counts = collections.Counter(g.stashed_count for g in graphs if g.stashes)
            stashed = ", ".join(f"{layers} of them {count}" for count, layers in sorted(counts.items(), reverse=True))
            logger.info(
                f"{len(graphs)} decoder layers replay CUDA graphs from a "
                f"{(self.pool_bytes + self.stream_bytes) / gib:.2f} GiB pool, "
                f"captured on a {self.peak / gib:.2f} GiB reserved peak; {sum(g.keeps for g in graphs)} of them keep "
                f"their activations for the backward and {sum(g.stashes for g in graphs)} recompute them around "
                f"outputs their forward stashed ({stashed or 'none'})."
            )
            self._reported = len(self.captured)
        if self.calls:
            self.streak = self.streak + 1 if self.calls == self.previous else 1
            self.previous, self.calls = self.calls, set()


_session = _Session()


@contextlib.contextmanager
def _aliased(layer: torch.nn.Module, params: list[torch.nn.Parameter]):
    """``layer`` holding a fresh parameter on each of ``params``' storages, which it yields in their order."""
    aliases = {id(p): torch.nn.Parameter(p.detach()) for p in params}
    owners = [
        (module, name, p) for module in layer.modules() for name, p in module._parameters.items() if id(p) in aliases
    ]
    for module, name, p in owners:
        module._parameters[name] = aliases[id(p)]
    try:
        yield [aliases[id(p)] for p in params]
    finally:
        for module, name, p in owners:
            module._parameters[name] = p


def _record(graph: torch.cuda.CUDAGraph, body: Callable):
    """``body()`` captured into ``graph`` from the session pool, on the capture stream the caller made current."""
    graph.capture_begin(_session.pool, capture_error_mode="thread_local")
    try:
        return body()
    finally:
        graph.capture_end()


class _LayerGraphs:
    """One layer's captured forward and backward, the buffers they read and write, the trainable parameters whose
    gradients the backward graph writes into one flat buffer and, for a layer that keeps its activations or recomputes
    them around stashed outputs, which call's forward wrote them."""

    def __init__(
        self,
        layer: torch.nn.Module,
        key: Hashable,
        hidden_states: torch.Tensor,
        tensors: list,
        keep: bool,
        stash_count: int,
    ):
        session = _session
        session.graphs.add(self)
        self.session = session
        self.key = key
        self.keeps = keep
        self.stash_count = 0 if keep else stash_count
        self.stashes = self.stash_count > 0
        self.index = len(session.replayed_at)
        session.replayed_at.append(0)
        self.params = [p for p in layer.parameters() if p.requires_grad]
        # The input is the output buffer of the capture whose replay made the hidden states, read in place, unless this
        # layer keeps its activations and that buffer is shared: kept activations may hold the input, which a later
        # layer's replay would overwrite there. Else a kept capture has a buffer of its own.
        previous = session.handing_over(hidden_states)
        adopted = previous is not None and (previous.keeps or not keep)
        if adopted:
            self.hidden = previous.output
        elif keep:
            self.hidden = _Buffer(hidden_states)
        else:
            self.hidden = session.buffer(("hidden_states", 0), hidden_states)
        self.owns_input = keep and not adopted
        self.inputs = {slot: session.buffer(slot, t) for slot, t in tensors}
        # A kept capture's output is its forward graph's own in the pool, set at the capture. Any other forward graph
        # copies its output into the shared buffer its input is not, so a backward replaying it leaves the input whole.
        self.parity: int | None = None
        if not keep:
            self.parity = previous.parity ^ 1 if adopted and not previous.keeps else 1
            self.output = session.buffer(("hidden_states", self.parity), hidden_states)
        # The gradient arriving at the output and the one the backward graph leaves for the input share a buffer, which
        # then holds the next backward's incoming gradient.
        self.grad = session.buffer("grad", hidden_states)
        # Whether the backward of the norm on the input writes the input's gradient into that buffer itself, so the
        # backward graph copies nothing there.
        self.grad_written = False
        dtypes = {p.dtype for p in self.params}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"{type(layer).__name__} trains parameters in {sorted(map(str, dtypes))}, where a layer graph writes "
                "their gradients into one buffer: the family's graph key must refuse it. HALO_LAYER_GRAPHS=0 runs the "
                "layer eagerly."
            )
        flat = hidden_states.new_empty(sum(p.numel() for p in self.params), dtype=dtypes.pop() if dtypes else None)
        self.param_grads = session.buffer(("param_grads", tuple(_meta(p) for p in self.params)), flat).tensor
        self.has_grad: list[bool] = []
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        # The generator state the dropout masks the graphs rebuild are drawn from, filled before a forward or recompute
        # replay; the backward graph reads the one its activations were made from. Each graph's draws add up to its
        # count.
        self.draws = torch.zeros(2, dtype=torch.int64, device=hidden_states.device)
        self.forward_drawn = 0
        self.recompute_drawn = 0
        # Of a stashing layer: the tensors its forward graph stashes in the pool, how many of the outputs
        # stash_sizes() counts they hold, and the graph recomputing the activations its backward graph reads around
        # them.
        self.stashed: tuple[torch.Tensor, ...] = ()
        self.stashed_count = 0
        self.recompute_graph: torch.cuda.CUDAGraph | None = None
        # A kept capture's output, whose autograd graph holds the activations in the pool for every replay.
        self.root: torch.Tensor | None = None
        self.owner: object | None = None
        self.written = 0
        self._tensors = _tensor_slots(layer)

    def capture(self, layer: torch.nn.Module, forward: Callable, args: tuple, kwargs: dict) -> None:
        """Record the forward, the recompute of a stashing layer and the backward without running any: their scratch
        comes from the session's pool, their results land in the buffers outside it but a kept capture's output."""
        session = _session
        if session.pool is None:
            session.pool = torch.cuda.graph_pool_handle()
        call_args, call_kwargs = _substitute(args, kwargs, {slot: b.tensor for slot, b in self.inputs.items()})
        param_views = _unflatten_dense_tensors(self.param_grads, self.params)

        def run_forward(publish: bool):
            out = forward(layer, x, *call_args, **call_kwargs)
            if (
                not isinstance(out, torch.Tensor)
                or out.shape != x.shape
                or out.dtype != x.dtype
                or not out.is_contiguous()
            ):
                raise RuntimeError(
                    f"{type(layer).__name__}.forward returned {type(out).__name__} where a layer graph needs a "
                    "contiguous tensor shaped like its input: the family's graph key must refuse this call. "
                    "HALO_LAYER_GRAPHS=0 runs the layer eagerly."
                )
            if publish:
                # Outside autograd: a copy it recorded would chain every capture's graph, and its activations, to the
                # shared buffer.
                with torch.no_grad():
                    self.output.tensor.copy_(out)
            return out

        def run_backward(out):
            with writing_grads_into(aliases, param_views), writing_input_grad_into(x, self.grad.tensor):
                grads = torch.autograd.grad(
                    out, (x, *aliases), self.grad.tensor, allow_unused=True, retain_graph=self.keeps
                )
            # The norm on the input writes its gradient there last, once the backward read the gradient arriving at the
            # output in the same buffer; any other gradient is copied there then.
            self.grad_written = grads[0].data_ptr() == self.grad.tensor.data_ptr()
            if not self.grad_written:
                self.grad.tensor.copy_(grads[0])
            # A gradient the backward wrote into its view, as a folded projection's, is there already.
            pairs = [
                (view, g)
                for view, g in zip(param_views, grads[1:], strict=True)
                if g is not None and g.data_ptr() != view.data_ptr()
            ]
            if pairs:
                torch._foreach_copy_([view for view, _ in pairs], [g for _, g in pairs])
            return [g is not None for g in grads[1:]]

        session.stream.wait_stream(torch.cuda.current_stream())
        # The non-reentrant checkpoint's own hooks would hold the saved tensors as recompute handles.
        hooks = torch.autograd.graph.saved_tensors_hooks(_detached, _unpacked)
        # The backward graph reads the tensors the forward or recompute graph it was captured on saved, which no
        # checkpoint recomputes: the fused dropouts store their masks as bits for it.
        bits = storing_dropout_bits()
        with (
            torch.cuda.stream(session.stream),
            torch.enable_grad(),
            hooks,
            bits,
            _aliased(layer, self.params) as aliases,
        ):
            # Leaves made on the capture stream: a live graph of an earlier step can hold a parameter's gradient
            # accumulator, bound to the stream it ran on, which a capture may not wait for.
            x = self.hidden.tensor.detach().requires_grad_()
            stashing = capturing_into_graph(count=self.stash_count) if self.stashes else contextlib.nullcontext()
            with stashing as stash, drawing_into_graph(self.draws) as draws:
                out = _record(self.forward_graph, functools.partial(run_forward, not self.keeps))
            self.forward_drawn = draws.drawn
            # A family forward that stashed nothing for this call leaves the layer replaying its forward.
            self.stashes = self.stashes and bool(stash.held)
            if self.stashes:
                # The forward's activations go back to the pool, where the recompute's take their place.
                out = None
                self.stashed, self.stashed_count = stash.held, stash.planned
                self.recompute_graph = torch.cuda.CUDAGraph()
                with capturing_into_graph(self.stashed), drawing_into_graph(self.draws) as draws:
                    out = _record(self.recompute_graph, functools.partial(run_forward, False))
                self.recompute_drawn = draws.drawn
            self.has_grad = _record(self.backward_graph, functools.partial(run_backward, out))
        torch.cuda.current_stream().wait_stream(session.stream)
        if self.keeps:
            self.root = out
            self.output = _Buffer(tensor=out.detach())

    def tensors_moved(self) -> bool:
        """Whether a parameter or buffer of the layer was replaced, moved or changed ``requires_grad`` since the
        capture, so the graphs would read memory the layer no longer holds."""
        return any(
            slots.get(name) is not t or t.data_ptr() != address or t.requires_grad != requires_grad
            for slots, name, t, address, requires_grad in self._tensors
        )

    def copy_inputs(self, tensors: list) -> None:
        for slot, t in tensors:
            self.inputs[slot].copy_from(t)

    def replay_forward(self, hidden_states: torch.Tensor, tensors: list, token: object) -> None:
        """Run the forward on these inputs; a layer that keeps its activations or stashes an output records ``token``'s
        call as theirs."""
        self.hidden.copy_from(hidden_states)
        self.copy_inputs(tensors)
        self._replay_drawing(self.forward_graph, self.forward_drawn)
        self.output.forget()
        self.written = self.session.tick(self.index)
        self.owner = token if self.keeps or self.stashes else None

    def replay_recompute(self, hidden_states: torch.Tensor, tensors: list) -> None:
        """Recompute, on these inputs, the activations the backward graph reads around the outputs the last forward
        replay stashed."""
        self.hidden.copy_from(hidden_states)
        self.copy_inputs(tensors)
        self._replay_drawing(self.recompute_graph, self.recompute_drawn)
        self.session.tick(self.index)

    def holds_activations_of(self, token: object) -> bool:
        """Whether the kept activations or the stashed outputs are the ones ``token``'s forward wrote: neither this
        layer nor one captured before it, whose scratch may lie on them, replayed since."""
        return self.owner is token and max(self.session.replayed_at[: self.index], default=0) < self.written

    def replay_backward(self, grad_output: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        """The input's gradient in the shared buffer the backward graph wrote it to, and each parameter's, copied out:
        the parameters' views of one flat copy, which the gradient accumulation keeps as they are. The backward the
        input's gradient goes to next reads it in place, before its own graph writes that buffer; a gradient that
        reaches it as another tensor, such as a sum with another path's or a hook's, is copied in."""
        self.grad.copy_from(grad_output)
        self.backward_graph.replay()
        self.session.tick(self.index)
        self.owner = None
        views = _unflatten_dense_tensors(self.param_grads.clone(), self.params)
        return self.grad.hand_out(), [v if has else None for v, has in zip(views, self.has_grad, strict=True)]

    def _replay_drawing(self, graph: torch.cuda.CUDAGraph, drawn: int) -> None:
        """Replay ``graph`` from the generator's state, advancing it past the graph's draws as their eager calls do."""
        if not drawn:
            graph.replay()
            return
        offset = fill_draw_buffer(self.draws)
        graph.replay()
        finish_graph_draws(self.draws, offset, drawn)


class _ReplayedLayer(torch.autograd.Function):
    """Forward: the layer's forward graph, its output copied out. Backward: the backward graph, after rebuilding the
    activations it reads unless the layer still holds the ones this forward wrote: from the generator state the forward
    drew from, a stashing layer replays its recompute graph, its forward graph first where the stashed outputs are no
    longer this forward's, and any other layer its forward graph. Nothing goes through ``save_for_backward``, so the
    checkpoint around the layer packs nothing and never recomputes it."""

    @staticmethod
    def forward(ctx, graphs: _LayerGraphs, tensors: list, hidden_states: torch.Tensor, *params):
        ctx.graphs, ctx.tensors, ctx.hidden_states = graphs, tensors, hidden_states
        ctx.versions = [t._version for t in (hidden_states, *(t for _, t in tensors))]
        ctx.rng_state = torch.cuda.get_rng_state()
        ctx.token = object()
        graphs.replay_forward(hidden_states, tensors, ctx.token)
        out = graphs.output.tensor.clone()
        # The next layer's replay reads it in the buffer, which holds it until a replay writes there again.
        graphs.output.hold(out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        graphs, hidden_states, tensors = ctx.graphs, ctx.hidden_states, ctx.tensors
        if [t._version for t in (hidden_states, *(t for _, t in tensors))] != ctx.versions:
            raise RuntimeError(
                "An input of a decoder layer replaying CUDA graphs was modified in place between its forward and its "
                "backward, which would recompute the layer from the modified values. HALO_LAYER_GRAPHS=0 runs the "
                "layer eagerly."
            )
        if graphs.tensors_moved():
            raise RuntimeError(
                "A parameter or buffer of a decoder layer replaying CUDA graphs was replaced, moved or changed "
                "requires_grad between its forward and its backward, so its backward graph would read memory the "
                "layer no longer holds. HALO_LAYER_GRAPHS=0 runs the layer eagerly."
            )
        holds = graphs.holds_activations_of(ctx.token)
        if graphs.keeps and holds:
            graphs.copy_inputs(tensors)
        else:
            rng_state = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(ctx.rng_state)
            if not (graphs.stashes and holds):
                graphs.replay_forward(hidden_states, tensors, ctx.token)
            if graphs.stashes:
                torch.cuda.set_rng_state(ctx.rng_state)
                graphs.replay_recompute(hidden_states, tensors)
            torch.cuda.set_rng_state(rng_state)
        input_grad, param_grads = graphs.replay_backward(grad_output)
        return None, None, input_grad, *param_grads


def _graph_call(layer, hidden_states, args, kwargs, graph_key) -> tuple[Hashable, list] | None:
    """The call's key and argument tensors where it can replay graphs: a training layer with no backward hook of its own
    under a non-reentrant checkpoint on the device, in a one-rank run outside torch.compile, under gradients, on a
    contiguous CUDA tensor, which the family's key accepts. A multi-rank run shards or exchanges inside its layers
    (FSDP2's unshard, EP, TP), which a replay would skip. A backward hook on the layer may read the gradient of its
    output once the backward ran, and the replay writes the input's gradient over it, in the buffer the two share."""
    if not (
        layer.training
        and getattr(layer, "gradient_checkpointing", False)
        and not (layer._backward_hooks or layer._backward_pre_hooks)
        and torch.is_grad_enabled()
        and type(hidden_states) is torch.Tensor
        and hidden_states.is_cuda
        and hidden_states.is_contiguous()
        and not torch.compiler.is_compiling()
        and uses_layer_graphs()
        and not is_multi_rank_run()
        and checkpoints_on_device(layer)
    ):
        return None
    family_key = graph_key(layer, hidden_states, *args, **kwargs)
    if family_key is None or (arguments := _flatten_arguments(args, kwargs)) is None:
        return None
    arguments_key, tensors = arguments
    key = (
        family_key,
        arguments_key,
        _meta(hidden_states),
        torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda"),
        torch.are_deterministic_algorithms_enabled(),
    )
    return key, tensors


def _try_capture(layer, forward, key, hidden_states, args, kwargs, tensors, keep: bool) -> _LayerGraphs | str:
    """The layer's graphs with their pool's growth counted, or why they do not fit on the device."""
    session = _session
    stash_count = 0 if keep else session.stash_count()
    graphs = _LayerGraphs(layer, key, hidden_states, tensors, keep=keep, stash_count=stash_count)
    reserved, allocated = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    try:
        graphs.capture(layer, forward, args, kwargs)
    except torch.OutOfMemoryError:
        return "their pool did not fit on the device"
    except Exception as e:
        raise RuntimeError(
            f"Capturing a {type(layer).__name__} call into CUDA graphs failed with the error above. A forward or "
            "backward that syncs with the host or launches work a graph cannot hold fails so, and the family's graph "
            "key must refuse such a call. HALO_LAYER_GRAPHS=0 runs the layers eagerly."
        ) from e
    session.pool_bytes += torch.cuda.memory_reserved() - reserved
    own_input = graphs.hidden.tensor.nbytes if graphs.owns_input else 0
    session.pool_bytes += own_input
    if keep and session.kept_bytes is None:
        session.kept_bytes = torch.cuda.memory_allocated() - allocated + own_input
    return graphs if session.fits() else session.memory_refusal()


def _eager_stash_reason(detail: str) -> str | None:
    """Why the layers run eagerly where the first capture cannot keep its activations, for ``detail``; ``None`` where
    the eager stash is off or ``HALO_LAYER_GRAPHS_KEEP=0`` asks for recompute graphs."""
    if not (uses_recompute_stash() and uses_kept_activations()):
        return None
    return (
        f"the first capture's activations {detail}, and the eager stash holds more of the outputs a recompute reads "
        "than recompute graphs beside their pool do"
    )


def _capture(layer, forward: Callable, key: Hashable, hidden_states, args, kwargs, tensors) -> _LayerGraphs | None:
    """The layer's graphs, or ``None`` when they do not fit beside the steady steps' peak, which closes captures. A
    first capture whose kept activations do not fit closes them too where the eager stash runs; otherwise it is taken
    again on a fresh pool, recomputing, as every capture after it does."""
    session = _session
    if session.pool is None:
        session.peak = max(session.peak, torch.cuda.max_memory_reserved())
    if not session.fits():
        session.close(session.memory_refusal())
        return None
    session.ensure_stream(hidden_states)
    keep, first = session.may_keep(), not session.captured
    if first and not keep and (reason := _eager_stash_reason("do not fit beside the steady steps' peak")):
        session.close(reason)
        return None
    graphs = _try_capture(layer, forward, key, hidden_states, args, kwargs, tensors, keep)
    if isinstance(graphs, str) and keep and first:
        session.pool, session.pool_bytes = None, 0
        torch.cuda.empty_cache()
        if reason := _eager_stash_reason(f"did not fit ({graphs})"):
            session.close(reason)
            return None
        session.keeping = False
        graphs = _try_capture(layer, forward, key, hidden_states, args, kwargs, tensors, keep=False)
    if isinstance(graphs, str):
        session.close(graphs)
        return None
    layer.__dict__[_GRAPHS_ATTR] = graphs
    session.captured.append(layer)
    stop_stashing("decoder layers replay CUDA graphs, whose pool takes the memory the stash would")
    return graphs


def restart_capture_count(reason: str) -> None:
    """Count ``STABLE_STEPS`` steady optimizer steps again before the next capture, whose budget the steps measured
    before cannot hold, as when weights came back to the device; captures already taken close, ``reason`` given."""
    if _session.captured:
        _session.close(reason)
    else:
        _session.streak = 0


def build_graphed_forward(forward: Callable, graph_key: Callable[..., Hashable | None]) -> Callable:
    """``forward``, a decoder layer's, replaying CUDA graphs where ``graph_key(layer, hidden_states, *args, **kwargs)``
    returns a key: a call whose kernels launch nothing on the host's behalf, read no host value and return the hidden
    states alone. The key names what the graphs fix beyond the arguments' shapes (dropout rates, adapter scales), so a
    call that changes it, or a shape, after a capture closes captures and runs eagerly, as does a layer whose parameters
    or buffers moved and an eager call larger than the capture, as an evaluation at a larger batch makes."""

    @functools.wraps(forward)
    def graphed_forward(self, hidden_states, *args, **kwargs):
        # A recompute is an eager call's: a replayed one packs nothing for the checkpoint to recompute.
        if _session.closed is not None or in_backward_pass():
            if _session.pool is not None or _session.closed is not None:
                return forward(self, hidden_states, *args, **kwargs)
            allocated = torch.cuda.memory_allocated()
            try:
                return forward(self, hidden_states, *args, **kwargs)
            finally:
                # Also where the checkpoint stops the recompute early, once it rebuilt every tensor the backward reads.
                _session.activation_bytes = max(_session.activation_bytes, torch.cuda.memory_allocated() - allocated)
        graphs = self.__dict__.get(_GRAPHS_ATTR)
        call = _graph_call(self, hidden_states, args, kwargs, graph_key)
        if call is None:
            if graphs is not None and hidden_states.numel() > graphs.hidden.tensor.numel():
                _session.close(
                    f"a {type(self).__name__} call larger than its capture ran eagerly, where the memory the captures "
                    "hold may not leave it room"
                )
            return forward(self, hidden_states, *args, **kwargs)
        key, tensors = call
        if graphs is None:
            _session.ensure_step_hook()
            record = (id(self), key)
            _session.calls.add(record)
            if not _session.may_capture(record):
                return forward(self, hidden_states, *args, **kwargs)
            graphs = _capture(self, forward, key, hidden_states, args, kwargs, tensors)
            if graphs is None:
                return forward(self, hidden_states, *args, **kwargs)
        elif graphs.key != key or graphs.tensors_moved():
            _session.close(
                f"a {type(self).__name__} call changed its shapes or its kernels' settings, or a parameter or buffer "
                "of the layer moved, after its capture"
            )
            return forward(self, hidden_states, *args, **kwargs)
        return _ReplayedLayer.apply(graphs, tensors, hidden_states, *graphs.params)

    return graphed_forward
