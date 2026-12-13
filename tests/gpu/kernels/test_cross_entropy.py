#!/usr/bin/env python
"""The cross-entropy kernel against ``F.cross_entropy`` on the fp32 upcast at the release's vocabulary: the sum and
the gradient in bf16, fp16 and fp32, with ignored rows; NaN on a target off the vocabulary; one compile for the shifted
labels' view; its memory against the eager form's; and Muse Glimmer's composite routing its loss through it as
transformers' ``ForCausalLMLoss`` computes it, a missing label shift caught. The fused softcapped head against the eager
head ahead of the kernel, bit for bit, with its argmax hits, in chunks of rows holding one chunk's plane, its gradient
made in the forward and scaled by the one that arrives, projecting only the rows it is given and NaN where they leave
out a scored one, alone and as the composite's head, which projects its scored rows. At the release's shapes, the
head's products over 1,024 and 1,280 rows on the projection table's kernels, with cuBLAS's bits. The one kernel ahead
of the layers that shifts the labels, orders the head's rows and checks the mask, against the eager forms."""

import copy
import os
from unittest import mock

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels import cross_entropy, projection_gemm
from halo.kernels.cross_entropy import (
    fused_cross_entropy_sum,
    resolve_head_rows,
    resolve_shifted_head_rows,
    softcapped_head_cross_entropy_sum,
    warm_fused_cross_entropy_kernels,
    warm_softcapped_head_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.projection_gemm import projection_product
from halo.models.families import muse_glimmer as family
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

VOCAB = 202048
ROWS = 257
# The release's head: its output multiplier and final softcap, and a hidden width the head tests project from.
LOGIT_SCALE, SOFTCAP = 0.19611613513818404, 20.0
HEAD_WIDTH = 512
# The release's hidden width, the width of the head's gradient GEMM.
RELEASE_WIDTH = 6656
# Columns the head inputs tie on every row, and the one of them torch's argmax names.
TIED_COLUMNS = (5, 17, 100)


def _plane(dtype: torch.dtype, rows: int = ROWS, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits at the softcapped head's scale (|x| < 20) and targets, about a third of them ignored."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = (torch.randn(rows, VOCAB, device="cuda", generator=generator) * 4).clamp(-20, 20).to(dtype)
    targets = torch.randint(VOCAB, (rows,), device="cuda", generator=generator)
    targets[torch.rand(rows, device="cuda", generator=generator) < 0.33] = LABEL_IGNORE_INDEX
    return logits, targets


def _gradient(loss_fn, logits: torch.Tensor, targets: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = logits.detach().requires_grad_()
    loss = loss_fn(leaf, targets)
    (loss * scale).backward()
    return loss.detach(), leaf.grad


def _eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")


def _kernel(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return fused_cross_entropy_sum(logits, targets, LABEL_IGNORE_INDEX)


def _ulps_apart(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """How many representable values of their dtype lie between each pair, across zero too."""
    bits, sign = (torch.int32, 0x7FFFFFFF) if got.dtype == torch.float32 else (torch.int16, 0x7FFF)

    def line(t: torch.Tensor) -> torch.Tensor:
        v = t.view(bits).long()
        return torch.where(v < 0, -(v & sign), v)

    return (line(got) - line(want)).abs()


def _assert_within_a_rounding(got: torch.Tensor, want: torch.Tensor) -> None:
    """At most one place of their dtype apart, or 2^-17 of the largest value near zero: the same products summed in
    fp32 in another order (a GEMM over another row count, split along its inner dimension or not), each rounded once.
    A row given another row's gradient lands far outside it."""
    got, want = got.float(), want.float()
    bound = 2**-7 * want.abs() + 2**-17 * want.abs().max()
    outside = int(((got - want).abs() > bound).sum())
    assert outside == 0, f"{outside} of {got.numel()} gradient elements lie past a rounding of the eager head's"


def _fwd_launch_rows(launches: mock.MagicMock) -> list[int]:
    """The row count of each launch of the forward kernel a ``launch`` mock saw."""
    return [
        call.args[1][0] for call in launches.call_args_list if call.args[0] is cross_entropy._cross_entropy_fwd_kernel
    ]


def _head_inputs(dtype: torch.dtype, rows: int = 600, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """Hidden states ``[2, rows / 2, HEAD_WIDTH]``, a frozen head at the vocabulary and targets. The head's
    ``TIED_COLUMNS`` are one row of weights, every third hidden state points along it so the tie is its argmax, a sixth
    of the targets name the first tied column and a sixth another one, and a seventh are ignored."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(VOCAB, HEAD_WIDTH, device="cuda", generator=generator) * (15 / HEAD_WIDTH**0.5)
    weight[list(TIED_COLUMNS)] = weight[TIED_COLUMNS[0]].clone()
    hidden = torch.randn(rows, HEAD_WIDTH, device="cuda", generator=generator)
    hidden[::3] = weight[TIED_COLUMNS[0]] * 3
    targets = torch.randint(VOCAB, (rows,), device="cuda", generator=generator)
    targets[::6] = TIED_COLUMNS[0]
    targets[3::6] = TIED_COLUMNS[1]
    targets[1::7] = LABEL_IGNORE_INDEX
    return hidden.to(dtype).view(2, rows // 2, HEAD_WIDTH), weight.to(dtype), targets


def _eager_head(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The composite's head unfused: ``F.linear``, the logit scale and the softcap, ahead of the kernel's sum; and the
    capped logits."""
    logits = HeadTransform(logit_scale=LOGIT_SCALE, softcap=SOFTCAP).scale_logits(F.linear(hidden, weight))
    return fused_cross_entropy_sum(logits.reshape(-1, VOCAB), targets, LABEL_IGNORE_INDEX), logits.reshape(-1, VOCAB)


def _fused_head(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    scale: float = 1.0,
    rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fused head, its gradient made for a sum backpropagated at ``scale``."""
    grad_scale = torch.tensor(scale, device="cuda", dtype=torch.float32)
    return softcapped_head_cross_entropy_sum(
        hidden, weight, targets, LABEL_IGNORE_INDEX, LOGIT_SCALE, SOFTCAP, grad_scale, rows
    )


def test_matches_eager(dtype: torch.dtype) -> None:
    """The sum within fp32 reordering, and the gradient as close as a log-sum-exp of 202k terms summed in another order
    leaves it: a rounding tipped by one place in bf16 and fp16, and up to 1e-5 of each value in fp32 (2^7 places),
    which rounds nothing away."""
    logits, targets = _plane(dtype)
    want_loss, want_grad = _gradient(_eager, logits, targets, 1 / 171)
    got_loss, got_grad = _gradient(_kernel, logits, targets, 1 / 171)
    assert got_loss.dtype == torch.float32 and got_grad.dtype == dtype
    assert torch.allclose(got_loss, want_loss, rtol=2e-6, atol=0), (got_loss.item(), want_loss.item())
    ignored = targets == LABEL_IGNORE_INDEX
    assert ignored.any() and (~ignored).any()
    assert torch.count_nonzero(got_grad[ignored]) == 0
    apart = _ulps_apart(got_grad, want_grad)
    places, share = (2**7, 1.0) if dtype == torch.float32 else (1, 1e-3)
    assert apart.max().item() <= places, f"a gradient element {apart.max().item()} places from the eager form's"
    differ = (apart > 0).float().mean().item()
    assert differ < share, f"{differ:.2e} of the gradient differs from the eager form's"


def test_an_off_vocabulary_target_makes_its_row_nan() -> None:
    """A target past the vocabulary, or negative and not ignored, makes the sum NaN and its row's gradient NaN, so the
    step guard skips the step; the other rows keep finite gradients."""
    logits, targets = _plane(torch.bfloat16, rows=8)
    targets.copy_(torch.arange(8, device="cuda"))
    targets[2], targets[5] = VOCAB, -7
    loss, grad = _gradient(_kernel, logits, targets, 1.0)
    off = torch.zeros(8, dtype=torch.bool, device="cuda")
    off[[2, 5]] = True
    assert loss.isnan(), loss.item()
    assert grad[off].isnan().all() and grad[~off].isfinite().all(), grad.isnan().sum(dim=1).tolist()


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_one_compile_serves_the_shifted_labels() -> None:
    """``ForCausalLMLoss`` shifts the labels by a view one element into a padded copy, 8 bytes off the warm-up's
    alignment, and the incoming gradient is a scalar of any provenance: neither selects a new binary mid-run, alone or
    in the softcapped head at the release's scales."""
    kernels = (cross_entropy._cross_entropy_fwd_kernel, cross_entropy._cross_entropy_bwd_kernel)
    # Start from an empty cache so a call selecting its own binary shows as a new entry.
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_fused_cross_entropy_kernels(torch.device("cuda"), torch.bfloat16, VOCAB, LABEL_IGNORE_INDEX)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    logits, targets = _plane(torch.bfloat16, rows=64)
    padded = F.pad(targets, (0, 1), value=LABEL_IGNORE_INDEX)
    shifted = torch.cat([padded.new_full((1,), LABEL_IGNORE_INDEX), padded])[1:-1]
    assert shifted.data_ptr() % 16 == 8
    _kernel(logits.detach().requires_grad_(), shifted).backward(torch.ones(3, device="cuda")[1])
    hidden, weight, _ = _head_inputs(torch.bfloat16, rows=64)
    total, _ = softcapped_head_cross_entropy_sum(
        hidden.requires_grad_(),
        weight,
        shifted,
        LABEL_IGNORE_INDEX,
        LOGIT_SCALE,
        SOFTCAP,
        torch.ones(3, device="cuda")[1],
    )
    total.backward(torch.ones(3, device="cuda")[1])
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "the shifted labels compiled a new binary"


def test_holds_no_fp32_plane() -> None:
    """Forward and backward add the gradient plane and little else, where the eager form holds two fp32 planes."""
    logits, targets = _plane(torch.bfloat16, rows=1024)
    plane = logits.numel() * logits.element_size()

    def peak(loss_fn) -> int:
        leaf = logits.detach().requires_grad_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        loss_fn(leaf, targets).backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    eager, kernel = peak(_eager), peak(_kernel)
    assert eager >= 4 * plane, (
        f"the eager form peaked {eager / plane:.2f} planes over its input, under the control's 4"
    )
    assert kernel <= 1.05 * plane, f"the kernel peaked {kernel / plane:.2f} bf16 planes over its input"


def test_softcapped_head_is_the_eager_head(dtype: torch.dtype, autocast: bool) -> None:
    """The sum and the hidden states' gradient of the eager head ahead of the kernel, bit for bit, at logits saturating
    the softcap and near zero, with ignored rows; a row hits where torch's argmax of the capped logits is its target, so
    a target tied with the first maximal column misses."""
    hidden, weight, targets = _head_inputs(dtype)
    scale = 1 / 171

    def run(head) -> tuple[torch.Tensor, ...]:
        leaf = hidden.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            total, extra = head(leaf, weight, targets)
        (total * scale).backward()
        return total.detach(), leaf.grad, extra

    want_total, want_grad, logits = run(_eager_head)
    got_total, got_grad, hits = run(lambda *args: _fused_head(*args, scale=scale))
    assert got_total.dtype == torch.float32 and got_grad.dtype == dtype and hits.dtype == torch.int32
    assert torch.equal(got_total, want_total), (got_total.item(), want_total.item())
    differ = int((got_grad != want_grad).sum())
    assert differ == 0, f"{differ} of {got_grad.numel()} gradient elements differ from the eager head's"
    assert logits.abs().max().item() > 0.99 * SOFTCAP, "no logit saturates the softcap"
    scored = targets != LABEL_IGNORE_INDEX
    assert torch.equal(hits.bool(), (logits.argmax(-1) == targets) & scored)
    tied = (targets == TIED_COLUMNS[1]) & scored
    assert hits.sum().item() > 0 and tied.any() and hits[tied].sum().item() == 0, (
        hits.sum().item(),
        tied.sum().item(),
    )


def test_softcapped_head_holds_one_chunks_plane() -> None:
    """Forward and backward add the plane of one chunk of rows and little else, where the eager head holds three planes
    of every row: the tanh's output, the capped logits and, in the backward, their gradient."""
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=4 * cross_entropy._HEAD_CHUNK_ROWS)
    plane = targets.numel() * VOCAB * torch.bfloat16.itemsize
    chunk_plane = cross_entropy._HEAD_CHUNK_ROWS * VOCAB * torch.bfloat16.itemsize

    def peak(head) -> int:
        leaf = hidden.detach().requires_grad_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        head(leaf, weight, targets)[0].backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    eager, fused = peak(_eager_head), peak(_fused_head)
    assert eager >= 2.9 * plane, (
        f"the eager head peaked {eager / plane:.2f} planes over its input, under the control's 2.9"
    )
    assert fused <= 1.05 * chunk_plane, f"the fused head peaked {fused / chunk_plane:.2f} chunk planes over its input"


def test_head_warm_up_takes_a_weight_that_requires_grad() -> None:
    """The family warms the head at load, before training freezes it, so the warm-up takes a weight that requires grad
    and leaves it no gradient."""
    weight = torch.nn.Parameter(torch.randn(1000, 64, device="cuda", dtype=torch.bfloat16))
    warm_softcapped_head_kernels(weight)
    assert weight.grad is None, "the warm-up left the weight a gradient"


def test_head_chunks_take_the_warmed_row_counts() -> None:
    """Every multiple of the row quantum from the fewest rows ``resolve_head_rows`` asks for splits into chunks that are
    each a multiple of the quantum from that fewest up to the chunk's most rows: the counts the warm-up loads the
    products' kernels for, none under the counts where cuBLAS splits the gradient's GEMM."""
    quantum, fewest, most = (
        cross_entropy._HEAD_ROW_QUANTUM,
        cross_entropy._HEAD_MIN_CHUNK_ROWS,
        cross_entropy._HEAD_CHUNK_ROWS,
    )
    warmed = set(range(fewest, most + 1, quantum))
    for rows in range(fewest, 1 << 16, quantum):
        chunks = cross_entropy._head_chunks(rows)
        assert [start for start, _ in chunks] == [0, *(stop for _, stop in chunks[:-1])] and chunks[-1][1] == rows
        sizes = {stop - start for start, stop in chunks}
        assert sizes <= warmed, (rows, sorted(sizes))


def test_softcapped_head_chunks_are_the_eager_head() -> None:
    """2,860 rows in chunks of at most 1,024 take three, of 4, 4 and 3 quanta of 256 rows, the 44 rows past the last
    quantum joining the last: the eager head's sum and hits bit for bit, and its gradient within a rounding, since cuBLAS
    may split a chunk's product along the vocabulary where the whole one's is not."""
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=2860)
    leaf = hidden.detach().requires_grad_()
    want_total, logits = _eager_head(leaf, weight, targets)
    want_total.backward()
    want_grad, leaf.grad = leaf.grad, None
    with (
        mock.patch.object(cross_entropy, "_HEAD_CHUNK_ROWS", 1024),
        mock.patch.object(cross_entropy, "_HEAD_ROW_QUANTUM", 256),
        mock.patch.object(cross_entropy, "launch", wraps=cross_entropy.launch) as launches,
    ):
        got_total, hits = _fused_head(leaf, weight, targets)
    got_total.backward()
    chunks = _fwd_launch_rows(launches)
    assert chunks == [1024, 1024, 812], chunks
    assert torch.equal(got_total, want_total), (got_total.item(), want_total.item())
    assert torch.equal(hits.bool(), (logits.argmax(-1) == targets) & (targets != LABEL_IGNORE_INDEX))
    _assert_within_a_rounding(leaf.grad, want_grad)


def test_head_products_take_the_table_at_the_release_shapes() -> None:
    """On the H100 SXM at the release's head, 202,048 rows of 6,656: the hidden states' gradient over a chunk of 1,024
    rows and the logits over 1,024 and 1,280 rows run on the projection table's QuACK tiles, the gradient over 1,280
    rows on cuBLAS's mm, each with the bits of cuBLAS's mm; the fused head over 1,024 rows makes its sum and gradient
    through the tiles, bit for bit the eager head's."""
    if not projection_gemm._on_table_gpu(torch.cuda.current_device()):
        log("SKIP: the table was measured on the H100 SXM")
        return
    generator = torch.Generator(device="cuda").manual_seed(4)
    weight = (torch.randn(VOCAB, RELEASE_WIDTH, device="cuda", generator=generator) * 0.02).to(torch.bfloat16)
    for rows, tiles in ((1024, 1), (1280, 0)):
        plane = (torch.randn(rows, VOCAB, device="cuda", generator=generator) * 1e-3).to(torch.bfloat16)
        out = torch.empty(rows, RELEASE_WIDTH, device="cuda", dtype=torch.bfloat16)
        with mock.patch.object(projection_gemm, "_quack_product", wraps=projection_gemm._quack_product) as quack:
            projection_product(plane, weight, out, beta=0.0)
        assert quack.call_count == tiles, (rows, quack.call_count)
        assert torch.equal(out, torch.mm(plane, weight)), f"the gradient over {rows} rows differs from cuBLAS's mm"
    for rows in (1024, 1280):
        states = torch.randn(rows, RELEASE_WIDTH, device="cuda", generator=generator).to(torch.bfloat16)
        logits = torch.empty(rows, VOCAB, device="cuda", dtype=torch.bfloat16)
        with mock.patch.object(projection_gemm, "_quack_product", wraps=projection_gemm._quack_product) as quack:
            projection_product(states, weight.t(), logits, beta=0.0)
        assert quack.call_count == 1, (rows, quack.call_count)
        assert torch.equal(logits, torch.mm(states, weight.t())), f"the logits over {rows} rows differ from cuBLAS's"
    del plane, out, logits
    hidden = torch.randn(1, 1024, RELEASE_WIDTH, device="cuda", generator=generator).to(torch.bfloat16)
    targets = torch.randint(VOCAB, (1024,), device="cuda", generator=generator)
    targets[1::7] = LABEL_IGNORE_INDEX
    scale = 1 / 171

    def run(head) -> tuple[torch.Tensor, torch.Tensor]:
        leaf = hidden.detach().requires_grad_()
        total = head(leaf, weight, targets)[0]
        (total * scale).backward()
        return total.detach(), leaf.grad

    want_total, want = run(_eager_head)
    with mock.patch.object(projection_gemm, "_quack_product", wraps=projection_gemm._quack_product) as quack:
        got_total, got = run(lambda *args: _fused_head(*args, scale=scale))
    assert quack.call_count == 2, quack.call_count
    assert torch.equal(got_total, want_total), (got_total.item(), want_total.item())
    differ = int((got != want).sum())
    assert differ == 0, f"{differ} of {got.numel()} gradient elements differ from the eager head's"


def test_softcapped_head_scales_its_gradient_in_the_backward() -> None:
    """The gradient the forward makes for its scale is the eager head's at that scale, bit for bit, and a backward at
    another scale gets it times their ratio, a second backward through the graph too."""
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=64)
    leaf = hidden.detach().requires_grad_()
    eager_total, _ = _eager_head(leaf, weight, targets)
    (eager_total * 0.5).backward()
    want, leaf.grad = leaf.grad, None
    total, _ = _fused_head(leaf, weight, targets, scale=0.5)
    (total * 0.5).backward(retain_graph=True)
    assert torch.equal(leaf.grad, want), "the gradient made for the sum's scale is not the eager head's"
    leaf.grad = None
    (total * 1.5).backward()
    assert torch.equal(leaf.grad, want * 3), "a backward at 3x the made gradient's scale got another gradient"


def test_softcapped_head_projects_only_its_rows() -> None:
    """``resolve_head_rows`` picks the scored rows in order, then the first unscored ones up to a multiple of the row
    quantum and at least a chunk's fewest rows, and none where that is every row. Given them, the head projects those
    rows alone and gives the eager head's sum and hits on every row bit for bit, a zero gradient on the others and the
    eager gradient within a rounding; an index leaving out a scored row makes the sum and the gradient NaN."""
    quantum, fewest = cross_entropy._HEAD_ROW_QUANTUM, cross_entropy._HEAD_MIN_CHUNK_ROWS
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=4 * quantum + 2 * fewest)
    targets[: 4 * quantum + 40] = LABEL_IGNORE_INDEX
    rows = resolve_head_rows(targets, LABEL_IGNORE_INDEX)
    scored = targets != LABEL_IGNORE_INDEX
    picked = scored.nonzero().squeeze(1)
    padded = -(-picked.numel() // quantum) * quantum
    assert fewest < padded < targets.numel(), (fewest, padded, targets.numel())
    assert rows is not None and rows.numel() == padded and torch.equal(rows[: picked.numel()], picked)
    assert torch.equal(rows[picked.numel() :], torch.arange(rows.numel() - picked.numel(), device="cuda"))
    assert resolve_head_rows(torch.zeros_like(targets), LABEL_IGNORE_INDEX) is None
    few = torch.full_like(targets, LABEL_IGNORE_INDEX)
    few[-5:] = 1
    assert resolve_head_rows(few, LABEL_IGNORE_INDEX).numel() == fewest
    leaf = hidden.detach().requires_grad_()
    want_total, logits = _eager_head(leaf, weight, targets)
    want_total.backward()
    want_grad, leaf.grad = leaf.grad, None
    with mock.patch.object(cross_entropy, "launch", wraps=cross_entropy.launch) as launches:
        got_total, hits = _fused_head(leaf, weight, targets, rows=rows)
    got_total.backward()
    assert sum(_fwd_launch_rows(launches)) == rows.numel(), _fwd_launch_rows(launches)
    assert torch.equal(got_total, want_total), (got_total.item(), want_total.item())
    assert torch.equal(hits.bool(), (logits.argmax(-1) == targets) & scored)
    unprojected = torch.ones_like(scored)
    unprojected[rows] = False
    assert torch.count_nonzero(leaf.grad.view(-1, HEAD_WIDTH)[unprojected]) == 0
    _assert_within_a_rounding(leaf.grad, want_grad)
    leaf = hidden.detach().requires_grad_()
    short, _ = _fused_head(leaf, weight, targets, rows=rows[1:])
    short.backward()
    assert short.isnan() and leaf.grad.isnan().all(), (short.item(), int(leaf.grad.isnan().sum()))


def test_shifted_head_rows_are_the_eager_ones() -> None:
    """``resolve_shifted_head_rows``'s targets, row index and mask check, from one kernel, against
    ``_shifted_targets``, ``resolve_head_rows`` and the mask's ``all``: batches of one and several rows, one past the
    kernel's block, with every target scored, three quarters, a few and none, under no mask, a mask of ones and one
    hiding a token, all on the warm-up's binaries; a mask of another dtype is refused."""
    kernel = cross_entropy._head_targets_kernel
    # Start from an empty cache so a call selecting its own binary shows as a new entry.
    kernel.device_caches.clear()
    warm_fused_cross_entropy_kernels(torch.device("cuda"), torch.bfloat16, VOCAB, LABEL_IGNORE_INDEX)
    warm = _compiled_binaries(kernel)
    generator = torch.Generator(device="cuda").manual_seed(5)
    for rows, length in ((1, 1024), (1, 2048), (3, 2048), (6, 1024), (2, 5003), (1, 17)):
        labels = torch.randint(VOCAB, (rows, length), device="cuda", generator=generator)
        hiding = torch.ones_like(labels)
        hiding[-1, length // 2] = 0
        for share in (1.0, 0.75, 0.01, 0.0):
            given = labels.masked_fill(torch.rand(rows, length, device="cuda", generator=generator) >= share, -100)
            want = family._shifted_targets(given, None, LABEL_IGNORE_INDEX, given.device)
            want_rows = resolve_head_rows(want, LABEL_IGNORE_INDEX)
            for mask in (None, torch.ones_like(labels), hiding):
                targets, got_rows, hides = resolve_shifted_head_rows(given, LABEL_IGNORE_INDEX, mask)
                case = (rows, length, share, None if mask is None else int(mask.all()))
                assert torch.equal(targets, want), case
                assert (got_rows is None) == (want_rows is None), case
                assert got_rows is None or torch.equal(got_rows, want_rows), case
                assert hides == (None if mask is None else mask is hiding), case
    assert _compiled_binaries(kernel) == warm, "a call compiled a new binary"
    try:
        resolve_shifted_head_rows(labels, LABEL_IGNORE_INDEX, hiding.bool())
    except ValueError:
        return
    raise AssertionError("a bool mask was taken")


def test_a_zero_divisor_gives_the_eager_heads_zero_gradient() -> None:
    """Every target ignored and the sum divided by 0, as a step with no scored target divides it: the fused head under
    the infinite scale that divisor makes gives the hidden states the eager head's gradient of zeros, not NaN, and
    both heads a NaN loss."""
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=64)
    targets.fill_(LABEL_IGNORE_INDEX)
    results = []
    for head in (_eager_head, lambda *args: _fused_head(*args, scale=float("inf"))):
        leaf = hidden.detach().requires_grad_()
        total, _ = head(leaf, weight, targets)
        loss = total / 0
        loss.backward()
        results.append((loss.detach(), leaf.grad))
    (eager_loss, eager_grad), (fused_loss, fused_grad) = results
    assert eager_loss.isnan() and fused_loss.isnan(), (eager_loss.item(), fused_loss.item())
    assert torch.count_nonzero(eager_grad) == 0, "the eager head's gradient is not zero"
    assert torch.equal(fused_grad, eager_grad), f"{int(fused_grad.isnan().sum())} NaN elements of the fused gradient"


def test_glimmer_loss_is_transformers(model) -> None:
    """The composite's loss on the kernel, against ``ForCausalLMLoss`` on its own logits, under ``num_items_in_batch``
    and the mean; a call that skips the label shift lands far from it."""
    vocab = model.config.text_config.vocab_size
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(vocab, (2, 64), generator=generator).cuda()
    labels = tokens.clone()
    labels[:, :20] = LABEL_IGNORE_INDEX
    count = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    assert model.loss_function is family._causal_lm_loss
    for items in (count, None):
        with mock.patch.object(family, "fused_cross_entropy_sum", wraps=fused_cross_entropy_sum) as kernel:
            out = model(input_ids=tokens, labels=labels, num_items_in_batch=items, use_cache=False)
        assert kernel.call_count == 1, kernel.call_count
        want = ForCausalLMLoss(out.logits.detach(), labels, vocab, num_items_in_batch=items)
        assert torch.allclose(out.loss, want, rtol=2e-6, atol=0), (out.loss.item(), want.item())
    unshifted = family._causal_lm_loss(out.logits.detach(), labels, vocab, shift_labels=labels)
    assert not torch.allclose(unshifted, want, rtol=2e-6, atol=0), "an unshifted call matched the shifted loss"


def test_glimmer_fused_head_is_the_eager_head(model) -> None:
    """The composite with its head frozen takes a training loss on the fused head: the loss and the gradient of every
    parameter as the eager head gives them, bit for bit, no logits, and the eager logits' token accuracy."""
    model = copy.deepcopy(model)
    model.lm_head.weight.requires_grad_(False)
    vocab = model.config.text_config.vocab_size
    generator = torch.Generator().manual_seed(2)
    tokens = torch.randint(vocab, (2, 96), generator=generator).cuda()
    with torch.no_grad():
        predicted = model(input_ids=tokens, use_cache=False).logits.argmax(-1)
    # Every other label is the token its predecessor's logits name, so the accuracy counts hits.
    labels = tokens.clone()
    labels[:, 1::2] = predicted[:, :-1:2]
    labels[:, :30] = LABEL_IGNORE_INDEX
    run = {}
    for fused in ("1", "0"):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        with (
            mock.patch.dict(os.environ, {"HALO_MUSE_GLIMMER_FUSED_HEAD": fused}),
            mock.patch.object(
                family, "softcapped_head_cross_entropy_sum", wraps=softcapped_head_cross_entropy_sum
            ) as head,
        ):
            out = model(input_ids=tokens, labels=labels, use_cache=False)
        out.loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        run[fused] = (out, grads, head.call_count)
    (fused, fused_grads, fused_calls), (eager, eager_grads, eager_calls) = run["1"], run["0"]
    assert (fused_calls, eager_calls) == (1, 0), (fused_calls, eager_calls)
    assert fused.logits is None and eager.logits is not None
    assert torch.equal(fused.loss, eager.loss), (fused.loss.item(), eager.loss.item())
    assert fused_grads.keys() == eager_grads.keys() and "lm_head.weight" not in fused_grads
    differ = [name for name, grad in fused_grads.items() if not torch.equal(grad, eager_grads[name])]
    assert not differ, f"gradients differ from the eager head's: {differ}"
    targets = labels[:, 1:]
    scored = targets != LABEL_IGNORE_INDEX
    hits = ((eager.logits[:, :-1].argmax(-1) == targets) & scored).sum()
    assert hits.item() > 0
    torch.testing.assert_close(fused.token_accuracy, hits / scored.sum(), rtol=0, atol=0)


def test_an_fp16_head_stays_eager(model) -> None:
    """The composite's fp16 head keeps the eager head, whose gradient a GradScaler's scale holds in fp16's range, where
    the fused head would make it in its forward at the loss's 1/divisor scale; a bf16 or fp32 head takes the fused
    head."""
    labels = torch.zeros(1, 8, dtype=torch.long, device="cuda")
    taken = {}
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        copied = copy.deepcopy(model).to(dtype)
        copied.lm_head.weight.requires_grad_(False)
        taken[dtype] = family._takes_fused_head(copied, labels, 0)
    assert taken == {torch.float16: False, torch.bfloat16: True, torch.float32: True}, taken


def test_glimmer_fused_head_projects_its_scored_rows(model) -> None:
    """Under a row quantum and chunks below the call's rows, the composite's head projects the scored rows padded to
    the quantum, a chunk at a time: the eager head's loss bit for bit and every parameter's gradient within 1% of it,
    where a row given another row's gradient would land far off."""
    model = copy.deepcopy(model)
    model.lm_head.weight.requires_grad_(False)
    vocab = model.config.text_config.vocab_size
    tokens = torch.randint(vocab, (2, 96), generator=torch.Generator().manual_seed(4)).cuda()
    labels = tokens.clone()
    # 66 scored targets a row, 132 in all: 160 rows at a quantum of 32, in chunks of 64, 64 and 32.
    labels[:, :30] = LABEL_IGNORE_INDEX
    run = {}
    for fused in ("1", "0"):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        with (
            mock.patch.dict(os.environ, {"HALO_MUSE_GLIMMER_FUSED_HEAD": fused}),
            mock.patch.object(cross_entropy, "_HEAD_ROW_QUANTUM", 32),
            mock.patch.object(cross_entropy, "_HEAD_CHUNK_ROWS", 64),
            mock.patch.object(cross_entropy, "_HEAD_MIN_CHUNK_ROWS", 48),
            mock.patch.object(cross_entropy, "launch", wraps=cross_entropy.launch) as launches,
        ):
            out = model(input_ids=tokens, labels=labels, use_cache=False)
        out.loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        run[fused] = (out.loss.detach(), grads, _fwd_launch_rows(launches))
    (fused_loss, fused_grads, fused_rows), (eager_loss, eager_grads, _) = run["1"], run["0"]
    assert fused_rows == [64, 64, 32], fused_rows
    assert torch.equal(fused_loss, eager_loss), (fused_loss.item(), eager_loss.item())
    assert fused_grads.keys() == eager_grads.keys()
    off = {
        name: ((grad.float() - eager_grads[name].float()).norm() / eager_grads[name].float().norm()).item()
        for name, grad in fused_grads.items()
    }
    assert max(off.values()) < 0.01, sorted(off.items(), key=lambda item: -item[1])[:3]


@gpu_test_main(exact_world_size=1, prefix="cross_entropy", partial_state=False)
def run(ctx) -> dict:
    family.apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        record_check(
            checks, f"matches_eager_{str(dtype).removeprefix('torch.')}", lambda d=dtype: test_matches_eager(d)
        )
    record_check(checks, "off_vocabulary_target_is_nan", test_an_off_vocabulary_target_makes_its_row_nan)
    record_check(checks, "one_compile_for_shifted_labels", test_one_compile_serves_the_shifted_labels)
    record_check(checks, "holds_no_fp32_plane", test_holds_no_fp32_plane)
    for dtype, autocast in (
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float16, False),
        (torch.float32, False),
    ):
        name = f"softcapped_head_is_eager_{str(dtype).removeprefix('torch.')}{'_autocast' if autocast else ''}"
        record_check(checks, name, lambda d=dtype, a=autocast: test_softcapped_head_is_the_eager_head(d, a))
    record_check(checks, "softcapped_head_holds_one_chunks_plane", test_softcapped_head_holds_one_chunks_plane)
    record_check(checks, "head_warm_up_takes_trainable_weight", test_head_warm_up_takes_a_weight_that_requires_grad)
    record_check(checks, "head_chunks_take_warmed_row_counts", test_head_chunks_take_the_warmed_row_counts)
    record_check(checks, "softcapped_head_chunks_are_eager", test_softcapped_head_chunks_are_the_eager_head)
    record_check(checks, "head_products_take_the_table", test_head_products_take_the_table_at_the_release_shapes)
    record_check(
        checks, "softcapped_head_scales_its_gradient", test_softcapped_head_scales_its_gradient_in_the_backward
    )
    record_check(checks, "softcapped_head_projects_its_rows", test_softcapped_head_projects_only_its_rows)
    record_check(checks, "shifted_head_rows_are_eager", test_shifted_head_rows_are_the_eager_ones)
    record_check(checks, "zero_divisor_gives_zero_gradient", test_a_zero_divisor_gives_the_eager_heads_zero_gradient)
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).to("cuda", torch.bfloat16).train()
    record_check(checks, "glimmer_loss_is_transformers", lambda: test_glimmer_loss_is_transformers(model))
    record_check(checks, "glimmer_fused_head_is_eager", lambda: test_glimmer_fused_head_is_the_eager_head(model))
    record_check(checks, "glimmer_fp16_head_stays_eager", lambda: test_an_fp16_head_stays_eager(model))
    record_check(
        checks,
        "glimmer_fused_head_projects_scored_rows",
        lambda: test_glimmer_fused_head_projects_its_scored_rows(model),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
