#!/usr/bin/env python
"""The cross-entropy kernel against ``F.cross_entropy`` on the fp32 upcast at the release's vocabulary: the sum and
the gradient in bf16, fp16 and fp32, with ignored rows; NaN on a target off the vocabulary; one compile for the shifted
labels' view; its memory against the eager form's; and Muse Glimmer's composite routing its loss through it as
transformers' ``ForCausalLMLoss`` computes it, a missing label shift caught. The fused softcapped head against the eager
head ahead of the kernel, bit for bit, with its argmax hits, its one plane and its single backward, alone and as the
composite's head."""

import copy
import os
from unittest import mock

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels import cross_entropy
from halo.kernels.cross_entropy import (
    fused_cross_entropy_sum,
    softcapped_head_cross_entropy_sum,
    warm_fused_cross_entropy_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.families import muse_glimmer as family
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

VOCAB = 202048
ROWS = 257
# The release's head: its output multiplier and final softcap, and a hidden width the head tests project from.
LOGIT_SCALE, SOFTCAP = 0.19611613513818404, 20.0
HEAD_WIDTH = 512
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
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return softcapped_head_cross_entropy_sum(hidden, weight, targets, LABEL_IGNORE_INDEX, LOGIT_SCALE, SOFTCAP)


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
        hidden.requires_grad_(), weight, shifted, LABEL_IGNORE_INDEX, LOGIT_SCALE, SOFTCAP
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
    got_total, got_grad, hits = run(_fused_head)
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


def test_softcapped_head_holds_one_plane() -> None:
    """Forward and backward add the projection's output plane and little else, where the eager head holds three: the
    tanh's output, the capped logits and, in the backward, their gradient."""
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=2048)
    plane = targets.numel() * VOCAB * torch.bfloat16.itemsize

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
    assert fused <= 1.05 * plane, f"the fused head peaked {fused / plane:.2f} planes over its input"


def test_softcapped_head_refuses_a_second_backward() -> None:
    """The first backward writes over the plane the second would read, so the second raises."""
    hidden, weight, targets = _head_inputs(torch.bfloat16, rows=64)
    total, _ = _fused_head(hidden.requires_grad_(), weight, targets)
    total.backward(retain_graph=True)
    try:
        total.backward()
    except RuntimeError as error:
        assert "second backward" in str(error), error
    else:
        raise AssertionError("a second backward through the fused head ran")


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
    record_check(checks, "softcapped_head_holds_one_plane", test_softcapped_head_holds_one_plane)
    record_check(checks, "softcapped_head_refuses_second_backward", test_softcapped_head_refuses_a_second_backward)
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).to("cuda", torch.bfloat16).train()
    record_check(checks, "glimmer_loss_is_transformers", lambda: test_glimmer_loss_is_transformers(model))
    record_check(checks, "glimmer_fused_head_is_eager", lambda: test_glimmer_fused_head_is_the_eager_head(model))
    return {"checks": checks}


if __name__ == "__main__":
    run()
