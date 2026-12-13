#!/usr/bin/env python
"""The direct call of FA3's varlen kernels against FA3's own entry point: installed where transformers and
flash_attn_interface keep the entry, bit-identical outputs and gradients over packed documents, windows and both head
layouts, a softcapped call left to FA3's entry, and the knob that keeps every call there. Hopper only."""

import contextlib
import os
import sys
from unittest import mock

import torch
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations.flash_attention import flash_attention_forward

from halo.hardware import is_hopper_gpu
from halo.models.attention import fa3_varlen
from halo.models.attention.fa3_varlen import install_flash_attention_3_direct_varlen
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

KNOB = "HALO_FA3_DIRECT_VARLEN"
# (query heads, key-value heads, head_dim, document lengths, window): Glimmer's grouped heads over three documents and
# under a window shorter than its one document, and equal heads at another width over lengths off the tile.
CASES = (
    (32, 2, 128, (300, 400, 324), None),
    (32, 2, 128, (1024,), 512),
    (8, 8, 64, (500, 277), None),
)


class _Attention(torch.nn.Module):
    is_causal = True
    layer_idx = 0

    class config:
        _attn_implementation = "flash_attention_3"


@contextlib.contextmanager
def _counting_direct_calls():
    apply = fa3_varlen._VarlenFlashAttention3.apply
    with mock.patch.object(fa3_varlen._VarlenFlashAttention3, "apply", wraps=apply) as calls:
        yield calls


def _inputs(case):
    """``[tokens, heads, head_dim]`` q, k, v and output gradient, the documents' offsets and the longest's length."""
    heads, kv_heads, head_dim, lengths, _ = case
    generator = torch.Generator(device="cuda").manual_seed(sum(lengths) + heads)
    q, k, v, grad = (
        torch.randn(sum(lengths), h, head_dim, generator=generator, device="cuda").to(torch.bfloat16)
        for h in (heads, kv_heads, kv_heads, heads)
    )
    cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    return q, k, v, grad, cu_seqlens, max(lengths)


def _vjp(entry, case, **overrides):
    """Output and q/k/v gradients of one deterministic varlen call of ``entry`` on ``case``'s inputs."""
    q, k, v, grad, cu_seqlens, longest = _inputs(case)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    window = case[-1]
    arguments = {
        "softmax_scale": 0.3,
        "causal": True,
        "window_size": (window - 1, window - 1) if window else (-1, -1),
        "deterministic": True,
    }
    out = entry(q, k, v, cu_seqlens, cu_seqlens, longest, longest, **(arguments | overrides))
    out.backward(grad)
    return out.detach(), q.grad, k.grad, v.grad


def _assert_identical(got, expected, label: str) -> None:
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, expected, strict=True):
        assert torch.equal(a, b), f"{label}: {name} differs by up to {(a.float() - b.float()).abs().max().item():.3e}"


def test_the_knob_keeps_fa3s_entry(entry):
    with mock.patch.dict(os.environ, {KNOB: "0"}):
        assert not install_flash_attention_3_direct_varlen()
    assert flash_utils._flash_varlen_fn is entry, "the knob off still replaced transformers' entry"


def test_install_replaces_both_references(fa3, entry):
    assert install_flash_attention_3_direct_varlen()
    direct = flash_utils._flash_varlen_fn
    assert direct is not entry and fa3.flash_attn_varlen_func is direct
    assert install_flash_attention_3_direct_varlen() and flash_utils._flash_varlen_fn is direct, "installed twice"


def test_direct_call_matches_fa3s_entry_bitwise(entry):
    for case in CASES:
        with _counting_direct_calls() as calls:
            got = _vjp(flash_utils._flash_varlen_fn, case)
        assert calls.call_count == 1, f"{case}: the call fell back to FA3's entry"
        _assert_identical(got, _vjp(entry, case), f"{case}")


def test_a_wrong_argument_fails_the_comparison(entry):
    """Negative control: the bitwise check catches a call that differs from FA3's entry in one argument."""
    got, expected = _vjp(flash_utils._flash_varlen_fn, CASES[0], softmax_scale=0.31), _vjp(entry, CASES[0])
    assert not torch.equal(got[0], expected[0])


def test_transformers_reaches_the_direct_call():
    q, k, v, _, cu_seqlens, longest = _inputs(CASES[1])
    with _counting_direct_calls() as calls:
        flash_attention_forward(
            _Attention(),
            *(t.unsqueeze(0).transpose(1, 2) for t in (q, k, v)),
            None,
            scaling=0.3,
            sliding_window=CASES[1][-1],
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=longest,
            max_length_k=longest,
        )
    assert calls.call_count == 1


def test_a_softcapped_call_runs_fa3s_entry(entry):
    with _counting_direct_calls() as calls:
        got = _vjp(flash_utils._flash_varlen_fn, CASES[0], softcap=5.0)
    assert calls.call_count == 0
    _assert_identical(got, _vjp(entry, CASES[0], softcap=5.0), "softcap")
    assert not torch.equal(got[0], _vjp(entry, CASES[0])[0]), "the softcap did not reach the kernel"


def test_given_outputs_stand_in_for_the_forward():
    """The installed direct call handed the output and log-sum-exp a call on the same inputs kept runs no FA3
    forward, returns that output, and gives that call's gradients bit for bit, leaving the handed tensors without
    autograd history. An output of another shape, a log-sum-exp laid out tokens first, a pair left untaken and a nested
    hand-over or keep raise."""
    direct = flash_utils._flash_varlen_fn
    with fa3_varlen.keeping_attention_outputs() as kept:
        expected = _vjp(direct, CASES[0])
    assert len(kept) == 1 and torch.equal(kept[0][0], expected[0]), len(kept)
    with (
        mock.patch.object(torch.ops.flash_attn_3, "fwd", wraps=torch.ops.flash_attn_3.fwd) as forwards,
        fa3_varlen.given_attention_outputs(kept),
    ):
        got = _vjp(direct, CASES[0])
    assert forwards.call_count == 0, f"{forwards.call_count} FA3 forwards ran given the outputs"
    assert got[0].data_ptr() == kept[0][0].data_ptr(), "the call returned another output than the one given"
    assert kept[0][0].grad_fn is None and not kept[0][0].requires_grad, "the call gave the handed output a history"
    _assert_identical(got, expected, "given outputs")
    out, lse = kept[0]
    refusals = (
        (ValueError, lambda: _vjp(direct, CASES[0]), [(out[1:], lse)]),
        (ValueError, lambda: _vjp(direct, CASES[0]), [(out, lse.t().contiguous().t())]),
        (RuntimeError, lambda: None, kept),
    )
    for error, call, given in refusals:
        try:
            with fa3_varlen.given_attention_outputs(given):
                call()
        except error:
            continue
        raise AssertionError(f"given_attention_outputs raised no {error.__name__}")
    for nested in (fa3_varlen.keeping_attention_outputs, lambda: fa3_varlen.given_attention_outputs([])):
        with nested():
            try:
                with nested():
                    pass
            except RuntimeError:
                continue
        raise AssertionError("a keep or hand-over nested inside another")


@gpu_test_main(exact_world_size=1, prefix="fa3_direct_varlen", partial_state=False)
def run(ctx) -> dict:
    if not is_hopper_gpu():
        log("SKIP: FA3 runs on Hopper only")
        sys.exit(0)
    try:
        import flash_attn_interface as fa3  # noqa: PLC0415 — optional, Hopper-only dependency
    except ImportError:
        log("SKIP: no FA3 build imports")
        sys.exit(0)
    entry = fa3.flash_attn_varlen_func
    # As a run's first attention call caches the entry, which the load's install then replaces.
    flash_utils.lazy_import_flash_attention("flash_attention_3")
    assert flash_utils._flash_varlen_fn is entry
    checks: dict[str, bool] = {}
    record_check(checks, "knob_off", lambda: test_the_knob_keeps_fa3s_entry(entry))
    record_check(checks, "install", lambda: test_install_replaces_both_references(fa3, entry))
    record_check(checks, "bitwise", lambda: test_direct_call_matches_fa3s_entry_bitwise(entry))
    record_check(checks, "negative_control", lambda: test_a_wrong_argument_fails_the_comparison(entry))
    record_check(checks, "transformers", test_transformers_reaches_the_direct_call)
    record_check(checks, "softcap", lambda: test_a_softcapped_call_runs_fa3s_entry(entry))
    record_check(checks, "given_outputs", test_given_outputs_stand_in_for_the_forward)
    return {"checks": checks}


if __name__ == "__main__":
    run()
