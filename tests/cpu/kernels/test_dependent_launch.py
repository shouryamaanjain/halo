"""Programmatic dependent launch of Halo's Triton kernels (``halo/kernels/triton_launch.py``): every kernel of Muse
Glimmer's step that launches early waits for the grid before it first, a kernel that reads before it waits is refused,
and only a marked kernel launches with ``launch_pdl``, unless ``HALO_DEPENDENT_LAUNCH=0``."""

import types

import pytest
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

from halo.kernels import cross_entropy, gated_attention, lora_linear, sandwich_norm, triton_launch, weight_codec

# The kernels of the step that launch early, by module.
_MARKED = {
    lora_linear: (
        "_masked_low_rank_kernel",
        "_sum_splits_kernel",
        "_dropout_down_kernel",
        "_dropout_down_gluon_kernel",
        "_dropout_grad_kernel",
        "_glu_dropout_grad_kernel",
        "_dropout_grad_gluon_kernel",
        "_glu_dropout_grad_gluon_kernel",
        "_fold_b_copy_kernel",
    ),
    sandwich_norm: ("_sandwich_fwd_kernel", "_sandwich_bwd_kernel"),
    gated_attention: (
        "_qk_norm_rope_fwd_kernel",
        "_qk_norm_rope_bwd_kernel",
        "_sigmoid_gate_fwd_kernel",
        "_sigmoid_gate_bwd_kernel",
        "_rotary_tables_kernel",
    ),
    weight_codec: ("_decode_kernel", "_patch_kernel"),
    cross_entropy: ("_cross_entropy_fwd_kernel", "_cross_entropy_bwd_kernel"),
}


@triton.jit
def _waits_first(x_ptr):
    """A docstring the check reads past."""
    gdc_wait()
    tl.store(x_ptr, tl.load(x_ptr) + 1)


@triton.jit
def _reads_first(x_ptr):
    tl.store(x_ptr, tl.load(x_ptr) + 1)
    gdc_wait()


@triton.jit
def _never_waits(x_ptr):
    tl.store(x_ptr, tl.load(x_ptr) + 1)


def test_the_steps_kernels_are_marked():
    for module, names in _MARKED.items():
        for name in names:
            assert getattr(module, name) in triton_launch._waiting_kernels, f"{module.__name__}.{name}"


@pytest.mark.parametrize("kernel", [_reads_first, _never_waits])
def test_a_kernel_that_reads_before_waiting_is_refused(kernel, monkeypatch):
    monkeypatch.setattr(triton_launch, "_waiting_kernels", set())
    with pytest.raises(ValueError, match="gdc_wait"):
        triton_launch.waits_on_grid(kernel)
    assert not triton_launch._waiting_kernels


def _recorded_launches(monkeypatch, kernel) -> list[dict]:
    """The keyword arguments ``launch`` hands Triton's ``run`` for ``kernel``, with no device: the binder returns the
    call's own keywords as its options, and ``run`` records them."""
    calls: list[dict] = []
    monkeypatch.setattr(triton_launch, "_compiled", {})
    monkeypatch.setattr(
        triton_launch,
        "driver",
        types.SimpleNamespace(active=types.SimpleNamespace(get_current_device=lambda: 0)),
    )
    monkeypatch.setattr(kernel, "device_caches", {0: (None, None, None, None, lambda *a, **kw: ({}, (), dict(kw)))})
    monkeypatch.setattr(kernel, "run", lambda *a, **kw: calls.append(kw))
    return calls


@pytest.mark.parametrize(
    "flag, marked, launched_early", [(None, True, True), ("0", True, False), (None, False, False)]
)
def test_only_a_marked_kernel_launches_early(flag, marked, launched_early, monkeypatch):
    monkeypatch.setattr(triton_launch, "_waiting_kernels", set())
    if marked:
        triton_launch.waits_on_grid(_waits_first)
    if flag is None:
        monkeypatch.delenv("HALO_DEPENDENT_LAUNCH", raising=False)
    else:
        monkeypatch.setenv("HALO_DEPENDENT_LAUNCH", flag)
    calls = _recorded_launches(monkeypatch, _waits_first)
    triton_launch.launch(_waits_first, (1,), 0)
    assert len(calls) == 1
    assert calls[0].get("launch_pdl", False) is launched_early


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
