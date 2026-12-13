"""The EP clip and the one-device clip hand their coefficient to the optimizer only when the optimizer steps exactly
the clipped parameters that hold gradients; anything else keeps the in-place gradient scaling. On one device the step
then matches torch's clip followed by the step bit for bit."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from accelerate.utils import DistributedType

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


def _params(n: int) -> list[nn.Parameter]:
    params = [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)) for _ in range(n)]
    for p in params:
        p.grad = torch.ones_like(p)
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _target(trainer, params):
    return GradientClippingMixin._grad_scale_deferring_optimizer(trainer, params)


def test_adamw_bf16_owning_every_param_takes_the_scale():
    params = _params(3)
    optimizer = AdamWBF16(_named(params))
    assert _target(SimpleNamespace(optimizer=optimizer), params) is optimizer
    assert _target(SimpleNamespace(optimizer=SimpleNamespace(optimizer=optimizer)), params) is optimizer


def test_a_clipped_param_outside_the_optimizer_keeps_in_place_scaling():
    params = _params(3)
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params[:2]))), params) is None


def test_an_optimizer_stepping_unclipped_grads_keeps_in_place_scaling():
    # The step would scale params[2] although the clip did not select it.
    params = _params(3)
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params))), params[:2]) is None


def test_unclipped_optimizer_params_without_grads_do_not_block_deferral():
    params = _params(3)
    params[2].grad = None
    optimizer = AdamWBF16(_named(params))
    assert _target(SimpleNamespace(optimizer=optimizer), params[:2]) is optimizer


def test_an_optimizer_without_deferral_keeps_in_place_scaling():
    params = _params(2)
    assert _target(SimpleNamespace(optimizer=torch.optim.AdamW(params)), params) is None
    assert _target(SimpleNamespace(optimizer=None), params) is None


def test_a_group_added_after_the_first_clip_is_weighed_too():
    """The fused step would scale a gradient the clip never measured."""
    params = _params(2)
    optimizer = AdamWBF16(_named(params[:1]))
    trainer = SimpleNamespace(optimizer=optimizer)
    assert _target(trainer, params[:1]) is optimizer
    optimizer.add_param_group({"params": _named(params)[1:]})
    assert _target(trainer, params[:1]) is None
    assert _target(trainer, params) is optimizer


def test_params_without_grads_do_not_block_deferral():
    params = _params(3)
    params[2].grad = None
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params[:2]))), params) is not None


class _Accelerator:
    """accelerate's ``Accelerator`` as transformers' clip reaches it on one device."""

    def __init__(self, distributed_type=DistributedType.NO, scaler=None):
        self.distributed_type = distributed_type
        self.scaler = scaler

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)


class _Upstream:
    """transformers' ``Trainer._clip_grad_norm`` without mixed meshes."""

    def _clip_grad_norm(self, model):
        return self.accelerator.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)


class _Trainer(GradientClippingMixin, _Upstream):
    def __init__(self, optimizer, accelerator=None, max_grad_norm=1.0):
        self.optimizer = optimizer
        self.accelerator = accelerator if accelerator is not None else _Accelerator()
        self.args = SimpleNamespace(max_grad_norm=max_grad_norm)


def _model(seed: int = 0, mixed: bool = False) -> nn.Module:
    """bf16 weights with gradients whose norm is far over 1, so the clip scales them, and a frozen weight. ``mixed``
    adds an fp32 weight, whose gradient makes the norm and the clip's coefficient fp32, and gives the gradients a norm
    of about 3, small enough that the clip's 1e-6 moves an fp32 norm by a few ulps."""
    generator = torch.Generator().manual_seed(seed)
    model = nn.Module()
    shapes = (("a", (8, 64)), ("b", (64,)), ("c", (3, 5, 7)), *((("d", (16, 3)),) if mixed else ()))
    for name, shape in shapes:
        dtype = torch.float32 if name == "d" else torch.bfloat16
        param = nn.Parameter(torch.randn(shape, generator=generator).to(dtype))
        param.grad = ((0.1 if mixed else 4) * torch.randn(shape, generator=generator)).to(dtype)
        model.register_parameter(name, param)
    model.register_parameter("frozen", nn.Parameter(torch.ones(4, dtype=torch.bfloat16), requires_grad=False))
    return model


def _trained(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, p) for name, p in model.named_parameters() if p.requires_grad]


@pytest.mark.parametrize("max_norm", [1.0, 1e4], ids=["clipped", "under the threshold"])
@pytest.mark.parametrize("mixed", [False, True], ids=["bf16", "bf16 and fp32"])
@pytest.mark.parametrize("seed", range(4))
def test_the_one_device_clip_steps_as_torchs_clip_then_the_step_bit_for_bit(seed, mixed, max_norm):
    """Under the threshold the coefficient clamps to 1, which torch's clip multiplies by as well."""
    reference, model = _model(seed, mixed), _model(seed, mixed)
    grads = [p.grad.clone() for _, p in _trained(model)]
    reference_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm)
    reference_optimizer = AdamWBF16(_trained(reference))
    reference_optimizer.step()
    optimizer = AdamWBF16(_trained(model))
    norm = _Trainer(optimizer, max_grad_norm=max_norm)._clip_grad_norm(model)
    # The pass over the gradients is left to the step.
    assert all(torch.equal(p.grad, grad) for (_, p), grad in zip(_trained(model), grads, strict=True))
    assert optimizer._grad_scale is not None
    assert float(optimizer._grad_scale) < 1 if max_norm == 1.0 else float(optimizer._grad_scale) == 1
    optimizer.step()
    assert norm.dtype == reference_norm.dtype and torch.equal(norm, reference_norm)
    # A first step's update is about lr * sign(grad) whatever the scale, so the moments are what tell.
    for (_, expected), (_, p) in zip(_trained(reference), _trained(model), strict=True):
        assert torch.equal(p, expected)
        for moment in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[p][moment], reference_optimizer.state[expected][moment])


@pytest.mark.parametrize(
    "accelerator",
    [_Accelerator(DistributedType.MULTI_GPU), _Accelerator(scaler=object())],
    ids=["several processes", "a loss scaler"],
)
def test_the_one_device_clip_leaves_other_setups_to_transformers(accelerator):
    reference, model = _model(), _model()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    optimizer = AdamWBF16(_trained(model))
    _Trainer(optimizer, accelerator)._clip_grad_norm(model)
    assert optimizer._grad_scale is None
    assert all(
        torch.equal(p.grad, q.grad) for (_, p), (_, q) in zip(_trained(model), _trained(reference), strict=True)
    )


def test_the_one_device_clip_scales_in_place_for_an_optimizer_without_deferral():
    reference, model = _model(), _model()
    reference_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    norm = _Trainer(torch.optim.AdamW([p for _, p in _trained(model)]))._clip_grad_norm(model)
    assert torch.equal(norm, reference_norm)
    assert all(
        torch.equal(p.grad, q.grad) for (_, p), (_, q) in zip(_trained(model), _trained(reference), strict=True)
    )


def test_a_parallel_modes_clip_runs_in_place_of_the_one_device_clip():
    calls = []
    accelerator = _Accelerator()
    accelerator.clip_grad_norm_ = lambda parameters, max_norm, norm_type=2: calls.append(max_norm) or torch.ones(())
    optimizer = AdamWBF16(_trained(_model()))
    _Trainer(optimizer, accelerator)._clip_grad_norm(_model())
    assert calls == [1.0] and optimizer._grad_scale is None


def test_an_infinite_threshold_takes_transformers_clip():
    """A config's infinite ``max_grad_norm`` reaches the clip, which clips nothing there and leaves it to
    transformers'."""
    model = _model()
    optimizer = AdamWBF16(_trained(model))
    _Trainer(optimizer, max_grad_norm=float("inf"))._clip_grad_norm(model)
    assert optimizer._grad_scale is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
