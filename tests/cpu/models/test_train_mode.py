"""``patch_pretrained_model_train``: ``train()`` and ``eval()`` leave a PEFT-wrapped model's modules in the modes
transformers' ``PreTrainedModel.train`` would, return the model, set no flag on a tree already in the mode, and still
run a module's own ``train``, from its class or bound on it, on every call. The step-end check reads the tree, changes
nothing, lets the next call return without reading it, and is dropped by any train call or module registration in
between and by the call it serves; the callback stands down where the device has finished or
``HALO_WARM_TRAIN_CHECK=0``."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn.modules.module import register_module_module_registration_hook
from transformers import PreTrainedModel

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.train_check_warmup import TrainCheckWarmupCallback
from halo.model_loading.model_preparation import apply_run_model_policies
from halo.models import train_mode
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.train_mode import UPSTREAM_MODULE_TRAIN, UPSTREAM_PRETRAINED_TRAIN, check_train_mode, train
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

_STEPS = (
    lambda m: m.train(),
    lambda m: m.eval(),
    lambda m: m.train(),
    lambda m: m.base_model.model.model.layers[0].self_attn.eval(),
    lambda m: m.train(),
    lambda m: m.base_model.model.eval(),
    lambda m: m.base_model.model.model.layers[1].train(),
    lambda m: m.train(False),
    lambda m: m.train(True),
)


class _CountingTrain(nn.Linear):
    """A class whose ``train`` does work of its own on every call."""

    def __init__(self):
        super().__init__(4, 4)
        self.train_calls = 0

    def train(self, mode: bool = True):
        self.train_calls += 1
        return super().train(mode)


class _FlagOnTheClass(nn.Linear):
    """A module that keeps its flag behind a class property, outside its own ``__dict__``."""

    @property
    def training(self) -> bool:
        return self._flag

    @training.setter
    def training(self, value: bool) -> None:
        self._flag = value


def _bound_counting_train() -> nn.Module:
    """A plain module with a counting ``train`` bound on the instance."""
    probe = nn.Linear(4, 4)
    probe.train_calls = 0

    def counting(mode: bool = True):
        probe.train_calls += 1
        return nn.Module.train(probe, mode)

    probe.train = counting
    return probe


def _model() -> nn.Module:
    """A tiny Qwen3 under LoRA with dropout."""
    torch.manual_seed(0)
    return get_peft_model(
        tiny_family_model(TINY_DENSE_FAMILY), LoraConfig(target_modules=["q_proj", "v_proj"], r=4, lora_dropout=0.1)
    )


def _modes(model: nn.Module) -> list[bool]:
    return [module.training for module in model.modules()]


@pytest.fixture
def patched(monkeypatch):
    """``PreTrainedModel.train`` and ``nn.Module.train`` are Halo's for the test, a module registration drops the
    step-end check, and all is as before after it."""
    monkeypatch.setattr(PreTrainedModel, "train", train)
    monkeypatch.setattr(nn.Module, "train", train_mode._module_train)
    monkeypatch.setattr(train_mode, "_checked", None)
    handle = register_module_module_registration_hook(train_mode._drop_check)
    yield
    handle.remove()


@pytest.fixture
def reads(monkeypatch) -> list[tuple[nn.Module, bool]]:
    """Every ``(root, mode)`` whose tree a train call or a step-end check reads while the test runs."""
    calls: list[tuple[nn.Module, bool]] = []
    is_in_mode = train_mode._is_in_mode
    monkeypatch.setattr(
        train_mode, "_is_in_mode", lambda root, mode: calls.append((root, mode)) or is_in_mode(root, mode)
    )
    return calls


@pytest.fixture
def flag_writes(monkeypatch) -> list[nn.Module]:
    """Every module whose ``training`` flag is assigned while the test runs."""
    writes: list[nn.Module] = []
    setattr_ = nn.Module.__setattr__

    def counting(module, name, value):
        if name == "training":
            writes.append(module)
        setattr_(module, name, value)

    monkeypatch.setattr(nn.Module, "__setattr__", counting)
    return writes


def test_modes_follow_transformers_train(monkeypatch):
    monkeypatch.setattr(PreTrainedModel, "train", UPSTREAM_PRETRAINED_TRAIN)
    stock = _model()
    expected = []
    for step in _STEPS:
        step(stock)
        expected.append(_modes(stock))
    monkeypatch.setattr(PreTrainedModel, "train", train)
    fast = _model()
    for step, modes in zip(_STEPS, expected, strict=True):
        step(fast)
        assert _modes(fast) == modes
    assert all(_modes(fast))


@pytest.mark.parametrize("mode", [True, False], ids=["train", "eval"])
def test_a_tree_already_in_the_mode_sets_no_flag(monkeypatch, flag_writes, mode):
    model = _model()
    inner = model.base_model.model
    model.train(mode)
    for train_method, written in ((UPSTREAM_PRETRAINED_TRAIN, list(inner.modules())), (train, [])):
        monkeypatch.setattr(PreTrainedModel, "train", train_method)
        flag_writes.clear()
        assert (inner.train() if mode else inner.eval()) is inner
        assert flag_writes == written
    assert model.train(mode) is model
    # The PEFT wrappers above the transformers model take nn.Module's train.
    assert flag_writes == [model, model.base_model]


def test_a_module_off_the_mode_is_reset(patched):
    model = _model()
    model.train()
    model.base_model.model.model.layers[1].self_attn.eval()
    assert model.train() is model
    assert all(_modes(model))


def test_a_flag_off_the_module_dict_is_reset(patched):
    model = _model()
    probe = _FlagOnTheClass(4, 4)
    model.base_model.model.model.layers[0].add_module("probe", probe)
    model.train()
    probe._flag = False
    assert model.train() is model
    assert all(_modes(model))


@pytest.mark.parametrize("build_probe", [_CountingTrain, _bound_counting_train], ids=["class", "instance"])
def test_a_train_of_its_own_runs_on_every_call(patched, build_probe):
    model = _model()
    probe = build_probe()
    model.base_model.model.model.layers[0].add_module("probe", probe)
    model.train()
    model.train()
    assert probe.train_calls == 2


def test_a_shallow_copy_switches_its_own_root(patched):
    model = _model()
    model.train()
    inner = model.base_model.model
    # A copy over the same __dict__ entries, as accelerate's regional compilation builds one.
    twin = copy.copy(inner)
    twin.eval()
    assert not twin.training
    assert inner.training


def test_every_load_takes_the_patch(monkeypatch):
    monkeypatch.setattr(PreTrainedModel, "train", UPSTREAM_PRETRAINED_TRAIN)
    monkeypatch.setattr(nn.Module, "train", UPSTREAM_MODULE_TRAIN)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILY)
    apply_run_model_policies(model, model.config, sinks_policy=SinksPolicy.NEUTRALIZED, attn_implementation="eager")
    assert type(model).train is train
    assert nn.Module.train is train_mode._module_train
    assert train_mode._drop_check in torch.nn.modules.module._global_module_registration_hooks.values()


@pytest.mark.parametrize("mode", [True, False], ids=["train", "eval"])
def test_the_step_end_check_reads_the_tree_and_changes_nothing(patched, flag_writes, reads, mode):
    model = _model()
    model.train(mode)
    model.base_model.model.model.layers[0].mlp.train(not mode)
    modes = _modes(model)
    flag_writes.clear()
    reads.clear()
    assert check_train_mode(model) is None
    assert reads == [(model, mode)]
    assert flag_writes == []
    assert _modes(model) == modes
    assert train_mode._checked is None


@pytest.mark.parametrize("mode", [True, False], ids=["train", "eval"])
def test_a_checked_tree_skips_the_next_calls_reads_once(patched, flag_writes, reads, mode):
    model = _model()
    model.train(mode)
    check_train_mode(model)
    reads.clear()
    flag_writes.clear()
    assert model.train(mode) is model
    assert reads == [] and flag_writes == []
    assert train_mode._checked is None
    # The next call, with no check before it, reads the tree under the PEFT wrappers again.
    assert model.train(mode) is model
    assert reads == [(model.base_model.model, mode)]
    assert all(m is mode for m in _modes(model))


def test_a_train_call_after_the_check_drops_it(patched, reads):
    model = _model()
    model.train()
    # A call that changes nothing drops the check too, so the model's call reads the tree.
    check_train_mode(model)
    model.base_model.model.model.layers[1].train()
    reads.clear()
    assert model.train() is model
    assert reads == [(model.base_model.model, True)]
    # One that leaves a module off the mode sends the model's call to put it back.
    check_train_mode(model)
    model.base_model.model.model.layers[0].self_attn.eval()
    assert model.train() is model
    assert all(_modes(model))


@pytest.mark.parametrize("register", ["add_module", "setattr"])
def test_a_module_registered_after_the_check_drops_it(patched, register):
    """A module put in the tree off the mode after the check, with no train call of its own, is reset by the model's
    call."""
    model = _model()
    probe = nn.Linear(4, 4).eval()
    model.train()
    check_train_mode(model)
    layer = model.base_model.model.model.layers[0]
    if register == "add_module":
        layer.add_module("probe", probe)
    else:
        layer.probe = probe
    assert model.train() is model
    assert probe.training and all(_modes(model))


def test_modes_follow_transformers_train_through_step_end_checks(monkeypatch, patched):
    """The sequence of calls above, a step-end check before each, leaves each module in transformers' mode."""
    monkeypatch.setattr(PreTrainedModel, "train", UPSTREAM_PRETRAINED_TRAIN)
    monkeypatch.setattr(nn.Module, "train", UPSTREAM_MODULE_TRAIN)
    stock = _model()
    expected = []
    for step in _STEPS:
        step(stock)
        expected.append(_modes(stock))
    monkeypatch.setattr(PreTrainedModel, "train", train)
    monkeypatch.setattr(nn.Module, "train", train_mode._module_train)
    fast = _model()
    for step, modes in zip(_STEPS, expected, strict=True):
        check_train_mode(fast)
        step(fast)
        assert _modes(fast) == modes


def _step_end(callback: TrainCheckWarmupCallback, model) -> list:
    """The models the callback's step end checked."""
    checked = []
    with mock.patch("halo.callbacks.train_check_warmup.check_train_mode", checked.append):
        callback.on_step_end(None, None, None, model=model)
    return checked


def test_the_step_end_checks_the_tree_while_the_device_runs(monkeypatch):
    model = _model()
    callback = TrainCheckWarmupCallback()
    assert _step_end(callback, model) == [model]
    assert _step_end(callback, None) == []
    busy = SimpleNamespace(query=lambda: False)
    idle = SimpleNamespace(query=lambda: True)
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.is_initialized", return_value=True),
    ):
        with mock.patch("torch.cuda.current_stream", return_value=busy):
            assert _step_end(callback, model) == [model]
        with mock.patch("torch.cuda.current_stream", return_value=idle):
            assert _step_end(callback, model) == []
    monkeypatch.setenv("HALO_WARM_TRAIN_CHECK", "0")
    assert _step_end(callback, model) == []


def test_every_run_takes_the_warm_up():
    args = SimpleNamespace(enable_efficiency_metrics=False, enable_moe_metrics=False, enable_torch_profiler=False)
    parallelism = SimpleNamespace(tp_size=1, ep_size=1, cp_size=1, expert_tp_size=1, pp_size=1)
    callbacks = build_run_callbacks(args, SimpleNamespace(), nn.Linear(2, 2), parallelism, balancing_mode="none")
    assert TrainCheckWarmupCallback in callbacks


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
