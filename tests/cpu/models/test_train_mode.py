"""``patch_pretrained_model_train``: ``train()`` and ``eval()`` leave a PEFT-wrapped model's modules in the modes
transformers' ``PreTrainedModel.train`` would, return the model, set no flag on a tree already in the mode, and still
run a module's own ``train``, from its class or bound on it, on every call."""

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import PreTrainedModel

from halo.model_loading.model_preparation import apply_run_model_policies
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.train_mode import UPSTREAM_PRETRAINED_TRAIN, train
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
def patched(monkeypatch) -> None:
    """``PreTrainedModel.train`` is Halo's for the test and transformers' own again after it."""
    monkeypatch.setattr(PreTrainedModel, "train", train)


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
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILY)
    apply_run_model_policies(model, model.config, sinks_policy=SinksPolicy.NEUTRALIZED, attn_implementation="eager")
    assert type(model).train is train


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
