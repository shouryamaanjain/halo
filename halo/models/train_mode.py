"""``PreTrainedModel.train`` that leaves a module tree already in the requested mode as it is. ``nn.Module.train``
writes every module's flag through ``nn.Module.__setattr__`` even when none changes, about five times the host time of
reading the flags, and a training loop sets the mode at every micro-step."""

from torch import nn
from transformers import PreTrainedModel

# transformers' own, which acts beyond nn.Module's only on a mode change.
UPSTREAM_PRETRAINED_TRAIN = PreTrainedModel.train


def _is_in_mode(root: nn.Module, mode: bool) -> bool:
    """Whether every module under ``root`` is in ``mode`` and would run only a train from :data:`_MODE_CHANGE_ONLY`,
    none bound on the instance."""
    stack = [root]
    while stack:
        module = stack.pop()
        if module is None:
            continue
        if module.training is not mode or type(module).train not in _MODE_CHANGE_ONLY or "train" in module.__dict__:
            return False
        stack.extend(module._modules.values())
    return True


def train(self: PreTrainedModel, mode: bool = True) -> PreTrainedModel:
    """``PreTrainedModel.train``, skipped where it would change nothing."""
    if _is_in_mode(self, mode):
        return self
    return UPSTREAM_PRETRAINED_TRAIN(self, mode)


# Train methods that change nothing on a module already in the mode; any other override runs on every call.
_MODE_CHANGE_ONLY = frozenset((nn.Module.train, UPSTREAM_PRETRAINED_TRAIN, train))


def patch_pretrained_model_train() -> None:
    """Idempotent. Every class that keeps transformers' ``PreTrainedModel.train`` runs :func:`train` instead."""
    PreTrainedModel.train = train
