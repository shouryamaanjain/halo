"""``PreTrainedModel.train`` that leaves a module tree already in the requested mode as it is. ``nn.Module.train``
writes every module's flag through ``nn.Module.__setattr__`` even when none changes, about five times the host time of
reading the flags, and a training loop sets the mode at every micro-step."""

from torch import nn
from transformers import PreTrainedModel

from halo.env import env_flag

# transformers' own, which acts beyond nn.Module's only on a mode change.
UPSTREAM_PRETRAINED_TRAIN = PreTrainedModel.train


def _is_in_mode(root: nn.Module, mode: bool) -> bool:
    """Whether every module under ``root`` is in ``mode`` and would run only a train from :data:`_MODE_CHANGE_ONLY`,
    none bound on the instance. Reads the flag and children from each module's own ``__dict__``, where ``nn.Module``
    keeps them, and pushes no leaf's empty children: two thirds of the host time of reading them as attributes. A
    module that keeps either elsewhere counts as off the mode, so upstream's train runs."""
    try:
        state = root.__dict__
        if state["training"] is not mode or "train" in state or type(root).train not in _MODE_CHANGE_ONLY:
            return False
        stack = [state["_modules"]]
        while stack:
            for module in stack.pop().values():
                if module is None:
                    continue
                state = module.__dict__
                if state["training"] is not mode or "train" in state or type(module).train not in _MODE_CHANGE_ONLY:
                    return False
                if children := state["_modules"]:
                    stack.append(children)
    except KeyError:
        return False
    return True


def train(self: PreTrainedModel, mode: bool = True) -> PreTrainedModel:
    """``PreTrainedModel.train``, skipped where it would change nothing."""
    if _is_in_mode(self, mode):
        return self
    return UPSTREAM_PRETRAINED_TRAIN(self, mode)


# Train methods that change nothing on a module already in the mode; any other override runs on every call.
_MODE_CHANGE_ONLY = frozenset((nn.Module.train, UPSTREAM_PRETRAINED_TRAIN, train))


def uses_train_check_warmup() -> bool:
    """``HALO_WARM_TRAIN_CHECK`` (default on), read per call."""
    return env_flag("HALO_WARM_TRAIN_CHECK", True)


def warm_train_check(model: nn.Module) -> None:
    """Read the flags, train methods and children that :func:`train` reads on ``model``'s tree, so that a ``train``
    call soon after finds them in the host's caches. Changes nothing."""
    _is_in_mode(model, model.training)


def patch_pretrained_model_train() -> None:
    """Idempotent. Every class that keeps transformers' ``PreTrainedModel.train`` runs :func:`train` instead."""
    PreTrainedModel.train = train
