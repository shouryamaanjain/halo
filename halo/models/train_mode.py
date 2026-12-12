"""``PreTrainedModel.train`` that leaves a module tree already in the requested mode as it is. ``nn.Module.train``
writes every module's flag through ``nn.Module.__setattr__`` even when none changes, about five times the host time of
reading the flags, and a training loop sets the mode at every micro-step. Reading the flags still takes a 30B model's
tree a millisecond or two, so a check at a step's end, while the device still runs the step and the host would only
wait for it, lets the next step's call return at once, unless any ``train`` call or module registration comes first."""

import weakref

from torch import nn
from torch.nn.modules.module import register_module_module_registration_hook
from transformers import PreTrainedModel

from halo.env import env_flag

# transformers' own, which acts beyond nn.Module's only on a mode change.
UPSTREAM_PRETRAINED_TRAIN = PreTrainedModel.train
UPSTREAM_MODULE_TRAIN = nn.Module.train

# The last step-end check's finding until the next train call takes it: a module whose whole tree was in the mode.
_checked: tuple[weakref.ref, bool] | None = None
_registration_hook = None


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


def _take_check(module: nn.Module, mode: bool) -> bool:
    """Whether the last step-end check found ``module``'s tree in ``mode``. Drops the finding either way, so it serves
    one call, the first after the check."""
    global _checked
    checked, _checked = _checked, None
    return checked is not None and checked[1] is mode and checked[0]() is module


def train(self: PreTrainedModel, mode: bool = True) -> PreTrainedModel:
    """``PreTrainedModel.train``, skipped where it would change nothing."""
    if _take_check(self, mode) or _is_in_mode(self, mode):
        return self
    return UPSTREAM_PRETRAINED_TRAIN(self, mode)


def _module_train(self: nn.Module, mode: bool = True) -> nn.Module:
    """``nn.Module.train``, skipped where the step-end check found this module's tree in the mode, so that a PEFT
    model's call returns at once; any other call drops the finding."""
    if _take_check(self, mode):
        return self
    return UPSTREAM_MODULE_TRAIN(self, mode)


# Train methods that change nothing on a module already in the mode; any other override runs on every call.
_MODE_CHANGE_ONLY = frozenset(
    (nn.Module.train, UPSTREAM_MODULE_TRAIN, _module_train, UPSTREAM_PRETRAINED_TRAIN, train)
)


def _drop_check(module: nn.Module, name: str, submodule: nn.Module | None) -> None:
    """Registered for every module's registration of a submodule, which may put a module off the mode in a checked
    tree."""
    global _checked
    _checked = None


def uses_train_check_warmup() -> bool:
    """``HALO_WARM_TRAIN_CHECK`` (default on), read per call."""
    return env_flag("HALO_WARM_TRAIN_CHECK", True)


def check_train_mode(model: nn.Module) -> None:
    """Read ``model``'s tree as :func:`train` reads it and, where every module is in the model's mode, let the next
    train call return at once if it is ``model``'s in that mode. Any other train call and any module registration
    anywhere drop the finding first. Changes no flag. A flag written outside ``train``, or a module placed in a tree
    without registering it, between the check and the call goes unseen."""
    global _checked
    mode = model.__dict__.get("training")
    _checked = (weakref.ref(model), mode) if _is_in_mode(model, mode) else None


def patch_pretrained_model_train() -> None:
    """Idempotent. Every class that keeps transformers' ``PreTrainedModel.train`` runs :func:`train` instead, every
    class that keeps ``nn.Module.train`` runs :func:`_module_train`, and every module registration drops the step-end
    check."""
    global _registration_hook
    PreTrainedModel.train = train
    nn.Module.train = _module_train
    if _registration_hook is None:
        _registration_hook = register_module_module_registration_hook(_drop_check)
