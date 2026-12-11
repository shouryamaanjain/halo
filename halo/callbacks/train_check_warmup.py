"""Reads the module tree the next step's ``model.train()`` checks at the end of each step, while the device still runs
the step and the host waits for it: transformers' ``training_step`` calls ``model.train()`` at every micro-step, where
Halo's ``PreTrainedModel.train`` reads every module's flag and children, and a step's launches leave those out of the
host's caches."""

import torch
from transformers import TrainerCallback

from halo.models.train_mode import uses_train_check_warmup, warm_train_check


class TrainCheckWarmupCallback(TrainerCallback):
    """Warm the mode check of the next step's ``model.train()`` at each step's end, where the device has work queued
    still, so the reads cost the host only time it spends waiting. ``HALO_WARM_TRAIN_CHECK=0`` turns it off."""

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or not uses_train_check_warmup():
            return
        # A finished device would wait on the host's reads, which save about as much as they cost.
        if torch.cuda.is_available() and torch.cuda.is_initialized() and torch.cuda.current_stream().query():
            return
        warm_train_check(model)
