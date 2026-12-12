"""Launches each optimizer step's fused AdamWBF16 kernels after the loop has read what the step's log needs. Hugging
Face's loop steps the optimizer before ``on_step_end``, where the efficiency callback and the step's loss read for the
log wait for the device; the host then logs, fetches the next batch and runs the next forward's preamble while the
device has nothing queued. Deferred, the launches run in that stretch instead. The parameters take the same update from
the same gradients, hyperparameters and seeds, bit for bit, before the next forward reads them.
``HALO_DEFER_OPTIMIZER_STEP=0`` launches them inside the step."""

from transformers import TrainerCallback

from halo.optimizers.adamw_bf16 import AdamWBF16, uses_deferred_optimizer_step


def _adamw_bf16(optimizer) -> AdamWBF16 | None:
    """The AdamWBF16 under accelerate's wrapper, else ``None``."""
    optimizer = getattr(optimizer, "optimizer", optimizer)
    return optimizer if isinstance(optimizer, AdamWBF16) else None


class DeferredOptimizerStepCallback(TrainerCallback):
    """Turns the deferral on at the run's start and launches what a step deferred: at the step's log, once the loop has
    read the loss and gradient norm it logs, which would otherwise wait for the launches; at the next step's begin,
    where a step logs nothing; at a step's end that a save, an evaluation or the run's stop follows, each of which reads
    the parameters; at each epoch's end; and at the run's end. Only for a trainer that pushes no weights to an external
    generator, which reads them right after the step."""

    def on_train_begin(self, args, state, control, optimizer=None, **kwargs):
        if (target := _adamw_bf16(optimizer)) is not None:
            target.defer_steps(uses_deferred_optimizer_step())

    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        if (target := _adamw_bf16(optimizer)) is not None:
            target.flush()

    def on_log(self, args, state, control, optimizer=None, **kwargs):
        if (target := _adamw_bf16(optimizer)) is not None:
            target.flush()

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        target = _adamw_bf16(optimizer)
        if target is not None and (control.should_save or control.should_evaluate or control.should_training_stop):
            target.flush()

    def on_epoch_end(self, args, state, control, optimizer=None, **kwargs):
        if (target := _adamw_bf16(optimizer)) is not None:
            target.flush()

    def on_train_end(self, args, state, control, optimizer=None, **kwargs):
        if (target := _adamw_bf16(optimizer)) is not None:
            target.defer_steps(False)
