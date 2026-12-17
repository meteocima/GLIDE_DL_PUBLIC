"""Guards of a training run (issue raised by ens_fc_v1 member 3, 2026-11-03).

Member 3 (seed 3, lr 3e-4) jumped at step 16531 and collapsed to a constant predictor at
epoch 11, then spent 31 more epochs on a GPU. `diverged` is the rule that would have
stopped it: validation MAE above `factor` times its best so far for `patience`
consecutive epochs. On ens_fc_v1 it fires at epoch 5 for member 3 and never for members
0-2, whose worst ratio to their running best was 1.24.
"""

from lightning.pytorch.callbacks import Callback

FACTOR = 1.5
PATIENCE = 2


def diverged(history, factor: float = FACTOR, patience: int = PATIENCE) -> bool:
    """Whether the last `patience` values are all above `factor` × the best before them."""
    if len(history) <= patience:
        return False
    best = min(history[:-patience])
    return all(v > factor * best for v in history[-patience:])


class MemberDiverged(RuntimeError):
    """A run stopped by `DivergenceStop`: not an ensemble member. Raised after the run
    is marked, so the process exits non-zero and a launcher does not count it."""


class DivergenceStop(Callback):
    """Stops training once `diverged` holds on the monitored validation metric.

    Read in `on_validation_end`, after the epoch's metrics are logged; the sanity check is
    skipped. The metric is the same on every rank (reduced before logging), so every rank
    sets `should_stop` together. `self.diverged` tells the caller what happened.
    """

    def __init__(self, monitor: str = "val/mae", factor: float = FACTOR, patience: int = PATIENCE):
        self.monitor, self.factor, self.patience = monitor, factor, patience
        self.history, self.diverged = [], False

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        if self.monitor not in trainer.callback_metrics:  # a silent guard is no guard
            raise KeyError(f"DivergenceStop: {self.monitor!r} was not logged this epoch")
        self.history.append(float(trainer.callback_metrics[self.monitor]))
        if diverged(self.history, self.factor, self.patience):
            self.diverged = True
            trainer.should_stop = True
