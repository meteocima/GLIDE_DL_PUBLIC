"""MLflow tracking of one emulator ensemble member (issue #22).

`run_params` flattens what a run must record to be reproducible: the command-line
arguments, the split as `stage_split` resolves it (not as typed), the code version and
the frame's digest.
"""

import os
import subprocess
from pathlib import Path

from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger

from src.era5land.layout import SITE
from src.era5land.sampling import stage_split
from src.era5land.validation_artifacts import write_validation_artifacts

EXPERIMENT = "era5land_emulator"
TRACKING_URI = SITE.optional("tracking_uri")
# Where a new experiment keeps its artifacts (as configs/logger/mlflow.yaml does for the
# legacy runs). Without it MLflow uses ./mlruns, i.e. the repository on /home.
ARTIFACT_ROOT = SITE.optional("artifact_root")
REPO = Path(__file__).resolve().parents[2]


def member_name(run_name: str, seed: int) -> str:
    """The MLflow run and registered-model name of one member."""
    return f"{run_name}_member{seed}"


def git_state(repo: Path = REPO) -> tuple:
    """(full commit hash, whether tracked files differ from it)."""

    def git(*a):
        return subprocess.run(
            ["git", "-C", str(repo), *a], capture_output=True, text=True, check=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def _years(years) -> str:
    ys = sorted(years)
    if ys == list(range(ys[0], ys[-1] + 1)) and len(ys) > 1:
        return f"{ys[0]}-{ys[-1]}"
    return ",".join(str(y) for y in ys)


def _flat(value):
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def run_params(
    args: dict,
    commit: str,
    dirty: bool,
    frame_sha256: str,
    model: dict = None,
    training: dict = None,
    frame_provenance: dict = None,
) -> dict:
    """MLflow params of one member: arguments (`arg.*`), resolved split (`split.*`),
    commit, frame digest and what the frame was fitted on (`frame.*`), the
    fully-resolved model configuration (`model.*`) and the module's training
    hyperparameters (`train.*`)."""
    params = {f"arg.{k}": _flat(v) for k, v in args.items()}
    params.update({f"model.{k}": _flat(v) for k, v in (model or {}).items()})
    params.update({f"train.{k}": _flat(v) for k, v in (training or {}).items()})
    params.update({f"frame.{k}": _flat(v) for k, v in (frame_provenance or {}).items()})
    params["env.cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    params["git.commit"] = commit
    params["git.dirty"] = dirty
    params["frame.sha256"] = frame_sha256
    for stage in ("train", "val"):
        split = stage_split(stage, cities=args[f"{stage}_cities"], years=args[f"{stage}_years"])
        params[f"split.{stage}.cities"] = ",".join(sorted(split.cities))
        params[f"split.{stage}.years"] = _years(split.years)
    return params


def mlflow_logger(trainer):
    return next((lg for lg in trainer.loggers if isinstance(lg, MLFlowLogger)), None)


class ValidationArtifacts(Callback):
    """Every validation epoch (sanity check excluded): the figures and the metric history
    written to `out_dir` and logged under the run's `validation/` artifacts. The reduction
    runs on every rank (it is a collective); only rank 0 writes."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        diagnostics = pl_module.validation_diagnostics()
        scores = pl_module.validation_scores()
        if not trainer.is_global_zero:
            return
        paths = write_validation_artifacts(diagnostics, scores, trainer.current_epoch, self.out_dir)
        logger = mlflow_logger(trainer)
        if logger is not None:
            for path in paths:
                logger.experiment.log_artifact(logger.run_id, str(path), "validation")


class BestCheckpointTag(Callback):
    """Rank 0 tags the run with the best checkpoint so far (`best_checkpoint`, and its
    score as `best_{monitor}`, e.g. `best_val_nll`) at the start of every epoch and at the end of training, so a run
    killed mid-epoch still names it. Not at the end of an epoch: `ModelCheckpoint` saves
    in its own `on_train_epoch_end`, which Lightning runs after every other callback's."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint

    def _tag(self, trainer):
        logger = mlflow_logger(trainer)
        best = self.checkpoint.best_model_path
        if not trainer.is_global_zero or logger is None or not best:
            return
        logger.experiment.set_tag(logger.run_id, "best_checkpoint", best)
        score = float(self.checkpoint.best_model_score)
        key = "best_" + self.checkpoint.monitor.replace("/", "_")
        logger.experiment.set_tag(logger.run_id, key, str(score))

    def on_train_epoch_start(self, trainer, pl_module):
        self._tag(trainer)

    def on_train_end(self, trainer, pl_module):
        self._tag(trainer)
