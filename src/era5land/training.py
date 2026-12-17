"""Training one ensemble member (ADR 0008): the Lightning wrapper around `Emulator`.

Validation scores the median over every valid pixel (MAE, RMSE, bias, NLL) and the
predictive distribution on a pixel-uniform random subsample (each valid pixel kept with
probability `calibration_fraction`, since the survival is a scipy call): the Brier score
of the analytic exceedance at the paper's thresholds, the gap between the mean predicted
probability and the rate in the reference per threshold (marginal calibration, which decides
ADR 0009's deferred recalibration), the coverage of the central 80% interval, and the
mean predicted scale. Sums are reduced across ranks before the scores are formed, so
DDP and a single process report the same numbers.

Every constructor argument is saved as a hyperparameter, the frame and the full model
configuration included, so `EmulatorModule.load_from_checkpoint` rebuilds the model from
the checkpoint alone.
"""

import hashlib
import json
import warnings
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger
from scipy.stats import t as student_t

from src.era5land import tracking
from src.era5land.digests import file_sha256
from src.era5land.emulator import LAMBDA_NLL, Emulator, emulator_loss
from src.era5land.frame import Frame
from src.era5land.guards import DivergenceStop, MemberDiverged
from src.era5land.novelty import NoveltyTarget, novelty_bce
from src.era5land.optim import StableAdamW
from src.era5land.perturbations import FAMILY2_K, Family2
from src.era5land.sde_unet import DiffusionNet, diffusion_bce, mean_g_per_sample
from src.losses.residual_distribution import survival
from src.utils.cee_protocol import CEE_THRESHOLDS

THRESHOLDS = tuple(int(t) for t in CEE_THRESHOLDS)
COVERAGE = 0.8
HOURS = 24
QQ_RANGE, QQ_BINS = 10.0, 400  # standardized residuals binned on [-10, 10] by 0.05
RELIABILITY_THRESHOLDS = (26, 32, 38)
RELIABILITY_BINS = 10
QQ_PROBABILITIES = np.round(np.arange(0.01, 1.0, 0.01), 2)
# Valid pixel-hours of training cities x 2013-2020, the N of the concrete dropout regulariser
# (ADR 0017, amendment of 2026-11-26; docs/research/issue56_perturbations/concrete_n.txt).
CONCRETE_N = 3_352_952_169_792
GRADIENT_CLIP = 1.0  # global norm, the members' recipe; clipped by hand for the SDE U-Net


class EmulatorModule(L.LightningModule):
    def __init__(
        self,
        frame,
        model: dict = None,
        lr: float = 1.5e-4,  # 3e-4 diverged on ens_fc_v1 member 3 (ADR 0008)
        weight_decay: float = 1e-4,
        lambda_nll: float = LAMBDA_NLL,
        calibration_fraction: float = 0.02,
        betas: tuple = (0.9, 0.99),  # 0.999 before the #49 revision (ens_fc_v1-v3)
        eps: float = 1e-8,
        update_clipping: bool = True,  # StableAdamW (#49); False: plain AdamW (ens_fc_v1-v3)
        concrete_n: float = CONCRETE_N,
        family2_k: float = FAMILY2_K,
        novelty: dict = None,
        run: dict = None,
    ):
        """`frame` is a `Frame` or its `to_dict()`; `model` overrides `Emulator`'s defaults;
        `run` is free provenance (command-line arguments), recorded and otherwise unused.

        Second-round comparators (ADR 0017, amendment of 2026-11-26): with
        `model["concrete_dropout"]` the loss adds the concrete regulariser divided by
        `concrete_n`, and the p logits get no weight decay; with `model["sde_unet"]` the
        module optimizes by hand, an F step (the members' loss, trunk, heads and ν) then a
        G step (g's BCE on the batch and on the batch under family 2 at `family2_k`), each
        with its own StableAdamW, schedule and clipping. Both are recorded, and unused by
        the other arms.

        `novelty` (#62, ADR 0017 note of 2026-12-04, exploratory): the SDE-LOCO arm. Its
        `mean`, `precision`, `lo`, `hi` define g's target (`novelty.NoveltyTarget`) and
        `city` names the training city left out of F. Batches are then `{"seen", "novel"}`:
        the F step reads "seen" alone; the G step scores g against 0 on "seen" and against
        the target on "novel" (`novelty.novelty_bce`), with no perturbation family. It needs
        an SDE U-Net with a free, spatial g."""
        super().__init__()
        frame = frame if isinstance(frame, Frame) else Frame.from_dict(frame)
        model = Emulator.config(**(model or {}))
        self.save_hyperparameters(
            {
                "frame": frame.to_dict(),
                "model": model,
                "lr": lr,
                "weight_decay": weight_decay,
                "lambda_nll": lambda_nll,
                "calibration_fraction": calibration_fraction,
                "betas": tuple(betas),
                "eps": eps,
                "update_clipping": update_clipping,
                "concrete_n": concrete_n,
                "family2_k": family2_k,
                "novelty": dict(novelty) if novelty else None,
                "run": dict(run or {}),
            },
            logger=False,  # MLflow gets `tracking.run_params`, not the frame flattened
        )
        self.model = Emulator(frame, **model)
        self.sde_unet = self.model.diffusion is not None
        self.concrete = bool(self.model.concrete_dropout_p())
        if self.sde_unet:
            self.automatic_optimization = False
            self.family2 = Family2(frame, k=family2_k)
        self.novelty = None
        if novelty:
            if not (self.sde_unet and model["g_spatial"] and not model["g_floor"]):
                raise ValueError(
                    "novelty (SDE-LOCO) needs sde_unet with g_spatial and g_floor=False"
                )
            self.novelty = NoveltyTarget(
                novelty["mean"], novelty["precision"], novelty["lo"], novelty["hi"]
            )

    def _members_loss(self, batch):
        losses = emulator_loss(self.model(batch), batch, lambda_nll=self.hparams.lambda_nll)
        if self.concrete:
            reg = self.model.concrete_regularizer().to(losses["loss"]) / self.hparams.concrete_n
            losses = {**losses, "loss": losses["loss"] + reg, "concrete_reg": reg.detach()}
            losses["concrete_p_mean"] = torch.stack(self.model.concrete_dropout_p()).mean().detach()
        return losses

    def _perturbed(self, batch, generator=None):
        signs = Family2.draw_signs(len(batch["conditioning"]), generator)
        signs = signs.to(batch["conditioning"].device)
        return dict(batch, conditioning=self.family2(batch["conditioning"], signs))

    def _novelty_target(self, batch):
        """g's target on a batch of the left-out city: from its encoded statics and SVF."""
        static, _ = self.model.encoder(batch["static"], batch["conditioning"])
        return self.novelty(torch.cat([static, batch["svf"]], dim=1))

    def _g_loss(self, batch):
        if self.novelty is None:  # G step: real = 0, family 2 = 1, the whole batch each
            return diffusion_bce(
                self.model.diffusion_logits(batch),
                self.model.diffusion_logits(self._perturbed(batch)),
            )
        seen, novel = batch["seen"], batch["novel"]
        return novelty_bce(
            self.model.diffusion_logits(seen),
            self.model.diffusion_logits(novel),
            self._novelty_target(novel),
        )

    def training_step(self, batch, batch_idx):
        if not self.sde_unet:
            losses = self._members_loss(batch)
            self.log_dict({f"train/{k}": v for k, v in losses.items()})
            return losses["loss"]
        opt_f, opt_g = self.optimizers()
        seen = batch["seen"] if self.novelty is not None else batch  # F never sees "novel"
        losses = self._members_loss(seen)  # F step: g enters detached
        opt_f.zero_grad()
        self.manual_backward(losses["loss"])
        self.clip_gradients(opt_f, gradient_clip_val=GRADIENT_CLIP, gradient_clip_algorithm="norm")
        opt_f.step()
        g = self._g_loss(batch)
        opt_g.zero_grad()
        self.manual_backward(g["loss"])
        self.clip_gradients(opt_g, gradient_clip_val=GRADIENT_CLIP, gradient_clip_algorithm="norm")
        opt_g.step()
        self.log_dict({f"train/{k}": v for k, v in losses.items()})
        self.log_dict({f"train/g_{k}": v.detach() for k, v in g.items()})
        return losses["loss"]

    def on_train_epoch_end(self):
        if self.sde_unet:  # manual optimization: Lightning does not step the schedules
            for sched in self.lr_schedulers() or []:
                sched.step()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # The optimizer has stepped. Its largest per-tensor RMS_t is an early warning of the
        # stale-second-moment spikes StableAdamW clips (arXiv 2304.13013, App. D: 1-8 steps
        # ahead; #49). The logger writes every `log_every_n_steps`, so the value logged is the
        # largest over the steps since the last write, kept as a tensor (no device sync).
        opts = self.optimizers()
        opts = opts if isinstance(opts, list) else [opts]
        rms = getattr(getattr(opts[0], "optimizer", None), "max_update_rms", None)  # F's
        if rms is None:
            return
        window = getattr(self, "_rms_window", None)
        self._rms_window = rms if window is None else torch.maximum(window, rms)
        self.log("train/update_rms_max", self._rms_window)
        # one global step per optimizer step: two per batch for the SDE U-Net
        if (self.trainer.global_step // len(opts)) % self.trainer.log_every_n_steps == 0:
            self._rms_window = None

    def on_validation_epoch_start(self):
        # Every key exists on every rank from the start, so the all_reduce in `_reduced`
        # sees the same layout everywhere even when a rank's batches never reach a sum.
        scalars = ["n", "abs", "sq", "err", "sigma", "nll", "cal_n", "covered"]
        scalars += [f"{k}_{t}" for t in THRESHOLDS for k in ("brier", "pred", "ref")]
        self._sums = {k: 0.0 for k in scalars}
        for k in ("n", "abs", "err", "sigma"):
            self._sums[f"hour_{k}"] = np.zeros(HOURS)
        self._sums["qq_counts"] = np.zeros(QQ_BINS)
        for t in RELIABILITY_THRESHOLDS:
            for k in ("count", "predicted", "reference"):
                self._sums[f"rel_{t}_{k}"] = np.zeros(RELIABILITY_BINS)
        if self.sde_unet:
            kinds = ("seen", "novel") if self.novelty is not None else ("real", "perturbed")
            self._sums |= {k: 0.0 for k in ("g_n", *(f"g_bce_{k}" for k in kinds))}
            for level in range(len(self.model.unet.level_ends)):
                self._sums |= {f"g_mean_{k}_{level}": 0.0 for k in kinds}
        self._nu = float(self.model.nu)  # global: known on a rank with no validation batch
        self._example = None
        self._reduction = None

    def _add(self, key, value):
        if key not in self._sums:  # a key born on one rank only would desync the all_reduce
            raise KeyError(f"validation sum {key!r} is not created in on_validation_epoch_start")
        if isinstance(value, (np.ndarray, torch.Tensor)) and np.ndim(value) > 0:
            value = np.asarray(value.cpu() if isinstance(value, torch.Tensor) else value, "f8")
        else:
            value = float(value)
        self._sums[key] = self._sums[key] + value
        self._reduction = None

    def _reduced(self) -> dict:
        """The epoch's sums, added across ranks; vectors stay vectors. Reduced once and
        kept until the next sum, so the scores and the diagnostics share one collective."""
        if self._reduction is not None:
            return self._reduction
        keys = sorted(self._sums)
        parts = [np.atleast_1d(np.asarray(self._sums[k], "f8")) for k in keys]
        flat = np.concatenate(parts) if parts else np.zeros(0)
        sums = torch.tensor(flat, dtype=torch.float64, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
        flat, out, i = sums.cpu().numpy(), {}, 0
        for k, p in zip(keys, parts):
            out[k] = flat[i] if np.ndim(self._sums[k]) == 0 else flat[i : i + p.size]
            i += p.size
        self._reduction = out
        return out

    def _validate_g(self, batch, batch_idx):
        """g on the batch and on the batch under family 2, signs from a seed fixed per batch
        (ADR 0017, 2026-11-26): BCE and mean g per level, weighted by the batch size."""
        generator = torch.Generator().manual_seed(batch_idx)
        real = self.model.diffusion_logits(batch)
        perturbed = self.model.diffusion_logits(self._perturbed(batch, generator))
        g = diffusion_bce(real, perturbed)
        real, perturbed = DiffusionNet.maps(real), DiffusionNet.maps(perturbed)
        n = len(batch["conditioning"])
        self._add("g_n", n)
        self._add("g_bce_real", g["bce_real"] * n)
        self._add("g_bce_perturbed", g["bce_perturbed"] * n)
        # each sample's mean g summed over the batch: the batch mean times n
        for kind, maps in (("real", real), ("perturbed", perturbed)):
            for level, total in enumerate(mean_g_per_sample(maps).sum(dim=1)):
                self._add(f"g_mean_{kind}_{level}", total)

    def _validate_novelty(self, batch):
        """SDE-LOCO: g's BCE and mean per level on the seen cities and on the left-out one
        (diagnostic only, ADR 0017 note of 2026-12-04), weighted by the batch size."""
        seen = self.model.diffusion_logits(batch["seen"])
        novel = self.model.diffusion_logits(batch["novel"])
        g = novelty_bce(seen, novel, self._novelty_target(batch["novel"]))
        n = len(batch["seen"]["conditioning"])
        self._add("g_n", n)
        self._add("g_bce_seen", g["bce_seen"] * n)
        self._add("g_bce_novel", g["bce_novel"] * n)
        for kind, logits in (("seen", seen), ("novel", novel)):
            for level, total in enumerate(mean_g_per_sample(DiffusionNet.maps(logits)).sum(dim=1)):
                self._add(f"g_mean_{kind}_{level}", total)

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        if self.novelty is not None:
            self._validate_novelty(batch)
            batch = batch["seen"]  # F's scores on the seen cities only
        elif self.sde_unet:
            self._validate_g(batch, batch_idx)
        out = self.model(batch)
        valid = batch["valid"].bool()
        if self._example is None:
            self._example = self._example_of(out, batch, valid)
        if not valid.any():
            return
        median, target = out["median"][valid], batch["target"][valid]
        sigma = out["sigma"][valid]
        err = median - target
        n = err.numel()
        self._add("n", n)
        self._add("abs", err.abs().sum())
        self._add("sq", (err**2).sum())
        self._add("err", err.sum())
        self._add("sigma", sigma.sum())
        self._add("nll", emulator_loss(out, batch, self.hparams.lambda_nll)["nll"] * n)
        hours = torch.tensor([int(t[11:13]) for t in batch["time"]], device=err.device)
        hour = hours.view(-1, *([1] * (valid.ndim - 1))).expand_as(valid)[valid]
        for key, w in (("n", None), ("abs", err.abs()), ("err", err), ("sigma", sigma)):
            self._add(f"hour_{key}", torch.bincount(hour, weights=w, minlength=HOURS).double())
        z = (-err / sigma).float().clamp(-QQ_RANGE, QQ_RANGE - 1e-6)
        self._add("qq_counts", torch.histc(z, bins=QQ_BINS, min=-QQ_RANGE, max=QQ_RANGE))

        rng = np.random.default_rng(batch_idx)
        keep = torch.from_numpy(rng.uniform(size=n) < self.hparams.calibration_fraction)
        keep = keep.to(err.device)
        if not keep.any():
            return
        mu, sg = median[keep].cpu().numpy(), sigma[keep].cpu().numpy()
        y = target[keep].cpu().numpy()
        probs = survival(THRESHOLDS, mu, sg, self._nu)
        self._add("cal_n", len(y))
        for j, t in enumerate(THRESHOLDS):
            exceeded = y > t
            self._add(f"brier_{t}", ((probs[:, j] - exceeded) ** 2).sum())
            self._add(f"pred_{t}", probs[:, j].sum())
            self._add(f"ref_{t}", exceeded.sum())
            if t in RELIABILITY_THRESHOLDS:
                b = np.minimum((probs[:, j] * RELIABILITY_BINS).astype(int), RELIABILITY_BINS - 1)
                for k, w in (("count", None), ("predicted", probs[:, j]), ("reference", exceeded)):
                    self._add(f"rel_{t}_{k}", np.bincount(b, w, minlength=RELIABILITY_BINS))
        half_width = student_t.ppf(0.5 + COVERAGE / 2, df=self._nu)
        self._add("covered", (np.abs(y - mu) <= half_width * sg).sum())

    @staticmethod
    def _example_of(out, batch, valid):
        """The first sample of the batch with a valid pixel, or None."""
        has_valid = valid.flatten(1).any(dim=1)
        if not has_valid.any():
            return None
        i = int(has_valid.nonzero()[0])

        def pick(x):
            return x[i, 0].float().cpu().numpy()

        error = torch.where(valid, out["median"] - batch["target"], torch.nan)
        example = {
            "median": pick(out["median"]),
            "sigma": pick(out["sigma"]),
            "error": pick(error),
            "time": batch["time"][i],
        }
        if "city" in batch:
            example["city"] = batch["city"][i]
        return example

    def validation_scores(self) -> dict:
        s = {k: float(v) for k, v in self._reduced().items() if np.ndim(v) == 0}
        n, cal = max(s.get("n", 0.0), 1.0), max(s.get("cal_n", 0.0), 1.0)
        scores = {
            "mae": s.get("abs", 0.0) / n,
            "rmse": (s.get("sq", 0.0) / n) ** 0.5,
            "bias": s.get("err", 0.0) / n,
            "nll": s.get("nll", 0.0) / n,
            "sigma_mean": s.get("sigma", 0.0) / n,
            f"coverage_{int(COVERAGE * 100)}": s.get("covered", 0.0) / cal,
        }
        for t in THRESHOLDS:
            scores[f"brier_{t}"] = s.get(f"brier_{t}", 0.0) / cal
            scores[f"marggap_{t}"] = abs(s.get(f"pred_{t}", 0.0) - s.get(f"ref_{t}", 0.0)) / cal
        scores["nu"] = self._nu
        if self.sde_unet:
            g_n = max(s.get("g_n", 0.0), 1.0)
            for k in s:
                if k.startswith("g_") and k != "g_n":
                    scores[k] = s[k] / g_n
        if self.concrete:  # global parameters: the same on every rank
            p = torch.stack(self.model.concrete_dropout_p()).detach().float()
            scores |= {
                "concrete_p_mean": float(p.mean()),
                "concrete_p_min": float(p.min()),
                "concrete_p_max": float(p.max()),
            }
        return scores

    def validation_diagnostics(self) -> dict:
        """Arrays behind the validation figures, reduced across ranks like the scores.

        `hourly`: per UTC hour (index 0-23) the pixel count, MAE, bias and mean scale;
        an hour with no pixel is NaN, not zero. `qq`: at each probability the empirical
        quantile of z = (reference − median) / σ over every valid pixel (to the 0.05 bin)
        and the fitted Student-t's quantile. `reliability`: per threshold in
        `RELIABILITY_THRESHOLDS`, ten equal bins of predicted probability with the pixel
        count, mean predicted probability and frequency in the reference (NaN in an empty bin), on the same
        calibration subsample as the Brier score. `example`: median, σ and error (median −
        reference, NaN where invalid) of this rank's first validation patch with a valid
        pixel, the same patch every epoch since the validation set is fixed; not reduced."""
        s = self._reduced()
        n = s["hour_n"]
        with np.errstate(invalid="ignore", divide="ignore"):
            hourly = {
                "n": n,
                "mae": np.where(n > 0, s["hour_abs"] / n, np.nan),
                "bias": np.where(n > 0, s["hour_err"] / n, np.nan),
                "sigma_mean": np.where(n > 0, s["hour_sigma"] / n, np.nan),
            }
        counts = s["qq_counts"]
        edges = np.linspace(-QQ_RANGE, QQ_RANGE, QQ_BINS + 1)
        centres = (edges[:-1] + edges[1:]) / 2
        cdf = np.cumsum(counts) / max(counts.sum(), 1.0)
        first = np.minimum(np.searchsorted(cdf, QQ_PROBABILITIES), QQ_BINS - 1)
        qq = {
            "probability": QQ_PROBABILITIES,
            "empirical": centres[first] if counts.sum() else np.full(first.shape, np.nan),
            "theoretical": student_t.ppf(QQ_PROBABILITIES, df=self._nu),
        }
        reliability = {}
        for t in RELIABILITY_THRESHOLDS:
            count = s[f"rel_{t}_count"]
            with np.errstate(invalid="ignore", divide="ignore"):
                reliability[t] = {
                    "count": count,
                    "predicted": np.where(count > 0, s[f"rel_{t}_predicted"] / count, np.nan),
                    "reference": np.where(count > 0, s[f"rel_{t}_reference"] / count, np.nan),
                }
        return {"hourly": hourly, "qq": qq, "reliability": reliability, "example": self._example}

    def on_validation_epoch_end(self):
        self.log_dict({f"val/{k}": v for k, v in self.validation_scores().items()})

    def _optimizer(self, params):
        optimizer = StableAdamW if self.hparams.update_clipping else torch.optim.AdamW
        return optimizer(
            params,
            lr=self.hparams.lr,
            betas=tuple(self.hparams.betas),
            eps=self.hparams.eps,
            weight_decay=self.hparams.weight_decay,
        )

    def _schedule(self, opt):
        trainer = self._trainer  # `self.trainer` raises when no Trainer is attached
        if trainer is None or not trainer.max_epochs or trainer.max_epochs < 0:
            return None
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=trainer.max_epochs)

    def configure_optimizers(self):
        if self.sde_unet:  # F: trunk, heads, ν; G: g alone (ADR 0017, 2026-11-26)
            named = list(self.named_parameters())
            g = [p for n, p in named if n.startswith("model.diffusion.")]
            f = [p for n, p in named if not n.startswith("model.diffusion.")]
            opts = [self._optimizer(f), self._optimizer(g)]
            scheds = [self._schedule(o) for o in opts]
            return opts, [s for s in scheds if s is not None]
        params = self.parameters()
        if self.concrete:  # the p logits' only prior is Gal et al.'s regulariser
            named = list(self.named_parameters())
            params = [
                {"params": [p for n, p in named if not n.endswith("logit_p")]},
                {"params": [p for n, p in named if n.endswith("logit_p")], "weight_decay": 0.0},
            ]
        opt = self._optimizer(params)
        sched = self._schedule(opt)
        if sched is None:
            return opt
        return {"optimizer": opt, "lr_scheduler": sched}


def _novelty(args) -> dict | None:
    """SDE-LOCO (#62): g's target from `--novelty-target` and the left-out city. The target
    must have been fitted for this member: on its seen cities and training years, in its
    frame and variant (ADR 0017 note of 2026-12-04). Its digest goes with the run."""
    if not args.get("novelty_city"):
        return None
    from src.era5land.sampling import stage_split

    path = Path(args["novelty_target"])
    record = json.loads(path.read_text())
    seen = stage_split("train", cities=args.get("train_cities"), years=args.get("train_years"))
    expected = {
        "cities": sorted(seen.cities),
        "years": sorted(seen.years),
        "variant": args["variant"],
        "frame_sha256": hashlib.sha256(Path(args["frame"]).read_bytes()).hexdigest(),
    }
    found = {
        "cities": sorted(record.get("cities", [])),
        "years": sorted(record.get("years", [])),
        "variant": record.get("variant"),
        "frame_sha256": record.get("frame_sha256"),
    }
    differ = [k for k in expected if expected[k] != found[k]]
    if differ:
        raise ValueError(
            f"novelty target {path} was fitted for another run: {differ} differ "
            f"(target {[found[k] for k in differ]}, run {[expected[k] for k in differ]})"
        )
    keys = ("mean", "precision", "lo", "hi")
    return {
        **{k: record[k] for k in keys},
        "city": args["novelty_city"],
        "seen": list(seen.cities),
        "target": str(path),
        "target_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def fit_member(
    args: dict,
    frame,
    datamodule,
    *,
    tracking_uri: str = None,
    experiment: str = None,
    artifact_location: str = None,
    accelerator: str = "gpu",
    model: dict = None,
    log_every_n_steps: int = 20,
):
    """Train one ensemble member and track it in MLflow (issue #22).

    `args` are the command-line arguments of `scripts/train_emulator.py`, paths as
    strings; `model` adds `Emulator` overrides to those the arguments carry. The run is
    named `{run_name}_member{seed}` in `experiment`. The best checkpoint so far by `val/nll`
    is tagged `best_checkpoint` at the start of every epoch and at the end of training
    (`tracking.BestCheckpointTag`); at the end it is registered as
    `{experiment}_{run_name}_member{seed}` with the alias `staging`, unless the run
    diverged (`guards.DivergenceStop`): then it stops early, is tagged `diverged` and
    marked FAILED, is not registered, and `guards.MemberDiverged` is raised on every
    rank. A CSV log is kept beside the checkpoints.
    """
    import mlflow  # lazy: slow to import, and only this function needs it
    import mlflow.pytorch

    tracking_uri = tracking_uri or tracking.TRACKING_URI
    experiment = experiment or tracking.EXPERIMENT
    if args.get("sde_unet") and args["devices"] > 1:
        # two backward passes per batch inside one DDP forward: not shown to work (2026-11-26)
        raise ValueError("the SDE U-Net trains on one device: pass devices=1")
    name = tracking.member_name(args["run_name"], args["seed"])
    registered = f"{experiment}_{name}"
    module = EmulatorModule(
        frame,
        model={
            "model_channels": args["model_channels"],
            "dropout": args["dropout"],
            "sde": args["sde"],
            "sigma_min": args["sigma_min"],
            "scale_head": args["scale_head"],
            "patch": args["patch"],
            # second-round arms (ADR 0017, 2026-11-26); absent from older argument sets
            "concrete_dropout": args.get("concrete_dropout", False),
            "sde_unet": args.get("sde_unet", False),
            "g_floor": not args.get("g_free", False),
            "g_spatial": bool(args.get("novelty_city")),  # SDE-LOCO (#62): g sees no weather
            # retraining ablations of the attribution study (ADR 0019 §22)
            "drop_inputs": tuple(args.get("drop_inputs") or ()),
            **(model or {}),
        },
        lr=args["lr"],
        lambda_nll=args["lambda_nll"],
        novelty=_novelty(args),
        run=args,
    )
    hparams = module.hparams
    out = Path(args["runs_root"]) / args["run_name"] / f"member_{args['seed']}"
    mlf = MLFlowLogger(
        experiment_name=experiment,
        run_name=name,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location or tracking.ARTIFACT_ROOT,  # used on creation only
    )
    commit, dirty = tracking.git_state()
    mlf.log_hyperparams(
        tracking.run_params(
            args,
            commit,
            dirty,
            file_sha256(args["frame"]),
            model=hparams.model,
            training={
                k: hparams[k]
                for k in (
                    "lr",
                    "weight_decay",
                    "lambda_nll",
                    "calibration_fraction",
                    "betas",
                    "eps",
                    "update_clipping",
                )
            },
            frame_provenance=Frame.from_dict(hparams.frame).provenance,
        )
    )
    checkpoint = ModelCheckpoint(
        dirpath=out / "checkpoints", monitor="val/nll", mode="min", save_top_k=3
    )
    # last.ckpt every epoch, as an unmonitored top-1 checkpoint named "last". `save_last`
    # writes last.ckpt only when the same callback saved a checkpoint that epoch
    # (lightning 2.6.1, model_checkpoint.py:494-497): on the top-k callback that left ens_fc_v1
    # member 3's at epoch 3 of 43; with save_top_k=0 it is written only at the end of
    # training, so a killed run had none (ens_fc_v2, 2026-11-04).
    last = ModelCheckpoint(
        dirpath=out / "checkpoints",
        filename="last",
        monitor=None,
        save_top_k=1,
        enable_version_counter=False,
    )
    guard = DivergenceStop()
    trainer = L.Trainer(
        default_root_dir=out,
        max_epochs=args["epochs"],
        # validation every epoch keeps both checkpoints in on_train_epoch_end, after the
        # epoch's validation (model_checkpoint.py:642-663); otherwise they move to
        # on_validation_end and an epoch without validation gets no last.ckpt
        check_val_every_n_epoch=1,
        devices=args["devices"],
        accelerator=accelerator,
        strategy="ddp" if args["devices"] > 1 else "auto",
        precision=args["precision"],
        use_distributed_sampler=False,  # EpochSampler shards and carries the epoch itself
        logger=[mlf, CSVLogger(out, name="logs")],
        callbacks=[
            checkpoint,
            last,
            LearningRateMonitor(),
            tracking.ValidationArtifacts(out / "validation"),
            tracking.BestCheckpointTag(checkpoint),
            guard,
        ],
        log_every_n_steps=log_every_n_steps,
        # manual optimization (the SDE U-Net) clips F and G itself; Lightning refuses both
        gradient_clip_val=GRADIENT_CLIP if module.automatic_optimization else None,
    )
    trainer.fit(module, datamodule=datamodule)
    history = ", ".join(f"{v:.3f}" for v in guard.history)
    if guard.diverged and trainer.is_global_zero:  # not a member: marked, not registered
        client = mlflow.MlflowClient(tracking_uri=tracking_uri)
        client.set_tag(mlf.run_id, "diverged", f"{guard.monitor} by epoch: {history}")
        # after MLFlowLogger.finalize, which has already set FINISHED: the last write wins
        client.set_terminated(mlf.run_id, status="FAILED")
    if guard.diverged:  # every rank: the process must exit non-zero
        raise MemberDiverged(f"{name}: {guard.monitor} diverged ({history})")
    if not trainer.is_global_zero:
        return trainer
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(run_id=mlf.run_id), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Pickle or CloudPickle.*")
        info = mlflow.pytorch.log_model(
            EmulatorModule.load_from_checkpoint(checkpoint.best_model_path, map_location="cpu"),
            name="best_model",
            registered_model_name=registered,
            conda_env={"dependencies": []},
        )
    client.set_registered_model_alias(registered, "staging", info.registered_model_version)
    return trainer
