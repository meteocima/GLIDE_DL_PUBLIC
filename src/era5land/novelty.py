"""g's target in the SDE-LOCO arm (issue #62, ADR 0017 note of 2026-12-04, exploratory).

Every pixel of the four cities F sees has target 0. A pixel of the city left out of F has its
static Mahalanobis distance from those four cities (2013-2020, the rows of `DistanceModel`:
encoded statics plus the sky view factor), mapped linearly from 0 at their distances' 50th
percentile to 1 at their 99.9th and clipped. The seen cities stay at 0 even where they are
far, so g cannot be a function of the distance alone."""

import numpy as np
import torch
from torch import nn

from src.era5land.evaluation import TrainingDistance

LO_QUANTILE, HI_QUANTILE = 0.5, 0.999


class NoveltyTarget(nn.Module):
    """`target(x [B, F, H, W]) -> [B, 1, H, W]` in [0, 1], `x` the encoded statics and the
    sky view factor stacked as `DistanceModel.static_rows` stacks them. Its statistics are
    buffers, so it follows the model across devices and is saved with it."""

    def __init__(self, mean, precision, lo: float, hi: float):
        super().__init__()
        if not hi > lo:
            raise ValueError(f"the upper quantile {hi} must exceed the lower {lo}")
        # float64: the static precision is badly conditioned (condition number ~2e7 on the
        # real distance model), so its quadratic form must not be taken in bf16 or TF32
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float64))
        self.register_buffer("precision", torch.as_tensor(precision, dtype=torch.float64))
        self.register_buffer("lo", torch.tensor(float(lo), dtype=torch.float64))
        self.register_buffer("hi", torch.tensor(float(hi), dtype=torch.float64))

    @classmethod
    def from_distance(cls, distance: TrainingDistance, lo: float, hi: float) -> "NoveltyTarget":
        return cls(distance.mean, distance.precision, lo, hi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """In float64 with autocast off, whatever the caller's precision (TF32 does not touch
        float64 matmuls); returned in float32."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            d = x.double() - self.mean[None, :, None, None]
            squared = torch.einsum("bihw,ij,bjhw->bhw", d, self.precision, d)
            distance = squared.clamp_min(0.0).sqrt()[:, None]
            target = ((distance - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0)
        return target.float()


def fit_novelty_target(rows) -> NoveltyTarget:
    """From `[pixels, F]` rows of the seen cities: the Ledoit-Wolf distance and the
    quantiles of the rows' own distances."""
    rows = np.asarray(rows, dtype="float64")
    distance = TrainingDistance().fit(rows)
    lo, hi = np.quantile(distance(rows), [LO_QUANTILE, HI_QUANTILE])
    return NoveltyTarget.from_distance(distance, lo, hi)


def level_target(target: torch.Tensor, shape) -> torch.Tensor:
    """The target `[B, 1, H, W]` at one level's `(h, w)`: the mean over the pixels each
    cell covers (levels halve the resolution, so the cells tile the patch)."""
    return torch.nn.functional.adaptive_avg_pool2d(target, tuple(shape))


def novelty_bce(seen: list, novel: list, target: torch.Tensor) -> dict:
    """G's loss in the SDE-LOCO arm, on g's logits per level (`DiffusionNet`): the mean BCE
    of g against 0 on a batch of the seen cities, and against `target` (`NoveltyTarget`,
    shared by every channel of a level) on a batch of the left-out city, each summed over
    levels. The two terms weigh the same, as in `sde_unet.diffusion_bce`; in float32, on
    logits (a BCE on g itself saturates in bf16)."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    bce_seen = sum(bce(a.float(), torch.zeros_like(a, dtype=torch.float32)) for a in seen)
    bce_novel = sum(
        bce(a.float(), level_target(target.float(), a.shape[-2:]).expand_as(a)) for a in novel
    )
    return {"loss": bce_seen + bce_novel, "bce_seen": bce_seen, "bce_novel": bce_novel}
