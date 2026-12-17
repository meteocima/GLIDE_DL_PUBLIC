"""The g diagnostic of the SDE U-Net arm (ADR 0017, amendment of 2026-11-11, "Diagnostic on
g", and amendment of 2026-11-26; issue #56 step 4). The quantity is g's mean per encoder level
(`sde_unet.mean_g_per_sample`, the definition of `val/g_mean_*`) on real inputs. The registered
prediction: the held-out cities' mean exceeds the training cities' 2022-23 mean by no more
than 0.05 at any level. A reading, not a criterion.

Means are pooled over patches, every patch weighing the same: the evaluation sample draws k
patches per city-hour, so this is the mean over city-hours. Per-city means are description.
Strata: `all` hours (the registered one) and `daytime` (the conditioning's sun up, as
`evaluation._strata`), the latter added at the user's request on 2026-12-01."""

from collections import defaultdict

import numpy as np

MARGIN = 0.05
STRATA = ("all", "daytime")


class GLevels:
    """Per stratum and city, the sum of each patch's mean g per level and the patch count."""

    def __init__(self):
        self.sums = defaultdict(lambda: None)
        self.counts = defaultdict(int)

    def add(self, cities, sun_now, per_sample) -> None:
        """`per_sample` `[L, B]` (`mean_g_per_sample`), `cities` and `sun_now` of length B."""
        per_sample = np.asarray(per_sample, dtype="float64")
        for b, (city, sun) in enumerate(zip(cities, sun_now)):
            for stratum in ("all", "daytime") if float(sun) > 0 else ("all",):
                key = (stratum, str(city))
                total = self.sums[key]
                self.sums[key] = per_sample[:, b] if total is None else total + per_sample[:, b]
                self.counts[key] += 1

    def cities(self, stratum) -> dict:
        return {
            city: {"mean": (self.sums[(s, city)] / n).tolist(), "patches": n}
            for (s, city), n in self.counts.items()
            if s == stratum
        }

    def pooled(self, stratum) -> list | None:
        keys = [k for k in self.counts if k[0] == stratum]
        if not keys:
            return None
        return (sum(self.sums[k] for k in keys) / sum(self.counts[k] for k in keys)).tolist()


def registered_reading(train: GLevels, held: GLevels, margin=MARGIN) -> dict:
    """Per stratum: the pooled mean per level of `train` (training cities, test years) and of
    `held` (held-out cities, same years), their difference, and whether it is ≤ `margin` at
    each level and at every level."""
    out = {}
    for stratum in STRATA:
        t, h = train.pooled(stratum), held.pooled(stratum)
        if t is None or h is None:
            out[stratum] = {"train": t, "held": h, "holds": None}
            continue
        difference = [b - a for a, b in zip(t, h)]
        per_level = [bool(d <= margin) for d in difference]
        out[stratum] = {
            "train": t,
            "held": h,
            "difference": difference,
            "margin": margin,
            "holds_per_level": per_level,
            "holds": all(per_level),
            "cities": train.cities(stratum) | held.cities(stratum),
        }
    return out


def populations(novelty: dict | None) -> dict:
    """The cities the diagnostic reads g on, from a checkpoint's `hparams["novelty"]`: an
    SDE-LOCO member (ADR 0017 note of 2026-12-04) is read against its own seen cities, its
    left-out city apart; any other SDE U-Net against every training city (`None`)."""
    if not novelty:
        return {"train": None, "novel": None}
    return {"train": list(novelty["seen"]), "novel": [novelty["city"]]}


def novelty_reading(seen: GLevels, other: GLevels, margin=MARGIN) -> dict:
    """SDE-LOCO's reading (a) (ADR 0017 note of 2026-12-04): per stratum, the pooled mean g
    per level on `other` (held-out cities, or the member's left-out city) minus that on the
    member's `seen` cities, and whether it reaches `margin` at one or more levels."""
    out = {}
    for stratum in STRATA:
        s, o = seen.pooled(stratum), other.pooled(stratum)
        if s is None or o is None:
            out[stratum] = {"seen": s, "other": o, "sees_novelty": None}
            continue
        difference = [b - a for a, b in zip(s, o)]
        per_level = [bool(d >= margin) for d in difference]
        out[stratum] = {
            "seen": s,
            "other": o,
            "difference": difference,
            "margin": margin,
            "exceeds_per_level": per_level,
            "sees_novelty": any(per_level),
            "cities": seen.cities(stratum) | other.cities(stratum),
        }
    return out
