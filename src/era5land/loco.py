"""LOCO's descriptive measure (ADR 0017, amendment of 2026-11-11, "Scoring"): on each training
city, the left-out member's |mu - mixture median| against the other members'. Read on a
member dump (`evaluation.thinned_members`, `stack_thinned`) of the test stage, on its valid
pixels, weighted by the coverage weights, `all` hours and `daytime` (the conditioning's sun
up, as `evaluation._strata`). No verdict."""

from collections import defaultdict

import numpy as np

from src.era5land.ensemble import ensemble_fields


def loco_sums(saved: dict, left_out: dict) -> dict:
    """`{(stratum, city): (sums [M], weight)}`: per member the coverage-weighted sum of
    |mu - mixture median| over the valid pixels of `saved` (a dump or one of its shards), and
    the weight summed. Shards add (`merge_sums`)."""
    mu, sigma, nu = (np.asarray(saved[k], dtype="float64") for k in ("mu", "sigma", "nu"))
    sums = defaultdict(lambda: np.zeros(len(mu)))
    weights = defaultdict(float)
    for b, city in enumerate(saved["city"]):
        if city not in left_out:
            continue
        valid = np.asarray(saved["valid"][b], bool)
        if not valid.any():
            continue
        median = ensemble_fields(mu[:, b][:, valid], sigma[:, b][:, valid], nu, ())["median"]
        w = np.asarray(saved["weight"][b], dtype="float64")[valid]
        dev = (np.abs(mu[:, b][:, valid] - median) * w).sum(axis=1)
        for stratum in ("all", "daytime") if float(saved["sun_now"][b]) > 0 else ("all",):
            sums[(stratum, city)] += dev
            weights[(stratum, city)] += w.sum()
    return {key: (sums[key], weights[key]) for key in sums}


def merge_sums(parts) -> dict:
    out = {}
    for part in parts:
        for key, (total, weight) in part.items():
            if key in out:
                out[key] = (out[key][0] + total, out[key][1] + weight)
            else:
                out[key] = (total, weight)
    return out


def loco_reading(sums: dict, left_out: dict) -> dict:
    """`{stratum: {city: {member, left_out, others, ratio, per_member, weight}}}`, °C;
    `others` is the mean over the members that saw the city."""
    out = {"all": {}, "daytime": {}}
    for (stratum, city), (total, weight) in sums.items():
        mean = total / weight
        k = left_out[city]
        others = np.delete(mean, k).mean()
        out[stratum][city] = {
            "member": k,
            "left_out": float(mean[k]),
            "others": float(others),
            "ratio": float(mean[k] / others),
            "per_member": mean.tolist(),
            "weight": float(weight),
        }
    return out


def loco_deviation(saved: dict, left_out: dict) -> dict:
    """`left_out`: `{city: index of the member that never saw it}`, in `saved`'s member
    order. The reading of one dump in one piece (`loco_sums` then `loco_reading`)."""
    return loco_reading(loco_sums(saved, left_out), left_out)
