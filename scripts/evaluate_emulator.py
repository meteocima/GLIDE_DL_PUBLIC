"""Score one arm of the verification protocol on the fixed evaluation sample (ADR 0017,
amendment of 2026-10-15) and save its per-city, per-day accumulations.

The sample is `k` patches per city-hour at positions fixed by `(seed, city, hour)`
(`evaluation.EvaluationDataset`), scored on their central 128² pixels, so every arm and
both axes read the same pixels. An arm is turned into per-member Student-t parameters:

- `ensemble`: one checkpoint per member (M = 4);
- `single`: one checkpoint, the single-member arm (no spread);
- `mc_dropout`: one checkpoint trained with dropout, `MC_DROPOUT_PASSES` passes;
- `sde`: one checkpoint trained with `--sde`, `SDE_SAMPLES` samples;
- `ridge`: the pickled `LinearBaseline` (no spread, constant Gaussian σ, i.e. ν → ∞,
  represented by ν = 1e6).

    uv run python scripts/evaluate_emulator.py --arm ensemble --stage held_out \\
        --years 2022 2023 --checkpoints m0.ckpt m1.ckpt m2.ckpt m3.ckpt --out runs/eval/ens_held
    uv run python scripts/evaluate_emulator.py --arm ensemble --stage test \\
        --checkpoints m0.ckpt m1.ckpt m2.ckpt m3.ckpt --out runs/eval/ens_test

The output (`days.pkl`: `{(stratum, city): CityDays}`, `meta.json`) feeds
`scripts/verify_protocol.py` (test and held-out runs) and `scripts/check_recalibration.py`
(a validation-year run of the training cities with `--keep-probabilities`). With
`--distance` the spread is also binned by distance from the training data.

With `--dump-members` (ensemble arm) nothing is scored: each member's μ and σ are saved on
the pixel-hours criterion 2 keeps (`evaluation.thinned_members`), in shards of 100
batches `members_NNNNN.pkl`, for `scripts/member_subsets.py` (ADR 0008's M = 4 check).
"""

import argparse
import json
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.era5land.climatology import (
    CYCLES_CLIMATOLOGY_VARIANT,
    CYCLES_CLIMATOLOGY_YEARS,
    ClimatologyReader,
    MonthlyClimatologyReader,
)
from src.era5land.digests import file_sha256 as checkpoint_sha256
from src.era5land.emulator import (
    COMPARATOR_SAMPLES,
    MEMBER_SAMPLES,
    comparator_arm,
    predictive_samples,
)
from src.era5land.evaluation import (
    EVAL_PATCHES_PER_HOUR,
    EvaluationDataset,
    score_batch,
    stack_thinned,
    subsample,
    thinned_members,
)
from src.era5land.forecast_cycles import AgreedCycleError, cycle_dates, overlapping_cycles
from src.era5land.frame import Frame
from src.era5land.layout import (
    DEFAULT_VARIANT,
    FORECAST_VARIANT,
    STORE_ROOT,
    VARIANTS,
    forecast_store_paths,
    store_paths,
)
from src.era5land.release import load_member
from src.era5land.sampling import ERA5LAND_STATICS_VARIANT, forecast_split, stage_split
from src.era5land.static_probe import GROUPS as PROBE_GROUPS
from src.era5land.static_probe import StaticNoise, static_probe_samples
from src.era5land.training import EmulatorModule
from src.utils.cee_protocol import CEE_THRESHOLDS, reference_city

# `static_probe` (issue #62, exploratory): one deterministic member under static noise
ARMS = ("ensemble", "single", *COMPARATOR_SAMPLES, *MEMBER_SAMPLES, "static_probe", "ridge")
PROBE_DEFAULTS = {"amplitude": 0.25, "length": 32.0, "samples": 8}
GAUSSIAN_NU = 1e6  # the ridge's Gaussian residual, as a Student-t

SHARD_BATCHES = 100  # batches per member-dump shard


def load_models(paths, device, arm=None):
    """The members and the frame each was trained with (from its hyperparameters). A path
    is a Lightning `.ckpt` or a released member's `config.json` (`release.export_member`).
    With `arm`, a checkpoint of another arm is refused: a deterministic member scored as a
    comparator would give identical samples, i.e. no spread, without an error."""
    models, frames = [], []
    for p in paths:
        if Path(p).suffix == ".json":
            config = json.loads(Path(p).read_text())
            model, frame, hparams_model = load_member(p), config["frame"], config["model"]
        else:
            module = EmulatorModule.load_from_checkpoint(p, map_location=device)
            model, frame, hparams_model = (
                module.model,
                module.hparams["frame"],
                module.hparams["model"],
            )
        if arm is not None:
            own = comparator_arm(hparams_model)
            if own != (arm if arm in (*COMPARATOR_SAMPLES, *MEMBER_SAMPLES) else None):
                raise ValueError(f"{p} is a {own or 'deterministic member'} checkpoint, not {arm}")
        models.append(model.eval().to(device))
        frames.append(frame)
    return models, frames


def same_frame(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def on_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def mixture_size(arm, n_checkpoints, probe=None) -> int:
    """How many components the arm's predictive mixture has: one per checkpoint for the
    ensemble and the single member, the samples drawn for a comparator, 1 for the ridge.
    `arm_parameters` draws this many and `meta.json` records it (issue #48)."""
    if arm == "ridge":
        return 1
    if arm in ("ensemble", "single"):
        return n_checkpoints
    if arm == "static_probe":
        return probe["samples"]
    if arm in MEMBER_SAMPLES:  # several stochastic checkpoints, each sampled (#62)
        return n_checkpoints * MEMBER_SAMPLES[arm]
    if arm not in COMPARATOR_SAMPLES:
        raise ValueError(f"unknown arm {arm!r}")
    return COMPARATOR_SAMPLES[arm]


@torch.no_grad()
def arm_parameters(arm, models, ridge, batch, device, probe=None):
    """`(mu, sigma, nu)` of the arm: `[M, B, 1, p, p]`, `[M, B, 1, p, p]`, `[M]`. For the
    static probe, `probe` is `(StaticNoise, samples, generator)`."""
    if arm == "ridge":
        samples = [
            {k: v[b].numpy() for k, v in batch.items() if torch.is_tensor(v)}
            for b in range(len(batch["city"]))
        ]
        mu = np.stack([ridge.predict(s)["median"] for s in samples])[None]
        return mu, np.full_like(mu, ridge.sigma), np.array([GAUSSIAN_NU])
    batch = on_device(batch, device)
    if arm == "static_probe":
        (model,), (noise, n, generator) = models, probe
        out = static_probe_samples(model, batch, noise, n, generator)
        mu, sigma, nu = out["median"], out["sigma"], out["nu"]
    elif arm in ("ensemble", "single"):
        outs = [m(batch) for m in models]
        mu = torch.stack([o["median"] for o in outs])
        sigma = torch.stack([o["sigma"] for o in outs])
        nu = torch.stack([o["nu"] for o in outs])
    elif arm in MEMBER_SAMPLES:  # each member's samples, members in order (#62)
        outs = [predictive_samples(m, batch, MEMBER_SAMPLES[arm]) for m in models]
        mu = torch.cat([o["median"] for o in outs])
        sigma = torch.cat([o["sigma"] for o in outs])
        nu = torch.cat([o["nu"] for o in outs])
    else:
        (model,) = models
        out = predictive_samples(model, batch, mixture_size(arm, len(models)))
        mu, sigma, nu = out["median"], out["sigma"], out["nu"]
    return mu.float().cpu().numpy(), sigma.float().cpu().numpy(), nu.float().cpu().numpy()


def _describe_overlaps(overlaps) -> str:
    """Overlapping cycles for an error message: the bootstrap's block is the UTC date, so
    they would add into shared blocks (issue #60, ADR 0017 clarification of 2026-11-24)."""
    return "; ".join(
        f"{a:%Y-%m-%d %H} and {b:%Y-%m-%d %H} on {', '.join(d)}" for a, b, d in overlaps
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    ap.add_argument("--ridge", type=Path, help="pickled LinearBaseline (arm ridge)")
    ap.add_argument("--stage", choices=("val", "test", "held_out", "forecast"), required=True)
    ap.add_argument("--cities", nargs="*")
    ap.add_argument(
        "--cycles",
        nargs="*",
        type=datetime.fromisoformat,
        help="stage forecast: the cycles' issue times, e.g. 2026-08-07T12",
    )
    ap.add_argument(
        "--forcing",
        choices=("wrf", "era5land"),
        default="wrf",
        help="stage forecast: the cycles' own WRF-Italy forcing, or ERA5-Land on the same hours",
    )
    ap.add_argument(
        "--confirmatory",
        action="store_true",
        help="stage forecast: read the agreed cycles (the confirmatory run only, #55)",
    )
    ap.add_argument("--years", nargs="*", type=int)
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--k", type=int, default=EVAL_PATCHES_PER_HOUR)
    ap.add_argument("--seed", type=int, default=0, help="of the evaluation positions")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--score-threads",
        type=int,
        default=1,
        help="threads computing the mixture fields of a batch (results bit-identical to 1)",
    )
    ap.add_argument("--max-batches", type=int, help="development runs only")
    ap.add_argument(
        "--keep-probabilities",
        action="store_true",
        help="keep the thinned probabilities (validation-year run for check_recalibration.py)",
    )
    ap.add_argument(
        "--distance", type=Path, help="pickled DistanceModel (scripts/fit_training_distance.py)"
    )
    ap.add_argument(
        "--climatology",
        action="store_true",
        help="score the per-pixel climatology of the run's years and variant "
        "(scripts/compute_pixel_climatology.py): the secondary BSS reference; on stage "
        "forecast, the reference cities' monthly reanalysis climatology (#58)",
    )
    ap.add_argument(
        "--dump-members",
        action="store_true",
        help="save the members' parameters on the criterion-2 pixels instead of scoring",
    )
    ap.add_argument(
        "--stride", type=int, help="score one evaluation sample in N (exploratory runs, #62)"
    )
    ap.add_argument("--probe-group", choices=sorted(PROBE_GROUPS), help="static_probe arm (#62)")
    ap.add_argument("--probe-amplitude", type=float, help="frame σ (default 0.25)")
    ap.add_argument("--probe-length", type=float, help="correlation length, px (default 32)")
    ap.add_argument("--probe-samples", type=int, help="noise draws per patch (default 8)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    given = {
        k: getattr(a, f"probe_{k}")
        for k in ("group", *PROBE_DEFAULTS)
        if getattr(a, f"probe_{k}") is not None
    }
    if a.arm == "static_probe":
        if "group" not in given:
            ap.error("the static_probe arm needs --probe-group")
        probe = PROBE_DEFAULTS | given
    elif given:
        ap.error("--probe-* go with, and only with, arm static_probe")
    else:
        probe = None
    if a.stride is not None and a.stride < 1:
        ap.error("--stride must be at least 1")
    if a.stride == 1:
        a.stride = None  # the whole sample: recorded as no stride, so it pairs with one
    forecast = a.stage == "forecast"
    if forecast:
        if not a.cycles or not a.cities:
            ap.error("stage forecast takes --cities and --cycles")
        if a.confirmatory and a.distance is None:
            ap.error("the confirmatory run needs --distance (the new-city axis's statistic)")
        if a.confirmatory and (overlaps := overlapping_cycles(a.cycles)):
            ap.error(
                f"the confirmatory run refuses cycles that share UTC dates: {_describe_overlaps(overlaps)}"
            )
        if a.forcing == "era5land" and (new := [c for c in a.cities if reference_city(c) is None]):
            ap.error(f"{new}: not reference cities, so no ERA5-Land side of the forcing axis")
        try:
            split = forecast_split(a.cities, a.cycles, confirmatory=a.confirmatory)
        except AgreedCycleError as e:
            ap.error(f"{e}; pass --confirmatory for the confirmatory run")
    else:
        if a.cycles or a.confirmatory:
            ap.error("--cycles and --confirmatory go with stage forecast")
        split = stage_split(a.stage, cities=a.cities, years=a.years)
    if a.dump_members and a.arm != "ensemble":
        ap.error("--dump-members goes with the ensemble arm")

    expected = {
        "ensemble": None,
        "single": 1,
        "static_probe": 1,
        "ridge": 0,
        **dict.fromkeys(COMPARATOR_SAMPLES, 1),
        **dict.fromkeys(MEMBER_SAMPLES, None),
    }[a.arm]
    if expected is not None and len(a.checkpoints) != expected:
        ap.error(f"arm {a.arm} takes {expected} checkpoint(s)")
    if a.arm in ("ensemble", *MEMBER_SAMPLES) and len(a.checkpoints) < 2:
        ap.error(f"the {a.arm} arm needs at least two members")
    if (a.arm == "ridge") != (a.ridge is not None):
        ap.error("--ridge goes with, and only with, arm ridge")

    climatology, climatology_root = None, None
    if a.climatology and forecast:
        # the same city's reanalysis climatology for the same months and hours (#58)
        climatology_root = (
            store_paths(CYCLES_CLIMATOLOGY_VARIANT, a.store_root).root / "climatology"
        )
        reader = MonthlyClimatologyReader(
            climatology_root, CYCLES_CLIMATOLOGY_YEARS, CEE_THRESHOLDS, CYCLES_CLIMATOLOGY_VARIANT
        )
        months = sorted({d.month for c in a.cycles for d in cycle_dates(c)})
        reference = [c for c in a.cities if reference_city(c) is not None]
        if missing := reader.missing(reference, months):
            ap.error(
                "no monthly climatology for "
                + ", ".join(f"{c} month {m}" for c, m, _ in missing)
                + " (scripts/compute_pixel_climatology.py --months)"
            )

        def climatology(city, time, window):
            # new cities have no reanalysis, so no climatology (amendment of 2026-10-27)
            return reader(city, time, window) if reference_city(city) else None

    elif a.climatology:
        climatology_root = store_paths(a.variant, a.store_root).root / "climatology"
        climatology = ClimatologyReader(climatology_root, split.years, CEE_THRESHOLDS, a.variant)

    models, frames = load_models(a.checkpoints, a.device, arm=a.arm)
    ridge = pickle.loads(a.ridge.read_bytes()) if a.ridge else None
    distance = pickle.loads(a.distance.read_bytes()) if a.distance else None
    if distance is not None and any(not same_frame(distance.frame.to_dict(), f) for f in frames):
        ap.error("the distance model was fitted in another frame than the checkpoints'")
    patch = models[0].unet.image_size if models else 256
    paths = forecast_store_paths(a.store_root) if forecast else store_paths(a.variant, a.store_root)
    variant = FORECAST_VARIANT if forecast else a.variant
    ds = EvaluationDataset(
        paths.root,
        split,
        k=a.k,
        patch=patch,
        seed=a.seed,
        require_uhi=not forecast and VARIANTS[a.variant].has_uhi,
        shadow_root=paths.shadows,
        forcing=a.forcing if forecast else "wrf",
        reference_statics_root=store_paths(ERA5LAND_STATICS_VARIANT, a.store_root).root,
    )
    sampled = Subset(ds, subsample(len(ds), a.stride, a.seed)) if a.stride else ds
    noise = (
        StaticNoise(Frame.from_dict(frames[0]), probe["group"], probe["amplitude"], probe["length"])
        if probe
        else None
    )
    loader = DataLoader(
        sampled,
        batch_size=a.batch_size,
        num_workers=a.workers,
        multiprocessing_context="forkserver" if a.workers > 0 else None,
    )
    days, shard = {}, []
    a.out.mkdir(parents=True, exist_ok=True)

    def write_shard(index):
        (a.out / f"members_{index:05d}.pkl").write_bytes(pickle.dumps(stack_thinned(shard)))
        shard.clear()

    n_batches = 0
    for i, batch in enumerate(loader):
        if a.max_batches is not None and i >= a.max_batches:
            break
        n_batches = i + 1
        # the static probe's noise: drawn on the CPU from a generator seeded per batch
        drawn = None
        if noise is not None:
            generator = torch.Generator().manual_seed(a.seed * 1_000_003 + i)
            drawn = (noise, probe["samples"], generator)
        mu, sigma, nu = arm_parameters(a.arm, models, ridge, batch, a.device, drawn)
        batch = {k: v.numpy() if torch.is_tensor(v) else v for k, v in batch.items()}
        if i % 100 == 0:
            print(f"batch {i}/{len(loader)}", flush=True)
        if a.dump_members:
            shard.append(thinned_members(batch, mu, sigma, nu, core_size=ds.core))
            if len(shard) == SHARD_BATCHES:
                write_shard(i // SHARD_BATCHES)
            continue
        score_batch(
            batch,
            mu,
            sigma,
            nu,
            days,
            core_size=ds.core,
            keep_probabilities=a.keep_probabilities,
            distance=distance,
            climatology=climatology,
            threads=a.score_threads,
        )

    if shard:  # the last, partial shard: its batches all share one index
        write_shard(n_batches // SHARD_BATCHES)
    if not a.dump_members:
        (a.out / "days.pkl").write_bytes(pickle.dumps(days))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    meta = {
        "arm": a.arm,
        "checkpoints": {str(p): checkpoint_sha256(p) for p in a.checkpoints},
        "mixture_size": mixture_size(a.arm, len(a.checkpoints), probe),
        "ridge_sha256": checkpoint_sha256(a.ridge) if a.ridge else None,
        "ridge": str(a.ridge) if a.ridge else None,
        "distance": str(a.distance) if a.distance else None,
        "distance_sha256": checkpoint_sha256(a.distance) if a.distance else None,
        "keep_probabilities": a.keep_probabilities,
        "climatology": a.climatology,
        "climatology_root": str(climatology_root) if climatology_root else None,
        "stage": a.stage,
        "cities": list(split.cities),
        "years": list(split.years),
        "variant": variant,
        # stage forecast: the forcing axis pairs this run with its ERA5-Land side (#54)
        "forcing": a.forcing if forecast else None,
        "patch": patch,
        "cycles": [f"{c:%Y-%m-%d %H}" for c in a.cycles] if a.cycles else None,
        "confirmatory": a.confirmatory,
        "k": a.k,
        "seed": a.seed,
        "patches": len(sampled),
        "stride": a.stride,
        "probe": probe,
        "max_batches": a.max_batches,
        "dump_members": a.dump_members,
        "git_sha": sha.strip(),
    }
    if forecast and a.forcing == "era5land":
        # which ERA5-Land side and statics this run read (#54): digests from each cycle's record
        meta["reference_statics_root"] = str(ds.reference_statics_root)
        meta["era5land_sides"] = {
            f"{c}/{cycle}": json.loads((paths.root / c / cycle / "cycle.json").read_text())[
                "era5land"
            ]["file_sha256"]
            for c in split.cities
            for cycle in split.years
        }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
