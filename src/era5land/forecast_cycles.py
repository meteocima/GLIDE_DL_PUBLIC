"""Checks on the forecast cycles the reference's author runs with the aligned chain.

A cycle supports the forcing and new-city axes (ADR 0017, 0018) only if it was solved by
the training chain's code on its own aligned, stitched forcing (the checks of
`docs/research/era5land_reference.md` §11). A cycle is named by its issue time; where its
files live is `layout.forecast_cycle_paths`.
"""

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

from src.era5land.layout import FORECAST_RUN_HOURS, TRAINING_CHAIN_COMMIT, forecast_cycle_paths
from src.era5land.shadows import (
    TRAINING_CHAIN_TILES,
    tile_cuts,
    tiles_from_metfiles,
    training_chain_split,
)
from src.utils.cee_protocol import reference_city

# The five 12 UTC cycles agreed with the reference's author on 2026-10-26, the same for every
# city, drawn by a rule blind to the weather (ADR 0018).
# 2026-08-04 was deleted from the archive on 2026-11-11 and re-run on 2026-11-26 with the same
# chain; 2026-09-06 was added as a margin, the only cycle on disk that shares no date with the
# others and was never scored (ADR 0017, amendment of 2026-12-01).
AGREED_CYCLES = [
    datetime(2026, m, d, 12) for m, d in ((8, 4), (8, 8), (8, 11), (8, 28), (9, 1), (9, 6))
]
# METs used as history although not stitched to their own previous run, whose WRF no longer
# exists: the 12 UTC step is dropped (48 steps from 13 UTC) and UHI_CYCLE differs by up to
# 0.80 K at night in the hours read (ADR 0017, amendment of 2026-12-01).
DECLARED_UNSTITCHED = {datetime(2026, 8, 3, 12)}
# The city factor s of the old wind rule, one row per MET (city, period), tabulated by the
# reference's author under the forecast root (mail of 2026-11-26; ADR 0017, amendment of
# 2026-12-01): a MET rewritten on 2026-11-17 was run with s x (U10_ORIGINAL, V10_ORIGINAL).
# The rows of the unstitched 2026-08-03 METs are in a table of their own.
WIND_SCALE_TABLES = (
    Path("wind_tables") / "wind_scale_26oct.csv",
    Path("wind_tables") / "wind_scale_20260803.csv",
)


class MissingWindScale(ValueError):
    """A rewritten MET whose s is not in the tables: the run's wind cannot be rebuilt."""


def wind_scales(tables) -> dict:
    """`{(city, period): s}` from every table; a missing table raises, and so does a MET
    given two different factors."""
    scales = {}
    for table in tables:
        with open(table) as f:  # FileNotFoundError: never read a rewritten MET without it
            for r in csv.DictReader(f):
                key, s = (r["city"], r["period"]), float(r["scale_26oct"])
                if scales.setdefault(key, s) != s:
                    raise ValueError(f"{key[0]} {key[1]}: two wind scales ({scales[key]}, {s})")
    return scales


def run_wind(met: xr.Dataset, city: str, period: str, scales: dict) -> xr.Dataset:
    """The MET with the wind its run read. A MET rewritten on 2026-11-17 carries
    U10_ORIGINAL/V10_ORIGINAL: its U10/V10 (a potential wind) become s x the originals, its
    WIND10M their norm, and the originals are dropped. Any other MET is returned as it is."""
    if "U10_ORIGINAL" not in met:
        return met
    if (city, period) not in scales:
        raise MissingWindScale(f"no wind scale for {city} {period} in the author's tables")
    s = scales[(city, period)]
    out = met.drop_vars(["U10_ORIGINAL", "V10_ORIGINAL"])
    out["U10"] = s * met.U10_ORIGINAL
    out["V10"] = s * met.V10_ORIGINAL
    if "WIND10M" in met:
        out["WIND10M"] = np.hypot(out.U10, out.V10)
    out.attrs["wind_scale_26oct"] = s
    return out


MIN_CYCLES = 5  # ADR 0017's minimum for an axis to be tested rather than described
# Uncommitted patches on top of it, read and judged not to change the physics; any other
# dirty tree fails. f8569a3a4f18 (2026-10-26): the solver reads the forcing file it was
# given instead of any MET in the folder, the cause of the Napoli/Roma metfile swap
# (src/preprocessor.py `ppr`, src/runtime.py `_precompute_hgt_dem`; research §11).
PHYSICS_NEUTRAL_PATCHES = {"f8569a3a4f18"}
# The FORECAST_UTCI commit that builds the METs with the three corrections (7e863a0: t-1h
# averaging, no fixed split, previous cycle stitched; 48db1e4 rerun context; research §11).
FORECAST_CHAIN_COMMIT = "7cb812ad18155226017d3bb04ee4431ed7509b23"
ALIGNED = "mean of t-1h and t, matching hour-ending radiation"  # the ERA5-Land forcing's value
VALUE_TOLERANCE = 0.01  # metfiles are written with 5 decimals; the swapped ones were off by 16+


class AgreedCycleError(ValueError):
    """An agreed cycle asked for before its confirmatory run (ADR 0017: no peeking)."""


def refuse_agreed(cycles, confirmatory: bool) -> None:
    """Raise `AgreedCycleError` if `cycles` holds an agreed one and the caller has not
    declared the confirmatory run (ADR 0017, third amendment of 2026-11-11)."""
    if aware := [c for c in cycles if c.tzinfo is not None]:
        raise ValueError(f"issue times {aware} carry a time zone: pass naive UTC")
    if confirmatory:
        return
    if agreed := sorted(c for c in cycles if c in AGREED_CYCLES):
        names = ", ".join(f"{c:%Y-%m-%d %H}" for c in agreed)
        raise AgreedCycleError(f"agreed cycles {names}: read only by the confirmatory run (#55)")


def cycle_dates(issue_time: datetime, hours: int = FORECAST_RUN_HOURS) -> list:
    """The UTC dates whose hours a cycle's leads 0..`hours` touch."""
    first, last = issue_time.date(), (issue_time + timedelta(hours=hours)).date()
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


def overlapping_cycles(cycles) -> list:
    """`[(earlier, later, shared dates)]` for every pair of `cycles` whose leads touch a
    common UTC date, issue times in order (a repeated issue time counts once). `evaluation.CityDays` keys the bootstrap's days
    by UTC date, so such cycles add into one block (issue #60, ADR 0017 clarification of
    2026-11-24): the confirmatory run refuses them."""
    cycles = sorted(set(cycles))
    out = []
    for i, a in enumerate(cycles):
        for b in cycles[i + 1 :]:
            if shared := sorted(set(cycle_dates(a)) & set(cycle_dates(b))):
                out.append((a, b, [f"{d:%Y-%m-%d}" for d in shared]))
    return out


@dataclass
class CycleCheck:
    city: str
    issue_time: datetime
    problems: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {
            "city": self.city,
            "issue_time": f"{self.issue_time:%Y-%m-%d %H}",
            "ok": self.ok,
            "problems": list(self.problems),
        }


def _metfile_problem(path: Path, met) -> str | None:
    """A metfile must hold its own MET's hours and one MET cell's values: the solver read
    another cycle's rows for five Napoli cycles and one Roma cycle on 2026-10-15
    (`era5land_reference.md` §11)."""
    rows = pd.read_csv(path, sep=r"\s+")
    stamps = pd.to_datetime(
        rows.iy.astype(str) + "-" + rows["id"].astype(str), format="%Y-%j"
    ) + pd.to_timedelta(rows.it, unit="h")
    times = pd.DatetimeIndex(met.time.values)
    if len(stamps) != len(times) or (stamps.values != times.values).any():
        return (
            f"{path.name}: hours {stamps.iloc[0]}..{stamps.iloc[-1]}, MET {times[0]}..{times[-1]}"
        )
    t2 = met.T2.values.reshape(len(times), -1) - 273.15
    sw = met.SWDOWN.values.reshape(len(times), -1)
    # per MET cell: worst hourly |ΔT2| (°C) plus worst hourly |ΔSW| (W m-2)
    t2_off = np.abs(t2 - rows.Td.values[:, None]).max(0)
    sw_off = np.abs(sw - rows.Kdn.values[:, None]).max(0)
    closest = (t2_off + sw_off).min()
    if closest > VALUE_TOLERANCE:
        return f"{path.name}: matches no cell of its MET (closest off by {closest:.3g})"
    # The wind the solver read (`Wind` = hypot(U10, V10) of the MET cell, research §4.4) must
    # still be the MET's: the archive's METs were rewritten with a corrected wind on
    # 2026-11-17, after the runs (docs/research/forecast_met_rewrite_20261117/).
    cell = int((t2_off + sw_off).argmin())
    wind = np.hypot(met.U10.values, met.V10.values).reshape(len(times), -1)[:, cell]
    wind_off = np.abs(wind - rows.Wind.values).max()
    if wind_off > VALUE_TOLERANCE:
        return (
            f"{path.name}: the solver read another wind than its MET's (off by {wind_off:.3g} m/s)"
        )
    return None


def met_problems(met, issue_time: datetime, allow_unstitched: bool = False) -> list:
    """The three corrections of FORECAST_UTCI 7e863a0, as the MET records them;
    `allow_unstitched` waives the stitching for a MET in `DECLARED_UNSTITCHED`."""
    problems = []
    stitched = str(met.attrs.get("stitched_previous_cycle", "none"))
    previous = issue_time - timedelta(days=1)
    if stitched.startswith("none"):
        if not (allow_unstitched and issue_time in DECLARED_UNSTITCHED):
            problems.append(
                "MET not stitched to the previous cycle: first-night UHI and start step biased"
            )
    elif f"rg_wrfita_d03-{previous:%Y%m%d%H%M}_" not in Path(stitched).name:
        problems.append(f"MET stitched to {Path(stitched).name}, not the {previous:%Y-%m-%d} cycle")
    if met.attrs.get("instantaneous_fields_time") != ALIGNED:
        problems.append("MET fields not averaged with t-1h: sun at t-30 min would not match")
    if {"SWDIFF", "SWDIR"} & set(met.data_vars):
        problems.append("MET carries SWDIFF/SWDIR: a fixed split instead of Reindl")
    return problems


def _provenance_problems(
    run_dir: Path, expected_commit: str, expected_forecast_commit: str
) -> list:
    """The solver must be the training chain's (the historical `fc` re-run's) commit, clean
    or with a physics-neutral patch, and the MET FORECAST_CHAIN_COMMIT's."""
    marker = run_dir / "complete.json"
    if not marker.exists():
        return [f"{marker}: missing, the run never completed"]
    done = json.loads(marker.read_text())
    problems = []
    commit = str(done.get("glide_sol_commit", ""))
    # A full hash must match in full; an abbreviated one (at least 7 characters) as a prefix.
    if not (len(commit) >= 7 and expected_commit.startswith(commit)):
        problems.append(f"solver commit {commit or 'unrecorded'}, training chain {expected_commit}")
    dirty = done.get("glide_sol_dirty")
    patch = Path(str(done.get("glide_sol_patch", ""))).stem.rsplit("_", 1)[-1]
    if dirty is not False and not (dirty is True and patch in PHYSICS_NEUTRAL_PATCHES):
        problems.append(
            f"solver tree dirty or unrecorded (patch {patch or 'none'}): the code is not the commit"
        )
    forecast = str(done.get("forecast_utci_commit", ""))
    if forecast != expected_forecast_commit:
        problems.append(
            f"MET built by FORECAST_UTCI {forecast or 'unrecorded'}, "
            f"not {expected_forecast_commit[:7]}"
        )
    return problems


def _output_problems(run_dir: Path, issue_time: datetime) -> list:
    """The daily UTCI files' bands, read from their descriptions, must be the cycle's hours."""
    hours = []
    for path in sorted(run_dir.glob("UTCI_*.tif")):
        with rasterio.open(path) as src:
            hours += [pd.Timestamp(d.removesuffix(" UTC")) for d in src.descriptions]
    expected = pd.date_range(issue_time, periods=FORECAST_RUN_HOURS + 1, freq="h")
    if hours != list(expected):
        first, last = (hours[0], hours[-1]) if hours else ("none", "none")
        return [
            f"UTCI bands cover {len(hours)} hours {first}..{last}, "
            f"the cycle {len(expected)} hours {expected[0]}..{expected[-1]}"
        ]
    return []


def _tiling_problems(dsm: Path, metfiles_dir: Path) -> list:
    """The run's tiles, from its metfile names, must be cut where the training chain cuts
    this domain (`shadows.training_chain_split`), so the tile seams are the target's. The
    domain is the shape of the city's Building_DSM.tif, as GLIDE-SOL reads it."""
    if not dsm.exists():
        return [f"{dsm}: missing, the domain to tile is unknown"]
    with rasterio.open(dsm) as src:
        shape = src.shape
    try:
        tiles = tiles_from_metfiles(metfiles_dir, shape)
    except ValueError as error:
        return [str(error)]
    rows, cols = tile_cuts(tiles)
    expected = training_chain_split(shape)
    if (rows, cols) != expected:
        return [
            f"tile cuts at rows {rows}, cols {cols}; the training chain's {TRAINING_CHAIN_TILES} "
            f"tiles cut at rows {expected[0]}, cols {expected[1]}: seams differ from the target's"
        ]
    return []


def check_cycle(
    root: Path,
    city: str,
    issue_time: datetime,
    expected_commit: str = TRAINING_CHAIN_COMMIT,
    expected_forecast_commit: str = FORECAST_CHAIN_COMMIT,
    wind_tables: list | None = None,
) -> CycleCheck:
    """Every reason this cycle cannot be used; none means it can. A MET rewritten on
    2026-11-17 is checked with the wind its run read (`run_wind`, s from `wind_tables`,
    default `WIND_SCALE_TABLES` under `root`)."""
    check = CycleCheck(city, issue_time)
    paths = forecast_cycle_paths(root, city, issue_time)
    check.problems += _provenance_problems(paths.run_dir, expected_commit, expected_forecast_commit)
    check.problems += _output_problems(paths.run_dir, issue_time)
    if not paths.met.exists():
        check.problems.append(f"{paths.met}: missing, the cycle's forcing was never built")
        return check
    met = xr.load_dataset(paths.met)  # ~511 kB each (`ls -l` 2026-10-26); loading closes it
    check.problems += met_problems(met, issue_time)
    if "U10_ORIGINAL" in met:  # rewritten on 2026-11-17: rebuild the run's wind first
        tables = wind_tables or [Path(root) / t for t in WIND_SCALE_TABLES]
        try:
            met = run_wind(met, city, paths.run_dir.name, wind_scales(tables))
        except (MissingWindScale, FileNotFoundError) as e:
            check.problems.append(f"no wind scale for this rewritten MET: {e}")
    metfiles = sorted(paths.metfiles.glob("metfile_*.txt"))
    if not metfiles:
        check.problems.append(f"no metfile in {paths.metfiles}: the solver's forcing is unchecked")
    if metfiles:
        check.problems += _tiling_problems(paths.dsm, paths.metfiles)
    for path in metfiles:
        problem = _metfile_problem(path, met)
        if problem:
            check.problems.append(problem)
    return check


def qualifying_cities(checks: list, cycles: list, min_cycles: int) -> dict:
    """The cities that enter each axis: at least `min_cycles` clean cycles among the agreed
    `cycles` (a cycle outside the list never counts, so none can be picked after the fact).
    `forcing` holds the reference cities, training and held-out (ADR 0017's forcing axis);
    `new_city` every other city (ADR 0018). Any spelling of a reference city counts as it."""
    agreed = set(cycles)
    clean = {}
    for c in checks:
        if c.issue_time in agreed and c.ok:
            clean.setdefault(c.city, set()).add(c.issue_time)
    passing = sorted(city for city, done in clean.items() if len(done) >= min_cycles)
    return {
        "forcing": [c for c in passing if reference_city(c)],
        "new_city": [c for c in passing if not reference_city(c)],
    }
