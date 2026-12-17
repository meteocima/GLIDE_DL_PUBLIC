"""WRF-Italy forecast cycles ingested into the store's forecast variant (issue #52).

The cycles enter the layout of ADR 0015, so `PatchDataset`/`EvaluationDataset`, the
evaluation positions and the scoring are the same on every axis (ADR 0017, amendment of
2026-11-11). Under `layout.forecast_store_paths().root`:

    {CITY}/statics.tif                  `build_forecast_statics`: height from the MET
    {CITY}/{YYYYMMDDHH}/UTCI_{date}.tif one per UTC date, 24 bands, NODATA outside the cycle
    {CITY}/{YYYYMMDDHH}/SVF.tif         the run's SVF_static, exact
    {CITY}/{YYYYMMDDHH}/met.nc          the cycle's MET
    {CITY}/{YYYYMMDDHH}/met_previous.nc the previous cycle's MET the history comes from, if any
    {CITY}/{YYYYMMDDHH}/cycle.json      provenance, completeness, finiteness, transcode check
    {CITY}/{YYYYMMDDHH}/era5land.nc     reference cities: the ERA5-Land side (#54,
                                        `ingest_era5land_side`), its record under "era5land"

The agreed cycles are refused unless asked for (`allow_agreed`): before the confirmatory
run they get completeness and finiteness checks only, and that run belongs to #55. Until
then only `DEVELOPMENT_CYCLES` are ingested.
"""

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

from src.era5land.cycle_forcing import (
    ERA5LAND_FILE,
    ERA5LAND_TARGET,
    HOUR,
    MET_FILE,
    PREVIOUS_MET_FILE,
    CycleHours,
    assemble_cycle,
    cycle_dir_name,
    history_start,
)
from src.era5land.digests import file_sha256
from src.era5land.forecast_cycles import (  # noqa: F401 (re-exported)
    WIND_SCALE_TABLES,
    AgreedCycleError,
    MissingWindScale,
    check_cycle,
    refuse_agreed,
    run_wind,
    wind_scales,
)
from src.era5land.forecast_height import build_forecast_statics, met_hgt_digest
from src.era5land.layout import (
    ERA5LAND_2026_ROOT,
    FORECAST_ROOT,
    FORECAST_RUN_HOURS,
    era5land_2026_paths,
    forecast_cycle_paths,
    forecast_store_paths,
    store_paths,
)
from src.era5land.sampling import CONDITIONING_CORE, ERA5LAND_STATICS_VARIANT, store_city
from src.era5land.statics import statics_memmap
from src.era5land.target_store import (
    HOURS,
    NODATA,
    REFERENCE_NODATA,
    SCALE,
    SVF_FILE,
    TOLERANCE,
    day_file,
    day_of_file,
    transcode_partial_day,
    transcode_svf,
)
from src.utils.cee_protocol import reference_city

PATCH = 256  # the evaluation patch, whose core the finiteness check conditions on
# The cycles the chain is developed and tested on: never agreed, so looking is allowed
# (ADR 0017, amendment of 2026-11-11). 08-07 in all 12 cities, 09-03/04/05 in the 8
# reference cities (#44 resolution).
DEVELOPMENT_CYCLES = [datetime(2026, m, d, 12) for m, d in ((8, 7), (9, 3), (9, 4), (9, 5))]


def _copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    shutil.copy2(src, dst.with_name(dst.name + ".partial"))
    os.replace(dst.with_name(dst.name + ".partial"), dst)


def _write_met(met: xr.Dataset, src: Path, dst: Path) -> None:
    """The MET as its run read it: copied byte for byte unless its wind had to be rebuilt
    (`run_wind`), then written. Skipped if already stored."""
    if dst.exists():
        return
    if "wind_scale_26oct" not in met.attrs:
        _copy(src, dst)
        return
    met.to_netcdf(dst.with_name(dst.name + ".partial"))
    os.replace(dst.with_name(dst.name + ".partial"), dst)


def _period_of_met(path: Path) -> str:
    """`MET_{City}_{period}.nc` -> its period `{start}__{end}`."""
    return path.stem.split("_", 2)[2]


def _issue_of_met(path: Path) -> datetime:
    """`MET_{City}_{YYYY_MM_DD_HH}__{...}.nc` -> its issue time."""
    return datetime.strptime(path.stem.split("__")[0][-13:], "%Y_%m_%d_%H")


def _earlier_cycles(met: Path, issue: datetime) -> dict:
    """The METs beside `met` issued before it, by issue time: the candidates for its
    history (`assemble_cycle` reads only the one it chooses)."""
    city = met.name.split("_")[1]
    found = {_issue_of_met(p): p for p in met.parent.glob(f"MET_{city}_*.nc")}
    return {t: p for t, p in found.items() if t < issue}


def _statics(city_dir: Path, inputs: Path, met: Path) -> Path:
    """The city's statics, built from the first cycle ingested; any later cycle must carry
    the same MET height, or its height channel would not be the one stored."""
    statics = city_dir / "statics.tif"
    if not statics.exists():
        build_forecast_statics(inputs, met, statics)
    with rasterio.open(statics) as src:
        stored = src.tags().get("MET_HGT_SHA256")
    if stored != met_hgt_digest(met):
        raise ValueError(f"{met}: its HGT differs from the one in {statics} ({stored})")
    statics_memmap(statics)  # the cache the dataset maps, built here once
    return statics


def _transcode_mismatches(ref_path: Path, stored_path: Path, roof: np.ndarray) -> list:
    """Every hour of the run's day file, checked in the stored one: roof mask, values within
    the quantization, and NODATA on the hours outside the cycle."""
    problems = []
    with rasterio.open(ref_path) as ref, rasterio.open(stored_path) as out:
        hours = [int(d[11:13]) for d in ref.descriptions]
        for band, hour in enumerate(hours, start=1):
            expected, stored = ref.read(band), out.read(hour + 1)
            if not ((stored == NODATA) == roof).all():
                problems.append(f"{stored_path.name} {hour:02d} UTC: roof mask differs")
            if not (np.abs(stored[~roof] * SCALE - expected[~roof]) <= TOLERANCE).all():
                problems.append(f"{stored_path.name} {hour:02d} UTC: values differ")
            if (expected[roof] > REFERENCE_NODATA + 0.5).any():
                problems.append(f"{ref_path.name} {hour:02d} UTC: values on roofs")
        for hour in sorted(set(range(HOURS)) - set(hours)):
            if not (out.read(hour + 1) == NODATA).all():
                problems.append(f"{stored_path.name} {hour:02d} UTC: data outside the cycle")
    return problems


def ingest_cycle(
    city: str,
    issue_time: datetime,
    forecast_root: Path = FORECAST_ROOT,
    store_root: Path | None = None,
    allow_agreed: bool = False,
    wind_tables: list | None = None,
) -> dict:
    """Ingest one cycle of `city` (the archive's spelling: `Trento`, `Venezia`) and return
    the record written to its `cycle.json`. Rerunning skips the files already complete.
    METs rewritten on 2026-11-17 are stored with the wind their runs read, s x U10_ORIGINAL,
    s from `wind_tables` (default the reference author's, `forecast_cycles.WIND_SCALE_TABLES`
    under `forecast_root`; ADR 0017, amendment of 2026-12-01). `cycle.json` gives the
    archive files' digests and, as `stored_*`, those of the files the store holds.
    `issue_time` is naive UTC, as the archive's names are: an aware one is refused, since it
    would never compare equal to an agreed cycle."""
    refuse_agreed([issue_time], confirmatory=allow_agreed)
    t0 = time.time()
    store_root = Path(store_root or forecast_store_paths().root)
    paths = forecast_cycle_paths(forecast_root, city, issue_time)
    city_dir = store_root / store_city(city)
    cycle_dir = city_dir / cycle_dir_name(issue_time)
    cycle_dir.mkdir(parents=True, exist_ok=True)

    tables = [Path(t) for t in (wind_tables or [forecast_root / t for t in WIND_SCALE_TABLES])]
    scales = {}

    def as_run(path: Path) -> xr.Dataset:
        """The MET at `path` with the wind its run read (`run_wind`)."""
        ds = xr.load_dataset(path)
        if "U10_ORIGINAL" in ds and not scales:
            scales.update(wind_scales(tables))
        return run_wind(ds, city, _period_of_met(path), scales)

    met = as_run(paths.met)
    check = check_cycle(forecast_root, city, issue_time, wind_tables=tables)
    statics = _statics(city_dir, paths.dsm.parent, paths.met)

    candidates, history_mets, unscaled = _earlier_cycles(paths.met, issue_time), {}, set()
    for issue, path in candidates.items():
        try:
            history_mets[issue] = as_run(path)
        except MissingWindScale:  # refused below only if it is the one the history comes from
            history_mets[issue], unscaled = xr.load_dataset(path), unscaled | {issue}
    series = assemble_cycle(met, list(history_mets.values()))
    if series.previous_issue in unscaled:
        raise MissingWindScale(
            f"no wind scale for the history's MET {candidates[series.previous_issue].name}"
        )
    previous = None if series.previous_issue is None else candidates[series.previous_issue]
    _write_met(met, paths.met, cycle_dir / MET_FILE)
    if previous is not None:
        _write_met(history_mets[series.previous_issue], previous, cycle_dir / PREVIOUS_MET_FILE)

    run_days = sorted(paths.run_dir.glob("UTCI_*.tif"))
    written = sum(transcode_partial_day(src, cycle_dir / src.name) for src in run_days)
    buildings = paths.dsm.parent / "Buildings.tif"
    written += transcode_svf(paths.run_dir / "SVF_static.tif", cycle_dir / SVF_FILE, buildings)
    with rasterio.open(buildings) as b:
        roof = b.read(1, masked=False) > 0
        transform, crs, shape = b.transform, b.crs, b.shape
    mismatches = [
        p for src in run_days for p in _transcode_mismatches(src, cycle_dir / src.name, roof)
    ]

    stamps = []
    for src in run_days:
        with rasterio.open(src) as ref:
            stamps += [pd.Timestamp(d.removesuffix(" UTC")) for d in ref.descriptions]
    leads = [int((s - pd.Timestamp(issue_time)) / pd.Timedelta("1h")) for s in stamps]
    hours = CycleHours(cycle_dir, transform, crs, patch=PATCH, core=CONDITIONING_CORE)
    centre = ((shape[0] - PATCH) // 2, (shape[1] - PATCH) // 2)
    finite = {
        "statics": bool(np.isfinite(statics_memmap(statics)).all()),
        "met": all(bool(np.isfinite(v.values).all()) for v in series.ds.data_vars.values()),
        "conditioning_at_centre": all(
            bool(np.isfinite(hours.vector(k, centre)).all()) for k in range(len(hours.times))
        ),
    }  # targets: `transcode_partial_day` refuses a non-finite value off the roofs
    n_leads = FORECAST_RUN_HOURS + 1
    complete = leads == list(range(n_leads)) and len(hours.times) == n_leads
    degraded = [int(series.lead[t]) for t in hours.rows if series.degraded[t]]
    previous_issue = series.previous_issue

    record = {
        "city": store_city(city),
        "issue_time": f"{issue_time:%Y-%m-%d %H}",
        "previous_issue": None if previous_issue is None else f"{previous_issue:%Y-%m-%d %H}",
        "degraded": bool(degraded),
        "degraded_leads": degraded,
        "leads": leads,
        "complete": complete,
        "finite": all(finite.values()),
        "finite_by_input": finite,
        "check_problems": check.problems,
        "transcode_problems": mismatches,
        "ok": complete and all(finite.values()) and not check.problems and not mismatches,
        "written": int(written),
        "sources": {
            "met": str(paths.met),
            "met_sha256": file_sha256(paths.met),
            "previous_met": None if previous is None else str(previous),
            "previous_met_sha256": None if previous is None else file_sha256(previous),
            "stored_met_sha256": file_sha256(cycle_dir / MET_FILE),
            "stored_previous_met_sha256": None
            if previous is None
            else file_sha256(cycle_dir / PREVIOUS_MET_FILE),
            "run_dir": str(paths.run_dir),
            "statics": str(statics),
            "met_hgt_sha256": met_hgt_digest(paths.met),
        },
        "wind_scale": {
            "met": met.attrs.get("wind_scale_26oct"),
            "previous_met": None
            if previous is None
            else history_mets[series.previous_issue].attrs.get("wind_scale_26oct"),
            "tables_sha256": {str(t): file_sha256(t) for t in tables if t.exists()},
        },
        "seconds": round(time.time() - t0),
    }
    record_path = cycle_dir / "cycle.json"
    if record_path.exists() and "era5land" in (old := json.loads(record_path.read_text())):
        record["era5land"] = old["era5land"]  # the ERA5-Land side's record, not this run's
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def _require_training_wind(training_forcing: Path, *sources: xr.Dataset) -> None:
    """The ERA5-Land side must read the cell and the wind rule the targets were computed
    with: the archive's historical forcing was rewritten on 2026-11-17 with the potential
    wind (`docs/research/era5land_side/` §2), the store's copy was not."""
    with xr.open_dataset(training_forcing) as ref:
        cell = (ref.lat.values.tolist(), ref.lon.values.tolist())
        scale = ref.attrs.get("wind_z0_scale")
    for ds in sources:
        if ds.attrs.get("wind_z0_scale") != scale:
            raise ValueError(
                f"wind_z0_scale {ds.attrs.get('wind_z0_scale')} differs from the training "
                f"forcing's {scale} ({training_forcing})"
            )
        if (ds.lat.values.tolist(), ds.lon.values.tolist()) != cell:
            raise ValueError(f"ERA5-Land cell differs from the training forcing's {cell}")


def _require_paired_statics(reference: Path, wrf: Path) -> None:
    """Every band of the two statics but `hgt_minus_dem` must be identical: the ERA5-Land
    side reads `reference`, and the water strata and every other channel must pair."""
    with rasterio.open(reference) as a, rasterio.open(wrf) as b:
        if (a.crs, a.transform, a.shape, a.descriptions) != (
            b.crs,
            b.transform,
            b.shape,
            b.descriptions,
        ):
            raise ValueError(f"{reference} and {wrf} are not on the same grid and bands")
        for band, name in enumerate(a.descriptions, start=1):
            if name != "hgt_minus_dem" and not np.array_equal(
                a.read(band), b.read(band), equal_nan=True
            ):
                raise ValueError(f"{reference} and {wrf} differ in {name}")


def _store_era5land_targets(run_dir: Path, cycle_dir: Path) -> dict:
    """GLIDE-SOL forced by ERA5-Land on the cycle, stored as `ERA5LAND_UTCI_{date}.tif` beside
    the WRF run's day files, which must already be there: both sides score the same pixels,
    so the roof mask and the covered hours must be the WRF run's."""
    run_days = sorted(run_dir.glob("UTCI_*.tif"))
    if not run_days:
        raise FileNotFoundError(f"{run_dir}: no GLIDE-SOL run forced by ERA5-Land")
    wrf_days = sorted(p.name for p in cycle_dir.glob("UTCI_*.tif"))
    if [p.name for p in run_days] != wrf_days:
        raise ValueError(
            f"{run_dir}: days {[p.name for p in run_days]} are not the WRF run's {wrf_days}"
        )
    written, problems = 0, []
    for src in run_days:
        wrf_day = cycle_dir / src.name
        dst = cycle_dir / day_file(day_of_file(src.name), ERA5LAND_TARGET)
        written += transcode_partial_day(src, dst)
        with rasterio.open(dst) as e, rasterio.open(wrf_day) as w:
            if not np.array_equal(e.read() == NODATA, w.read() == NODATA):
                dst.unlink()
                raise ValueError(f"{src}: roof mask or hours differ from the WRF run's {wrf_day}")
        with rasterio.open(src) as ref:
            roof = ref.read(1) <= REFERENCE_NODATA + 0.5
        problems += _transcode_mismatches(src, dst, roof)
    return {
        "run_dir": str(run_dir),
        "days": [p.name for p in run_days],
        "written": int(written),
        "transcode_problems": problems,
    }


def ingest_era5land_side(
    city: str,
    issue_time: datetime,
    source_root: Path = ERA5LAND_2026_ROOT,
    store_root: Path | None = None,
    allow_agreed: bool = False,
    reference_root: Path | None = None,
) -> dict:
    """Store the ERA5-Land side of the forcing axis beside an ingested WRF cycle of a
    reference city (ADR 0017, third amendment of 2026-11-11; #54) and return its record,
    added to the cycle's `cycle.json` under `"era5land"`.

    `era5land.nc` holds every hour the conditioning reads: the hours before the issue time
    (`history_start`) from the city's continuous ERA5-Land series, always real, so this
    side is never degraded (user decision of 2026-11-23); leads 0..48 from the cycle's own
    file, whose UHI_CYCLE covers the WRF cycle's window. The cycle file must equal the
    continuous series on every other field: only UHI_CYCLE may differ.

    Against the training variant (`reference_root`, default the `fc` store) the source must
    use the training forcing's wind rule (`wind_z0_scale`) on the same cell, and the
    statics the ERA5-Land side reads must equal the WRF side's in every band but
    `hgt_minus_dem` (ADR 0017: the historical `fc` statics; `_require_paired_statics`)."""
    refuse_agreed([issue_time], confirmatory=allow_agreed)
    if reference_city(city) is None:
        raise ValueError(f"{city} is not a reference city: the forcing axis has no ERA5-Land side")
    store_root = Path(store_root or forecast_store_paths().root)
    cycle_dir = store_root / store_city(city) / cycle_dir_name(issue_time)
    record_path = cycle_dir / "cycle.json"
    if not record_path.exists():
        raise FileNotFoundError(f"{record_path}: ingest the WRF cycle first (`ingest_cycle`)")
    paths = era5land_2026_paths(source_root, store_city(city), issue_time)
    continuous, cycle = xr.load_dataset(paths.continuous), xr.load_dataset(paths.cycle)
    reference = Path(reference_root or store_paths(ERA5LAND_STATICS_VARIANT).root) / store_city(
        city
    )
    _require_training_wind(reference / "forcing.nc", continuous, cycle)
    _require_paired_statics(reference / "statics.tif", cycle_dir.parent / "statics.tif")

    issue = pd.Timestamp(issue_time)
    history = pd.date_range(history_start(issue), issue - HOUR, freq="h")
    leads = pd.date_range(issue, periods=FORECAST_RUN_HOURS + 1, freq="h")
    for name, ds, wanted in (("continuous", continuous, history), ("cycle", cycle, leads)):
        if len(missing := wanted.difference(pd.DatetimeIndex(ds.time.values))):
            raise ValueError(f"{name} file lacks hours {list(missing.strftime('%Y-%m-%d %H'))}")
    for name, values in cycle.data_vars.items():
        hours = {"time": leads} if "time" in values.dims else {}
        if name != "UHI_CYCLE" and not np.array_equal(
            values.sel(hours).values, continuous[name].sel(hours).values, equal_nan=True
        ):
            raise ValueError(f"{paths.cycle}: {name} differs from the continuous series")
    side = xr.concat(
        [continuous.sel(time=history), cycle.sel(time=leads)],
        dim="time",
        data_vars="minimal",
        coords="minimal",
    )
    if not all(bool(np.isfinite(v.values).all()) for v in side.data_vars.values()):
        raise ValueError(f"{city} {issue_time}: non-finite ERA5-Land forcing")
    targets = _store_era5land_targets(paths.run_dir, cycle_dir)  # checked before era5land.nc
    out = cycle_dir / ERA5LAND_FILE
    side.attrs |= {"history_from": str(paths.continuous), "leads_from": str(paths.cycle)}
    side.to_netcdf(out.with_name(out.name + ".partial"))
    os.replace(out.with_name(out.name + ".partial"), out)

    record = {
        "targets": targets,
        "continuous_file": str(paths.continuous),
        "continuous_file_sha256": file_sha256(paths.continuous),
        "cycle_file": str(paths.cycle),
        "cycle_file_sha256": file_sha256(paths.cycle),
        "history_hours": len(history),
        "file_sha256": file_sha256(out),
    }
    full = json.loads(record_path.read_text())
    full["era5land"] = record
    record_path.write_text(json.dumps(full, indent=2) + "\n")
    return record
