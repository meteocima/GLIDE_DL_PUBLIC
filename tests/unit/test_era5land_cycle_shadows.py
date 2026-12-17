"""Shadow codes for the forecast cycles' dates (issue #53)."""

import datetime as dt
import json

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from src.era5land.cycle_shadows import (
    cycle_dates,
    cycles_to_compute,
    plan_city_days,
    precompute_city_cycles,
)
from src.era5land.forecast_cycles import AgreedCycleError
from src.era5land.layout import forecast_cycle_paths, forecast_store_paths
from src.era5land.shadows import glide_sol_tiles
from src.era5land.target_store import HOURS, SCALE, day_file, write_day


def test_a_12_utc_cycle_needs_the_three_utc_dates_its_49_hours_touch():
    # leads 0..48 from 2026-08-07 12 UTC end at 2026-08-09 12 UTC
    assert cycle_dates(dt.datetime(2026, 8, 7, 12)) == [
        dt.date(2026, 8, 7),
        dt.date(2026, 8, 8),
        dt.date(2026, 8, 9),
    ]


def test_a_00_utc_cycle_ends_on_the_first_hour_of_its_third_date():
    assert cycle_dates(dt.datetime(2026, 9, 3, 0)) == [
        dt.date(2026, 9, 3),
        dt.date(2026, 9, 4),
        dt.date(2026, 9, 5),
    ]


# A city's archive as the reference's author left it on 2026-11-23: development and agreed
# cycles mixed, 08-10 without a GLIDE-SOL run of its own.
ARCHIVED = [dt.datetime(2026, m, d, 12) for m, d in ((8, 7), (8, 8), (8, 11), (9, 3), (9, 4))]


def test_by_default_only_the_development_cycles_the_city_has_are_computed():
    assert cycles_to_compute(ARCHIVED) == [
        dt.datetime(2026, 8, 7, 12),
        dt.datetime(2026, 9, 3, 12),
        dt.datetime(2026, 9, 4, 12),
    ]


def test_cycles_asked_for_but_not_archived_are_left_out():
    asked = [dt.datetime(2026, 9, 4, 12), dt.datetime(2026, 9, 5, 12)]
    assert cycles_to_compute(ARCHIVED, asked) == [dt.datetime(2026, 9, 4, 12)]


def test_an_agreed_cycle_asked_for_is_refused_unless_allowed():
    asked = [dt.datetime(2026, 8, 7, 12), dt.datetime(2026, 8, 8, 12)]
    with pytest.raises(AgreedCycleError):
        cycles_to_compute(ARCHIVED, asked)
    assert cycles_to_compute(ARCHIVED, asked, allow_agreed=True) == asked


def _tiles(row_cut):
    return glide_sol_tiles((40, 30), row_splits=[row_cut], col_splits=[15])


def test_a_date_shared_by_two_cycles_on_the_same_tiles_is_computed_once_for_both():
    a, b = dt.datetime(2026, 8, 7, 12), dt.datetime(2026, 8, 8, 12)
    plan = plan_city_days({a: _tiles(20), b: _tiles(20)})

    assert [(p.day, p.cycles) for p in plan] == [
        (dt.date(2026, 8, 7), (a,)),
        (dt.date(2026, 8, 8), (a, b)),
        (dt.date(2026, 8, 9), (a, b)),
        (dt.date(2026, 8, 10), (b,)),
    ]


def test_cycles_cut_on_different_tiles_never_share_a_computed_date():
    a, b = dt.datetime(2026, 8, 7, 12), dt.datetime(2026, 8, 8, 12)
    plan = plan_city_days({a: _tiles(20), b: _tiles(21)})

    assert sorted((p.day, p.cycles) for p in plan if p.day == dt.date(2026, 8, 8)) == [
        (dt.date(2026, 8, 8), (a,)),
        (dt.date(2026, 8, 8), (b,)),
    ]


# --- one city's cycles end to end, GLIDE-SOL's function replaced by a fake on the CPU ---

SHAPE = (40, 30)
PROFILE = {"crs": "EPSG:32632", "transform": from_origin(661651.0, 5110351.0, 3.0, 3.0)}
DEVELOPMENT = dt.datetime(2026, 8, 7, 12)
AGREED = dt.datetime(2026, 8, 8, 12)  # forecast_cycles.AGREED_CYCLES


class FakeShadow:
    """Shades the pixels with a building (dsm > 0), leaves the rest lit; counts its calls."""

    calls = 0

    def fn(self, dsm, vegdsm, vegdsm2, azimuth, altitude, scale, amax, bush, walls, aspect):
        FakeShadow.calls += 1
        lit = (dsm == 0).to(torch.float32)
        return torch.ones_like(lit), lit

    def tags(self):
        return {"glide_sol_commit": "fake"}


def _raster(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=SHAPE[0], width=SHAPE[1], count=1,
        dtype="float32", **PROFILE,
    ) as dst:  # fmt: skip
        dst.write(array.astype("float32"), 1)


def _forecast_city(root, city, cycles):
    """The archive's rasters (buildings on the left half) and each cycle's metfile names."""
    dsm = np.zeros(SHAPE)
    dsm[:, :15] = 10.0
    inputs = forecast_cycle_paths(root, city, cycles[0]).dsm.parent
    for name, array in {
        "Building_DSM": dsm, "DEM": np.zeros(SHAPE), "Trees": np.zeros(SHAPE),
        "Walls": np.zeros(SHAPE), "Aspect": np.zeros(SHAPE),
    }.items():  # fmt: skip
        _raster(inputs / f"{name}.tif", array)
    for issue in cycles:
        metfiles = forecast_cycle_paths(root, city, issue).metfiles
        metfiles.mkdir(parents=True)
        for core in ("0_20_0_30", "20_40_0_30"):
            (metfiles / f"metfile_{core}.txt").write_text("")


def _ingested_city(store_root, city_dir, cycle_targets):
    """The store's statics (landuse 1 everywhere) and the targets of the ingested cycles:
    30 °C on the lit right half, 25 °C on the shaded left half."""
    store = forecast_store_paths(store_root).root / city_dir
    _raster(store / "statics.tif", np.ones(SHAPE))
    with rasterio.open(store / "statics.tif", "r+") as dst:
        dst.set_band_description(1, "landuse")
    utci = np.full((HOURS, *SHAPE), round(30.0 / SCALE), dtype="int16")
    utci[:, :, :15] = round(25.0 / SCALE)
    for issue in cycle_targets:
        for day in cycle_dates(issue):
            write_day(store / f"{issue:%Y%m%d%H}" / day_file(day), utci, PROFILE)


def _run(tmp_path, cycles, cycle_targets, **kwargs):
    forecast_root, store_root = tmp_path / "archive", tmp_path / "store"
    _forecast_city(forecast_root, "Trento", cycles)
    _ingested_city(store_root, "TRENTO", cycle_targets)
    precompute_city_cycles(
        "Trento", cycles, shadow=FakeShadow(), forecast_root=forecast_root,
        store_root=store_root, device="cpu", **kwargs,
    )  # fmt: skip
    return forecast_store_paths(store_root).shadows / "TRENTO"


def test_an_agreed_cycle_is_refused_before_anything_is_read_or_written(tmp_path):
    # No peeking (ADR 0017, amendment of 2026-11-11): the agreed cycles belong to the
    # confirmatory run, so not even their metfile tiles are read before it.
    FakeShadow.calls = 0
    with pytest.raises(AgreedCycleError, match="2026-08-08"):
        _run(tmp_path, [DEVELOPMENT, AGREED], [DEVELOPMENT])
    assert FakeShadow.calls == 0
    assert not forecast_store_paths(tmp_path / "store").shadows.exists()


def test_every_cycle_gets_its_dates_shadow_codes_on_its_metfile_tiles(tmp_path):
    out = _run(tmp_path, [DEVELOPMENT, AGREED], [DEVELOPMENT], allow_agreed=True)

    for issue in (DEVELOPMENT, AGREED):
        for day in cycle_dates(issue):
            with rasterio.open(out / f"{issue:%Y%m%d%H}" / day_file(day, "SHADOW")) as f:
                codes = f.read()
                tags = f.tags()
            assert codes.shape == (HOURS, *SHAPE)
            assert (codes[0] == 0).all()  # 00 UTC: sun down
            assert (codes[12][:, 15:] == 3).all() and (
                codes[12][:, :15] == 2
            ).all()  # building shadow
            assert tags["tile_source"] == "metfiles"
            assert json.loads(tags["tiles"]) == [[0, 20, 0, 30], [20, 40, 0, 30]]


def test_each_cycle_records_the_sunlit_minus_shaded_gap_of_its_own_target(tmp_path):
    out = _run(tmp_path, [DEVELOPMENT], [DEVELOPMENT])

    record = json.loads((out / "2026080712" / "shadow_check.json").read_text())
    values = record["sunlit_minus_shaded_12utc_by_landuse"]
    assert sorted(values) == ["2026-08-07", "2026-08-08", "2026-08-09"]
    assert all(abs(v["land"] - 5.0) < 1e-6 for v in values.values())  # 30 - 25 °C


def test_a_rerun_computes_nothing_already_written(tmp_path):
    _run(tmp_path, [DEVELOPMENT], [DEVELOPMENT])
    FakeShadow.calls = 0
    precompute_city_cycles(
        "Trento", [DEVELOPMENT], shadow=FakeShadow(), forecast_root=tmp_path / "archive",
        store_root=tmp_path / "store", device="cpu",
    )  # fmt: skip
    assert FakeShadow.calls == 0
