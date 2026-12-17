"""Patches of a forecast cycle read from the store's forecast variant (issue #52).

The same `PatchDataset`/`EvaluationDataset` read both sides, so the evaluation sample,
positions and scoring are the same on every axis (ADR 0017, amendment of 2026-11-11).
Synthetic store: one city, one cycle issued 2026-09-04 12 UTC, laid out as
`ingest_forecast_cycles.py` writes it.
"""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

from src.era5land.evaluation import EvaluationDataset
from src.era5land.forcing import conditioning_names
from src.era5land.sampling import forecast_split
from src.era5land.statics import SOURCES
from src.era5land.target_store import NODATA, SCALE, SVF_FILE, day_file
from tests.unit.test_era5land_sampling import TRANSFORM, roof_of

ISSUE = dt.datetime(2026, 9, 4, 12)
H, W, PATCH, CORE = 32, 48, 16, 8
T2_AT = conditioning_names().index("t2m_c_+0h")
T2_BEFORE = conditioning_names().index("t2m_c_-3h")


def target_value(stamp, rows, cols):
    """The lead in the units, the position in the hundredths."""
    lead = (stamp - pd.Timestamp(ISSUE)) / pd.Timedelta("1h")
    return lead + 0.01 * ((rows + 3 * cols) % 40)


def write_met(path, issue, offset):
    """T2 (K) = 273.15 + `offset` + lead + (lon − 14.146) × 1000: a value names its run, its
    hour, and how far east it was read (the grid spans lon 14.1467-14.1484)."""
    times = pd.date_range(issue, periods=49, freq="h")
    lat, lon = np.array([40.93, 40.95]), np.array([14.146, 14.149])
    lead = np.arange(49.0)[:, None, None]
    t2 = 273.15 + offset + lead + (lon[None, None, :] - 14.146) * 1000 + 0 * lat[None, :, None]
    shape = t2.shape
    previous = issue - dt.timedelta(days=1)
    fields = dict(T2=t2, RH=np.full(shape, 50.0), PSURF=np.full(shape, 101000.0))
    fields |= dict(SWDOWN=np.full(shape, 500.0), LWDOWN=np.full(shape, 350.0))
    fields |= dict(U10=np.full(shape, 3.0), V10=np.full(shape, 4.0), UHI_CYCLE=np.zeros(shape))
    xr.Dataset(
        {k: (("time", "lat", "lon"), v) for k, v in fields.items()},
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={
            "stitched_previous_cycle": (
                f"<forecast archive>/data/rg_wrfita_d03-{previous:%Y%m%d%H%M}_1200UTC.nc"
            ),
            "instantaneous_fields_time": "mean of t-1h and t, matching hour-ending radiation",
        },
    ).to_netcdf(path)


@pytest.fixture(params=[True, False], ids=["with_previous", "without_previous"])
def store(tmp_path, request):
    city = tmp_path / "NAPOLI"
    cycle = city / f"{ISSUE:%Y%m%d%H}"
    cycle.mkdir(parents=True)
    profile = dict(
        driver="GTiff", width=W, height=H, crs="EPSG:32633", transform=TRANSFORM, nodata=NODATA
    )
    rows, cols = np.mgrid[0:H, 0:W]
    with rasterio.open(
        city / "statics.tif",
        "w",
        **profile | dict(dtype="float32", count=len(SOURCES), nodata=None),
    ) as dst:
        for b, (name, _) in enumerate(SOURCES, start=1):
            band = np.where(cols % 2 == 0, 2.0, 3.0) if name == "landuse" else b + rows
            dst.write(band.astype("float32"), b)
            dst.set_band_description(b, name)
    stamps = pd.date_range(ISSUE, periods=49, freq="h")
    roof = roof_of(H, W)
    for day in sorted({s.date() for s in stamps}):
        data = np.full((24, H, W), NODATA, dtype="int16")
        for s in stamps[stamps.date == day]:
            band = np.round(target_value(s, rows, cols) / SCALE).astype("int16")
            band[roof] = NODATA
            data[s.hour] = band
        with rasterio.open(
            cycle / day_file(day), "w", **profile | dict(dtype="int16", count=24)
        ) as d:
            d.write(data)
            d.scales = [SCALE] * 24
    with rasterio.open(
        cycle / SVF_FILE, "w", **profile | dict(dtype="float32", count=1, nodata=None)
    ) as dst:
        dst.write(np.full((1, H, W), 0.5, dtype="float32"))
    write_met(cycle / "met.nc", ISSUE, 0.0)
    if request.param:
        write_met(cycle / "met_previous.nc", ISSUE - dt.timedelta(days=1), 100.0)
    (cycle / "cycle.json").write_text(json.dumps({"issue_time": f"{ISSUE:%Y-%m-%d %H}"}))
    return tmp_path, request.param


def evaluation(root, k=2):
    return EvaluationDataset(root, forecast_split(["Napoli"], [ISSUE]), k=k, patch=PATCH, core=CORE)


def test_every_lead_of_the_cycle_is_in_the_evaluation_sample(store):
    root, _ = store
    ds = evaluation(root)
    assert len(ds) == 49 * 2
    samples = [ds[i] for i in range(len(ds))]
    leads = [s["lead"] for s in samples]
    assert leads == [lead for lead in range(49) for _ in range(2)]
    assert samples[0]["time"] == "2026-09-04T12:00:00"
    assert samples[-1]["time"] == "2026-09-06T12:00:00"
    assert all(s["cycle"] == "2026-09-04T12:00:00" for s in samples)


def test_a_sample_reads_its_target_from_the_file_of_its_date(store):
    root, _ = store
    ds = evaluation(root)
    for i in (0, 25, 97):  # leads 0 (09-04), 12 (09-05 00 UTC), 48 (09-06 12 UTC)
        s = ds[i]
        r, c = s["origin"]
        rows, cols = np.mgrid[r : r + PATCH, c : c + PATCH]
        expected = target_value(pd.Timestamp(s["time"]), rows, cols)
        valid = s["valid"][0]
        np.testing.assert_allclose(s["target"][0][valid], expected[valid], atol=SCALE / 2)


def test_the_conditioning_is_read_over_the_patch_core(store):
    root, has_previous = store
    ds = evaluation(root)
    for i in range(0, len(ds), 7):
        s = ds[i]
        assert s["conditioning"].shape == (len(conditioning_names()),)
        # the T2 at t, minus the lead, is the eastward term of the core's mean longitude
        east = s["conditioning"][T2_AT] - s["lead"]
        assert 0.6 <= east <= 2.5
    # two patches of one hour at different columns see different forcing
    a, b = ds[0], ds[1]
    if a["origin"][1] != b["origin"][1]:
        assert a["conditioning"][T2_AT] != b["conditioning"][T2_AT]
    # at lead 0, t-3 comes from the previous run (offset 100, its lead 21) or repeats lead 0
    expected = 100.0 + 21.0 if has_previous else 0.0
    assert ds[0]["conditioning"][T2_BEFORE] - expected == pytest.approx(
        ds[0]["conditioning"][T2_AT], abs=0.1
    )


def test_hours_that_used_the_fallback_are_flagged_degraded(store):
    root, has_previous = store
    ds = evaluation(root, k=1)
    degraded = [ds[i]["degraded"] for i in range(len(ds))]
    if has_previous:
        assert not any(degraded)
    else:  # the first date's hours, 12-23 UTC on 09-04
        assert degraded == [lead < 12 for lead in range(49)]


def test_reading_an_agreed_cycle_is_refused_until_the_confirmatory_run():
    """ADR 0017, third amendment of 2026-11-11 (no peeking): no dataset reads an agreed
    cycle unless the caller declares the confirmatory run; development cycles are free."""
    from datetime import datetime

    from src.era5land.forecast_cycles import AgreedCycleError

    agreed, development = datetime(2026, 8, 8, 12), datetime(2026, 8, 7, 12)
    with pytest.raises(AgreedCycleError, match="2026-08-08 12"):
        forecast_split(["Bari"], [development, agreed])
    assert forecast_split(["Bari"], [development]).years == ("2026080712",)
    assert forecast_split(["Bari"], [agreed], confirmatory=True).years == ("2026080812",)


def test_an_issue_time_with_a_time_zone_is_refused_rather_than_let_past_the_guard():
    """An aware datetime never equals the naive agreed ones, so it would slip through."""
    from datetime import datetime, timezone

    with pytest.raises(ValueError, match="time zone"):
        forecast_split(["Bari"], [datetime(2026, 8, 8, 12, tzinfo=timezone.utc)])
