"""The ERA5-Land side of the forcing axis (ADR 0017, third amendment of 2026-11-11; issue #54).

Andrea Zonato's ERA5-Land 2026 forcing, laid out as on the NAS: one continuous series per
city (2026-08-03 00 → 09-09 23 UTC) and one file per cycle (issue → +48 h) whose UHI_CYCLE
is computed on the WRF cycle's window. Synthetic here: T2 is a known function of the hour,
UHI_CYCLE says which file it came from.
"""

import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

from src.era5land.evaluation import EvaluationDataset, score_batch
from src.era5land.forcing import conditioning_names
from src.era5land.forecast_cycles import AGREED_CYCLES, AgreedCycleError
from src.era5land.forecast_store import ERA5LAND_FILE, ingest_era5land_side
from src.era5land.layout import era5land_2026_paths
from src.era5land.sampling import forecast_split
from src.era5land.statics import SOURCES, channel_names
from src.era5land.target_store import NODATA, SCALE, day_file, transcode_partial_day
from tests.unit import test_era5land_forecast_sampling as wrf
from tests.unit.test_era5land_forecast_sampling import store  # noqa: F401 (fixture)

ISSUE = datetime(2026, 8, 7, 12)
CONTINUOUS_UHI, CYCLE_UHI = 1.0, 7.0
WIND_SCALE = "1.2334800197729061"  # Trento's, in the training forcing and the 2026 files


def series(times, uhi):
    """One ERA5-Land cell; T2 (K) = 290 + hours since 2026-08-01 / 100."""
    clock = ((times - pd.Timestamp("2026-08-01")) / pd.Timedelta("1h")).to_numpy() / 100.0
    one = lambda v: np.asarray(v, dtype="float64").reshape(len(times), 1, 1)  # noqa: E731
    n = len(times)
    fields = dict(
        T2M=one(290.0 + clock),
        RH2M=one(np.full(n, 50.0)),
        PSFC=one(np.full(n, 95000.0)),
        SWDOWN=one(np.full(n, 400.0)),
        LWDOWN=one(np.full(n, 330.0)),
        U10M=one(np.full(n, 2.0)),
        V10M=one(np.full(n, 1.0)),
        UHI_CYCLE=one(np.full(n, uhi)),
    )
    ds = xr.Dataset(
        {k: (("time", "lat", "lon"), v) for k, v in fields.items()},
        coords={"time": times, "lat": [46.1], "lon": [11.1]},
    )
    ds["HGT"] = (("lat", "lon"), [[864.25]])  # time-invariant, as in Zonato's files
    ds.attrs["wind_z0_scale"] = WIND_SCALE
    return ds


def period(issue):
    return f"{issue:%Y_%m_%d_%H}__{issue + pd.Timedelta('48h'):%Y_%m_%d_%H}"


def write_run(run_dir, issue, value, roof=(0, 0)):
    """GLIDE-SOL's daily UTCI of one cycle, 4 × 4, `value` °C everywhere but one roof pixel."""
    run_dir.mkdir(parents=True, exist_ok=True)
    stamps = pd.date_range(issue, periods=49, freq="h")
    for day, hours in pd.Series(stamps).groupby(stamps.date):
        data = np.full((len(hours), 4, 4), value, dtype="float32")
        data[:, roof[0], roof[1]] = -9999.0
        profile = dict(driver="GTiff", width=4, height=4, count=len(hours), dtype="float32",
                       crs="EPSG:32633", transform=wrf.TRANSFORM)  # fmt: skip
        with rasterio.open(run_dir / f"UTCI_{day:%Y%m%d}.tif", "w", **profile) as dst:
            dst.write(data)
            for b, h in enumerate(hours, start=1):
                dst.set_band_description(b, f"{h:%Y-%m-%d %H}:00:00 UTC")


ERA5LAND_VALUE, WRF_VALUE = 30.0, 25.0


def write_source(root, city="TRENTO", issue=ISSUE, roof=(0, 0)):
    write_run(root / "runs" / city / period(issue), issue, ERA5LAND_VALUE, roof)
    d = root / f"{city}_for_solweig_fc"
    (d / "cycles").mkdir(parents=True)
    continuous = pd.date_range("2026-08-03", "2026-09-09 23:00", freq="h")
    series(continuous, CONTINUOUS_UHI).to_netcdf(era5land_2026_paths(root, city, issue).continuous)
    cycle = pd.date_range(issue, periods=49, freq="h")
    end = cycle[-1]
    name = f"era5-land_{city}_{issue:%Y_%m_%d_%H}__{end:%Y_%m_%d_%H}.nc"
    series(cycle, CYCLE_UHI).to_netcdf(d / "cycles" / name)
    return d / "cycles" / name


def write_statics(path, hgt=0.0):
    """A 4 × 4 statics.tif with the bands `statics.SOURCES` names; `hgt` shifts the height."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", width=4, height=4, count=len(SOURCES), dtype="float32")
    with rasterio.open(path, "w", **profile) as dst:
        for b, (name, _) in enumerate(SOURCES, start=1):
            dst.write(np.full((4, 4), b + (hgt if name == "hgt_minus_dem" else 0.0), "float32"), b)
            dst.set_band_description(b, name)


def ingested_wrf_cycle(store_root, city="TRENTO", issue=ISSUE):
    """What `ingest_cycle` leaves: the city's statics, the cycle's directory and its record."""
    write_statics(store_root / city / "statics.tif", hgt=50.0)
    d = store_root / city / f"{issue:%Y%m%d%H}"
    d.mkdir(parents=True)
    run = store_root.parent / "wrf_run"
    write_run(run, issue, WRF_VALUE)
    for src in sorted(run.glob("UTCI_*.tif")):
        transcode_partial_day(src, d / src.name)
    (d / "cycle.json").write_text(json.dumps({"city": city, "issue_time": f"{issue:%Y-%m-%d %H}"}))
    return d


def reference(root, city="TRENTO", scale=WIND_SCALE):
    """The training variant's city: its statics and its forcing (whose attrs carry the wind
    rule the targets were computed with)."""
    write_statics(root / city / "statics.tif")
    forcing = series(pd.date_range("2013-05-01", periods=4, freq="h"), 0.0)
    forcing.attrs["wind_z0_scale"] = scale
    forcing.to_netcdf(root / city / "forcing.nc")
    return root


def ingest(tmp_path, issue=ISSUE, city="Trento"):
    return ingest_era5land_side(
        city,
        issue,
        source_root=tmp_path / "src",
        store_root=tmp_path / "store",
        reference_root=tmp_path / "fc",
    )


def test_the_history_comes_from_the_continuous_series_and_the_leads_from_the_cycle_file(tmp_path):
    write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    cycle_dir = ingested_wrf_cycle(tmp_path / "store")
    ingest(tmp_path)
    ds = xr.load_dataset(cycle_dir / ERA5LAND_FILE)
    times = pd.DatetimeIndex(ds.time.values)
    # from 00 UTC of the first date (its day mean) to +48 h, every hour
    assert times[0] == pd.Timestamp("2026-08-07 00:00")
    assert times[-1] == pd.Timestamp("2026-08-09 12:00")
    assert len(times) == 12 + 49
    uhi = ds.UHI_CYCLE.values.ravel()
    assert (uhi[:12] == CONTINUOUS_UHI).all()  # 00-11 UTC: before the issue time
    assert (uhi[12:] == CYCLE_UHI).all()  # leads 0..48: the WRF cycle's UHI window
    # 2026-08-07 09 UTC is 153 h after 08-01
    assert float(ds.T2M.sel(time="2026-08-07 09:00").values.ravel()[0]) == pytest.approx(291.53)


def test_the_last_agreed_cycle_reads_its_history_past_the_first_series_end(tmp_path):
    """2026-09-06 needs 09-06 00-11 UTC, past the 09-03 end of the series first delivered;
    the series extended on 2026-12-14 to 09-09 covers it (<research notes>)."""
    issue = datetime(2026, 9, 6, 12)
    assert issue in AGREED_CYCLES
    write_source(tmp_path / "src", issue=issue)
    reference(tmp_path / "fc")
    cycle_dir = ingested_wrf_cycle(tmp_path / "store", issue=issue)
    ingest_era5land_side(
        "Trento",
        issue,
        source_root=tmp_path / "src",
        store_root=tmp_path / "store",
        reference_root=tmp_path / "fc",
        allow_agreed=True,
    )
    ds = xr.load_dataset(cycle_dir / ERA5LAND_FILE)
    times = pd.DatetimeIndex(ds.time.values)
    assert times[0] == pd.Timestamp("2026-09-06 00:00")
    assert (ds.UHI_CYCLE.values.ravel()[:12] == CONTINUOUS_UHI).all()


def test_the_record_names_and_digests_its_sources(tmp_path):
    cycle_file = write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    cycle_dir = ingested_wrf_cycle(tmp_path / "store")
    ingest(tmp_path)
    record = json.loads((cycle_dir / "cycle.json").read_text())
    assert record["issue_time"] == "2026-08-07 12"  # the WRF side's record is kept
    side = record["era5land"]
    assert side["cycle_file"] == str(cycle_file)
    assert len(side["cycle_file_sha256"]) == 64
    assert len(side["continuous_file_sha256"]) == 64
    assert side["history_hours"] == 12


def test_an_agreed_cycle_is_refused_before_anything_is_read(tmp_path):
    with pytest.raises(AgreedCycleError):
        ingest(tmp_path, issue=AGREED_CYCLES[0])


def test_a_new_city_has_no_era5land_side(tmp_path):
    with pytest.raises(ValueError, match="reference"):
        ingest(tmp_path, city="Bari")


def test_the_wrf_cycle_must_be_ingested_first(tmp_path):
    write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    with pytest.raises(FileNotFoundError, match="cycle.json"):
        ingest(tmp_path)


def test_a_cycle_file_disagreeing_with_the_continuous_series_beyond_uhi_is_refused(tmp_path):
    cycle_file = write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    ds = xr.load_dataset(cycle_file)
    ds["T2M"] = ds.T2M + 0.5
    ds.to_netcdf(cycle_file)
    ingested_wrf_cycle(tmp_path / "store")
    with pytest.raises(ValueError, match="T2M"):
        ingest(tmp_path)


def test_a_missing_history_hour_is_refused(tmp_path):
    write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    path = era5land_2026_paths(tmp_path / "src", "TRENTO", ISSUE).continuous
    ds = xr.load_dataset(path)
    ds.drop_sel(time=pd.Timestamp("2026-08-07 10:00")).to_netcdf(path)
    ingested_wrf_cycle(tmp_path / "store")
    with pytest.raises(ValueError, match="hours"):
        ingest(tmp_path)


def test_a_wind_rule_other_than_the_training_forcings_is_refused(tmp_path):
    """The archive's historical forcing was rewritten on 2026-11-17 with the potential wind;
    the targets, and the store's `forcing.nc`, have the earlier rule."""
    write_source(tmp_path / "src")
    reference(tmp_path / "fc", scale="1.310755002016469")
    ingested_wrf_cycle(tmp_path / "store")
    with pytest.raises(ValueError, match="wind_z0_scale"):
        ingest(tmp_path)


def test_statics_differing_beyond_the_height_channel_are_refused(tmp_path):
    """The ERA5-Land side reads the `fc` statics; only the height may differ from the WRF
    side's, or the water strata and every other channel would not pair."""
    write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    ingested_wrf_cycle(tmp_path / "store")
    with rasterio.open(tmp_path / "fc" / "TRENTO" / "statics.tif", "r+") as dst:
        landuse = [n for n, _ in SOURCES].index("landuse") + 1
        dst.write(np.full((4, 4), 3.0, "float32"), landuse)
    with pytest.raises(ValueError, match="landuse"):
        ingest(tmp_path)


# --- The ERA5-Land side read by the evaluation dataset (seam B) --------------------------
# The synthetic forecast store of test_era5land_forecast_sampling (Napoli, issued 2026-09-04
# 12 UTC, with and without the previous cycle), plus its ERA5-Land side and `fc` statics.

NAMES = conditioning_names()
HGT = [s[0] for s in SOURCES].index("hgt_minus_dem")  # band in statics.tif
HGT_CHANNEL = channel_names().index("hgt_minus_dem")  # channel in the sample
FC_HGT_SHIFT = 1000.0
METEO = [
    i
    for i, n in enumerate(NAMES)
    if not n.startswith(("sun_", "hours_since", "day_of_year")) and n != "sun_max_elevation_day"
]
ASTRONOMY = [i for i in range(len(NAMES)) if i not in METEO]


@pytest.fixture
def paired(store):  # noqa: F811
    root, has_previous = store
    issue = pd.Timestamp(wrf.ISSUE)
    hours = pd.date_range(issue.normalize(), issue + pd.Timedelta("48h"), freq="h")
    cycle_dir = root / "NAPOLI" / f"{wrf.ISSUE:%Y%m%d%H}"
    era = series(hours, CYCLE_UHI)
    era["UHI_CYCLE"] = era.UHI_CYCLE.where(era.time >= issue, CONTINUOUS_UHI)
    era.to_netcdf(cycle_dir / ERA5LAND_FILE)
    for wrf_day in sorted(cycle_dir.glob("UTCI_*.tif")):  # GLIDE-SOL forced by ERA5-Land
        with rasterio.open(wrf_day) as src:
            data, profile, scales = src.read(), src.profile, src.scales
        shifted = np.where(data == NODATA, NODATA, data + round(ERA5LAND_SHIFT / SCALE))
        name = day_file(pd.Timestamp(wrf_day.stem[-8:]).date(), "ERA5LAND_UTCI")
        with rasterio.open(cycle_dir / name, "w", **profile) as dst:
            dst.write(shifted.astype("int16"))
            dst.scales = scales
    fc = root / "fc"
    (fc / "NAPOLI").mkdir(parents=True)
    shutil.copy(root / "NAPOLI" / "statics.tif", fc / "NAPOLI" / "statics.tif")
    with rasterio.open(fc / "NAPOLI" / "statics.tif", "r+") as dst:
        dst.write(dst.read(HGT + 1) + FC_HGT_SHIFT, HGT + 1)
    split = forecast_split(["Napoli"], [wrf.ISSUE])
    kw = dict(k=2, patch=wrf.PATCH, core=wrf.CORE)
    return (
        EvaluationDataset(root, split, **kw),
        EvaluationDataset(root, split, forcing="era5land", reference_statics_root=fc, **kw),
        era,
    )


PAIRED_KEYS = ("city", "time", "origin", "lead", "degraded", "cycle", "patch_index")
ERA5LAND_SHIFT = 5.0  # °C: the ERA5-Land run's target above the WRF run's, in the fixture


def test_both_sides_read_the_same_positions_hours_and_pixels(paired):
    a, b, _ = paired
    assert len(a) == len(b)
    for i in range(len(a)):
        x, y = a[i], b[i]
        assert {k: x[k] for k in PAIRED_KEYS} == {k: y[k] for k in PAIRED_KEYS}
        for k in ("valid", "weight", "svf"):
            np.testing.assert_array_equal(x[k], y[k])


def test_each_side_reads_its_own_glide_sol_target(paired):
    """ADR 0017, amendment of 2026-12-01: the ERA5-Land side is scored against GLIDE-SOL
    forced by ERA5-Land, on the same pixels."""
    a, b, _ = paired
    for i in (0, 7, len(a) - 1):
        x, y = a[i], b[i]
        valid = x["valid"]
        np.testing.assert_allclose(
            y["target"][valid] - x["target"][valid], ERA5LAND_SHIFT, atol=1e-4
        )


def test_an_era5_land_side_without_its_targets_is_refused(paired, store):  # noqa: F811
    root, _ = store
    for f in (root / "NAPOLI" / f"{wrf.ISSUE:%Y%m%d%H}").glob("ERA5LAND_UTCI_*.tif"):
        f.unlink()
    split = forecast_split(["Napoli"], [wrf.ISSUE])
    with pytest.raises(FileNotFoundError, match="ERA5-Land"):
        EvaluationDataset(
            root, split, forcing="era5land", reference_statics_root=root / "fc",
            k=2, patch=wrf.PATCH, core=wrf.CORE,
        )  # fmt: skip


def test_the_statics_differ_only_in_the_height_channel_which_comes_from_fc(paired):
    a, b, _ = paired
    x, y = a[5], b[5]
    others = [c for c in range(x["static"].shape[0]) if c != HGT_CHANNEL]
    np.testing.assert_array_equal(x["static"][others], y["static"][others])
    np.testing.assert_allclose(y["static"][HGT_CHANNEL] - x["static"][HGT_CHANNEL], FC_HGT_SHIFT)


def test_the_meteorology_is_era5_lands_and_the_sun_the_wrf_cores(paired):
    a, b, era = paired
    for i in (0, 25, 97):  # leads 0, 12, 48
        x, y = a[i]["conditioning"], b[i]["conditioning"]
        np.testing.assert_array_equal(x[ASTRONOMY], y[ASTRONOMY])
        t = pd.Timestamp(b[i]["time"])
        for lag in (-3, 0):
            at = float(era.T2M.sel(time=t + pd.Timedelta(hours=lag)).values.ravel()[0]) - 273.15
            assert y[NAMES.index(f"t2m_c_{lag:+d}h")] == pytest.approx(at, abs=1e-4)
        assert y[NAMES.index("rc_wind_speed_+0h")] == pytest.approx(np.hypot(2.0, 1.0), abs=1e-5)
        assert y[NAMES.index("psfc_kpa_+0h")] == pytest.approx(95.0)
    # t-3 at lead 0 is 09 UTC, before the issue time: the continuous series' UHI
    assert b[0]["conditioning"][NAMES.index("uhi_cycle_-3h")] == CONTINUOUS_UHI
    assert b[0]["conditioning"][NAMES.index("uhi_cycle_+0h")] == CYCLE_UHI


def test_the_day_mean_follows_the_cycle_rule(paired):
    _, b, era = paired
    t2 = era.T2M.to_series().droplevel(["lat", "lon"]) - 273.15
    first = t2["2026-09-04"].mean()  # the whole first date, history included
    last24 = t2.iloc[-24:].mean()  # the last, incomplete date: leads 25..48
    day = NAMES.index("t2m_day_mean_c")
    assert b[0]["conditioning"][day] == pytest.approx(first, abs=1e-4)
    assert b[97]["conditioning"][day] == pytest.approx(last24, abs=1e-4)  # 09-06 12 UTC


def test_score_batch_puts_both_sides_in_the_same_strata(paired):
    a, b, _ = paired
    p, n = wrf.PATCH, len(a)

    def batch(ds):
        samples = [ds[i] for i in range(n)]
        out = {k: [s[k] for s in samples] for k in ("city", "time", "lead", "degraded")}
        out |= {k: np.stack([s[k] for s in samples]) for k in ("static", "target", "valid")}
        out |= {k: np.stack([s[k] for s in samples]) for k in ("weight", "conditioning", "svf")}
        out["origin"] = [np.array([s["origin"][0] for s in samples])]
        out["origin"].append(np.array([s["origin"][1] for s in samples]))
        return out

    mu = np.stack([np.full((n, 1, p, p), v) for v in (20.0, 21.0)])
    sigma, nu = np.ones_like(mu), np.array([5.0, 5.0])
    da = score_batch(batch(a), mu, sigma, nu, core_size=wrf.CORE)
    db = score_batch(batch(b), mu, sigma, nu, core_size=wrf.CORE)
    paired_keys = {k for k in da if k[0] != "hot"}
    assert paired_keys == {k for k in db if k[0] != "hot"}
    assert any(k[0] == "daytime|lead_00-24" for k in paired_keys)
    for key in paired_keys:
        assert da[key].dates() == db[key].dates()


def test_the_targets_are_glide_sol_forced_by_era5_land_stored_beside_the_wrf_ones(tmp_path):
    """ADR 0017, amendment of 2026-12-01: the ERA5-Land side's errors are scored against
    GLIDE-SOL forced by ERA5-Land, not against the WRF run."""
    write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    cycle_dir = ingested_wrf_cycle(tmp_path / "store")
    record = ingest(tmp_path)
    for day in ("20260807", "20260808", "20260809"):
        with (
            rasterio.open(cycle_dir / f"ERA5LAND_UTCI_{day}.tif") as era,
            rasterio.open(cycle_dir / f"UTCI_{day}.tif") as w,
        ):
            e, x = era.read(), w.read()
        np.testing.assert_array_equal(e == NODATA, x == NODATA)  # same roofs, same hours
        assert np.allclose(e[e != NODATA] * SCALE, ERA5LAND_VALUE)
    assert record["targets"]["run_dir"].endswith(f"runs/TRENTO/{period(ISSUE)}")
    assert record["targets"]["transcode_problems"] == []


def test_era5_land_targets_with_another_roof_mask_are_refused(tmp_path):
    """The two sides must score the same pixels."""
    write_source(tmp_path / "src", roof=(1, 1))
    reference(tmp_path / "fc")
    ingested_wrf_cycle(tmp_path / "store")
    with pytest.raises(ValueError, match="roof"):
        ingest(tmp_path)


def test_an_era5_land_run_missing_a_day_is_refused_before_anything_is_stored(tmp_path):
    write_source(tmp_path / "src")
    reference(tmp_path / "fc")
    cycle_dir = ingested_wrf_cycle(tmp_path / "store")
    (tmp_path / "src" / "runs" / "TRENTO" / period(ISSUE) / "UTCI_20260809.tif").unlink()
    with pytest.raises(ValueError, match="days"):
        ingest(tmp_path)
    assert not list(cycle_dir.glob("ERA5LAND_UTCI_*")) and not (cycle_dir / ERA5LAND_FILE).exists()
