import datetime as dt
import pickle

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import xarray as xr
from rasterio.transform import from_origin

from src.era5land.forcing import conditioning_names
from src.era5land.sampling import EpochSampler, PatchDataset, Split, stage_split
from src.era5land.shadows import write_shadow_day
from src.era5land.statics import SOURCES, load_statics
from src.era5land.target_store import NODATA, SCALE, SVF_FILE, day_file

PATCH = 16
TRANSFORM = from_origin(428171.8, 4532655.0, 3.0, 3.0)
# Two cities of different size: the larger must be drawn more often.
GRIDS = {"NAPOLI": (48, 64), "TRENTO": (32, 32)}
YEARS = {2018: [dt.date(2018, 7, 15), dt.date(2018, 7, 16)], 2021: [dt.date(2021, 7, 15)]}
PROTOCOL = {
    "target_variable": "utci",
    "training_cities": ["Napoli", "Trento"],
    "validation_cities": ["Napoli", "Trento"],
    "test_cities": ["Napoli", "Trento"],
    "held_out_cities": ["Roma"],
    "temporal_split": {
        "train_years": [2013, 2020],
        "val_years": [2021, 2021],
        "test_years": [2022, 2023],
    },
}


def roof_of(h, w):
    roof = np.zeros((h, w), bool)
    roof[::5, ::7] = True
    return roof


def target_value(day, hour, rows, cols):
    """UTCI written to the store: the hour in the tens, the day in the half-units, the
    position in the hundredths, so a value names the file, the band and the pixel."""
    return 10.0 * hour + 0.5 * (day.day % 2) + 0.01 * ((rows + 3 * cols) % 40)


def svf_value(year, rows, cols):
    """The year's sky view factor: the year in tenths, the position in thousandths."""
    return (year % 10) / 10 + 0.001 * ((rows + 3 * cols) % 97)


def write_city(root, city):
    h, w = GRIDS[city]
    out = root / city
    out.mkdir(parents=True)
    profile = dict(
        driver="GTiff", width=w, height=h, crs="EPSG:32633", transform=TRANSFORM, nodata=NODATA
    )
    rows, cols = np.mgrid[0:h, 0:w]
    # Statics: band b holds b plus the row, or plus the column for trees, so a crop
    # shifted along either axis is caught; landuse takes two classes.
    with rasterio.open(
        out / "statics.tif", "w", **profile | dict(dtype="float32", count=len(SOURCES), nodata=None)
    ) as dst:
        for b, (name, _) in enumerate(SOURCES, start=1):
            if name == "landuse":
                band = np.where(cols % 2 == 0, 2.0, 3.0)
            else:
                band = b + (cols if name == "trees" else rows)
            dst.write(band.astype("float32"), b)
            dst.set_band_description(b, name)

    roof = roof_of(h, w)
    for year, days in YEARS.items():
        (out / str(year)).mkdir()
        for day in days:
            data = np.stack([target_value(day, hr, rows, cols) for hr in range(24)])
            stored = np.round(data / SCALE).astype("int16")
            stored[:, roof] = NODATA
            with rasterio.open(
                out / str(year) / day_file(day), "w", **profile | dict(dtype="int16", count=24)
            ) as dst:
                dst.write(stored)
                dst.scales = [SCALE] * 24
        svf = svf_value(year, rows, cols)
        with rasterio.open(
            out / str(year) / SVF_FILE, "w", **profile | dict(dtype="float32", count=1, nodata=None)
        ) as dst:
            dst.write(svf.astype("float32"), 1)

    times = pd.date_range("2018-01-01", "2021-12-31 23:00", freq="h")
    n = len(times)
    # T2M encodes the hour since the series start, so the meteo vector names its time.
    series = {
        "T2M": 273.15 + np.arange(n, dtype=float),
        "RH2M": np.full(n, 55.0),
        "PSFC": np.full(n, 101000.0),
        "SWDOWN": np.full(n, 500.0),
        "LWDOWN": np.full(n, 350.0),
        "U10M": np.full(n, 3.0),
        "V10M": np.full(n, 4.0),
    }
    ds = xr.Dataset(
        {k: (("time", "lat", "lon"), v.reshape(n, 1, 1)) for k, v in series.items()},
        coords={"time": times, "lat": [40.9], "lon": [14.3]},
    )
    ds.to_netcdf(out / "forcing.nc")
    return times[0]


@pytest.fixture
def store(tmp_path):
    starts = {write_city(tmp_path, city) for city in GRIDS}
    (start,) = starts  # both cities' forcing starts at the same hour
    return tmp_path, start


def test_train_split_is_the_training_cities_over_the_training_years():
    split = stage_split("train", PROTOCOL)
    assert split == Split("train", ("NAPOLI", "TRENTO"), tuple(range(2013, 2021)))
    assert stage_split("val", PROTOCOL).years == (2021,)
    assert stage_split("test", PROTOCOL).years == (2022, 2023)


def test_the_held_out_stage_covers_every_year_of_the_held_out_cities():
    split = stage_split("held_out", PROTOCOL)
    assert split.cities == ("ROMA",)
    assert split.years == tuple(range(2013, 2024))


def test_the_default_split_is_read_from_the_production_protocol():
    split = stage_split("train")
    assert split.cities == ("NAPOLI", "PALERMO", "BOLOGNA", "TRENTO", "VENEZIA")
    assert split.years == tuple(range(2013, 2021))


def test_a_held_out_city_in_a_fitting_stage_trips_the_guard():
    leaky = PROTOCOL | {"training_cities": ["Napoli", "Roma"]}
    with pytest.raises(ValueError, match="held-out"):
        stage_split("train", leaky)


def test_a_development_run_may_narrow_a_fitting_stage():
    split = stage_split("train", PROTOCOL, cities=["TRENTO"], years=[2018])
    assert split == Split("train", ("TRENTO",), (2018,))


@pytest.mark.parametrize("stage", ["train", "val"])
@pytest.mark.parametrize("city", ["ROMA", "Roma", "roma"])
def test_overriding_a_fitting_stage_with_a_held_out_city_trips_the_guard(stage, city):
    # Issue #19: the CLI overrides of train_emulator.py bypassed the protocol check.
    with pytest.raises(ValueError, match="held-out"):
        stage_split(stage, PROTOCOL, cities=["NAPOLI", city])


@pytest.mark.parametrize("city", ["VENEZIA", "Venezia_Mestre", "venezia mestre"])
def test_a_held_out_city_is_caught_in_every_spelling_the_repo_uses(city):
    # Protocol, zarr filenames and the store spell the same city three ways.
    protocol = PROTOCOL | {
        "training_cities": ["Napoli"],
        "validation_cities": ["Napoli"],
        "test_cities": ["Napoli"],
        "held_out_cities": ["Venezia-Mestre"],
    }
    with pytest.raises(ValueError, match="held-out"):
        stage_split("train", protocol, cities=[city])


@pytest.mark.parametrize("stage", ["train", "val"])
def test_overriding_a_fitting_stage_with_a_test_year_trips_the_guard(stage):
    with pytest.raises(ValueError, match="test year"):
        stage_split(stage, PROTOCOL, years=[2018, 2022])


def test_overriding_the_train_stage_with_the_validation_year_trips_the_guard():
    # 2021 chooses the ridge's alpha, the checkpoints and the recalibration (ADR 0017).
    with pytest.raises(ValueError, match="validation year"):
        stage_split("train", PROTOCOL, years=[2018, 2021])


def test_the_validation_stage_may_be_narrowed_to_its_own_year():
    assert stage_split("val", PROTOCOL, cities=["TRENTO"], years=[2021]).years == (2021,)


def test_unknown_stage_is_an_error():
    with pytest.raises(ValueError, match="stage"):
        stage_split("calibrate", PROTOCOL)


def make(store, stage="train", cities=("NAPOLI", "TRENTO"), **kw):
    root, _ = store
    split = Split(stage, cities, (2018,) if stage == "train" else (2021,))
    return PatchDataset(root, split, patch=PATCH, require_uhi=False, **kw)


def test_a_sample_is_the_store_at_its_city_hour_and_position(store):
    root, start = store
    ds = make(store, n=50)
    for i in range(50):
        s = ds[i]
        t = pd.Timestamp(s["time"])
        r, c = s["origin"]
        h, w = GRIDS[s["city"]]
        assert 0 <= r <= h - PATCH and 0 <= c <= w - PATCH
        rows, cols = np.mgrid[r : r + PATCH, c : c + PATCH]
        roof = roof_of(h, w)[r : r + PATCH, c : c + PATCH]
        statics, names = load_statics(root / s["city"] / "statics.tif")

        assert s["static"].dtype == np.float32
        np.testing.assert_array_equal(s["static"], statics[:, r : r + PATCH, c : c + PATCH])
        assert ds.static_names == names
        np.testing.assert_array_equal(s["static"][names.index("trees")], cols + 3.0)
        np.testing.assert_array_equal(s["static"][names.index("landuse_2")], cols % 2 == 0)
        assert s["target"].shape == s["valid"].shape == s["svf"].shape == (1, PATCH, PATCH)
        np.testing.assert_allclose(s["svf"][0], svf_value(t.year, rows, cols), atol=1e-6)
        np.testing.assert_array_equal(s["valid"][0], ~roof)
        assert np.isnan(s["target"][0][roof]).all()
        expected = target_value(t.date(), t.hour, rows, cols)
        np.testing.assert_allclose(s["target"][0][~roof], expected[~roof], atol=1e-4)
        # T2M encodes the hours since the forcing starts: the +0h entry is the sample's own.
        hours_since_start = (t - start) / pd.Timedelta(hours=1)
        assert s["conditioning"].shape == (len(conditioning_names()),)
        t2m_now = s["conditioning"][ds.conditioning_names.index("t2m_c_+0h")]
        assert t2m_now == pytest.approx(hours_since_start)


def test_samples_come_only_from_the_split(store):
    ds = make(store, n=200)
    seen = {(ds[i]["city"], pd.Timestamp(ds[i]["time"]).year) for i in range(200)}
    assert seen == {("NAPOLI", 2018), ("TRENTO", 2018)}


def test_cities_are_drawn_in_proportion_to_their_valid_pixel_hours(store):
    ds = make(store, n=4000)
    napoli = sum(ds[i]["city"] == "NAPOLI" for i in range(4000)) / 4000
    valid = {c: (~roof_of(*g)).sum() for c, g in GRIDS.items()}  # same hours in both
    assert napoli == pytest.approx(valid["NAPOLI"] / sum(valid.values()), abs=0.03)


def key(sample):
    return sample["city"], sample["time"], sample["origin"]


def test_the_same_seed_draws_the_same_samples(store):
    a, b = make(store, n=20, seed=3), make(store, n=20, seed=3)
    assert [key(a[i]) for i in range(20)] == [key(b[i]) for i in range(20)]
    assert [key(a[i]) for i in range(20)] != [key(make(store, n=20, seed=4)[i]) for i in range(20)]


def test_the_same_seed_gives_each_stage_its_own_positions(store):
    train, val = make(store, n=20), make(store, stage="val", n=20)
    assert [train[i]["origin"] for i in range(20)] != [val[i]["origin"] for i in range(20)]


def test_a_year_without_its_sky_view_factor_is_an_error(store):
    root, _ = store
    (root / "TRENTO" / "2018" / SVF_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="TRENTO.*sky view factor"):
        make(store, n=4)


def test_a_year_missing_from_the_store_is_an_error(store):
    root, _ = store
    split = Split("train", ("NAPOLI",), (2018, 2019))
    with pytest.raises(FileNotFoundError, match="2019"):
        PatchDataset(root, split, n=4, patch=PATCH, require_uhi=False)


def test_the_epoch_sampler_draws_new_samples_each_epoch_and_the_default_does_not(store):
    ds = make(store, n=8)
    sampler = EpochSampler(len(ds))
    first = list(sampler)
    sampler.set_epoch(1)
    assert first == list(range(8)) and list(sampler) == list(range(8, 16))
    # A fixed set (validation) is the plain sequential order: indices 0..n-1 every epoch.
    assert list(torch.utils.data.SequentialSampler(ds)) == first


def test_the_epoch_sampler_shards_an_epoch_across_ranks():
    shards = [list(EpochSampler(10, rank=r, num_replicas=4)) for r in range(4)]
    assert set(sum(shards, [])) == set(range(10))  # padded, as DistributedSampler pads
    assert {len(s) for s in shards} == {3}


def test_the_fixed_sampler_is_the_same_set_every_epoch_split_without_repeats():
    shards = [EpochSampler(10, rank=r, num_replicas=4, fixed=True) for r in range(4)]
    first = [list(s) for s in shards]
    for s in shards:
        s.set_epoch(3)  # Lightning does this to validation samplers too
    assert [list(s) for s in shards] == first
    assert sorted(sum(first, [])) == list(range(10))  # each sample once, no padding
    assert [len(s) for s in shards] == [3, 3, 2, 2]


def test_a_city_missing_from_the_store_is_an_error(store):
    with pytest.raises(FileNotFoundError, match="ROMA"):
        make(store, n=4, cities=("NAPOLI", "ROMA"))


def test_a_city_whose_hours_are_not_in_its_forcing_is_an_error(store):
    root, _ = store
    forcing = xr.load_dataset(root / "TRENTO" / "forcing.nc")
    forcing["time"] = forcing.time + np.timedelta64(30, "m")  # stamps no longer meet
    forcing.to_netcdf(root / "TRENTO" / "forcing.nc")
    with pytest.raises(ValueError, match="TRENTO"):
        make(store, n=4)


def arrays_in(obj, seen=None):
    """Every numpy array reachable from `obj` through containers and attributes."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return [obj]
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    elif hasattr(obj, "__dict__"):
        children = list(vars(obj).values())
    else:
        return []
    return [a for child in children for a in arrays_in(child, seen)]


def test_the_statics_are_not_carried_into_the_workers(store):
    """Workers re-map the statics from the store; pickling the dataset must not copy them."""
    ds = make(store, n=4)
    ds[0]  # maps the statics and opens a target file in this process
    restored = pickle.loads(pickle.dumps(ds))
    assert not [a for a in arrays_in(restored) if a.ndim == 3]
    np.testing.assert_array_equal(restored[0]["static"], ds[0]["static"])


@pytest.mark.parametrize("context", ["fork", "forkserver"])
def test_works_with_a_multi_worker_dataloader_across_epochs(store, context):
    ds = make(store, n=16)
    ds[0]  # a handle opened before the workers start must not reach them
    sampler = EpochSampler(len(ds))
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=4,
        sampler=sampler,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context=context,
    )
    epochs = []
    for epoch in range(2):
        sampler.set_epoch(epoch)
        epochs.append(list(loader))
    batch = epochs[1][0]
    assert len(epochs[1]) == 4
    assert batch["static"].shape == (4, 22, PATCH, PATCH)
    assert batch["conditioning"].shape == (4, len(conditioning_names()))
    for j in range(4):  # epoch 1 reached the persistent workers
        direct = ds[16 + j]
        np.testing.assert_array_equal(batch["target"][j].numpy(), direct["target"])
        np.testing.assert_array_equal(batch["static"][j].numpy(), direct["static"])


def shadow_code(day, hour, rows, cols):
    """Code written to the shadow store: 0 at night, else varies with day, hour, position."""
    if hour < 5 or hour > 19:
        return np.zeros_like(rows, dtype="uint8")
    return (1 + (rows + cols + hour + day.toordinal()) % 3).astype("uint8")


def write_shadows(root, cities=GRIDS):
    for city in cities:
        h, w = GRIDS[city]
        rows, cols = np.mgrid[0:h, 0:w]
        for year, days in YEARS.items():
            for day in days:
                codes = np.stack([shadow_code(day, hr, rows, cols) for hr in range(24)])
                write_shadow_day(
                    root / "shadows" / city / str(year) / day_file(day, "SHADOW"),
                    codes,
                    {"crs": "EPSG:32633", "transform": TRANSFORM},
                )
    return root / "shadows"


def test_the_shadow_codes_of_the_hour_and_the_two_before_come_as_two_bits_each(store):
    """ADR 0011 amendment (2026-10-15): GLIDE-SOL's ground memory is per pixel, so the
    shadows of t-1 and t-2 enter the hour t (weights 19 % and 4.7 %). Channels are
    (lit by buildings, lit by vegetation) at t, then t-1, then t-2; an hour before 00 UTC
    is night (codes 0)."""
    root, _ = store
    ds = make(store, n=60, shadow_root=write_shadows(root))
    hours = set()
    for i in range(60):
        s = ds[i]
        t, (r, c) = pd.Timestamp(s["time"]), s["origin"]
        rows, cols = np.mgrid[r : r + PATCH, c : c + PATCH]
        assert s["shadow"].shape == (6, PATCH, PATCH) and s["shadow"].dtype == np.float32
        for k in range(3):
            code = (
                shadow_code(t.date(), t.hour - k, rows, cols)
                if t.hour - k >= 0
                else np.zeros_like(rows, dtype="uint8")
            )
            np.testing.assert_array_equal(s["shadow"][2 * k], code & 1)  # lit by buildings
            np.testing.assert_array_equal(s["shadow"][2 * k + 1], code >> 1)  # by vegetation
        hours.add(t.hour)
    assert hours & {6, 7}  # some sample has a sunlit hour with sunlit lags
    assert ds.shadow_names == [
        f"lit_by_{what}_{lag:+d}h" for lag in (0, -1, -2) for what in ("buildings", "vegetation")
    ]


def test_a_store_day_without_its_shadow_day_is_an_error(store):
    root, _ = store
    shadows = write_shadows(root, cities=["NAPOLI"])
    with pytest.raises(FileNotFoundError, match="TRENTO"):
        make(store, n=4, shadow_root=shadows)


def test_shadow_codes_off_the_target_grid_are_an_error(store):
    root, _ = store
    shadows = write_shadows(root)
    for f in (shadows / "TRENTO").rglob("*.tif"):
        with rasterio.open(f) as src:
            codes = src.read()
        moved = {"crs": "EPSG:32633", "transform": from_origin(0.0, 0.0, 3.0, 3.0)}
        write_shadow_day(f, codes, moved)
    with pytest.raises(ValueError, match="grid"):
        make(store, n=4, shadow_root=shadows)


def test_without_a_shadow_store_the_sample_has_no_shadow(store):
    assert "shadow" not in make(store, n=2)[0]


def test_a_sunlit_hour_before_00_utc_is_an_error_not_a_zero(store):
    """Hours before 00 UTC are taken as night (zero codes) only after checking the sun;
    with the sun up there the previous day's file would be needed."""
    root, _ = store
    ds = make(store, n=60, shadow_root=write_shadows(root))
    early = next(i for i in range(60) if pd.Timestamp(ds[i]["time"]).hour in (0, 1))
    for city in ds.cities:
        city.forcing.sun_elevation[:] = 10.0
    with pytest.raises(ValueError, match="sun up"):
        ds[early]


def test_the_evaluation_set_is_every_hour_of_the_split_at_the_fixed_evaluation_positions(store):
    """ADR 0017 amendment of 2026-10-15: metrics are scored on k patches per city-hour at
    positions fixed by `evaluation_origins`, the same for every arm."""
    from src.era5land.evaluation import EvaluationDataset, coverage_weights, evaluation_origins

    root, _ = store
    split = Split("test", ("NAPOLI", "TRENTO"), (2018,))
    ds = EvaluationDataset(root, split, k=3, patch=PATCH, core=8, seed=0, require_uhi=False)
    assert len(ds) == 2 * 2 * 24 * 3  # cities x days x hours x patches
    seen = set()
    for i in range(len(ds)):
        s = ds[i]
        t = np.datetime64(pd.Timestamp(s["time"]).tz_localize(None), "ns")
        expected = evaluation_origins(s["city"], [t], GRIDS[s["city"]], k=3, patch=PATCH)[0]
        assert tuple(s["origin"]) in {tuple(o) for o in expected}
        r, c = s["origin"]
        rows, cols = np.mgrid[r : r + PATCH, c : c + PATCH]
        roof = roof_of(*GRIDS[s["city"]])[r : r + PATCH, c : c + PATCH]
        ts = pd.Timestamp(s["time"])
        expected_target = target_value(ts.date(), ts.hour, rows, cols)
        np.testing.assert_allclose(s["target"][0][~roof], expected_target[~roof], atol=1e-4)
        # Q34: each pixel carries its coverage weight, read at its place in the domain
        weights = coverage_weights(GRIDS[s["city"]], patch=PATCH, core=8)
        np.testing.assert_allclose(s["weight"][0], weights[r : r + PATCH, c : c + PATCH], rtol=1e-6)
        seen.add((s["city"], s["time"], s["patch_index"]))
    assert len(seen) == len(ds)


def test_a_split_lists_each_citys_drawable_conditioning_and_its_yearly_statics(store):
    """What the distance-from-training fit reads (ADR 0017): every drawable hour's
    conditioning once, and each year's statics with that year's sky view factor."""
    root, start = store
    ds = make(store, n=1)
    rows = ds.conditioning_rows("TRENTO")
    assert rows.shape == (2 * 24, len(conditioning_names()))  # two store days in 2018
    t2m = rows[:, ds.conditioning_names.index("t2m_c_+0h")]
    first = (pd.Timestamp("2018-07-15") - start) / pd.Timedelta(hours=1)
    np.testing.assert_allclose(t2m[:24], first + np.arange(24))
    static, svf = ds.statics_and_svf("TRENTO", 2018, stride=2)
    h, w = GRIDS["TRENTO"]
    assert static.shape[1:] == svf.shape[1:] == ((h + 1) // 2, (w + 1) // 2)
    rows_, cols_ = np.mgrid[0:h:2, 0:w:2]
    np.testing.assert_allclose(svf[0], svf_value(2018, rows_, cols_), atol=1e-6)
