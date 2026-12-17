import datetime as dt

import numpy as np
import pytest
import rasterio
from rasterio.enums import Interleaving
from rasterio.transform import from_origin

from src.era5land.target_store import (
    day_file,
    day_of_file,
    mjjas_days,
    transcode_svf,
    transcode_target_day,
    validate_city_year,
)

H, W = 32, 48
BLOCK = 16
TRANSFORM = from_origin(428171.8, 4532655.0, 3.0, 3.0)
ROOF = -9999.0


def write_reference_day(path, data, day="2018-07-15"):
    """A reference UTCI file as GLIDE-SOL writes it: 24 float32 bands, -9999 on roofs."""
    profile = dict(
        driver="GTiff",
        dtype="float32",
        count=data.shape[0],
        width=W,
        height=H,
        crs="EPSG:32633",
        transform=TRANSFORM,
        nodata=ROOF,
        tiled=True,
        blockxsize=BLOCK,
        blockysize=BLOCK,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype("float32"))
        dst.update_tags(TIME_START=f"{day} 00:00:00 UTC", TIME_BANDS="24")
        for b in range(data.shape[0]):
            dst.set_band_description(b + 1, f"{day} {b:02d}:00:00 UTC")


@pytest.fixture
def reference_day(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.uniform(5.0, 48.0, size=(24, H, W))
    data[:, :4, :6] = ROOF  # a building
    path = tmp_path / "UTCI_20180715.tif"
    write_reference_day(path, data)
    return path, data


def test_values_are_kept_to_the_hundredth_and_roofs_become_nodata(reference_day, tmp_path):
    src, data = reference_day
    dst = tmp_path / "store" / "UTCI_20180715.tif"

    transcode_target_day(src, dst, block=BLOCK)

    with rasterio.open(dst) as out:
        stored = out.read(masked=True)
        scale = out.scales[0]
    roof = data == ROOF
    assert stored.mask[roof].all()
    assert not stored.mask[~roof].any()
    np.testing.assert_allclose(stored.data[~roof] * scale, data[~roof], atol=0.005)


def test_grid_timestamps_and_layout_follow_the_reference_and_adr_0015(reference_day, tmp_path):
    src, _ = reference_day
    dst = tmp_path / "store" / "UTCI_20180715.tif"

    transcode_target_day(src, dst, block=BLOCK)

    with rasterio.open(dst) as out:
        assert out.crs.to_epsg() == 32633
        assert out.transform == TRANSFORM
        assert (out.width, out.height, out.count) == (W, H, 24)
        assert out.descriptions[0] == "2018-07-15 00:00:00 UTC"
        assert out.descriptions[23] == "2018-07-15 23:00:00 UTC"
        assert out.interleaving == Interleaving.band
        assert out.block_shapes[0] == (BLOCK, BLOCK)
        assert out.dtypes[0] == "int16"


def test_a_rerun_skips_a_day_already_in_the_store(reference_day, tmp_path):
    src, _ = reference_day
    dst = tmp_path / "store" / "UTCI_20180715.tif"
    assert transcode_target_day(src, dst, block=BLOCK) is True
    before = dst.stat().st_mtime_ns

    assert transcode_target_day(src, dst, block=BLOCK) is False
    assert dst.stat().st_mtime_ns == before


def test_a_day_truncated_by_an_interrupted_run_is_rewritten(reference_day, tmp_path):
    src, data = reference_day
    dst = tmp_path / "store" / "UTCI_20180715.tif"
    transcode_target_day(src, dst, block=BLOCK)
    dst.write_bytes(dst.read_bytes()[:500])

    assert transcode_target_day(src, dst, block=BLOCK) is True
    with rasterio.open(dst) as out:
        assert out.read(24).shape == (H, W)


def test_a_season_is_the_153_days_from_may_1_to_september_30():
    days = mjjas_days(2018)
    assert len(days) == 153
    assert days[0].isoformat() == "2018-05-01"
    assert days[-1].isoformat() == "2018-09-30"


DAYS = [dt.date(2018, 7, 15), dt.date(2018, 7, 16), dt.date(2018, 7, 17)]


def write_buildings(path, roof):
    profile = dict(
        driver="GTiff",
        dtype="float32",
        count=1,
        width=W,
        height=H,
        crs="EPSG:32633",
        transform=TRANSFORM,
        nodata=0.0,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.where(roof, 12.0, 0.0).astype("float32")[None])


@pytest.fixture
def city_year(tmp_path):
    """Three reference days, their buildings raster, and a complete store."""
    reference, store = tmp_path / "reference", tmp_path / "store"
    reference.mkdir()
    roof = np.zeros((H, W), bool)
    roof[:4, :6] = True
    rng = np.random.default_rng(1)
    for day in DAYS:
        data = rng.uniform(5.0, 48.0, size=(24, H, W))
        data[:, roof] = ROOF
        name = f"UTCI_{day:%Y%m%d}.tif"
        write_reference_day(reference / name, data, day=day.isoformat())
        transcode_target_day(reference / name, store / name, block=BLOCK)
    buildings = tmp_path / "Buildings.tif"
    write_buildings(buildings, roof)
    return store, reference, buildings


def test_a_complete_city_year_validates(city_year):
    report = validate_city_year(*city_year, days=DAYS)
    assert report.ok, report


def test_validation_names_the_missing_days(city_year):
    store, reference, buildings = city_year
    (store / "UTCI_20180716.tif").unlink()
    report = validate_city_year(store, reference, buildings, days=DAYS)
    assert not report.ok
    assert report.missing_days == [dt.date(2018, 7, 16)]


def test_validation_names_a_day_whose_roof_mask_disagrees_with_the_buildings(city_year):
    store, reference, buildings = city_year
    path = store / "UTCI_20180717.tif"
    with rasterio.open(path, "r+") as day:
        band = day.read(13)
        band[20, 30] = day.nodata  # a street pixel turned into roof at 12 UTC
        day.write(band, 13)
    report = validate_city_year(store, reference, buildings, days=DAYS)
    assert not report.ok
    assert report.mask_mismatch_days == [dt.date(2018, 7, 17)]


def test_validation_names_a_day_whose_values_drift_from_the_reference(city_year):
    store, reference, buildings = city_year
    path = store / "UTCI_20180716.tif"
    with rasterio.open(path, "r+") as day:
        band = day.read(13)
        band[20, 30] += 50  # +0.5 °C at 12 UTC
        day.write(band, 13)
    report = validate_city_year(store, reference, buildings, days=DAYS)
    assert not report.ok
    assert report.value_mismatch_days == [dt.date(2018, 7, 16)]


def test_validation_names_a_day_off_the_reference_grid(city_year):
    store, reference, buildings = city_year
    path = store / "UTCI_20180715.tif"
    with rasterio.open(path, "r+") as day:
        day.transform = from_origin(428174.8, 4532655.0, 3.0, 3.0)  # one pixel east
    report = validate_city_year(store, reference, buildings, days=DAYS)
    assert not report.ok
    assert report.grid_mismatch_days == [dt.date(2018, 7, 15)]


def test_the_reference_time_tags_are_copied(reference_day, tmp_path):
    src, _ = reference_day
    dst = tmp_path / "store" / "UTCI_20180715.tif"
    transcode_target_day(src, dst, block=BLOCK)
    with rasterio.open(dst) as out:
        assert out.tags()["TIME_START"] == "2018-07-15 00:00:00 UTC"


def test_a_non_finite_value_in_the_reference_is_refused(reference_day, tmp_path):
    """A NaN cast to int16 can land on the roof code and vanish from every metric."""
    src, data = reference_day
    data = data.copy()
    data[13, 20, 30] = np.nan
    write_reference_day(src, data)
    with pytest.raises(ValueError, match="non-finite"):
        transcode_target_day(src, tmp_path / "store" / "UTCI_20180715.tif", block=BLOCK)


def test_validation_names_a_day_with_the_wrong_number_of_hours(city_year, tmp_path):
    store, reference, buildings = city_year
    short = np.full((23, H, W), 20.0)
    short[:, :4, :6] = ROOF
    write_reference_day(tmp_path / "short.tif", short, day="2018-07-16")
    transcode_target_day(tmp_path / "short.tif", tmp_path / "short_store.tif", block=BLOCK)
    (tmp_path / "short_store.tif").replace(store / "UTCI_20180716.tif")
    report = validate_city_year(store, reference, buildings, days=DAYS)
    assert report.grid_mismatch_days == [dt.date(2018, 7, 16)]


def test_validation_records_a_day_missing_from_the_reference(city_year):
    store, reference, buildings = city_year
    (reference / "UTCI_20180717.tif").unlink()
    report = validate_city_year(store, reference, buildings, days=DAYS)
    assert not report.ok
    assert report.missing_reference_days == [dt.date(2018, 7, 17)]


def test_the_day_of_a_store_file_inverts_its_name():
    day = dt.date(2018, 7, 15)
    assert day_file(day) == "UTCI_20180715.tif"
    assert day_of_file(day_file(day)) == day


def test_the_shadow_store_names_its_days_the_same_way():
    day = dt.date(2018, 7, 15)
    assert day_file(day, kind="SHADOW") == "SHADOW_20180715.tif"
    assert day_of_file("SHADOW_20180715.tif") == day


def write_svf(path, data):
    profile = dict(
        driver="GTiff", dtype="float32", count=1, width=W, height=H, crs="EPSG:32633",
        transform=TRANSFORM, nodata=ROOF,
    )  # fmt: skip
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype("float32"), 1)


def test_the_sky_view_factor_is_copied_exactly_in_the_store_layout(tmp_path):
    svf = np.random.default_rng(0).uniform(0, 1, (H, W)).astype("float32")
    write_svf(tmp_path / "SVF_static.tif", svf)
    dst = tmp_path / "store" / "SVF.tif"

    buildings = tmp_path / "Buildings.tif"
    write_buildings(buildings, np.zeros((H, W), bool))
    assert transcode_svf(tmp_path / "SVF_static.tif", dst, buildings)
    assert not transcode_svf(tmp_path / "SVF_static.tif", dst, buildings)  # complete: skipped

    with rasterio.open(dst) as f:
        np.testing.assert_array_equal(f.read(1), svf)
        assert f.block_shapes[0] == (256, 256)
        assert f.compression == rasterio.enums.Compression.zstd


@pytest.mark.parametrize("bad", [np.nan, 1.5, -0.2])
def test_a_sky_view_factor_outside_zero_one_is_refused(tmp_path, bad):
    svf = np.full((H, W), 0.5, dtype="float32")
    svf[3, 4] = bad
    write_svf(tmp_path / "SVF_static.tif", svf)
    write_buildings(tmp_path / "Buildings.tif", np.zeros((H, W), bool))
    with pytest.raises(ValueError, match="sky view factor"):
        transcode_svf(tmp_path / "SVF_static.tif", tmp_path / "SVF.tif", tmp_path / "Buildings.tif")


def test_a_sky_view_factor_off_the_city_grid_is_refused(tmp_path):
    write_svf(tmp_path / "SVF_static.tif", np.full((H, W), 0.5, dtype="float32"))
    with rasterio.open(
        tmp_path / "Buildings.tif", "w", driver="GTiff", dtype="uint8", count=1, width=W, height=H,
        crs="EPSG:32632", transform=TRANSFORM,
    ) as b:  # fmt: skip
        b.write(np.zeros((1, H, W), "uint8"))
    with pytest.raises(ValueError, match="off the city grid"):
        transcode_svf(tmp_path / "SVF_static.tif", tmp_path / "SVF.tif", tmp_path / "Buildings.tif")
