import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.era5land.statics import build_statics, load_statics, statics_memmap

H, W = 16, 24
TRANSFORM = from_origin(428171.8, 4532655.0, 3.0, 3.0)
DIRECTIONS = [f"{d:03d}" for d in range(0, 360, 30)]


def write_raster(path, data, dtype="float32", nodata=None, transform=TRANSFORM, crs="EPSG:32633"):
    data = np.asarray(data, dtype=dtype)
    profile = dict(
        driver="GTiff",
        dtype=dtype,
        count=1,
        width=data.shape[1],
        height=data.shape[0],
        crs=crs,
        transform=transform,
        nodata=nodata,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data[None])


@pytest.fixture
def city_dir(tmp_path):
    """A tiny {CITY}_for_solweig/ with the nodata conventions of the reference."""
    d = tmp_path / "TOY_for_solweig"
    d.mkdir()
    roof = np.zeros((H, W), bool)
    roof[2:5, 3:7] = True
    dem = np.full((H, W), 40.0)
    dem[0, 0] = -2.0  # below sea level: GLIDE-SOL clamps the DEM at 0
    buildings = np.where(roof, 15.0, 0.0)
    trees = np.zeros((H, W))
    trees[10:12, 10:14] = 8.0
    landuse = np.ones((H, W), np.uint8)
    landuse[10:12, 10:14] = 2
    landuse[14:, :] = 3
    write_raster(d / "DEM.tif", dem)
    write_raster(d / "Buildings.tif", buildings, nodata=0.0)
    write_raster(d / "Building_DSM.tif", np.maximum(dem, 0) + buildings)
    write_raster(d / "Trees.tif", trees, nodata=0.0)
    write_raster(d / "Landuse.tif", landuse, dtype="uint8")
    write_raster(d / "Walls.tif", np.where(roof, 15.0, 0.0), nodata=0.0)
    write_raster(d / "Aspect.tif", np.where(roof, 90.0, 0.0), nodata=0.0)
    write_raster(d / "HGT_minus_DEM.tif", np.full((H, W), -9.0), nodata=-9999.0)
    for deg in DIRECTIONS:
        coeff = np.full((H, W), 0.8)
        coeff[roof] = np.nan
        write_raster(d / f"WindCoeff_dir{deg}.tif", coeff, nodata=np.nan)
    return d, roof


def test_channels_come_in_the_declared_order_and_zero_stays_a_value(city_dir, tmp_path):
    d, _ = city_dir
    dst = tmp_path / "statics.tif"

    build_statics(d, dst)
    data, names = load_statics(dst)

    assert names == [
        "building_dsm",
        "dem",
        "trees",
        "landuse_1",
        "landuse_2",
        "landuse_3",
        "landuse_4",
        "walls",
        "wall_aspect",
        *[f"windcoeff_{deg}" for deg in DIRECTIONS],
        "hgt_minus_dem",
    ]
    assert data.shape == (len(names), H, W)
    trees = data[names.index("trees")]
    assert np.isfinite(trees).all()
    assert trees[0, 0] == 0.0 and trees[10, 10] == 8.0


def test_landuse_is_one_hot_over_the_four_classes(city_dir, tmp_path):
    d, _ = city_dir
    build_statics(d, tmp_path / "statics.tif")
    data, names = load_statics(tmp_path / "statics.tif")

    onehot = np.stack([data[names.index(f"landuse_{c}")] for c in (1, 2, 3, 4)])
    assert (onehot.sum(axis=0) == 1).all()
    assert onehot[:, 0, 0].tolist() == [1, 0, 0, 0]  # paved
    assert onehot[:, 10, 10].tolist() == [0, 1, 0, 0]  # vegetation
    assert onehot[:, 15, 0].tolist() == [0, 0, 1, 0]  # water


def test_non_finite_wind_coefficients_get_glide_sols_fill(city_dir, tmp_path):
    """utci_process.py:927-977: invalid coefficients become 0.2 on buildings, 1 elsewhere."""
    d, roof = city_dir
    coeff = np.full((H, W), 0.8)
    coeff[roof] = np.nan
    coeff[12, 20] = np.nan  # an invalid street pixel
    write_raster(d / "WindCoeff_dir090.tif", coeff, nodata=np.nan)

    build_statics(d, tmp_path / "statics.tif")
    data, names = load_statics(tmp_path / "statics.tif")

    wind = data[names.index("windcoeff_090")]
    assert np.isfinite(data).all()
    assert (wind[roof] == np.float32(0.2)).all()
    assert wind[12, 20] == 1.0
    assert wind[0, 0] == np.float32(0.8)


def test_dem_is_clamped_at_zero_as_glide_sol_reads_it(city_dir, tmp_path):
    d, _ = city_dir
    build_statics(d, tmp_path / "statics.tif")
    data, names = load_statics(tmp_path / "statics.tif")
    assert data[names.index("dem")][0, 0] == 0.0


def test_a_raster_off_the_city_grid_is_refused(city_dir, tmp_path):
    d, _ = city_dir
    shifted = from_origin(428174.8, 4532655.0, 3.0, 3.0)
    write_raster(d / "Walls.tif", np.zeros((H, W)), nodata=0.0, transform=shifted)
    with pytest.raises(ValueError, match="Walls.tif"):
        build_statics(d, tmp_path / "statics.tif")


def test_wind_coefficients_below_glide_sols_floor_are_raised_to_it(city_dir, tmp_path):
    """va10m = max(WindCoeff, 0.2) * Wind (utci_process.py:2024-2030): below 0.2 never acts."""
    d, roof = city_dir
    coeff = np.full((H, W), 0.8)
    coeff[roof] = np.nan
    coeff[12, 20] = 0.1
    write_raster(d / "WindCoeff_dir090.tif", coeff, nodata=np.nan)
    build_statics(d, tmp_path / "statics.tif")
    data, names = load_statics(tmp_path / "statics.tif")
    assert data[names.index("windcoeff_090")][12, 20] == np.float32(0.2)


def test_an_unknown_landuse_class_is_refused(city_dir, tmp_path):
    d, _ = city_dir
    landuse = np.ones((H, W), np.uint8)
    landuse[0, 0] = 0
    write_raster(d / "Landuse.tif", landuse, dtype="uint8")
    with pytest.raises(ValueError, match="landuse"):
        build_statics(d, tmp_path / "statics.tif")


def test_a_missing_forcing_height_is_refused(city_dir, tmp_path):
    d, _ = city_dir
    hgt = np.full((H, W), -9.0)
    hgt[3, 3] = -9999.0
    write_raster(d / "HGT_minus_DEM.tif", hgt, nodata=-9999.0)
    with pytest.raises(ValueError, match="HGT_minus_DEM"):
        build_statics(d, tmp_path / "statics.tif")


def test_the_memory_mapped_stack_is_the_loaded_stack(city_dir, tmp_path):
    d, _ = city_dir
    build_statics(d, tmp_path / "statics.tif")
    data, _ = load_statics(tmp_path / "statics.tif")

    mapped = statics_memmap(tmp_path / "statics.tif")

    assert isinstance(mapped, np.memmap) and not mapped.flags.writeable
    np.testing.assert_array_equal(mapped, data)


def test_the_memory_mapped_cache_is_rebuilt_when_the_statics_are_newer(city_dir, tmp_path):
    d, _ = city_dir
    tif = tmp_path / "statics.tif"
    build_statics(d, tif)
    statics_memmap(tif)
    stale = np.zeros((2, 2), "float32")
    np.save(tmp_path / "statics.npy", stale)
    os.utime(tmp_path / "statics.npy", (0, 0))

    assert statics_memmap(tif).shape == load_statics(tif)[0].shape


def test_a_cache_with_another_channel_list_is_rebuilt(city_dir, tmp_path):
    d, _ = city_dir
    tif = tmp_path / "statics.tif"
    build_statics(d, tif)
    np.save(tmp_path / "statics.npy", np.zeros((3, 2, 2), "float32"))  # newer, wrong channels

    assert statics_memmap(tif).shape == load_statics(tif)[0].shape


def test_computed_walls_and_aspect_overlay_the_archive(city_dir, tmp_path):
    # A new city without a GLIDE-SOL run has no Walls/Aspect in its archive; the computed
    # ones live elsewhere and win over the archive's (ADR 0018 amendment of 2026-12-16).
    d, roof = city_dir
    (d / "Walls.tif").unlink()
    (d / "Aspect.tif").unlink()
    computed = tmp_path / "computed"
    computed.mkdir()
    write_raster(computed / "Walls.tif", np.where(roof, 7.0, 0.0), nodata=0.0)
    write_raster(computed / "Aspect.tif", np.where(roof, 45.0, 0.0), nodata=0.0)

    build_statics(d, tmp_path / "s.tif", computed_dir=computed)

    with rasterio.open(tmp_path / "s.tif") as src:
        names = list(src.descriptions)
        stack = src.read()
    assert stack[names.index("walls")][roof].tolist() == [7.0] * int(roof.sum())
    assert stack[names.index("wall_aspect")][roof].tolist() == [45.0] * int(roof.sum())
    assert stack[names.index("trees")][10, 10] == 8.0  # the rest from the archive
    with pytest.raises(rasterio.errors.RasterioIOError):
        build_statics(d, tmp_path / "t.tif")  # without the overlay the archive lacks them
