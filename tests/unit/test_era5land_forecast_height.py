"""The forecast height channel (issue #38): the MET's HGT as GLIDE-SOL interpolates it,
minus the DEM, with the expected values worked by hand on a 2 x 2 geographic grid."""

from functools import partial

import numpy as np
import pytest
import xarray as xr
from rasterio.transform import from_origin

from src.era5land.forecast_height import forecast_statics
from src.era5land.statics import build_statics, load_statics
from tests.unit.test_era5land_statics import DIRECTIONS
from tests.unit.test_era5land_statics import write_raster as write_city_raster

# 0.1 deg pixels: centres at lon 14.05 / 14.15 and lat 40.95 / 40.85.
H, W = 2, 2
write_raster = partial(
    write_city_raster, transform=from_origin(14.0, 41.0, 0.1, 0.1), crs="EPSG:4326"
)


@pytest.fixture
def city_dir(tmp_path):
    d = tmp_path / "TOY_for_solweig"
    d.mkdir()
    dem = np.array([[-2.0, 40.0], [40.0, 40.0]])  # GLIDE-SOL clamps the DEM at 0
    zeros = np.zeros((H, W))
    write_raster(d / "DEM.tif", dem)
    write_raster(d / "Buildings.tif", zeros, nodata=0.0)
    write_raster(d / "Building_DSM.tif", np.maximum(dem, 0))
    write_raster(d / "Trees.tif", zeros, nodata=0.0)
    write_raster(d / "Landuse.tif", np.ones((H, W)), dtype="uint8")
    write_raster(d / "Walls.tif", zeros, nodata=0.0)
    write_raster(d / "Aspect.tif", zeros, nodata=0.0)
    write_raster(d / "HGT_minus_DEM.tif", np.full((H, W), -9.0), nodata=-9999.0)
    for deg in DIRECTIONS:
        write_raster(d / f"WindCoeff_dir{deg}.tif", np.full((H, W), 0.8))
    return d


@pytest.fixture
def statics_tif(city_dir, tmp_path):
    out = tmp_path / "statics.tif"
    build_statics(city_dir, out)
    return out


def write_met(path, hgt, lat, lon, n_time=3):
    """A MET file shaped as the forecast chain writes it: HGT (time, lat, lon)."""
    hgt = np.asarray(hgt, dtype="float32")
    if hgt.ndim == 2:
        hgt = np.broadcast_to(hgt, (n_time, *hgt.shape))
    xr.Dataset(
        {"HGT": (("time", "lat", "lon"), hgt)},
        coords={"time": np.arange(hgt.shape[0]), "lat": lat, "lon": lon},
        attrs={"met_source": "wrf"},
    ).to_netcdf(path)
    return path


@pytest.fixture
def met_nc(tmp_path):
    # HGT(lat, lon) = 100 (lon - 14) / 0.2 + 200 (lat - 40.8) / 0.2, bilinear exactly.
    return write_met(
        tmp_path / "MET.nc", [[0.0, 100.0], [200.0, 300.0]], lat=[40.8, 41.0], lon=[14.0, 14.2]
    )


def test_the_height_channel_is_the_mets_height_at_pixel_centres_minus_the_dem(statics_tif, met_nc):
    stack, names = forecast_statics(statics_tif, met_nc)
    height = stack[names.index("hgt_minus_dem")]
    # MET heights at the centres 175, 225 / 75, 125, minus the DEM 0, 40 / 40, 40
    assert height == pytest.approx(np.array([[175.0, 185.0], [35.0, 85.0]]), abs=1e-3)


def test_beyond_the_outermost_cells_the_height_is_held_at_the_edge(statics_tif, tmp_path):
    # Cells at lat 40.9 / 41.2 and lon 13.8 / 14.1: the row 40.85 lies south of the grid
    # and the column 14.15 east of it, so GLIDE-SOL clips their weights to the edge.
    met = write_met(
        tmp_path / "MET.nc", [[0.0, 100.0], [200.0, 300.0]], lat=[40.9, 41.2], lon=[13.8, 14.1]
    )
    stack, names = forecast_statics(statics_tif, met)
    # HGT = 100 wx + 200 wy; lat 40.95 -> wy 1/6, 40.85 -> 0; lon 14.05 -> wx 5/6, 14.15 -> 1
    assert stack[names.index("hgt_minus_dem")] == pytest.approx(
        np.array([[700 / 6, 100 + 200 / 6 - 40.0], [500 / 6 - 40.0, 100.0 - 40.0]]), abs=1e-3
    )


def test_every_other_channel_is_the_one_load_statics_gives(statics_tif, met_nc):
    stack, names = forecast_statics(statics_tif, met_nc)
    expected, expected_names = load_statics(statics_tif)
    assert names == expected_names
    others = [i for i, n in enumerate(names) if n != "hgt_minus_dem"]
    np.testing.assert_array_equal(stack[others], expected[others])


def test_a_height_that_changes_over_the_cycle_is_refused(statics_tif, tmp_path):
    hgt = np.array([[[0.0, 100.0], [200.0, 300.0]], [[0.0, 100.0], [200.0, 301.0]]])
    met = write_met(tmp_path / "MET.nc", hgt, lat=[40.8, 41.0], lon=[14.0, 14.2])
    with pytest.raises(ValueError, match="changes over the cycle"):
        forecast_statics(statics_tif, met)


def test_a_single_cell_met_is_refused(statics_tif, tmp_path):
    # GLIDE-SOL would fall back to HGT_minus_DEM.tif, which is not the field it uses on WRF.
    met = write_met(tmp_path / "MET.nc", [[100.0]], lat=[40.9], lon=[14.1])
    with pytest.raises(ValueError, match="single cell"):
        forecast_statics(statics_tif, met)


def test_a_met_stored_lon_first_gives_the_same_height(statics_tif, met_nc, tmp_path):
    # GLIDE-SOL transposes a (lon, lat) field (`utci_process.py:187-188`).
    lon_first = tmp_path / "MET_lon_first.nc"
    with xr.open_dataset(met_nc) as ds:
        ds.transpose("time", "lon", "lat").to_netcdf(lon_first)
    stack, names = forecast_statics(statics_tif, lon_first)
    assert stack[names.index("hgt_minus_dem")] == pytest.approx(
        np.array([[175.0, 185.0], [35.0, 85.0]]), abs=1e-3
    )


def test_a_height_with_missing_cells_is_refused_as_missing(statics_tif, tmp_path):
    met = write_met(
        tmp_path / "MET.nc", [[0.0, np.nan], [200.0, 300.0]], lat=[40.8, 41.0], lon=[14.0, 14.2]
    )
    with pytest.raises(ValueError, match="not finite"):
        forecast_statics(statics_tif, met)


def test_a_height_without_a_time_axis_is_refused_as_such(statics_tif, tmp_path):
    met = tmp_path / "MET.nc"
    xr.Dataset(
        {"HGT": (("lat", "lon"), np.array([[0.0, 100.0], [200.0, 300.0]], "float32"))},
        coords={"lat": [40.8, 41.0], "lon": [14.0, 14.2]},
    ).to_netcdf(met)
    with pytest.raises(ValueError, match="no time axis"):
        forecast_statics(statics_tif, met)


def test_a_forecast_build_needs_no_usable_height_tif(city_dir, met_nc, tmp_path):
    # As the forecast tifs of Bari, Palermo and Pescara do (ADR 0014, amendment of 2026-10-29).
    write_raster(city_dir / "HGT_minus_DEM.tif", np.full((H, W), -9999.0), nodata=-9999.0)
    out = tmp_path / "forecast_statics.tif"
    build_statics(city_dir, out, hgt_from_met=True)
    stack, names = forecast_statics(out, met_nc)
    assert stack[names.index("hgt_minus_dem")] == pytest.approx(
        np.array([[175.0, 185.0], [35.0, 85.0]]), abs=1e-3
    )


def test_a_forecast_build_is_refused_by_the_historical_reader(city_dir, tmp_path):
    # Its height band is NaN until forecast_statics fills it from the MET.
    out = tmp_path / "forecast_statics.tif"
    build_statics(city_dir, out, hgt_from_met=True)
    with pytest.raises(ValueError, match="forecast_statics"):
        load_statics(out)
