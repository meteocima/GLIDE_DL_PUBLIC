"""ADR 0020, #63: the ERA5-Land forcing GLIDE-DL builds from a CDS time-series response does not
depend on how the response is held. earthkit hands it over as dask arrays, on which GLIDE-SOL's
UHI cycle returns zeros without a word (Trento, July 2018, 2026-12-16)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.era5land.physics.era5_forcing import era5_forcing


def cds_response(seed, days=6):
    """What `reanalysis-era5-land-timeseries` answers for one point: CDS names, J m-2."""
    rng = np.random.default_rng(seed)
    time = pd.date_range("2018-07-01", periods=24 * days, freq="h")
    hour = time.hour.to_numpy()
    n = len(time)
    t2m = 295 + 6 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.4, n)
    data = {
        "t2m": t2m,
        "d2m": t2m - rng.uniform(2, 12, n),
        "skt": t2m + rng.normal(1, 1, n),
        "sp": 92000 + rng.normal(0, 200, n),
        "ssrd": np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * rng.uniform(1e6, 3e6, n),
        "strd": rng.uniform(1.0e6, 1.4e6, n),
        "u10": rng.normal(0, 3, n),
        "v10": rng.normal(0, 3, n),
    }
    ds = xr.Dataset({k: ("valid_time", v) for k, v in data.items()}, coords={"valid_time": time})
    ds = ds.assign_coords(latitude=46.1, longitude=11.1)
    return ds


def test_a_lazy_cds_response_gives_the_same_forcing_as_a_loaded_one():
    # earthkit hands the CDS response over as dask arrays; GLIDE-SOL's UHI cycle returns zeros
    # on them without a word (Trento, July 2018, 2026-12-16), so the response is loaded first.
    pytest.importorskip("dask", reason="lazy answers come with the CDS extra (earthkit, dask)")
    raw = cds_response(0)
    args = dict(pixel_lat=46.1, pixel_lon=11.1, grid_height_m=864.25, z0_m=0.816, z0_city=0.45)
    loaded = era5_forcing(raw.copy(), **args)

    lazy = era5_forcing(raw.chunk(valid_time=48), **args)

    assert float(loaded["UHI_CYCLE"].max()) > 0
    for name in loaded.data_vars:
        assert np.array_equal(lazy[name].values, loaded[name].values), name
