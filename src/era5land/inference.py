"""Target-free inference: the delivered ensemble applied to a city with no GLIDE-SOL run
(ADR 0020, *user city* in `CONTEXT.md`).

A user city is its inputs alone, on the store's layout: the statics stack (`statics.tif`,
`statics.build_statics`), the sky view factor, the shadow code day files and the forcing.
`predict_hour` tiles the domain with 256-px patches 128 px apart, runs every member on each,
blends each member's median and scale with a Hann window and forms the mixture per pixel
afterwards (`evaluation.blend_members`, ADR 0017 Q26), exactly as the paper's maps are made.
Roofs, where GLIDE-SOL computes no UTCI, are NaN: a pixel is a roof where the building
height (DSM − DEM) is positive, the reference's own valid mask (`frame.static_features`).

The outputs are applications of the emulator, never verified results: the residual scale is
emulation uncertainty under identical forcing, not physical uncertainty (manuscript Q14)."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import default_collate

from src.era5land.ensemble import ensemble_fields
from src.era5land.evaluation import blend, domain_origins
from src.era5land.forcing import Forcing, has_conditioning, meteorological_conditioning
from src.era5land.sampling import shadow_channels
from src.era5land.statics import channel_names, statics_memmap
from src.era5land.target_store import day_file
from src.utils.cee_protocol import CEE_THRESHOLDS

PATCH, STRIDE = 256, 128  # the paper's blending (ADR 0017, Q26)
THRESHOLDS = CEE_THRESHOLDS  # the UTCI stress boundaries scored (ADR 0009)


# ADR 0018/0020 scope: Italian cities, May to September. Italy's extent, mainland and
# islands, as a box (lat 35.4-47.1, lon 6.6-18.5 rounded outward): a coarse guard against a
# city far from the training data, not a border test.
ITALY_LAT, ITALY_LON = (35.0, 47.5), (6.0, 19.0)
SEASON_MONTHS = range(5, 10)


class OutsideScope(ValueError):
    """The city or the hours lie outside the emulator's scope (ADR 0018, ADR 0020)."""


def scope_warnings(lat: float, lon: float, times, outside_scope: bool = False) -> list:
    """Why (`lat`, `lon`) and `times` are outside the scope, as sentences; raises
    `OutsideScope` on any unless `outside_scope`, then returns them for the output's
    metadata."""
    reasons = []
    if not (ITALY_LAT[0] <= lat <= ITALY_LAT[1] and ITALY_LON[0] <= lon <= ITALY_LON[1]):
        reasons.append(f"({lat:.2f}, {lon:.2f}) is outside Italy, where the emulator was trained")
    months = pd.DatetimeIndex(np.asarray(times)).month
    if not np.isin(months, list(SEASON_MONTHS)).all():
        reasons.append("hours outside May-September, the season the emulator was trained on")
    if reasons and not outside_scope:
        raise OutsideScope("; ".join(reasons) + " (pass outside_scope to run anyway)")
    return reasons


def threaded_fields(mu, sigma, nu, thresholds, threads=None, rows=64) -> dict:
    """`ensemble_fields` over `[M, H, W]` in chunks of `rows` rows on `threads` threads
    (default: up to 16): the same arrays, each pixel being independent; scipy's Student-t
    survival releases the GIL (measured: a Trento hour 250 s on one thread, 28 s on 16)."""
    if mu.shape[1] == 0:
        return ensemble_fields(mu, sigma, nu, thresholds)
    threads = threads or min(16, os.cpu_count() or 1)  # a shared host: at most 16
    starts = range(0, mu.shape[1], rows)
    with ThreadPoolExecutor(threads) as pool:
        parts = list(
            pool.map(
                lambda r: ensemble_fields(
                    mu[:, r : r + rows], sigma[:, r : r + rows], nu, thresholds
                ),
                starts,
            )
        )
    return {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}


@dataclass(frozen=True)
class UserCity:
    """One city's inputs: `shadows` is the directory of its `SHADOW_{YYYYMMDD}.tif` days.
    The meteorology is either a single-cell `forcing` (ERA5-Land, as in training: the same
    conditioning over the domain) or `hours` over a gridded NWP MET
    (`cycle_forcing.CycleHours.from_files`: the conditioning averaged over each patch's core,
    as on the forecast cycles)."""

    name: str
    statics: Path
    svf: Path
    shadows: Path
    forcing: Forcing | None = None
    hours: object = None  # sampling.Hours

    def __post_init__(self):
        if (self.forcing is None) == (self.hours is None):
            raise ValueError("a user city needs exactly one of `forcing` and `hours`")

    def location(self) -> tuple:
        """(lat, lon) the scope is judged at: the forcing cell, or the domain's centre."""
        if self.forcing is not None:
            return self.forcing.lat, self.forcing.lon
        return grid_centre(self.statics)


def grid_centre(raster: Path) -> tuple:
    """(lat, lon) of the centre of a raster's grid."""
    from pyproj import Transformer

    with rasterio.open(raster) as src:
        b = src.bounds
        to_lonlat = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    lon, lat = to_lonlat.transform(0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top))
    return float(lat), float(lon)


def roofs(static: np.ndarray) -> np.ndarray:
    """GLIDE-SOL's roofs, `Buildings > 0`, where it computes no UTCI, from a raw statics
    stack `[C, H, W]`: `Building_DSM = max(DEM, 0) + Buildings` and the stack's DEM is
    clamped at 0 (`era5land_reference.md` §2), so `Buildings = DSM − DEM`; 1 mm absorbs the
    float32 rounding of that difference. Equal to the reference's missing pixels in all 8
    cities (`tests/integration/test_release_inference.py`)."""
    names = channel_names()
    dsm, dem = static[names.index("building_dsm")], static[names.index("dem")]
    return (dsm - dem) > 1e-3


def patch_origins(shape, window):
    """The patches tiling the domain, those touching `window` = (row, col, h, w) only."""
    origins = domain_origins(shape, PATCH, STRIDE)
    if window is None:
        return origins
    r0, c0, h, w = window
    touching = (
        (origins[:, 0] < r0 + h)
        & (origins[:, 0] + PATCH > r0)
        & (origins[:, 1] < c0 + w)
        & (origins[:, 1] + PATCH > c0)
    )
    return origins[touching]


def _conditioning(city: UserCity, stamp: pd.Timestamp):
    """`origin -> conditioning vector` of the hour `stamp`."""
    if city.hours is not None:
        found = np.flatnonzero(pd.DatetimeIndex(city.hours.times) == stamp)
        if found.size != 1:
            raise ValueError(f"{city.name}: {stamp} is not an hour of the MET")
        k = int(found[0])
        return lambda origin: city.hours.vector(k, origin)
    row = pd.DatetimeIndex(city.forcing.times).get_indexer([stamp.to_datetime64()])
    if not has_conditioning(city.forcing, row)[0]:
        raise ValueError(f"{city.name}: {stamp} or the hours before it are not in the forcing")
    vector = meteorological_conditioning(city.forcing, int(row[0]))[0]
    return lambda origin: vector


@torch.no_grad()
def member_patches(
    city: UserCity, members: list, time, origins: np.ndarray, device="cpu", batch_size=8
) -> tuple:
    """Each member's median and scale on the 256-px patches at `origins` (top-left row,
    col), `[M, n, 1, p, p]` each, and each member's global ν `[M]`: the network's own output
    before any blending, from the city's inputs alone."""
    stamp = pd.Timestamp(time)
    conditioning_at = _conditioning(city, stamp)
    static = statics_memmap(city.statics)
    shape = static.shape[1:]
    shadow_path = city.shadows / day_file(stamp.date(), "SHADOW")
    members = [m.to(device).eval() for m in members]
    mu, sigma, nu = [[] for _ in members], [[] for _ in members], None
    with rasterio.open(city.svf) as svf_file, rasterio.open(shadow_path) as shadow_file:
        for f in (svf_file, shadow_file):
            if f.shape != shape:
                raise ValueError(f"{city.name}: {f.name} is not on the statics' grid")
        for i in range(0, len(origins), batch_size):
            samples = []
            for r, c in origins[i : i + batch_size]:
                win = Window(int(c), int(r), PATCH, PATCH)
                conditioning = conditioning_at((int(r), int(c)))
                samples.append(
                    {
                        "static": np.array(static[:, r : r + PATCH, c : c + PATCH]),
                        "conditioning": conditioning,
                        "svf": svf_file.read(1, window=win, masked=False)[None],
                        "shadow": shadow_channels(
                            shadow_file, stamp.hour + 1, conditioning, win, city.name
                        ),
                    }
                )
            batch = {k: v.to(device) for k, v in default_collate(samples).items()}
            outs = [m(batch) for m in members]
            for j, o in enumerate(outs):
                mu[j].append(o["median"].float().cpu().numpy())
                sigma[j].append(o["sigma"].float().cpu().numpy())
            if nu is None:  # one global ν per member
                nu = np.array([float(o["nu"].float().mean()) for o in outs])
    return (
        np.stack([np.concatenate(m) for m in mu]),
        np.stack([np.concatenate(s) for s in sigma]),
        nu,
    )


def predict_hour(
    city: UserCity,
    members: list,
    time,
    thresholds=THRESHOLDS,
    window=None,
    device="cpu",
    batch_size: int = 8,
    outside_scope: bool = False,
    threads: int | None = None,
) -> dict:
    """The ensemble's maps at one UTC hour: `median`, `residual_scale`, `ensemble_spread`
    (`[H, W]`, °C) and `exceedance` (`[H, W, K]`, P(UTCI > τ) for `thresholds`), NaN on
    roofs; over `window` = (row, col, h, w) when given, else the whole domain. Refuses an
    hour or a city outside the scope unless `outside_scope`; `scope` lists the reasons."""
    stamp = pd.Timestamp(time)
    scope = scope_warnings(*city.location(), np.array([stamp.to_datetime64()]), outside_scope)
    shape = statics_memmap(city.statics).shape[1:]
    origins = patch_origins(shape, window)
    mu, sigma, nu = member_patches(city, members, stamp, origins, device, batch_size)
    top, left = origins.min(axis=0)
    local_shape = tuple(origins.max(axis=0) + PATCH - (top, left))
    local = origins - (top, left)
    r0, c0, h, w = window if window is not None else (0, 0, *shape)
    crop = (slice(r0 - top, r0 - top + h), slice(c0 - left, c0 - left + w))
    mu_c = np.stack([blend(m, local, local_shape)[0][crop] for m in mu])
    sigma_c = np.stack([blend(s, local, local_shape)[0][crop] for s in sigma])
    fields = threaded_fields(mu_c, sigma_c, nu, thresholds, threads)
    roof = roofs(statics_memmap(city.statics)[:, r0 : r0 + h, c0 : c0 + w])

    def masked(x):
        return np.where(roof[..., None] if x.ndim == 3 else roof, np.nan, x).astype("float32")

    return {
        "median": masked(fields["median"]),
        "residual_scale": masked(fields["residual_scale"]),
        "ensemble_spread": masked(fields["epistemic_spread"]),
        "exceedance": masked(fields["exceedance"]),
        "thresholds": tuple(thresholds),
        "nu": nu,
        "scope": scope,
    }
