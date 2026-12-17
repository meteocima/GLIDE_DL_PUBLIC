"""Shadow codes for the dates of the forecast cycles (issue #53; ADR 0011, 0017 amendments
of 2026-11-11).

A cycle's emulator inputs need GLIDE-SOL's shadows at every hour of the UTC dates its leads
0..48 touch, all 24 hours of each (t-1 and t-2 at leads 0-1 fall before the issue time). They
are computed as for the reference (`shadows`, `scripts/precompute_shadows.py`): GLIDE-SOL's
function at `TRAINING_CHAIN_COMMIT`, on the tiles of the cycle's own metfiles, from the
archive's rasters, sun at t-30 min. Shadows read Building_DSM, DEM, Trees, Walls and Aspect
only, byte-identical to the historical `fc` ones in the 8 reference cities
(`docs/research/forecast_cycles/statics_md5_20261029/`), so they serve both sides of the
forcing axis.

Layout under the store's forecast variant (`layout.forecast_store_paths`), read by
`sampling.PatchDataset` beside each cycle's target:
    shadows/{CITY}/{YYYYMMDDHH}/SHADOW_{YYYYMMDD}.tif   24 bands, uint8 shadow code
    shadows/{CITY}/{YYYYMMDDHH}/shadow_check.json       sunlit minus shaded UTCI at 12 UTC

The check reads GLIDE-SOL's UTCI of the cycle. Agreed cycles are refused unless the caller
declares the confirmatory run (`allow_agreed`): until then only completeness and finiteness
checks are allowed on them (ADR 0017, amendment of 2026-11-11, "No peeking").
"""

import datetime as dt
import json
import time
from dataclasses import dataclass
from pathlib import Path

import rasterio

from src.era5land.cycle_forcing import cycle_dir_name
from src.era5land.forecast_cycles import cycle_dates, refuse_agreed
from src.era5land.forecast_store import DEVELOPMENT_CYCLES
from src.era5land.layout import (
    FORECAST_ROOT,
    FORECAST_VARIANT,
    STORE_ROOT,
    forecast_cycle_paths,
    forecast_store_paths,
)
from src.era5land.sampling import store_city
from src.era5land.shadows import (
    CHECK_HOUR,
    SUN,
    ShadowCheckRecord,
    day_codes,
    fill_missing_checks,
    read_landuse,
    read_tile,
    sunlit_minus_shaded,
    tiles_from_metfiles,
    write_shadow_day,
)
from src.era5land.target_store import HOURS, day_file, is_complete_day


def cycles_to_compute(archived: list, asked=None, allow_agreed: bool = False) -> list:
    """The issue times to compute for one city: those `asked` (default `DEVELOPMENT_CYCLES`)
    that the city has `archived`, in the order asked. An agreed cycle asked for raises
    `AgreedCycleError` unless `allow_agreed` (ADR 0017, "No peeking")."""
    asked = list(DEVELOPMENT_CYCLES if asked is None else asked)
    refuse_agreed(asked, confirmatory=allow_agreed)
    return [c for c in asked if c in archived]


@dataclass(frozen=True)
class PlannedDay:
    """One city-date to compute, on `tiles`, and the cycles whose directories receive it."""

    day: dt.date
    tiles: tuple
    cycles: tuple


def plan_city_days(cycle_tiles: dict) -> list:
    """The city-dates to compute for one city's cycles (`{issue_time: tiles}`). A date's
    shadows depend on the statics, the sun and the tiles only, so a date shared by cycles cut
    on the same tiles is computed once and written to each; different tiles never share."""
    groups = {}
    for issue in sorted(cycle_tiles):
        tiles = tuple(cycle_tiles[issue])
        cores = tuple(t.core for t in tiles)
        for day in cycle_dates(issue):
            entry = groups.setdefault((day, cores), (tiles, []))
            entry[1].append(issue)
    return [
        PlannedDay(day, tiles, tuple(issues))
        for (day, _), (tiles, issues) in sorted(groups.items(), key=lambda kv: kv[0])
    ]


def precompute_city_cycles(
    city: str,
    cycles: list,
    *,
    shadow,
    forecast_root: Path = FORECAST_ROOT,
    store_root: Path = STORE_ROOT,
    device: str = "cuda",
    allow_agreed: bool = False,
) -> dict:
    """Shadow codes of one city's `cycles` (issue times), in the archive's spelling of
    `city`; `shadow` is `shadows.load_shadow_function()`'s result. Resumable: a complete
    file is skipped, and a date is computed only if some cycle still lacks it. Returns, per
    cycle, the days written and the seconds spent on the city.

    An agreed cycle raises `AgreedCycleError` before anything is read, unless
    `allow_agreed` (the confirmatory run, ADR 0017 "No peeking")."""
    refuse_agreed(cycles, confirmatory=allow_agreed)
    store = forecast_store_paths(store_root)
    city_dir = store_city(city)
    paths = {i: forecast_cycle_paths(forecast_root, city, i) for i in cycles}
    raster_dirs = {p.dsm.parent for p in paths.values()}
    if len(raster_dirs) != 1:
        raise ValueError(f"{city}: cycles read rasters from several directories {raster_dirs}")
    (raster_dir,) = raster_dirs
    with rasterio.open(raster_dir / "Building_DSM.tif") as src:
        shape, profile = src.shape, {"crs": src.crs, "transform": src.transform}
    cycle_tiles = {i: tiles_from_metfiles(paths[i].metfiles, shape) for i in cycles}
    out = {i: store.shadows / city_dir / cycle_dir_name(i) for i in cycles}
    targets = {i: store.root / city_dir / cycle_dir_name(i) for i in cycles}

    def shadow_file(issue, day):
        return out[issue] / day_file(day, "SHADOW")

    def complete(issue, day):
        return is_complete_day(shadow_file(issue, day), (HOURS, *shape), "uint8")

    def tags(issue):
        return {
            **shadow.tags(),
            "variant": FORECAST_VARIANT,
            "cycle": f"{issue:%Y-%m-%dT%H}",
            "tiles": json.dumps([t.core for t in cycle_tiles[issue]]),
            "tile_source": "metfiles",
            "sun": SUN,
        }

    landuse_cache = []

    def landuse():
        if not landuse_cache:
            landuse_cache.append(read_landuse(store.root / city_dir / "statics.tif", shape))
        return landuse_cache[0]

    records = {i: ShadowCheckRecord(out[i] / "shadow_check.json") for i in cycles}
    written = {i: 0 for i in cycles}
    for issue in cycles:  # the tags describe the code that writes: on disk before the first day
        if any(not complete(issue, d) for d in cycle_dates(issue)):
            records[issue].save(**tags(issue))

    t0 = time.time()
    loaded = (None, None)  # (tile cores, tile inputs): one tiling on the device at a time
    for planned in plan_city_days(cycle_tiles):
        pending = [i for i in planned.cycles if not complete(i, planned.day)]
        if not pending:
            continue
        cores = tuple(t.core for t in planned.tiles)
        if loaded[0] != cores:
            loaded = (None, None)  # free the previous tiling's GPU tensors before reading
            loaded = (cores, [read_tile(raster_dir, t, device=device) for t in planned.tiles])
        codes = day_codes(shadow.fn, loaded[1], shape, planned.day)
        for issue in pending:
            write_shadow_day(shadow_file(issue, planned.day), codes, profile, tags=tags(issue))
            written[issue] += 1
            target = targets[issue] / day_file(planned.day)
            records[issue].set(
                planned.day, sunlit_minus_shaded(codes[CHECK_HOUR], target, landuse())
            )
    del loaded
    seconds = round(time.time() - t0)

    for issue in cycles:
        days = cycle_dates(issue)
        if records[issue].missing(days):
            fill_missing_checks(records[issue], out[issue], targets[issue], landuse(), days)
        if written[issue]:
            records[issue].save(days_written_last_run=written[issue], seconds_last_run=seconds)
    return {"days_written": written, "seconds": seconds}
