"""A user city end to end (ADR 0020): from the GLIDE-SOL preprocessor's rasters of a city and
its forcing to every input the emulator reads, then to its maps (`inference.predict_hour`).

    out/computed/{Walls,Aspect,HGT_minus_DEM}.tif   what a GLIDE-SOL run would make for itself
    out/statics.tif                                  the statics stack (`statics.build_statics`)
    out/SVF.tif                                      the total Sky View Factor
    out/shadows/SHADOW_{YYYYMMDD}.tif                24 hourly shadow codes per date
    out/user_city.json                               provenance: code, digests, device, scope

All computed by GLIDE-DL's own code (`physics`), equal bit for bit to GLIDE-SOL's at the
training commit (verified on an L40S); on another
GPU model the result may differ in the last bits of the Sky View Factor, which is recorded
and warned about, not refused (ADR 0020, D5). The meteorology is either a single-cell
ERA5-Land forcing (`forcing_builder.era5land_forcing`, or GLIDE-SOL's own; the height band from
its cell) or a gridded NWP MET (`forcing_builder.nwp_met`, with the MET of the run of the day
before; the height band from the MET's HGT, as on the forecast cycles). Walls, aspect, the SVF
and complete shadow days already in `out_dir` are kept (they depend on the rasters only, and a
directory prepared from other rasters is refused); the statics and the height band are rebuilt
on every run, as they depend on the meteorology.
"""

import json
import warnings
from pathlib import Path

import pandas as pd
import rasterio

from src.era5land.computed_inputs import load_computed_inputs, write_glide_sol_raster
from src.era5land.cycle_forcing import CycleHours
from src.era5land.digests import file_sha256
from src.era5land.forcing import load_forcing
from src.era5land.forecast_height import build_forecast_statics
from src.era5land.inference import PATCH, UserCity, grid_centre, scope_warnings
from src.era5land.physics.terrain import hgt_minus_dem
from src.era5land.sampling import CONDITIONING_CORE
from src.era5land.shadows import (
    SUN,
    day_codes,
    glide_sol_tiles,
    load_shadow_function,
    read_tile,
    training_chain_split,
    write_shadow_day,
)
from src.era5land.statics import build_statics
from src.era5land.target_store import HOURS, SVF_FILE, day_file, is_complete_day, write_day

COMPUTED_DIR = "computed"
SHADOW_DIR = "shadows"
PROVENANCE_FILE = "user_city.json"
VERIFIED_GPU = "NVIDIA L40S"  # where the computed inputs were checked bit for bit


def prepare_user_city(
    raster_dir: Path,
    out_dir: Path,
    name: str,
    start,
    end,
    forcing: Path | None = None,
    device: str = "cuda",
    outside_scope: bool = False,
    met: Path | None = None,
    previous_met: Path | None = None,
) -> UserCity:
    """Every input of `name` for the UTC dates `start`..`end` (inclusive) into `out_dir`,
    from the preprocessor's rasters in `raster_dir` (read only) and either the single-cell
    `forcing` or a gridded NWP `met` (with `previous_met`, the run of the day before).
    Refuses a city or dates outside the scope unless `outside_scope`."""
    if (forcing is None) == (met is None):
        raise ValueError("give exactly one of a single-cell `forcing` and a gridded `met`")
    raster_dir, out_dir = Path(raster_dir).resolve(), Path(out_dir).resolve()
    forcing = Path(forcing).resolve() if forcing else None
    met = Path(met).resolve() if met else None
    previous_met = Path(previous_met).resolve() if previous_met else None
    days = [d.date() for d in pd.date_range(start, end, freq="D")]
    earlier = out_dir / PROVENANCE_FILE
    if earlier.exists():
        before = json.loads(earlier.read_text())
        if before["rasters"] != str(raster_dir) or before["city"] != name:
            # walls, aspect, the SVF and the shadows would be kept from the other rasters
            raise ValueError(
                f"{out_dir} holds {before['city']} from {before['rasters']}: use another --out"
            )
    code, shadow = load_computed_inputs(), load_shadow_function()
    fingerprint = code.fingerprint(device)
    if fingerprint["gpu"] != VERIFIED_GPU:
        warnings.warn(
            f"computed inputs on {fingerprint['gpu']}: bit-identity with GLIDE-SOL was verified "
            f"on {VERIFIED_GPU} only; the Sky View Factor may differ in its last bits",
            stacklevel=2,
        )

    computed = out_dir / COMPUTED_DIR
    computed.mkdir(parents=True, exist_ok=True)
    with rasterio.open(raster_dir / "Building_DSM.tif") as src:
        shape, grid = src.shape, {"crs": src.crs, "transform": src.transform}
    city = _city(name, out_dir, grid, forcing, met, previous_met)
    stamps = pd.DatetimeIndex([pd.Timestamp(d) for d in days]).values
    location = city.location() if forcing is not None else grid_centre(raster_dir / "DEM.tif")
    scope = scope_warnings(*location, stamps, outside_scope)
    statics = out_dir / "statics.tif"
    tiles = glide_sol_tiles(shape, *training_chain_split(shape))
    (out_dir / PROVENANCE_FILE).write_text(
        json.dumps(
            {
                "city": name,
                "rasters": str(raster_dir),
                "forcing": str(forcing) if forcing else None,
                "met": str(met) if met else None,
                "previous_met": str(previous_met) if previous_met else None,
                "meteorology_sha256": {
                    str(f): file_sha256(f) for f in (forcing, met, previous_met) if f is not None
                },
                "dates": [str(d) for d in days],
                "fingerprint": fingerprint,
                "shadow": shadow.tags(),
                "tiles": [t.core for t in tiles],
                "outside_scope": scope,
            },
            indent=2,
        )
        + "\n"
    )

    if not all((computed / f).exists() for f in ("Walls.tif", "Aspect.tif")):
        walls, aspect = code.walls_aspect(raster_dir)
        write_glide_sol_raster(computed / "Walls.tif", walls, grid)
        write_glide_sol_raster(computed / "Aspect.tif", aspect, grid)
    if forcing is not None:
        hgt_minus_dem(raster_dir / "DEM.tif", forcing, computed / "HGT_minus_DEM.tif")
        build_statics(raster_dir, statics, computed_dir=computed)
    else:
        build_forecast_statics(raster_dir, met, statics, computed_dir=computed)

    svf = out_dir / SVF_FILE
    if not is_complete_day(svf, (1, *shape), "float32"):
        values = code.sky_view_factor(raster_dir, device=device, tiles=tiles)
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"{name}: computed sky view factor outside [0, 1] or not finite")
        write_day(
            svf, values[None], grid,
            descriptions=["Sky View Factor, buildings and vegetation (computed)"],
            tags={"SOURCE": str(raster_dir), "code": fingerprint["code"]},
        )  # fmt: skip

    shadows = out_dir / SHADOW_DIR
    pending = [
        d for d in days
        if not is_complete_day(shadows / day_file(d, "SHADOW"), (HOURS, *shape), "uint8")
    ]  # fmt: skip
    if pending:
        tags = {**shadow.tags(), "tiles": json.dumps([t.core for t in tiles]), "sun": SUN}
        tags["tile_source"] = "rule"
        inputs = [read_tile(raster_dir, t, device=device, computed_dir=computed) for t in tiles]
        for day in pending:
            codes = day_codes(shadow.fn, inputs, shape, pd.Timestamp(day))
            write_shadow_day(shadows / day_file(day, "SHADOW"), codes, grid, tags=tags)

    return city


def _city(name, out_dir, grid, forcing, met, previous_met) -> UserCity:
    common = dict(
        name=name,
        statics=out_dir / "statics.tif",
        svf=out_dir / SVF_FILE,
        shadows=out_dir / SHADOW_DIR,
    )
    if forcing is not None:
        return UserCity(**common, forcing=load_forcing(Path(forcing)))
    hours = CycleHours.from_files(
        Path(met), previous_met, grid["transform"], grid["crs"], PATCH, CONDITIONING_CORE
    )
    return UserCity(**common, hours=hours)


def open_user_city(out_dir: Path) -> UserCity:
    """A user city prepared before, from its directory and the meteorology it recorded."""
    out_dir = Path(out_dir)
    record = json.loads((out_dir / PROVENANCE_FILE).read_text())
    with rasterio.open(out_dir / "statics.tif") as src:
        grid = {"crs": src.crs, "transform": src.transform}
    return _city(
        record["city"], out_dir, grid, record["forcing"], record["met"], record["previous_met"]
    )
