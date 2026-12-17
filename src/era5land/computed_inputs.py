"""Computed inputs: what a GLIDE-SOL run makes for itself, made here for a new city that has
the preprocessor's statics but no run (issue #24; ADR 0018 amendment of 2026-12-16;
`CONTEXT.md`, Computed input).

GLIDE-DL's own code computes them (`GlideDlInputs`, `physics`, ADR 0020), equal bit for bit
to GLIDE-SOL's at `TRAINING_CHAIN_COMMIT`, which `GlideSolInputs` runs from the vendored copy
(`glide_sol_code`) as the oracle:

- walls and wall aspect as `runtime._precompute_walls_aspect` makes them, over the whole
  domain: building walls from `findwalls` on DSM − DEM, terrain steps from the DEM's Horn
  gradient, the larger of the two, aspect from the DSM's gradient where there is a wall;
- the Sky View Factor as `utci_process.compute_utci` makes it: `shadow.svf_calculator` on
  each of the training chain's 16 tiles (`shadows.training_chain_split`) with its halo,
  the core kept;

and either is used only with a verification record that found it bit-identical to
GLIDE-SOL's runs under the same fingerprint (`require_verified`): the digests of the code
that ran, the GLIDE-SOL commit it is or equals, the GPU model, torch and CUDA.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import torch

from src.era5land.cycle_forcing import cycle_dir_name
from src.era5land.digests import source_sha256
from src.era5land.forecast_cycles import cycle_dates
from src.era5land.glide_sol_code import (
    GlideSolFunctions,
    function_digest,
    load_functions,
    read_settings,
)
from src.era5land.layout import (
    CITIES,
    FORECAST_VARIANT,
    STORE_ROOT,
    TRAINING_CHAIN_COMMIT,
    forecast_store_paths,
)
from src.era5land.sampling import store_city
from src.era5land.shadows import (
    GLIDE_SOL_SOURCE,
    HALO,
    SUN,
    day_codes,
    glide_sol_tiles,
    read_tile,
    training_chain_split,
    write_shadow_day,
)
from src.era5land.statics import build_statics
from src.era5land.target_store import HOURS, day_file, is_complete_day, write_day

# What a verification record has to cover, every check bit-identical (ADR 0018 amendment of
# 2026-12-16): walls and aspect in the 8 `fc` cities and the 4 new forecast cities, the Sky
# View Factor on every tile of Trento, Napoli (`fc`) and Bari (a forecast cycle).
INPUTS = ("walls", "aspect", "sky_view_factor")
NEW_FORECAST_CITIES = ["Bari", "Catania", "Firenze", "Milano"]
SVF_CITIES = ["TRENTO", "NAPOLI", "Bari"]
REQUIRED_CHECKS = frozenset(
    {(c, i) for c in CITIES + NEW_FORECAST_CITIES for i in ("walls", "aspect")}
    | {(c, "sky_view_factor") for c in SVF_CITIES}
)


class NotVerified(RuntimeError):
    """The computed inputs have no bit-identical verification under this fingerprint."""


def compare(computed: np.ndarray, reference: np.ndarray) -> dict:
    """How a computed float32 array differs from GLIDE-SOL's: identical means every value
    has the same bits (two NaN count as equal only with the same bits)."""
    computed, reference = np.asarray(computed), np.asarray(reference)
    if computed.shape != reference.shape:
        raise ValueError(f"shape {computed.shape} against {reference.shape}")
    if computed.dtype != np.float32 or reference.dtype != np.float32:
        raise ValueError(f"expected float32, got {computed.dtype} and {reference.dtype}")
    differing = computed.view(np.uint32) != reference.view(np.uint32)
    finite = np.isfinite(computed) & np.isfinite(reference)
    diff = np.abs(computed.astype("float64") - reference.astype("float64"))[differing & finite]
    return {
        "identical": not differing.any(),
        "n": int(differing.size),
        "n_differing": int(differing.sum()),
        # values finite on one side only (or NaNs with other bits): no size to measure
        "n_differing_not_finite": int((differing & ~finite).sum()),
        "max_abs_difference": float(diff.max()) if diff.size else 0.0,
    }


def verification_record(fingerprint: dict, checks: list) -> dict:
    """The record `require_verified` reads: the fingerprint the checks ran under, and each
    check (`city`, `input`, `compare`'s fields, anything else describing it)."""
    return {
        "fingerprint": fingerprint,
        "identical": bool(checks) and all(c["identical"] for c in checks),
        "checks": checks,
    }


def require_verified(record: dict, fingerprint: dict) -> None:
    """Raise `NotVerified` unless `record` covers every check of `REQUIRED_CHECKS`, every
    check is bit-identical, and it ran under exactly `fingerprint`."""
    differing = sorted(
        k for k in record["fingerprint"].keys() | fingerprint.keys()
        if record["fingerprint"].get(k) != fingerprint.get(k)
    )  # fmt: skip
    if differing:
        raise NotVerified(f"verified under another fingerprint: {differing} differ")
    failed = [c for c in record["checks"] if not c["identical"]]
    if failed:
        raise NotVerified(f"not bit-identical: {[(c['city'], c['input']) for c in failed][:10]}")
    missing = REQUIRED_CHECKS - {(c["city"], c["input"]) for c in record["checks"]}
    if missing:
        raise NotVerified(f"no check of {sorted(missing)}")


WALL_FUNCTIONS = ["findwalls", "_horn_gradients", "filter1Goodwin_as_aspect_v3"]
# GLIDE-SOL functions whose steps are reproduced below rather than called.
REPRODUCED = {"runtime": "_precompute_walls_aspect", "utci_process": "compute_utci"}
SETTINGS = [
    "SOLWEIG_TILE_PAD_CELLS",  # the halo of each tile (shadows.HALO)
    "SOLWEIG_TILE_PAD_FOR_COMPUTE",  # the SVF on the padded tile, the core kept
    "SOLWEIG_PATCH_OPTION",  # the sky vault's patches
    "SOLWEIG_STATIC_DTYPE",  # the statics' dtype on the GPU
]
# The branch of GLIDE-SOL's code reproduced here; any other setting raises.
EXPECTED_SETTINGS = {
    "SOLWEIG_TILE_PAD_CELLS": HALO,
    "SOLWEIG_TILE_PAD_FOR_COMPUTE": True,
    "SOLWEIG_STATIC_DTYPE": "fp32",
}


def require_usable_device(device) -> None:
    """GLIDE-SOL's `create_patches` and `shadow` (shadow.py:64, 232 at 4822883) put tensors
    on CUDA whenever a GPU is visible, whatever their inputs' device: the CPU works only with
    no GPU visible."""
    if torch.device(device).type == "cpu" and torch.cuda.is_available():
        raise ValueError(
            "GLIDE-SOL's functions move to CUDA whenever a GPU is visible: run on the GPU, "
            "or hide them with CUDA_VISIBLE_DEVICES= for the CPU"
        )


def _read_as_glide_sol(path: Path, window=None, clamp: bool = False) -> np.ndarray:
    """A raster as GLIDE-SOL reads it: float32, nodata and non-finite values 0, negative
    values 0 with `clamp` (runtime.py:350-361, utci_process.py:640-651, 690-693)."""
    with rasterio.open(path) as src:
        a = src.read(1, window=window, masked=False).astype("float32")
        if src.nodata is not None:
            a[a == src.nodata] = 0.0
    a[~np.isfinite(a)] = 0.0
    return np.where(a < 0.0, np.float32(0.0), a) if clamp else a


def tile_sky_view_factor(raster_dir: Path, total, device="cuda", tiles=None) -> np.ndarray:
    """The total Sky View Factor of a city, tile by tile as GLIDE-SOL computes it: each tile
    (by default the training chain's 16) on its padded window, its inputs prepared as
    GLIDE-SOL prepares them (utci_process.py:1240-1247), `total(amax, build, vegdsm, vegdsm2,
    bush, scale)` run on it and its core kept; NaN outside the tiles asked for."""
    raster_dir = Path(raster_dir)
    with rasterio.open(raster_dir / "Building_DSM.tif") as src:
        shape, scale = src.shape, 1.0 / src.transform.a
    if tiles is None:
        tiles = glide_sol_tiles(shape, *training_chain_split(shape))
    out = np.full(shape, np.nan, dtype="float32")
    for tile in tiles:
        r0, r1, c0, c1 = tile.padded
        window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)

        def tensor(name, clamp=False, window=window):
            a = _read_as_glide_sol(raster_dir / f"{name}.tif", window, clamp)
            return torch.from_numpy(a).to(device)

        build = tensor("Building_DSM", clamp=True)
        tree = tensor("Trees")
        dem = tensor("DEM", clamp=True)
        tree[tree < 0.0] = 0.0  # in place before the SVF (utci_process.py:1240)
        vegdem = tree + dem
        vegdem2 = torch.add(tree * 0.25, dem)
        bush = torch.logical_not(vegdem2 * vegdem) * vegdem
        vegdsm = tree + build
        vegdsm[vegdsm == build] = 0
        vegdsm2 = tree * 0.25 + build
        vegdsm2[vegdsm2 == build] = 0
        amaxvalue = torch.maximum(build.max(), vegdem.max())
        with torch.no_grad():
            svf = total(amaxvalue, build, vegdsm, vegdsm2, bush, scale)
        rows, cols = tile.core_in_padded()
        R0, R1, C0, C1 = tile.core
        out[R0:R1, C0:C1] = svf[rows, cols].float().cpu().numpy()
    return out


@dataclass(frozen=True)
class GlideSolInputs:
    """GLIDE-SOL's code for the inputs a run makes, read at one commit."""

    walls: GlideSolFunctions
    svf: GlideSolFunctions
    reproduced: dict  # "module.function" -> digest of the GLIDE-SOL steps reproduced here
    settings: dict  # walllimit and the `config.py` defaults those steps read

    def walls_aspect(self, raster_dir: Path) -> tuple:
        """Walls (m) and wall aspect (degrees, 0 = north) on the city's grid, float32, as
        `runtime._precompute_walls_aspect` writes them (runtime.py:329-436)."""
        raster_dir = Path(raster_dir)
        dsm = _read_as_glide_sol(raster_dir / "Building_DSM.tif")
        dem = _read_as_glide_sol(raster_dir / "DEM.tif", clamp=True)
        with rasterio.open(raster_dir / "Building_DSM.tif") as src:
            px_w, px_h = src.transform.a, src.transform.e
        dx = abs(px_w) if px_w != 0.0 else 1.0
        dy = abs(px_h) if px_h != 0.0 else dx
        limit = self.settings["walllimit"]
        relative = dsm - dem
        relative[relative < 0.0] = 0.0
        buildings = self.walls["findwalls"](relative, limit).astype(np.float32, copy=False)
        fy, fx = self.walls["_horn_gradients"](dem, dy, dx)
        terrain = np.hypot(fx, fy) * max(dx, dy)
        terrain[terrain < limit] = 0.0
        walls = np.maximum(buildings, terrain.astype(np.float32, copy=False))
        aspect = self.walls["filter1Goodwin_as_aspect_v3"](walls, (dy, dx), dsm)
        return walls.astype(np.float32, copy=False), aspect.astype(np.float32, copy=False)

    def sky_view_factor(self, raster_dir: Path, device="cuda", tiles=None) -> np.ndarray:
        """GLIDE-SOL's total Sky View Factor on the city's grid, float32: each tile (by
        default the training chain's 16) computed on its padded window and its core kept
        (utci_process.py:1240-1247, 1336-1383); NaN outside the tiles asked for."""

        def total(amaxvalue, build, vegdsm, vegdsm2, bush, scale):
            *_, svf = self.svf["svf_calculator"](
                self.settings["cfg.SOLWEIG_PATCH_OPTION"],
                amaxvalue, build, vegdsm, vegdsm2, bush, scale,
            )  # fmt: skip
            return svf

        return tile_sky_view_factor(raster_dir, total, device, tiles)

    def fingerprint(self, device="cuda") -> dict:
        """What identifies a computation: GLIDE-SOL's commit, the digest of every function
        run or reproduced, the digest of the methods here that reproduce it, the settings, the GPU model and the torch and CUDA versions."""
        device = torch.device(device)
        return {
            "commit": self.walls.commit,
            "sha256": self.walls.sha256 | self.svf.sha256 | self.reproduced,
            # this module's own reproduction of GLIDE-SOL's steps: an edit to it voids a record
            "reproduction": _reproduction_digests(),
            "constants": self.walls.constants | self.svf.constants | self.settings,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }


def _reproduction_digests() -> dict:
    """SHA-256 of the normalized source of the code here that reproduces GLIDE-SOL's steps."""
    return {
        fn.__qualname__: source_sha256(fn)
        for fn in (
            _read_as_glide_sol,
            tile_sky_view_factor,
            GlideSolInputs.walls_aspect,
            GlideSolInputs.sky_view_factor,
        )
    }


def load_glide_sol_inputs(
    source_dir: Path | None = None, commit: str = TRAINING_CHAIN_COMMIT
) -> GlideSolInputs:
    """GLIDE-SOL's code for walls, aspect and the Sky View Factor at `commit` (by default
    the training chain's), from its `src/` (by default the shadow function's directory).
    Raises if a setting is not the one the reproduced steps assume."""
    src = Path(source_dir) if source_dir is not None else Path(GLIDE_SOL_SOURCE).parent
    walls = load_functions(src / "walls_aspect.py", WALL_FUNCTIONS, commit)
    svf = load_functions(src / "shadow.py", ["svf_calculator"], commit)
    if walls.commit != svf.commit:
        raise ValueError(f"walls at {walls.commit}, SVF at {svf.commit}")
    config = read_settings(src / "config.py", SETTINGS, commit)
    wrong = {k: v for k, v in EXPECTED_SETTINGS.items() if config[k] != v}
    if wrong:
        raise ValueError(f"GLIDE-SOL settings {wrong} differ from {EXPECTED_SETTINGS}")
    return GlideSolInputs(
        walls=walls,
        svf=svf,
        reproduced={
            f"{module}.{name}": function_digest(src / f"{module}.py", name, commit)
            for module, name in REPRODUCED.items()
        },
        settings=read_settings(src / "walls_aspect.py", ["walllimit"], commit)
        | {f"cfg.{k}": v for k, v in config.items()},
    )


# GLIDE-DL's own computation of the inputs (ADR 0020, D20-D22), equal bit for bit to
# GLIDE-SOL's at the training commit (tests/unit/test_era5land_physics_*.py,
# tests/integration/test_physics_parity.py), which stays above as the oracle.
CODE = "glide-dl"


def physics_digests() -> dict:
    """SHA-256 of the normalized source of GLIDE-DL's computation of the inputs: an edit to
    any of it voids a verification record."""
    from src.era5land.physics import svf as svf_module
    from src.era5land.physics import walls as walls_module

    return {
        **{m.__name__: source_sha256(m) for m in (walls_module, svf_module)},
        **{
            f.__qualname__: source_sha256(f)
            for f in (_read_as_glide_sol, tile_sky_view_factor, GlideDlInputs.walls_aspect)
        },
    }


@dataclass(frozen=True)
class GlideDlInputs:
    """Walls, wall aspect and the Sky View Factor of a city computed by GLIDE-DL's own code
    (`src/era5land/physics`), with the same interface as the oracle `GlideSolInputs`."""

    def walls_aspect(self, raster_dir: Path) -> tuple:
        """Walls (m) and wall aspect (degrees, 0 = north) on the city's grid, float32."""
        from src.era5land.physics.walls import walls_and_aspect

        raster_dir = Path(raster_dir)
        dsm = _read_as_glide_sol(raster_dir / "Building_DSM.tif")
        dem = _read_as_glide_sol(raster_dir / "DEM.tif", clamp=True)
        with rasterio.open(raster_dir / "Building_DSM.tif") as src:
            px_w, px_h = src.transform.a, src.transform.e
        dx = abs(px_w) if px_w != 0.0 else 1.0
        dy = abs(px_h) if px_h != 0.0 else dx
        return walls_and_aspect(dsm, dem, dy, dx)

    def sky_view_factor(self, raster_dir: Path, device="cuda", tiles=None) -> np.ndarray:
        """The total Sky View Factor on the city's grid, float32, tile by tile."""
        from src.era5land.physics.svf import sky_view_factor

        return tile_sky_view_factor(raster_dir, sky_view_factor, device, tiles)

    def fingerprint(self, device="cuda") -> dict:
        """What identifies a computation: GLIDE-DL's code and its digests, the GLIDE-SOL
        commit it equals, the GPU model and the torch and CUDA versions."""
        device = torch.device(device)
        return {
            "code": CODE,
            "commit": TRAINING_CHAIN_COMMIT,  # the GLIDE-SOL commit the code equals
            "sha256": physics_digests(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }


def load_computed_inputs() -> GlideDlInputs:
    """GLIDE-DL's computation of a new city's inputs (the default everywhere since ADR 0020)."""
    return GlideDlInputs()


COMPUTED_DIR = "computed"  # beside the city's statics.tif: computed Walls.tif, Aspect.tif
PROVENANCE_FILE = "computed_inputs.json"
SVF_FILE = "SVF.tif"


def write_glide_sol_raster(dst: Path, data: np.ndarray, profile: dict) -> None:
    """Float32, nodata 0, on the city's grid, as `_precompute_walls_aspect` writes it."""
    partial = dst.with_name(dst.name + ".partial")
    with rasterio.open(
        partial, "w", driver="GTiff", dtype="float32", count=1, width=data.shape[1],
        height=data.shape[0], nodata=0.0, tiled=True, blockxsize=256, blockysize=256,
        compress="zstd", **profile,
    ) as out:  # fmt: skip
        out.write(data[None])
    os.replace(partial, dst)


def prepare_city(
    code: "GlideSolInputs | GlideDlInputs",
    shadow,
    source_dir: Path,
    city: str,
    record: dict,
    *,
    cycle: datetime,
    store_root: Path = STORE_ROOT,
    device="cuda",
) -> dict:
    """The computed inputs of a new city without a GLIDE-SOL run, from its preprocessor
    statics in `source_dir` (read only), into the store's forecast variant as `city`:

        {city}/computed/Walls.tif, Aspect.tif   as GLIDE-SOL writes them
        {city}/computed/computed_inputs.json    fingerprint, record, sources, outputs
        {city}/statics.tif                      the archive's rasters overlaid by computed/,
                                                height band NaN (no cycle ingested)
        {city}/SVF.tif                          GLIDE-SOL's total Sky View Factor
        shadows/{city}/{cycle}/SHADOW_{date}.tif  every date `cycle`'s leads touch

    `shadow` is `shadows.load_shadow_function()`'s result. Raises `NotVerified` before
    writing anything unless `record` verifies this code on this GPU model, and refuses a
    city whose archive already has Walls or Aspect (it had a run: use those). Complete
    shadow days and Sky View Factor are kept on a rerun, which is refused if the city was
    prepared under another fingerprint."""
    require_usable_device(device)
    source_dir = Path(source_dir)
    fingerprint = code.fingerprint(device)
    require_verified(record, fingerprint)
    if shadow.commit != fingerprint["commit"]:
        raise ValueError(f"shadow function at {shadow.commit}, inputs at {fingerprint['commit']}")
    present = [n for n in ("Walls.tif", "Aspect.tif") if (source_dir / n).exists()]
    if present:
        raise ValueError(f"{source_dir} has {present}: not a city without a GLIDE-SOL run")

    store, city = forecast_store_paths(store_root), store_city(city)
    city_dir, shadow_dir = store.root / city, store.shadows / city / cycle_dir_name(cycle)
    computed = city_dir / COMPUTED_DIR
    earlier = computed / PROVENANCE_FILE
    if earlier.exists() and json.loads(earlier.read_text())["fingerprint"] != fingerprint:
        # a rerun keeps complete SVF and shadow days: they would be claimed for this code
        raise ValueError(
            f"{city_dir} was prepared under another fingerprint ({earlier}): move it aside"
        )
    computed.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_dir / "Building_DSM.tif") as src:
        shape, grid = src.shape, {"crs": src.crs, "transform": src.transform}

    walls, aspect = code.walls_aspect(source_dir)
    write_glide_sol_raster(computed / "Walls.tif", walls, grid)
    write_glide_sol_raster(computed / "Aspect.tif", aspect, grid)
    build_statics(source_dir, city_dir / "statics.tif", hgt_from_met=True, computed_dir=computed)

    tiles = glide_sol_tiles(shape, *training_chain_split(shape))
    tags = {
        **shadow.tags(),
        "variant": FORECAST_VARIANT,
        "cycle": f"{cycle:%Y-%m-%dT%H}",
        "tiles": json.dumps([t.core for t in tiles]),
        "tile_source": "rule",
        "sun": SUN,
    }
    days = cycle_dates(cycle)
    provenance = {
        "issue": 24,
        "city": city,
        "source_dir": str(source_dir),
        "cycle": f"{cycle:%Y-%m-%dT%H}",
        "fingerprint": fingerprint,
        "verification_sha256": hashlib.sha256(
            json.dumps(record, sort_keys=True).encode()
        ).hexdigest(),
        "shadow": shadow.tags(),
        "tiles": [t.core for t in tiles],
        "outputs": {
            "walls": str(computed / "Walls.tif"),
            "aspect": str(computed / "Aspect.tif"),
            "statics": str(city_dir / "statics.tif"),
            "sky_view_factor": str(city_dir / SVF_FILE),
            "shadows": [str(shadow_dir / day_file(d, "SHADOW")) for d in days],
        },
    }
    # Provenance first, as the shadow tags are: a killed run still says what wrote its files.
    (computed / PROVENANCE_FILE).write_text(json.dumps(provenance, indent=2) + "\n")

    if not is_complete_day(city_dir / SVF_FILE, (1, *shape), "float32"):
        svf = code.sky_view_factor(source_dir, device=device, tiles=tiles)
        if not ((svf >= 0) & (svf <= 1)).all():
            raise ValueError(f"{city}: computed sky view factor outside [0, 1] or not finite")
        write_day(
            city_dir / SVF_FILE, svf[None], grid,
            descriptions=["Sky View Factor, buildings and vegetation (computed, issue #24)"],
            tags={"SOURCE": str(source_dir), "glide_sol_commit": fingerprint["commit"]},
        )  # fmt: skip

    pending = [
        d for d in days
        if not is_complete_day(shadow_dir / day_file(d, "SHADOW"), (HOURS, *shape), "uint8")
    ]  # fmt: skip
    if pending:
        inputs = [read_tile(source_dir, t, device=device, computed_dir=computed) for t in tiles]
        for day in pending:
            codes = day_codes(shadow.fn, inputs, shape, day)
            write_shadow_day(shadow_dir / day_file(day, "SHADOW"), codes, grid, tags=tags)
    return provenance
