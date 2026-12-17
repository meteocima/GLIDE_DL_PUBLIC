"""Shadow codes precomputed as GLIDE-SOL shades (ADR 0011, amended; ADR 0020).

GLIDE-SOL computes shadows inside each run and never saves them. This module
recomputes them exactly as the reference saw them, from the reference's rasters:

- the function is GLIDE-DL's own (`physics.sun_shadows`, the default since ADR 0020),
  equal bit for bit to GLIDE-SOL's `shadowingfunction_wallheight_23` at the training
  chain's commit, or that function itself (`load_shadow_function(GLIDE_SOL_SOURCE)`, the
  vendored oracle; stores before 2026-12-16 were computed with it); which code ran, the
  SHA-256 of its normalized source and the GLIDE-SOL commit are recorded;
- on GLIDE-SOL's tiles with its 10-cell halo, clipped at the domain edge, each
  tile's core written into the city mosaic, so the seams match the target's;
- inputs read as GLIDE-SOL reads them (nodata and non-finite → 0, DSM and DEM
  clamped at 0, negative trees zeroed) and handed to the function as GLIDE-SOL's
  `Solweig_2022a_calc` hands them: the vegetation is `vegdsm = trees + dsm` and
  `vegdsm2 = trees/4 + dsm`, 0 where there is no tree, while `bush` and `amaxvalue`
  come from `vegdem = trees + dem` (utci_process.py:1239-1251, call at :2161-2183). Passing
  `vegdem` instead codes open ground as vegetation shadow wherever the terrain rises
  toward the sun (issue #36);
- the sun at the stamp minus 30 min, at the lower-left corner of the tile's core,
  3 m altitude (or the tile's median DEM when that is ≤ 0), zenith capped at 89°,
  azimuth unrotated; shadows only while the sun is above the horizon.

Each pixel-hour is a 2-bit **shadow code**: bit 0 = sunlit by buildings (`sh`), bit 1 =
sunlit by vegetation (`vegsh`). GLIDE-SOL clears the vegetation shadow under a building
shadow, so by day the codes are 1 (vegetation shadow), 2 (building shadow) and 3
(sunlit); 0 occurs only with the sun down: no direct beam. GLIDE-SOL's radiation uses
`sh − (1 − vegsh)(1 − psi)`, a function of the two bits.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
import torch

from src.era5land.forcing import SUN_OFFSET, WINDOW, conditioning_names, solar_geometry
from src.era5land.layout import TRAINING_CHAIN_COMMIT, VARIANTS
from src.era5land.statics import LANDUSE_CLASSES, raster_path
from src.era5land.target_store import HOURS, NODATA, SCALE, day_file, write_day

REPO = Path(__file__).resolve().parents[2]
# GLIDE-SOL's own function, vendored (ADR 0020): the parity tests' oracle, absent from the
# model-only release (issue #64), so only a path here; `glide_sol_code` reads it on demand.
GLIDE_SOL_SOURCE = REPO / "vendor" / "glide_sol" / "src" / "solweig.py"
SHADOW_FUNCTION = "shadowingfunction_wallheight_23"
HALO = 10  # SOLWEIG_TILE_PAD_CELLS (config.py:74)
ZENITH_CAP = 89.0  # sun_position.py:981-982
SUN_ALTITUDE_M = 3.0  # utci_process.py:1040-1044
RASTERS = ("Building_DSM", "DEM", "Trees", "Walls", "Aspect")
METFILE = re.compile(r"metfile_(\d+)_(\d+)_(\d+)_(\d+)\.txt")
CHANNELS = ["lit_by_buildings", "lit_by_vegetation"]  # what `decode` returns, in order
# Hours whose shadows enter the hour t (ADR 0011 amendment of 2026-10-15): GLIDE-SOL's
# ground-emission filter weighs t-1 by 19 % and t-2 by 4.7 % at steady state
# (solweig.py:465-467), per pixel.
LAGS = (0, -1, -2)
LAGGED_CHANNELS = [f"{name}_{lag:+d}h" for lag in LAGS for name in CHANNELS]
# where the conditioning vector carries the sun of each shadow lag (the hour before 00 UTC check)
_SUN_AT = {lag: conditioning_names().index(f"sun_elevation_{lag:+d}h") for lag in LAGS}

# The first delivery ran 4 tiles per city, ROMA 2013 and 2022 16; its cuts are GLIDE-SOL's
# rule for those counts (`training_chain_split`, checked against every city's metfiles).
FIRST_DELIVERY_TILES = 4
FIRST_DELIVERY_TILES_BY_YEAR = {("ROMA", 2013): 16, ("ROMA", 2022): 16}


@dataclass(frozen=True)
class Tile:
    core: tuple  # (r0, r1, c0, c1) written to the mosaic
    padded: tuple  # the core plus the halo, clipped at the domain: what the function sees

    def core_in_padded(self) -> tuple:
        """The core as slices of the padded tile."""
        r0, r1, c0, c1 = self.core
        pr, pc = r0 - self.padded[0], c0 - self.padded[2]
        return slice(pr, pr + r1 - r0), slice(pc, pc + c1 - c0)


# The training chain's tiling: 4 GPUs x 4 tiles, with --one-tile-per-gpu and allowed totals
# {16} (docs/research/glide_sol_tiling.md), every city and year of the `fc` re-run.
TRAINING_CHAIN_TILES = 16


def training_chain_split(shape, ntiles: int = TRAINING_CHAIN_TILES) -> tuple:
    """Where GLIDE-SOL cuts a domain into `ntiles` tiles: the row and column cuts, interior
    only. The grid is the factorisation with the most nearly square tiles, ties broken as
    GLIDE-SOL does, and each axis a balanced partition, the first bands one pixel longer
    (GLIDE-SOL 4822883 `src/tiling.py:16-56`)."""
    rows, cols = shape
    best = None
    for r in (d for d in range(1, ntiles + 1) if ntiles % d == 0):
        c = ntiles // r
        h, w = rows / r, cols / c
        # third sort key, after the two aspect scores: 0 when the grid has more bands along
        # the longer side (columns for a square domain), as GLIDE-SOL's `prefer_ok`
        # (GLIDE-SOL 4822883 `src/tiling.py:28-32`)
        prefer_ok = int((cols >= rows and c < r) or (rows > cols and r < c))
        key = (abs(math.log(h / w)), abs(h - w) / max(h, w), prefer_ok, r, c)
        best = min(best, key) if best else key
    *_, r, c = best

    def cuts(n, parts):
        base, rem = divmod(n, parts)
        edges = np.cumsum([base + (i < rem) for i in range(parts)])
        return [int(e) for e in edges[:-1]]

    return cuts(rows, r), cuts(cols, c)


def glide_sol_tiles(shape, row_splits, col_splits, halo=HALO) -> list:
    h, w = shape
    rows, cols = [0, *row_splits, h], [0, *col_splits, w]
    tiles = []
    for r0, r1 in zip(rows, rows[1:]):
        for c0, c1 in zip(cols, cols[1:]):
            padded = (max(r0 - halo, 0), min(r1 + halo, h), max(c0 - halo, 0), min(c1 + halo, w))
            tiles.append(Tile((r0, r1, c0, c1), padded))
    return tiles


def city_tiles(city: str, year: int, shape) -> list:
    """The first delivery's tiles (`base`, `uhi`): 4 per city, 16 for ROMA 2013 and 2022."""
    ntiles = FIRST_DELIVERY_TILES_BY_YEAR.get((city, year), FIRST_DELIVERY_TILES)
    return glide_sol_tiles(shape, *training_chain_split(shape, ntiles))


def tiles_from_metfiles(metfiles_dir: Path, shape, halo=HALO) -> list:
    """A run's tiles, read from its `metfile_{r0}_{r1}_{c0}_{c1}.txt` names.

    The re-run of 2026-10-13 (`fc`) splits every city into 16 tiles; reading them from
    the run itself keeps the shadows on the tiles that produced the target. The names
    must partition the domain exactly, otherwise this raises (the first delivery's ROMA
    2013 directory holds both its 4- and its 16-tile names).
    """
    cores = []
    for f in sorted(Path(metfiles_dir).glob("metfile_*.txt")):
        match = METFILE.fullmatch(f.name)
        if match is None:
            raise ValueError(
                f"{f}: not a metfile_{{r0}}_{{r1}}_{{c0}}_{{c1}}.txt name, cannot partition"
            )
        cores.append(tuple(int(v) for v in match.groups()))
    rows = sorted({r for r0, r1, _, _ in cores for r in (r0, r1)})
    cols = sorted({c for _, _, c0, c1 in cores for c in (c0, c1)})
    tiles = glide_sol_tiles(shape, rows[1:-1], cols[1:-1], halo) if cores else []
    if not cores or rows[0] != 0 or cols[0] != 0 or sorted(cores) != sorted(t.core for t in tiles):
        raise ValueError(f"{metfiles_dir}: metfile windows do not partition a {shape} domain")
    return tiles


def tile_cuts(tiles: list) -> tuple:
    """The interior row and column cuts of a partition, as `training_chain_split` gives them."""
    rows = sorted({t.core[0] for t in tiles} - {0})
    cols = sorted({t.core[2] for t in tiles} - {0})
    return rows, cols


def metfiles_dir(inputs: Path, year: int) -> Path:
    """The run's metfile directory for one season, inside the variant's inputs."""
    found = sorted(Path(inputs).glob(f"metfiles_*_{year}_05_01_*"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"expected one metfile directory for {year} in {inputs}, found {found}"
        )
    return found[0]


@dataclass(frozen=True)
class ShadowFunction:
    """The sun-shadow function a shadow store was computed with, and what identifies it:
    GLIDE-DL's own (`physics.sun_shadows`, the default since ADR 0020) or GLIDE-SOL's."""

    fn: object
    source: Path
    sha256: str  # of the function's normalized source
    commit: str  # the GLIDE-SOL commit it is (GLIDE-SOL's) or equals bit for bit (GLIDE-DL's)
    code: str = "glide-sol"  # "glide-dl" or "glide-sol"

    def tags(self) -> dict:
        # Paths inside this repository are written relative to it, so no machine's path
        # enters an output (ADR 0020, D16); the code, digest and commit identify the function.
        source = Path(self.source).resolve()
        repo = REPO
        return {
            "shadow_code": self.code,
            "shadow_source": str(source.relative_to(repo))
            if source.is_relative_to(repo)
            else str(self.source),
            "shadow_function_sha256": self.sha256,
            "glide_sol_commit": self.commit,
        }


def commit_option(value: str) -> str | None:
    """`--glide-sol-commit` as `load_shadow_function` takes it: `none` is the working copy of
    a git source; the vendored copy (the default) is always its own commit."""
    return None if value.lower() == "none" else value


def _rewritten_shadow(dsm, vegdsm, vegdsm2, azimuth, altitude, scale, amax, bush, walls, aspect):
    """GLIDE-DL's sun shadows with GLIDE-SOL's signature and output order (`vegsh, sh`)."""
    from src.era5land.physics.sun_shadows import sun_shadows

    if float(bush.max()) != 0.0:
        raise ValueError("bushes are not supported: GLIDE-SOL's own inputs never have any")
    sh, vegsh = sun_shadows(dsm, vegdsm, vegdsm2, azimuth, altitude, scale, amax)
    return vegsh, sh


def load_shadow_function(
    source: Path | None = None, commit: str | None = TRAINING_CHAIN_COMMIT
) -> ShadowFunction:
    """The shadow function. By default GLIDE-DL's own (`physics.sun_shadows`, ADR 0020
    D20-D22), equal bit for bit to GLIDE-SOL's at the training commit; its record carries
    the digest of GLIDE-DL's source and the GLIDE-SOL commit it equals.

    With `source`, GLIDE-SOL's own function, compiled from that file (`glide_sol_code`; the
    vendored copy, `GLIDE_SOL_SOURCE`, is the parity tests' oracle). Its only decorator,
    `torch.no_grad`, is reapplied; any other decorator raises. A git source is read at
    `commit`, so a working copy moved on does not change the function (issue #36: 4822883 →
    99027ba during the recompute); `commit=None` reads its working copy and records its
    HEAD, "-dirty" if the file has local changes."""
    if source is None:
        from src.era5land.digests import source_sha256
        from src.era5land.physics import sun_shadows as module

        digest = source_sha256(module)
        return ShadowFunction(
            fn=_rewritten_shadow,
            source=Path(module.__file__),
            sha256=digest,
            commit=TRAINING_CHAIN_COMMIT,
            code="glide-dl",
        )
    from src.era5land.glide_sol_code import load_functions  # the oracle only (issue #64)

    code = load_functions(source, [SHADOW_FUNCTION], commit)
    return ShadowFunction(
        fn=code[SHADOW_FUNCTION],
        source=Path(source),
        sha256=code.sha256[SHADOW_FUNCTION],
        commit=code.commit,
    )


@dataclass
class TileInputs:
    tile: Tile
    dsm: torch.Tensor
    vegdsm: torch.Tensor  # the function's `vegdem` argument, as GLIDE-SOL passes it
    vegdsm2: torch.Tensor
    bush: torch.Tensor
    walls: torch.Tensor
    aspect: torch.Tensor  # radians
    amaxvalue: float
    scale: float  # pixels per metre
    sun_altitude_m: float
    lonlat: tuple  # lower-left corner of the core

    @classmethod
    def from_arrays(cls, dsm, dem, trees, walls, aspect_deg, tile, scale, lonlat, device="cpu"):
        """From the padded tile's arrays, as GLIDE-SOL prepares them (utci_process.py:1239-1251)."""

        def tensor(a):
            a = np.asarray(a, dtype="float32")
            return torch.from_numpy(np.where(np.isfinite(a), a, 0.0).astype("float32")).to(device)

        dsm, dem, trees = tensor(dsm).clamp(min=0), tensor(dem).clamp(min=0), tensor(trees)
        trees[trees < 0] = 0
        vegdem = trees + dem
        vegdem2 = trees * 0.25 + dem
        vegdsm = trees + dsm
        vegdsm[vegdsm == dsm] = 0
        vegdsm2 = trees * 0.25 + dsm
        vegdsm2[vegdsm2 == dsm] = 0
        median_dem = float(torch.median(dem))
        return cls(
            tile=tile,
            dsm=dsm,
            vegdsm=vegdsm,
            vegdsm2=vegdsm2,
            bush=torch.logical_not(vegdem2 * vegdem) * vegdem,
            walls=tensor(walls),
            aspect=tensor(aspect_deg) * np.pi / 180.0,
            amaxvalue=float(torch.maximum(dsm.max(), vegdem.max())),
            scale=scale,
            sun_altitude_m=SUN_ALTITUDE_M if median_dem > 0 else median_dem,
            lonlat=lonlat,
        )


def read_tile(city_dir: Path, tile: Tile, device="cuda", computed_dir=None) -> TileInputs:
    """One padded tile of the reference's rasters, read as GLIDE-SOL reads them; a raster
    present in `computed_dir` is read from there (`statics.raster_path`)."""
    city_dir = Path(city_dir)
    r0, r1, c0, c1 = tile.padded
    window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
    arrays, grids = {}, set()
    for name in RASTERS:
        with rasterio.open(raster_path(city_dir, f"{name}.tif", computed_dir)) as src:
            a = src.read(1, window=window, masked=False).astype("float32")
            if src.nodata is not None:
                a[a == src.nodata] = 0.0
            arrays[name] = a
            grids.add((src.crs, src.transform, src.shape))
    if len(grids) != 1:
        raise ValueError(f"{city_dir}: {RASTERS} are not on one grid")
    ((crs, transform, _),) = grids
    # Lower-left corner of the core, as GLIDE-SOL places the sun (utci_process.py:1030-1039).
    x, y = transform * (tile.core[2], tile.core[1])
    lon, lat = rasterio.warp.transform(crs, "EPSG:4326", [x], [y])
    return TileInputs.from_arrays(
        *(arrays[n] for n in RASTERS),
        tile=tile,
        scale=1.0 / transform.a,
        lonlat=(lon[0], lat[0]),
        device=device,
    )


def tile_sun(inputs: TileInputs, times) -> tuple:
    """GLIDE-SOL's sun for this tile at each stamp: altitude and azimuth in degrees."""
    lon, lat = inputs.lonlat
    times = np.asarray(times, dtype="datetime64[ns]")
    alt, az = solar_geometry(times - SUN_OFFSET, lat, lon, altitude=inputs.sun_altitude_m)
    # Zenith in (89°, 90°] becomes 89° (sun_position.py:981-982).
    capped = (alt >= 0) & (alt < 90.0 - ZENITH_CAP)
    return np.where(capped, 90.0 - ZENITH_CAP, alt), az


def shadow_codes(fn, inputs: list, shape, altitude, azimuth) -> np.ndarray:
    """Shadow codes `[T, H, W]` (uint8); `altitude` and `azimuth` are `[tile, T]`."""
    altitude, azimuth = np.asarray(altitude), np.asarray(azimuth)
    out = np.zeros((altitude.shape[1], *shape), dtype="uint8")
    for t, alt, az in zip(inputs, altitude, azimuth, strict=True):
        r0, r1, c0, c1 = t.tile.core
        core = t.tile.core_in_padded()
        for k in np.flatnonzero(alt > 0):
            vegsh, sh, *_ = fn(
                t.dsm, t.vegdsm, t.vegdsm2, float(az[k]), float(alt[k]), t.scale,
                t.amaxvalue, t.bush, t.walls, t.aspect,
            )  # fmt: skip
            code = (sh > 0.5).to(torch.uint8) + 2 * (vegsh > 0.5).to(torch.uint8)
            out[k, r0:r1, c0:c1] = code[core].cpu().numpy()
    return out


# How the sun is placed for every tile (tags of the shadow files).
SUN = "stamp - 30 min, lower-left corner of each tile core, zenith capped at 89 deg"


def day_codes(fn, inputs: list, shape, day) -> np.ndarray:
    """Shadow codes `[24, H, W]` of one UTC date, every hour, GLIDE-SOL's sun per tile."""
    stamps = pd.date_range(day, periods=HOURS, freq="h").values
    suns = [tile_sun(t, stamps) for t in inputs]
    altitude = np.stack([s[0] for s in suns])
    azimuth = np.stack([s[1] for s in suns])
    return shadow_codes(fn, inputs, shape, altitude, azimuth)


def decode(code: np.ndarray) -> np.ndarray:
    """Shadow codes `[...]` as two channels `[2, ...]`, float32 (`CHANNELS`); the emulator
    takes them for each hour of `LAGS`."""
    return np.stack([code & 1, code >> 1]).astype("float32")


def shadow_channels(day, band, conditioning, window, city_name="") -> np.ndarray:
    """The shadow channels `[6, p, p]` of the hour at `band` (1-based, = UTC hour + 1) and
    the hours before it (`LAGS`), from the open shadow day file `day` in one read.
    An hour before 00 UTC is in the previous day's file, which may not be in the store
    (1 May); it is 22-23 UTC, night over Italy in MJJAS, so its code is 0 — checked against
    the forcing's sun rather than assumed, from the sun the conditioning carries for that
    hour: the window reaches further back than the shadow lags."""
    assert WINDOW[0] <= min(LAGS)
    bands = [band + lag for lag in LAGS]
    today = [b for b in bands if b >= 1]
    codes = dict(zip(today, day.read(today, window=window, masked=False)))
    for lag, b in zip(LAGS, bands):
        if b < 1 and conditioning[_SUN_AT[lag]] > 0:
            raise ValueError(f"{city_name}: sun up at the hour before 00 UTC; read the day before")
    night = np.zeros((window.height, window.width), dtype=np.uint8)
    return np.concatenate([decode(codes.get(b, night)) for b in bands])


def write_shadow_day(dst: Path, codes: np.ndarray, profile: dict, tags=None) -> None:
    """One city-day of shadow codes, 24 bands, laid out like the target store (ADR 0015)."""
    if codes.shape[0] != HOURS or codes.dtype != np.uint8:
        raise ValueError(f"expected {HOURS} uint8 hourly bands, got {codes.shape} {codes.dtype}")
    write_day(
        dst,
        codes,
        profile,
        tags={"CODE": "bit0 sunlit by buildings (sh), bit1 sunlit by vegetation (vegsh)"}
        | (tags or {}),
        descriptions=[f"{h:02d}:00 UTC" for h in range(HOURS)],
    )


CHECK_KEY = "sunlit_minus_shaded_12utc_by_landuse"
CHECK_MIN_KEY = "sunlit_minus_shaded_land_min"
# The first check (until 2026-10-28) averaged water with land: sunlit sea is cool, so in
# Napoli and Venezia it turned the difference negative whatever the shadows. Its values
# are dropped on load, so a rerun recomputes them.
LEGACY_CHECK_KEYS = ("sunlit_minus_shaded_utci_12utc", "sunlit_minus_shaded_min")
CHECK_HOUR = 12
WATER = 3  # landuse class (CONTEXT.md, Landuse; statics.LANDUSE_CLASSES)


LIT = 3  # shadow code of a sunlit pixel (both bits set); 1 and 2 are shaded, 0 is night
SHADED = (1, 2)


def landuse_check(codes_hour: np.ndarray, utci_raw: np.ndarray, landuse: np.ndarray) -> dict:
    """Mean reference UTCI of sunlit pixels minus that of shaded ones (by buildings or
    vegetation) at one hour, from the stored int16 target band `utci_raw`: strongly
    positive if the shadows are where GLIDE-SOL's were.

    Returns `{"land": ..., "1": ..., "2": ..., "3": ..., "4": ...}`. "land" is every
    landuse class but water: sunlit sea is cooler than shaded streets and would decide
    the sign in a coastal city. Each class is also read on its own. A value is None where
    the sunlit or the shaded set is empty."""
    valid = utci_raw != NODATA
    utci = utci_raw * SCALE
    lit, shaded = codes_hour == LIT, np.isin(codes_hour, SHADED)

    def difference(where):
        a, b = valid & where & lit, valid & where & shaded
        if not a.any() or not b.any():
            return None
        return round(float(utci[a].mean() - utci[b].mean()), 3)

    check = {"land": difference(landuse != WATER)}
    return check | {str(cls): difference(landuse == cls) for cls in LANDUSE_CLASSES}


def sunlit_minus_shaded(codes_hour: np.ndarray, target_file: Path, landuse: np.ndarray):
    """`landuse_check` at `CHECK_HOUR` against the store's target day; None while that
    day is not in the store yet."""
    if not Path(target_file).exists():
        return None
    with rasterio.open(target_file) as f:
        raw = f.read(CHECK_HOUR + 1, masked=False)
    return landuse_check(codes_hour, raw, landuse)


def sun_check_verdict(gaps: dict, expected: str) -> dict:
    """Shifted-sun check (ADR 0011): `gaps[sun][hour]` is the land gap with that sun
    placement. An hour passes only if `expected`'s gap is strictly the largest (a tie is
    no evidence), is None if no sun gives a gap (sun down), and the check passes only if
    some hour gives evidence and every such hour passes."""
    hours = gaps[expected].keys()
    by_hour = {}
    for hour in hours:
        mine = gaps[expected][hour]
        others = [g[hour] for sun, g in gaps.items() if sun != expected and g[hour] is not None]
        if mine is None:
            by_hour[hour] = None if not others else False
        else:
            by_hour[hour] = all(mine > other for other in others)
    evidence = [v for v in by_hour.values() if v is not None]
    return {"by_hour": by_hour, "passes": bool(evidence) and all(evidence)}


GLIDE_SOL_SUN = "glide_sol (t-30 min)"


def sun_placements(azimuth_turns: list[float] | None = None) -> dict:
    """Sun placements for the shifted-sun check: `{name: (stamp shift, azimuth turn in
    degrees)}`. The shift is added to the stamp handed to `tile_sun`, which subtracts
    `SUN_OFFSET` (30 min) itself, so +30 min puts the sun at the stamp.

    Without `azimuth_turns`: ADR 0011's six placements. With them: GLIDE-SOL's sun and
    one placement per non-zero turn, no time shift (a finer azimuth sweep)."""
    zero = np.timedelta64(0, "m")
    if azimuth_turns is None:
        return {
            GLIDE_SOL_SUN: (zero, 0.0),
            "stamp (t)": (SUN_OFFSET, 0.0),
            "t-60 min": (-SUN_OFFSET, 0.0),
            "azimuth +10 deg": (zero, 10.0),
            "azimuth -10 deg": (zero, -10.0),
            "azimuth reversed": (zero, 180.0),
        }
    turns = {f"azimuth {t:+g} deg": (zero, float(t)) for t in azimuth_turns if t != 0}
    return {GLIDE_SOL_SUN: (zero, 0.0)} | turns


def read_landuse(statics_file: Path, shape) -> np.ndarray:
    """The landuse band of the store's static stack (`statics.tif`), on the shadows' grid."""
    with rasterio.open(statics_file) as src:
        landuse = src.read(src.descriptions.index("landuse") + 1)
    if landuse.shape != tuple(shape):
        raise ValueError(f"{statics_file}: landuse {landuse.shape}, shadows {tuple(shape)}")
    return landuse


def run_tiles(variant: str, city: str, year: int, inputs: Path, shape) -> tuple:
    """The tiles of the run that produced the target: from the run's metfile names where
    the variant allows it (`fc`, 16 tiles), else from GLIDE-SOL's tiling rule with the first
    delivery's tile counts (`city_tiles`). Files written before 2026-10-26 say "table" for
    the latter: the hand-written cuts the rule now reproduces."""
    if VARIANTS[variant].tiles_from_metfiles:
        return tiles_from_metfiles(metfiles_dir(inputs, year), shape), "metfiles"
    return city_tiles(city, year, shape), "rule"


class ShadowCheckRecord:
    """A city-year's `shadow_check.json`: `sunlit_minus_shaded` at 12 UTC per day, plus
    the run's tags. Every `set` rewrites the file (atomically, via `.partial`), so an
    interrupted run keeps the values of the days it finished (issue #25)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.record = json.loads(self.path.read_text()) if self.path.exists() else {}
        for key in LEGACY_CHECK_KEYS:
            self.record.pop(key, None)
        self.values = dict(self.record.get(CHECK_KEY, {}))

    def missing(self, days) -> list:
        """The `days` with no value: absent, or None (target not in the store yet)."""
        return [d for d in days if self.values.get(str(d)) is None]

    def set(self, day, check) -> None:
        self.values[str(day)] = check
        self.save()

    def save(self, **fields) -> None:
        land = [v["land"] for v in self.values.values() if v and v["land"] is not None]
        self.record.update(
            fields,
            **{
                CHECK_MIN_KEY: min(land) if land else None,
                CHECK_KEY: dict(sorted(self.values.items())),
            },
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".partial")
        tmp.write_text(json.dumps(self.record, indent=2) + "\n")
        tmp.replace(self.path)


def fill_missing_checks(
    record: ShadowCheckRecord, shadow_dir: Path, target_dir: Path, landuse: np.ndarray, days
) -> int:
    """Compute the check for the `days` whose shadow file exists but whose value is absent
    or None (shadows written before their target was ingested, or by an interrupted run:
    issue #25), reading the 12 UTC band back from the shadow file. Returns how many were
    filled; a day still without its target stays None."""
    filled = 0
    for day in record.missing(days):
        shadow_file = Path(shadow_dir) / day_file(day, "SHADOW")
        if not shadow_file.exists():
            continue
        with rasterio.open(shadow_file) as f:
            codes_hour = f.read(CHECK_HOUR + 1, masked=False)
        check = sunlit_minus_shaded(codes_hour, Path(target_dir) / day_file(day), landuse)
        record.set(day, check)
        filled += check is not None
    return filled
