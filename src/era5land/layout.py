"""Where the reference lives and where the emulator's store is written."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from src.era5land import site

# The machine's roots (issue #61: configs/site/{site}.yaml). The store is on every machine
# that trains or scores; the reference and the forecast archive only where they are kept
# (elsewhere a `site.MissingPath`, which raises `MissingRoot` when used).
SITE = site.current()
REFERENCE_ROOT = SITE.optional("reference_root")
STORE_ROOT = SITE.optional("store_root")
# Store directory names; VENEZIA is Venezia-Mestre (see sampling.store_city).
CITIES = ["BOLOGNA", "NAPOLI", "PALERMO", "PESCARA", "ROMA", "TORINO", "TRENTO", "VENEZIA"]
YEARS = list(range(2013, 2024))
# The historical `fc` re-run's solver: 07117d2 + patch 9273cb5b equals this commit file by
# file (`era5land_reference.md` §11), so the training targets come from it.
TRAINING_CHAIN_COMMIT = "48228836e7b914cc97fa39008abab6ddc283a0fc"


@dataclass(frozen=True)
class Variant:
    inputs: str  # per-city rasters and forcing, `{city}` filled in
    runs: str  # per-city outputs, one directory per year
    has_uhi: bool  # whether the forcing carries UHI_CYCLE
    # Whether the run's tiles can be read from its metfile names (one layout per year);
    # the first delivery's ROMA 2013/2022 directories mix two layouts.
    tiles_from_metfiles: bool


# The reference's deliveries (docs/research/era5land_reference.md §1.1 and §10):
# base: the first, UHI_CYCLE zero; uhi: its UHI re-run (2026-10-12, superseded before it
# finished); fc: the re-run of 2026-10-13 with the forecast chain's code and statics, the
# training reference.
VARIANTS = {
    "base": Variant("{city}_for_solweig", "runs", has_uhi=False, tiles_from_metfiles=False),
    "uhi": Variant("{city}_for_solweig_uhi", "runs_uhi", has_uhi=True, tiles_from_metfiles=False),
    "fc": Variant("{city}_for_solweig_fc", "runs_fc", has_uhi=True, tiles_from_metfiles=True),
}
DEFAULT_VARIANT = "fc"


@dataclass(frozen=True)
class VariantPaths:
    inputs: Path
    runs: Path


def variant_paths(variant: str, city: str, reference_root: Path = REFERENCE_ROOT) -> VariantPaths:
    spec = VARIANTS[variant]
    root = Path(reference_root)
    return VariantPaths(root / spec.inputs.format(city=city), root / spec.runs / city)


@dataclass(frozen=True)
class StorePaths:
    root: Path  # {CITY}/statics.tif, forcing.nc, {YEAR}/UTCI_*.tif, SVF.tif
    shadows: Path  # {CITY}/{YEAR}/SHADOW_*.tif


def store_paths(variant: str, store_root: Path = STORE_ROOT) -> StorePaths:
    """One variant's part of the emulator's store; shadows are per variant because they
    depend on its statics."""
    VARIANTS[variant]  # an unknown variant raises here, not at the first read
    root = Path(store_root) / variant
    return StorePaths(root, root / "shadows")


# The store's forecast variant (ADR 0017, amendment of 2026-11-11): WRF-Italy forecast cycles
# in the reference's layout (ADR 0015), one directory per cycle where the reference has one
# per year (issue #52).
FORECAST_VARIANT = "wrf_italy"


def forecast_store_paths(store_root: Path = STORE_ROOT) -> StorePaths:
    """The forecast cycles' part of the store: `{CITY}/statics.tif` and
    `{CITY}/{YYYYMMDDHH}/`; shadows per cycle under `shadows/{CITY}/{YYYYMMDDHH}/`."""
    root = Path(store_root) / FORECAST_VARIANT
    return StorePaths(root, root / "shadows")


# The reference author's forecast cycles, run with the aligned chain (research §11).
FORECAST_ROOT = SITE.optional("forecast_root")
FORECAST_RUN_HOURS = 48


@dataclass(frozen=True)
class ForecastCyclePaths:
    met: Path  # the cycle's forcing, as FORECAST_UTCI built it
    metfiles: Path  # the solver's per-tile metfiles, `metfile_{r0}_{r1}_{c0}_{c1}.txt`
    run_dir: Path  # complete.json and the daily UTCI_{YYYYMMDD}.tif
    dsm: Path  # the city's Building_DSM.tif, whose shape GLIDE-SOL tiles


def forecast_cycle_paths(root: Path, city: str, issue_time: datetime) -> ForecastCyclePaths:
    """Where one cycle lives, named after its period `{start}__{end}` (`%Y_%m_%d_%H`)."""
    end = issue_time + timedelta(hours=FORECAST_RUN_HOURS)
    period = f"{issue_time:%Y_%m_%d_%H}__{end:%Y_%m_%d_%H}"
    data = Path(root) / "data" / f"{city}_for_solweig"
    return ForecastCyclePaths(
        met=data / f"MET_{city}_{period}.nc",
        metfiles=data / f"metfiles_{city}_{period}_{period}",
        run_dir=Path(root) / "runs" / city / period,
        dsm=data / "Building_DSM.tif",
    )


# ERA5-Land forcing of the 2026 cycle dates (ADR 0017, third amendment of 2026-11-11; #54):
# built by Andrea Zonato with GLIDE-SOL's preprocessor, the 8 reference cities only.
ERA5LAND_2026_ROOT = FORECAST_ROOT / "era5land_2026"


@dataclass(frozen=True)
class Era5Land2026Paths:
    # the city's series, 2026-08-03 00 → 09-09 23 UTC: extended on 2026-12-14 for the
    # 09-06 cycle, equal on every hour to the earlier file that ended on 09-03 23 UTC
    continuous: Path
    cycle: Path  # issue → +48 h, UHI_CYCLE on the WRF cycle's window
    run_dir: Path  # GLIDE-SOL forced by it on the cycle (reference chain, old WindCoeff)


def era5land_2026_paths(root: Path, city: str, issue_time: datetime) -> Era5Land2026Paths:
    """Where one city's ERA5-Land 2026 forcing lives; `city` in the reference's spelling
    (`TRENTO`, `VENEZIA`)."""
    end = issue_time + timedelta(hours=FORECAST_RUN_HOURS)
    d = Path(root) / f"{city}_for_solweig_fc"
    return Era5Land2026Paths(
        continuous=d / f"era5-land_{city}_20260803_20260909.nc",
        cycle=d / "cycles" / f"era5-land_{city}_{issue_time:%Y_%m_%d_%H}__{end:%Y_%m_%d_%H}.nc",
        run_dir=Path(root) / "runs" / city / f"{issue_time:%Y_%m_%d_%H}__{end:%Y_%m_%d_%H}",
    )
