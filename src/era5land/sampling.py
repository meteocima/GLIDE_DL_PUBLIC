"""Patches for training and evaluating the emulator, drawn from the ingested store.

`stage_split` turns the paper protocol (ADR 0012) into the cities and years of one
stage; `PatchDataset` draws `(city, hour, position)` samples from those and returns
the static stack, the meteorological conditioning and the UTCI target of each.

Sample `i` is a pure function of `(seed, stage, i)`, so the dataset holds no state that
DataLoader workers would have to share. One epoch is `n` samples: `EpochSampler`
hands out indices `epoch·n … epoch·n + n − 1`, a new draw every epoch, and the plain
sequential sampler hands out `0 … n − 1` every time, which is the fixed validation
set. The epoch travels in the index, so it reaches persistent workers too.

A city is drawn in proportion to its valid (non-roof) pixels times its hours, then an
hour and a patch position uniformly; all 24 hours are drawn, night included. Within
a city the position is uniform over the grid rather than over valid pixels, so
roof-heavy patches are drawn as often as open ones; the target's NaN marks the roofs.

Statics are memory-mapped from the store (`statics_memmap`), never pickled: every
worker maps the same file, under fork and forkserver alike. Target and shadow code
files are opened lazily in each process, because a GDAL handle must not cross a fork.
The shadow codes of a sample are read from the same day and window as its target, at its
hour and the two before (ADR 0011 amendment of 2026-10-15).
"""

import math
import os
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from rasterio.windows import Window
from torch.utils.data import Dataset, Sampler

from src.era5land import shadows
from src.era5land.cycle_forcing import (
    ERA5LAND_FILE,
    ERA5LAND_TARGET,
    CycleHours,
    Era5LandCycleHours,
    cycle_dir_name,
)
from src.era5land.forcing import (
    WINDOW,
    Forcing,
    conditioning_names,
    has_conditioning,
    load_forcing,
    meteorological_conditioning,
)
from src.era5land.forecast_cycles import refuse_agreed
from src.era5land.layout import store_paths
from src.era5land.statics import channel_names, statics_memmap
from src.era5land.target_store import HOURS, NODATA, SCALE, SVF_FILE, day_file, day_of_file
from src.utils.cee_protocol import normalize_city, validate_cee_config

PROTOCOL = Path(__file__).resolve().parents[2] / "configs" / "cee" / "production.yaml"
# stage -> (protocol city list, protocol year block). The held-out cities are unseen
# in every year, so their stage spans all of them: the rungs of the ladder of
# unseenness are then cuts of it by year.
STAGES = {
    "train": ("training_cities", "train_years"),
    "val": ("validation_cities", "val_years"),
    "test": ("test_cities", "test_years"),
    "held_out": ("held_out_cities", None),
}
FITTING_STAGES = ("train", "val")
MAX_OPEN_FILES = 64  # a sample opens up to three: target day, shadow day, year's SVF
# Handles a forked worker inherited from its parent, never closed there (`_per_process`).
_INHERITED_HANDLES = []
# A forecast patch is conditioned on the forcing averaged over its central pixels, the
# core the evaluation scores (ADR 0011, amendment of 2026-11-11).
CONDITIONING_CORE = 128
# The forcing a forecast cycle is read under: its own WRF-Italy, or the ERA5-Land side of the
# forcing axis (#54), whose statics are the historical ones of this reference variant
# (ADR 0017, third amendment of 2026-11-11).
FORCINGS = ("wrf", "era5land")
ERA5LAND_STATICS_VARIANT = "fc"
_SUN_AT = {lag: conditioning_names().index(f"sun_elevation_{lag:+d}h") for lag in shadows.LAGS}


@dataclass(frozen=True)
class Split:
    stage: str
    cities: tuple  # store directory names, e.g. "VENEZIA"
    years: tuple


def store_city(name: str) -> str:
    """The store directory of a protocol city: `Venezia-Mestre` is stored as `VENEZIA`."""
    return normalize_city(name).split("-")[0].upper()


def stage_split(stage: str, protocol=None, cities=None, years=None) -> Split:
    """The cities and years of one stage, as the protocol (default: production) declares.

    `validate_cee_config` raises if a held-out city appears in any fitting stage.
    `cities`/`years` replace the protocol's for a development run; in a fitting stage
    (train, val) they may not name a held-out city or a test year, nor train the
    validation year (issue #19).
    """
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(STAGES)}")
    if protocol is None:
        protocol = yaml.safe_load(PROTOCOL.read_text())
    meta = validate_cee_config(protocol)
    cities_key, years_key = STAGES[stage]
    blocks = {k: v for k, v in protocol["temporal_split"].items() if k.endswith("_years")}
    if years_key is None:
        first, last = min(b[0] for b in blocks.values()), max(b[1] for b in blocks.values())
    else:
        first, last = blocks[years_key]
    split = Split(
        stage,
        tuple(store_city(c) for c in (cities or meta[cities_key])),
        tuple(years or range(first, last + 1)),
    )
    if stage in FITTING_STAGES:
        held_out = {store_city(c) for c in meta["held_out_cities"]}
        if leaked := [c for c in split.cities if c in held_out]:
            raise ValueError(f"held-out cities {leaked} in the {stage} stage")
        test_first, test_last = blocks["test_years"]
        if leaked := [y for y in split.years if test_first <= y <= test_last]:
            raise ValueError(f"test years {leaked} in the {stage} stage")
    if stage == "train":
        # 2021 chooses checkpoints, the ridge's alpha and the recalibration (ADR 0017).
        val_first, val_last = blocks["val_years"]
        if leaked := [y for y in split.years if val_first <= y <= val_last]:
            raise ValueError(f"validation years {leaked} in the train stage")
    return split


def forecast_split(cities, cycles, confirmatory=False) -> Split:
    """The forecast cycles of `cities` issued at `cycles` (datetimes), as the store's forecast
    variant holds them: one directory per cycle, named by its issue time (`cycle_dir_name`).
    An agreed cycle is refused unless `confirmatory` (`forecast_cycles.refuse_agreed`)."""
    refuse_agreed(cycles, confirmatory)
    return Split(
        "forecast", tuple(store_city(c) for c in cities), tuple(map(cycle_dir_name, cycles))
    )


class Hours(Protocol):
    """The drawable hours of one `_City`: their stamps, and per hour `k` the conditioning of
    a patch whose top-left pixel is `origin` and the labels the sample carries about it.
    On the reference the conditioning does not depend on `origin`; on a forecast cycle it is
    read over the patch core (`cycle_forcing.CycleHours`)."""

    times: np.ndarray

    def vector(self, k: int, origin: tuple) -> np.ndarray: ...

    def extras(self, k: int) -> dict: ...


class _ReanalysisHours:
    """The drawable hours of a city on the reference: rows of its one-cell forcing, the
    conditioning the same over the whole domain."""

    def __init__(self, forcing: Forcing, rows: np.ndarray):
        self.forcing, self.rows = forcing, rows
        self.times = forcing.times[rows]

    def vector(self, k, origin):
        return meteorological_conditioning(self.forcing, int(self.rows[k]))[0]

    def extras(self, k) -> dict:
        return {}


@dataclass
class _City:
    """One city of the split; on the forecast variant, one cycle of a city."""

    name: str
    statics: Path
    shape: tuple  # (H, W)
    files: list
    shadow_files: list  # the day's shadow codes beside each target file, or None
    valid_pixels: int
    # One entry per drawable hour: the day file, its band (= UTC hour); `hours` gives
    # its time, its conditioning and anything else the sample carries about it.
    file_index: np.ndarray
    band: np.ndarray
    hours: Hours  # _ReanalysisHours, cycle_forcing.CycleHours or Era5LandCycleHours
    forcing: Forcing | None = None  # the reference's forcing; None on the forecast variant


class PatchDataset(Dataset):
    """Samples of one split; `ds[i]` is a dict of numpy arrays and labels.

    `static` `[C, p, p]`, `conditioning` `[M]`, `target` `[1, p, p]` in °C with NaN on
    roofs, `valid` `[1, p, p]` (True off the roofs), plus `city`, `time` (ISO, UTC) and
    `origin` (row, col of the patch's top-left pixel), and `svf` `[1, p, p]`, the
    year's sky view factor (GLIDE-SOL's, finite on roofs too). With `shadow_root` (the shadow
    code store, `scripts/precompute_shadows.py`), also `shadow` `[6, p, p]`: lit by
    buildings, lit by vegetation, at t, t-1 and t-2 (`shadows.LAGGED_CHANNELS`), 0 with
    the sun down. `len(ds)` is one epoch;
    any index `i >= 0` is a sample.
    """

    def __init__(
        self,
        store_root,
        split: Split,
        n: int,
        patch=256,
        seed=0,
        require_uhi=True,
        shadow_root=None,
        core=CONDITIONING_CORE,
        forcing="wrf",
        reference_statics_root=None,
    ):
        if forcing not in FORCINGS:
            raise ValueError(f"forcing {forcing!r} is not one of {FORCINGS}")
        if forcing != "wrf" and split.stage != "forecast":
            raise ValueError(f"forcing {forcing!r} goes with the forecast stage")
        self.forcing = forcing
        # Only the ERA5-Land side reads it: resolved there, so the WRF side and the reference
        # need no store root (a machine without a site, ADR 0020).
        self.reference_statics_root = None
        if forcing == "era5land":
            self.reference_statics_root = Path(
                reference_statics_root or store_paths(ERA5LAND_STATICS_VARIANT).root
            )
        self.split, self.n, self.patch, self.seed = split, n, patch, seed
        self.shadow_root = None if shadow_root is None else Path(shadow_root)
        # Mixed into every draw, so the same seed gives each stage its own positions.
        self._stage_key = zlib.crc32(split.stage.encode())
        root = Path(store_root)
        if split.stage == "forecast":
            self.cities = [
                self._index_cycle(root / c, c, period, core)
                for c in split.cities
                for period in split.years
            ]
        else:
            self.cities = [
                self._index_city(root / c, c, split.years, require_uhi) for c in split.cities
            ]
        weights = np.array([c.valid_pixels * len(c.band) for c in self.cities], dtype="float64")
        self.city_p = weights / weights.sum()
        self.static_names = channel_names()
        self.conditioning_names = conditioning_names()
        self.shadow_names = shadows.LAGGED_CHANNELS if self.shadow_root is not None else None
        self._statics, self._handles, self._pid = {}, OrderedDict(), os.getpid()

    def _index_city(self, city_dir, city, years, require_uhi):
        by_year = {y: sorted((city_dir / str(y)).glob("UTCI_*.tif")) for y in years}
        missing = [y for y, found in by_year.items() if not found]
        if missing:
            raise FileNotFoundError(f"{city}: no store days under {city_dir} for years {missing}")
        files = [f for found in by_year.values() for f in found]
        no_svf = [y for y in years if not (city_dir / str(y) / SVF_FILE).exists()]
        if no_svf:
            raise FileNotFoundError(f"{city}: no sky view factor for years {no_svf}")
        shadow_files = self._shadow_files(city, files)
        with rasterio.open(files[0]) as f:
            shape = f.shape
            valid_pixels = int((f.read(1, masked=False) != NODATA).sum())
        if min(shape) < self.patch:
            raise ValueError(f"{city}: grid {shape} smaller than patch {self.patch}")
        # Built here, once, so the workers only ever map the cache.
        if statics_memmap(city_dir / "statics.tif").shape[1:] != shape:
            raise ValueError(f"{city}: statics are not on the grid of the target store")
        forcing = load_forcing(city_dir / "forcing.nc", require_uhi=require_uhi)
        days = pd.DatetimeIndex([pd.Timestamp(day_of_file(f.name)) for f in files])
        stamps = (days.values[:, None] + np.arange(HOURS) * np.timedelta64(1, "h")).ravel()
        t = pd.DatetimeIndex(forcing.times).get_indexer(stamps)
        # Drawable: the hour is in the forcing, and so is its whole conditioning window.
        keep = np.flatnonzero(has_conditioning(forcing, t))
        if not len(keep):
            raise ValueError(f"{city}: no store hour has its conditioning window in the forcing")
        return _City(
            name=city,
            statics=city_dir / "statics.tif",
            shape=shape,
            files=files,
            shadow_files=shadow_files,
            valid_pixels=valid_pixels,
            file_index=keep // HOURS,
            band=keep % HOURS,
            hours=_ReanalysisHours(forcing, t[keep]),
            forcing=forcing,
        )

    def _shadow_files(self, city, files):
        """The shadow code day beside each target day, or None without a shadow store."""
        if self.shadow_root is None:
            return None
        shadow_files = [
            self.shadow_root / city / f.parent.name / day_file(day_of_file(f.name), "SHADOW")
            for f in files
        ]
        absent = [f.name for f in shadow_files if not f.exists()]
        if absent:
            raise FileNotFoundError(
                f"{city}: {len(absent)} store days lack shadow codes, e.g. {absent[0]}"
            )
        with rasterio.open(files[0]) as t, rasterio.open(shadow_files[0]) as s:
            if (s.crs, s.transform, s.shape) != (t.crs, t.transform, t.shape):
                raise ValueError(f"{city}: shadow codes are not on the target store's grid")
        return shadow_files

    def _index_cycle(self, city_dir, city, period, core):
        """One stored forecast cycle: every hour its forcing covers, leads 0..48, each read
        from the day file of its UTC date (hours outside the cycle are never drawn)."""
        cycle_dir = city_dir / period
        files = sorted(cycle_dir.glob("UTCI_*.tif"))
        if not files:
            raise FileNotFoundError(f"{city}: no store days under {cycle_dir}")
        if not (cycle_dir / SVF_FILE).exists():
            raise FileNotFoundError(f"{city}: no sky view factor for cycle {period}")
        with rasterio.open(files[0]) as f:
            shape, transform, crs = f.shape, f.transform, f.crs
        if min(shape) < self.patch:
            raise ValueError(f"{city}: grid {shape} smaller than patch {self.patch}")
        statics = city_dir / "statics.tif"
        hours = CycleHours(cycle_dir, transform, crs, patch=self.patch, core=core)
        if self.forcing == "era5land":
            side = cycle_dir / ERA5LAND_FILE
            if not side.exists():
                raise FileNotFoundError(f"{city}: no ERA5-Land side for cycle {period} ({side})")
            hours = Era5LandCycleHours(hours, xr.load_dataset(side))
            statics = self.reference_statics_root / city / "statics.tif"
            # its targets: GLIDE-SOL forced by ERA5-Land (ADR 0017, amendment of 2026-12-01)
            files = sorted(cycle_dir.glob(f"{ERA5LAND_TARGET}_*.tif"))
            if not files:
                raise FileNotFoundError(
                    f"{city}: no ERA5-Land targets for cycle {period} ({ERA5LAND_TARGET}_*.tif)"
                )
        if statics_memmap(statics).shape[1:] != shape:
            raise ValueError(f"{city}: statics are not on the grid of the target store")
        stamps = pd.DatetimeIndex(hours.times)
        days = [pd.Timestamp(day_of_file(f.name)) for f in files]
        file_index = np.asarray([days.index(d) for d in stamps.normalize()])
        band = stamps.hour.to_numpy()
        with rasterio.open(files[file_index[0]]) as f:
            valid_pixels = int((f.read(int(band[0]) + 1, masked=False) != NODATA).sum())
        return _City(
            name=city,
            statics=statics,
            shape=shape,
            files=files,
            shadow_files=self._shadow_files(city, files),
            valid_pixels=valid_pixels,
            file_index=file_index,
            band=band,
            hours=hours,
        )

    def _city(self, name):
        for city in self.cities:
            if city.name == store_city(name):
                return city
        raise KeyError(f"{name} is not in the {self.split.stage} split")

    def conditioning_rows(self, name) -> np.ndarray:
        """`[hours, M]`: the raw conditioning vector of every drawable hour of a city,
        each once, in time order."""
        city = self._city(name)
        if city.forcing is None:
            raise ValueError(f"{name}: a forecast cycle has no city-wide conditioning rows")
        hours = np.unique(city.hours.rows)
        return np.stack([meteorological_conditioning(city.forcing, int(t))[0] for t in hours])

    def statics_and_svf(self, name, year, stride=1) -> tuple:
        """A city's raw static stack and the given year's sky view factor (it follows the
        year's tiling), one pixel in `stride` × `stride`: `([C, h, w], [1, h, w])`."""
        city = self._city(name)
        static = np.asarray(self._static(city)[:, ::stride, ::stride])
        year_dir = next(f.parent for f in city.files if f.parent.name == str(year))
        with rasterio.open(year_dir / SVF_FILE) as src:
            svf = src.read(1)[::stride, ::stride][None]
        return static, svf

    def __getstate__(self):
        # Handles and memory maps are per process: each worker reopens its own.
        return {**self.__dict__, "_statics": {}, "_handles": OrderedDict(), "_pid": None}

    def __len__(self):
        return self.n

    def _per_process(self):
        if self._pid != os.getpid():
            # A forked worker must never close the handles it inherited: since glibc 2.43,
            # fclose() of a read stream moves the file offset it shares with the parent back
            # to the stream's logical position, so the parent's next buffered read returns
            # the wrong bytes (CI on ubuntu-26.04, from 2026-11-11). They are kept, unused,
            # for the worker's lifetime.
            _INHERITED_HANDLES.append(self._handles)
            self._statics, self._handles, self._pid = {}, OrderedDict(), os.getpid()

    def _static(self, city):
        if city.name not in self._statics:
            self._statics[city.name] = statics_memmap(city.statics)
        return self._statics[city.name]

    def _open(self, path):
        if path in self._handles:
            self._handles.move_to_end(path)
        else:
            self._handles[path] = rasterio.open(path)
            if len(self._handles) > MAX_OPEN_FILES:
                self._handles.popitem(last=False)[1].close()
        return self._handles[path]

    def __getitem__(self, i):
        if i < 0:
            raise IndexError(i)
        self._per_process()
        return self._read(*self._position(i))

    def _position(self, i):
        """Sample `i`'s city, drawable hour and top-left pixel."""
        rng = np.random.default_rng([self.seed, self._stage_key, i])
        city = self.cities[rng.choice(len(self.cities), p=self.city_p)]
        k = rng.integers(len(city.band))
        p, (h, w) = self.patch, city.shape
        return city, k, int(rng.integers(h - p + 1)), int(rng.integers(w - p + 1))

    def _read(self, city, k, r, c):
        p = self.patch
        file_i, band, window = city.file_index[k], int(city.band[k]) + 1, Window(c, r, p, p)
        raw = self._open(city.files[file_i]).read(band, window=window, masked=False)
        svf = self._open(city.files[file_i].parent / SVF_FILE).read(1, window=window, masked=False)
        valid = raw != NODATA
        target = np.where(valid, raw * np.float32(SCALE), np.float32(np.nan))
        conditioning = city.hours.vector(k, (r, c))
        sample = {
            "static": np.array(self._static(city)[:, r : r + p, c : c + p]),
            "conditioning": conditioning,
            "target": target[None],
            "valid": valid[None],
            "svf": svf[None],
            "city": city.name,
            "time": pd.Timestamp(city.hours.times[k]).isoformat(),
            "origin": (r, c),
        } | city.hours.extras(k)
        if city.shadow_files is not None:
            sample["shadow"] = self._shadows(city, file_i, band, conditioning, window)
        return sample

    def _shadows(self, city, file_i, band, conditioning, window):
        return shadow_channels(
            self._open(city.shadow_files[file_i]), band, conditioning, window, city.name
        )


def shadow_channels(day, band, conditioning, window, city_name="") -> np.ndarray:
    """The shadow channels `[6, p, p]` of the hour at `band` (1-based, = UTC hour + 1) and
    the hours before it (`shadows.LAGS`), from the open shadow day file `day` in one read.
    An hour before 00 UTC is in the previous day's file, which may not be in the store
    (1 May); it is 22-23 UTC, night over Italy in MJJAS, so its code is 0 — checked against
    the forcing's sun rather than assumed, from the sun the conditioning carries for that
    hour: the window reaches further back than the shadow lags."""
    assert WINDOW[0] <= min(shadows.LAGS)
    bands = [band + lag for lag in shadows.LAGS]
    today = [b for b in bands if b >= 1]
    codes = dict(zip(today, day.read(today, window=window, masked=False)))
    for lag, b in zip(shadows.LAGS, bands):
        if b < 1 and conditioning[_SUN_AT[lag]] > 0:
            raise ValueError(f"{city_name}: sun up at the hour before 00 UTC; read the day before")
    night = np.zeros((window.height, window.width), dtype=np.uint8)
    return np.concatenate([shadows.decode(codes.get(b, night)) for b in bands])


class EpochSampler(Sampler):
    """Indices `epoch·n … epoch·n + n − 1`, sharded across ranks.

    Each rank takes every `num_replicas`-th index, the epoch padded by wrapping to an
    equal length per rank, as `DistributedSampler` does. Order within an epoch is
    irrelevant: the samples behind consecutive indices are already independent draws.
    Under Lightning pass `use_distributed_sampler=False`, or it wraps this sampler in
    its own, shards twice, and never forwards `set_epoch`.

    `fixed=True` is the validation set: indices `0 … n − 1` whatever the epoch (Lightning
    calls `set_epoch` on validation samplers too), split across ranks without padding,
    so no sample is scored twice.
    """

    def __init__(self, n: int, rank: int = 0, num_replicas: int = 1, fixed: bool = False):
        self.n, self.rank, self.num_replicas, self.fixed, self.epoch = (
            n, rank, num_replicas, fixed, 0,
        )  # fmt: skip

    def set_epoch(self, epoch: int) -> None:
        if not self.fixed:
            self.epoch = epoch

    def __len__(self):
        if self.fixed:
            return len(range(self.rank, self.n, self.num_replicas))
        return math.ceil(self.n / self.num_replicas)

    def __iter__(self):
        if self.fixed:
            return iter(range(self.rank, self.n, self.num_replicas))
        padded = [k % self.n for k in range(len(self) * self.num_replicas)]
        return iter(self.epoch * self.n + k for k in padded[self.rank :: self.num_replicas])
