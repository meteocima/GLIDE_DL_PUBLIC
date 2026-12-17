"""The per-pixel, per-hour climatology of the verified period, the secondary reference of
the Brier skill score (ADR 0017 "Verification references"): for each pixel and UTC hour,
the fraction of the period's days whose reference UTCI exceeds each threshold. It
already knows where the shade usually lies, so the skill against it measures what the
emulator adds beyond the usual pattern.

Counts, not fractions, are accumulated and stored, so periods can be merged and the
fraction is exact: one GeoTIFF per hour, band 1 the days the pixel was valid, bands
2..K+1 the days it exceeded each threshold (uint16, zstd, tiled for windowed reads).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from src.era5land.sampling import store_city
from src.era5land.target_store import HOURS


def hour_file(hour: int) -> str:
    return f"CLIM_{hour:02d}.tif"


def period(years) -> str:
    """The directory of a climatology of contiguous `years`: `2022-2023`."""
    years = sorted(int(y) for y in years)
    if years != list(range(years[0], years[-1] + 1)):
        raise ValueError(f"a climatology period is contiguous years, not {years}")
    return f"{years[0]}-{years[-1]}"


def _fraction(exceed, valid) -> np.ndarray:
    """Days above over valid days, NaN where the pixel was never valid."""
    out = np.full(exceed.shape, np.nan)
    np.divide(exceed, valid, out=out, where=valid > 0)
    return out


class PixelClimatology:
    def __init__(self, shape, thresholds):
        self.shape, self.thresholds = tuple(shape), tuple(thresholds)
        self.valid = np.zeros((HOURS, *self.shape), dtype=np.uint16)
        self.exceed = np.zeros((HOURS, len(self.thresholds), *self.shape), dtype=np.uint16)
        self.days = 0

    def add_day(self, values):
        """One reference day `[24, H, W]` in °C, NaN on roofs."""
        values = np.asarray(values, dtype="float32")
        valid = np.isfinite(values)
        self.valid += valid
        for k, t in enumerate(self.thresholds):
            self.exceed[:, k] += valid & (np.nan_to_num(values, nan=-np.inf) > t)
        self.days += 1

    def write(self, directory, profile, years, variant, month=None):
        """One file per hour in `directory`; `profile` gives `crs` and `transform` (the
        store's grid). Thresholds, years, reference variant and days go in the tags, so a
        reader can check that it is the reference it means; `month` (1-12) tags the
        climatology of one calendar month of those years (the forecast cycles' reference)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        h, w = self.shape
        for hour in range(HOURS):
            bands = np.concatenate([self.valid[hour][None], self.exceed[hour]])
            tmp = directory / (hour_file(hour) + ".partial")
            with rasterio.open(
                tmp,
                "w",
                driver="GTiff",
                width=w,
                height=h,
                count=len(bands),
                dtype="uint16",
                crs=profile["crs"],
                transform=profile["transform"],
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="zstd",
            ) as dst:
                dst.write(bands)
                dst.update_tags(
                    thresholds=",".join(map(str, self.thresholds)),
                    years=",".join(str(int(y)) for y in sorted(years)),
                    variant=variant,
                    days=self.days,
                    **({} if month is None else {"month": int(month)}),
                )
            tmp.rename(directory / hour_file(hour))

    def frequency(self, hour, window=None) -> np.ndarray:
        """`[K, h, w]`: the fraction of valid days above each threshold at `hour`, NaN
        where the pixel was never valid; `window` is `(row, col, height, width)`."""
        valid, exceed = self.valid[hour], self.exceed[hour]
        if window is not None:
            r, c, h, w = window
            valid, exceed = valid[r : r + h, c : c + w], exceed[:, r : r + h, c : c + w]
        return _fraction(exceed, valid)


def load_frequency(directory, hour, window, thresholds) -> np.ndarray:
    """`[K, h, w]` from a written climatology: the fraction of valid days above each
    threshold at `hour` over `window` `(row, col, height, width)`, NaN where never
    valid. Refuses a climatology written for other thresholds."""
    with rasterio.open(Path(directory) / hour_file(hour)) as src:
        return _read(src, window, thresholds)


def _require_thresholds(src, thresholds):
    stored = tuple(float(t) for t in src.tags()["thresholds"].split(","))
    if stored != tuple(float(t) for t in thresholds):
        raise ValueError(f"climatology for thresholds {stored}, not {tuple(thresholds)}")


def _open_checked(path, variant, years, month=None):
    """A climatology file whose tags say it is of `variant`, `years` and (if given)
    calendar `month`: the tags, not the path, say which reference a file is."""
    src = rasterio.open(path)
    tags = src.tags()
    if tags.get("variant") != variant:
        raise ValueError(f"climatology of variant {tags.get('variant')}, not {variant}")
    if [int(y) for y in tags["years"].split(",")] != list(years):
        raise ValueError(f"climatology of years {tags['years']}, not {list(years)}")
    if month is not None and tags.get("month") != str(month):
        raise ValueError(f"climatology of month {tags.get('month')}, not {month}")
    return src


def _read(src, window, thresholds) -> np.ndarray:
    _require_thresholds(src, thresholds)
    r, c, h, w = window  # rasterio's Window takes (col, row, width, height)
    bands = src.read(window=Window(c, r, w, h)).astype("float64")
    return _fraction(bands[1:], bands[0])


class ClimatologyReader:
    """`score_batch`'s `climatology`: for a city, a time and a window, the per-pixel
    climatology `[h, w, K]` of the hour of that time, from
    `{root}/{CITY}/{period}/CLIM_{HH}.tif` (`scripts/compute_pixel_climatology.py`).
    It must be the climatology of the verified `years` on the `variant` the emulator is
    verified against, and the times it serves must fall in those years; the 24 files of
    a city stay open."""

    def __init__(self, root, years, thresholds, variant):
        self.root, self.thresholds, self.variant = Path(root), tuple(thresholds), variant
        self.years = sorted(int(y) for y in years)
        try:
            self.period = period(self.years)
        except ValueError as e:
            raise ValueError(f"years: {e}") from None
        self._open = {}

    def _source(self, city, hour):
        key = (store_city(city), hour)
        if key not in self._open:
            path = self.root / key[0] / self.period / hour_file(hour)
            self._open[key] = _open_checked(path, self.variant, self.years)
        return self._open[key]

    def __getstate__(self):  # open datasets do not cross processes
        return {**self.__dict__, "_open": {}}

    def __call__(self, city, time, window) -> np.ndarray:
        stamp = pd.Timestamp(time)
        if stamp.year not in self.years:
            raise ValueError(f"{stamp:%Y-%m-%d} is outside the climatology's years {self.years}")
        frequency = _read(self._source(city, stamp.hour), window, self.thresholds)
        return np.moveaxis(frequency, 0, -1)


# The forecast cycles' BSS reference (ADR 0017; issue #58): every year of the training
# reference, read by calendar month and UTC hour.
CYCLES_CLIMATOLOGY_YEARS = tuple(range(2013, 2024))
CYCLES_CLIMATOLOGY_VARIANT = "fc"


def monthly_directory(root, city, years, month) -> Path:
    """Where the climatology of one calendar `month` of `years` lives:
    `{root}/{CITY}/{first}-{last}/m{MM}`."""
    return Path(root) / store_city(city) / period(years) / f"m{int(month):02d}"


class MonthlyClimatologyReader:
    """The forecast cycles' BSS reference (ADR 0017 "Verification references", clarification
    of 2026-11-23): the same city's reanalysis climatology for the same calendar month and
    UTC hour, from `monthly_directory(root, city, years, month)`
    (`scripts/compute_pixel_climatology.py --months`). A time's year is the cycle's, not the
    climatology's. Two readings of the same counts: `__call__` (per pixel, `score_batch`'s
    `climatology`) and `city_frequency` (per city, over the population of a `patch`-px run)."""

    def __init__(self, root, years, thresholds, variant, patch=256):
        self.root, self.thresholds, self.variant = Path(root), tuple(thresholds), variant
        self.years, self.patch = sorted(int(y) for y in years), int(patch)
        try:
            period(self.years)
        except ValueError as e:
            raise ValueError(f"years: {e}") from None
        self._open, self._city = {}, {}

    def _path(self, city, month, hour) -> Path:
        return monthly_directory(self.root, city, self.years, month) / hour_file(hour)

    def _source(self, city, month, hour):
        key = (store_city(city), int(month), int(hour))
        if key not in self._open:
            self._open[key] = _open_checked(self._path(*key), self.variant, self.years, key[1])
        return self._open[key]

    def __getstate__(self):  # open datasets do not cross processes
        return {**self.__dict__, "_open": {}}

    def missing(self, cities, months) -> list:
        """`[(CITY, month, path)]`: the files a run on `cities` over `months` would need and
        does not find, so that a run stops before it starts rather than at a city's first
        batch."""
        return [
            (store_city(c), int(m), path)
            for c in cities
            for m in months
            if not all((path := self._path(c, m, h)).exists() for h in range(HOURS))
        ]

    def city_frequency(self, city, month, hour) -> np.ndarray:
        """`[K]`: the fraction of the population's valid pixel-hours above each threshold
        in `month` at `hour`, the population being the domain without the rim no scored
        core of a `patch`-px run reaches (`evaluation.coverage_weights` > 0, ADR 0017 Q34).
        It stands in for the sample climatology; it reads the whole domain once."""
        from src.era5land.evaluation import coverage_weights  # evaluation is the heavier

        key = (store_city(city), int(month), int(hour))
        if key not in self._city:
            src = self._source(*key)
            _require_thresholds(src, self.thresholds)
            population = coverage_weights(src.shape, patch=self.patch) > 0
            counts = src.read()[:, population].sum(axis=1, dtype="float64")
            self._city[key] = counts[1:] / counts[0]
        return self._city[key]

    def __call__(self, city, time, window) -> np.ndarray:
        stamp = pd.Timestamp(time)
        src = self._source(city, stamp.month, stamp.hour)
        return np.moveaxis(_read(src, window, self.thresholds), 0, -1)
