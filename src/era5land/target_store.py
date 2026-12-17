"""The UTCI target store (ADR 0015): one band-interleaved int16 GeoTIFF per city-day.

Values are stored at 0.01 °C (`SCALE`), an order of magnitude below the reference's
own LERC error, and the roof mask is the int16 nodata value.
"""

import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio

SCALE = 0.01
NODATA = -32768
REFERENCE_NODATA = -9999.0
HOURS = 24
SVF_FILE = "SVF.tif"  # one per city-year, beside its day files
# |UTCI| above this would not fit int16 at SCALE; nothing physical comes close.
MAX_ABS_VALUE = (2**15 - 1) * SCALE


def is_complete_day(dst: Path, shape: tuple, dtype: str) -> bool:
    """A store file (a city-day, or a city-year's SVF) counts as written only if it has
    the expected `(bands, H, W)` and dtype, and its last band decodes (files are renamed
    into place only once complete)."""
    if not Path(dst).exists():
        return False
    try:
        with rasterio.open(dst) as store:
            if (store.count, store.height, store.width) != shape or store.dtypes[0] != dtype:
                return False
            store.read(store.count)
    except rasterio.errors.RasterioError:
        return False
    return True


def write_day(dst: Path, data: np.ndarray, profile: dict, block: int = 256, **creation):
    """Write one store file `[bands, H, W]` (a city-day: 24) in the layout of ADR 0015: band-interleaved,
    `block`² tiles, zstd-3, under a temporary name renamed into place, so the final name
    never holds a partial day. Other keyword arguments are GTiff creation options, except
    `tags`, `descriptions` and `scales`, applied after the data."""
    dst = Path(dst)
    tags = creation.pop("tags", {})
    descriptions = creation.pop("descriptions", None)
    scales = creation.pop("scales", None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    out = dict(
        driver="GTiff",
        crs=profile["crs"],
        transform=profile["transform"],
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        dtype=str(data.dtype),
        compress="zstd",
        zstd_level=3,
        interleave="band",
        tiled=True,
        blockxsize=block,
        blockysize=block,
        **creation,
    )
    with rasterio.open(tmp, "w", **out) as store:
        store.write(data)
        if scales is not None:
            store.scales = scales
        store.update_tags(**tags)
        for band, description in enumerate(descriptions or [], start=1):
            store.set_band_description(band, description)
    os.replace(tmp, dst)


def transcode_target_day(src: Path, dst: Path, block: int = 256) -> bool:
    """Write one reference UTCI day into the store layout.

    Returns False, touching nothing, when `dst` already holds a complete day, so an
    interrupted ingestion can simply be rerun. The file is written under a temporary
    name and renamed, so the final name never holds a partial day.
    """
    src, dst = Path(src), Path(dst)
    with rasterio.open(src) as ref:
        if is_complete_day(dst, (ref.count, ref.height, ref.width), "int16"):
            return False
        data = ref.read()
        profile = ref.profile
        descriptions = ref.descriptions
        tags = ref.tags()
    roof = data <= REFERENCE_NODATA + 0.5
    values = data[~roof]
    if not np.isfinite(values).all():
        raise ValueError(f"{src}: non-finite UTCI off the roof mask")
    if np.abs(values).max(initial=0.0) >= MAX_ABS_VALUE:
        raise ValueError(f"{src}: UTCI beyond ±{MAX_ABS_VALUE:.0f} °C cannot be stored")
    out = np.round(data / SCALE).astype(np.int16)
    out[roof] = NODATA
    write_day(
        dst,
        out,
        profile,
        block=block,
        nodata=NODATA,
        predictor=2,
        tags=tags,
        descriptions=descriptions,
        scales=[SCALE] * out.shape[0],
    )
    return True


def transcode_partial_day(src: Path, dst: Path, block: int = 256) -> bool:
    """Write one day of a forecast cycle's UTCI into the 24-band store layout.

    A cycle's daily files hold only the hours it covers (12 bands on its first date at a 12
    UTC issue, 13 on its last), named by their band descriptions (`2026-09-04 12:00:00
    UTC`); each goes to the band of its UTC hour and every other band is NODATA, so a
    store day is read the same way on every variant. Returns False, touching nothing,
    when `dst` is already complete.
    """
    src, dst = Path(src), Path(dst)
    with rasterio.open(src) as ref:
        if is_complete_day(dst, (HOURS, ref.height, ref.width), "int16"):
            return False
        data = ref.read()
        profile = ref.profile
        stamps = [dt.datetime.strptime(d, "%Y-%m-%d %H:%M:%S UTC") for d in ref.descriptions]
        tags = ref.tags()
    day = day_of_file(src.name)
    if any(s.date() != day or s.minute for s in stamps) or len(set(stamps)) != len(stamps):
        raise ValueError(f"{src}: band times {stamps[0]}..{stamps[-1]} are not hours of {day}")
    roof = data <= REFERENCE_NODATA + 0.5
    values = data[~roof]
    if not np.isfinite(values).all():
        raise ValueError(f"{src}: non-finite UTCI off the roof mask")
    if np.abs(values).max(initial=0.0) >= MAX_ABS_VALUE:
        raise ValueError(f"{src}: UTCI beyond ±{MAX_ABS_VALUE:.0f} °C cannot be stored")
    out = np.full((HOURS, ref.height, ref.width), NODATA, dtype=np.int16)
    for band, stamp in zip(np.where(roof, NODATA, np.round(data / SCALE)).astype(np.int16), stamps):
        out[stamp.hour] = band
    covered = {s.hour for s in stamps}
    write_day(
        dst,
        out,
        profile,
        block=block,
        nodata=NODATA,
        predictor=2,
        tags=tags | {"COVERED_HOURS": ",".join(str(h) for h in sorted(covered))},
        descriptions=[
            f"{day:%Y-%m-%d} {h:02d}:00:00 UTC" if h in covered else "not in the cycle"
            for h in range(HOURS)
        ],
        scales=[SCALE] * HOURS,
    )
    return True


def mjjas_days(year: int) -> list:
    """The days of one reference season: May 1 to September 30."""
    first, last = dt.date(year, 5, 1), dt.date(year, 9, 30)
    return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]


def day_file(day: dt.date, kind: str = "UTCI") -> str:
    """`UTCI_20180715.tif` for the target, `SHADOW_20180715.tif` for the shadow codes."""
    return f"{kind}_{day:%Y%m%d}.tif"


def day_of_file(name: str) -> dt.date:
    """The inverse of `day_file`: band `h` of that file is hour `h` UTC of this day."""
    return dt.datetime.strptime(name.rsplit("_", 1)[1], "%Y%m%d.tif").date()


@dataclass
class ValidationReport:
    missing_days: list = field(default_factory=list)
    missing_reference_days: list = field(default_factory=list)
    mask_mismatch_days: list = field(default_factory=list)
    value_mismatch_days: list = field(default_factory=list)
    grid_mismatch_days: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.missing_days
            or self.missing_reference_days
            or self.mask_mismatch_days
            or self.value_mismatch_days
            or self.grid_mismatch_days
        )


# Hours compared value by value against the reference: decoding all 24 bands of every
# reference day would make validating a city-year cost hours on the real data.
SAMPLED_HOURS = (0, 12)
TOLERANCE = SCALE / 2 + 1e-4


def validate_city_year(
    store: Path, reference: Path, buildings: Path, days: list
) -> ValidationReport:
    """Check one city-year of the store against the reference it was transcoded from."""
    store, reference = Path(store), Path(reference)
    report = ValidationReport()
    with rasterio.open(buildings) as b:
        roof = b.read(1, masked=False) > 0
    for day in days:
        path, ref_path = store / day_file(day), reference / day_file(day)
        if not ref_path.exists():
            report.missing_reference_days.append(day)
            continue
        if not path.exists():
            report.missing_days.append(day)
            continue
        with rasterio.open(path) as d, rasterio.open(ref_path) as ref:
            stored_grid = (d.crs, d.transform, d.shape, d.count)
            if stored_grid != (ref.crs, ref.transform, ref.shape, HOURS):
                report.grid_mismatch_days.append(day)
                continue
            stored_roof = d.read(masked=False) == NODATA
            sampled = [d.read(h + 1, masked=False) * SCALE for h in SAMPLED_HOURS]
            expected = [ref.read(h + 1, masked=False) for h in SAMPLED_HOURS]
        if not (stored_roof == roof[None]).all():
            report.mask_mismatch_days.append(day)
        # Written as "not within" so that a NaN anywhere counts as a mismatch.
        if any(not (np.abs(s - e)[~roof] <= TOLERANCE).all() for s, e in zip(sampled, expected)):
            report.value_mismatch_days.append(day)
    return report


def transcode_svf(src: Path, dst: Path, buildings: Path) -> bool:
    """Copy one city-year's Sky View Factor (GLIDE-SOL's `SVF_static.tif`, the total of
    buildings and vegetation, finite on roofs too) into the store layout, values exact.

    Per year because it follows the tiling, which changed for ROMA 2013 and 2022.
    Returns False, touching nothing, when `dst` is already complete. Measured on all 88
    city-years: float32, within [0, 1], on the grid of `Buildings.tif`; anything else
    raises.
    """
    src, dst = Path(src), Path(dst)
    with rasterio.open(src) as ref, rasterio.open(buildings) as b:
        if (ref.crs, ref.transform, ref.shape) != (b.crs, b.transform, b.shape):
            raise ValueError(f"{src}: sky view factor off the city grid")
        if ref.dtypes[0] != "float32":
            raise ValueError(f"{src}: sky view factor is {ref.dtypes[0]}, not float32")
        if is_complete_day(dst, (1, ref.height, ref.width), "float32"):
            return False
        svf = ref.read(1, masked=False)
        profile = {"crs": ref.crs, "transform": ref.transform}
    if not ((svf >= 0) & (svf <= 1)).all():
        raise ValueError(f"{src}: sky view factor outside [0, 1] or not finite")
    write_day(
        dst,
        svf[None],
        profile,
        descriptions=["Sky View Factor, buildings and vegetation (GLIDE-SOL SVF_static)"],
        tags={"SOURCE": str(src)},
    )
    return True
