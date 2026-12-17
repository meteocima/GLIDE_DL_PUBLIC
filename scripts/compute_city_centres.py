"""Centres and roles of the study's cities, for Fig. 1 (map of the study design).

    uv run python scripts/compute_city_centres.py --out docs/cee_manuscript/figures/data/city_centres.json

The centre of each city's GLIDE-SOL domain, from the bounds of its statics raster in the
emulator's store, reprojected from its UTM zone to longitude and latitude: the reference
cities from the `fc` variant, the new cities (forecast store cities that are no reference
city, ADR 0018) from the `wrf_italy` variant. Roles: training and held out from the
protocol (ADR 0012), new for every other city of the forecast store with an ingested cycle
(`cee_protocol.reference_city`; a city prepared without a run, issue #24, has none); today Bari, Catania, Firenze and Milano, the new cities of
ADR 0017 (amendment of 2026-10-27).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rasterio  # noqa: E402
from pyproj import Transformer  # noqa: E402

from src.era5land.layout import FORECAST_VARIANT, forecast_store_paths, store_paths  # noqa: E402
from src.era5land.sampling import store_city  # noqa: E402
from src.utils.cee_protocol import (  # noqa: E402
    CEE_HELD_OUT_CITIES,
    CEE_TRAINING_CITIES,
    reference_city,
)


def centre(statics: Path) -> dict:
    with rasterio.open(statics) as f:
        b, crs = f.bounds, f.crs
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(
        (b.left + b.right) / 2, (b.bottom + b.top) / 2
    )
    return {"lon": round(lon, 4), "lat": round(lat, 4)}


def new_city_dirs(forecast: Path) -> list:
    """The forecast store's new cities: statics, at least one ingested cycle (`cycle.json`),
    and no reference city in any spelling. A city prepared without a GLIDE-SOL run has
    statics but no cycle (issue #24): it is on no verification axis."""
    return [
        d
        for d in sorted(forecast.iterdir())
        if (d / "statics.tif").exists()
        and any(d.glob("*/cycle.json"))
        and reference_city(d.name) is None
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    names = {store_city(c): (c, "training") for c in CEE_TRAINING_CITIES}
    names |= {store_city(c): (c, "held_out") for c in CEE_HELD_OUT_CITIES}
    cities = {}
    for key, (name, role) in names.items():
        cities[name] = {"role": role} | centre(store_paths("fc").root / key / "statics.tif")
    forecast = forecast_store_paths().root
    for d in new_city_dirs(forecast):
        cities[d.name.title()] = {"role": "new"} | centre(d / "statics.tif")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"variant_new": FORECAST_VARIANT, "cities": cities}, indent=2) + "\n"
    )
    print(json.dumps(cities, indent=1))


if __name__ == "__main__":
    main()
