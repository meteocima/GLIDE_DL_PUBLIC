"""Apply the released ensemble to a user city (ADR 0020): one GeoTIFF per UTC hour with the
median UTCI, the residual scale, the ensemble spread (°C) and P(UTCI > τ) per threshold,
NaN on roofs, on the grid of the city's statics.

    uv run python scripts/apply_emulator.py --weights <dir with MANIFEST.json> \\
        --name ROMA --statics <statics.tif> --svf <SVF.tif> --shadows <dir of SHADOW_*.tif> \\
        --forcing <forcing.nc> --start 2022-07-26T09:00 --end 2022-07-26T15:00 --out <dir>

Outside Italy or May-September it refuses unless `--outside-scope`, which writes the reasons
into every output's tags. The outputs are applications of the emulator, not verified
results; the residual scale is emulation uncertainty under identical forcing, not physical
uncertainty (MODEL_CARD.md).
"""

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import torch  # noqa: E402

from src.era5land.digests import file_sha256  # noqa: E402
from src.era5land.ensemble import THRESHOLDS  # noqa: E402
from src.era5land.forcing import load_forcing  # noqa: E402
from src.era5land.inference import UserCity, predict_hour, scope_warnings  # noqa: E402
from src.era5land.release import load_member  # noqa: E402
from src.era5land.user_city import open_user_city  # noqa: E402


def load_ensemble(weights: Path) -> tuple:
    """The members listed in `MANIFEST.json`, each checked against its digest."""
    manifest = json.loads((weights / "MANIFEST.json").read_text())
    for m in manifest["members"]:
        if file_sha256(weights / m["config"]) != m["config_sha256"]:
            raise ValueError(f"{m['config']} does not match MANIFEST.json")
    members = [load_member(weights / m["config"]) for m in manifest["members"]]
    return members, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--city-dir", type=Path, help="prepared by scripts/prepare_user_city.py")
    ap.add_argument("--name", help="the city's name (with the four inputs below)")
    ap.add_argument("--statics", type=Path)
    ap.add_argument("--svf", type=Path)
    ap.add_argument("--shadows", type=Path)
    ap.add_argument("--forcing", type=Path, help="a single-cell forcing")
    ap.add_argument("--start", required=True, help="first UTC hour, e.g. 2022-07-26T09:00")
    ap.add_argument("--end", required=True, help="last UTC hour, included")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    ap.add_argument("--window", type=int, nargs=4, metavar=("ROW", "COL", "H", "W"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=None, help="for the mixture; default ≤ 16")
    ap.add_argument("--outside-scope", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    if a.city_dir:
        city = open_user_city(a.city_dir)
    elif all((a.name, a.statics, a.svf, a.shadows, a.forcing)):
        city = UserCity(a.name, a.statics, a.svf, a.shadows, load_forcing(a.forcing))
    else:
        ap.error("give --city-dir, or --name, --statics, --svf, --shadows and --forcing")
    hours = pd.date_range(a.start, a.end, freq="h")
    warnings = scope_warnings(*city.location(), hours.values, a.outside_scope)
    members, manifest = load_ensemble(a.weights)
    device = torch.device(a.device)
    provenance = {
        "GLIDE_DL_ENSEMBLE": manifest["ensemble"],
        "GLIDE_DL_TRAINING_COMMIT": manifest["training_commit"],
        "GLIDE_DL_WEIGHTS_SHA256": ",".join(m["weights_sha256"] for m in manifest["members"]),
        "DEVICE": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "TORCH": torch.__version__,
        "CUDA": str(torch.version.cuda),
        "STATICS_SHA256": file_sha256(city.statics),
        "SVF_SHA256": file_sha256(city.svf),
        "METEOROLOGY_SHA256": json.dumps(
            json.loads((a.city_dir / "user_city.json").read_text())["meteorology_sha256"]
            if a.city_dir
            else {str(a.forcing): file_sha256(a.forcing)}
        ),
        "PYTHON": platform.python_version(),
        "OUTSIDE_SCOPE": "; ".join(warnings) or "no",
        "NOTE": "emulator application, not a verified result; the residual scale is "
        "emulation uncertainty under identical forcing, not physical uncertainty",
    }
    with rasterio.open(city.statics) as src:
        profile = {"crs": src.crs, "transform": src.transform}
    if a.window:
        r0, c0, h, w = a.window
        profile["transform"] = rasterio.windows.transform(
            rasterio.windows.Window(c0, r0, w, h), profile["transform"]
        )
    a.out.mkdir(parents=True, exist_ok=True)
    for stamp in hours:
        maps = predict_hour(
            city, members, stamp, a.thresholds, a.window, device, a.batch_size,
            outside_scope=a.outside_scope, threads=a.threads,
        )  # fmt: skip
        bands = {k: maps[k] for k in ("median", "residual_scale", "ensemble_spread")} | {
            f"p_exceed_{t:g}": maps["exceedance"][..., k] for k, t in enumerate(a.thresholds)
        }
        h, w = maps["median"].shape
        path = a.out / f"GLIDE-DL_{city.name}_{stamp:%Y%m%d%H}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", height=h, width=w, count=len(bands), dtype="float32",
            nodata=np.nan, compress="zstd", tiled=True, **profile,
        ) as dst:  # fmt: skip
            for k, (name, band) in enumerate(bands.items(), start=1):
                dst.write(band, k)
                dst.set_band_description(k, name)
            shadow = city.shadows / f"SHADOW_{stamp:%Y%m%d}.tif"
            dst.update_tags(
                TIME_UTC=stamp.isoformat(), SHADOW_SHA256=file_sha256(shadow), **provenance
            )
        print(f"{path.name}: median {np.nanmean(maps['median']):.2f} °C over the domain")


if __name__ == "__main__":
    main()
