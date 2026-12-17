"""Check the computed inputs against GLIDE-SOL's own (issue #24; ADR 0018 amendment of
2026-12-16): walls, aspect and the Sky View Factor recomputed by GLIDE-DL's own code (ADR
0020, D22; `--oracle` for GLIDE-SOL's vendored functions at the training chain's commit)
must equal, bit for bit, what GLIDE-SOL's runs wrote.

    uv run python scripts/check_computed_inputs.py walls --out-dir DIR          # 12 cities, CPU
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/check_computed_inputs.py svf TRENTO --out-dir DIR
    uv run python scripts/check_computed_inputs.py merge --out-dir DIR --out record.json

Walls and aspect: the 8 `fc` reference cities (`{CITY}_for_solweig_fc/Walls.tif`, written by
the run's `_precompute_walls_aspect`) and the 4 new forecast cities (the re-run's
`data/{City}_for_solweig/`). Sky View Factor (one GPU per city): Trento and Napoli against
the `fc` 2018 run's `SVF_static.tif` as the store holds it (copied exactly,
`target_store.transcode_svf`), Bari against the 2026-08-07 12 UTC development cycle's own
`SVF_static.tif`, every one of the 16 tiles. `merge` writes the verification record that
`scripts/prepare_new_city.py` requires: every check under one fingerprint.
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import rasterio  # noqa: E402
import torch  # noqa: E402

from src.era5land.computed_inputs import (  # noqa: E402
    NEW_FORECAST_CITIES,
    compare,
    load_computed_inputs,
    load_glide_sol_inputs,
    require_usable_device,
    verification_record,
)
from src.era5land.layout import (  # noqa: E402
    CITIES,
    FORECAST_ROOT,
    STORE_ROOT,
    forecast_cycle_paths,
    store_paths,
    variant_paths,
)

REFERENCE_CITIES, NEW_CITIES = CITIES, NEW_FORECAST_CITIES
DEVELOPMENT_CYCLE = dt.datetime(2026, 8, 7, 12)


def raster_dir(city: str) -> Path:
    if city in REFERENCE_CITIES:
        return variant_paths("fc", city).inputs
    return forecast_cycle_paths(FORECAST_ROOT, city, DEVELOPMENT_CYCLE).dsm.parent


def svf_reference(city: str) -> Path:
    if city in REFERENCE_CITIES:
        return store_paths("fc", STORE_ROOT).root / city / "2018" / "SVF.tif"
    return forecast_cycle_paths(FORECAST_ROOT, city, DEVELOPMENT_CYCLE).run_dir / "SVF_static.tif"


def read(path: Path):
    with rasterio.open(path) as src:
        return src.read(1)


def check_walls(code) -> list:
    out = []
    for city in REFERENCE_CITIES + NEW_CITIES:
        d = raster_dir(city)
        t0 = time.time()
        walls, aspect = code.walls_aspect(d)
        for name, computed in (("walls", walls), ("aspect", aspect)):
            ref = d / f"{name.capitalize()}.tif"
            out.append({"city": city, "input": name, "reference": str(ref), "rasters": str(d)}
                       | compare(computed, read(ref)) | {"seconds": round(time.time() - t0, 1)})  # fmt: skip
            print(json.dumps(out[-1]), flush=True)
    return out


def check_svf(code, city: str, device: str) -> list:
    require_usable_device(device)  # GLIDE-SOL's functions go to CUDA whenever one is visible
    d, ref = raster_dir(city), svf_reference(city)
    t0 = time.time()
    svf = code.sky_view_factor(d, device=device)
    check = {"city": city, "input": "sky_view_factor", "reference": str(ref), "rasters": str(d),
             "tiles": "all 16 (training_chain_split)"}  # fmt: skip
    check |= compare(svf, read(ref)) | {"seconds": round(time.time() - t0, 1)}
    print(json.dumps(check), flush=True)
    return [check]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["walls", "svf", "merge"])
    ap.add_argument("city", nargs="?", help="for svf: TRENTO, NAPOLI, ... or Bari, ...")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="for merge: the verification record")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--oracle", action="store_true", help="check GLIDE-SOL's own (vendored) functions"
    )
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.what == "merge":
        parts = sorted(a.out_dir.glob("check_*.json"))
        loaded = [json.loads(p.read_text()) for p in parts]
        prints = {json.dumps(p["fingerprint"], sort_keys=True) for p in loaded}
        if len(prints) != 1:
            raise SystemExit(
                f"checks ran under {len(prints)} fingerprints: {[p.name for p in parts]}"
            )
        record = verification_record(
            loaded[0]["fingerprint"], [c for p in loaded for c in p["checks"]]
        )
        a.out.write_text(json.dumps(record, indent=2) + "\n")
        print(f"{a.out}: {len(record['checks'])} checks, identical={record['identical']}")
        return
    # GLIDE-DL's own code (ADR 0020, D22); --oracle checks GLIDE-SOL's vendored functions
    code = load_glide_sol_inputs() if a.oracle else load_computed_inputs()
    # The fingerprint of the GPU that runs the Sky View Factor; walls run on the CPU under it.
    device = a.device if torch.cuda.is_available() else "cpu"
    checks = check_walls(code) if a.what == "walls" else check_svf(code, a.city, device)
    name = "walls" if a.what == "walls" else f"svf_{a.city}"
    (a.out_dir / f"check_{name}.json").write_text(
        json.dumps({"fingerprint": code.fingerprint(device), "checks": checks}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
