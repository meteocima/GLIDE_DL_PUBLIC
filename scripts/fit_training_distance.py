"""Fit the distance-from-training model of ADR 0017's secondary analysis of place
(`evaluation.DistanceModel`) on the training cities, 2013-2020, in the frame's encoding:
the conditioning vector of every drawable hour, and the encoded statics plus the sky
view factor of one pixel in `--stride` × `--stride`, for every training year (the sky
view factor follows each year's tiling). CPU only. Rows weigh as the sampler's do (ADR
0016: valid pixels × hours) only approximately: every hour of a city once, every pixel
of the grid once per year, roofs included.

`--frame` must be the frame of the checkpoints the distances will be read with:
`scripts/evaluate_emulator.py` refuses a distance model fitted in another frame.

    uv run python scripts/fit_training_distance.py --out .../distance.pkl

The pickle goes to `scripts/evaluate_emulator.py --distance`.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.era5land.evaluation import DistanceModel
from src.era5land.frame import Frame
from src.era5land.layout import DEFAULT_VARIANT, STORE_ROOT, VARIANTS, store_paths
from src.era5land.sampling import PatchDataset, stage_split

FRAME = Path(__file__).parent.parent / "configs" / "norm_stats" / "era5land_frame_v2.yaml"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--frame", type=Path, default=FRAME)
    ap.add_argument("--cities", nargs="*", help="development runs only")
    ap.add_argument("--years", nargs="*", type=int, help="development runs only")
    ap.add_argument("--stride", type=int, default=16, help="one static pixel in stride²")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    frame = Frame.load(a.frame)
    split = stage_split("train", cities=a.cities, years=a.years)
    paths = store_paths(a.variant, a.store_root)
    ds = PatchDataset(paths.root, split, n=0, require_uhi=VARIANTS[a.variant].has_uhi)
    conditioning, statics = [], []
    for city in split.cities:
        conditioning.append(ds.conditioning_rows(city))
        # the sky view factor follows each year's tiling: every year's, the statics with it
        statics += [ds.statics_and_svf(city, year, a.stride) for year in split.years]
        print(f"{city}: {len(conditioning[-1])} hours, {len(split.years)} years", flush=True)
    conditioning = np.concatenate(conditioning)
    model = DistanceModel.fit(frame, conditioning, statics)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(pickle.dumps(model))
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    meta |= {"cities": list(split.cities), "years": list(split.years), "hours": len(conditioning)}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
