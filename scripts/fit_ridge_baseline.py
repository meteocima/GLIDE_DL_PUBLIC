"""Fit the linear baseline of ADR 0017 (`src/era5land/baseline.py`): a global ridge
regression on the emulator's inputs, trained on the members' training split and
regularization chosen by MAE on the validation year (2021). CPU only; streams samples.

    uv run python scripts/fit_ridge_baseline.py --n-train 65536 --n-val 2048 \\
        --out <work>/emulator_runs/ridge/ridge.pkl

The samples are `PatchDataset`'s (the same draw as a member's first epoch with
`--seed`), so the baseline sees the same kind of patches as the emulator. Every feature
is a pixel: one 256² patch is ~65k rows, which is why the number of patches stays modest.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.baseline import select_alpha
from src.era5land.layout import DEFAULT_VARIANT, STORE_ROOT, VARIANTS, store_paths
from src.era5land.sampling import PatchDataset, stage_split

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


class Samples:
    """`ds[0] … ds[n-1]`, re-iterable (`PatchDataset` accepts any index, so a plain
    `for` over it would never end) and never held in memory at once."""

    def __init__(self, ds):
        self.ds = ds

    def __iter__(self):
        return (self.ds[i] for i in range(len(self.ds)))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--train-cities", nargs="*")
    ap.add_argument("--train-years", nargs="*", type=int)
    ap.add_argument("--val-cities", nargs="*")
    ap.add_argument("--val-years", nargs="*", type=int)
    ap.add_argument("--n-train", type=int, default=4096)
    ap.add_argument("--n-val", type=int, default=512)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alphas", nargs="*", type=float, default=ALPHAS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    paths = store_paths(a.variant, a.store_root)
    common = dict(patch=a.patch, require_uhi=VARIANTS[a.variant].has_uhi, shadow_root=paths.shadows)
    train = PatchDataset(
        paths.root,
        stage_split("train", cities=a.train_cities, years=a.train_years),
        a.n_train,
        seed=a.seed,
        **common,
    )
    val = PatchDataset(
        paths.root,
        stage_split("val", cities=a.val_cities, years=a.val_years),
        a.n_val,
        seed=0,
        **common,
    )
    model = select_alpha(Samples(train), Samples(val), a.alphas)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(pickle.dumps(model))
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    meta |= {"alpha": model.alpha, "sigma": model.sigma}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"alpha {model.alpha}, sigma {model.sigma:.3f} °C -> {a.out}")


if __name__ == "__main__":
    main()
