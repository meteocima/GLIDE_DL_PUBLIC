"""Train one member of the ERA5-Land emulator ensemble (ADR 0008: one run per member,
members differ by --seed). Plain argparse, like the other ERA5-Land scripts: the
Hydra configs of `scripts/train.py` describe the zarr pipeline, not this one.

Cities and years come from the paper protocol (ADR 0012) unless overridden for a
development run; overrides are recorded in the run's hyperparameters, and may not name
a held-out city or a test year (`stage_split`, issue #19).

    CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_emulator.py --variant base \\
        --train-cities TRENTO --train-years 2018 --val-cities TRENTO --val-years 2018 \\
        --epochs 2 --n-train 2048 --n-val 256 --run-name smoke

The run is tracked in MLflow (experiment `era5land_emulator`, run `{run-name}_member{seed}`,
the store under experiments_log/): parameters with the resolved split, commit and frame
digest; validation scores and figures every epoch; the best checkpoint by `val/nll`
registered as `era5land_emulator_{run-name}_member{seed}`, alias `staging` (issue #22).
A CSV log stays beside the checkpoints.

Under DDP each rank draws its share of every epoch (EpochSampler); the validation
set is the same fixed sample set every epoch.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import lightning as L
import torch
from lightning.pytorch.utilities import CombinedLoader
from torch.utils.data import DataLoader

from src.era5land.emulator import DROPPABLE_INPUTS, LAMBDA_NLL, SCALE_HEADS, Emulator
from src.era5land.forcing import conditioning_names
from src.era5land.frame import Frame
from src.era5land.layout import DEFAULT_VARIANT, SITE, STORE_ROOT, VARIANTS, store_paths
from src.era5land.sampling import EpochSampler, PatchDataset, stage_split
from src.era5land.tracking import ARTIFACT_ROOT, EXPERIMENT, TRACKING_URI
from src.era5land.training import fit_member

RUNS_ROOT = SITE.optional("runs_root")
FRAME = Path(__file__).parent.parent / "configs" / "norm_stats" / "era5land_frame_v2.yaml"


class Patches(L.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.args = args

    def setup(self, stage=None):
        a = self.args
        common = dict(
            patch=a.patch,
            require_uhi=VARIANTS[a.variant].has_uhi,
            shadow_root=store_paths(a.variant, a.store_root).shadows,
        )
        root = store_paths(a.variant, a.store_root).root
        self.train = PatchDataset(
            root,
            stage_split("train", cities=a.train_cities, years=a.train_years),
            a.n_train,
            seed=a.seed,
            **common,
        )
        self.val = PatchDataset(
            root,
            stage_split("val", cities=a.val_cities, years=a.val_years),
            a.n_val,
            seed=0,
            **common,
        )
        self.novel_train = self.novel_val = None
        if getattr(a, "novelty_city", None):  # SDE-LOCO (#62): the city left out of F
            city = [a.novelty_city]
            self.novel_train = PatchDataset(
                root, stage_split("train", cities=city, years=a.train_years), a.n_train,
                seed=a.seed, **common,
            )  # fmt: skip
            self.novel_val = PatchDataset(
                root, stage_split("val", cities=city, years=a.val_years), a.n_val,
                seed=0, **common,
            )  # fmt: skip

    def _loader(self, dataset, sampler):
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            sampler=sampler,
            num_workers=self.args.workers,
            persistent_workers=self.args.workers > 0,
            multiprocessing_context="forkserver" if self.args.workers > 0 else None,
            pin_memory=True,
        )

    def _paired(self, seen, novel, fixed):
        """`{"seen", "novel"}` batches side by side (SDE-LOCO); plain batches otherwise."""
        t = self.trainer

        def loader(ds):
            return self._loader(ds, EpochSampler(len(ds), t.global_rank, t.world_size, fixed=fixed))

        if novel is None:
            return loader(seen)
        return CombinedLoader({"seen": loader(seen), "novel": loader(novel)}, mode="min_size")

    def train_dataloader(self):
        return self._paired(self.train, self.novel_train, fixed=False)

    def val_dataloader(self):
        return self._paired(self.val, self.novel_val, fixed=True)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--frame", type=Path, default=FRAME)
    ap.add_argument("--train-cities", nargs="*")
    ap.add_argument("--train-years", nargs="*", type=int)
    ap.add_argument("--val-cities", nargs="*")
    ap.add_argument("--val-years", nargs="*", type=int)
    ap.add_argument("--seed", type=int, default=0, help="the ensemble member")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--n-train", type=int, default=65_536, help="samples per epoch")
    ap.add_argument("--n-val", type=int, default=2_048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument(
        "--lr", type=float, default=1.5e-4, help="3e-4 diverged on ens_fc_v1 member 3 (2026-11-03)"
    )
    ap.add_argument("--model-channels", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.0, help=">0 for the MC dropout arm")
    ap.add_argument("--sde", action="store_true", help="the bottleneck SDE arm (ADR 0017)")
    ap.add_argument(
        "--concrete-dropout",
        action="store_true",
        help="the spatial concrete dropout arm (ADR 0017, 2026-11-26); leave --dropout at 0",
    )
    ap.add_argument(
        "--sde-unet",
        action="store_true",
        help="the SDE U-Net arm, g >= 0.5 as in Monaco et al.'s code (ADR 0017, 2026-11-26)",
    )
    ap.add_argument(
        "--g-free",
        action="store_true",
        help="with --sde-unet: g in (0, 1), the declared ablation sde_unet_free",
    )
    ap.add_argument(
        "--sigma-min",
        type=float,
        default=Emulator.config()["sigma_min"],
        help="floor of the residual scale, °C (ADR 0008/0017, 2026-11-11; ens_fc_v2 used 0.2)",
    )
    ap.add_argument(
        "--scale-head",
        choices=SCALE_HEADS,
        default=Emulator.config()["scale_head"],
        help="separate: σ's own head on detached decoder features, the NLL kept out of the trunk (#57)",
    )
    ap.add_argument(
        "--drop-inputs",
        nargs="+",
        choices=DROPPABLE_INPUTS,
        default=[],
        help="retraining ablation of the attribution study (ADR 0019 §22): inputs removed",
    )
    ap.add_argument(
        "--lambda-nll",
        type=float,
        default=LAMBDA_NLL,
        help="weight of the Student-t NLL in the loss; 0.1 since #57 (ens_fc_v5), 1.0 for ens_fc_v1-v4",
    )
    ap.add_argument(
        "--novelty-city",
        help="SDE-LOCO (#62): the training city left out of F, g's novelty (needs --sde-unet --g-free)",
    )
    ap.add_argument(
        "--novelty-target",
        type=Path,
        help="SDE-LOCO: g's target, from scripts/fit_novelty_target.py on the seen cities",
    )
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    ap.add_argument("--tracking-uri", default=TRACKING_URI)
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--artifact-root", default=ARTIFACT_ROOT, help="for a new experiment")
    args = ap.parse_args(argv)
    if args.novelty_city is not None:
        _check_sde_loco(ap, args)
    elif args.novelty_target is not None:
        ap.error("--novelty-target goes with --novelty-city")
    return args


def _check_sde_loco(ap, args):
    """The SDE-LOCO arm (ADR 0017 note of 2026-12-04): a free SDE U-Net, g's target given,
    and a left-out city that is a training city F does not train on."""
    if not (args.sde_unet and args.g_free):
        ap.error("--novelty-city needs --sde-unet --g-free (a free g)")
    if args.novelty_target is None:
        ap.error("--novelty-city needs --novelty-target")
    try:
        novel = stage_split("train", cities=[args.novelty_city], years=args.train_years)
        seen = stage_split("train", cities=args.train_cities, years=args.train_years)
    except ValueError as e:
        ap.error(f"--novelty-city: {e}")
    if set(novel.cities) & set(seen.cities):
        ap.error(f"--novelty-city {args.novelty_city}: F trains on it (--train-cities)")
    args.novelty_city = novel.cities[0]
    # F's checkpoint is selected on its seen cities alone: never on the left-out one
    if args.val_cities is None:
        args.val_cities = list(seen.cities)
    else:
        try:
            val = stage_split("val", cities=args.val_cities)
        except ValueError as e:
            ap.error(f"--val-cities: {e}")
        if set(val.cities) & set(novel.cities):
            ap.error(f"--val-cities: F would be selected on the left-out city {args.novelty_city}")


def main():
    args = parse_args()
    L.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    frame = Frame.load(args.frame)
    frame.require_conditioning(conditioning_names())  # what PatchDataset emits
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    fit_member(
        run_args,
        frame,
        Patches(args),
        tracking_uri=args.tracking_uri,
        experiment=args.experiment,
        artifact_location=args.artifact_root,
    )


if __name__ == "__main__":
    main()
