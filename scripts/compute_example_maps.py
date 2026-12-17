"""The fields of Fig. 2 (what the emulator returns), computed once on a GPU.

    CUDA_VISIBLE_DEVICES=4 uv run python scripts/compute_example_maps.py \
        --out docs/cee_manuscript/figures/data/fig2_roma_2022072611.npz

The hour is the one the registered rule chose (ADR 0017, "Also fixed now"; second amendment
of 2026-10-15): Roma, 2022-07-26, 11 UTC (`ens_verdict.json`, `example`). The crop, not
registered, was fixed with the user on 2026-12-14 before any map was drawn: the 512² window,
on a 64-px grid, with the most reference pixels within ±1 °C of 38 °C, so that P(UTCI > 38 °C)
varies inside it (`paper_figures.densest_window`). A first rule, the most pixels above 38 °C,
gave a crop above both thresholds everywhere and was replaced (user, same day).
Every patch of the domain tiling (256 px, stride 128, `evaluation.domain_origins`) that
touches the crop is run through the four members of `ens_fc_v5`; each member's μ and σ are
Hann-blended (`evaluation.blend`) and the mixture formed per pixel (`ensemble_fields`), as
`evaluation.blend_members` does for whole domains (ADR 0017, Q26). Saved: the reference
over the whole domain at 1/8 resolution (for the inset) and, on the crop, the reference,
the median, the residual scale, the ensemble spread and P(UTCI > 32, 38 °C).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402

from scripts.evaluate_emulator import load_models, same_frame  # noqa: E402
from src.era5land.inference import PATCH, UserCity, patch_origins, predict_hour  # noqa: E402
from src.era5land.layout import store_paths  # noqa: E402
from src.era5land.paper_figures import densest_window  # noqa: E402
from src.era5land.sampling import PatchDataset, stage_split  # noqa: E402
from src.era5land.site import current as current_site  # noqa: E402
from src.era5land.target_store import NODATA, SCALE, SVF_FILE  # noqa: E402
from src.utils.cee_protocol import CEE_THRESHOLDS  # noqa: E402

# The delivered ensemble's checkpoints, relative to this machine's runs root (site config):
# epoch 49 of each member, the best val/nll (docs/research/ens_fc_v5_evaluation/README.md).
DELIVERED = [f"ens_fc_v5/member_{m}/checkpoints/epoch=49-step=204800.ckpt" for m in range(4)]
CROP, CROP_STRIDE = 512, 64  # the crop rule (user, 2026-12-14)
THRESHOLDS = tuple(t for t in CEE_THRESHOLDS if t in (32.0, 38.0))
NEAR, BAND = THRESHOLDS[-1], 1.0  # the crop centres on the 38 °C boundary, ±1 °C


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--city", default="Roma")
    ap.add_argument("--time", default="2022-07-26T11:00")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--checkpoints", nargs="+", type=Path, default=None, help="default: ens_fc_v5, epoch 49"
    )
    args = ap.parse_args(argv)
    checkpoints = args.checkpoints or [Path(current_site()["runs_root"]) / c for c in DELIVERED]

    paths = store_paths("fc")
    when = pd.Timestamp(args.time)
    ds = PatchDataset(
        paths.root,
        stage_split("held_out", cities=[args.city], years=[when.year]),
        n=0,
        patch=PATCH,
        shadow_root=paths.shadows,
    )
    (city,) = ds.cities
    times = pd.DatetimeIndex(city.hours.times).tz_localize(None)
    (k,) = np.flatnonzero(times == when)

    with rasterio.open(city.files[city.file_index[k]]) as f:
        raw = f.read(int(city.band[k]) + 1, masked=False)
        pixel_m = float(abs(f.transform.a))
    reference = np.where(raw != NODATA, raw * np.float32(SCALE), np.float32(np.nan))
    near = np.abs(np.nan_to_num(reference, nan=-99.0) - NEAR) <= BAND
    r0, c0 = densest_window(near, CROP, CROP_STRIDE)

    members, frames = load_models(checkpoints, "cpu")
    if not all(same_frame(frames[0], f) for f in frames[1:]):
        raise ValueError("the members were trained with different frames")
    user_city = UserCity(
        name=city.name,
        statics=city.statics,
        svf=city.files[city.file_index[k]].parent / SVF_FILE,
        shadows=city.shadow_files[city.file_index[k]].parent,
        forcing=city.forcing,
    )
    fields = predict_hour(
        user_city,
        members,
        when,
        THRESHOLDS,
        window=(r0, c0, CROP, CROP),
        device=args.device,
        batch_size=args.batch_size,
    )
    nu = fields["nu"]
    patches = len(patch_origins(city.shape, (r0, c0, CROP, CROP)))
    crop_ref = reference[r0 : r0 + CROP, c0 : c0 + CROP]
    invalid = np.isnan(crop_ref)

    def masked(x):
        return np.where(invalid, np.nan, x).astype("float32")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        city=args.city,
        time=args.time,
        crop_origin=np.array([r0, c0]),
        crop_size=CROP,
        pixel_m=pixel_m,
        domain_reference_1_8=reference[::8, ::8].astype("float32"),
        reference=crop_ref.astype("float32"),
        median=masked(fields["median"]),
        residual_scale=masked(fields["residual_scale"]),
        ensemble_spread=masked(fields["ensemble_spread"]),
        p_exceed_32=masked(fields["exceedance"][..., 0]),
        p_exceed_38=masked(fields["exceedance"][..., 1]),
        patches=patches,
        nu=nu,
        checkpoints=np.array([str(p) for p in checkpoints]),
    )
    print(
        f"crop at {r0},{c0}; {patches} patches; MAE on the crop "
        f"{np.nanmean(np.abs(masked(fields['median']) - crop_ref)):.4f} °C"
    )


if __name__ == "__main__":
    main()
