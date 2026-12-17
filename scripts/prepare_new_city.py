"""Prepare a new city that has the GLIDE-SOL preprocessor's statics but no GLIDE-SOL run
(issue #24; ADR 0018 amendment of 2026-12-16): walls, aspect, the Sky View Factor on the
training chain's 16 tiles and the shadow codes of one cycle's dates, computed by GLIDE-DL's
own code (ADR 0020; equal bit for bit to GLIDE-SOL's at the training chain's commit), into
the store's forecast variant. A city prepared before 2026-12-16 (Forlì) was prepared with
GLIDE-SOL's functions, under another fingerprint: a rerun is refused until it is moved aside.

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/prepare_new_city.py --city FORLI \\
        --source-dir <forecast archive>/data/Forl_for_solweig \\
        --cycle 2026-08-17T12 \\
        --verified docs/research/issue24_computed_inputs/verification.json

Refuses to run unless --verified is a record of `scripts/check_computed_inputs.py` that found
every input bit-identical under this code, GPU model, torch and CUDA (`require_verified`).
The source directory is read only. Layout and provenance: `src/era5land/computed_inputs.py`.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.computed_inputs import load_computed_inputs, prepare_city  # noqa: E402
from src.era5land.layout import STORE_ROOT  # noqa: E402
from src.era5land.shadows import load_shadow_function  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--city", required=True, help="store spelling, upper case (FORLI)")
    ap.add_argument("--source-dir", type=Path, required=True, help="its {City}_for_solweig/")
    ap.add_argument("--cycle", required=True, help="issue time whose dates get shadows")
    ap.add_argument("--verified", type=Path, required=True)
    ap.add_argument("--store-root", type=Path, default=STORE_ROOT)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    code = load_computed_inputs()  # GLIDE-DL's own code (ADR 0020)
    shadow = load_shadow_function()
    provenance = prepare_city(
        code,
        shadow,
        a.source_dir,
        a.city,
        json.loads(a.verified.read_text()),
        cycle=datetime.fromisoformat(a.cycle),
        store_root=a.store_root,
        device=a.device,
    )
    print(json.dumps(provenance["outputs"], indent=2))


if __name__ == "__main__":
    main()
