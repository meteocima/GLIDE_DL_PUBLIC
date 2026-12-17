"""Export the delivered ensemble for the release (ADR 0020, issue #63): one `safetensors` +
`config.json` per member and a `MANIFEST.json` binding each exported file to the sha256 of
the `.ckpt` the verdict JSONs cite, with the training commit.

    uv run python scripts/export_release_weights.py --out <dir> \\
        --checkpoints <member_0.ckpt> ... <member_3.ckpt> --training-commit 7a2020f...

Refuses checkpoints whose frames differ: the members of one ensemble share one frame.
The training commit is given, not read: the checkpoints do not record it (MLflow does).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.era5land.release import FORMAT, export_member, load_member


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    ap.add_argument("--training-commit", required=True, help="the members' git.commit in MLflow")
    ap.add_argument("--ensemble", required=True, help="the run name, e.g. ens_fc_v5")
    a = ap.parse_args(argv)

    members = [
        export_member(ckpt, a.out, name=f"member_{k}") for k, ckpt in enumerate(a.checkpoints)
    ]
    if len({m["frame_sha256"] for m in members}) != 1:
        raise ValueError("the members were trained with different frames; nothing to publish")
    for m in members:  # every file reloads strictly and matches its digest
        load_member(a.out / m["config"])
    manifest = {
        "format": FORMAT,
        "ensemble": a.ensemble,
        "training_commit": a.training_commit,
        "frame_sha256": members[0]["frame_sha256"],
        "members": members,
    }
    (a.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
