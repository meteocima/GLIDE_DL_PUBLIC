"""A delivered member as the release publishes it (ADR 0020): its weights as `safetensors`
and a `config.json` holding what rebuilds the network — the frame and the fully resolved
model configuration — and nothing else. A `.ckpt` also holds the optimizer state, the
training loop and callback state and the run's provenance, which carries paths of the
machine it was trained on; none of that is needed to run the model.

The config records the sha256 of the `.ckpt` it came from, the digest the verdict JSONs
cite, so a published file can be traced to the scored one."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.era5land.digests import file_sha256
from src.era5land.emulator import Emulator
from src.era5land.frame import Frame

FORMAT = "glide-dl-member/1"
CHECKPOINT_PREFIX = "model."  # EmulatorModule keeps the network under `self.model`


def frame_sha256(frame: dict) -> str:
    """Digest of a frame as the configs carry it (keys sorted), equal across members that
    share one frame."""
    return hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).hexdigest()


def model_to_json(model: dict) -> dict:
    """`Emulator.config` with its tuples as lists; `model_from_json` reverses it."""
    return {k: list(v) if isinstance(v, tuple) else v for k, v in model.items()}


def model_from_json(model: dict) -> dict:
    defaults = Emulator.config()
    return {k: tuple(v) if isinstance(defaults.get(k), tuple) else v for k, v in model.items()}


def export_member(ckpt: Path, out_dir: Path, name: str) -> dict:
    """Write `{name}.safetensors` and `{name}.json` from a Lightning checkpoint of
    `EmulatorModule`; return the manifest entry: the digests of both files, of the frame and
    of the source `.ckpt`, with its epoch and step."""
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    hparams = raw["hyper_parameters"]
    weights = {
        k[len(CHECKPOINT_PREFIX) :]: v.contiguous().clone()
        for k, v in raw["state_dict"].items()
        if k.startswith(CHECKPOINT_PREFIX)
    }
    weights_path = out_dir / f"{name}.safetensors"
    save_file(weights, weights_path, metadata={"format": FORMAT})
    source = {
        "source_file": ckpt.name,
        "source_sha256": file_sha256(ckpt),
        "epoch": int(raw["epoch"]),
        "global_step": int(raw["global_step"]),
    }
    config = {
        "format": FORMAT,
        "weights": weights_path.name,
        "weights_sha256": file_sha256(weights_path),
        "frame": hparams["frame"],
        "model": model_to_json(Emulator.config(**hparams["model"])),
        **source,
    }
    config_path = out_dir / f"{name}.json"
    config_path.write_text(json.dumps(config, indent=1, sort_keys=True))
    return {
        "name": name,
        "config": config_path.name,
        "config_sha256": file_sha256(config_path),
        "weights": weights_path.name,
        "weights_sha256": config["weights_sha256"],
        "frame_sha256": frame_sha256(config["frame"]),
        **source,
    }


def load_member(config_path: Path) -> Emulator:
    """The network of one exported member, weights loaded strictly, on the CPU."""
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    if config.get("format") != FORMAT:
        raise ValueError(f"{config_path}: format {config.get('format')!r}, not {FORMAT!r}")
    weights_path = config_path.with_name(config["weights"])
    if file_sha256(weights_path) != config["weights_sha256"]:
        raise ValueError(f"{weights_path} does not match the digest in {config_path}")
    network = Emulator(Frame.from_dict(config["frame"]), **model_from_json(config["model"]))
    network.load_state_dict(load_file(weights_path), strict=True)
    return network
