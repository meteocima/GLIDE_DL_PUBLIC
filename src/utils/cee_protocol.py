"""Guardrails and provenance helpers for the CEE UTCI experiments.

This module deliberately contains policy checks, not model logic.  Keeping the
paper protocol executable makes it harder for an inference or calibration job
to accidentally change the scientific population defined in the manuscript.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

# ADR 0012: corners in training, interior held out, measured on ERA5-Land forcing.
CEE_TRAINING_CITIES = ("Napoli", "Palermo", "Bologna", "Trento", "Venezia-Mestre")
CEE_HELD_OUT_CITIES = ("Roma", "Pescara", "Torino")
CEE_THRESHOLDS = (9.0, 26.0, 32.0, 38.0, 46.0)


def normalize_city(name: str) -> str:
    """Normalise a city spelling to its canonical comparison key.

    Folds case and the `-`/`_`/space separators, so `Venezia-Mestre`,
    `Venezia_Mestre` and `venezia mestre` all compare equal.  Truncated
    spellings are handled by `_held_out_keys`, not here: this function stays a
    faithful, order-preserving rename so `split_hash` remains a function of the
    declared split rather than of how it was typed.
    """
    return str(name).strip().lower().replace("_", "-").replace(" ", "-")


# Spellings of a reference city that `normalize_city` does not fold: the predictions and the
# forecast store name Venezia-Mestre after the first token of its zarr stem.
REFERENCE_CITY_ALIASES = {"venezia": "Venezia-Mestre"}


def reference_city(name: str) -> str | None:
    """The canonical name of the training or held-out city (ADR 0012) that `name` spells,
    or None. Unlike the held-out guard it does not over-catch: a city that only shares a
    first token with a reference city is not one."""
    key = normalize_city(name)
    for city in CEE_TRAINING_CITIES + CEE_HELD_OUT_CITIES:
        if key in {normalize_city(city), normalize_city(city).replace("-", "")}:
            return city
    return REFERENCE_CITY_ALIASES.get(key)


def _held_out_keys(held_out: Sequence[str]) -> set[str]:
    """Every spelling that must trip the held-out guard, for each held-out city.

    Beyond the normalised name this includes the separator-free form and the
    first token, because the data layer writes `Venezia_Mestre` while inference
    addresses the same city as `Venezia` (the zarr stem is split on `_`).  The
    guard deliberately over-catches: wrongly blocking a city costs a rename,
    wrongly admitting one silently contaminates the held-out evidence.
    """
    keys: set[str] = set()
    for city in held_out:
        key = normalize_city(city)
        keys.update({key, key.replace("-", ""), key.split("-")[0]})
    return keys


def _plain(value: Any) -> Any:
    """Convert OmegaConf containers and numpy scalars to JSON-safe values."""
    if hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def split_hash(
    training_cities: Sequence[str],
    validation_cities: Sequence[str],
    test_cities: Sequence[str],
    held_out_cities: Sequence[str] = CEE_HELD_OUT_CITIES,
) -> str:
    payload = {
        "training": sorted(map(normalize_city, training_cities)),
        "validation": sorted(map(normalize_city, validation_cities)),
        "test": sorted(map(normalize_city, test_cities)),
        "held_out": sorted(map(normalize_city, held_out_cities)),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def validate_cee_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the CEE protocol and return provenance metadata.

    ``config`` may be a plain dict or an OmegaConf ``DictConfig``.
    """
    cfg = _plain(config)
    target = str(cfg.get("target_variable", cfg.get("data", {}).get("target_variable", ""))).lower()
    if target != "utci":
        raise ValueError(f"CEE production target must be UTCI, got {target!r}")

    training = tuple(cfg.get("training_cities", CEE_TRAINING_CITIES))
    validation = tuple(cfg.get("validation_cities", ()))
    test = tuple(cfg.get("test_cities", ()))
    calibration = tuple(cfg.get("calibration_cities", ()))
    selection = tuple(cfg.get("model_selection_cities", ()))
    held_out = tuple(cfg.get("held_out_cities", CEE_HELD_OUT_CITIES))
    forbidden = _held_out_keys(held_out)
    for name, cities in (
        ("training", training),
        ("validation", validation),
        ("test", test),
        ("calibration", calibration),
        ("model selection", selection),
    ):
        overlap = sorted(c for c in cities if normalize_city(c) in forbidden)
        if overlap:
            raise ValueError(f"CEE held-out cities in {name} split: {overlap}")

    if not training:
        raise ValueError("CEE protocol requires at least one training city")
    protocol = str(cfg.get("protocol", "retrospective_emulation"))
    if protocol not in {"retrospective_emulation", "operational_forecast"}:
        raise ValueError(f"Unknown CEE protocol {protocol!r}")
    if protocol == "operational_forecast":
        # Issue-time closure, not one-sidedness.  DL_SOL post-processes whatever
        # weather fields it is handed: the temporal window may read frames after
        # t, provided every frame it touches comes from the SAME forecast run and
        # is therefore available at issue time.  Boundary leads clamp to the first
        # and last frame of the run (the `centered_clamped` anchor), so the window
        # never reaches outside it.  Requiring a one-sided window instead would
        # buy no protection and would force a retrain of the bidirectional model.
        closure = cfg.get("issue_time_closure", cfg.get("causal_context"))
        if "issue_time_closure" not in cfg and "causal_context" in cfg:
            warnings.warn(
                "`causal_context` is deprecated; use `issue_time_closure`. The check is "
                "that every window frame comes from the same forecast run, not that the "
                "window is one-sided.",
                UserWarning,
                stacklevel=2,
            )
        if not bool(closure):
            raise ValueError(
                "Operational forecast mode requires issue_time_closure=true "
                "(every temporal-window frame drawn from the same forecast run)"
            )
        if not cfg.get("lead_times_hours"):
            raise ValueError("Operational forecast mode requires lead_times_hours")

    return {
        "protocol": protocol,
        "target_variable": "utci",
        "checkpoint": str(cfg.get("checkpoint") or ""),
        "training_cities": list(training),
        "validation_cities": list(validation),
        "test_cities": list(test),
        "held_out_cities": list(held_out),
        # Recorded, not hashed: `split_hash` covers the city lists only, and
        # widening it would change the hash every existing store carries.
        "temporal_split": cfg.get("temporal_split", {}),
        "split_hash": split_hash(training, validation, test, held_out),
    }


def assert_inference_city(city: str, metadata: Mapping[str, Any]) -> None:
    """Reject a held-out city if it is accidentally assigned to a fit stage."""
    held_out = _held_out_keys(metadata.get("held_out_cities", CEE_HELD_OUT_CITIES))
    stage = str(metadata.get("stage", "inference")).lower()
    if normalize_city(city) in held_out and stage in {
        "train",
        "validation",
        "calibration",
        "selection",
    }:
        raise ValueError(f"CEE held-out city {city!r} is forbidden during {stage}")


def write_protocol_manifest(path: str | Path, metadata: Mapping[str, Any]) -> Path:
    """Write a stable, human-readable protocol manifest."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_plain(dict(metadata)), indent=2, sort_keys=True) + "\n")
    return out
