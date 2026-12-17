"""Validation artifacts of one emulator member (issue #22): what lands on disk."""

import numpy as np
import pandas as pd

from src.era5land.validation_artifacts import write_validation_artifacts


def diagnostics():
    n = np.zeros(24)
    n[12] = 10
    nan24 = np.where(n > 0, 1.0, np.nan)
    p = np.round(np.arange(0.01, 1.0, 0.01), 2)
    rel = {
        "count": np.arange(10.0),
        "predicted": np.linspace(0.05, 0.95, 10),
        "reference": np.linspace(0.05, 0.95, 10),
    }
    return {
        "hourly": {"n": n, "mae": nan24, "bias": nan24, "sigma_mean": nan24},
        "qq": {"probability": p, "empirical": p - 0.5, "theoretical": p - 0.5},
        "reliability": {26: rel, 32: rel, 38: rel},
        "example": {
            "median": np.full((8, 8), 25.0),
            "sigma": np.ones((8, 8)),
            "error": np.zeros((8, 8)),
            "time": "2021-07-01T12:00:00",
            "city": "TRENTO",
        },
    }


def test_the_metric_history_has_one_row_per_epoch(tmp_path):
    write_validation_artifacts(diagnostics(), {"mae": 2.0, "nll": 3.0}, epoch=0, out_dir=tmp_path)
    write_validation_artifacts(diagnostics(), {"mae": 1.5, "nll": 2.5}, epoch=1, out_dir=tmp_path)
    write_validation_artifacts(diagnostics(), {"mae": 1.4, "nll": 2.4}, epoch=1, out_dir=tmp_path)
    h = pd.read_csv(tmp_path / "val_metric_history.csv")
    assert list(h["epoch"]) == [0, 1]
    assert list(h["mae"]) == [2.0, 1.4]  # a rewritten epoch replaces its row


FIGURES = {"val_qq.png", "val_hourly.png", "val_reliability.png", "val_example_map.png"}


def test_the_figures_are_written_at_fixed_paths(tmp_path):
    paths = write_validation_artifacts(diagnostics(), {"mae": 2.0}, epoch=0, out_dir=tmp_path)
    assert {p.name for p in paths} == FIGURES | {"val_metric_history.csv"}
    for name in FIGURES:
        assert (tmp_path / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_rank_without_an_example_writes_every_other_figure(tmp_path):
    d = diagnostics()
    d["example"] = None  # no valid patch seen in the first batch
    paths = write_validation_artifacts(d, {"mae": 2.0}, epoch=0, out_dir=tmp_path)
    assert {p.name for p in paths} == FIGURES - {"val_example_map.png"} | {"val_metric_history.csv"}
