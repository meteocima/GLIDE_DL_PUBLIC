"""LOCO's descriptive measure (ADR 0017, amendment of 2026-11-11): on each training city, the
left-out member's |mu - mixture median| against the other members'."""

import numpy as np
import pytest

from src.era5land.loco import loco_deviation


def test_the_left_out_member_is_read_against_the_mean_of_the_others_weighted_by_coverage():
    # three members, one patch of 1 x 3 pixels; symmetric members, so the mixture median is
    # the middle member's mu
    mu = np.array([[[[1.0, 0.0, 9.0]]], [[[2.0, 2.0, 9.0]]], [[[3.0, 4.0, 9.0]]]])
    saved = {
        "mu": mu,
        "sigma": np.full_like(mu, 0.5),
        "nu": np.array([8.0, 8.0, 8.0]),
        "valid": np.array([[[True, True, False]]]),  # the third pixel is a roof
        "weight": np.array([[[1.0, 3.0, 100.0]]]),
        "sun_now": np.array([12.0]),
        "city": ["NAPOLI"],
        "time": ["2022-07-01T12"],
    }
    out = loco_deviation(saved, {"NAPOLI": 0})
    day = out["daytime"]["NAPOLI"]
    # left out: |1-2| = 1 (weight 1), |0-2| = 2 (weight 3); others: (0+1)/2, (0+2)/2
    assert day["member"] == 0
    assert day["left_out"] == pytest.approx(1.75)
    assert day["others"] == pytest.approx(0.875)
    assert day["ratio"] == pytest.approx(2.0)
    assert out["all"]["NAPOLI"]["left_out"] == pytest.approx(1.75)


def test_a_night_patch_counts_in_all_hours_only():
    mu = np.zeros((2, 1, 1, 1))
    saved = {
        "mu": mu,
        "sigma": np.ones_like(mu),
        "nu": np.array([8.0, 8.0]),
        "valid": np.ones((1, 1, 1), bool),
        "weight": np.ones((1, 1, 1)),
        "sun_now": np.array([-3.0]),
        "city": ["TRENTO"],
        "time": ["2022-07-01T00"],
    }
    out = loco_deviation(saved, {"TRENTO": 1})
    assert "TRENTO" in out["all"] and "TRENTO" not in out["daytime"]


def test_shards_read_together_give_the_reading_of_the_whole_dump():
    from src.era5land.loco import loco_reading, loco_sums, merge_sums

    rng = np.random.default_rng(0)
    mu = rng.normal(size=(3, 4, 2, 2))
    saved = {
        "mu": mu,
        "sigma": np.full_like(mu, 0.3),
        "nu": np.array([6.0, 7.0, 8.0]),
        "valid": np.ones((4, 2, 2), bool),
        "weight": rng.uniform(0.5, 2, (4, 2, 2)),
        "sun_now": np.array([5.0, -1.0, 5.0, 5.0]),
        "city": ["NAPOLI"] * 2 + ["TRENTO"] * 2,
    }
    halves = [
        {
            k: (v[:, s] if k in ("mu", "sigma") else v if k == "nu" else v[s])
            for k, v in saved.items()
        }
        for s in (slice(0, 2), slice(2, 4))
    ]
    left = {"NAPOLI": 0, "TRENTO": 2}
    whole = loco_deviation(saved, left)
    merged = loco_reading(merge_sums(loco_sums(h, left) for h in halves), left)
    for stratum in ("all", "daytime"):
        for city in whole[stratum]:
            assert merged[stratum][city]["ratio"] == pytest.approx(whole[stratum][city]["ratio"])
