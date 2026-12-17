"""The confirmatory verdicts of ADR 0017 on the forecast cycles (amendments of 2026-10-27
and 2026-11-11): criterion 1 on the forcing and new-city axes, criterion 2 on the new
cities, and the thesis (b) rule, from synthetic per-day accumulations."""

import re

import numpy as np
import pytest

DATES = [f"2026-08-{d:02d}" for d in (8, 9, 10, 11, 12, 13, 28, 29, 30)] + [
    "2026-09-01",
    "2026-09-02",
    "2026-09-03",
]


def cycle_days(spread, seed=0, informative=True, distance=1.0, dates=DATES):
    """A city's daytime `CityDays` over the cycles' dates: errors the spread orders
    (informative) or not, every pixel at one static distance from the training data."""
    from src.era5land.evaluation import CityDays

    rng = np.random.default_rng(seed)
    days = CityDays(thin=1)
    for date in dates:
        error = rng.exponential(1.0, (8, 8)).astype("float32")
        key = error if informative else rng.uniform(size=(8, 8)).astype("float32")
        days.add(
            f"{date}T12",
            {
                "error": error,
                "spread": (spread * (1 + key)).astype("float32"),
                "scale": rng.uniform(size=(8, 8)).astype("float32"),
                "target": np.full((8, 8), 30.0, "float32"),
                "weight": np.ones((8, 8), "float32"),
                "exceedance": np.zeros((8, 8, 0), "float32"),
                "distance_static": np.full((8, 8), distance, "float32"),
            },
            np.ones((8, 8), bool),
        )
    return days


REFERENCE = ["NAPOLI", "PALERMO", "BOLOGNA", "TRENTO", "VENEZIA", "ROMA", "PESCARA", "TORINO"]
TRAINING = REFERENCE[:5]
NEW = ["BARI", "CATANIA", "FIRENZE", "MILANO"]


def daytime(cities: dict) -> dict:
    return {("daytime", c): d for c, d in cities.items()}


def test_the_forcing_axis_passes_when_forecast_forcing_raises_the_spread_in_every_city():
    """Same city, same pixel-hours, two forcings: each reference city's ratio of the
    spread under WRF to that under ERA5-Land, with its day-block interval; a city whose
    spread does not grow makes the axis mixed, and is named."""
    from src.era5land.confirmatory import confirmatory_verdict

    era5land = {c: cycle_days(1.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast = {c: cycle_days(2.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast["TORINO"] = cycle_days(1.0, seed=7)  # its spread does not move
    qualifying = {"forcing": REFERENCE, "new_city": []}

    report = confirmatory_verdict(daytime(forecast), daytime(era5land), qualifying, n=200)

    axis = report["forcing_axis"]
    assert axis["verdict"] == "mixed"
    assert axis["cities"]["NAPOLI"]["ratio"] == pytest.approx(2.0)
    assert axis["cities"]["NAPOLI"]["lo"] > 1.0
    assert axis["cities"]["TORINO"]["ratio"] == pytest.approx(1.0)
    assert axis["cities"]["NAPOLI"]["days"] == len(DATES)
    assert axis["failing"] == ["TORINO"]


def test_without_the_era5land_side_the_forcing_axis_is_not_evaluated_not_failed():
    from src.era5land.confirmatory import confirmatory_verdict

    forecast = {c: cycle_days(2.0, seed=i) for i, c in enumerate(REFERENCE)}
    qualifying = {"forcing": REFERENCE, "new_city": []}

    axis = confirmatory_verdict(daytime(forecast), None, qualifying, n=50)["forcing_axis"]

    assert axis["verdict"] == "not evaluated"
    assert "ERA5-Land" in axis["reason"]


def test_a_city_below_the_minimum_of_cycles_is_described_not_tested():
    """Napoli has fewer clean agreed cycles than the minimum: its ratio is reported without
    entering the verdict. With no city tested the axis is not evaluated."""
    from src.era5land.confirmatory import confirmatory_verdict

    era5land = {c: cycle_days(1.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast = {c: cycle_days(2.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast["NAPOLI"] = cycle_days(0.5, seed=0)  # would fail, but is not tested

    some = confirmatory_verdict(
        daytime(forecast), daytime(era5land), {"forcing": REFERENCE[1:], "new_city": []}, n=50
    )["forcing_axis"]
    assert some["verdict"] == "pass"
    assert "NAPOLI" not in some["cities"]
    assert some["described"]["NAPOLI"]["ratio"] == pytest.approx(0.5)

    none = confirmatory_verdict(
        daytime(forecast), daytime(era5land), {"forcing": [], "new_city": []}, n=50
    )["forcing_axis"]
    assert none["verdict"] == "not evaluated"
    assert set(none["described"]) == set(REFERENCE)


def test_the_forcing_axis_reports_training_and_held_out_cities_apart():
    from src.era5land.confirmatory import confirmatory_verdict

    era5land = {c: cycle_days(1.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast = {c: cycle_days(2.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast["ROMA"] = cycle_days(0.5, seed=5)

    axis = confirmatory_verdict(
        daytime(forecast), daytime(era5land), {"forcing": REFERENCE, "new_city": []}, n=50
    )["forcing_axis"]

    assert axis["training"]["verdict"] == "pass"
    assert set(axis["training"]["cities"]) == set(TRAINING)
    assert axis["held_out"]["verdict"] == "mixed"
    assert axis["held_out"]["failing"] == ["ROMA"]
    assert set(axis["held_out"]["cities"]) == {"ROMA", "PESCARA", "TORINO"}
    assert axis["verdict"] == "mixed" and axis["failing"] == ["ROMA"]


def test_the_new_city_axis_compares_spreads_at_equal_static_distance_under_wrf():
    """Both sides under WRF on the same cycles: Bari's spread is twice the training cities'
    at the same distance, Milano's is not. The registered ratio of means is reported beside it
    with no verdict, its days drawn jointly with the training cities' (issue #35)."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast = {c: cycle_days(1.0, seed=i) for i, c in enumerate(TRAINING)}
    forecast |= {"BARI": cycle_days(2.0, seed=10), "MILANO": cycle_days(1.0, seed=11)}
    qualifying = {"forcing": TRAINING, "new_city": ["Bari", "Milano"]}

    axis = confirmatory_verdict(daytime(forecast), None, qualifying, n=200)["new_city_axis"]

    assert axis["statistic"] == "spread at equal distance" and axis["distance"] == "static"
    assert axis["verdict"] == "mixed" and axis["failing"] == ["MILANO"]
    assert axis["cities"]["BARI"]["spread_at_equal_distance"] == pytest.approx(2.0, rel=0.05)
    registered = axis["registered_ratio"]  # secondary (revision of 2026-11-11), no verdict
    assert "verdict" not in registered
    assert registered["cities"]["BARI"]["ratio"] == pytest.approx(2.0, rel=0.05)
    assert registered["cities"]["MILANO"]["lo"] < 1.0 < registered["cities"]["BARI"]["lo"]


def test_the_new_city_axis_reads_only_the_training_cities_as_its_reference():
    """Held-out cities are on the cycles too (forcing axis), but the new cities are compared
    with the five training cities only; a new city below the minimum is described."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast = {c: cycle_days(1.0, seed=i) for i, c in enumerate(TRAINING)}
    forecast |= {c: cycle_days(5.0, seed=20 + i) for i, c in enumerate(["ROMA", "TORINO"])}
    forecast |= {"BARI": cycle_days(2.0, seed=10), "CATANIA": cycle_days(2.0, seed=12)}
    qualifying = {"forcing": TRAINING + ["ROMA", "TORINO"], "new_city": ["BARI"]}

    axis = confirmatory_verdict(daytime(forecast), None, qualifying, n=50)["new_city_axis"]

    assert axis["cities"]["BARI"]["spread_at_equal_distance"] == pytest.approx(2.0, rel=0.05)
    assert set(axis["cities"]) == {"BARI"}
    assert set(axis["described"]) == {"CATANIA"}
    assert axis["verdict"] == "pass"


def test_criterion_2_is_judged_on_the_new_cities_against_zero():
    from src.era5land.confirmatory import confirmatory_verdict

    forecast = {c: cycle_days(1.0, seed=i) for i, c in enumerate(TRAINING)}
    forecast |= {
        "BARI": cycle_days(2.0, seed=10),
        "FIRENZE": cycle_days(2.0, seed=13, informative=False),
    }
    qualifying = {"forcing": TRAINING, "new_city": ["BARI", "FIRENZE"]}

    c2 = confirmatory_verdict(daytime(forecast), None, qualifying, n=200)["criterion_2_new_cities"]

    assert c2["bound"] == 0.0
    assert c2["cities"]["BARI"]["gap"] > 0 and c2["cities"]["BARI"]["lo"] > 0
    assert c2["verdict"] == "mixed" and c2["failing"] == ["FIRENZE"]
    assert set(c2["spread_within_scale_classes"]) == {"BARI", "FIRENZE"}


def all_axes(forcing_spread=2.0, bari_spread=2.0, bari_informative=True):
    era5land = {c: cycle_days(1.0, seed=i) for i, c in enumerate(REFERENCE)}
    forecast = {c: cycle_days(forcing_spread, seed=i) for i, c in enumerate(REFERENCE)}
    # the training cities are the new-city axis's reference at the forcing spread
    forecast["BARI"] = cycle_days(
        forcing_spread * bari_spread, seed=10, informative=bari_informative
    )
    return daytime(forecast), daytime(era5land)


def test_thesis_b_is_claimed_only_when_all_three_confirmatory_verdicts_pass():
    from src.era5land.confirmatory import confirmatory_verdict

    qualifying = {"forcing": REFERENCE, "new_city": ["BARI"]}
    claimed = confirmatory_verdict(*all_axes(), qualifying, n=200)["thesis_b"]
    assert claimed["claimed"] is True
    assert claimed["verdicts"] == {
        "forcing_axis": "pass",
        "new_city_axis": "pass",
        "criterion_2_new_cities": "pass",
    }

    no_c2 = confirmatory_verdict(*all_axes(bari_informative=False), qualifying, n=200)
    assert no_c2["thesis_b"]["claimed"] is False
    assert no_c2["thesis_b"]["verdicts"]["criterion_2_new_cities"] == "fail"

    forecast, _ = all_axes()
    no_forcing_side = confirmatory_verdict(forecast, None, qualifying, n=200)["thesis_b"]
    assert no_forcing_side["claimed"] is False  # "not evaluated" never supports the claim
    assert no_forcing_side["verdicts"]["forcing_axis"] == "not evaluated"


def test_an_arm_without_spread_gets_no_confirmatory_verdict():
    from src.era5land.confirmatory import confirmatory_verdict

    forecast = {c: cycle_days(np.nan, seed=i) for i, c in enumerate(TRAINING + ["BARI"])}
    qualifying = {"forcing": TRAINING, "new_city": ["BARI"]}

    report = confirmatory_verdict(daytime(forecast), daytime(forecast), qualifying, n=20)

    assert report["criteria"] == "not applicable"
    assert report["thesis_b"]["claimed"] is False


def test_every_other_stratum_is_reported_with_the_same_statistics_and_no_verdict():
    """Lead bands, water and degraded hours (ADR 0017, third amendment of 2026-11-11), and
    the all-hours and hot strata: described, never judged."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast, era5land = all_axes()
    lead = "daytime|lead_25-48"
    forecast |= {(lead, c): d for (_, c), d in forecast.items()}
    era5land |= {(lead, c): d for (_, c), d in era5land.items()}
    qualifying = {"forcing": REFERENCE, "new_city": ["BARI"]}

    report = confirmatory_verdict(forecast, era5land, qualifying, n=50)

    secondary = report["secondary"][lead]
    assert secondary["forcing_axis"]["cities"]["ROMA"]["ratio"] == pytest.approx(2.0)
    assert "BARI" in secondary["new_city_axis"]["cities"]
    assert "BARI" in secondary["criterion_2_new_cities"]["cities"]
    for axis in ("forcing_axis", "new_city_axis", "criterion_2_new_cities"):
        assert "verdict" not in secondary[axis]
    assert set(report["secondary"]) == {lead}


def test_the_errors_are_reported_per_stratum_and_city_on_both_forcings():
    """ADR 0017, amendment of 2026-10-27: MAE, RMSE, bias and criterion 2's discard gap on
    the reference and the new cities, secondary, no verdict."""
    from src.era5land.confirmatory import confirmatory_verdict
    from src.era5land.evaluation import CityDays

    forecast, era5land = all_axes()
    known = CityDays(thin=1)
    fields = {
        "error": np.full((8, 8), 2.0, "float32"),
        "signed_error": np.full((8, 8), -2.0, "float32"),
        "spread": np.ones((8, 8), "float32"),
        "scale": np.ones((8, 8), "float32"),
        "target": np.full((8, 8), 30.0, "float32"),
        "weight": np.ones((8, 8), "float32"),
        "exceedance": np.zeros((8, 8, 0), "float32"),
    }
    known.add("2026-08-08T12", fields, np.ones((8, 8), bool))
    forecast[("daytime", "MILANO")] = known
    report = confirmatory_verdict(forecast, era5land, {"forcing": [], "new_city": []}, n=20)

    errors = report["errors"]["daytime"]
    assert set(errors["wrf"]) == set(REFERENCE) | {"BARI", "MILANO"}
    assert set(errors["era5land"]) == set(REFERENCE)
    assert errors["wrf"]["MILANO"] == {
        "mae": pytest.approx(2.0),
        "rmse": pytest.approx(2.0),
        "bias": pytest.approx(-2.0),
        "discard_gap": errors["wrf"]["MILANO"]["discard_gap"],
    }
    assert "gap" in errors["wrf"]["ROMA"]["discard_gap"]
    assert "verdict" not in errors["wrf"]["ROMA"]["discard_gap"]
    assert errors["wrf"]["BARI"]["rmse"] is None  # scored without the moments


def test_the_combined_cell_compares_held_out_under_wrf_with_training_under_era5land():
    """Both changes at once (ADR 0017, amendment of 2026-10-27): secondary, no verdict."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast, era5land = all_axes(forcing_spread=3.0)
    report = confirmatory_verdict(forecast, era5land, {"forcing": REFERENCE, "new_city": []}, n=50)

    combined = report["combined_cell"]
    assert set(combined["cities"]) == {"ROMA", "PESCARA", "TORINO"}
    assert combined["cities"]["ROMA"]["ratio"] > 2.0
    assert "verdict" not in combined


def test_the_forcing_axis_is_not_paired_on_the_hot_stratum_whose_pixels_each_side_picks():
    """Hot pixel-hours are selected on each side's own reference, so the two sides need not
    score the same pixel-hours: the forcing axis is not read there (no crash, a reason)."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast, era5land = all_axes()
    forecast[("hot", "ROMA")] = cycle_days(2.0, seed=5)
    era5land[("hot", "ROMA")] = cycle_days(1.0, seed=5, dates=DATES[:-1])  # fewer hot days

    report = confirmatory_verdict(forecast, era5land, {"forcing": REFERENCE, "new_city": []}, n=20)

    assert "reason" in report["secondary"]["hot"]["forcing_axis"]
    assert "cities" not in report["secondary"]["hot"]["forcing_axis"]


def test_a_stratum_scored_under_wrf_italy_but_missing_on_the_era5land_side_is_an_error():
    """The ERA5-Land side reads the same positions and hours: a lead band it lacks means the
    two runs do not pair, which must not read as "no ERA5-Land side"."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast, era5land = all_axes()
    forecast[("daytime|lead_25-48", "ROMA")] = cycle_days(2.0, seed=5)

    with pytest.raises(ValueError, match=re.escape("daytime|lead_25-48")):
        confirmatory_verdict(forecast, era5land, {"forcing": REFERENCE, "new_city": []}, n=20)


def test_a_stratum_with_no_scored_pixel_hour_is_reported_as_such_not_raised():
    """A city with no water in its cores, or no hot pixel-hour on a cool cycle, gets an empty
    `CityDays` from `score_batch`: the report says so instead of failing."""
    from src.era5land.confirmatory import confirmatory_verdict
    from src.era5land.evaluation import CityDays

    forecast, era5land = all_axes()
    water = "daytime|water|lead_00-24"
    forecast |= {(water, c): d for (_, c), d in forecast.items()}
    era5land |= {(water, c): d for (_, c), d in era5land.items()}
    forecast[(water, "TRENTO")] = CityDays(thin=1)  # no water in Trento's cores
    era5land[(water, "TRENTO")] = CityDays(thin=1)
    forecast[(water, "BARI")] = CityDays(thin=1)

    report = confirmatory_verdict(
        forecast, era5land, {"forcing": REFERENCE, "new_city": ["BARI"]}, n=20
    )

    secondary = report["secondary"][water]
    assert "TRENTO" not in secondary["forcing_axis"]["cities"]
    assert "TRENTO" in secondary["forcing_axis"]["empty"]
    assert secondary["criterion_2_new_cities"]["empty"] == ["BARI"]
    assert report["errors"][water]["wrf"]["TRENTO"] is None


def test_the_registered_ratio_aligns_the_sides_on_their_dates():
    """A city may lack a date in a stratum (no scored pixel that day): the joint draw still
    pairs the same dates, the missing one counting nothing on that side."""
    from src.era5land.confirmatory import confirmatory_verdict

    forecast = {c: cycle_days(1.0, seed=i) for i, c in enumerate(TRAINING)}
    forecast["BARI"] = cycle_days(2.0, seed=10, dates=DATES[1:])
    qualifying = {"forcing": TRAINING, "new_city": ["BARI"]}

    axis = confirmatory_verdict(daytime(forecast), None, qualifying, n=50)["new_city_axis"]

    assert axis["registered_ratio"]["cities"]["BARI"]["days"] == len(DATES)


# --- BSS of the reference cities on the cycles (#58) ------------------------------------


def two_pixel_day(days, time, targets, weights):
    """Add one hour of two pixels (targets in °C, coverage weights) to `days`."""
    shape = (1, 2)
    days.add(
        time,
        {
            "error": np.zeros(shape, "float32"),
            "spread": np.ones(shape, "float32"),
            "scale": np.ones(shape, "float32"),
            "target": np.array([targets], "float32"),
            "weight": np.array([weights], "float32"),
            "exceedance": np.full((*shape, 2), 0.5, "float32"),
        },
        np.ones(shape, bool),
    )


def test_a_fixed_climatology_s_brier_terms_take_each_day_s_month_and_hour():
    """ADR 0017: on the cycles the BSS reference is the reanalysis climatology of the same
    month and hour, a fixed probability c per city, month and hour, whose Brier sum over a
    day-hour is sum w (c - event)^2. Worked by hand on two days across a month boundary."""
    from src.era5land.confirmatory import fixed_climatology_terms
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=1, thresholds=(26.0, 32.0))
    two_pixel_day(days, "2026-08-31T12", [30.0, 20.0], [1.0, 3.0])
    two_pixel_day(days, "2026-09-01T12", [30.0, 30.0], [2.0, 2.0])
    frequency = {(8, 12): [0.5, 0.1], (9, 12): [0.25, 0.0]}

    terms = fixed_climatology_terms(days, lambda month, hour: frequency.get((month, hour), [0, 0]))

    assert terms.shape == (2, 24, 2, 3)
    np.testing.assert_array_equal(terms[..., :2], days.brier_terms()[..., :2])
    # August 31, 12 UTC: above 26 only the pixel of weight 1; above 32 none
    np.testing.assert_allclose(terms[0, 12, :, 2], [1 * 0.5**2 + 3 * 0.5**2, 4 * 0.1**2])
    # September 1, 12 UTC: both pixels above 26, none above 32
    np.testing.assert_allclose(terms[1, 12, :, 2], [4 * 0.75**2, 0.0])
    assert terms[:, :12, :, 2].sum() == 0 and terms[:, 13:, :, 2].sum() == 0
