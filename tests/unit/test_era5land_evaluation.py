"""The evaluation sample and its per-day accumulation (ADR 0017, amendment of 2026-10-15)."""

from pathlib import Path

import numpy as np
import pytest

from src.era5land.evaluation import daytime

ROMA = (41.9, 12.5)


def test_daytime_follows_the_sun_half_an_hour_before_the_stamp_as_glide_sol_places_it():
    # Rome, 21 June 2022: sunrise 03:35 UTC, sunset 18:48 UTC (05:35 and 20:48 CEST).
    # At the 04 UTC stamp the sun is up, but GLIDE-SOL lights that hour with the sun of
    # 03:30, still below the horizon; at the 19 UTC stamp the sun has set, but 18:30 is lit.
    times = np.array(
        ["2022-06-21T00", "2022-06-21T04", "2022-06-21T05", "2022-06-21T12", "2022-06-21T19"],
        dtype="datetime64[ns]",
    )
    np.testing.assert_array_equal(daytime(times, *ROMA), [False, False, True, True, True])


HOURS = np.array(["2022-07-01T10", "2022-07-01T11", "2022-08-15T12"], dtype="datetime64[ns]")


def test_every_arm_reads_the_same_positions_whatever_else_it_evaluates():
    """An arm evaluated on fewer hours, or in another order, must see the same patches at
    the hours it shares with the others, or the arms would be compared on different
    pixels."""
    from src.era5land.evaluation import evaluation_origins

    full = evaluation_origins("ROMA", HOURS, shape=(1000, 800), k=4, patch=256, seed=0)
    part = evaluation_origins("ROMA", HOURS[::-1][:2], shape=(1000, 800), k=4, patch=256, seed=0)
    assert full.shape == (3, 4, 2)
    np.testing.assert_array_equal(part, full[::-1][:2])


def test_the_positions_cover_the_grid_and_change_with_the_hour_and_the_city():
    from src.era5land.evaluation import evaluation_origins

    hours = np.datetime64("2022-05-01T00", "ns") + np.arange(2000) * np.timedelta64(1, "h")
    o = evaluation_origins("ROMA", hours, shape=(1000, 800), k=4, patch=256, seed=0)
    assert o[..., 0].min() == 0 and o[..., 0].max() == 1000 - 256
    assert o[..., 1].min() == 0 and o[..., 1].max() == 800 - 256
    assert not np.array_equal(o[0], o[1])
    other = evaluation_origins("TORINO", hours[:1], shape=(1000, 800), k=4, patch=256, seed=0)
    assert not np.array_equal(other[0], o[0])


def core_fields(error=1.0, spread=1.0, scale=1.0, target=20.0, core=8, k=0):
    fields = {
        name: np.full((core, core), value, dtype="float32")
        for name, value in dict(error=error, spread=spread, scale=scale, target=target).items()
    }
    fields["exceedance"] = np.zeros((core, core, k), dtype="float32")
    fields["weight"] = np.ones((core, core), dtype="float32")
    return fields


def test_the_day_totals_weigh_each_day_by_its_scored_pixel_hours():
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=1)
    scored = np.ones((8, 8), bool)
    days.add("2022-07-01T12", core_fields(spread=1.0), scored)
    days.add("2022-07-01T12", core_fields(spread=3.0), scored)
    half = scored.copy()
    half[4:] = False  # roofs: only 32 pixels scored
    days.add("2022-07-02T12", core_fields(spread=5.0), half)
    np.testing.assert_array_equal(days.totals("spread"), [[256.0, 128.0], [160.0, 32.0]])
    np.testing.assert_array_equal(days.totals("error"), [[128.0, 128.0], [32.0, 32.0]])


def test_criterion_2_keeps_one_pixel_every_thin_rows_and_columns_of_each_core():
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=4)
    error = np.arange(64, dtype="float32").reshape(8, 8)
    fields = core_fields() | {"error": error}
    scored = np.ones((8, 8), bool)
    scored[0, 4] = False
    days.add("2022-07-01T12", fields, scored)
    ((kept_error, kept_spread, kept_scale, kept_weight),) = days.discard_days()
    np.testing.assert_array_equal(kept_error, [0.0, 32.0, 36.0])  # (0,0), (4,0), (4,4)
    assert kept_spread.shape == kept_scale.shape == (3,)
    np.testing.assert_array_equal(kept_weight, 1.0)  # unit weights travel with the pixels


def test_a_threshold_counts_the_days_with_at_least_one_scored_pixel_hour_above_it():
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=1, thresholds=(26.0, 38.0))
    scored = np.ones((8, 8), bool)
    hot = core_fields(target=20.0, k=2)
    hot["target"][0, 0] = 30.0
    days.add("2022-07-01T12", hot, scored)
    days.add("2022-07-01T12", hot, scored)  # the same day twice is one day
    days.add("2022-07-02T12", core_fields(target=20.0, k=2), scored)
    roof = core_fields(target=45.0, k=2)
    days.add("2022-07-03T12", roof, np.zeros((8, 8), bool))  # unscored pixels are no event
    assert days.event_days() == {26.0: 1, 38.0: 0}


def test_the_distance_from_training_is_measured_in_units_of_the_training_spread():
    """Training inputs vary 10 times more along the second axis: a step of 10 there is as
    far from the training data as a step of 1 along the first."""
    from src.era5land.evaluation import TrainingDistance

    rng = np.random.default_rng(0)
    train = rng.normal([5.0, -3.0], [1.0, 10.0], size=(50_000, 2))
    d = TrainingDistance().fit(train)
    far = d(np.array([[5.0, -3.0], [6.0, -3.0], [5.0, 7.0], [7.0, -3.0]]))
    np.testing.assert_allclose(far, [0.0, 1.0, 1.0, 2.0], atol=0.03)


def test_blending_patches_cut_from_one_field_gives_that_field_back_edges_included():
    """Patches that agree where they overlap must blend into exactly the field they came
    from: any offset, missed edge strip or weight that does not sum to one shows up."""
    from src.era5land.evaluation import blend, domain_origins

    shape, patch = (300, 520), 256
    rng = np.random.default_rng(0)
    field = rng.normal(size=(2, *shape)).astype("float32")  # e.g. one member's mu and sigma
    origins = domain_origins(shape, patch=patch, stride=128)
    patches = np.stack([field[:, r : r + patch, c : c + patch] for r, c in origins])
    np.testing.assert_allclose(blend(patches, origins, shape), field, rtol=1e-5, atol=1e-6)


def test_overlapping_patches_are_weighted_towards_their_centres():
    from src.era5land.evaluation import blend

    patches = np.stack([np.zeros((1, 256, 256)), np.ones((1, 256, 256))]).astype("float32")
    out = blend(patches, np.array([[0, 0], [0, 128]]), (256, 384))[0]
    # the overlap runs from the second half of patch 0 to the first half of patch 1
    assert out[128, 129] < 0.05 and out[128, 254] > 0.95
    np.testing.assert_allclose(out[:, 192], 0.5, atol=0.01)


def batch_of(times, sun, target, patch=256):
    from src.era5land.forcing import conditioning_names

    names = conditioning_names()
    cond = np.zeros((len(times), len(names)), dtype="float32")
    cond[:, names.index("sun_elevation_+0h")] = sun
    valid = np.ones((len(times), 1, patch, patch), bool)
    valid[:, :, :, :100] = False  # roofs over the left part, half of the core included
    return {
        "city": ["ROMA"] * len(times),
        "time": list(times),
        "conditioning": cond,
        "target": np.where(valid, np.float32(target), np.nan),
        "valid": valid,
        "weight": np.ones((len(times), 1, patch, patch), "float32"),
    }


def test_a_batch_is_scored_on_the_patch_cores_by_stratum_and_day():
    """Two members 2 °C apart, the reference on the upper one: the mixture median sits
    midway (error 1 °C) and the spread is √2. By day the hour counts in the primary
    stratum; at night only in the 24-hour one and, being hot, in the hot one."""
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00", "2022-07-01T23:00:00"], sun=[60.0, -20.0], target=31.0)
    mu = np.stack([np.full((2, 1, 256, 256), 29.0), np.full((2, 1, 256, 256), 31.0)])
    sigma = np.full_like(mu, 1.0)
    days = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    scored = 128 * (128 - 36)  # core columns 64..191, roofs up to column 99
    day = days[("daytime", "ROMA")]
    np.testing.assert_allclose(day.totals("spread"), [[scored * np.sqrt(2.0), scored]])
    np.testing.assert_allclose(day.totals("error"), [[scored * 1.0, scored]], rtol=1e-6)
    np.testing.assert_allclose(day.totals("scale"), [[scored * 1.0, scored]])
    assert days[("all", "ROMA")].totals("spread")[0, 1] == 2 * scored
    assert days[("hot", "ROMA")].totals("spread")[0, 1] == 2 * scored  # 31 °C > 26 °C
    assert day.event_days() == {9.0: 1, 26.0: 1, 32.0: 0, 38.0: 0, 46.0: 0}


def test_a_stratum_with_no_scored_day_has_empty_totals_of_the_usual_shape():
    from src.era5land.evaluation import CityDays

    days = CityDays()
    days.add("2022-07-01T12", core_fields(), np.zeros((8, 8), bool))
    assert days.totals("spread").shape == (0, 2) and days.discard_days() == []


def city_days(spread, n_days=12, seed=0, informative=True):
    """Days whose errors the spread orders (informative) or does not."""
    from src.era5land.evaluation import CityDays

    rng = np.random.default_rng(seed)
    days = CityDays(thin=1)
    for d in range(n_days):
        error = rng.exponential(1.0, (8, 8)).astype("float32")
        key = error if informative else rng.uniform(size=(8, 8)).astype("float32")
        fields = {
            "error": error,
            "spread": (spread * (1 + key)).astype("float32"),
            "scale": rng.uniform(size=(8, 8)).astype("float32"),
            "target": np.full((8, 8), 30.0, "float32"),
            "weight": np.ones((8, 8), "float32"),
            "exceedance": np.zeros((8, 8, 0), "float32"),
        }
        days.add(f"2022-07-{d + 1:02d}T12", fields, np.ones((8, 8), bool))
    return days


def test_the_place_axis_report_gives_each_held_out_city_its_ratio_area_and_verdicts():
    from src.era5land.evaluation import place_axis

    train = {c: city_days(1.0, seed=i) for i, c in enumerate(["NAPOLI", "TRENTO"])}
    held = {
        "ROMA": city_days(3.0, seed=5),
        "TORINO": city_days(3.0, seed=6, informative=False),
    }
    report = place_axis(train, held, n=200, seed=0)
    assert report["criterion_1"]["verdict"] == "pass"
    assert report["criterion_1"]["cities"]["ROMA"]["ratio"] > 2.0
    assert report["criterion_2"]["cities"]["ROMA"]["gap"] > 0
    assert report["criterion_2"]["verdict"] == "mixed"  # Torino's spread finds nothing


def test_an_arm_without_spread_cannot_be_judged_on_the_criteria():
    """The single-member arm and the ridge have no epistemic spread (NaN): a verdict
    computed on NaN would read as a failure of the spread rather than its absence."""
    from src.era5land.evaluation import place_axis

    with pytest.raises(ValueError, match="spread"):
        place_axis({"NAPOLI": city_days(np.nan)}, {"ROMA": city_days(np.nan)}, n=10)


def test_blending_members_gives_the_mixture_of_the_blended_member_parameters():
    """Where two members' patches agree, the blended domain carries their mixture: the
    median midway between members 2 °C apart, the spread their sample SD."""
    from src.era5land.evaluation import blend_members, domain_origins

    shape = (256, 384)
    origins = domain_origins(shape)
    n = len(origins)
    mu = np.stack([np.full((n, 1, 256, 256), v, "float32") for v in (29.0, 31.0)])
    fields = blend_members(mu, np.ones_like(mu), np.array([5.0, 5.0]), origins, shape, [30.0])
    np.testing.assert_allclose(fields["median"], 30.0, atol=1e-5)
    np.testing.assert_allclose(fields["epistemic_spread"], np.sqrt(2.0), rtol=1e-6)
    np.testing.assert_allclose(fields["exceedance"][..., 0], 0.5, atol=1e-6)
    assert fields["median"].shape == shape


def test_coverage_weights_make_the_cores_an_unbiased_sample_of_the_domain_without_its_rim():
    """ADR 0017 Q34: with uniform patch positions a pixel near an edge falls in a core less
    often; weighting each scored pixel by 1/coverage makes the average over every possible
    position equal the plain mean of the domain without its 64-px rim."""
    from src.era5land.evaluation import coverage_weights

    shape, patch, core = (300, 280), 256, 128
    field = np.random.default_rng(0).normal(size=shape) + np.linspace(0, 5, shape[1])
    w = coverage_weights(shape, patch=patch, core=core)
    lo = (patch - core) // 2
    num = den = 0.0
    for r in range(shape[0] - patch + 1):
        for c in range(shape[1] - patch + 1):
            cw = w[r + lo : r + lo + core, c + lo : c + lo + core]
            num += (cw * field[r + lo : r + lo + core, c + lo : c + lo + core]).sum()
            den += cw.sum()
    rim = field[lo : shape[0] - lo, lo : shape[1] - lo]
    assert num / den == pytest.approx(rim.mean(), rel=1e-12)
    assert w[0, 0] == 0  # in the rim: never scored


def test_a_day_sums_its_pixel_hours_by_their_coverage_weight():
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=4)
    fields = core_fields(spread=2.0, error=1.0)
    fields["weight"] = np.ones((8, 8), "float32")
    fields["weight"][0, 0] = 5.0  # an edge pixel, rarely in a core, counts five times
    days.add("2022-07-01T12", fields, np.ones((8, 8), bool))
    np.testing.assert_allclose(days.totals("spread"), [[2.0 * 68, 68.0]])
    ((error, spread, scale, weight),) = days.discard_days()
    np.testing.assert_array_equal(weight, [5.0, 1.0, 1.0, 1.0])


def test_a_batch_weighs_its_pixel_hours_by_the_coverage_weight_it_carries():
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    batch["weight"] = np.ones((1, 1, 256, 256), "float32")
    batch["weight"][:, :, :128] = 3.0  # the upper half of the core weighs three times
    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]))
    half = 64 * (128 - 36)  # scored pixels in each half of the core
    np.testing.assert_allclose(
        days[("daytime", "ROMA")].totals("scale"), [[4.0 * half, 4.0 * half]]
    )


def test_a_batch_without_coverage_weights_is_refused_not_scored_unweighted():
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    del batch["weight"]
    mu = np.full((2, 1, 1, 256, 256), 30.0)
    with pytest.raises(KeyError, match="weight"):
        score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]))


def test_a_batch_accumulates_brier_terms_by_day_and_hour_of_the_day():
    """Members at 29 and 31 °C: the mixture gives P(UTCI > 30) = 0.5 everywhere; the
    reference is 31 °C, an event, so each pixel adds (0.5 − 1)² = 0.25 at 12 UTC."""
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]), thresholds=(30.0,))
    day = days[("daytime", "ROMA")]
    n = 128 * (128 - 36)
    terms = day.brier_terms()  # [days, 24 hours, K thresholds, (Σw, Σw·o, Σw·(p − o)²)]
    assert terms.shape == (1, 24, 1, 3)
    np.testing.assert_allclose(terms[0, 12, 0], [n, n, 0.25 * n], rtol=1e-6)
    assert terms[0, :12].sum() == terms[0, 13:].sum() == 0
    np.testing.assert_allclose(day.hourly_error()[0, 12], [n, n], rtol=1e-6)  # |30 − 31| = 1


def test_a_day_folds_its_probabilities_into_reliability_bins():
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=1, thresholds=(30.0,))
    fields = core_fields(target=35.0, k=1)  # every pixel is an event at 30 °C
    fields["exceedance"][:4, :, 0] = 0.15  # 32 pixels in bin [0.1, 0.2)
    fields["exceedance"][4:, :, 0] = 1.0  # 32 pixels in the last bin, 1.0 included
    fields["target"][4:6] = 20.0  # 16 of those are not events
    days.add("2022-07-01T12", fields, np.ones((8, 8), bool))
    bins = days.reliability_bins()  # [days, K, 10 bins, (Σw, Σw·p, Σw·o)]
    assert bins.shape == (1, 1, 10, 3)
    np.testing.assert_allclose(bins[0, 0, 1], [32.0, 32 * 0.15, 32.0], rtol=1e-6)
    np.testing.assert_allclose(bins[0, 0, 9], [32.0, 32.0, 16.0])
    assert bins[0, 0, [0, *range(2, 9)]].sum() == 0


def test_the_validation_run_keeps_the_thinned_probabilities_for_the_recalibration_trigger():
    from src.era5land.evaluation import CityDays

    days = CityDays(thin=4, thresholds=(30.0, 40.0), keep_probabilities=True)
    fields = core_fields(target=35.0, k=2)
    fields["exceedance"][..., 0], fields["exceedance"][..., 1] = 0.9, 0.2
    days.add("2022-07-01T12", fields, np.ones((8, 8), bool))
    ((p, o, w),) = days.probability_days()
    assert p.shape == o.shape == (4, 2) and w.shape == (4,)
    np.testing.assert_allclose(p[0], [0.9, 0.2], rtol=1e-6)
    np.testing.assert_array_equal(o[0], [True, False])  # 35 °C: above 30, below 40
    assert CityDays(thresholds=(30.0,)).probability_days() == []  # off by default


def test_the_example_hour_is_the_median_error_among_hot_held_out_hours():
    """ADR 0017's rule: among held-out city-hours with reference UTCI above 38 °C on at
    least 1 % of the valid pixels, the one with the median city-wide MAE."""
    from src.era5land.evaluation import CityDays, select_example

    def hour(days, time, error, hot_fraction):
        fields = core_fields(error=error, target=30.0, k=1)
        fields["target"].flat[: int(round(hot_fraction * 64))] = 40.0
        days.add(time, fields, np.ones((8, 8), bool))

    roma, torino = CityDays(thresholds=(38.0,)), CityDays(thresholds=(38.0,))
    hour(roma, "2022-07-01T12", error=1.0, hot_fraction=0.5)
    hour(roma, "2022-07-02T13", error=9.0, hot_fraction=0.0)  # not hot: excluded
    hour(torino, "2022-07-01T14", error=3.0, hot_fraction=0.1)
    hour(torino, "2022-07-03T11", error=2.0, hot_fraction=0.02)
    pick = select_example({"ROMA": roma, "TORINO": torino})
    assert pick == {"city": "TORINO", "day": "2022-07-03", "hour": 11, "mae": 2.0, "candidates": 3}


def test_the_spread_is_reported_per_decile_of_the_distance_from_training():
    """Distances spread uniformly over 1-100 and a spread of twice the distance: the
    pooled deciles split at 1 + 9.9k, so decile k holds a mean spread of
    2·(1 + 9.9(k − 1/2)), up to the width of the fine bins."""
    from src.era5land.evaluation import CityDays, spread_by_distance

    cities = {}
    for city in ("ROMA", "TORINO"):
        days = CityDays()
        for d in range(20):
            fields = core_fields()
            # a regular grid over 1-100, shifted each day: uniform without sampling noise
            distance = (1.0 + 99.0 * (np.arange(64) + d / 20) / 64).reshape(8, 8)
            fields["spread"] = 2.0 * distance
            fields["distance_static"] = distance
            days.add(f"2022-07-{d + 1:02d}T12", fields, np.ones((8, 8), bool))
        cities[city] = days
    report = spread_by_distance(cities, "static")
    assert len(report["edges"]) == 11
    k = np.arange(1, 11)
    np.testing.assert_allclose(report["edges"][1:-1], 1 + 9.9 * k[:-1], rtol=0.03)
    for city in cities:
        np.testing.assert_allclose(report["cities"][city], 2 * (1 + 9.9 * (k - 0.5)), rtol=0.03)


def test_a_place_unlike_the_training_cities_is_further_from_them_on_both_distances():
    from src.era5land.evaluation import DistanceModel
    from src.era5land.forcing import conditioning_names
    from src.era5land.frame import fit_frame
    from src.era5land.statics import channel_names
    from tests.unit.test_era5land_frame import city, stack

    names = channel_names()
    train = [city(s, 0.0, n_hours=400, shape=(40, 40)) for s in (0, 1)]
    frame = fit_frame(train, names, conditioning_names(), spatial_stride=1)
    svf = np.full((1, 40, 40), 0.6, "float32")
    model = DistanceModel.fit(
        frame,
        np.concatenate([c["conditioning"] for c in train]),
        [(c["static"], svf) for c in train],
    )
    near = model(stack(40, 40, seed=7), svf, train[0]["conditioning"][0])
    unlike = stack(40, 40, seed=7)
    unlike[names.index("building_dsm")] += 100.0  # 100-m towers where the training has 12-m houses
    far = model(unlike, svf, train[0]["conditioning"][0] + 5.0)
    assert np.median(far["distance_static"]) > 2 * np.median(near["distance_static"])
    assert far["distance_conditioning"] > 2 * near["distance_conditioning"]
    assert near["distance_static"].shape == (40, 40)


def test_a_batch_scored_with_a_distance_model_bins_its_spread_by_distance():
    from src.era5land.evaluation import DISTANCE_EDGES, score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    from src.era5land.statics import channel_names

    n_static = len(channel_names())
    batch["static"] = np.zeros((1, n_static, 256, 256), "float32")
    batch["svf"] = np.zeros((1, 1, 256, 256), "float32")

    def distance(static, svf, conditioning):  # receives the core of one sample
        assert static.shape == (n_static, 128, 128) and svf.shape == (1, 128, 128)
        return {"distance_conditioning": 7.0, "distance_static": np.full((128, 128), 3.0)}

    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]), distance=distance)
    hist = days[("daytime", "ROMA")].distance_histogram("conditioning")
    (filled,) = np.flatnonzero(hist[:, 1])
    assert DISTANCE_EDGES[filled] <= 7.0 < DISTANCE_EDGES[filled + 1]
    np.testing.assert_allclose(hist[filled], [np.sqrt(2.0) * 128 * 92, 128 * 92], rtol=1e-6)


def test_decile_edges_stay_ordered_whatever_the_rounding_of_the_cumulative_weight():
    """The cumulative share of weight can end a hair below 1; the last edge must still be
    the top of the last filled bin, not the bottom of the range."""
    from src.era5land.evaluation import DISTANCE_CENTRES, DISTANCE_EDGES, spread_by_distance

    rng = np.random.default_rng(1)
    for _ in range(200):
        filled = rng.choice(len(DISTANCE_CENTRES), 30, replace=False)
        weights = rng.uniform(0.1, 3.0, 30) * 1e5
        days = histogram_days({DISTANCE_CENTRES[b]: (1.0, w) for b, w in zip(filled, weights)})
        edges = spread_by_distance({"ROMA": days}, "static")["edges"]
        assert np.all(np.diff(edges) >= 0)
        assert edges[-1] == DISTANCE_EDGES[filled.max() + 1]
        assert edges[0] == DISTANCE_EDGES[filled.min()]


def test_event_dates_let_cities_be_pooled_by_distinct_date():
    """The minimum is ten distinct days: the same date with events in two cities is one
    day for a population pooling them."""
    from src.era5land.evaluation import CityDays, pooled_event_days

    roma, torino = CityDays(thresholds=(30.0,)), CityDays(thresholds=(30.0,))
    for days, dates in ((roma, ("01", "02")), (torino, ("02", "03"))):
        for d in dates:
            days.add(f"2022-07-{d}T12", core_fields(target=35.0, k=1), np.ones((8, 8), bool))
    assert roma.event_dates() == {30.0: {"2022-07-01", "2022-07-02"}}
    assert pooled_event_days([roma, torino]) == {30.0: 3}


def test_a_day_scores_the_per_pixel_climatology_beside_the_forecast():
    """The secondary BSS reference: where the pixel climatology says 0.25 and an event
    happens, it adds (0.25 − 1)²; the forecast's own terms are kept unchanged, so the two
    pair up in `protocol.paired_brier_skill`."""
    from src.era5land.evaluation import CityDays
    from src.era5land.protocol import paired_brier_skill

    days = CityDays(thresholds=(30.0,))
    fields = core_fields(target=35.0, k=1)  # an event everywhere
    fields["exceedance"][...] = 0.5
    fields["climatology"] = np.full((8, 8, 1), 0.25)
    days.add("2022-07-01T12", fields, np.ones((8, 8), bool))
    clim = days.pixel_climatology_terms()
    np.testing.assert_allclose(clim[0, 12, 0], [64.0, 64.0, 64 * 0.75**2])
    skill = paired_brier_skill(days.brier_terms(), clim, [30.0], n=5)[30.0][0]
    assert skill == pytest.approx(1 - 0.25 / 0.5625)


def test_a_batch_reads_the_pixel_climatology_of_its_scored_core():
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    batch["origin"] = [np.array([1000]), np.array([2000])]  # as the DataLoader collates it
    asked = []

    def climatology(city, time, window):
        asked.append((city, str(time), window))
        return np.full((window[2], window[3], 1), 0.25)

    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(
        batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]), thresholds=(30.0,),
        climatology=climatology,
    )  # fmt: skip
    assert asked == [("ROMA", "2022-07-01T12:00:00", (1064, 2064, 128, 128))]
    terms = days[("daytime", "ROMA")].pixel_climatology_terms()
    np.testing.assert_allclose(terms[0, 12, 0, 2], 128 * 92 * 0.75**2)


def test_a_city_the_climatology_does_not_cover_is_scored_without_it():
    """On the forecast cycles the new cities have no reanalysis climatology (ADR 0017,
    amendment of 2026-10-27; #58) but share the run with the reference cities: a
    climatology that answers None leaves that city's climatology terms empty and scores
    everything else."""
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2026-08-07T12:00:00"] * 2, sun=[60.0, 60.0], target=31.0)
    batch["city"] = ["ROMA", "BARI"]
    batch["origin"] = [np.array([0, 0]), np.array([0, 0])]

    def climatology(city, time, window):
        return np.full((window[2], window[3], 1), 0.25) if city == "ROMA" else None

    mu = np.stack([np.full((2, 1, 256, 256), 29.0), np.full((2, 1, 256, 256), 31.0)])
    days = score_batch(
        batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]), thresholds=(30.0,),
        climatology=climatology,
    )  # fmt: skip
    roma, bari = days[("daytime", "ROMA")], days[("daytime", "BARI")]
    assert roma.pixel_climatology_terms()[0, 12, 0, 2] > 0
    assert bari.pixel_climatology_terms()[0, 12, 0, 2] == 0
    np.testing.assert_array_equal(bari.brier_terms(), roma.brier_terms())  # scored alike


def test_a_scored_pixel_without_climatology_is_an_error_not_a_nan_in_the_sums():
    from src.era5land.evaluation import CityDays

    days = CityDays(thresholds=(30.0,))
    fields = core_fields(target=35.0, k=1)
    fields["climatology"] = np.full((8, 8, 1), 0.25)
    fields["climatology"][3, 3] = np.nan  # never valid in the climatology's period
    with pytest.raises(ValueError, match="climatology"):
        days.add("2022-07-01T12", fields, np.ones((8, 8), bool))


def test_scoring_a_batch_on_several_threads_gives_the_serial_accumulations_bit_for_bit():
    """The mixture fields are computed in parallel, the accumulation stays in batch
    order: the pickled `{(stratum, city): CityDays}` (what `evaluate_emulator.py`
    writes as `days.pkl`) is the same bytes as the serial one."""
    import pickle

    from src.era5land.evaluation import score_batch

    times = [f"2022-07-0{d}T{h:02d}:00:00" for d in (1, 2) for h in (6, 12, 23)]
    batch = batch_of(times, sun=[10.0, 60.0, -20.0] * 2, target=31.0)
    batch["city"] = ["ROMA", "TORINO"] * 3
    rng = np.random.default_rng(1)
    batch["target"] = np.where(batch["valid"], rng.normal(30, 5, batch["valid"].shape), np.nan)
    mu = rng.normal(30, 3, (4, len(times), 1, 256, 256))
    sigma = rng.uniform(0.3, 2.0, mu.shape)
    nu = np.array([3.0, 5.0, 8.0, 1e6])
    kwargs = dict(keep_probabilities=True)
    serial = score_batch(batch, mu, sigma, nu, **kwargs)
    threaded = score_batch(batch, mu, sigma, nu, threads=4, **kwargs)
    assert pickle.dumps(threaded) == pickle.dumps(serial)


def _random_members(m, n_times, rng):
    times = [f"2022-07-0{1 + i // 2}T{(12, 23)[i % 2]:02d}:00:00" for i in range(n_times)]
    sun = [(60.0, -20.0)[i % 2] for i in range(n_times)]
    batch = batch_of(times, sun=sun, target=27.0)
    batch["target"] = np.where(
        batch["valid"], rng.normal(27.0, 2.0, batch["valid"].shape).astype("float32"), np.nan
    )
    batch["weight"] = rng.uniform(1.0, 3.0, batch["valid"].shape).astype("float32")
    mu = rng.normal(27.0, 1.0, (m, n_times, 1, 256, 256)).astype("float32")
    sigma = rng.uniform(0.2, 1.0, mu.shape).astype("float32")
    nu = np.array([5.0, 8.0, 15.0, 30.0][:m])
    return batch, mu, sigma, nu


def test_members_saved_on_the_thinned_pixels_rescore_exactly_as_the_batch_does():
    """Criterion 2 by member subset (ADR 0008's M = 4 check, issue #41): scoring any subset
    from the saved thinned pixels gives exactly the pixel-hours `score_batch` keeps for
    criterion 2 when run with those members alone, in every stratum."""
    from src.era5land.evaluation import score_batch, score_members, thinned_members

    batch, mu, sigma, nu = _random_members(4, 4, np.random.default_rng(0))
    saved = thinned_members(batch, mu, sigma, nu)
    for members in ([0, 1, 2, 3], [1, 3]):
        direct = score_batch(batch, mu[members], sigma[members], nu[members])
        rescored = score_members(saved, members)
        assert set(rescored) == set(direct)
        for key in direct:
            for a, b in zip(direct[key].discard_days(), rescored[key].discard_days()):
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)


def test_days_scored_in_two_parts_and_merged_equal_the_days_scored_at_once():
    """Workers score parts of a run, a day possibly split between two of them: merging
    their `CityDays` (here the first day split after its first hour) must give what scoring the whole run in one go gives."""
    from src.era5land.evaluation import score_members, thinned_members

    batch, mu, sigma, nu = _random_members(3, 4, np.random.default_rng(1))
    saved = thinned_members(batch, mu, sigma, nu)
    whole = score_members(saved, [0, 1, 2])
    half = {k: (v[:, :1] if k in ("mu", "sigma") else v) for k, v in saved.items()}
    first = {k: (v[:1] if k not in ("mu", "sigma", "nu") else v) for k, v in half.items()}
    rest = {k: (v[:, 1:] if k in ("mu", "sigma") else v) for k, v in saved.items()}
    second = {k: (v[1:] if k not in ("mu", "sigma", "nu") else v) for k, v in rest.items()}
    merged = score_members(first, [0, 1, 2])
    for key, days in score_members(second, [0, 1, 2]).items():
        merged[key].merge(days) if key in merged else merged.setdefault(key, days)
    assert set(merged) == set(whole)
    for key in whole:
        np.testing.assert_array_equal(merged[key].totals("spread"), whole[key].totals("spread"))
        for a, b in zip(whole[key].discard_days(), merged[key].discard_days()):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)


def histogram_days(spread_and_weight: dict, kind="static"):
    """A `CityDays` whose `kind` distance histogram holds, at each distance, the given
    (mean spread, weight): the input `spread_composition` reads."""
    from src.era5land.evaluation import CityDays

    days = CityDays()
    if spread_and_weight:
        add_pixels(days, "2022-07-01T12", spread_and_weight, kind)
    return days


def test_a_city_drawn_nearer_the_training_data_owes_its_low_spread_to_composition():
    """Spread 1 at distance 2 and 3 at distance 20 in every city: the training cities
    split their weight half and half (mean 2), the held-out city puts 90 % near (mean
    0.9 + 0.3 = 1.2). Its ratio 0.6 is all composition; at equal distance it is 1."""
    from src.era5land.evaluation import spread_composition

    train = {c: histogram_days({2.0: (1.0, 50.0), 20.0: (3.0, 50.0)}) for c in ("NAPOLI", "TRENTO")}
    held = {"PESCARA": histogram_days({2.0: (1.0, 90.0), 20.0: (3.0, 10.0)})}
    city = spread_composition(train, held, "static")["cities"]["PESCARA"]
    assert city["ratio"] == pytest.approx(0.6)
    assert city["composition"] == pytest.approx(0.6)
    assert city["within"] == pytest.approx(1.0)


def test_a_city_with_more_spread_at_every_distance_shows_it_at_equal_distance():
    """Same half-and-half composition, spread 1.2 times the training curve, half of it
    beyond the training range (distance 60, read with the training's farthest group,
    spread 3): composition 1, within 1.2."""
    from src.era5land.evaluation import spread_composition

    train = {c: histogram_days({2.0: (1.0, 50.0), 20.0: (3.0, 50.0)}) for c in ("NAPOLI", "TRENTO")}
    held = {"TORINO": histogram_days({2.0: (1.2, 30.0), 60.0: (3.6, 30.0)})}
    city = spread_composition(train, held, "static")["cities"]["TORINO"]
    assert city["ratio"] == pytest.approx(1.2)
    assert city["composition"] == pytest.approx(1.0)
    assert city["within"] == pytest.approx(1.2)


def test_each_city_reports_where_its_distances_lie_against_the_training_cities():
    """Weight uniform over the fine bins between distances 1 and 100 for the training
    cities: their median is 10 and their 90th percentile 10^1.8 ≈ 63. A held-out city
    with a quarter of its weight at 80 has a quarter beyond it; its median sits at 4."""
    from src.era5land.evaluation import DISTANCE_CENTRES as centres
    from src.era5land.evaluation import spread_composition

    uniform = {d: (1.0, 1.0) for d in centres[(centres > 1) & (centres < 100)]}
    train = {c: histogram_days(uniform) for c in ("NAPOLI", "TRENTO")}
    held = {"PESCARA": histogram_days({2.0: (1.0, 25.0), 4.0: (1.0, 50.0), 80.0: (1.0, 25.0)})}
    report = spread_composition(train, held, "static")
    assert report["train_quantiles"]["p50"] == pytest.approx(10.0, rel=0.03)
    assert report["train_quantiles"]["p90"] == pytest.approx(10**1.8, rel=0.03)
    city = report["cities"]["PESCARA"]
    assert city["p50"] == pytest.approx(4.0, rel=0.03)
    assert city["beyond_train_p90"] == pytest.approx(0.25)


def test_composition_is_refused_without_training_distances_and_skips_cities_without_any():
    """No training weight on a distance: nothing to compare with, so it raises rather
    than failing on an index. A city with no weight on it is left out, not reported with
    bogus quantiles."""
    from src.era5land.evaluation import spread_composition

    held = {"PESCARA": histogram_days({2.0: (1.0, 10.0)}), "ROMA": histogram_days({})}
    with pytest.raises(ValueError, match="training"):
        spread_composition({"NAPOLI": histogram_days({})}, held, "static")
    train = {"NAPOLI": histogram_days({2.0: (1.0, 10.0)})}
    assert set(spread_composition(train, held, "static")["cities"]) == {"NAPOLI", "PESCARA"}


def add_pixels(days, time, pixels: dict, kind="static"):
    """Score into `days`, at `time`, one pixel per `distance: (spread, weight)` entry, with
    that `kind` distance from the training data (`CityDays.add`'s fields, no thresholds)."""
    n = len(pixels)
    distance = np.array([list(pixels)], dtype="float64")
    spread, weight = (np.array([[v[i] for v in pixels.values()]], "float64") for i in (0, 1))
    zeros = np.zeros((1, n))
    fields = {
        "error": zeros,
        "spread": spread,
        "scale": zeros,
        "target": zeros,
        "weight": weight,
        "exceedance": np.zeros((1, n, 0)),
        f"distance_{kind}": distance,
    }
    days.add(time, fields, np.ones((1, n), bool))
    return days


def test_the_distance_histogram_is_kept_day_by_day_for_the_bootstrap():
    """Criterion 1's primary statistic resamples days (ADR 0017, revision of 2026-11-11), so
    each day keeps its own histogram, in the order of `dates()`; summed they are the
    histogram over all days."""
    from src.era5land.evaluation import DISTANCE_EDGES, CityDays

    days = CityDays()
    add_pixels(days, "2022-07-02T12", {2.0: (1.0, 3.0)})
    add_pixels(days, "2022-07-01T12", {20.0: (4.0, 2.0)})
    add_pixels(days, "2022-07-01T13", {20.0: (2.0, 2.0)})
    per_day = days.distance_days("static")
    assert days.dates() == ["2022-07-01", "2022-07-02"]
    assert per_day.shape == (2, len(DISTANCE_EDGES) - 1, 2)
    far, near = (np.searchsorted(DISTANCE_EDGES, d) - 1 for d in (20.0, 2.0))
    np.testing.assert_array_equal(per_day[0, far], [12.0, 4.0])
    np.testing.assert_array_equal(per_day[1, near], [3.0, 3.0])
    assert per_day[0].sum() == 16.0 and per_day[1].sum() == 6.0
    np.testing.assert_array_equal(per_day.sum(axis=0), days.distance_histogram("static"))
    assert not days.distance_days("conditioning").any()


def test_a_day_split_between_two_workers_merges_into_one_histogram():
    from src.era5land.evaluation import CityDays

    whole, first, second = CityDays(), CityDays(), CityDays()
    for days, time, pixels in (
        (first, "2022-07-01T12", {2.0: (1.0, 3.0)}),
        (second, "2022-07-01T13", {20.0: (2.0, 1.0)}),
        (second, "2022-07-02T13", {5.0: (2.0, 1.0)}),
    ):
        add_pixels(days, time, pixels)
        add_pixels(whole, time, pixels)
    first.merge(second)
    np.testing.assert_array_equal(first.distance_days("static"), whole.distance_days("static"))


FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_days_scored_before_day_wise_histograms_still_load_but_have_no_interval():
    """`days.pkl` of ens_fc_v2 and the comparators were scored with the histogram summed
    over all days (fixture: two days pickled by the code of 5a5bc4b). They keep every
    reading they had; the spread at equal distance needs them scored again. The fixture
    pickles `CityDays` by its module path: renaming the module breaks it, as it would
    break the runs' own `days.pkl`."""
    import pickle

    from src.era5land.evaluation import DISTANCE_EDGES, CityDays

    old = pickle.loads((FIXTURES / "days_before_issue51.pkl").read_bytes())[("daytime", "ROMA")]
    hist = old.distance_histogram("static")
    near, far = (np.searchsorted(DISTANCE_EDGES, d) - 1 for d in (2.0, 20.0))
    np.testing.assert_array_equal(hist[[near, far]], [[3.0, 3.0], [8.0, 2.0]])
    assert hist.sum() == 16.0
    assert old.totals("spread").shape == (2, 2)
    with pytest.raises(ValueError, match="evaluate_emulator.py"):
        old.distance_days("static")
    with pytest.raises(ValueError, match="evaluate_emulator.py"):
        old.merge(add_pixels(CityDays(), "2022-07-03T12", {2.0: (1.0, 1.0)}))


def test_the_primary_statistic_is_the_composition_report_s_spread_at_equal_distance():
    """`protocol.spread_at_equal_distance` on `CityDays.distance_days` gives the estimate
    the descriptive report (`spread_composition`, issue #42) calls within, now with days
    to resample."""
    from src.era5land.evaluation import CityDays, spread_composition
    from src.era5land.protocol import spread_at_equal_distance

    rng = np.random.default_rng(4)

    def city(scale):
        days = CityDays()
        for day in range(1, 9):
            near, far = rng.uniform(10, 90, 2)
            add_pixels(
                days,
                f"2022-07-{day:02d}T12",
                {2.0: (scale * rng.uniform(0.8, 1.2), near), 20.0: (3 * scale, far)},
            )
        return days

    train = {"NAPOLI": city(1.0), "TRENTO": city(1.1)}
    held = {"PESCARA": city(1.3)}
    within = spread_composition(train, held, "static")["cities"]["PESCARA"]["within"]
    estimate, lo, hi = spread_at_equal_distance(
        held["PESCARA"].distance_days("static"),
        {c: d.distance_days("static") for c, d in train.items()},
        n=100,
    )
    assert estimate == pytest.approx(within, rel=1e-12)
    assert lo < estimate < hi


def test_days_scored_before_day_wise_histograms_leave_criterion_1_not_evaluated():
    import pickle

    from src.era5land.evaluation import equal_distance_axis

    old = pickle.loads((FIXTURES / "days_before_issue51.pkl").read_bytes())[("daytime", "ROMA")]
    train = {"NAPOLI": histogram_days({2.0: (1.0, 10.0)})}
    result = equal_distance_axis(train, {"ROMA": old}, n=10)
    assert result["verdict"] == "not evaluated"
    assert "evaluate_emulator.py" in result["reason"]


def cycle_batch(leads, degraded, patch=256):
    """A forecast-cycle batch (`sampling.forecast_split`): the reanalysis batch plus each
    sample's lead and degraded flag, and statics whose left half of every patch is water."""

    times = [f"2026-08-0{8 + i}T12:00:00" for i in range(len(leads))]
    batch = batch_of(times, sun=[60.0] * len(leads), target=31.0, patch=patch)
    batch["valid"][:] = True
    batch["target"] = np.full_like(batch["target"], 31.0)
    static = half_water_statics(len(leads), patch)
    return batch | {"lead": np.array(leads), "degraded": np.array(degraded), "static": static}


def test_a_cycle_batch_is_also_scored_by_lead_band_water_and_degraded_hours():
    """ADR 0017, third amendment of 2026-11-11: lead bands 0-24 / 25-48, water apart at every
    lead, degraded estimates apart; all within the primary (daytime) stratum."""
    from src.era5land.evaluation import score_batch

    batch = cycle_batch(leads=[24, 25], degraded=[True, False])
    mu = np.stack([np.full((2, 1, 256, 256), 29.0), np.full((2, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]))

    core, half = 128 * 128, 128 * 64
    weight = {s: d.totals("spread")[:, 1].sum() for (s, _), d in days.items()}
    assert weight == {
        "daytime": 2 * core,
        "all": 2 * core,
        "hot": 2 * core,
        "daytime|lead_00-24": core,  # lead 24 closes the first band
        "daytime|lead_25-48": core,
        "daytime|water|lead_00-24": half,
        "daytime|water|lead_25-48": half,
        "daytime|degraded": core,
    }


def test_a_reanalysis_batch_keeps_only_the_three_registered_strata():
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]))
    assert {s for s, _ in days} == {"daytime", "all", "hot"}


def test_a_day_keeps_the_signed_and_squared_error_for_the_bias_and_the_rmse():
    """ADR 0017, amendment of 2026-10-27: errors on the cycles are MAE, RMSE and bias. Two
    members 2 °C apart, the reference on the upper one: the mixture median is 1 °C low."""
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]))

    scored = 128 * (128 - 36)
    moments = days[("daytime", "ROMA")].error_moments()  # [days, (signed, squared, weight)]
    np.testing.assert_allclose(moments, [[-1.0 * scored, 1.0 * scored, scored]], rtol=1e-5)


def test_days_scored_before_the_error_moments_load_without_them():
    import pickle

    from src.era5land.evaluation import CityDays

    days = CityDays()
    days.add("2022-07-01T12", core_fields(), np.ones((8, 8), bool))
    for day in days._days.values():
        del day["moments"]  # as pickled before the moments were kept
    old = pickle.loads(pickle.dumps(days))
    assert old.error_moments() is None
    assert old.totals("error").shape == (1, 2)


def half_water_statics(n, patch=256):
    """Raw statics whose left half of every patch is water and right half paved."""
    from src.era5land.statics import channel_names

    static = np.zeros((n, len(channel_names()), patch, patch), "float32")
    static[:, channel_names().index("landuse_3"), :, : patch // 2] = 1.0  # water
    static[:, channel_names().index("landuse_1"), :, patch // 2 :] = 1.0  # paved
    return static


def floor_batch():
    """One daytime hour, all pixels valid, the left half of the patch water and the right
    half paved; two members 0.2 °C apart around a reference of 31 °C."""
    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    batch["valid"][:] = True
    batch["target"] = np.full_like(batch["target"], 31.0)
    batch["static"] = half_water_statics(1)
    mu = np.stack([np.full((1, 1, 256, 256), 30.9), np.full((1, 1, 256, 256), 31.1)])
    sigma = np.full_like(mu, 0.5)
    sigma[:, :, :, :, :128] = 0.01  # at the floor on the water
    return batch, mu, sigma


def test_the_residual_scale_at_its_floor_is_reported_by_landuse_class():
    """Issue #50 (ADR 0017, revision of 2026-11-11): the share of pixel-hours whose
    residual scale sits at σ_min, and the MAE there, per landuse class, on the thinned
    pixels of criterion 2."""
    from src.era5land.evaluation import score_batch

    batch, mu, sigma = floor_batch()
    days = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    report = days["daytime", "ROMA"].scale_floor_by_landuse(0.01, tolerances=(1e-4,))
    water, paved, every = report["3"], report["1"], report["all"]
    assert water["share_at_floor"]["1e-04"] == 1.0
    assert paved["share_at_floor"]["1e-04"] == 0.0
    assert every["share_at_floor"]["1e-04"] == 0.5
    assert water["weight_share"] == paved["weight_share"] == 0.5  # half the core each
    assert every["weight_share"] == 1.0
    assert water["mae_at_floor"]["1e-04"] == pytest.approx(0.0, abs=1e-6)  # median = 31
    assert paved["mae_at_floor"]["1e-04"] is None
    assert paved["mae_off_floor"]["1e-04"] == pytest.approx(0.0, abs=1e-6)
    assert set(report) == {"1", "3", "all"}  # classes without a scored pixel are left out


def test_a_scored_pixel_without_a_landuse_class_is_an_error_not_left_out():
    """The raw landuse is 1-4 everywhere (`statics.py`); a pixel with no class would
    otherwise drop out of every share without a trace."""
    from src.era5land.evaluation import score_batch
    from src.era5land.statics import channel_names

    batch, mu, sigma = floor_batch()
    batch["static"][:, channel_names().index("landuse_1")] = 0.0  # the paved half: no class
    days = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    with pytest.raises(ValueError, match="landuse class"):
        days["daytime", "ROMA"].scale_floor_by_landuse(0.01, (1e-4,))


def test_days_scored_in_two_parts_report_the_floor_as_days_scored_at_once():
    from src.era5land.evaluation import score_batch

    batch, mu, sigma = floor_batch()
    once = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    first = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    second = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    first["daytime", "ROMA"].merge(second["daytime", "ROMA"])
    score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]), days=once)
    assert first["daytime", "ROMA"].scale_floor_by_landuse(0.01, (1e-4,)) == once[
        "daytime", "ROMA"
    ].scale_floor_by_landuse(0.01, (1e-4,))


def test_days_scored_without_landuse_cannot_report_the_floor_by_class():
    """Days scored before issue #50, or from a batch without statics, carry no landuse:
    the report is refused rather than given over an unknown class."""
    from src.era5land.evaluation import score_batch

    batch = batch_of(["2022-07-01T12:00:00"], sun=[60.0], target=31.0)
    mu = np.stack([np.full((1, 1, 256, 256), 29.0), np.full((1, 1, 256, 256), 31.0)])
    days = score_batch(batch, mu, np.ones_like(mu), nu=np.array([5.0, 5.0]))
    with pytest.raises(ValueError, match="landuse"):
        days["daytime", "ROMA"].scale_floor_by_landuse(0.01, (1e-4,))


def test_days_scored_before_issue_50_keep_their_readings_but_not_the_floor_report():
    """`days.pkl` scored before #50 (fixture: pickled by the code of d822c7c, the same
    batch as `floor_batch`) carry no landuse. They keep every other reading; the floor
    report refuses them, also after a merge with days scored since, and scoring more
    hours into them does not fail."""
    import pickle

    from src.era5land.evaluation import score_batch

    old = pickle.loads((FIXTURES / "days_before_issue50.pkl").read_bytes())
    batch, mu, sigma = floor_batch()
    new = score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]))
    assert (
        old["daytime", "ROMA"].totals("spread").tolist()
        == new["daytime", "ROMA"].totals("spread").tolist()
    )
    with pytest.raises(ValueError, match="landuse"):
        old["daytime", "ROMA"].scale_floor_by_landuse(0.01, (1e-4,))
    old["daytime", "ROMA"].merge(new["daytime", "ROMA"])
    with pytest.raises(ValueError, match="landuse"):
        old["daytime", "ROMA"].scale_floor_by_landuse(0.01, (1e-4,))
    score_batch(batch, mu, sigma, nu=np.array([5.0, 5.0]), days=old)
    assert old["daytime", "ROMA"].totals("spread")[0, 1] == 3 * 128 * 128
