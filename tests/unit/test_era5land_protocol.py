"""Statistics and verdicts of the pre-registered protocol (ADR 0017)."""

import numpy as np
import pytest

from src.era5land.protocol import day_totals, discard_curve


def test_discarding_by_the_error_itself_removes_the_largest_errors_first():
    error = np.array([4.0, 1.0, 3.0, 2.0])
    # keep all (mean 2.5), drop the 4 (mean 2), drop the 4 and the 3 (mean 1.5)
    np.testing.assert_allclose(discard_curve(error, error, [0.0, 0.25, 0.5]), [2.5, 2.0, 1.5])


def test_discarding_by_an_uninformative_key_leaves_the_error_unchanged_on_average():
    rng = np.random.default_rng(0)
    error = rng.exponential(1.0, 100_000)
    curve = discard_curve(error, rng.uniform(size=error.size), [0.0, 0.25, 0.5])
    np.testing.assert_allclose(curve, error.mean(), rtol=0.02)


def test_a_criterion_passes_only_if_every_city_interval_lies_above_the_bound():
    from src.era5land.protocol import verdict

    assert (
        verdict({"Roma": (1.1, 1.4), "Pescara": (1.02, 1.3), "Torino": (1.2, 2.0)}, bound=1.0)
        == "pass"
    )
    assert (
        verdict({"Roma": (1.1, 1.4), "Pescara": (0.9, 1.3), "Torino": (1.2, 2.0)}, bound=1.0)
        == "mixed"
    )
    assert (
        verdict({"Roma": (0.8, 1.1), "Pescara": (0.9, 1.3), "Torino": (0.7, 0.99)}, bound=1.0)
        == "fail"
    )
    assert verdict({}, bound=1.0) == "not evaluated"
    # criterion 2 compares an area with zero, not a ratio with one
    assert verdict({"Roma": (0.01, 0.2)}, bound=0.0) == "pass"
    # an interval touching the bound does not lie above it
    assert verdict({"Roma": (1.0, 1.4)}, bound=1.0) == "fail"


def test_the_spread_ratio_of_a_city_twice_as_uncertain_is_two():
    from src.era5land.protocol import spread_ratio

    held = day_totals([np.full(50, 2.0) for _ in range(20)])
    train = {
        "Napoli": day_totals([np.full(50, 1.0) for _ in range(20)]),
        "Trento": day_totals([np.ones(30)] * 10),
    }
    ratio, lo, hi = spread_ratio(held, train, n=200, seed=0)
    assert (ratio, lo, hi) == (2.0, 2.0, 2.0)


def test_the_bootstrap_resamples_days_not_pixel_hours():
    """Three very different days of 10,000 pixel-hours each: resampling pixel-hours would
    give an interval of width ~0.01 around 2; resampling days gives one spanning most of
    1..3, which is how little three days say."""
    from src.era5land.protocol import spread_ratio

    held = day_totals([np.full(10_000, v) for v in (1.0, 2.0, 3.0)])
    train = {"Napoli": day_totals([np.ones(10_000)] * 3)}
    ratio, lo, hi = spread_ratio(held, train, n=1000, seed=0)
    assert ratio == 2.0 and lo < 1.5 and hi > 2.5


def test_the_discard_area_is_positive_when_the_spread_orders_the_errors_and_the_scale_does_not():
    from src.era5land.protocol import discard_area

    rng = np.random.default_rng(1)
    days = []
    for _ in range(30):
        error = rng.exponential(1.0, 500)
        days.append((error, error + rng.normal(0, 0.1, 500), rng.uniform(size=500)))
    area, lo, hi = discard_area(days, n=300, seed=0)
    assert area > 0 and lo > 0
    swapped = [(e, scale, spread) for e, spread, scale in days]
    area, lo, hi = discard_area(swapped, n=300, seed=0)
    assert area < 0 and hi < 0


def test_the_forcing_axis_pairs_the_same_days_under_both_forcings():
    """Days differ a lot, and forecast forcing multiplies the spread of each day by 1.5:
    resampling the two forcings' days together isolates the 1.5; resampling them apart
    would mix in the differences between days."""
    from src.era5land.protocol import paired_spread_ratio

    day_factor = np.random.default_rng(2).uniform(0.2, 5.0, 12)
    reanalysis = [np.full(100, f) for f in day_factor]
    forecast = [1.5 * d for d in reanalysis]
    ratio, lo, hi = paired_spread_ratio(day_totals(forecast), day_totals(reanalysis), n=500, seed=0)
    np.testing.assert_allclose([ratio, lo, hi], 1.5)


def test_a_key_that_carries_no_information_discards_at_random_not_the_first_days():
    """σ stuck at its floor, or an SDE spread collapsed to its minimum, is a constant key.
    Ties broken by array order would discard the first days of the season, whose errors
    differ from the rest, and fake a signal."""
    error = np.linspace(0.0, 2.0, 100_000)  # errors grow through the season
    curve = discard_curve(error, np.zeros(error.size), [0.0, 0.25, 0.5])
    np.testing.assert_allclose(curve, 1.0, rtol=0.02)


def test_the_training_cities_are_pooled_by_pixel_hours_not_averaged_as_cities():
    """ADR 0017 clarification: a city with ten times the pixel-hours weighs ten times."""
    from src.era5land.protocol import spread_ratio

    held = day_totals([np.full(10, 3.0)])
    train = {"Napoli": day_totals([np.full(90, 1.0)]), "Trento": day_totals([np.full(10, 11.0)])}
    assert spread_ratio(held, train, n=10)[0] == 1.5  # pooled mean 2, mean of means 6


def test_a_threshold_is_scored_only_with_ten_days_of_events():
    from src.era5land.protocol import scored_thresholds

    assert scored_thresholds({26.0: 120, 38.0: 10, 46.0: 9}) == [26.0, 38.0]


def test_the_reliability_term_is_the_weighted_squared_gap_between_forecast_and_frequency():
    from src.era5land.protocol import reliability_term

    # Bin [0.1, 0.2): p = 0.15 four times, two events -> (0.15 - 0.5)^2, weight 4/8.
    # Bin [0.9, 1.0]: p = 0.95 four times, four events -> (0.95 - 1)^2, weight 4/8.
    p = np.array([0.15] * 4 + [0.95] * 4)
    y = np.array([1, 1, 0, 0, 1, 1, 1, 1])
    assert reliability_term(p, y) == pytest.approx(0.5 * 0.35**2 + 0.5 * 0.05**2)


def recalibration_days(truth, rng, n_days=40, n=2000):
    days = []
    for _ in range(n_days):
        p = rng.uniform(0, 1, n)
        days.append((p, rng.uniform(size=n) < truth(p)))
    return days


def test_a_reliable_forecast_is_not_recalibrated():
    from src.era5land.protocol import recalibration_needed

    rng = np.random.default_rng(3)
    observed, null_95, needed = recalibration_needed(recalibration_days(lambda p: p, rng), n=200)
    assert not needed and observed < null_95


def test_an_overconfident_forecast_is_recalibrated():
    from src.era5land.protocol import recalibration_needed

    rng = np.random.default_rng(4)
    days = recalibration_days(lambda p: 0.5 + 0.6 * (p - 0.5), rng)  # events less extreme
    observed, null_95, needed = recalibration_needed(days, n=200)
    assert needed and observed > null_95


def test_a_weighted_pixel_hour_is_discarded_and_averaged_by_its_weight():
    """Q34: a pixel weighing 3 stands for three pixel-hours. Keeping all: (3·4 + 1)/4;
    discarding three quarters of the weight removes exactly the heavy, largest error."""
    error = np.array([4.0, 1.0])
    curve = discard_curve(error, error, [0.0, 0.75], weight=np.array([3.0, 1.0]))
    np.testing.assert_allclose(curve, [3.25, 1.0])


def test_a_pixel_hour_of_weight_two_counts_as_the_same_pixel_hour_twice():
    from src.era5land.protocol import discard_area

    rng = np.random.default_rng(7)
    weighted, repeated = [], []
    for _ in range(5):
        e, sp, sc = (rng.uniform(size=40) for _ in range(3))
        w = rng.integers(1, 3, 40).astype(float)
        weighted.append((e, sp, sc, w))
        repeated.append(tuple(np.repeat(x, w.astype(int)) for x in (e, sp, sc)))
    a = discard_area(weighted, n=1)[0]
    b = discard_area(repeated, n=1)[0]
    assert a == pytest.approx(b, abs=0.02)  # equal up to the random order of ties


def test_unit_weights_cut_the_discarded_fraction_as_before_weights_existed():
    """Half of three pixel-hours is 1.5: rounded to two discarded, as the unweighted test
    did (a pixel-hour goes when at least half of its weight lies inside the fraction)."""
    error = np.array([2.0, 1.0, 0.0])
    np.testing.assert_allclose(discard_curve(error, error, [0.5]), [0.0])


def brier_terms_of(days):
    """`[days, 24, 1, 3]` from per-day lists of (hour, p, o) pixel-hours, unit weights."""
    terms = np.zeros((len(days), 24, 1, 3))
    for d, pixels in enumerate(days):
        for hour, p, o in pixels:
            terms[d, hour, 0] += (1.0, o, (p - o) ** 2)
    return terms


def climate_days(forecast, n_days=20):
    """Each day, at 10 UTC one event in four pixels, at 14 UTC three in four."""
    days = []
    for _ in range(n_days):
        pixels = []
        for hour, events in ((10, [1, 0, 0, 0]), (14, [1, 1, 1, 0])):
            pixels += [(hour, forecast(hour, o), o) for o in events]
        days.append(pixels)
    return brier_terms_of(days)


def test_a_perfect_forecast_has_skill_one_and_the_hourly_climatology_skill_zero():
    from src.era5land.protocol import brier_skill

    ((bss, lo, hi),) = brier_skill(climate_days(lambda hour, o: float(o)), n=50).values()
    assert (bss, lo, hi) == (1.0, 1.0, 1.0)
    # the sample frequency at each hour: a forecast that only knows the diurnal cycle has
    # no skill against the hourly climatology (a daily one, 0.5, would credit it 0.25)
    climatology = {10: 0.25, 14: 0.75}
    ((bss, _, _),) = brier_skill(climate_days(lambda hour, o: climatology[hour]), n=50).values()
    assert bss == pytest.approx(0.0, abs=1e-12)


def test_the_reliability_from_binned_sums_matches_the_pixel_hour_computation():
    """The same eight forecasts as the pixel-hour test, folded into per-bin sums: the
    reliability term and the diagram's points come out the same."""
    from src.era5land.protocol import reliability_from_bins

    bins = np.zeros((1, 1, 10, 3))  # [days, K, bins, (Σw, Σw·p, Σw·o)]
    bins[0, 0, 1] = (4.0, 4 * 0.15, 2.0)
    bins[0, 0, 9] = (4.0, 4 * 0.95, 4.0)
    ((rel, forecast, observed, weight),) = reliability_from_bins(bins)
    assert rel == pytest.approx(0.5 * 0.35**2 + 0.5 * 0.05**2)
    np.testing.assert_allclose(forecast[[1, 9]], [0.15, 0.95])
    np.testing.assert_allclose(observed[[1, 9]], [0.5, 1.0])
    assert np.isnan(forecast[0]) and weight[0] == 0


def test_a_weighted_forecast_counts_in_the_reliability_term_as_its_repetitions():
    from src.era5land.protocol import reliability_term

    p = np.array([0.15, 0.15, 0.95])
    y = np.array([1, 0, 1])
    w = np.array([3.0, 1.0, 2.0])
    repeated = reliability_term(np.repeat(p, [3, 1, 2]), np.repeat(y, [3, 1, 2]))
    assert reliability_term(p, y, weight=w) == pytest.approx(repeated)


def test_the_recalibration_trigger_takes_coverage_weights():
    from src.era5land.protocol import recalibration_needed

    rng = np.random.default_rng(5)
    days = [(p, y, rng.uniform(0.5, 4.0, p.size)) for p, y in recalibration_days(lambda p: p, rng)]
    assert not recalibration_needed(days, n=200)[2]
    skewed = recalibration_days(lambda p: 0.5 + 0.6 * (p - 0.5), rng)
    days = [(p, y, rng.uniform(0.5, 4.0, p.size)) for p, y in skewed]
    assert recalibration_needed(days, n=200)[2]


def test_a_population_with_no_scored_threshold_has_no_skill_to_report():
    from src.era5land.protocol import brier_skill

    assert brier_skill(np.zeros((3, 24, 0, 3)), [], n=10) == {}


def test_a_replicate_without_events_has_no_skill_rather_than_minus_infinite_skill():
    """One event day in twenty: some replicates draw no event at all, where the
    climatology is certain and the skill undefined; the interval must stay finite."""
    from src.era5land.protocol import brier_skill

    days = [[(12, 0.1, 0)] * 4 for _ in range(19)] + [[(12, 0.9, 1)] + [(12, 0.1, 0)] * 3]
    ((bss, lo, hi),) = brier_skill(brier_terms_of(days), [30.0], n=300).values()
    assert np.isfinite([bss, lo, hi]).all()


def test_the_skill_against_a_reference_arm_is_paired_on_the_same_days():
    """Half the reference's squared error on every day gives skill 0.5 exactly, however
    much days differ; the same forecast as the reference, skill 0."""
    from src.era5land.protocol import paired_brier_skill

    rng = np.random.default_rng(3)
    reference = np.zeros((15, 24, 1, 3))
    reference[:, 12, 0] = np.c_[np.full(15, 100.0), np.full(15, 40.0), rng.uniform(1, 30, 15)]
    better = reference.copy()
    better[..., 2] /= 2
    assert paired_brier_skill(better, reference, [30.0], n=200)[30.0] == (0.5, 0.5, 0.5)
    assert paired_brier_skill(reference, reference, [30.0], n=50)[30.0] == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="same"):
        paired_brier_skill(better[:-1], reference, [30.0])


def test_two_arms_with_no_scored_threshold_have_no_skill_to_compare():
    from src.era5land.protocol import paired_brier_skill

    empty = np.zeros((3, 24, 0, 3))
    assert paired_brier_skill(empty, empty, [], n=10) == {}


def test_the_mixture_total_variance_adds_the_students_variance_and_the_members_variance():
    """Two members with medians 0 and 2 (spread with ddof 1: √2, variance of the medians
    with ddof 0: 1), σ = 1 and ν = 4 (a Student-t of variance σ²·ν/(ν − 2) = 2): the
    mixture's variance is 2 + 1 = 3 (law of total variance)."""
    from src.era5land.protocol import mixture_total_variance

    total = mixture_total_variance(spread=np.sqrt(2.0), scale=1.0, nu=[4.0, 4.0], members=2)
    assert total == pytest.approx(3.0)


def test_a_mixture_with_heavier_tails_has_more_variance_at_the_same_scale():
    """ν = 3 gives σ²·3, ν = 102 gives σ²·1.02, the Gaussian limit; the factor of the
    members' ν is averaged."""
    from src.era5land.protocol import mixture_total_variance

    assert mixture_total_variance(0.0, 1.0, nu=[3.0], members=4) == pytest.approx(3.0)
    assert mixture_total_variance(0.0, 1.0, nu=[102.0], members=4) == pytest.approx(1.02)
    assert mixture_total_variance(0.0, 1.0, nu=[3.0, 102.0], members=4) == pytest.approx(2.01)


def _uniform_days(rng, n_days=40, size=2000, error=lambda spread, scale: spread):
    days = []
    for _ in range(n_days):
        spread, scale = rng.uniform(size=size), rng.uniform(size=size)
        days.append((error(spread, scale), spread, scale, np.ones(size)))
    return days


def test_within_every_scale_class_a_spread_that_is_the_error_separates_errors_ninefold():
    """Error = spread, both independent of σ: within each σ quintile the top spread
    quintile has mean error 0.9 and the bottom one 0.1."""
    from src.era5land.protocol import spread_within_scale_classes

    classes = spread_within_scale_classes(_uniform_days(np.random.default_rng(0)), n=200)
    assert len(classes) == 5
    for c in classes:
        assert c["ratio"] == pytest.approx(9.0, rel=0.05) and c["lo"] > 7


def test_a_spread_that_carries_nothing_beyond_the_scale_separates_nothing():
    """Error = σ, spread independent: within a σ quintile the spread finds nothing."""
    from src.era5land.protocol import spread_within_scale_classes

    days = _uniform_days(np.random.default_rng(1), error=lambda spread, scale: scale)
    for c in spread_within_scale_classes(days, n=200):
        assert c["ratio"] == pytest.approx(1.0, abs=0.05) and c["lo"] < 1 < c["hi"]


def test_scale_classes_hold_equal_weight_not_equal_counts():
    """σ = 0..8, ten pixel-hours each, weight 1 on σ 0-4 and 5 on σ 5-8: total 250, so
    the first class (a fifth, 50) holds σ 0-4 and each later class one σ; equal counts
    would have put σ 0-1 in the first."""
    from src.era5land.protocol import spread_within_scale_classes

    scale = np.repeat(np.arange(9.0), 10)
    weight = np.where(scale < 5, 1.0, 5.0)
    spread = np.tile(np.arange(10.0), 9)
    day = (spread + 1.0, spread, scale, weight)
    classes = spread_within_scale_classes([day, day], n=10)
    assert classes[0]["scale"] == pytest.approx(2.0)
    assert classes[1]["scale"] == pytest.approx(5.0)


def test_the_within_class_interval_resamples_days_not_pixel_hours():
    """Three days, the spread finding the errors on one, the opposite on another and
    nothing on the third: pooled the ratio is ~1, but three days cannot say much, so the
    interval is wide; resampling pixel-hours would make it narrow."""
    from src.era5land.protocol import spread_within_scale_classes

    rng = np.random.default_rng(2)
    days = []
    for error in (lambda s: s, lambda s: 1.0 - s, lambda s: np.full_like(s, 0.5)):
        spread, scale = rng.uniform(size=20_000), rng.uniform(size=20_000)
        days.append((error(spread), spread, scale, np.ones(20_000)))
    for c in spread_within_scale_classes(days, n=300):
        assert c["hi"] / c["lo"] > 3


def test_tied_scales_are_classed_at_random_not_by_day():
    """σ at its floor everywhere (σ_min ties 80-93 % of ens_fc_v2's pixel-hours) and an
    error that grows over the season: classing ties in array order would put the first
    days in the lowest σ class; at random every class sees the whole season."""
    from src.era5land.protocol import spread_within_scale_classes

    rng = np.random.default_rng(3)
    days = [
        (np.full(500, float(d)), rng.uniform(size=500), np.full(500, 0.2), np.ones(500))
        for d in range(1, 41)
    ]
    maes = [c["mae"] for c in spread_within_scale_classes(days, n=10)]
    assert max(maes) - min(maes) < 1.0  # the season's mean is 20.5; by day order 4 to 36


def _carrier_days(n_days, n_carriers):
    """Two σ classes (σ 0.1 and 0.9, equal weight). In the low one, the top spread class
    (spread 1, error 2) lies only on the first `n_carriers` days and the bottom one (spread
    0, error 1) on the others, each half of the class's weight; so the low class's ratio is
    2 on the full sample, and a replicate that draws no carrier day has no top cell. The
    high class has every spread on every day."""
    rng = np.random.default_rng(4)
    days = []
    for d in range(n_days):
        carrier = d < n_carriers
        low_spread = np.full(10, 1.0 if carrier else 0.0)
        low_weight = np.full(10, (n_days - n_carriers) / n_carriers if carrier else 1.0)
        high_spread = rng.uniform(size=10)
        high_weight = np.full(10, 2.0 * (n_days - n_carriers) / n_days)
        spread = np.concatenate([low_spread, high_spread])
        scale = np.concatenate([np.full(10, 0.1), np.full(10, 0.9)])
        weight = np.concatenate([low_weight, high_weight])
        days.append((spread + 1.0, spread, scale, weight))
    return days


def test_replicates_without_a_class_cell_are_dropped_and_counted_not_turned_into_nan():
    """Issue #59. 4 carrier days of 20: a replicate draws none with probability
    (16/20)^20 = 1.15 %, ~12 of 1000. Those replicates are dropped and counted, and the
    interval comes from the others, finite; before, one of them made it NaN."""
    from src.era5land.protocol import spread_within_scale_classes

    low, high = spread_within_scale_classes(_carrier_days(20, 4), n_classes=2, n=1000)
    assert low["ratio"] == pytest.approx(2.0)
    assert 1 <= low["dropped"] <= 30 and low["replicates"] == 1000
    assert np.isfinite(low["lo"]) and np.isfinite(low["hi"])
    assert high["dropped"] == 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # x / 0 = inf, on purpose here
def test_only_empty_cells_drop_a_replicate_not_a_bottom_cell_without_error():
    """Issue #59 drops replicates for an empty cell only. A bottom spread cell with weight
    but no error gives an infinite ratio: a value (the spread found every error), not an
    empty cell, so no replicate is dropped for it."""
    from src.era5land.protocol import spread_within_scale_classes

    days = []
    for _ in range(10):  # two σ classes, each with spread 0..9, no error below spread 5
        spread = np.tile(np.arange(10.0), 2)
        error = np.where(spread < 5, 0.0, 1.0)
        scale = np.repeat([0.0, 1.0], 10)
        days.append((error, spread, scale, np.ones(20)))
    for c in spread_within_scale_classes(days, n_classes=2, n=100):
        assert c["dropped"] == 0 and "status" not in c


def test_a_class_whose_cell_most_replicates_miss_is_not_evaluated():
    """Issue #59. 1 carrier day of 3: (2/3)^3 = 30 % of the replicates draw none, above
    the 5 % allowed, so the low class gets no interval but the reason; the high class,
    never empty, keeps its interval."""
    from src.era5land.protocol import spread_within_scale_classes

    low, high = spread_within_scale_classes(_carrier_days(3, 1), n_classes=2, n=1000)
    assert low["status"] == "not evaluated" and "replicates" in low["reason"]
    assert "lo" not in low and "hi" not in low and low["dropped"] > 50
    assert "status" not in high and np.isfinite(high["lo"])


def test_a_class_with_an_empty_cell_on_the_full_sample_is_not_evaluated_for_that_reason():
    """Issue #59. One pixel-hour of σ 0 carries half the weight, so it is the low σ class
    alone, in its bottom spread class: the top one is empty on the full sample, so the
    ratio itself does not exist, whatever the replicates."""
    from src.era5land.protocol import spread_within_scale_classes

    rng = np.random.default_rng(5)
    days = []
    for d in range(10):  # 100 pixel-hours of σ 1, weight 1; on day 0 one of σ 0, weight 100
        lone = 1 if d == 0 else 0
        spread = rng.uniform(size=10 + lone)
        scale = np.concatenate([np.zeros(lone), np.ones(10)])
        weight = np.concatenate([np.full(lone, 100.0), np.ones(10)])
        days.append((spread + 1.0, spread, scale, weight))
    low, high = spread_within_scale_classes(days, n_classes=2, n=200)
    assert low["status"] == "not evaluated" and "full sample" in low["reason"]
    assert "ratio" not in low
    assert "status" not in high


def test_the_weighted_rank_correlation_with_unit_weights_is_spearmans():
    from scipy.stats import spearmanr

    from src.era5land.protocol import weighted_rank_correlation

    rng = np.random.default_rng(4)
    x = rng.normal(size=500)
    y = x + rng.normal(size=500)
    assert weighted_rank_correlation(x, y, np.ones(500)) == pytest.approx(spearmanr(x, y)[0])


def test_a_pixel_hour_of_weight_two_counts_in_the_rank_correlation_as_two():
    """Coverage weights (ADR 0017, Q34) stand for repetitions, as in the discard curve."""
    from scipy.stats import spearmanr

    from src.era5land.protocol import weighted_rank_correlation

    rng = np.random.default_rng(5)
    x, y = rng.normal(size=300), rng.normal(size=300)
    w = rng.integers(1, 4, 300)
    expected = spearmanr(np.repeat(x, w), np.repeat(y, w))[0]
    assert weighted_rank_correlation(x, y, w) == pytest.approx(expected, abs=1e-12)


def distance_days(*days, bins=50):
    """`[days, bins, 2]` histograms: each day a `{bin: (mean spread, weight)}`."""
    out = np.zeros((len(days), bins, 2))
    for i, day in enumerate(days):
        for b, (spread, weight) in day.items():
            out[i, b] = (spread * weight, weight)
    return out


def test_spread_at_equal_distance_removes_the_city_s_mix_of_near_and_far():
    """Training cities: spread 1 near (bin 5), 3 far (bin 30), half their weight in each.
    A held-out city 1.2 times as spread at both, 90 % of its weight near: its pooled ratio
    is 0.72, at equal distance 1.2. Identical days leave nothing to resample."""
    from src.era5land.protocol import spread_at_equal_distance

    train = {c: distance_days(*[{5: (1.0, 50.0), 30: (3.0, 50.0)}] * 6) for c in "AB"}
    held = distance_days(*[{5: (1.2, 90.0), 30: (3.6, 10.0)}] * 8)
    estimate, lo, hi = spread_at_equal_distance(held, train, n_groups=10, n=200)
    assert estimate == pytest.approx(1.2)
    assert lo == pytest.approx(1.2) and hi == pytest.approx(1.2)


def test_the_interval_of_the_spread_at_equal_distance_comes_from_its_days():
    """Days alternately 1.0 and 1.4 times the training spread: estimate 1.2, an interval
    around it, the same for the same seed."""
    from src.era5land.protocol import spread_at_equal_distance

    train = {c: distance_days(*[{5: (1.0, 50.0), 30: (3.0, 50.0)}] * 6) for c in "AB"}
    held = distance_days(*[{5: (f, 50.0), 30: (3 * f, 50.0)} for f in (1.0, 1.4) * 10])
    estimate, lo, hi = spread_at_equal_distance(held, train, n=300, seed=3)
    assert estimate == pytest.approx(1.2)
    assert 1.0 < lo < estimate < hi < 1.4
    assert spread_at_equal_distance(held, train, n=300, seed=3) == (estimate, lo, hi)


def test_spread_at_equal_distance_needs_weight_on_both_sides():
    from src.era5land.protocol import spread_at_equal_distance

    train = {"A": distance_days({5: (1.0, 10.0)})}
    with pytest.raises(ValueError, match="training"):
        spread_at_equal_distance(distance_days({5: (1.0, 1.0)}), {"A": distance_days({})})
    with pytest.raises(ValueError, match="held-out"):
        spread_at_equal_distance(distance_days({}), train)


def test_days_without_weight_on_the_distance_neither_count_nor_break_a_replicate():
    """A day with no weight on the distance adds nothing to either mean; left in, a
    replicate drawing only such days would divide 0 by 0 and turn the interval into NaN
    (read as a fail). They are set aside before resampling."""
    from src.era5land.protocol import spread_at_equal_distance

    train = {"A": distance_days(*[{5: (1.0, 50.0), 30: (3.0, 50.0)}] * 3, {}, {})}
    held = distance_days({5: (1.2, 90.0), 30: (3.6, 10.0)}, {}, {}, {}, {})
    estimate, lo, hi = spread_at_equal_distance(held, train, n=200)
    assert (estimate, lo, hi) == pytest.approx((1.2, 1.2, 1.2))


def test_a_scale_that_finds_the_errors_gains_what_the_worked_example_says():
    """Issue #57: one member has no spread, so σ is scored against no ordering at all.
    Half the pixel-hours have σ = 1 and error 1, half σ = 0 and error 0: discarding a
    fraction f ≤ ½ by σ leaves a mean error (½ − f)/(1 − f) against ½ unordered, a gap of
    ½f/(1 − f), whose mean over f in [0, ½] is ∫ f/(1 − f) df = ln 2 − ½."""
    from src.era5land.protocol import scale_discard_gain

    error = np.r_[np.ones(100), np.zeros(100)]
    days = [(error[i::4], np.full(50, np.nan), error[i::4].copy()) for i in range(4)]
    gain, lo, hi = scale_discard_gain(days, n=200)
    assert gain == pytest.approx(np.log(2) - 0.5, abs=2e-3)
    assert lo <= gain <= hi


def test_a_scale_independent_of_the_errors_gains_nothing():
    from src.era5land.protocol import scale_discard_gain

    rng = np.random.default_rng(0)
    days = [
        (
            rng.exponential(1.0, 2000),
            np.full(2000, np.nan),
            rng.uniform(0.1, 2.0, 2000),
            np.ones(2000),
        )
        for _ in range(20)
    ]
    gain, lo, hi = scale_discard_gain(days, n=200)
    assert abs(gain) < 0.02 and lo < 0 < hi


# --- new-city axis: a paired ratio across populations of different size (#35) ---


def test_a_new_city_over_the_pooled_training_cities_on_the_same_days():
    """Registered R of the new-city axis (ADR 0017, amendment of 2026-10-27): the city's
    mean spread over the training cities' mean, pooled by pixel-hours, where every side
    has its own pixel-hours per day. Worked by hand: Bari (2·1 + 4·3) / (2 + 3) = 2.8;
    training (1·10 + 1·30 + 3·10) / (10 + 30 + 10) = 70 / 50 = 1.4; R = 2.0."""
    from src.era5land.protocol import paired_pooled_spread_ratio

    bari = day_totals([np.full(2, 1.0), np.full(3, 4.0)])
    train = {
        "Napoli": day_totals([np.full(10, 1.0), np.full(30, 1.0)]),
        "Trento": day_totals([np.full(10, 3.0), np.empty(0)]),  # no valid hour on day 2
    }
    ratio, _, _ = paired_pooled_spread_ratio(bari, train, n=10, seed=0)
    assert ratio == pytest.approx(2.0)


def test_the_new_city_and_the_training_cities_share_each_drawn_day():
    """Days differ a lot (×0.2 … ×5) and the city is twice the training cities on each one.
    Pixel-hours vary from day to day; the training cities hold ten times the city's, split
    1:3:6 among them. Drawn jointly, every replicate sees the same days on both sides, so R
    is 2 with no width; drawing each side's days apart would mix a hot day on one side with
    a mild one on the other."""
    from src.era5land.protocol import paired_pooled_spread_ratio

    rng = np.random.default_rng(3)
    factor = rng.uniform(0.2, 5.0, 15)
    pixel_hours = rng.integers(5, 50, 15)
    city = day_totals([np.full(k, 2.0 * f) for k, f in zip(pixel_hours, factor)])
    train = {
        name: day_totals([np.full(share * k, f) for k, f in zip(pixel_hours, factor)])
        for name, share in (("Napoli", 1), ("Palermo", 3), ("Trento", 6))
    }
    ratio, lo, hi = paired_pooled_spread_ratio(city, train, n=500, seed=0)
    np.testing.assert_allclose([ratio, lo, hi], 2.0)


@pytest.mark.parametrize(
    "train_lengths",
    [(4, 4), (3, 4)],  # the training cities one day longer than the city; or among themselves
)
def test_sides_covering_a_different_number_of_days_are_refused(train_lengths):
    from src.era5land.protocol import paired_pooled_spread_ratio

    city = day_totals([np.ones(5)] * 3)
    train = {f"city_{i}": day_totals([np.ones(9)] * k) for i, k in enumerate(train_lengths)}
    with pytest.raises(ValueError, match="same number of days"):
        paired_pooled_spread_ratio(city, train, n=10)


def test_with_one_training_city_on_the_same_pixel_hours_it_is_the_forcing_axis_ratio():
    """The forcing axis (`paired_spread_ratio`) is the special case: one population on each
    side, the same pixel-hours per day. Same estimate, same draws, same interval, exactly."""
    from src.era5land.protocol import paired_pooled_spread_ratio, paired_spread_ratio

    rng = np.random.default_rng(4)
    pixel_hours = rng.integers(10, 100, 20)
    forecast = day_totals([rng.gamma(2.0, 1.0, k) for k in pixel_hours])
    reanalysis = day_totals([rng.gamma(2.0, 0.8, k) for k in pixel_hours])

    assert paired_pooled_spread_ratio(
        forecast, {"one": reanalysis}, n=300, seed=7
    ) == paired_spread_ratio(forecast, reanalysis, n=300, seed=7)


def test_no_training_city_is_refused():
    from src.era5land.protocol import paired_pooled_spread_ratio

    with pytest.raises(ValueError, match="training"):
        paired_pooled_spread_ratio(day_totals([np.ones(5)] * 3), {}, n=10)


def test_an_arm_whose_spread_is_below_a_tenth_of_the_ensembles_has_collapsed():
    """ADR 0017 (amendments of 2026-11-07 and 2026-11-11): the mean daytime spread over the
    training cities' pixel-hours, below 10 % of the ensemble's. `sde_fc_v2`: 0.00034 °C
    against 0.0504, 0.7 %."""
    from src.era5land.protocol import spread_collapse

    # per city, per day (weighted sum of the spread, weight): pooled over every pixel-hour
    ensemble = {"NAPOLI": np.array([[50.4, 1000.0]]), "TRENTO": np.array([[151.2, 3000.0]])}
    sde = {"NAPOLI": np.array([[0.34, 1000.0]]), "TRENTO": np.array([[1.02, 3000.0]])}
    result = spread_collapse(sde, ensemble)
    assert result["collapsed"] is True
    assert result["arm_spread"] == pytest.approx(0.00034)
    assert result["ensemble_spread"] == pytest.approx(0.0504)
    assert result["ratio"] == pytest.approx(0.00034 / 0.0504)
    assert result["threshold"] == 0.10


def test_the_collapse_threshold_pools_pixel_hours_rather_than_averaging_cities():
    """Napoli carries 0.02 on 1 pixel-hour in 10, Trento 0.001 on the rest: pooled the arm
    has 0.0029, under a tenth of the ensemble's 0.05; a mean of the city means (0.0105)
    would have read it as above."""
    from src.era5land.protocol import spread_collapse

    ensemble = {"NAPOLI": np.array([[5.0, 100.0]]), "TRENTO": np.array([[45.0, 900.0]])}
    arm = {"NAPOLI": np.array([[2.0, 100.0]]), "TRENTO": np.array([[0.9, 900.0]])}
    assert spread_collapse(arm, ensemble)["collapsed"] is True
    above = {"NAPOLI": np.array([[1.0, 100.0]]), "TRENTO": np.array([[9.0, 900.0]])}
    assert spread_collapse(above, ensemble)["collapsed"] is False


def test_a_collapse_against_an_ensemble_without_spread_cannot_be_read():
    """A ratio over zero, or over no pixel-hour, would read NaN, and NaN < 0.1 is False:
    the arm would keep its verdicts in silence."""
    from src.era5land.protocol import spread_collapse

    arm = {"NAPOLI": np.array([[1.0, 100.0]])}
    for ensemble in ({"NAPOLI": np.array([[0.0, 100.0]])}, {"NAPOLI": np.zeros((0, 2))}, {}):
        with pytest.raises(ValueError, match="spread"):
            spread_collapse(arm, ensemble)
    with pytest.raises(ValueError, match="spread"):
        spread_collapse({"NAPOLI": np.array([[np.nan, 100.0]])}, {"NAPOLI": np.array([[5.0, 1.0]])})


def test_discard_curves_give_the_four_orderings_and_the_gap_of_criterion_2():
    """Fig. 6 (seam agreed 2026-12-17): the curves behind criterion 2's area, worked by
    hand. Errors 3, 2, 1, 0; the spread finds them, the residual scale ranks them backwards."""
    from src.era5land.protocol import discard_curves

    error = np.array([3.0, 2.0, 1.0, 0.0])
    spread = np.array([3.0, 2.0, 1.0, 0.0])
    scale = np.array([0.0, 1.0, 2.0, 3.0])
    days = [
        (error[:2], spread[:2], scale[:2], np.ones(2)),
        (error[2:], spread[2:], scale[2:], np.ones(2)),
    ]
    curves = discard_curves(days, fractions=np.array([0.0, 0.25, 0.5]))
    np.testing.assert_allclose(curves["spread"], [1.5, 1.0, 0.5])
    np.testing.assert_allclose(curves["scale"], [1.5, 2.0, 2.5])
    np.testing.assert_allclose(curves["error"], [1.5, 1.0, 0.5])
    np.testing.assert_allclose(curves["random"], [1.5, 1.5, 1.5])
    # scale minus spread: 0, 1, 2 over 0-50 %, trapezoid mean 1.0 °C
    assert curves["gap"] == 1.0


def test_discard_curves_cut_fractions_by_coverage_weight():
    """Weights 3, 1, 1, 1 (total 6): discarding half the weight removes the heavy pixel-hour
    alone when it ranks first, and the three light ones when it ranks last; the random
    curve is the weighted mean, (9 + 2 + 1 + 0) / 6 = 2."""
    from src.era5land.protocol import discard_curves

    error = np.array([3.0, 2.0, 1.0, 0.0])
    days = [(error, error.copy(), error[::-1].copy(), np.array([3.0, 1.0, 1.0, 1.0]))]
    curves = discard_curves(days, fractions=np.array([0.0, 0.5]))
    np.testing.assert_allclose(curves["spread"], [2.0, 1.0])
    np.testing.assert_allclose(curves["scale"], [2.0, 3.0])
    np.testing.assert_allclose(curves["random"], [2.0, 2.0])
    assert curves["gap"] == 1.0
