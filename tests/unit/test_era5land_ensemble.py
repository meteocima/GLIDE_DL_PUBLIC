"""The ensemble's deliverables (ADR 0009, ADR 0017 "Quantities")."""

import numpy as np

from src.era5land.ensemble import ensemble_fields

NU = np.array([5.0, 5.0, 5.0, 5.0])


def members(mu, sigma=1.0, shape=(2, 3)):
    mu = np.asarray(mu, dtype=float)
    m = len(mu)
    return (
        np.broadcast_to(mu.reshape(m, 1, 1), (m, *shape)).copy(),
        np.full((m, *shape), sigma, dtype=float),
    )


def test_identical_members_give_their_own_distribution_and_no_spread():
    mu, sigma = members([25.0, 25.0, 25.0, 25.0], sigma=1.5)
    f = ensemble_fields(mu, sigma, NU, thresholds=[26.0])
    np.testing.assert_allclose(f["median"], 25.0, atol=1e-6)
    np.testing.assert_allclose(f["residual_scale"], 1.5)
    np.testing.assert_allclose(f["epistemic_spread"], 0.0)


def test_the_spread_is_the_standard_deviation_of_the_members_medians_with_bessel():
    mu, sigma = members([20.0, 21.0, 22.0, 23.0])
    f = ensemble_fields(mu, sigma, NU, thresholds=[26.0])
    np.testing.assert_allclose(f["epistemic_spread"], np.sqrt(5.0 / 3.0))  # sample SD of 0..3


def test_a_symmetric_mixture_has_its_median_at_the_centre():
    mu, sigma = members([28.0, 32.0, 28.0, 32.0])
    np.testing.assert_allclose(ensemble_fields(mu, sigma, NU, [26.0])["median"], 30.0, atol=1e-6)


def test_exceedance_is_the_mixture_survival():
    # Two members far below and two far above 40 °C: half the mixture exceeds it.
    mu, sigma = members([10.0, 10.0, 70.0, 70.0])
    f = ensemble_fields(mu, sigma, NU, thresholds=[40.0])
    assert f["exceedance"].shape == (2, 3, 1)
    np.testing.assert_allclose(f["exceedance"], 0.5, atol=1e-4)


def test_the_median_agrees_with_the_exceedance_even_when_the_mixture_is_skewed():
    """Mean of the members' medians would be 27.5 here, where the mixture survival is far
    from 0.5; the delivered median must sit where it is exactly 0.5."""
    mu, sigma = members([25.0, 25.0, 25.0, 35.0])
    f = ensemble_fields(mu, sigma, NU, thresholds=[26.0])
    at_median = ensemble_fields(mu, sigma, NU, thresholds=[float(f["median"][0, 0])])
    np.testing.assert_allclose(at_median["exceedance"], 0.5, atol=1e-6)
    assert float(f["median"][0, 0]) < 27.5


def test_one_member_is_its_own_distribution_and_has_no_spread():
    # the single-member reference and the ridge baseline go through the same scoring
    mu, sigma = np.array([[25.0, 30.0]]), np.array([[1.0, 2.0]])
    f = ensemble_fields(mu, sigma, [5.0], thresholds=[])
    np.testing.assert_allclose(f["median"], [25.0, 30.0], atol=1e-6)
    assert np.isnan(f["epistemic_spread"]).all() and f["exceedance"].shape == (2, 0)
