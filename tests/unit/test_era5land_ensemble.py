"""The ensemble's deliverables (ADR 0009, ADR 0017 "Quantities")."""

import numpy as np
import pytest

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


def test_interval_coverage_of_members_and_of_their_mixture_on_a_hand_worked_case():
    """Seam agreed with the user on 2026-12-17 (R4b). Two Gaussian-like members (ν huge),
    μ = −1 and +1, σ = 1; the central 80 % interval of each is μ ± 1.2816.
    Reference 0 (weight 1): in both members' intervals; mixture survival 0.5, covered.
    Reference 2.2 (weight 3): in member 2's interval only (1.2 < 1.2816); mixture survival
    (sf(3.2) + sf(1.2)) / 2 = 0.058 < 0.1, not covered."""
    from src.era5land.ensemble import interval_coverage

    mu = np.array([[-1.0, -1.0], [1.0, 1.0]])
    sigma = np.ones_like(mu)
    nu = np.array([1e9, 1e9])
    out = interval_coverage(mu, sigma, nu, target=np.array([0.0, 2.2]), weight=np.array([1.0, 3.0]))
    np.testing.assert_allclose(out["members"], [0.25, 1.0])
    assert out["ensemble"] == pytest.approx(0.25)


def test_interval_coverage_uses_each_members_own_degrees_of_freedom():
    """One member, ν = 3: its central 80 % interval is μ ± 1.638 σ, so a reference 1.5 σ away is
    inside (it would be outside with a Gaussian, ± 1.2816 σ); its survival is 0.115, inside
    [0.1, 0.9] for the mixture of one."""
    from src.era5land.ensemble import interval_coverage

    out = interval_coverage(
        np.zeros((1, 1)),
        np.ones((1, 1)),
        np.array([3.0]),
        target=np.array([1.5]),
        weight=np.ones(1),
    )
    assert out == {"members": [1.0], "ensemble": 1.0}


def test_the_delivered_thresholds_are_the_utci_heat_stress_boundaries():
    """ADR 0009: exceedance at the UTCI category boundaries from no thermal stress (9 °C) up to
    extreme heat stress (46 °C); the protocol scores these (issue #64: the model owns them)."""
    from src.era5land.ensemble import THRESHOLDS

    assert THRESHOLDS == (9.0, 26.0, 32.0, 38.0, 46.0)
