"""ADR 0020 (D8): the release applies the emulator in its scope, Italian cities in May to
September, and refuses elsewhere unless told, recording why in the output."""

import numpy as np
import pytest

from src.era5land.inference import OutsideScope, scope_warnings

NAPLES = (40.85, 14.27)
JULY = np.array(["2022-07-26T11:00"], dtype="datetime64[ns]")


def test_an_italian_city_in_july_is_in_scope():
    assert scope_warnings(*NAPLES, JULY) == []


def test_a_city_outside_italy_is_refused():
    with pytest.raises(OutsideScope, match="Italy"):
        scope_warnings(51.51, 7.47, JULY)  # Dortmund


def test_a_winter_hour_is_refused():
    with pytest.raises(OutsideScope, match="May-September"):
        scope_warnings(*NAPLES, np.array(["2022-01-15T12:00"], dtype="datetime64[ns]"))


def test_outside_scope_on_request_returns_the_warnings_instead():
    warnings = scope_warnings(51.51, 7.47, JULY, outside_scope=True)

    assert len(warnings) == 1 and "Italy" in warnings[0]


def test_the_mixture_on_threads_equals_the_mixture_in_one_go():
    """`predict_hour` forms the mixture in row chunks on threads (scipy's Student-t survival
    releases the GIL); every pixel is independent, so the result is the same array."""
    from src.era5land.ensemble import ensemble_fields
    from src.era5land.inference import threaded_fields

    rng = np.random.default_rng(0)
    mu = rng.normal(30, 3, (4, 37, 23))
    sigma = rng.uniform(0.05, 2, (4, 37, 23))
    nu = np.array([9.5, 9.6, 9.7, 9.8])

    expected = ensemble_fields(mu, sigma, nu, (26.0, 32.0, 38.0))
    got = threaded_fields(mu, sigma, nu, (26.0, 32.0, 38.0), threads=5, rows=6)

    for key in expected:
        assert np.array_equal(got[key], expected[key]), key
