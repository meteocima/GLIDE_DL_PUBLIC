"""Computed inputs of a new city without a GLIDE-SOL run (issue #24, ADR 0018 amendment of
2026-12-16): used only after they came out bit-identical to GLIDE-SOL's own."""

import numpy as np
import pytest
import torch

from src.era5land.computed_inputs import (
    REQUIRED_CHECKS,
    NotVerified,
    compare,
    require_usable_device,
    require_verified,
    verification_record,
)

FINGERPRINT = {
    "commit": "48228836e7b914cc97fa39008abab6ddc283a0fc",
    "sha256": {"svf_calculator": "a" * 64, "findwalls": "b" * 64},
    "constants": {"walllimit": 1.0},
    "gpu": "NVIDIA L40S",
    "torch": "2.6.0",
    "cuda": "12.4",
}


def checks(identical=True):
    return [
        {"city": city, "input": name, "identical": identical, "n_differing": 0}
        for city, name in sorted(REQUIRED_CHECKS)
    ]


def test_arrays_are_equal_only_bit_for_bit():
    a = np.array([[0.1, 0.2], [0.3, np.nan]], dtype="float32")
    b = a.copy()
    assert compare(a, b) == {
        "identical": True, "n": 4, "n_differing": 0, "n_differing_not_finite": 0,
        "max_abs_difference": 0.0,
    }  # fmt: skip
    c = a.copy()
    c[1, 1] = 0.5  # NaN in GLIDE-SOL's, finite in ours: different, with no size
    assert compare(c, a) | {"n": 0} == {
        "identical": False, "n": 0, "n_differing": 1, "n_differing_not_finite": 1,
        "max_abs_difference": 0.0,
    }  # fmt: skip
    b[0, 1] = np.nextafter(b[0, 1], np.float32(1))  # one unit in the last place
    out = compare(a, b)
    assert out["identical"] is False and out["n_differing"] == 1
    assert 0 < out["max_abs_difference"] < 1e-7
    with pytest.raises(ValueError, match="shape"):
        compare(a, a[:1])
    with pytest.raises(ValueError, match="float32"):
        compare(a, a.astype("float64"))


def test_a_city_is_prepared_with_a_bit_identical_record_of_the_same_code_and_gpu():
    record = verification_record(FINGERPRINT, checks())
    assert record["identical"] is True
    require_verified(record, dict(FINGERPRINT))


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"gpu": "NVIDIA A100-SXM4-64GB"}, "gpu"),
        ({"sha256": {"svf_calculator": "c" * 64, "findwalls": "b" * 64}}, "sha256"),
        ({"commit": "99027ba"}, "commit"),
    ],
)
def test_a_record_of_other_code_or_another_gpu_is_refused(change, reason):
    record = verification_record(FINGERPRINT, checks())
    with pytest.raises(NotVerified, match=reason):
        require_verified(record, FINGERPRINT | change)


def test_a_record_with_a_difference_or_a_missing_input_is_refused():
    with pytest.raises(NotVerified, match="not bit-identical"):
        require_verified(verification_record(FINGERPRINT, checks(identical=False)), FINGERPRINT)
    # one city short of the agreed coverage: Napoli's Sky View Factor
    partial = [c for c in checks() if (c["city"], c["input"]) != ("NAPOLI", "sky_view_factor")]
    with pytest.raises(NotVerified, match="NAPOLI"):
        require_verified(verification_record(FINGERPRINT, partial), FINGERPRINT)


def test_the_cpu_is_refused_while_a_gpu_is_visible(monkeypatch):
    # GLIDE-SOL's create_patches and shadow (shadow.py:64, 232 at 4822883) put tensors on
    # CUDA whenever a GPU is visible, whatever their inputs' device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES="):
        require_usable_device("cpu")
    require_usable_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    require_usable_device("cpu")
