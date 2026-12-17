"""Family 2 of the SDE U-Net's perturbed inputs (ADR 0017, amendment of 2026-11-26)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.era5land.forcing import conditioning_names
from src.era5land.frame import Frame
from src.era5land.perturbations import FAMILY2_K, Family2

FRAME = Path(__file__).parents[2] / "configs" / "norm_stats" / "era5land_frame_v2.yaml"
NAMES = conditioning_names()
# Raw shifts at k = 2.07 on frame v2, from docs/research/issue56_perturbations/calibrate_k.txt
SHIFT = {
    "t2m_c": 10.211,
    "rh": 34.223,
    "rc_wind_speed": 3.248,
    "lwdown": 60.293,
    "uhi_cycle": 2.360,
}
LAGS = ("-3h", "-2h", "-1h", "+0h")


@pytest.fixture(scope="module")
def family():
    return Family2(Frame.load(FRAME))


def row(**values):
    x = {n: 1.0 for n in NAMES}
    for lag in LAGS:
        x |= {f"t2m_c_{lag}": 25.0, f"rh_{lag}": 50.0, f"rc_wind_speed_{lag}": 5.0}
        x |= {f"lwdown_{lag}": 350.0, f"uhi_cycle_{lag}": 0.5, f"swdown_{lag}": 600.0}
    x["t2m_day_mean_c"] = 22.0
    x |= values
    return torch.tensor([[x[n] for n in NAMES]], dtype=torch.float32)


def col(name):
    return NAMES.index(name)


def test_k_is_the_registered_value():
    assert FAMILY2_K == 2.07


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_every_lag_of_the_five_series_and_the_day_mean_move_by_the_recorded_shift(family, sign):
    x = row()
    out = family(x, torch.tensor([sign]))
    for series, shift in SHIFT.items():
        for lag in LAGS:
            j = col(f"{series}_{lag}")
            assert float(out[0, j] - x[0, j]) == pytest.approx(sign * shift, abs=5e-4)
    j = col("t2m_day_mean_c")
    assert float(out[0, j] - x[0, j]) == pytest.approx(sign * SHIFT["t2m_c"], abs=5e-4)


def test_shortwave_pressure_wind_direction_sun_and_day_terms_are_left_alone(family):
    x = row()
    out = family(x, torch.tensor([1.0]))
    moved = {f"{s}_{lag}" for s in SHIFT for lag in LAGS} | {"t2m_day_mean_c"}
    still = [col(n) for n in NAMES if n not in moved]
    assert torch.equal(out[0, still], x[0, still])


def test_relative_humidity_wind_and_longwave_are_clipped_to_their_physical_range(family):
    lag = "+0h"
    up = family(row(**{f"rh_{lag}": 90.0}), torch.tensor([1.0]))
    down = family(
        row(**{f"rh_{lag}": 10.0, f"rc_wind_speed_{lag}": 1.0, f"lwdown_{lag}": 20.0}),
        torch.tensor([-1.0]),
    )
    assert float(up[0, col(f"rh_{lag}")]) == 100.0
    assert float(down[0, col(f"rh_{lag}")]) == 0.0
    assert float(down[0, col(f"rc_wind_speed_{lag}")]) == 0.0
    assert float(down[0, col(f"lwdown_{lag}")]) == 0.0


def test_one_sign_per_sample_and_the_input_is_not_modified(family):
    x = torch.cat([row(), row()])
    before = x.clone()
    out = family(x, torch.tensor([1.0, -1.0]))
    j = col("t2m_c_+0h")
    assert float(out[0, j] - x[0, j]) > 0 > float(out[1, j] - x[1, j])
    assert torch.equal(x, before)


def test_drawn_signs_are_plus_or_minus_one_and_reproducible(family):
    a = family.draw_signs(1000, torch.Generator().manual_seed(3))
    b = family.draw_signs(1000, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)
    assert set(np.unique(a.numpy())) == {-1.0, 1.0}
    assert 0.4 < float((a > 0).float().mean()) < 0.6


def test_a_frame_without_the_series_is_refused():
    frame = Frame.load(FRAME)
    d = frame.to_dict()
    d["conditioning_names"] = [n.replace("uhi_cycle", "uhi") for n in d["conditioning_names"]]
    renamed = Frame.from_dict(d)
    with pytest.raises(ValueError, match="uhi_cycle"):
        Family2(renamed)
