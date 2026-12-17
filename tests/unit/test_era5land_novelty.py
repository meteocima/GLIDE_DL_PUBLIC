"""g's target in the SDE-LOCO arm (#62, ADR 0017 note of 2026-12-04): 0 on the seen cities,
and on the left-out city the pixel's static distance from the seen cities, mapped linearly
from 0 at their 50th percentile to 1 at their 99.9th."""

import numpy as np
import pytest
import torch

from src.era5land.evaluation import TrainingDistance
from src.era5land.novelty import NoveltyTarget, fit_novelty_target


def identity_distance(features):
    d = TrainingDistance()
    d.mean, d.precision = np.zeros(features), np.eye(features)
    return d


def test_the_target_rises_linearly_between_the_two_quantiles_and_is_clipped():
    target = NoveltyTarget.from_distance(identity_distance(2), lo=1.0, hi=3.0)
    # pixels at distance 0.5, 1, 2, 3, 5 from the origin, along the first feature
    x = torch.zeros(1, 2, 1, 5)
    x[0, 0, 0] = torch.tensor([0.5, 1.0, 2.0, 3.0, 5.0])
    out = target(x)
    assert out.shape == (1, 1, 1, 5)
    torch.testing.assert_close(out[0, 0, 0], torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]))


def test_the_target_is_the_mahalanobis_distance_of_the_fitted_rows():
    d = TrainingDistance()
    d.mean, d.precision = np.array([1.0, -1.0]), np.diag([4.0, 1.0])
    target = NoveltyTarget.from_distance(d, lo=0.0, hi=10.0)
    x = torch.tensor([2.0, 2.0]).reshape(1, 2, 1, 1)  # (1, 3) from the mean: sqrt(4 + 9)
    assert float(target(x)) == pytest.approx(13**0.5 / 10, rel=1e-5)


def test_the_quantiles_come_from_the_seen_cities_rows():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(20000, 3))
    target = fit_novelty_target(rows)
    distances = TrainingDistance().fit(rows)(rows)
    assert float(target.lo) == pytest.approx(np.quantile(distances, 0.5))
    assert float(target.hi) == pytest.approx(np.quantile(distances, 0.999))


def test_the_target_is_averaged_down_to_each_levels_resolution():
    from src.era5land.novelty import level_target

    target = torch.zeros(1, 1, 4, 4)
    target[0, 0, :2, :2] = 1.0  # the top-left quarter is novel
    target[0, 0, 2:, 2:] = 0.5
    down = level_target(target, (2, 2))
    torch.testing.assert_close(down[0, 0], torch.tensor([[1.0, 0.0], [0.0, 0.5]]))


def test_g_is_scored_against_zero_on_the_seen_cities_and_the_target_on_the_left_out_one():
    from src.era5land.novelty import novelty_bce

    target = torch.zeros(2, 1, 4, 4)
    target[:, :, :, 2:] = 1.0
    channels = 3

    def logits(per_pixel):  # two levels, every channel the same per pixel
        return [
            per_pixel.expand(-1, channels, -1, -1),
            level_from(per_pixel),
        ]

    def level_from(x):
        return torch.nn.functional.avg_pool2d(x, 2).expand(-1, channels, -1, -1)

    right_seen = logits(torch.full((2, 1, 4, 4), -30.0))
    right_novel = logits((target * 2 - 1) * 30)
    good = novelty_bce(right_seen, right_novel, target)
    assert float(good["loss"]) < 1e-6
    wrong = novelty_bce(right_novel, right_seen, target)  # seen marked novel and vice versa
    assert float(wrong["bce_seen"]) > 1 and float(wrong["bce_novel"]) > 1
    assert float(wrong["loss"]) == pytest.approx(
        float(wrong["bce_seen"] + wrong["bce_novel"]), rel=1e-6
    )


def test_the_target_is_exact_under_bf16_autocast_with_an_ill_conditioned_precision():
    """The static precision is badly conditioned (condition number ~2e7 on the real distance
    model): a bf16 or TF32 quadratic form cancels into noise. The target is computed in
    float64 whatever the surrounding autocast."""
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    precision = q @ np.diag([4e5, 1e3, 10, 1, 0.1, 0.02]) @ q.T
    d = TrainingDistance()
    d.mean, d.precision = rng.normal(size=6), precision
    x = rng.normal(size=(2, 6, 4, 4)) * 0.01 + d.mean[None, :, None, None]
    rows = x.transpose(0, 2, 3, 1).reshape(-1, 6)
    reference = d(rows)
    lo, hi = np.quantile(reference, [0.2, 0.9])
    expected = np.clip((reference - lo) / (hi - lo), 0, 1).reshape(2, 4, 4)
    target = NoveltyTarget.from_distance(d, lo, hi)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = target(torch.tensor(x, dtype=torch.float32))
    assert out.dtype == torch.float32
    np.testing.assert_allclose(out[:, 0].numpy(), expected, atol=1e-4)
