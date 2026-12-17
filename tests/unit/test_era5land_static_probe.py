"""The static-sensitivity probe (issue #62): spatially correlated noise on the static
channels, and the emulator's predictive samples under it."""

from pathlib import Path

import pytest
import torch

from src.era5land.frame import Frame
from src.era5land.static_probe import correlated_field

FRAME = Path(__file__).parents[2] / "configs" / "norm_stats" / "era5land_frame_v2.yaml"


def lag_correlation(field, lag):
    a, b = field[..., :, :-lag].flatten(), field[..., :, lag:].flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def test_the_field_has_unit_variance_and_is_correlated_over_its_length():
    g = torch.Generator().manual_seed(0)
    field = correlated_field((64, 128, 128), length=16, generator=g)
    assert field.shape == (64, 128, 128)
    assert float(field.std()) == pytest.approx(1.0, abs=0.05)
    assert float(field.mean()) == pytest.approx(0.0, abs=0.05)
    assert lag_correlation(field, 4) > 0.8  # white noise would give ~0
    assert lag_correlation(field, 64) < 0.2


def test_the_field_is_a_function_of_the_generator():
    a = correlated_field((2, 32, 32), 8, torch.Generator().manual_seed(1))
    b = correlated_field((2, 32, 32), 8, torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


@pytest.fixture(scope="module")
def frame():
    return Frame.load(FRAME)


def raw_static(frame, b=4, p=64):
    """A raw static batch in `load_statics` order: buildings on the left half, a tree on
    the top rows, walls on one column, open ground elsewhere."""
    names = frame.raw_static_names
    x = torch.zeros(b, len(names), p, p)
    i = {n: k for k, n in enumerate(names)}
    x[:, i["dem"]] = 100.0
    x[:, i["building_dsm"]] = 100.0
    x[:, i["building_dsm"], :, : p // 2] = 115.0
    x[:, i["trees"], :8] = 6.0
    x[:, i["walls"], :, p // 2] = 15.0
    x[:, i["landuse_1"]] = 1.0
    for n in names:
        if n.startswith("windcoeff"):
            x[:, i[n]] = 0.7
    x[:, i["hgt_minus_dem"]] = 40.0
    return x


def test_terrain_noise_moves_only_terrain_channels_by_the_amplitude_in_frame_units(frame):
    from src.era5land.frame import FrameEncoder
    from src.era5land.static_probe import StaticNoise

    noise = StaticNoise(frame, "terrain", amplitude=0.25, length=8)
    x = raw_static(frame)
    y = noise(x, torch.Generator().manual_seed(0))
    assert not torch.equal(x, y)  # the input is not modified in place
    names = frame.raw_static_names
    moved = {n for k, n in enumerate(names) if not torch.equal(x[:, k], y[:, k])}
    assert moved == {"hgt_minus_dem"} | {n for n in names if n.startswith("windcoeff")}
    encoder = FrameEncoder(frame)
    cond = torch.zeros(len(x), len(frame.conditioning_names))
    dx = encoder(y, cond)[0] - encoder(x, cond)[0]
    h = frame.static_names.index("hgt_minus_dem")
    assert float(dx[:, h].std()) == pytest.approx(0.25, rel=0.15)
    # the twelve wind coefficients share one field: their encoded shifts are proportional
    w0, w1 = frame.static_names.index("windcoeff_000"), frame.static_names.index("windcoeff_090")
    ratio = (dx[:, w0] / dx[:, w1]).flatten()
    assert float(ratio.std()) < 1e-3


def test_morphology_noise_changes_only_where_the_object_exists_and_stays_physical(frame):
    from src.era5land.static_probe import StaticNoise

    noise = StaticNoise(frame, "morphology", amplitude=0.25, length=8)
    x = raw_static(frame)
    y = noise(x, torch.Generator().manual_seed(0))
    i = {n: k for k, n in enumerate(frame.raw_static_names)}
    height = y[:, i["building_dsm"]] - y[:, i["dem"]]
    open_ground = x[:, i["building_dsm"]] == x[:, i["dem"]]
    assert torch.equal(height[open_ground], torch.zeros_like(height[open_ground]))
    assert not torch.equal(height[~open_ground], (x[:, i["building_dsm"]] - 100.0)[~open_ground])
    assert float(height.min()) >= 0.0 and float(y[:, i["trees"]].min()) >= 0.0
    no_tree = x[:, i["trees"]] == 0
    assert torch.equal(y[:, i["trees"]][no_tree], x[:, i["trees"]][no_tree])
    assert torch.equal(y[:, i["hgt_minus_dem"]], x[:, i["hgt_minus_dem"]])
    assert torch.equal(y[:, i["dem"]], x[:, i["dem"]])


def probe_batch(frame, b=2, p=32):
    from src.era5land.emulator import SHADOW_CHANNELS

    g = torch.Generator().manual_seed(3)
    return {
        "static": raw_static(frame, b, p),
        "conditioning": 20 + 5 * torch.randn(b, len(frame.conditioning_names), generator=g),
        "svf": torch.rand(b, 1, p, p, generator=g),
        "shadow": torch.randint(0, 2, (b, SHADOW_CHANNELS, p, p), generator=g).float(),
    }


def small_emulator(frame):
    from src.era5land.emulator import Emulator

    torch.manual_seed(0)
    model = Emulator(frame, model_channels=16, channel_mult=(1, 2), num_res_blocks=1)
    # the median head starts at zero: give it weights so the statics reach the median
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return model.eval()


def test_without_noise_every_probe_sample_is_the_plain_forward(frame):
    from src.era5land.static_probe import StaticNoise, static_probe_samples

    model, batch = small_emulator(frame), probe_batch(frame)
    noise = StaticNoise(frame, "terrain", amplitude=0.0, length=8)
    with torch.no_grad():
        plain = model(batch)
        out = static_probe_samples(model, batch, noise, 3, torch.Generator().manual_seed(0))
    assert out["median"].shape == (3, *plain["median"].shape)
    assert out["nu"].shape == (3,)
    for k in range(3):
        torch.testing.assert_close(out["median"][k], plain["median"])
        torch.testing.assert_close(out["sigma"][k], plain["sigma"])


def test_with_noise_the_samples_differ_and_the_batch_is_untouched(frame):
    from src.era5land.static_probe import StaticNoise, static_probe_samples

    model, batch = small_emulator(frame), probe_batch(frame)
    before = batch["static"].clone()
    noise = StaticNoise(frame, "terrain", amplitude=0.25, length=8)
    with torch.no_grad():
        out = static_probe_samples(model, batch, noise, 3, torch.Generator().manual_seed(0))
    assert not torch.allclose(out["median"][0], out["median"][1])
    assert torch.equal(batch["static"], before)


def test_a_strided_sample_reaches_every_hour_and_patch_slot():
    """The evaluation sample is laid out as hour·k + slot (k = 4, 24 hours a day), so a
    plain range(0, n, 16) would keep slot 0 at 00, 04, ... 20 UTC only. The subsample is
    random, reproducible from the seed, sorted, and one in `stride`."""
    from src.era5land.evaluation import subsample

    n = 30 * 24 * 4
    kept = subsample(n, 16, seed=0)
    assert kept == sorted(set(kept)) and len(kept) == n // 16
    assert {i % 4 for i in kept} == {0, 1, 2, 3}
    assert {(i // 4) % 24 for i in kept} == set(range(24))
    assert kept == subsample(n, 16, seed=0) and kept != subsample(n, 16, seed=1)
