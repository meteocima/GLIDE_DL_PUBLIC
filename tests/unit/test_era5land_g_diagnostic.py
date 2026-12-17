"""The g diagnostic of the SDE U-Net arm (ADR 0017, amendment of 2026-11-11, "Diagnostic on
g"; issue #56 step 4): mean g per encoder level, per patch, pooled by city."""

import pytest
import torch

from src.era5land.sde_unet import mean_g_per_sample


def test_mean_g_per_sample_averages_each_level_over_channels_and_pixels():
    level0 = torch.stack([torch.full((2, 4, 4), 0.5), torch.full((2, 4, 4), 1.0)])
    level1 = torch.zeros(2, 3, 2, 2)
    level1[0, 0] = 1.0  # one channel of four pixels out of 3 x 2 x 2 = 12 values
    out = mean_g_per_sample([level0, level1])
    assert out.shape == (2, 2)
    torch.testing.assert_close(out, torch.tensor([[0.5, 1.0], [1 / 3, 0.0]]))


def test_the_registered_reading_pools_patches_and_holds_within_the_margin_per_level():
    from src.era5land.g_diagnostic import GLevels, registered_reading

    train, held = GLevels(), GLevels()
    # [levels, patches]: two training patches, sun up for the first only
    train.add(["NAPOLI", "TRENTO"], [10.0, -5.0], torch.tensor([[0.50, 0.50], [0.50, 0.70]]))
    held.add(["ROMA"], [20.0], torch.tensor([[0.52], [0.80]]))
    reading = registered_reading(train, held, margin=0.05)

    every = reading["all"]
    assert every["train"] == pytest.approx([0.5, 0.6]) and every["held"] == pytest.approx(
        [0.52, 0.8]
    )
    assert every["holds_per_level"] == [True, False] and every["holds"] is False
    assert every["cities"]["TRENTO"]["mean"] == pytest.approx([0.5, 0.7])
    assert every["cities"]["TRENTO"]["patches"] == 1
    day = reading["daytime"]  # Trento's patch is at night
    assert day["train"] == pytest.approx([0.5, 0.5]) and day["holds"] is False
    assert day["holds_per_level"] == [True, False]


def test_an_sde_loco_member_is_read_against_its_own_seen_cities():
    """ADR 0017 note of 2026-12-04, reading (a): the baseline is the member's four seen
    cities, and its left-out city is read on its own; other SDE U-Nets use every training
    city as before."""
    from src.era5land.g_diagnostic import populations

    member = {"city": "BOLOGNA", "seen": ["NAPOLI", "PALERMO", "TRENTO", "VENEZIA"]}
    assert populations(member) == {
        "train": ["NAPOLI", "PALERMO", "TRENTO", "VENEZIA"],
        "novel": ["BOLOGNA"],
    }
    assert populations(None) == {"train": None, "novel": None}


def test_sde_loco_sees_novelty_when_g_rises_by_the_margin_at_some_level():
    """Reading (a) of the ADR 0017 note of 2026-12-04: g on the held-out (or left-out)
    cities exceeds g on the member's seen cities by at least 0.05 at one or more levels."""
    from src.era5land.g_diagnostic import GLevels, novelty_reading

    seen, held = GLevels(), GLevels()
    seen.add(["NAPOLI"], [10.0], torch.tensor([[0.10], [0.20]]))
    held.add(["ROMA"], [10.0], torch.tensor([[0.12], [0.30]]))
    out = novelty_reading(seen, held, margin=0.05)
    assert out["all"]["difference"] == pytest.approx([0.02, 0.10])
    assert out["all"]["exceeds_per_level"] == [False, True] and out["all"]["sees_novelty"] is True
    flat = GLevels()
    flat.add(["ROMA"], [10.0], torch.tensor([[0.12], [0.22]]))
    assert novelty_reading(seen, flat, margin=0.05)["all"]["sees_novelty"] is False
