"""`scripts/train_emulator.py`'s arguments (issue #57: the scale-head and λ_nll arms)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "train_emulator", Path(__file__).parents[2] / "scripts/train_emulator.py"
)
train_emulator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_emulator)


def test_by_default_a_member_shares_its_output_layer_and_weighs_the_nll_one_tenth():
    """Issue #57 step 5 (user, 2026-11-21): ens_fc_v5's recipe is the default."""
    args = train_emulator.parse_args(["--run-name", "r"])
    assert args.scale_head == "shared" and args.lambda_nll == 0.1


def test_the_issue_57_arms_are_command_line_options():
    args = train_emulator.parse_args(
        ["--run-name", "r", "--scale-head", "separate", "--lambda-nll", "0.1"]
    )
    assert args.scale_head == "separate" and args.lambda_nll == 0.1


def test_the_second_round_arms_are_command_line_options_off_by_default():
    """ADR 0017, amendment and clarification of 2026-11-26."""
    off = train_emulator.parse_args(["--run-name", "r"])
    assert (off.concrete_dropout, off.sde_unet, off.g_free) == (False, False, False)
    concrete = train_emulator.parse_args(["--run-name", "r", "--concrete-dropout"])
    assert concrete.concrete_dropout
    free = train_emulator.parse_args(["--run-name", "r", "--sde-unet", "--g-free"])
    assert free.sde_unet and free.g_free


SDE_LOCO = ["--run-name", "r", "--sde-unet", "--g-free", "--novelty-target", "t.json"]
SEEN = ["--train-cities", "NAPOLI", "PALERMO", "TRENTO", "VENEZIA"]


def test_sde_loco_leaves_one_training_city_out_of_f_and_names_it():
    """#62 (ADR 0017 note of 2026-12-04): the left-out city is a training city F does not
    train on; the arm needs the free SDE U-Net and g's target."""
    args = train_emulator.parse_args([*SDE_LOCO, *SEEN, "--novelty-city", "BOLOGNA"])
    assert args.novelty_city == "BOLOGNA"


def test_sde_loco_refuses_a_left_out_city_that_is_held_out_or_trained_on():
    import pytest

    for bad in (
        [*SDE_LOCO, *SEEN, "--novelty-city", "ROMA"],  # held out: never read in training
        [*SDE_LOCO, *SEEN, "--novelty-city", "NAPOLI"],  # F trains on it
        [*SDE_LOCO, "--novelty-city", "BOLOGNA"],  # no --train-cities: all five, Bologna too
        ["--run-name", "r", "--sde-unet", "--novelty-target", "t.json", *SEEN,
         "--novelty-city", "BOLOGNA"],  # g with its floor
        ["--run-name", "r", "--sde-unet", "--g-free", *SEEN, "--novelty-city", "BOLOGNA"],
    ):  # fmt: skip
        with pytest.raises(SystemExit):
            train_emulator.parse_args(bad)


def test_sde_loco_validates_f_on_its_seen_cities_alone():
    """F's checkpoint is selected on its four seen cities (ADR 0017 note of 2026-12-04):
    without --val-cities they default to the seen cities, and a left-out city among them
    is refused."""
    import pytest

    args = train_emulator.parse_args([*SDE_LOCO, *SEEN, "--novelty-city", "BOLOGNA"])
    assert sorted(args.val_cities) == ["NAPOLI", "PALERMO", "TRENTO", "VENEZIA"]
    with pytest.raises(SystemExit):
        train_emulator.parse_args(
            [*SDE_LOCO, *SEEN, "--novelty-city", "BOLOGNA", "--val-cities", "BOLOGNA", "TRENTO"]
        )
    with pytest.raises(SystemExit):  # a held-out city: refused, not a traceback
        train_emulator.parse_args(
            [*SDE_LOCO, *SEEN, "--novelty-city", "BOLOGNA", "--val-cities", "ROMA"]
        )
