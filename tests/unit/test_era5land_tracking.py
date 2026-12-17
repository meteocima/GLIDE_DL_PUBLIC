"""MLflow tracking of one emulator member (issue #22): what a run records."""

from src.era5land.tracking import run_params


def args(**overrides):
    a = {
        "variant": "fc",
        "frame": "/nonexistent/frame.yaml",
        "train_cities": None,
        "train_years": None,
        "val_cities": None,
        "val_years": None,
        "seed": 2,
        "epochs": 50,
        "lr": 3e-4,
        "devices": 4,
        "run_name": "v1",
    }
    a.update(overrides)
    return a


def test_without_overrides_the_protocol_split_is_recorded():
    p = run_params(args(), commit="abc1234", dirty=False, frame_sha256="f" * 64)
    # ADR 0012: train Napoli/Palermo/Bologna/Trento/Venezia-Mestre, 2013-2020; val 2021
    assert p["split.train.cities"] == "BOLOGNA,NAPOLI,PALERMO,TRENTO,VENEZIA"
    assert p["split.train.years"] == "2013-2020"
    assert p["split.val.years"] == "2021"


def test_arguments_commit_and_frame_digest_are_recorded():
    p = run_params(args(), commit="abc1234", dirty=True, frame_sha256="f" * 64)
    assert p["arg.seed"] == 2 and p["arg.devices"] == 4 and p["arg.variant"] == "fc"
    assert p["git.commit"] == "abc1234" and p["git.dirty"] is True
    assert p["frame.sha256"] == "f" * 64


def test_an_override_is_recorded_as_resolved():
    p = run_params(
        args(train_cities=["Trento"], train_years=[2018], val_cities=["trento"], val_years=[2018]),
        commit="abc1234",
        dirty=False,
        frame_sha256="f" * 64,
    )
    assert p["split.train.cities"] == "TRENTO" and p["split.train.years"] == "2018"
    assert p["arg.train_cities"] == "Trento"  # as typed, beside the resolved split


def test_the_training_hyperparameters_and_the_frame_provenance_are_recorded():
    p = run_params(
        args(),
        commit="abc1234",
        dirty=False,
        frame_sha256="f" * 64,
        training={"weight_decay": 1e-4, "lambda_nll": 1.0, "calibration_fraction": 0.02},
        frame_provenance={"variant": "fc", "training_cities": ["NAPOLI", "TRENTO"]},
    )
    assert p["train.weight_decay"] == 1e-4 and p["train.calibration_fraction"] == 0.02
    assert p["frame.variant"] == "fc" and p["frame.training_cities"] == "NAPOLI,TRENTO"
