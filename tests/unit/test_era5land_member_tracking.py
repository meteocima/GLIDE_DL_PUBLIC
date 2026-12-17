"""One ensemble member trained end to end on CPU and read back from MLflow (issue #22)."""

import hashlib
from pathlib import Path

import lightning as L
import pytest
import torch
from mlflow import MlflowClient
from torch.utils.data import DataLoader, Dataset

from src.era5land.guards import MemberDiverged
from src.era5land.training import fit_member
from tests.unit.test_era5land_emulator import batch, frame  # noqa: F401  (fixture)

FIGURES = {"val_qq.png", "val_hourly.png", "val_reliability.png", "val_example_map.png"}


class Dies(Exception):
    pass


class Samples(Dataset):
    """The synthetic samples; with `die_after`, the run is killed on the access after the
    `die_after`-th."""

    def __init__(self, die_after=None, invalid_from=None):
        b = batch(b=4)
        self.samples = [{k: v[i] for k, v in b.items()} for i in range(4)]
        for s in self.samples[invalid_from or len(self.samples) :]:
            s["valid"] = torch.zeros_like(s["valid"])
        self.die_after, self.reads = die_after, 0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        self.reads += 1
        if self.die_after is not None and self.reads > self.die_after:
            raise Dies("killed")
        return self.samples[i]


class Drifting(Samples):
    """Validation samples whose reference jumps by +50 °C from the `from_pass`-th
    validation pass on (pass 0 is the sanity check), so the run's val/mae diverges."""

    def __init__(self, from_pass):
        super().__init__()
        self.from_pass = from_pass

    def __getitem__(self, i):
        late = self.reads // len(self.samples) >= self.from_pass
        sample = dict(super().__getitem__(i))
        if late:
            sample["target"] = sample["target"] + 50.0
        return sample


class Synthetic(L.LightningDataModule):
    def __init__(self, die_after=None, val=None, train=None):
        super().__init__()
        self.train, self.val = train or Samples(die_after), val or Samples()

    def train_dataloader(self):
        return DataLoader(self.train, batch_size=2)

    def val_dataloader(self):
        return DataLoader(self.val, batch_size=2)


def member_args(tmp):
    return {
        "variant": "fc",
        "frame": str(tmp / "frame.yaml"),
        "train_cities": ["TRENTO"],
        "train_years": [2018],
        "val_cities": ["TRENTO"],
        "val_years": [2018],
        "seed": 3,
        "epochs": 2,
        "lr": 3e-4,
        "devices": 1,
        "precision": "32",
        "model_channels": 16,
        "dropout": 0.0,
        "sde": False,
        "sigma_min": 0.01,
        "scale_head": "shared",
        "lambda_nll": 1.0,
        "patch": 32,
        "run_name": "smoke",
        "runs_root": str(tmp / "runs"),
    }


def fit(frame, tmp, datamodule, fit_kw=None, **overrides):  # noqa: F811
    frame.save(tmp / "frame.yaml")
    uri = f"sqlite:///{tmp / 'mlruns.db'}"
    try:
        fit_member(
            {**member_args(tmp), **overrides},
            frame,
            datamodule,
            tracking_uri=uri,
            artifact_location=str(tmp / "artifacts"),
            accelerator="cpu",
            model={"channel_mult": (1, 2), "num_res_blocks": 1},
            **(fit_kw or {}),
        )
    finally:
        client = MlflowClient(tracking_uri=uri)
        exp = client.get_experiment_by_name("era5land_emulator")
        (run,) = client.search_runs([exp.experiment_id])
    return client, run


@pytest.fixture(scope="module")
def member(frame, tmp_path_factory):  # noqa: F811
    tmp = tmp_path_factory.mktemp("member")
    client, run = fit(frame, tmp, Synthetic())
    return client, run, tmp


def test_the_run_is_named_after_the_member_and_records_its_provenance(member):
    client, run, tmp = member
    digest = hashlib.sha256((tmp / "frame.yaml").read_bytes()).hexdigest()
    assert run.info.run_name == "smoke_member3"
    assert run.data.params["split.train.cities"] == "TRENTO"
    assert run.data.params["arg.seed"] == "3"
    assert run.data.params["frame.sha256"] == digest
    assert len(run.data.params["git.commit"]) == 40
    assert run.data.params["train.lambda_nll"] == "1.0"


def test_the_members_scale_floor_comes_from_the_arguments(member):
    _, run, _ = member
    assert run.data.params["model.sigma_min"] == "0.01"


def test_the_members_optimizer_settings_are_recorded(member):
    _, run, _ = member
    params = run.data.params
    assert params["train.update_clipping"] == "True"
    assert params["train.betas"] == "0.9,0.99" and params["train.eps"] == "1e-08"


def test_every_training_step_logs_the_largest_update_rms(frame, tmp_path):  # noqa: F811
    # 2 epochs x 2 batches; at the first step û = g², so RMS_t = 1 on every tensor
    client, run = fit(frame, tmp_path, Synthetic(), fit_kw={"log_every_n_steps": 1})
    history = client.get_metric_history(run.info.run_id, "train/update_rms_max")
    assert len(history) == 4
    assert abs(min(history, key=lambda m: m.step).value - 1.0) < 1e-5


def test_between_two_writes_the_largest_update_rms_of_the_window_is_kept(frame, tmp_path):  # noqa: F811
    # batches alternate: one with valid pixels (RMS_t = 1 on every tensor at the first step,
    # û = g²) and one without (zero gradient, RMS_t = 0). Written every 2 steps, each window
    # holds one of each, so its largest is > 0; the value of a single step would be 0 on
    # every other write.
    client, run = fit(
        frame,
        tmp_path,
        Synthetic(train=Samples(invalid_from=2)),
        fit_kw={"log_every_n_steps": 2},
    )
    history = client.get_metric_history(run.info.run_id, "train/update_rms_max")
    assert len(history) == 2 and all(m.value > 0.5 for m in history)


def test_every_epoch_logs_its_validation_scores(member):
    client, run, _ = member
    for key in ("val/mae", "val/nll", "val/brier_38", "val/coverage_80"):
        assert len(client.get_metric_history(run.info.run_id, key)) == 2


def test_the_validation_figures_and_history_are_artifacts(member):
    client, run, _ = member
    names = {Path(a.path).name for a in client.list_artifacts(run.info.run_id, "validation")}
    assert names == FIGURES | {"val_metric_history.csv"}


def test_the_best_checkpoint_is_tagged_and_registered_as_staging(member):
    client, run, _ = member
    assert Path(run.data.tags["best_checkpoint"]).is_file()
    version = client.get_model_version_by_alias("era5land_emulator_smoke_member3", "staging")
    assert version.run_id == run.info.run_id


def test_a_run_killed_after_its_first_epoch_has_already_tagged_its_best_checkpoint(
    frame,  # noqa: F811
    tmp_path,
):
    # 4 reads = the first training epoch; the fifth, in epoch 2, kills the run
    with pytest.raises(Dies):
        fit(frame, tmp_path, Synthetic(die_after=4))
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlruns.db'}")
    (run,) = client.search_runs([client.get_experiment_by_name("era5land_emulator").experiment_id])
    best = Path(run.data.tags["best_checkpoint"])
    assert best.is_file() and best.name.startswith("epoch=0")


def test_a_diverging_run_stops_fails_and_is_not_registered(frame, tmp_path):  # noqa: F811
    # epochs 0-1 score the true reference, epochs 2-3 one 50 °C off: stop after epoch 3,
    # and fail loudly so a launcher does not count it as a member
    with pytest.raises(MemberDiverged):
        fit(frame, tmp_path, Synthetic(val=Drifting(from_pass=3)), epochs=8)
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlruns.db'}")
    (run,) = client.search_runs([client.get_experiment_by_name("era5land_emulator").experiment_id])
    assert len(client.get_metric_history(run.info.run_id, "val/mae")) == 4
    assert run.info.status == "FAILED" and "diverged" in run.data.tags
    assert client.search_registered_models() == []
    # the stopping epoch is kept: 4 epochs x 2 batches
    last = tmp_path / "runs" / "smoke" / "member_3" / "checkpoints" / "last.ckpt"
    assert torch.load(last, map_location="cpu", weights_only=False)["global_step"] == 8


def test_a_run_killed_mid_training_keeps_its_last_epoch_even_without_a_new_best(
    frame,  # noqa: F811
    tmp_path,
):
    # lr 0: val/nll never improves after the first top-3 fill (epochs 0-2), so epoch 3 is
    # no top-k save; the run is killed on the first read of epoch 4 (4 epochs x 4 reads).
    # A last.ckpt written only with a top-k save holds step 6 (epoch 2); one written only
    # at the end of training (ens_fc_v2, 2026-11-04) does not exist at all.
    with pytest.raises(Dies):
        fit(frame, tmp_path, Synthetic(die_after=16), epochs=8, lr=0.0)
    last = tmp_path / "runs" / "smoke" / "member_3" / "checkpoints" / "last.ckpt"
    assert torch.load(last, map_location="cpu", weights_only=False)["global_step"] == 8


def test_artifacts_go_to_the_given_root_not_the_working_directory(member):
    client, run, tmp = member
    assert run.info.artifact_uri.startswith(str(tmp / "artifacts"))


def test_the_scale_head_and_the_nll_weight_come_from_the_arguments(frame, tmp_path):  # noqa: F811
    """Issue #57 arms: a separate scale head and λ_nll reach the module and MLflow."""
    _, run = fit(frame, tmp_path, Synthetic(), scale_head="separate", lambda_nll=0.1, epochs=1)
    assert run.data.params["model.scale_head"] == "separate"
    assert run.data.params["train.lambda_nll"] == "0.1"
    (ckpt,) = (tmp_path / "runs/smoke/member_3/checkpoints").glob("last.ckpt")
    hparams = torch.load(ckpt, map_location="cpu", weights_only=False)["hyper_parameters"]
    assert hparams["model"]["scale_head"] == "separate" and hparams["lambda_nll"] == 0.1


@pytest.mark.parametrize(
    "overrides, recorded",
    [
        ({"sde_unet": True, "g_free": True}, {"model.sde_unet": "True", "model.g_floor": "False"}),
        ({"concrete_dropout": True}, {"model.concrete_dropout": "True"}),
    ],
)
def test_a_second_round_arm_trains_end_to_end_and_its_best_checkpoint_reloads(
    frame,  # noqa: F811
    tmp_path,
    overrides,
    recorded,
):
    """ADR 0017, 2026-11-26: the SDE U-Net optimizes by hand (no Trainer clipping), the
    concrete arm adds its regulariser; both record their switches and reload as members."""
    from src.era5land.training import EmulatorModule

    client, run = fit(frame, tmp_path, Synthetic(), **overrides)
    assert run.info.status == "FINISHED"
    for key, value in recorded.items():
        assert run.data.params[key] == value
    best = run.data.tags["best_checkpoint"]
    module = EmulatorModule.load_from_checkpoint(best, map_location="cpu")
    assert all(
        module.hparams.model[k.removeprefix("model.")] == (v == "True") for k, v in recorded.items()
    )


def test_the_sde_unet_refuses_more_than_one_device(frame, tmp_path):  # noqa: F811
    """Its two backward passes per batch are not shown to work under DDP (2026-11-26)."""
    args = {**member_args(tmp_path), "sde_unet": True, "devices": 2}
    with pytest.raises(ValueError, match="devices"):
        fit_member(args, frame, Synthetic(), tracking_uri=f"sqlite:///{tmp_path / 'm.db'}")
