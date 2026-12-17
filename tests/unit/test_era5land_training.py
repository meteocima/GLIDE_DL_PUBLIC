import numpy as np
import pytest
import torch

from src.era5land.training import EmulatorModule
from tests.unit.test_era5land_emulator import batch, frame  # noqa: F401  (fixture)


def module(frame):  # noqa: F811
    return EmulatorModule(
        frame,
        model={"model_channels": 16, "channel_mult": (1, 2), "num_res_blocks": 1, "patch": 32},
    )


def test_a_training_step_returns_a_finite_loss(frame):  # noqa: F811
    m = module(frame)
    loss = m.training_step(batch(), 0)
    assert torch.isfinite(loss) and loss.requires_grad


def test_validation_scores_the_median_and_the_exceedance_on_valid_pixels(frame):  # noqa: F811
    m = module(frame)
    m.on_validation_epoch_start()
    b = batch()
    m.validation_step(b, 0)
    scores = m.validation_scores()
    out = m.model(b)
    valid = b["valid"].bool()
    expected_mae = (out["median"] - torch.nan_to_num(b["target"]))[valid].abs().mean().item()
    assert np.isclose(scores["mae"], expected_mae, rtol=1e-4)
    assert set(scores) >= {"mae", "rmse", "bias", "nll", "sigma_mean", "coverage_80", "nu"}
    for t in (9, 26, 32, 38, 46):
        assert 0.0 <= scores[f"brier_{t}"] <= 1.0 and 0.0 <= scores[f"marggap_{t}"] <= 1.0
    assert 0.0 <= scores["coverage_80"] <= 1.0


def test_the_frame_and_the_shape_are_in_the_checkpoint(frame):  # noqa: F811
    state = module(frame).state_dict()
    assert any(k.endswith("encoder.static_mean") for k in state)
    assert any(k.endswith("raw_nu") for k in state)


def test_the_checkpoint_hyperparameters_alone_rebuild_the_model(frame):  # noqa: F811
    m = module(frame)
    rebuilt = EmulatorModule(**m.hparams)
    rebuilt.load_state_dict(m.state_dict())
    assert rebuilt.hparams.model["utci_offset"] == 20.0  # defaults recorded, not implied
    b = batch()
    torch.testing.assert_close(rebuilt.model(b)["sigma"], m.model(b)["sigma"])


def test_an_sde_member_trains_and_rebuilds_from_its_checkpoint(frame):  # noqa: F811
    m = EmulatorModule(
        frame,
        model={
            "model_channels": 16,
            "channel_mult": (1, 2),
            "num_res_blocks": 1,
            "patch": 32,
            "sde": True,
        },
    )
    assert torch.isfinite(m.training_step(batch(), 0))
    rebuilt = EmulatorModule(**m.hparams)
    rebuilt.load_state_dict(m.state_dict())
    assert rebuilt.hparams.model["sde"] is True


class FixedPrediction(torch.nn.Module):
    """Median 25 °C, scale 1 °C, ν = 5 everywhere: expected values can be written by hand."""

    nu = torch.tensor(5.0)

    def forward(self, batch):
        shape = batch["target"].shape
        return {
            "median": torch.full(shape, 25.0),
            "sigma": torch.ones(shape),
            "nu": torch.tensor(5.0),
        }


def known_batch(targets, hours, size=4):
    """One sample per (target, hour): every pixel valid and equal to its target."""
    target = torch.stack([torch.full((1, size, size), float(t)) for t in targets])
    return {
        "target": target,
        "valid": torch.ones_like(target, dtype=torch.bool),
        "time": [f"2021-07-01T{h:02d}:00:00" for h in hours],
    }


def validated(frame, *batches):  # noqa: F811
    m = module(frame)
    m.hparams.calibration_fraction = 1.0
    m.model = FixedPrediction()
    m.on_validation_epoch_start()
    for i, b in enumerate(batches):
        m.validation_step(b, i)
    return m.validation_diagnostics()


def test_the_hourly_profile_has_the_error_and_scale_of_each_utc_hour(frame):  # noqa: F811
    d = validated(frame, known_batch(targets=[27.0, 24.0], hours=[6, 12]))["hourly"]
    assert d["mae"][6] == 2.0 and d["bias"][6] == -2.0
    assert d["mae"][12] == 1.0 and d["bias"][12] == 1.0
    assert d["sigma_mean"][6] == 1.0 and d["n"][6] == 16
    assert np.isnan(d["mae"][0]) and d["n"][0] == 0  # an hour never seen is missing, not zero


def test_the_qq_pairs_the_standardized_residuals_with_the_fitted_student_t(frame):  # noqa: F811
    # z = (target − 25) / 1 is −2, −1, 1, 2 on a quarter of the pixels each
    qq = validated(frame, known_batch(targets=[23.0, 24.0, 26.0, 27.0], hours=[12] * 4))["qq"]
    p = list(qq["probability"])
    assert abs(qq["empirical"][p.index(0.1)] - (-2.0)) <= 0.05
    assert abs(qq["empirical"][p.index(0.9)] - 2.0) <= 0.05
    assert abs(qq["theoretical"][p.index(0.9)] - 1.4759) < 1e-3  # t_5 quantile, tables
    assert qq["theoretical"][p.index(0.5)] == 0.0


def test_reliability_bins_the_predicted_probability_against_the_reference_frequency(frame):  # noqa: F811
    # P(Y > 26 | median 25, σ 1, ν 5) = 0.1816 everywhere; half the pixels exceed 26
    rel = validated(frame, known_batch(targets=[27.0, 24.0], hours=[12, 12]))["reliability"]
    assert set(rel) == {26, 32, 38}
    r = rel[26]
    assert r["count"][1] == 32 and r["count"].sum() == 32  # all in the [0.1, 0.2) bin
    assert abs(r["predicted"][1] - 0.1816) < 1e-4
    assert r["reference"][1] == 0.5
    assert np.isnan(r["reference"][5])  # an empty bin is missing, not zero


def test_the_example_map_is_the_first_validation_patch_every_epoch(frame):  # noqa: F811
    first = known_batch(targets=[27.0, 24.0], hours=[12, 13])
    first["valid"][0, 0, 0, 0] = False
    later = known_batch(targets=[30.0], hours=[6])
    ex = validated(frame, first, later)["example"]
    assert ex["time"] == "2021-07-01T12:00:00"
    assert ex["median"].shape == (4, 4) and ex["median"][1, 1] == 25.0
    assert ex["sigma"][1, 1] == 1.0 and ex["error"][1, 1] == -2.0  # median − reference
    assert np.isnan(ex["error"][0, 0])  # no reference on an invalid pixel


def test_a_rank_without_valid_pixels_still_reports_the_models_nu(frame):  # noqa: F811
    from scipy.stats import t as student_t

    m = module(frame)
    b = batch()
    b["valid"][:] = False
    m.on_validation_epoch_start()
    m.validation_step(b, 0)
    nu = m.model(b)["nu"].item()
    assert np.isclose(m.validation_scores()["nu"], nu)
    qq = m.validation_diagnostics()["qq"]
    i = list(qq["probability"]).index(0.9)
    assert np.isclose(qq["theoretical"][i], student_t.ppf(0.9, df=nu))  # not a Gaussian


def test_the_example_map_skips_patches_without_a_valid_pixel(frame):  # noqa: F811
    roofs = known_batch(targets=[27.0], hours=[3])
    roofs["valid"][:] = False
    mixed = known_batch(targets=[27.0, 24.0], hours=[5, 6])
    mixed["valid"][0] = False
    ex = validated(frame, roofs, mixed)["example"]
    assert ex["time"] == "2021-07-01T06:00:00" and ex["error"][1, 1] == 1.0


def test_a_rank_with_no_validation_batch_reports_the_models_nu(frame):  # noqa: F811
    m = module(frame)
    m.on_validation_epoch_start()  # this rank's shard is empty: no validation_step
    assert np.isclose(m.validation_scores()["nu"], m.model(batch())["nu"].item())
    assert np.isfinite(m.validation_diagnostics()["qq"]["theoretical"]).all()


def test_a_member_at_the_revised_floor_starts_at_two_degrees_and_never_goes_below_it(frame):  # noqa: F811
    m = EmulatorModule(
        frame,
        model={
            "model_channels": 16,
            "channel_mult": (1, 2),
            "num_res_blocks": 1,
            "patch": 32,
            "sigma_min": 0.01,
        },
    )
    b = batch()
    start = m.model(b)["sigma"]
    torch.testing.assert_close(start, torch.full_like(start, 2.0))
    with torch.no_grad():
        m.model.unet.output_layer[-1].bias[1] = -50.0  # drive the scale head to its floor
    sigma = m.model(b)["sigma"]
    assert sigma.min() >= torch.tensor(0.01) and sigma.max().item() < 0.0101  # float32 floor
    rebuilt = EmulatorModule(**m.hparams)
    rebuilt.load_state_dict(m.state_dict())
    torch.testing.assert_close(rebuilt.model(b)["sigma"], sigma)


def test_a_member_is_optimized_by_stableadamw_at_beta2_099_and_eps_1e8(frame):  # noqa: F811
    from src.era5land.optim import StableAdamW

    opt = module(frame).configure_optimizers()
    assert isinstance(opt, StableAdamW)
    assert opt.defaults["betas"] == (0.9, 0.99) and opt.defaults["eps"] == 1e-8


def test_without_update_clipping_a_member_is_optimized_by_plain_adamw(frame):  # noqa: F811
    m = EmulatorModule(
        frame,
        model={"model_channels": 16, "channel_mult": (1, 2), "num_res_blocks": 1, "patch": 32},
        betas=(0.9, 0.999),
        update_clipping=False,
    )
    opt = m.configure_optimizers()
    assert type(opt) is torch.optim.AdamW and opt.defaults["betas"] == (0.9, 0.999)
    rebuilt = EmulatorModule(**m.hparams)
    assert type(rebuilt.configure_optimizers()) is torch.optim.AdamW
    assert tuple(rebuilt.hparams.betas) == (0.9, 0.999)


def test_a_member_weighs_the_nll_one_tenth_by_default(frame):  # noqa: F811
    """Issue #57 step 5: at σ_min 0.01 and weight 1 the NLL took over the trunk's Adam
    normalisation; ens_fc_v5's weight 0.1 is the module's default, as StableAdamW's is."""
    assert module(frame).hparams.lambda_nll == 0.1


# --- second-round comparators (ADR 0017, amendment of 2026-11-26) ---------------------------

SMALL = {"model_channels": 16, "channel_mult": (1, 2), "num_res_blocks": 1, "patch": 32}


def arm(frame, **model):  # noqa: F811
    return EmulatorModule(frame, model={**SMALL, **model})


def fit_steps(m, steps, lr=None):
    import lightning as L

    if lr is not None:
        m.hparams.lr = lr
    from torch.utils.data import DataLoader

    b = batch(b=2 * steps, seed=7)
    samples = [{k: v[i] for k, v in b.items()} for i in range(2 * steps)]
    loader = DataLoader(samples, batch_size=2)
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    trainer.fit(m, train_dataloaders=loader)
    return trainer


def test_the_sde_unet_has_two_optimizers_that_split_its_parameters_between_f_and_g(frame):  # noqa: F811
    from src.era5land.optim import StableAdamW

    m = arm(frame, sde_unet=True)
    assert m.automatic_optimization is False
    (opt_f, opt_g), _ = m.configure_optimizers()
    f = {id(p) for group in opt_f.param_groups for p in group["params"]}
    g = {id(p) for group in opt_g.param_groups for p in group["params"]}
    assert f.isdisjoint(g)
    assert g == {id(p) for p in m.model.diffusion.parameters()}
    assert f | g == {id(p) for p in m.parameters()}
    assert isinstance(opt_f, StableAdamW) and isinstance(opt_g, StableAdamW)
    assert opt_g.defaults["lr"] == opt_f.defaults["lr"] == 1.5e-4


def test_an_sde_unet_step_trains_the_trunk_and_g_and_g_learns_real_from_perturbed(frame):  # noqa: F811
    torch.manual_seed(0)
    m = arm(frame, sde_unet=True, g_floor=False)
    trunk0 = m.model.unet.input_layer.weight.detach().clone()
    g0 = m.model.diffusion.input_layer.weight.detach().clone()
    b = batch(b=2, seed=99)
    flipped = dict(b, conditioning=m.family2(b["conditioning"], torch.tensor([1.0, -1.0])))

    def bce():
        from src.era5land.sde_unet import diffusion_bce

        with torch.no_grad():
            return float(
                diffusion_bce(m.model.diffusion_logits(b), m.model.diffusion_logits(flipped))[
                    "loss"
                ]
            )

    before = bce()
    fit_steps(m, 30, lr=3e-3)
    assert not torch.equal(m.model.unet.input_layer.weight, trunk0)
    assert not torch.equal(m.model.diffusion.input_layer.weight, g0)
    assert bce() < before


def test_the_sde_unet_validates_g_on_real_and_perturbed_inputs_per_level(frame):  # noqa: F811
    m = arm(frame, sde_unet=True)
    m.on_validation_epoch_start()
    m.validation_step(batch(), 0)
    scores = m.validation_scores()
    for key in ("g_bce_real", "g_bce_perturbed", "g_mean_real_0", "g_mean_perturbed_1"):
        assert np.isfinite(scores[key])
    assert 0.5 <= scores["g_mean_real_0"] < 1  # the code's floor


def test_the_concrete_loss_is_the_members_loss_plus_the_regulariser_over_n(frame):  # noqa: F811
    from src.era5land.emulator import emulator_loss

    m = arm(frame, concrete_dropout=True)
    m.hparams.concrete_n = 1000.0
    b = batch()
    torch.manual_seed(1)
    loss = m.training_step(b, 0)
    torch.manual_seed(1)
    members = emulator_loss(m.model(b), b, lambda_nll=m.hparams.lambda_nll)["loss"]
    reg = m.model.concrete_regularizer() / 1000.0
    torch.testing.assert_close(loss, members + reg)


def test_concrete_dropout_uses_the_exact_n_and_keeps_weight_decay_off_the_p_logits(frame):  # noqa: F811
    m = arm(frame, concrete_dropout=True)
    assert m.hparams.concrete_n == 3_352_952_169_792
    opt = m.configure_optimizers()  # no Trainer attached: no schedule
    decay = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    logits = [p for n, p in m.named_parameters() if n.endswith("logit_p")]
    assert len(logits) == 8 and all(decay[id(p)] == 0.0 for p in logits)
    assert {decay[id(p)] for n, p in m.named_parameters() if not n.endswith("logit_p")} == {1e-4}


def test_the_concrete_arm_validates_its_learned_p(frame):  # noqa: F811
    m = arm(frame, concrete_dropout=True)
    m.on_validation_epoch_start()
    m.validation_step(batch(), 0)
    scores = m.validation_scores()
    assert scores["concrete_p_mean"] == pytest.approx(0.1, rel=1e-5)
    assert scores["concrete_p_min"] == pytest.approx(0.1, rel=1e-5)


def test_the_new_arms_rebuild_from_their_checkpoint_hyperparameters(frame):  # noqa: F811
    for model in ({"sde_unet": True, "g_floor": False}, {"concrete_dropout": True}):
        m = arm(frame, **model)
        rebuilt = EmulatorModule(**m.hparams)
        rebuilt.load_state_dict(m.state_dict())
        assert all(rebuilt.hparams.model[k] == v for k, v in model.items())


def novelty(frame, lo=0.5, hi=3.0, city="BOLOGNA"):  # noqa: F811
    """g's target in the SDE-LOCO arm, as `EmulatorModule` records it: identity distance
    over the encoded statics plus the sky view factor."""
    from src.era5land.frame import Frame

    f = frame if isinstance(frame, Frame) else Frame.from_dict(frame)
    k = len(f.static_names) + 1
    return {"mean": [0.0] * k, "precision": np.eye(k).tolist(), "lo": lo, "hi": hi, "city": city}


def fit_paired_steps(m, steps, novel_seed, lr=3e-3):
    """A few training steps on `{"seen", "novel"}` batches, the novel one drawn with
    `novel_seed`, as the SDE-LOCO data module gives them."""
    import lightning as L
    from torch.utils.data import DataLoader

    m.hparams.lr = lr

    def loader(seed):
        b = batch(b=2 * steps, seed=seed)
        return DataLoader([{k: v[i] for k, v in b.items()} for i in range(2 * steps)], batch_size=2)

    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    trainer.fit(m, train_dataloaders={"seen": loader(7), "novel": loader(novel_seed)})


def test_sde_loco_trains_f_on_the_seen_cities_alone_and_g_on_both(frame):  # noqa: F811
    """F never sees the left-out city (ADR 0017 note of 2026-12-04): after one step, the
    same seen batch with two different left-out batches gives the same trunk and a
    different g. One step only: from the second on g scales F's noise, so F follows g."""
    runs = []
    for novel_seed in (11, 12):
        torch.manual_seed(0)
        m = arm(frame, sde_unet=True, g_floor=False, g_spatial=True)
        m = EmulatorModule(m.hparams.frame, model=dict(m.hparams.model), novelty=novelty(frame))
        torch.manual_seed(0)
        fit_paired_steps(m, 1, novel_seed)
        runs.append(m)
    a, b = runs
    torch.testing.assert_close(a.model.unet.input_layer.weight, b.model.unet.input_layer.weight)
    assert not torch.equal(
        a.model.diffusion.input_layer.weight, b.model.diffusion.input_layer.weight
    )


def test_sde_loco_needs_a_spatial_free_g(frame):  # noqa: F811
    with pytest.raises(ValueError, match="novelty"):
        EmulatorModule(frame, model={**SMALL, "sde_unet": True}, novelty=novelty(frame))
    with pytest.raises(ValueError, match="novelty"):
        EmulatorModule(frame, model=SMALL, novelty=novelty(frame))


def test_sde_loco_validates_g_on_the_seen_and_the_left_out_city(frame):  # noqa: F811
    m = EmulatorModule(
        frame,
        model={**SMALL, "sde_unet": True, "g_floor": False, "g_spatial": True},
        novelty=novelty(frame),
    )
    m.on_validation_epoch_start()
    m.validation_step({"seen": batch(), "novel": batch(seed=5)}, 0)
    scores = m.validation_scores()
    for key in ("g_bce_seen", "g_bce_novel", "g_mean_seen_0", "g_mean_novel_1", "mae", "nll"):
        assert np.isfinite(scores[key]), key
    assert "g_bce_perturbed" not in scores  # no family 2


def target_record(tmp_path, frame_path, **overrides):
    import hashlib
    import json

    record = {
        "mean": [0.0], "precision": [[1.0]], "lo": 1.0, "hi": 2.0,
        "cities": ["NAPOLI", "PALERMO", "TRENTO", "VENEZIA"],
        "years": list(range(2013, 2021)), "variant": "fc",
        "frame_sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
    } | overrides  # fmt: skip
    path = tmp_path / "target.json"
    path.write_text(json.dumps(record))
    return path


def test_sde_loco_refuses_a_target_fitted_for_another_member(tmp_path):
    """The target JSON must be the one fitted on this member's seen cities and years, in
    its frame and variant (ADR 0017 note of 2026-12-04); its digest goes with the run."""
    import hashlib
    from pathlib import Path

    from src.era5land.training import _novelty

    frame_path = Path(__file__).parents[2] / "configs" / "norm_stats" / "era5land_frame_v2.yaml"
    args = {"novelty_city": "BOLOGNA", "train_cities": ["NAPOLI", "PALERMO", "TRENTO", "VENEZIA"],
            "train_years": None, "frame": str(frame_path), "variant": "fc"}  # fmt: skip
    good = target_record(tmp_path, frame_path)
    record = _novelty(args | {"novelty_target": str(good)})
    assert record["city"] == "BOLOGNA" and record["seen"] == args["train_cities"]
    assert record["target_sha256"] == hashlib.sha256(good.read_bytes()).hexdigest()
    for wrong in (
        {"cities": ["PALERMO", "BOLOGNA", "TRENTO", "VENEZIA"]},  # Napoli's member's target
        {"years": [2018]},
        {"variant": "base"},
        {"frame_sha256": "0" * 64},
    ):
        bad = target_record(tmp_path, frame_path, **wrong)
        with pytest.raises(ValueError, match="novelty target"):
            _novelty(args | {"novelty_target": str(bad)})
