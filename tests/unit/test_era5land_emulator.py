import numpy as np
import pytest
import torch

from src.era5land.emulator import SHADOW_CHANNELS, Emulator, emulator_loss
from src.era5land.forcing import conditioning_names
from src.era5land.frame import FrameEncoder, fit_frame
from src.era5land.statics import channel_names
from src.models.components.unet import ResidualBlock
from tests.unit.test_era5land_frame import NAMES, city

P = 32


def small_frame():
    return fit_frame(
        [city(0, 0.0, shape=(P, P)), city(1, 5.0, shape=(P, P))], NAMES, conditioning_names(), 1
    )


@pytest.fixture(scope="module")
def frame():
    return small_frame()


def batch(b=2, seed=0):
    rng = np.random.default_rng(seed)
    static = np.stack([city(s, 0.0, shape=(P, P))["static"] for s in range(b)])
    target = rng.normal(25, 5, (b, 1, P, P)).astype("float32")
    valid = rng.uniform(size=(b, 1, P, P)) > 0.2
    target[~valid] = np.nan
    return {
        "static": torch.from_numpy(static),
        "conditioning": torch.from_numpy(
            rng.normal(20, 5, (b, len(conditioning_names()))).astype("float32")
        ),
        "svf": torch.from_numpy(rng.uniform(0, 1, (b, 1, P, P)).astype("float32")),
        "shadow": torch.from_numpy(
            rng.integers(0, 2, (b, SHADOW_CHANNELS, P, P)).astype("float32")
        ),
        "target": torch.from_numpy(target),
        "valid": torch.from_numpy(valid),
        "time": [f"2021-07-01T{h % 24:02d}:00:00" for h in range(b)],
    }


def small(frame, **kw):
    return Emulator(frame, model_channels=16, channel_mult=(1, 2), num_res_blocks=1, **kw)


def test_the_frame_encoder_on_the_gpu_side_matches_the_frame(frame):
    enc = FrameEncoder(frame)
    b = batch()
    static, cond = enc(b["static"], b["conditioning"])
    for i in range(2):
        np.testing.assert_allclose(
            static[i].numpy(), frame.encode_static(b["static"][i].numpy()), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            cond[i].numpy(),
            frame.encode_conditioning(b["conditioning"][i].numpy()),
            rtol=1e-5,
            atol=1e-5,
        )
    assert "static_mean" in enc.state_dict()  # the frame travels with the checkpoint


def test_film_scales_and_shifts_and_the_default_block_is_unchanged():
    plain = ResidualBlock(16, 16, 32)
    film = ResidualBlock(16, 16, 32, film=True)
    assert plain.time_mlp.out_features == 16  # existing checkpoints keep loading
    assert film.time_mlp.out_features == 32  # a scale and a shift per channel
    x = torch.randn(2, 16, 8, 8)
    emb = torch.randn(2, 32)
    torch.nn.init.zeros_(film.time_mlp.weight)
    torch.nn.init.zeros_(film.time_mlp.bias)
    base = film(x, emb)
    with torch.no_grad():
        film.time_mlp.bias[:16] = 1.0  # scale (1 + 1) on every channel, no shift
    assert not torch.allclose(film(x, emb), base)


def test_the_emulator_returns_a_median_a_positive_scale_and_a_global_shape(frame):
    model = small(frame)
    out = model(batch())
    assert out["median"].shape == out["sigma"].shape == (2, 1, P, P)
    assert (out["sigma"] >= model.sigma_min).all()
    assert out["nu"].ndim == 0 and out["nu"].item() >= model.nu_min
    assert (
        model.in_channels == len(frame.static_names) + 1 + 6
    )  # statics, SVF, 2 shadow bits at t, t-1, t-2


def test_the_conditioning_reaches_the_prediction(frame):
    model = small(frame)
    torch.nn.init.normal_(model.unet.output_layer[-1].weight)  # the head starts at zero
    b = batch()
    a = model(b)["median"]
    b["conditioning"] = b["conditioning"] + 10.0
    assert not torch.allclose(model(b)["median"], a)


def test_the_loss_ignores_roofs_and_keeps_the_nll_off_the_median(frame):
    model = small(frame)
    b = batch()
    out = model(b)
    losses = emulator_loss(out, b)
    assert torch.isfinite(losses["loss"])  # NaN targets on roofs never enter
    # The NLL trains scale and shape only (ADR 0002): no gradient into the median.
    median = out["median"].detach().requires_grad_(True)
    nll = emulator_loss({**out, "median": median}, b)["nll"]
    assert torch.autograd.grad(nll, median, allow_unused=True)[0] is None


def test_a_few_steps_lower_the_loss(frame):
    torch.manual_seed(0)
    model = small(frame, dropout=0.0)
    b = batch()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        loss = emulator_loss(model(b), b)["loss"]
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.7 * first


def test_raw_inputs_are_the_samplers_and_the_frame_is_applied_inside(frame):
    """The model takes PatchDataset's raw arrays and standardizes them itself."""
    model = small(frame)
    assert model.encoder.frame_static_names == channel_names()
    torch.nn.init.normal_(model.unet.output_layer[-1].weight)
    b = batch()
    a = model(b)["median"]
    with torch.no_grad():
        model.encoder.static_mean += 1.0  # a different frame must change the prediction
    assert not torch.allclose(model(b)["median"], a)


def test_a_batch_without_valid_pixels_gives_a_zero_loss_that_reaches_every_parameter(frame):
    model = small(frame)
    b = batch()
    b["valid"] = torch.zeros_like(b["valid"])
    loss = emulator_loss(model(b), b)["loss"]
    loss.backward()
    assert float(loss) == 0.0
    assert all(p.grad is not None for p in model.parameters())


def trained_like(model):
    """The heads start at zero, which would hide any internal noise from the outputs."""
    torch.nn.init.normal_(model.unet.output_layer[-1].weight, std=0.1)
    return model


def _grads(loss, params):
    return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)


def test_a_separate_scale_head_keeps_the_nll_out_of_the_shared_trunk(frame):
    """Issue #57: at σ_min 0.01 the NLL took over Adam's normalisation of the trunk. With
    `scale_head="separate"` σ comes from its own head on detached decoder features, so the
    NLL trains that head (and ν) only, and Huber never reaches the scale head."""
    model = trained_like(small(frame, scale_head="separate"))
    torch.nn.init.normal_(model.scale_head.out[-1].weight, std=0.1)
    b = batch()
    losses = emulator_loss(model(b), b)
    named = dict(model.named_parameters())
    head = {n for n in named if n.startswith("scale_head.")}
    assert head, "the separate head has parameters of its own"
    nll = dict(zip(named, _grads(losses["nll"], list(named.values()))))
    huber = dict(zip(named, _grads(losses["huber"], list(named.values()))))
    reached = {n for n, g in nll.items() if g is not None and g.abs().sum() > 0}
    assert reached == head | {"raw_nu"}
    assert all(huber[n] is None or huber[n].abs().sum() == 0 for n in head)
    assert huber["unet.output_layer.2.weight"].abs().sum() > 0  # the median still trains


def test_a_separate_scale_head_starts_at_sigma_init_and_a_batch_without_valid_pixels_reaches_it(
    frame,
):
    model = small(frame, scale_head="separate", sigma_min=0.01, sigma_init=2.0)
    b = batch()
    out = model(b)
    torch.testing.assert_close(out["sigma"], torch.full_like(out["sigma"], 2.0))
    torch.testing.assert_close(out["median"], torch.full_like(out["median"], 20.0))  # utci_offset
    b["valid"] = torch.zeros_like(b["valid"])
    emulator_loss(model(b), b)["loss"].backward()
    assert all(p.grad is not None for p in model.parameters())  # DDP's reducer sees them all


def test_the_new_comparators_add_no_weights_when_off(frame):
    """Old checkpoints load into today's Emulator: with both arms off no key is added."""
    keys = set(small(frame).state_dict())
    assert keys == set(small(frame, concrete_dropout=False, sde_unet=False).state_dict())
    assert not [k for k in keys if "logit_p" in k or k.startswith("diffusion")]


def test_an_unknown_scale_head_is_refused(frame):
    with pytest.raises(ValueError, match="scale_head"):
        small(frame, scale_head="detached")


@pytest.mark.parametrize(
    "drop, spatial, conditioning",
    [
        (("svf",), -1, 0),
        (("shadow_memory",), -4, 0),
        (("conditioning_lags",), 0, -36),  # 3 lags x 12 series removed: 17 of 53 left
    ],
)
def test_drop_inputs_removes_the_ablated_channels_and_never_reads_them(
    frame, drop, spatial, conditioning
):
    """ADR 0019 §22: an ablation removes its inputs (fewer channels), it does not zero them;
    so changing a dropped input cannot move the prediction."""
    full = small(frame)
    model = Emulator(frame, model_channels=8, channel_mult=(1, 2), patch=P, drop_inputs=drop)
    assert model.in_channels == full.in_channels + spatial
    assert model.condition_dim == len(conditioning_names()) + conditioning
    torch.nn.init.normal_(model.unet.output_layer[-1].weight)
    b = batch()
    a = model(b)["median"]
    if "svf" in drop:
        b["svf"] = b["svf"] + 1.0
    if "shadow_memory" in drop:
        b["shadow"][:, 2:] = 1 - b["shadow"][:, 2:]
    if "conditioning_lags" in drop:
        lagged = [
            i for i, n in enumerate(conditioning_names()) if n.endswith(("-3h", "-2h", "-1h"))
        ]
        b["conditioning"][:, lagged] += 10.0
    assert torch.equal(model(b)["median"], a)


def test_an_unknown_dropped_input_is_refused(frame):
    with pytest.raises(ValueError, match="drop_inputs"):
        Emulator(frame, model_channels=8, channel_mult=(1, 2), patch=P, drop_inputs=("trees",))
