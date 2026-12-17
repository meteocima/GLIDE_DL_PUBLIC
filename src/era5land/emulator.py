"""One member of the emulator ensemble (ADR 0008, 0009, 0011).

A U-Net whose blocks are modulated by the meteorological conditioning (FiLM, ADR
0011) predicts, per pixel, the median UTCI and the scale of a Student-t; its shape ν
is one global parameter (ADR 0002, 0009). The input frame is applied inside, from
buffers saved with the weights (ADR 0005), so the model takes `PatchDataset`'s raw
arrays: `static`, `svf`, `shadow`, `conditioning`.

Loss (ADR 0002): Huber on the median plus the Student-t NLL of the target with the
median detached, so the median trains exactly like a deterministic emulator and the
NLL trains scale and shape only; both over valid (non-roof) pixels.
"""

import importlib
import inspect

import torch
import torch.nn.functional as F
from torch import nn

from src.era5land import shadows
from src.era5land.frame import Frame, FrameEncoder
from src.losses.residual_distribution import nll, softplus_inv
from src.models.components.unet import ResidualBlock, UNet

SVF_CHANNELS = 1
# Where the comparator arms' code is (ADR 0020, amendment of 2026-12-17): the model-only
# release does not carry it. The version DOI, not the concept DOI, which from v1.1.0 resolves to
# the model-only release (Zenodo API, record 25324341's versions, read 2026-12-17).
PAPER_CODE = "GLIDE-DL code v1.0.1 (doi:10.5281/zenodo.25333022)"
SHADOW_CHANNELS = len(shadows.LAGGED_CHANNELS)  # t, t-1, t-2 (ADR 0011 amendment)
DROPPABLE_INPUTS = ("svf", "shadow_memory", "conditioning_lags")
SCALE_HEADS = ("shared", "separate")
# Weight of the Student-t NLL in the members' loss: 0.1 since issue #57 (ADR 0008 amendment of
# 2026-11-22, ens_fc_v5); ens_fc_v1-v4 were trained at 1.0 and recorded it in their hparams.
LAMBDA_NLL = 0.1
SCALE_HEAD_BLOCKS = 2


def comparator_module(arm: str, module: str):
    """The research module a comparator arm (ADR 0017) needs, imported only when the arm is
    asked for, so the delivered member runs without it (issue #64). Absent, as in the
    model-only release, it raises an ImportError naming the arm and the code that has it."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:
            raise
        raise ImportError(
            f"the comparator arm {arm!r} needs {module}, which the model-only release does not "
            f"carry: the comparators are in {PAPER_CODE}"
        ) from e


def _sde_unet():
    return comparator_module("sde_unet", "src.era5land.sde_unet")


def _concrete_dropout():
    return comparator_module("concrete_dropout", "src.models.components.concrete_dropout")


class ScaleHead(nn.Module):
    """The scale's own head (issue #57): FiLM residual blocks on the decoder features, then
    the same GroupNorm-SiLU-conv as the U-Net's output layer, one channel (raw σ)."""

    def __init__(self, channels: int, time_emb_dim: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList(
            ResidualBlock(channels, channels, time_emb_dim, dropout=dropout, film=True)
            for _ in range(SCALE_HEAD_BLOCKS)
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        )

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            h = block(h, t_emb)
        return self.out(h)


class Emulator(nn.Module):
    def __init__(
        self,
        frame: Frame,
        model_channels: int = 64,
        channel_mult: tuple = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        attention_resolutions: tuple = (),
        dropout: float = 0.0,
        patch: int = 256,
        utci_offset: float = 20.0,
        sigma_min: float = 0.01,  # ADR 0008/0017 revision of 2026-11-11; ens_fc_v2: 0.2
        sigma_init: float = 2.0,
        nu_min: float = 2.0,
        nu_init: float = 5.0,
        sde: bool = False,
        scale_head: str = "shared",
        concrete_dropout: bool = False,
        sde_unet: bool = False,
        g_floor: bool = True,
        g_spatial: bool = False,
        drop_inputs: tuple = (),
    ):
        """`utci_offset` (°C) is added to the median head, which starts at zero, so the
        first predictions are a plausible UTCI rather than 0 °C; `sigma_init` is the
        scale (°C) the scale head starts from. `sde` adds the bottleneck stochastic block
        of the ADR 0017 comparator (one Euler-Maruyama step z + f(z) + g(z)ε), trained
        with one noise draw per step and the same loss as the other members.

        `scale_head` (issue #57): "shared" puts σ in the U-Net's output layer beside the
        median, so the NLL trains the whole trunk (`ens_fc_v1`-`v4`); "separate" gives σ its
        own `ScaleHead` on the decoder features and conditioning detached, so the NLL trains
        that head and ν only, and the trunk serves the median alone.

        `concrete_dropout` (ADR 0017, second round): every residual block's dropout becomes a
        spatial concrete dropout with its own learned p (`concrete_regularizer`, divided by N
        in the loss); it replaces the fixed `dropout`, so the two cannot be combined.

        `sde_unet` (ADR 0017, second round): a diffusion network g on the whole input adds
        σ·g·√Δt·ε to every encoder level (`src.era5land.sde_unet`), in training and while
        sampling; g ≥ 0.5 as in Monaco et al.'s code unless `g_floor=False` (the declared
        ablation). g is trained by `sde_unet.diffusion_bce` on `diffusion_logits`, never by
        the members' loss.

        `drop_inputs` (ADR 0019 §22, retraining ablations): any of `DROPPABLE_INPUTS` —
        "svf", "shadow_memory" (the shadow bits at t−1, t−2), "conditioning_lags" (the
        conditioning at t−3..t−1 h, leaving t and the day-level terms) — removed from the
        input, so the network has fewer channels and never reads them. Empty (the default)
        leaves the input untouched."""
        unknown = set(drop_inputs) - set(DROPPABLE_INPUTS)
        if unknown:
            raise ValueError(f"drop_inputs: unknown {sorted(unknown)}, not in {DROPPABLE_INPUTS}")
        if scale_head not in SCALE_HEADS:
            raise ValueError(f"scale_head must be one of {SCALE_HEADS}, not {scale_head!r}")
        if concrete_dropout and dropout:
            raise ValueError("concrete_dropout learns p: leave dropout at 0")
        if not g_floor and not sde_unet:
            raise ValueError("g_floor=False is the SDE U-Net's ablation: it needs sde_unet=True")
        if g_spatial and not sde_unet:
            raise ValueError("g_spatial is a reading of the SDE U-Net's g: it needs sde_unet=True")
        if sde_unet and (sde or dropout or concrete_dropout):
            raise ValueError("sde_unet is an arm of its own: no sde, dropout or concrete_dropout")
        if concrete_dropout:  # before any layer is built, so the error names the arm
            _concrete_dropout()
        super().__init__()
        self._has_concrete_dropout = concrete_dropout
        self.encoder = FrameEncoder(frame)
        self.drop_inputs = tuple(drop_inputs)
        spatial = list(range(len(frame.static_names) + SVF_CHANNELS + SHADOW_CHANNELS))
        if "svf" in self.drop_inputs:
            spatial.remove(len(frame.static_names))
        if "shadow_memory" in self.drop_inputs:  # shadow bits at t first, then t-1, t-2
            first = len(frame.static_names) + SVF_CHANNELS + 2
            spatial = [i for i in spatial if not first <= i < first + SHADOW_CHANNELS - 2]
        kept = list(range(len(frame.conditioning_names)))
        if "conditioning_lags" in self.drop_inputs:
            lagged = ("_-3h", "_-2h", "_-1h")
            kept = [i for i, n in enumerate(frame.conditioning_names) if not n.endswith(lagged)]
        self._spatial_kept = spatial if self.drop_inputs else None
        self._conditioning_kept = kept if self.drop_inputs else None
        self.in_channels = len(spatial)
        self.condition_dim = len(kept)
        self.sigma_min, self.nu_min, self.utci_offset = sigma_min, nu_min, utci_offset
        self.unet = UNet(
            in_channels=self.in_channels,
            out_channels=2 if scale_head == "shared" else 1,
            model_channels=model_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=list(attention_resolutions),
            channel_mult=tuple(channel_mult),
            dropout=dropout,
            use_conditioning=True,
            condition_dim=self.condition_dim,
            no_time_emb=True,
            image_size=patch,
            film=True,
            concrete_dropout=concrete_dropout,
        )
        raw_sigma_init = softplus_inv(sigma_init - sigma_min)
        head = self.unet.output_layer[-1]
        nn.init.zeros_(head.weight)
        self.scale_head = None
        if scale_head == "separate":
            self.scale_head = ScaleHead(model_channels, self.unet.time_emb_dim, dropout)
        with torch.no_grad():
            if self.scale_head is None:
                head.bias.copy_(torch.tensor([0.0, raw_sigma_init]))
            else:
                head.bias.zero_()
                nn.init.zeros_(self.scale_head.out[-1].weight)
                self.scale_head.out[-1].bias.fill_(raw_sigma_init)
        self.raw_nu = nn.Parameter(torch.tensor(softplus_inv(nu_init - nu_min)))
        self.sde = None
        if sde:
            stochastic = comparator_module("sde", "src.models.components.stochastic_residual")
            self.sde = stochastic.StochasticResidualBlock(model_channels * channel_mult[-1])
        self.diffusion = None
        if sde_unet:
            self.diffusion = _sde_unet().DiffusionNet(
                self.in_channels,
                model_channels,
                tuple(channel_mult),
                None if g_spatial else self.condition_dim,
                floor=g_floor,
            )
        self.sampling = (
            False  # set by `comparators.predictive_samples`: the SDE draws noise in eval too
        )

    @classmethod
    def config(cls, **overrides) -> dict:
        """Every constructor argument but the frame, defaults resolved: what a checkpoint
        must record so that later changes to the defaults cannot rebuild it differently."""
        params = inspect.signature(cls.__init__).parameters
        config = {k: p.default for k, p in params.items() if k not in ("self", "frame")}
        unknown = set(overrides) - set(config)
        if unknown:
            raise TypeError(f"unknown Emulator arguments {sorted(unknown)}")
        return {**config, **overrides}

    def _inputs(self, batch: dict) -> tuple:
        """The spatial input [B, C, H, W] and the conditioning, both through the frame."""
        static, conditioning = self.encoder(batch["static"], batch["conditioning"])
        x = torch.cat([static, batch["svf"], batch["shadow"]], dim=1)
        if self._spatial_kept is not None:  # ADR 0019 §22 ablation
            x = x[:, self._spatial_kept]
            conditioning = conditioning[:, self._conditioning_kept]
        return x, conditioning

    def diffusion_logits(self, batch: dict) -> list:
        """The SDE U-Net's g per encoder level as logits, with their graph, for G's own loss
        (`sde_unet.diffusion_bce`)."""
        if self.diffusion is None:
            raise ValueError("diffusion_logits needs sde_unet=True")
        x, conditioning = self._inputs(batch)
        return self.diffusion(x, conditioning)

    def diffusion_maps(self, batch: dict) -> list:
        """g per encoder level, in float32."""
        logits = self.diffusion_logits(batch)  # raises without the SDE U-Net
        return _sde_unet().DiffusionNet.maps(logits)

    def forward(self, batch: dict) -> dict:
        x, conditioning = self._inputs(batch)
        # The U-Net's "time" pathway carries the conditioning (use_conditioning, no time
        # embedding).
        t_emb = self.unet.get_time_embedding(x.shape[0], x.device, conditioning)
        noise = None
        if self.diffusion is not None and (self.training or self.sampling):
            sde_unet_arm = _sde_unet()
            with torch.no_grad():  # g is G's: the members' loss never reaches it
                maps = sde_unet_arm.DiffusionNet.maps(self.diffusion(x, conditioning))
            noise = sde_unet_arm.level_noise(maps, len(self.unet.level_ends))
        h, hs = self.unet.encode(x, t_emb, level_noise=noise)
        h = self.unet.middle_forward(h, t_emb)
        if self.sde is not None:
            h, _ = self.sde(h, noise=self.training or self.sampling)
        features = self.unet.decode_features(h, hs, t_emb)
        # float32 before the offset: under bf16 a median near 30 °C would move in 0.125 °C steps.
        out = self.unet.output_layer(features).float()
        if self.scale_head is None:
            median, raw_sigma = out[:, :1], out[:, 1:]
        else:
            median = out
            raw_sigma = self.scale_head(features.detach(), t_emb.detach()).float()
        return {
            "median": median + self.utci_offset,
            "sigma": F.softplus(raw_sigma) + self.sigma_min,
            "nu": self.nu,
        }

    def _concrete_layers(self) -> list:
        if not self._has_concrete_dropout:
            return []
        layer = _concrete_dropout().SpatialConcreteDropout
        return [m for m in self.modules() if isinstance(m, layer)]

    def concrete_dropout_p(self) -> list:
        """The learned p of every spatial concrete dropout layer (empty without the arm)."""
        return [m.p for m in self._concrete_layers()]

    def concrete_regularizer(self) -> torch.Tensor:
        """Σ_l K_l (p_l log p_l + (1 − p_l) log(1 − p_l)), not yet divided by N."""
        layers = self._concrete_layers()
        return sum((m.regularizer() for m in layers), torch.zeros(()))

    @property
    def nu(self) -> torch.Tensor:
        """The global Student-t degrees of freedom."""
        return F.softplus(self.raw_nu) + self.nu_min


def read_checkpoint(path) -> dict:
    """A saved member on the CPU, memory-mapped so its weights are not read until used:
    `hyper_parameters["model"]` is the model config (`sigma_min`, `nu_min`, ...)."""
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def emulator_loss(out: dict, batch: dict, lambda_nll: float = LAMBDA_NLL, huber_delta: float = 1.0):
    """Huber on the median + λ · Student-t NLL with the median detached, valid pixels only.

    A batch without a valid pixel gives a zero loss that still touches every output, so
    each parameter gets a (zero) gradient and DDP's reducer sees all of them."""
    valid = batch["valid"].bool()
    if not valid.any():
        zero = (out["median"].sum() + out["sigma"].sum() + out["nu"]) * 0.0
        return {"loss": zero, "huber": zero.detach(), "nll": zero.detach()}
    target = torch.where(valid, batch["target"], out["median"].detach())
    huber = F.huber_loss(out["median"][valid], target[valid], delta=huber_delta)
    neg_ll = nll(target, out["median"].detach(), out["sigma"], out["nu"], mask=valid)
    return {"loss": huber + lambda_nll * neg_ll, "huber": huber, "nll": neg_ll}
