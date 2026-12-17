"""The SDE U-Net comparator arm (Monaco et al. 2025, Comput. Geosci. 205, 105992; code
`simone7monaco/probabilistic-rainprediction@0a5ac32`), as ADR 0017 fixes it (amendment and
clarification of 2026-11-26).

The diffusion g is a separate network on the emulator's whole input: one FiLM residual block per
encoder level, with its own conditioning MLP (family 2 changes only the conditioning, so g must
read it), each level ending in a sigmoid per pixel and channel at that level's shape. With
`floor` (the code's reading) a ReLU comes before the sigmoid, so g ≥ 0.5. The trunk adds
σ·g·√Δt·ε to each encoder level's output (`UNet.encode(level_noise=)`), σ = 0.5,
Δt = 4 / (1 + levels). In the code's `DriftBlock` (models/sde_unet.py:35-40) the second
conv reads the first conv's output without the noise, and the noisy copy is only added to
the block's output: the noise sits on the output, where it is put here. g is trained by its own BCE, 0 on real inputs and 1 on perturbed ones
(`diffusion_bce`); the members' loss never reaches it.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.models.components.unet import ResidualBlock

SIGMA = 0.5  # models/sde_unet.py:61


def step_size(levels: int) -> float:
    """Δt = 4 / depth, depth = the input plus the encoder levels (models/sde_unet.py:48-49)."""
    return 4.0 / (1 + levels)


class DiffusionNet(nn.Module):
    """`g(x, conditioning) -> [logit_level]`, each `[B, C_level, H / 2^level, W / 2^level]`:
    g's logits (≥ 0 with `floor`, the ReLU before the sigmoid), so that g's loss is taken on
    them (`diffusion_bce`); `maps` gives g itself, in (0, 1) or [0.5, 1)."""

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        channel_mult: tuple,
        condition_dim: int | None,
        floor: bool = True,
    ):
        """`condition_dim=None`: g reads the spatial input alone (#62, ADR 0017 note of
        2026-12-04). Its blocks then get one learned embedding, the same for every sample,
        in place of the conditioning's."""
        super().__init__()
        emb = model_channels * 4
        self.floor = floor
        if condition_dim is None:
            self.cond_mlp = None
            self.embedding = nn.Parameter(torch.zeros(emb))
        else:
            self.cond_mlp = nn.Sequential(
                nn.Linear(condition_dim, emb), nn.SiLU(), nn.Linear(emb, emb)
            )
        self.input_layer = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        self.blocks, self.downs = nn.ModuleList(), nn.ModuleList()
        ch = model_channels
        for level, mult in enumerate(channel_mult):
            self.blocks.append(
                ResidualBlock(ch, model_channels * mult, emb, dropout=0.0, film=True)
            )
            ch = model_channels * mult
            if level != len(channel_mult) - 1:
                self.downs.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1))

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> list:
        if self.cond_mlp is None:
            emb = self.embedding.to(x.dtype).expand(len(x), -1)
        else:
            emb = self.cond_mlp(conditioning)
        h = self.input_layer(x)
        logits = []
        for level, block in enumerate(self.blocks):
            h = block(h, emb)
            logits.append(F.relu(h) if self.floor else h)
            if level < len(self.downs):
                h = self.downs[level](h)
        return logits

    @staticmethod
    def maps(logits: list) -> list:
        """g per level, in float32 (in bf16 the sigmoid saturates at 1 from logit ~8)."""
        return [torch.sigmoid(a.float()) for a in logits]


def mean_g_per_sample(maps: list) -> torch.Tensor:
    """`[L, B]`: each sample's mean g at each level, over channels and pixels, in float32. The
    quantity of `val/g_mean_*` and of the g diagnostic (ADR 0017, amendment of 2026-11-11)."""
    return torch.stack([g.float().flatten(1).mean(dim=1) for g in maps])


def level_noise(maps: list, levels: int) -> list:
    """σ·g·√Δt·ε per level, g detached: the members' loss never trains g."""
    scale = SIGMA * math.sqrt(step_size(levels))
    return [scale * g.detach() * torch.randn_like(g) for g in maps]  # float32: added to h


def diffusion_bce(real: list, perturbed: list) -> dict:
    """G's loss on g's logits: per level the mean BCE of g against 0 on real inputs and 1 on
    perturbed ones, summed over levels (sde_segmodel.py:52-63); the two terms weigh the same.
    Taken with logits (softplus(a) against 0, softplus(-a) against 1) in float32: a BCE on g
    itself saturates in bf16 and gives NaN gradients (Leonardo smoke, job 65291769)."""

    def bce(a, label):
        a = a.float()
        return F.binary_cross_entropy_with_logits(a, torch.full_like(a, label))

    bce_real = sum(bce(a, 0.0) for a in real)
    bce_pert = sum(bce(a, 1.0) for a in perturbed)
    return {"loss": bce_real + bce_pert, "bce_real": bce_real, "bce_perturbed": bce_pert}
