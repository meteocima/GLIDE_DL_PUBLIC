"""Spatial concrete dropout (Gal, Hron, Kendall 2017, arXiv:1705.07832; the spatial variant of
the authors' repository, `spatial-concrete-dropout-keras.ipynb`): whole channels dropped with
a learned probability p, through the Concrete relaxation of the Bernoulli mask.

The comparator arm of ADR 0017 (amendment of 2026-11-11, readings of 2026-11-26): temperature
2/3, p starting at 0.1, the relaxed mask in training and while sampling, identity in plain
evaluation (inverted dropout: the kept channels are scaled by 1/(1 − p)). The regulariser
K · (p log p + (1 − p) log(1 − p)), K the input channels of the convolution that follows, is
the layer's part of Gal et al.'s KL; the caller divides the sum by N.
"""

import math

import torch
from torch import nn

TEMPERATURE = 2.0 / 3.0
P_INIT = 0.1
EPS = 1e-7


class SpatialConcreteDropout(nn.Module):
    def __init__(self, channels: int, p_init: float = P_INIT, temperature: float = TEMPERATURE):
        """`channels`: K, the input channels of the convolution this layer feeds."""
        super().__init__()
        self.channels, self.temperature = channels, temperature
        self.logit_p = nn.Parameter(torch.tensor(math.log(p_init) - math.log(1.0 - p_init)))

    @property
    def p(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        p = self.p
        u = torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device, dtype=torch.float32)
        drop = torch.sigmoid(
            (
                torch.log(p + EPS)
                - torch.log(1 - p + EPS)
                + torch.log(u + EPS)
                - torch.log(1 - u + EPS)
            )
            / self.temperature
        )
        return x * ((1 - drop) / (1 - p)).to(x.dtype)

    def regularizer(self) -> torch.Tensor:
        """K · (p log p + (1 − p) log(1 − p)): negative entropy, minimal at p = 0.5."""
        p = self.p
        return self.channels * (p * torch.log(p + EPS) + (1 - p) * torch.log(1 - p + EPS))
