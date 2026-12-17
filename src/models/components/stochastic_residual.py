"""Discrete Euler-Maruyama SDE residual block for latent-space perturbation.

Implements  z' = z + f(z) + g(z) · ε  where f is a learned drift, g is a
learned (positive) diffusion coefficient, and ε ~ N(0, I).  Multiple
forward passes with different ε produce an ensemble of latent states.
"""

from typing import Tuple

import torch
import torch.nn as nn


class StochasticResidualBlock(nn.Module):
    """Single-step SDE residual: ``z' = z + drift(z) + diffusion(z) * ε``.

    Both drift and diffusion are lightweight ConvNets.  The drift is
    zero-initialised at its output layer so the block starts as an
    identity mapping.  The diffusion output is passed through Softplus to
    ensure positivity, with a configurable floor.

    Args:
        channels: Number of feature channels (bottleneck width).
        hidden_channels: Internal width of drift / diffusion nets.
            Defaults to *channels* if ``None``.
        n_layers: Depth of each sub-network (1 or 2).
        diffusion_min: Lower bound added after Softplus for numerical safety.
    """

    def __init__(
        self,
        channels: int,
        hidden_channels: int | None = None,
        n_layers: int = 2,
        diffusion_min: float = 1e-4,
    ):
        super().__init__()
        hid = hidden_channels or channels
        self.diffusion_min = diffusion_min

        # --- Drift network ---
        drift_layers: list[nn.Module] = [
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, hid, kernel_size=3, padding=1),
        ]
        for _ in range(n_layers - 1):
            drift_layers += [
                nn.GroupNorm(min(8, hid), hid),
                nn.SiLU(),
                nn.Conv2d(hid, channels, kernel_size=3, padding=1),
            ]
        self.drift = nn.Sequential(*drift_layers)

        # Zero-init the last conv so drift starts as zero (identity residual).
        _zero_init(self.drift[-1])

        # --- Diffusion network ---
        diff_layers: list[nn.Module] = [
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, hid, kernel_size=3, padding=1),
        ]
        for _ in range(n_layers - 1):
            diff_layers += [
                nn.GroupNorm(min(8, hid), hid),
                nn.SiLU(),
                nn.Conv2d(hid, channels, kernel_size=3, padding=1),
            ]
        self.diffusion_net = nn.Sequential(*diff_layers)

        # Small-init the last conv so initial noise is negligible.
        _small_init(self.diffusion_net[-1], std=0.01)

        self.softplus = nn.Softplus()

    # -----------------------------------------------------------------

    def forward(
        self,
        z: torch.Tensor,
        n_samples: int = 1,
        noise: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the stochastic residual.

        Args:
            z: Latent features ``[B, C, H, W]``.
            n_samples: Number of noise realisations.  During training
                this should be 1; at inference, use > 1 for ensemble
                generation.

        Returns:
            Tuple of:
            - ``z_out``:  ``[B, C, H, W]`` when *n_samples* = 1,
              ``[S, B, C, H, W]`` otherwise.
            - ``g_norm_sq``: Scalar mean‖g(z)‖² for regularisation.

        With ``noise=False`` the step follows the drift alone (ε = 0), for deterministic
        evaluation.
        """
        f_z = self.drift(z)  # [B, C, H, W]
        g_z = self.softplus(self.diffusion_net(z)) + self.diffusion_min  # positive

        g_norm_sq = g_z.pow(2).mean()

        if not noise:
            return z + f_z, g_norm_sq

        if n_samples == 1:
            eps = torch.randn_like(z)
            return z + f_z + g_z * eps, g_norm_sq

        # Parallel ensemble: expand along a leading sample dimension.
        S = n_samples
        eps = torch.randn(S, *z.shape, device=z.device, dtype=z.dtype)
        z_exp = z.unsqueeze(0)  # [1, B, C, H, W]
        f_exp = f_z.unsqueeze(0)
        g_exp = g_z.unsqueeze(0)
        z_out = z_exp + f_exp + g_exp * eps  # [S, B, C, H, W]
        return z_out, g_norm_sq


# ------------------------------------------------------------------
# Initialisation helpers
# ------------------------------------------------------------------


def _zero_init(module: nn.Module) -> None:
    """Zero-initialise weights and bias of a Conv2d / Linear."""
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.zeros_(module.weight)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.zeros_(module.bias)


def _small_init(module: nn.Module, std: float = 0.01) -> None:
    """Initialise weights from N(0, *std*) and bias to zero."""
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight, mean=0.0, std=std)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.zeros_(module.bias)
