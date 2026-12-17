"""Perturbed inputs of the SDE U-Net arm (ADR 0017, amendments of 2026-11-11 and 2026-11-26).

Only family 2 survived the calibration rule (#56 step 1,
`docs/research/issue56_perturbations/README.md`): T2M, RH, roughness-corrected wind, LW and
UHI_CYCLE shifted by k frame σ at every lag of the conditioning, with one random sign per
sample shared by the five series; the day-mean T2M moves by the same degrees as T2M; RH is
clipped to [0, 100], wind and LW to ≥ 0. SW and the solar geometry stay as they are, so they
remain consistent with the shadows. Applied to the raw conditioning vector, before the frame.
"""

import torch
from torch import nn

FAMILY2_K = 2.07  # frame σ, the midpoint of the band (calibrate_k.txt, user decision 2026-11-26)
SHIFTED = ("t2m_c", "rh", "rc_wind_speed", "lwdown", "uhi_cycle")
DAY_MEAN = ("t2m_day_mean_c", "t2m_c")  # entry, series it moves with
CLIP = {"rh": (0.0, 100.0), "rc_wind_speed": (0.0, None), "lwdown": (0.0, None)}


def _lags(names, series):
    """Indices of a series' lagged entries (`{series}_-3h` ... `{series}_+0h`)."""
    found = [
        i for i, n in enumerate(names) if n.startswith(series + "_") and n[len(series) + 1] in "+-"
    ]
    if not found:
        raise ValueError(f"the frame's conditioning has no lagged entry of {series!r}")
    return found


class Family2(nn.Module):
    """`family(conditioning [B, M], signs [B]) -> [B, M]`: the raw conditioning shifted by
    sign · k · σ (σ the frame's, one per series) on the five series and the day-mean T2M,
    then clipped. The input is not modified. Shifts and bounds are buffers, so the module
    follows the model across devices; they are derived from the frame and k, so not saved."""

    def __init__(self, frame, k: float = FAMILY2_K):
        super().__init__()
        names = list(frame.conditioning_names)
        std = torch.as_tensor(frame.conditioning_std, dtype=torch.float32)
        shift = torch.zeros(len(names))
        lo = torch.full((len(names),), -torch.inf)
        hi = torch.full((len(names),), torch.inf)
        for series in SHIFTED:
            idx = _lags(names, series)
            shift[idx] = k * std[idx]
            low, high = CLIP.get(series, (None, None))
            if low is not None:
                lo[idx] = low
            if high is not None:
                hi[idx] = high
        entry, series = DAY_MEAN
        if entry not in names:
            raise ValueError(f"the frame's conditioning has no {entry!r}")
        shift[names.index(entry)] = k * std[_lags(names, series)[-1]]
        self.register_buffer("shift", shift, persistent=False)
        self.register_buffer("lo", lo, persistent=False)
        self.register_buffer("hi", hi, persistent=False)

    def forward(self, conditioning: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
        shifted = conditioning + signs.to(conditioning)[:, None] * self.shift.to(conditioning)
        return torch.maximum(torch.minimum(shifted, self.hi.to(shifted)), self.lo.to(shifted))

    @staticmethod
    def draw_signs(n: int, generator: torch.Generator = None) -> torch.Tensor:
        """`n` signs, ±1 with equal probability, on the CPU."""
        bits = torch.randint(0, 2, (n,), generator=generator)
        return (bits * 2 - 1).float()
