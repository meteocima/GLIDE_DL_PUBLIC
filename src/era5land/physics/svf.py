"""The total Sky View Factor of a tile, as GLIDE-SOL computes it (`shadow.svf_calculator` at
the training commit, sky option 2): the sky vault in 153 patches over 8 altitude bands, a
building and vegetation shadow cast towards each patch by ray marching, each band's annuli
weighted (Robinson & Stone's formulation as SOLWEIG uses it), and the vegetation's share
discounted with a 3 % transmissivity.

Only the total SVF is computed: GLIDE-SOL also returns directional SVFs and the per-patch
shadow matrices (which it stores in bf16 on CUDA), none of which enters the total. Every
scalar is formed as GLIDE-SOL forms it — float32 tensors on the tile's device, read back
with `float()` — so the result is the same bit for bit on that device."""

import math

import torch

# Sky option 2 (GLIDE-SOL's default `SOLWEIG_PATCH_OPTION`)
ANNULI = (0, 12, 24, 36, 48, 60, 72, 84, 90)  # degrees, band edges
BAND_ALTITUDES = (6, 18, 30, 42, 54, 66, 78, 90)  # degrees, patch centres
AZIMUTH_START = (0, 4, 2, 5, 8, 0, 10, 0)  # degrees, first patch of each band
PATCHES_IN_BAND = (31, 30, 28, 24, 19, 13, 7, 1)
TREE_TRANSMISSIVITY = 0.03


def _patch_azimuths(device) -> torch.Tensor:
    """Every patch's azimuth (degrees, float32), in GLIDE-SOL's order and arithmetic."""
    patches = torch.tensor(PATCHES_IN_BAND, device=device)
    start = torch.tensor(AZIMUTH_START, device=device)
    step = torch.tensor([360 / p for p in patches], device=device)
    azimuths = torch.zeros((int(patches.sum()),), device=device)
    index = 0
    for j in range(len(BAND_ALTITUDES)):
        for k in range(int(360 / step[j])):
            azimuths[index] = k * step[j] + start[j]
            if azimuths[index] > 360.0:
                azimuths[index] = azimuths[index] - 360.0
            index += 1
    return azimuths


def _annulus_weight(altitude: int, patches: torch.Tensor, device) -> float:
    """Weight of the one-degree annulus at `altitude` for one of `patches` patches."""
    n = torch.tensor(90.0, device=device)
    annulus = 91.0 - torch.tensor(altitude, device=device)
    steprad = (360.0 / patches) * (torch.pi / 180.0)
    w = (
        (1.0 / (2.0 * torch.pi))
        * torch.sin(torch.pi / (2.0 * n))
        * torch.sin((torch.pi * (2.0 * annulus - 1.0)) / (2.0 * n))
    )
    return float(steprad * w)


def no_bushes(bush: torch.Tensor) -> None:
    """GLIDE-SOL forms `bush = (not (vegdem2 · vegdem)) · vegdem` with `vegdem = tree + dem`
    and `vegdem2 = 0.25 · tree + dem`, both ≥ 0: the product is zero only where one of them
    is, and then `vegdem` is too, so `bush` is zero everywhere and its bush branch is dead
    for every input it builds. It is left out here, and a tile with bushes is refused."""
    if bool(bush.max() > 0.0):
        raise ValueError("bushes are not supported: GLIDE-SOL's own inputs never have any")


def sky_shadow(amax, a, vegdsm, vegdsm2, azimuth, altitude, scale) -> tuple:
    """The building shadow and the vegetation shadow (1 = sky visible) cast towards a sky
    patch at `azimuth`, `altitude` (degree tensors), on the surface `a`, without bushes."""
    degrees = torch.pi / 180.0
    if azimuth == 0.0:
        azimuth = torch.tensor(1e-12, device=a.device)
    az = float((azimuth * degrees).item())
    alt = float((altitude * degrees).item())
    scale, amax = float(scale), float(amax)
    rows, cols = a.shape
    device = a.device

    temp = torch.zeros((rows, cols), device=device)
    tempveg = torch.zeros((rows, cols), device=device)
    tempveg2 = torch.zeros((rows, cols), device=device)
    sh = torch.zeros((rows, cols), device=device)
    f = a.clone()
    vegsh = torch.zeros((rows, cols), device=device)

    sin_az, cos_az, tan_az = math.sin(az), math.cos(az), math.tan(az)
    sign_sin = math.copysign(1.0, sin_az) if sin_az != 0 else 0.0
    sign_cos = math.copysign(1.0, cos_az) if cos_az != 0 else 0.0
    ds_sin, ds_cos = abs(1.0 / sin_az), abs(1.0 / cos_az)
    rise = math.tan(alt) / scale
    steep = (
        math.pi / 4.0 <= az < 3.0 * math.pi / 4.0 or 5.0 * math.pi / 4.0 <= az < 7.0 * math.pi / 4.0
    )

    dx = dy = dz = 0.0
    index = 1
    while amax >= dz and abs(dx) < rows and abs(dy) < cols:
        if steep:
            dy = sign_sin * index
            dx = -1.0 * sign_cos * abs(round(index / tan_az))
            ds = ds_sin
        else:
            dy = sign_sin * abs(round(index * tan_az))
            dx = -1.0 * sign_cos * index
            ds = ds_cos
        dz = ds * index * rise

        tempveg.zero_()
        tempveg2.zero_()
        temp.zero_()
        adx, ady = abs(dx), abs(dy)
        xc1, xc2 = int((dx + adx) / 2.0), int(rows + (dx - adx) / 2.0)
        yc1, yc2 = int((dy + ady) / 2.0), int(cols + (dy - ady) / 2.0)
        xp1, xp2 = int(-((dx - adx) / 2.0)), int(rows - (dx + adx) / 2.0)
        yp1, yp2 = int(-((dy - ady) / 2.0)), int(cols - (dy + ady) / 2.0)
        tempveg[xp1:xp2, yp1:yp2] = vegdsm[xc1:xc2, yc1:yc2] - dz
        tempveg2[xp1:xp2, yp1:yp2] = vegdsm2[xc1:xc2, yc1:yc2] - dz
        temp[xp1:xp2, yp1:yp2] = a[xc1:xc2, yc1:yc2] - dz

        f = torch.max(f, temp)
        sh[f > a] = 1.0
        sh[f <= a] = 0.0
        above = tempveg > a
        vegsh = torch.max(vegsh, above.float() - (tempveg2 > a).float())
        vegsh[(vegsh * sh > 0.0)] = 0.0

        if index == 1.0:
            first = tempveg - temp
            first[first <= 0.0] = 1000.0
            vegsh[first < dz] = 1.0
            vegsh = vegsh * (vegdsm2 > a).float()
        index += 1.0

    sh = 1.0 - sh
    vegsh[vegsh > 0.0] = 1.0
    return sh, 1.0 - vegsh


@torch.no_grad()
def sky_view_factor(amax, build, vegdsm, vegdsm2, bush, scale) -> torch.Tensor:
    """The total Sky View Factor (float32, on `build`'s device) of a tile whose surface
    with buildings is `build` (m), vegetation surfaces `vegdsm`, `vegdsm2` and bushes `bush`
    as GLIDE-SOL prepares them, `amax` the highest point and `scale` pixels per metre."""
    no_bushes(bush)
    device = build.device
    svf = torch.zeros(build.shape, device=device, dtype=torch.float32)
    svfveg = torch.zeros(build.shape, device=device, dtype=torch.float32)
    altitudes = torch.tensor(BAND_ALTITUDES, device=device)
    patches = torch.tensor(PATCHES_IN_BAND, device=device)
    azimuths = _patch_azimuths(device)
    index = 0
    for i in range(len(BAND_ALTITUDES)):
        for _ in range(int(patches[i])):
            sh, vegsh = sky_shadow(
                amax, build, vegdsm, vegdsm2, azimuths[index], altitudes[i], scale
            )
            for k in range(ANNULI[i] + 1, ANNULI[i + 1] + 1):
                w = _annulus_weight(k, patches[i], device)
                svf.add_(sh, alpha=w)
                svfveg.add_(vegsh, alpha=w)
            index += 1
    svf[svf > 1.0] = 1.0
    svfveg[svfveg > 1.0] = 1.0
    transmissivity = torch.tensor(TREE_TRANSMISSIVITY, device=device)
    return svf - (1 - svfveg) * (1 - transmissivity)
