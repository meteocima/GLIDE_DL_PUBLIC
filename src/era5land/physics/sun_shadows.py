"""Building and vegetation shadows cast by the sun, as GLIDE-SOL casts them
(`solweig.shadowingfunction_wallheight_23` at the training commit): the surface is shifted
step by step towards the sun and lowered by the sun's rise over each step; a pixel is in
building shadow where a shifted surface rises above it, and in vegetation shadow where the
shifted canopy layer (`vegdsm`, its trunk zone `vegdsm2`) passes above it.

Only the two shadows GLIDE-DL uses are computed: GLIDE-SOL's function also returns the wall
shadows and the shadow volumes, which need the walls and their aspect. Bushes are left out:
GLIDE-SOL passes none for the shadows of a run's inputs (`shadows.TileInputs`). Every scalar
is a float32 tensor on the surface's device, as there, so the result is the same bit for
bit on that device."""

import numpy as np
import torch


@torch.no_grad()
def sun_shadows(a, vegdsm, vegdsm2, azimuth: float, altitude: float, scale: float, amax):
    """`(sh, vegsh)`, 1 where the pixel is sunlit, for a sun at `azimuth`, `altitude`
    (degrees) over the surface `a` (m) with `scale` pixels per metre and highest point
    `amax` (m)."""
    device = a.device
    degrees = torch.tensor(np.pi / 180.0, device=device)
    azimuth = torch.tensor(azimuth, device=device) * degrees
    altitude = torch.tensor(altitude, device=device) * degrees
    rows, cols = a.shape
    one, zero = torch.tensor(1.0, device=device), torch.tensor(0.0, device=device)

    shifted = torch.zeros((rows, cols), device=device)
    canopy = torch.zeros((rows, cols), device=device)
    trunk = torch.zeros((rows, cols), device=device)
    last_canopy = torch.zeros((rows, cols), device=device)
    last_trunk = torch.zeros((rows, cols), device=device)
    vegsh = torch.zeros((rows, cols), device=device)
    sh = torch.zeros((rows, cols), device=device)
    f = a

    quarter = torch.tensor(np.pi / 4.0, device=device)
    steep = bool(
        ((quarter <= azimuth) and (azimuth < 3 * quarter))
        or ((5 * quarter <= azimuth) and (azimuth < 7 * quarter))
    )
    sin_az, cos_az, tan_az = torch.sin(azimuth), torch.cos(azimuth), torch.tan(azimuth)
    sign_sin, sign_cos = torch.sign(sin_az), torch.sign(cos_az)
    ds = torch.abs(1 / sin_az) if steep else torch.abs(1 / cos_az)
    rise = torch.tan(altitude) / scale

    dx = dy = dz = dz_prev = torch.tensor(0.0, device=device)
    index = 0
    while (amax >= dz) and (torch.abs(dx) < rows) and (torch.abs(dy) < cols):
        if steep:
            dy = sign_sin * index
            dx = -1 * sign_cos * torch.abs(torch.round(index / tan_az))
        else:
            dy = sign_sin * torch.abs(torch.round(index * tan_az))
            dx = -1 * sign_cos * index
        dz = (ds * index) * rise
        for t in (canopy, trunk, shifted, last_canopy, last_trunk):
            t.zero_()

        adx, ady = torch.abs(dx), torch.abs(dy)
        xc1, xc2 = int((dx + adx) / 2), int(rows + (dx - adx) / 2)
        yc1, yc2 = int((dy + ady) / 2), int(cols + (dy - ady) / 2)
        xp1, xp2 = -int((dx - adx) / 2), int(rows - (dx + adx) / 2)
        yp1, yp2 = -int((dy - ady) / 2), int(cols - (dy + ady) / 2)
        source = (slice(xc1, xc2), slice(yc1, yc2))
        target = (slice(xp1, xp2), slice(yp1, yp2))
        canopy[target] = vegdsm[source] - dz
        trunk[target] = vegdsm2[source] - dz
        shifted[target] = a[source] - dz
        last_canopy[target] = vegdsm[source] - dz_prev
        last_trunk[target] = vegdsm2[source] - dz_prev
        dz_prev = dz

        f = torch.maximum(f, shifted)
        sh = torch.where(f > a, one, zero)
        passes = (
            (canopy > a).float()
            + (trunk > a).float()
            + (last_canopy > a).float()
            + (last_trunk > a).float()
        )
        passes = torch.where(passes == 4, zero, passes)  # all of it above: no shadow there
        passes = torch.where(passes > 0, one, passes)
        vegsh = torch.maximum(vegsh, passes)
        vegsh = torch.where(vegsh * sh > 0, zero, vegsh)
        index += 1

    vegsh = torch.where(vegsh > 0, one, vegsh)
    return 1 - sh, 1 - vegsh
