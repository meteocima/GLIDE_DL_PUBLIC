"""Walls and wall aspect of a city, as GLIDE-SOL makes them before a run
(`runtime._precompute_walls_aspect` at the training commit, its fast path): building walls
where a pixel's 8-neighbour maximum of the building height exceeds it by `WALL_LIMIT`,
terrain walls where the terrain rises by that much across a pixel, and the aspect of every
wall pixel from the Horn gradient of the surface (DSM)."""

import numpy as np
from scipy.ndimage import maximum_filter

WALL_LIMIT = 1.0  # m; GLIDE-SOL's `walllimit`

_NEIGHBOURS = np.ones((3, 3), dtype=np.uint8)
_NEIGHBOURS[1, 1] = 0


def building_walls(height: np.ndarray, limit: float = WALL_LIMIT) -> np.ndarray:
    """Height (m) of the wall at each pixel of a building-height grid: how far its tallest
    neighbour rises above it, kept where at least `limit`; the outer ring is 0."""
    walls = maximum_filter(height, footprint=_NEIGHBOURS, mode="reflect").astype(np.float32)
    walls -= height.astype(np.float32)
    walls[walls < limit] = 0.0
    walls[[0, -1], :] = 0.0
    walls[:, [0, -1]] = 0.0
    return walls


def horn_gradients(z: np.ndarray, dy: float, dx: float) -> tuple:
    """Horn's 3 × 3 derivatives (dz/dy, dz/dx), float32, the grid's edge repeated."""
    p = np.pad(np.asarray(z, dtype=np.float32), 1, mode="edge")
    nw, n, ne = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    w, e = p[1:-1, :-2], p[1:-1, 2:]
    sw, s, se = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dzdx = ((ne + 2.0 * e + se) - (nw + 2.0 * w + sw)) / (8.0 * dx)
    dzdy = ((sw + 2.0 * s + se) - (nw + 2.0 * n + ne)) / (8.0 * dy)
    return dzdy.astype(np.float32), dzdx.astype(np.float32)


def walls_and_aspect(dsm: np.ndarray, dem: np.ndarray, dy: float, dx: float) -> tuple:
    """Walls (m) and wall aspect (degrees, 0 = north, clockwise; 0 off the walls), float32,
    from the surface `dsm` and the terrain `dem` (m) on a grid of `dy` × `dx` m."""
    dy, dx = (float(v) if float(v) > 0 else 1.0 for v in (dy, dx))
    relative = dsm - dem
    relative[relative < 0.0] = 0.0
    fy, fx = horn_gradients(dem, dy, dx)
    terrain = np.hypot(fx, fy) * max(dx, dy)
    terrain[terrain < WALL_LIMIT] = 0.0
    walls = np.maximum(building_walls(relative), terrain.astype(np.float32, copy=False))

    sy, sx = horn_gradients(dsm, dy, dx)
    degrees = -np.degrees(np.arctan2(sy, sx))
    degrees[degrees < 0] += 360.0
    aspect = np.where(walls > 0, degrees.astype(np.float32), np.float32(0.0))
    return walls.astype(np.float32, copy=False), aspect.astype(np.float32, copy=False)
