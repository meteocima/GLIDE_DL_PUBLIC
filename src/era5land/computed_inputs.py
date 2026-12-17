"""Computed inputs: what a GLIDE-SOL run makes for itself, made here for a city that has
the preprocessor's statics but no run (issue #24; ADR 0018 amendment of 2026-12-16;
`CONTEXT.md`, Computed input), by GLIDE-DL's own code (`GlideDlInputs`, `physics`, ADR 0020),
equal bit for bit to GLIDE-SOL's at `TRAINING_CHAIN_COMMIT`:

- walls and wall aspect as `runtime._precompute_walls_aspect` makes them, over the whole
  domain: building walls from `findwalls` on DSM − DEM, terrain steps from the DEM's Horn
  gradient, the larger of the two, aspect from the DSM's gradient where there is a wall;
- the Sky View Factor as `utci_process.compute_utci` makes it: `shadow.svf_calculator` on
  each of the training chain's 16 tiles (`shadows.training_chain_split`) with its halo,
  the core kept.

GLIDE-SOL's own code for the same inputs, the parity tests' oracle, is
`glide_sol_oracle.GlideSolInputs`; a new city's way into the store, under a verification record
of the fingerprint (`GlideDlInputs.fingerprint`), is `new_city_store.prepare_city` (both
research code, outside the model-only release: issue #64).
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch

from src.era5land.digests import source_sha256
from src.era5land.layout import TRAINING_CHAIN_COMMIT
from src.era5land.shadows import glide_sol_tiles, training_chain_split


def _read_as_glide_sol(path: Path, window=None, clamp: bool = False) -> np.ndarray:
    """A raster as GLIDE-SOL reads it: float32, nodata and non-finite values 0, negative
    values 0 with `clamp` (runtime.py:350-361, utci_process.py:640-651, 690-693)."""
    with rasterio.open(path) as src:
        a = src.read(1, window=window, masked=False).astype("float32")
        if src.nodata is not None:
            a[a == src.nodata] = 0.0
    a[~np.isfinite(a)] = 0.0
    return np.where(a < 0.0, np.float32(0.0), a) if clamp else a


def tile_sky_view_factor(raster_dir: Path, total, device="cuda", tiles=None) -> np.ndarray:
    """The total Sky View Factor of a city, tile by tile as GLIDE-SOL computes it: each tile
    (by default the training chain's 16) on its padded window, its inputs prepared as
    GLIDE-SOL prepares them (utci_process.py:1240-1247), `total(amax, build, vegdsm, vegdsm2,
    bush, scale)` run on it and its core kept; NaN outside the tiles asked for."""
    raster_dir = Path(raster_dir)
    with rasterio.open(raster_dir / "Building_DSM.tif") as src:
        shape, scale = src.shape, 1.0 / src.transform.a
    if tiles is None:
        tiles = glide_sol_tiles(shape, *training_chain_split(shape))
    out = np.full(shape, np.nan, dtype="float32")
    for tile in tiles:
        r0, r1, c0, c1 = tile.padded
        window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)

        def tensor(name, clamp=False, window=window):
            a = _read_as_glide_sol(raster_dir / f"{name}.tif", window, clamp)
            return torch.from_numpy(a).to(device)

        build = tensor("Building_DSM", clamp=True)
        tree = tensor("Trees")
        dem = tensor("DEM", clamp=True)
        tree[tree < 0.0] = 0.0  # in place before the SVF (utci_process.py:1240)
        vegdem = tree + dem
        vegdem2 = torch.add(tree * 0.25, dem)
        bush = torch.logical_not(vegdem2 * vegdem) * vegdem
        vegdsm = tree + build
        vegdsm[vegdsm == build] = 0
        vegdsm2 = tree * 0.25 + build
        vegdsm2[vegdsm2 == build] = 0
        amaxvalue = torch.maximum(build.max(), vegdem.max())
        with torch.no_grad():
            svf = total(amaxvalue, build, vegdsm, vegdsm2, bush, scale)
        rows, cols = tile.core_in_padded()
        R0, R1, C0, C1 = tile.core
        out[R0:R1, C0:C1] = svf[rows, cols].float().cpu().numpy()
    return out


# GLIDE-DL's own computation of the inputs (ADR 0020, D20-D22), equal bit for bit to
# GLIDE-SOL's at the training commit (tests/unit/test_era5land_physics_*.py,
# tests/integration/test_physics_parity.py), whose oracle is `glide_sol_oracle.GlideSolInputs`.
CODE = "glide-dl"


def physics_digests() -> dict:
    """SHA-256 of the normalized source of GLIDE-DL's computation of the inputs: an edit to
    any of it voids a verification record."""
    from src.era5land.physics import svf as svf_module
    from src.era5land.physics import walls as walls_module

    return {
        **{m.__name__: source_sha256(m) for m in (walls_module, svf_module)},
        **{
            f.__qualname__: source_sha256(f)
            for f in (_read_as_glide_sol, tile_sky_view_factor, GlideDlInputs.walls_aspect)
        },
    }


@dataclass(frozen=True)
class GlideDlInputs:
    """Walls, wall aspect and the Sky View Factor of a city computed by GLIDE-DL's own code
    (`src/era5land/physics`), with the same interface as the oracle
    `glide_sol_oracle.GlideSolInputs`."""

    def walls_aspect(self, raster_dir: Path) -> tuple:
        """Walls (m) and wall aspect (degrees, 0 = north) on the city's grid, float32."""
        from src.era5land.physics.walls import walls_and_aspect

        raster_dir = Path(raster_dir)
        dsm = _read_as_glide_sol(raster_dir / "Building_DSM.tif")
        dem = _read_as_glide_sol(raster_dir / "DEM.tif", clamp=True)
        with rasterio.open(raster_dir / "Building_DSM.tif") as src:
            px_w, px_h = src.transform.a, src.transform.e
        dx = abs(px_w) if px_w != 0.0 else 1.0
        dy = abs(px_h) if px_h != 0.0 else dx
        return walls_and_aspect(dsm, dem, dy, dx)

    def sky_view_factor(self, raster_dir: Path, device="cuda", tiles=None) -> np.ndarray:
        """The total Sky View Factor on the city's grid, float32, tile by tile."""
        from src.era5land.physics.svf import sky_view_factor

        return tile_sky_view_factor(raster_dir, sky_view_factor, device, tiles)

    def fingerprint(self, device="cuda") -> dict:
        """What identifies a computation: GLIDE-DL's code and its digests, the GLIDE-SOL
        commit it equals, the GPU model and the torch and CUDA versions."""
        device = torch.device(device)
        return {
            "code": CODE,
            "commit": TRAINING_CHAIN_COMMIT,  # the GLIDE-SOL commit the code equals
            "sha256": physics_digests(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }


def load_computed_inputs() -> GlideDlInputs:
    """GLIDE-DL's computation of a new city's inputs (the default everywhere since ADR 0020)."""
    return GlideDlInputs()


COMPUTED_DIR = "computed"  # beside the city's statics.tif: computed Walls.tif, Aspect.tif
PROVENANCE_FILE = "computed_inputs.json"
SVF_FILE = "SVF.tif"


def write_glide_sol_raster(dst: Path, data: np.ndarray, profile: dict) -> None:
    """Float32, nodata 0, on the city's grid, as `_precompute_walls_aspect` writes it."""
    partial = dst.with_name(dst.name + ".partial")
    with rasterio.open(
        partial, "w", driver="GTiff", dtype="float32", count=1, width=data.shape[1],
        height=data.shape[0], nodata=0.0, tiled=True, blockxsize=256, blockysize=256,
        compress="zstd", **profile,
    ) as out:  # fmt: skip
        out.write(data[None])
    os.replace(partial, dst)
