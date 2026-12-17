import subprocess

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from src.era5land.forcing import solar_geometry
from src.era5land.glide_sol_code import read_at_commit
from src.era5land.shadows import (
    SHADOW_FUNCTION,
    Tile,
    TileInputs,
    city_tiles,
    commit_option,
    glide_sol_tiles,
    load_shadow_function,
    metfiles_dir,
    read_tile,
    shadow_codes,
    tile_cuts,
    tile_sun,
    tiles_from_metfiles,
    training_chain_split,
    write_shadow_day,
)

TRANSFORM = from_origin(661651.1595, 5110351.549, 3.0, 3.0)
CRS = "EPSG:32632"


def test_tiles_are_glide_sols_windows_with_a_halo_clipped_at_the_domain_edge():
    tiles = glide_sol_tiles((100, 60), row_splits=[50], col_splits=[30], halo=10)

    assert [t.core for t in tiles] == [
        (0, 50, 0, 30),
        (0, 50, 30, 60),
        (50, 100, 0, 30),
        (50, 100, 30, 60),
    ]
    assert [t.padded for t in tiles] == [
        (0, 60, 0, 40),
        (0, 60, 20, 60),
        (40, 100, 0, 40),
        (40, 100, 20, 60),
    ]


@pytest.mark.parametrize(
    "city, year, shape, cuts",
    [
        # measured on the first delivery's metfile names (docs/research/era5land_reference.md
        # §1.4: shape rows x cols, split rows / cols); ROMA 2013 and 2022 ran on 16 tiles (F8)
        ("BOLOGNA", 2018, (4267, 6582), ([2134], [3291])),
        ("NAPOLI", 2018, (6724, 6749), ([3362], [3375])),
        ("PALERMO", 2018, (4070, 4087), ([2035], [2044])),
        ("PESCARA", 2018, (5090, 5674), ([2545], [2837])),
        ("ROMA", 2014, (6865, 6889), ([3433], [3445])),
        ("ROMA", 2013, (6865, 6889), ([1717, 3433, 5149], [1723, 3445, 5167])),
        ("ROMA", 2022, (6865, 6889), ([1717, 3433, 5149], [1723, 3445, 5167])),
        ("TORINO", 2018, (4747, 4762), ([2374], [2381])),
        ("TRENTO", 2018, (3480, 1647), ([870, 1740, 2610], [])),
        ("VENEZIA", 2018, (5539, 5522), ([2770], [2761])),
    ],
)
def test_city_tiles_follow_the_first_delivery_runs(city, year, shape, cuts):
    assert tile_cuts(city_tiles(city, year, shape)) == cuts


def test_the_shadow_function_is_taken_from_the_glide_sol_source(tmp_path):
    src = tmp_path / "solweig.py"
    src.write_text(
        "import os\n"
        "def unrelated():\n    raise RuntimeError\n\n"
        "@torch.no_grad()\n"
        f"def {SHADOW_FUNCTION}(a, *args):\n    return math.pi * torch.ones(1) + np.zeros(1)\n"
    )
    shadow = load_shadow_function(src, commit=None)
    assert float(shadow.fn(None)[0]) == pytest.approx(np.pi)
    assert len(shadow.sha256) == 64
    assert shadow.tags()["shadow_function_sha256"] == shadow.sha256
    src.write_text("def something_else():\n    pass\n")
    with pytest.raises(ValueError, match=SHADOW_FUNCTION):
        load_shadow_function(src, commit=None)


def test_a_pinned_commit_is_read_from_git_not_from_the_working_copy(tmp_path):
    # GLIDE-SOL's working copy moved from 4822883 to 99027ba during the recompute of
    # 2026-10-29 (shadow_sun_check README §6): the function must come from the commit
    # that made the targets, whatever is checked out.
    repo = tmp_path / "glide"
    (repo / "src").mkdir(parents=True)
    src = repo / "src" / "solweig.py"

    def git(*args):
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        return out.stdout.strip()

    def version(value):
        src.write_text(f"def {SHADOW_FUNCTION}(a):\n    return {value}\n")

    git("init", "-q")
    version(1)
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
    pinned = git("rev-parse", "HEAD")
    version(2)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "two")
    version(3)  # uncommitted

    shadow = load_shadow_function(src, commit=pinned[:7])
    assert shadow.fn(None) == 1
    assert shadow.commit == pinned
    assert load_shadow_function(src, commit=None).fn(None) == 3
    assert load_shadow_function(src, commit=None).commit.endswith("-dirty")
    with pytest.raises(ValueError, match="deadbee"):
        load_shadow_function(src, commit="deadbee")
    text, full = read_at_commit(src, pinned[:7])
    assert (text, full) == (f"def {SHADOW_FUNCTION}(a):\n    return 1\n", pinned)
    with pytest.raises(ValueError, match=f"not found in .*{pinned[:7]}"):
        read_at_commit(repo / "src" / "missing.py", pinned[:7])


def test_the_command_line_commit_none_means_the_working_copy():
    assert commit_option("none") is None
    assert commit_option("None") is None
    assert commit_option("4822883") == "4822883"


def test_a_decorator_whose_effect_would_be_lost_is_refused(tmp_path):
    src = tmp_path / "solweig.py"
    src.write_text(f"@functools.lru_cache\ndef {SHADOW_FUNCTION}(a):\n    return a\n")
    with pytest.raises(ValueError, match="decorators"):
        load_shadow_function(src, commit=None)


def write(path, data, nodata=None):
    profile = dict(
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype="float32",
        crs=CRS,
        transform=TRANSFORM,
        nodata=nodata,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype("float32"), 1)


@pytest.fixture
def city_dir(tmp_path):
    h, w = 40, 30
    dsm = np.full((h, w), 200.0)
    dsm[5, 5] = -3.0  # GLIDE-SOL clamps the DSM at zero
    dsm[6, 6] = np.nan  # and turns non-finite values into zero
    dem = np.full((h, w), 190.0)
    trees = np.zeros((h, w))
    trees[10, 10] = 12.0
    trees[11, 11] = -1.0  # negative tree heights are zeroed
    write(tmp_path / "Building_DSM.tif", dsm)
    write(tmp_path / "DEM.tif", dem)
    write(tmp_path / "Trees.tif", trees, nodata=0.0)
    write(tmp_path / "Walls.tif", np.zeros((h, w)), nodata=0.0)
    write(tmp_path / "Aspect.tif", np.full((h, w), 180.0), nodata=0.0)
    return tmp_path


def test_tile_inputs_are_read_as_glide_sol_reads_them(city_dir):
    tile = Tile(core=(0, 20, 0, 30), padded=(0, 30, 0, 30))
    t = read_tile(city_dir, tile, device="cpu")

    assert t.dsm.shape == (30, 30)
    assert float(t.dsm[5, 5]) == 0.0 and float(t.dsm[6, 6]) == 0.0
    # The vegetation the function sees is GLIDE-SOL's vegdsm: tree + DSM, 0 without a
    # tree (utci_process.py:1244-1247, passed at :2182-2183). Not tree + DEM (issue #36).
    assert float(t.vegdsm[10, 10]) == pytest.approx(212.0)  # tree + dsm
    assert float(t.vegdsm2[10, 10]) == pytest.approx(203.0)  # tree / 4 + dsm
    assert float(t.vegdsm[11, 11]) == 0.0 and float(t.vegdsm2[11, 11]) == 0.0  # no tree
    assert float(t.vegdsm[20, 20]) == 0.0 and float(t.vegdsm2[20, 20]) == 0.0
    # bush and amaxvalue still come from tree + DEM (utci_process.py:1241-1243, 1249)
    assert float(t.bush.abs().max()) == 0.0  # DEM 190 > 0 everywhere: no bush
    assert t.amaxvalue == pytest.approx(202.0)  # max of the DSM (200) and tree + DEM (202)
    assert float(t.aspect[0, 0]) == pytest.approx(np.pi)  # radians
    assert t.scale == pytest.approx(1 / 3.0)


def test_the_sun_is_glide_sols_at_the_tiles_lower_left_corner(city_dir):
    tile = Tile(core=(0, 20, 0, 30), padded=(0, 30, 0, 30))
    t = read_tile(city_dir, tile, device="cpu")
    # Minute steps across sunrise, so some suns fall within 1° of the horizon.
    times = pd.date_range("2018-07-15 03:30", "2018-07-15 05:30", freq="min").values

    alt, az = tile_sun(t, times)

    # Lower-left corner of the core: x of column 0, y of row 20; DEM median > 0 -> 3 m.
    lon, lat = rasterio.warp.transform(CRS, "EPSG:4326", [TRANSFORM.c], [TRANSFORM.f - 20 * 3.0])
    ref_alt, ref_az = solar_geometry(times - np.timedelta64(30, "m"), lat[0], lon[0], altitude=3.0)
    np.testing.assert_allclose(az, ref_az)
    above = ref_alt >= 1.0
    np.testing.assert_allclose(alt[above], ref_alt[above], atol=1e-9)
    # GLIDE-SOL caps the zenith at 89° when the sun is within 1° of the horizon.
    near = (ref_alt > 0) & (ref_alt < 1.0)
    assert near.sum() > 3
    assert (alt[near] == 1.0).all()
    below = ref_alt < 0
    np.testing.assert_allclose(alt[below], ref_alt[below], atol=1e-9)  # untouched


def test_the_sun_altitude_is_the_median_dem_when_that_is_not_positive():
    tile = Tile(core=(0, 4, 0, 4), padded=(0, 4, 0, 4))
    flat = np.zeros((4, 4))

    def sun_altitude(dem):
        return TileInputs.from_arrays(flat, dem, flat, flat, flat, tile, 1 / 3, None).sun_altitude_m

    assert sun_altitude(np.full((4, 4), 50.0)) == 3.0
    # A DEM at or below sea level is clamped to 0 first, so the median is 0.
    assert sun_altitude(np.full((4, 4), -2.0)) == 0.0


def pixelwise_shadow(calls):
    """Stand-in for GLIDE-SOL's function: lit where the DSM is low, vegetation-lit where
    there is no tree. Pixelwise, so any misplaced crop shows; records each call."""

    def fn(a, vegdsm, vegdsm2, azimuth, altitude, scale, amaxvalue, bush, walls, aspect):
        calls.append((float(amaxvalue), azimuth, altitude, tuple(a.shape)))
        sh = (a < 100).float()
        vegsh = (vegdsm <= 0).float()  # vegdsm is 0 exactly where there is no tree
        return vegsh, sh, None, None, None, None, None, None

    return fn


def test_codes_mosaic_each_tiles_core_and_are_zero_with_the_sun_down():
    calls = []
    h, w = 24, 20
    rng = np.random.default_rng(0)
    dsm = rng.uniform(0, 200, (h, w)).astype("float32")
    tree = np.where(rng.uniform(size=(h, w)) > 0.7, 5.0, 0.0).astype("float32")
    zeros = np.zeros_like(dsm)
    tiles = glide_sol_tiles((h, w), [12], [10], halo=3)
    inputs = []
    for tile in tiles:
        r0, r1, c0, c1 = tile.padded
        crop = (slice(r0, r1), slice(c0, c1))
        inputs.append(
            TileInputs.from_arrays(
                dsm[crop], zeros[crop], tree[crop], zeros[crop], zeros[crop], tile, 1 / 3.0, None
            )
        )
    altitude = np.tile([30.0, 0.0], (len(tiles), 1))
    azimuth = np.full_like(altitude, 120.0)

    codes = shadow_codes(pixelwise_shadow(calls), inputs, (h, w), altitude, azimuth)

    expected = (dsm < 100).astype("uint8") + 2 * (tree <= 0).astype("uint8")
    np.testing.assert_array_equal(codes[0], expected)
    assert (codes[1] == 0).all()  # sun down: no direct beam anywhere
    assert len(calls) == 4  # one call per tile, only for the daytime hour
    for (amax, az, alt, shape), tile in zip(calls, tiles):
        r0, r1, c0, c1 = tile.padded
        assert shape == (r1 - r0, c1 - c0)
        assert amax == pytest.approx(max(dsm[r0:r1, c0:c1].max(), tree[r0:r1, c0:c1].max()))
        assert (az, alt) == (120.0, 30.0)


def test_a_shadow_day_is_written_in_the_store_layout(tmp_path):
    codes = np.random.default_rng(1).integers(0, 4, (24, 40, 30)).astype("uint8")
    profile = dict(crs=CRS, transform=TRANSFORM)
    dst = tmp_path / "SHADOW_20180715.tif"

    write_shadow_day(dst, codes, profile, tags={"glide_sol_function_sha256": "abc"})

    with rasterio.open(dst) as f:
        np.testing.assert_array_equal(f.read(), codes)
        assert f.dtypes[0] == "uint8"
        assert f.block_shapes[0] == (256, 256)  # aligned with the target store (ADR 0015)
        assert f.interleaving == rasterio.enums.Interleaving.band
        assert f.compression == rasterio.enums.Compression.zstd
        assert f.tags()["glide_sol_function_sha256"] == "abc"
        assert f.descriptions[13] == "13:00 UTC"
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.gpu
@pytest.mark.integration
def test_glide_sols_own_function_casts_both_shadows_away_from_the_sun(tmp_path):
    """A 30 m block and a 10 m tree on flat ground, sun from the south at 45°: each
    casts its shadow northward (lower rows), and the two shadows get their own bits."""
    h, w = 60, 40
    dsm, trees = np.zeros((h, w)), np.zeros((h, w))
    dsm[40:45, 5:10] = 30.0
    trees[40, 30] = 10.0
    write(tmp_path / "Building_DSM.tif", dsm)
    write(tmp_path / "DEM.tif", np.zeros((h, w)))
    write(tmp_path / "Trees.tif", trees, nodata=0.0)
    write(tmp_path / "Walls.tif", np.zeros((h, w)), nodata=0.0)
    write(tmp_path / "Aspect.tif", np.zeros((h, w)), nodata=0.0)
    fn = load_shadow_function().fn
    tiles = glide_sol_tiles((h, w), [30], [], halo=10)
    inputs = [read_tile(tmp_path, t, device="cuda") for t in tiles]
    sun = np.ones((len(tiles), 1))

    code = shadow_codes(fn, inputs, (h, w), altitude=45.0 * sun, azimuth=180.0 * sun)[0]

    assert (code[35:40, 5:10] == 2).all()  # 30 m at 45° -> 10 px north of the block
    assert (code[46:50, 5:10] == 3).all()  # south of it: sunlit
    assert code[38, 30] == 1  # north of the tree: vegetation shadow
    assert code[42, 30] == 3
    assert code[10, 20] == 3  # open ground


@pytest.mark.gpu
@pytest.mark.integration
def test_open_ground_rising_toward_the_sun_is_sunlit(tmp_path):
    """Issue #36: tree-free ground that rises 0.5 m per pixel toward the sun (south), DSM
    equal to the DEM, sun from the south at 60°. Nothing casts a shadow, so every pixel
    is sunlit; with tree + DEM as the vegetation, the next pixel's DEM stood above this
    pixel's DSM and the whole slope came out as vegetation shadow."""
    h, w = 60, 40
    ground = np.repeat(np.arange(h, dtype="float64")[:, None] * 0.5 + 40.0, w, axis=1)
    write(tmp_path / "Building_DSM.tif", ground)
    write(tmp_path / "DEM.tif", ground)
    write(tmp_path / "Trees.tif", np.zeros((h, w)), nodata=0.0)
    write(tmp_path / "Walls.tif", np.zeros((h, w)), nodata=0.0)
    write(tmp_path / "Aspect.tif", np.zeros((h, w)), nodata=0.0)
    fn = load_shadow_function().fn
    tiles = glide_sol_tiles((h, w), [30], [], halo=10)
    inputs = [read_tile(tmp_path, t, device="cuda") for t in tiles]
    sun = np.ones((len(tiles), 1))

    code = shadow_codes(fn, inputs, (h, w), altitude=60.0 * sun, azimuth=180.0 * sun)[0]

    assert (code == 3).all()


def write_metfiles(directory, windows):
    directory.mkdir(parents=True)
    for r0, r1, c0, c1 in windows:
        (directory / f"metfile_{r0}_{r1}_{c0}_{c1}.txt").write_text("")
    return directory


def test_tiles_are_read_from_the_runs_metfile_names(tmp_path):
    """The re-run of 2026-10-13 uses 16 tiles: the layout comes from the run itself."""
    windows = [(r, r + 50, c, c + 30) for r in (0, 50) for c in (0, 30)]
    d = write_metfiles(tmp_path / "metfiles_era5-land_X_2018_05_01_0__2018_09_30_23", windows)
    tiles = tiles_from_metfiles(d, (100, 60))
    assert sorted(t.core for t in tiles) == sorted(windows)
    assert tiles == glide_sol_tiles((100, 60), [50], [30])  # same halo, same order


@pytest.mark.parametrize(
    "windows",
    [
        [(0, 100, 0, 60), (0, 50, 0, 30)],  # two layouts mixed (first delivery, ROMA 2013)
        [(0, 50, 0, 60)],  # a gap: the lower half is missing
        [(0, 50, 0, 60), (50, 90, 0, 60)],  # the last tile stops short of the edge
        [(0, 50, 0, 30), (0, 50, 30, 60), (50, 100, 0, 20), (50, 100, 20, 60)],  # staggered
    ],
)
def test_metfiles_that_do_not_partition_the_domain_are_refused(tmp_path, windows):
    d = write_metfiles(tmp_path / "m", windows)
    with pytest.raises(ValueError, match="partition"):
        tiles_from_metfiles(d, (100, 60))


def test_a_malformed_metfile_name_is_refused(tmp_path):
    d = write_metfiles(tmp_path / "m", [(0, 100, 0, 60)])
    (d / "metfile_0_100_0_60_extra.txt").write_text("")
    with pytest.raises(ValueError, match="partition"):
        tiles_from_metfiles(d, (100, 60))


def test_the_metfile_directory_is_the_one_of_the_year(tmp_path):
    for y in (2013, 2023):
        (tmp_path / f"metfiles_era5-land_X_20130101_20231231_{y}_05_01_0__{y}_09_30_23").mkdir()
    assert metfiles_dir(tmp_path, 2023).name.endswith("2023_05_01_0__2023_09_30_23")
    with pytest.raises(FileNotFoundError):
        metfiles_dir(tmp_path, 2018)


@pytest.mark.parametrize(
    "shape, row_cuts, col_cuts",
    [
        # the `fc` runs' metfile names (docs/research/glide_sol_tiling.md): Trento's tiles are
        # closer to square as 8 x 2; Napoli's 6749 columns leave one pixel for the first band
        ((3480, 1647), [435, 870, 1305, 1740, 2175, 2610, 3045], [824]),
        ((6724, 6749), [1681, 3362, 5043], [1688, 3375, 5062]),
    ],
)
def test_the_training_chain_splits_a_domain_as_its_runs_did(shape, row_cuts, col_cuts):
    assert training_chain_split(shape) == (row_cuts, col_cuts)


def test_computed_walls_and_aspect_overlay_the_archive_in_a_tile(city_dir, tmp_path):
    computed = tmp_path / "computed"
    computed.mkdir()
    (city_dir / "Walls.tif").rename(tmp_path / "unused.tif")
    write(computed / "Walls.tif", np.full((40, 30), 4.0), nodata=0.0)
    write(computed / "Aspect.tif", np.full((40, 30), 90.0), nodata=0.0)
    tile = Tile(core=(0, 20, 0, 30), padded=(0, 30, 0, 30))

    t = read_tile(city_dir, tile, device="cpu", computed_dir=computed)

    assert float(t.walls[0, 0]) == 4.0
    assert float(t.aspect[0, 0]) == pytest.approx(np.pi / 2)  # computed, not the archive's 180°
    assert float(t.vegdsm[10, 10]) == pytest.approx(212.0)  # the rest from the archive
