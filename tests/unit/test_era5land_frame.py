import numpy as np
import pytest

from src.era5land.forcing import conditioning_names
from src.era5land.frame import Frame, fit_frame, static_features
from src.era5land.statics import channel_names

NAMES = channel_names()


def stack(h=6, w=5, seed=0, offset=0.0):
    """A static stack in `load_statics` order, with plausible values."""
    rng = np.random.default_rng(seed)
    x = {n: rng.uniform(0.2, 1.5, (h, w)) for n in NAMES}  # wind coefficients and the rest
    x["dem"] = 100.0 + offset + rng.uniform(0, 5, (h, w))
    x["building_dsm"] = x["dem"] + np.where(rng.uniform(size=(h, w)) > 0.6, 12.0, 0.0)
    x["trees"] = np.where(rng.uniform(size=(h, w)) > 0.7, 8.0, 0.0)
    x["walls"] = np.where(rng.uniform(size=(h, w)) > 0.5, 6.0, 0.0)
    x["wall_aspect"] = np.where(x["walls"] > 0, rng.uniform(0, 360, (h, w)), 0.0)
    for cls in (1, 2, 3, 4):
        x[f"landuse_{cls}"] = (rng.integers(1, 5, (h, w)) == cls).astype(float)
    x["hgt_minus_dem"] = -x["dem"] + 130.0
    return np.stack([x[n] for n in NAMES]).astype("float32")


def test_static_features_are_heights_above_ground_and_a_circular_wall_aspect():
    x = stack()
    feats, names = static_features(x, NAMES)
    get = dict(zip(names, feats))
    raw = dict(zip(NAMES, x))

    assert "building_dsm" not in names and "wall_aspect" not in names
    np.testing.assert_allclose(get["building_height"], raw["building_dsm"] - raw["dem"], atol=1e-4)
    wall = raw["walls"] > 0
    a = np.radians(raw["wall_aspect"])
    np.testing.assert_allclose(get["wall_aspect_sin"][wall], np.sin(a)[wall], atol=1e-6)
    np.testing.assert_allclose(get["wall_aspect_cos"][wall], np.cos(a)[wall], atol=1e-6)
    assert (get["wall_aspect_sin"][~wall] == 0).all() and (get["wall_aspect_cos"][~wall] == 0).all()
    np.testing.assert_array_equal(get["landuse_3"], raw["landuse_3"])


def test_the_absolute_terrain_height_is_read_but_not_an_input():
    # ADR 0018: DEM forms the building height, then is dropped (a city fingerprint).
    x = stack()
    raw = {n: x[i] for i, n in enumerate(NAMES)}
    raw["dem"][:] = 250.0
    raw["building_dsm"][:] = 262.0
    feats, names = static_features(np.stack([raw[n] for n in NAMES]), NAMES)

    assert "dem" not in names
    np.testing.assert_allclose(dict(zip(names, feats))["building_height"], 12.0)


def city(seed, offset, n_hours=50, valid_pixels=10, shape=(6, 5)):
    x = stack(*shape, seed=seed, offset=offset)
    rng = np.random.default_rng(seed)
    names = conditioning_names()
    cond = rng.normal(offset, 1.0, (n_hours, len(names))).astype("float32")
    return {"static": x, "conditioning": cond, "valid_pixels": valid_pixels, "hours": n_hours}


def test_the_frame_pools_cities_with_the_samplers_weights():
    """Each city weighs valid pixels × hours, as PatchDataset draws it, and within a
    city every pixel and hour counts once: the pooled statistics are those of the
    weighted mixture, here checked by brute force. Grids and hours differ, so neither
    pooling pixels flat nor dropping the hours factor would pass."""
    a = city(0, 0.0, n_hours=60, valid_pixels=10, shape=(6, 5))
    b = city(1, 40.0, n_hours=20, valid_pixels=90, shape=(4, 3))  # 10×60 : 90×20 = 1 : 3
    frame = fit_frame([a, b], NAMES, conditioning_names(), spatial_stride=1)

    def mixture(a_values, b_values):
        """Mean and std with city weights 1 : 3, every value equal within a city."""
        w = np.concatenate(
            [np.full(a_values.size, 1 / a_values.size), np.full(b_values.size, 3 / b_values.size)]
        )
        values = np.concatenate([a_values, b_values])
        mean = np.average(values, weights=w)
        return mean, np.sqrt(np.average((values - mean) ** 2, weights=w))

    fa, names = static_features(a["static"], NAMES)
    fb, _ = static_features(b["static"], NAMES)
    k = names.index("hgt_minus_dem")
    mean, std = mixture(fa[k].ravel(), fb[k].ravel())
    assert frame.static_mean[frame.static_names.index("hgt_minus_dem")] == pytest.approx(
        mean, rel=1e-6
    )
    assert frame.static_std[frame.static_names.index("hgt_minus_dem")] == pytest.approx(
        std, rel=1e-5
    )

    # One statistic per series, shared by every lag of the window.
    lagged = [i for i, n in enumerate(frame.conditioning_names) if n.startswith("t2m_c_")]
    j = frame.conditioning_names.index("t2m_c_+0h")
    mean, std = mixture(a["conditioning"][:, lagged].ravel(), b["conditioning"][:, lagged].ravel())
    assert frame.conditioning_mean[j] == pytest.approx(mean, rel=1e-5)
    assert frame.conditioning_std[j] == pytest.approx(std, rel=1e-5)
    assert {frame.conditioning_mean[i] for i in lagged} == {frame.conditioning_mean[j]}


def test_a_building_dsm_below_the_dem_is_refused():
    x = stack()
    x[NAMES.index("building_dsm"), 0, 0] = x[NAMES.index("dem"), 0, 0] - 5.0
    with pytest.raises(ValueError, match="below the DEM"):
        static_features(x, NAMES)


def test_a_stack_with_the_wrong_number_of_channels_is_refused():
    with pytest.raises(ValueError, match="static stack"):
        static_features(stack()[1:], NAMES)


def test_encoding_standardizes_scaled_channels_and_passes_the_rest_through():
    c = city(0, 0.0)
    frame = fit_frame([c], NAMES, conditioning_names(), spatial_stride=1)

    enc = frame.encode_static(c["static"])
    names = frame.static_names
    assert enc.shape == (len(names), *c["static"].shape[1:])
    k = names.index("hgt_minus_dem")
    assert enc[k].mean() == pytest.approx(0.0, abs=1e-5) and enc[k].std() == pytest.approx(
        1.0, rel=1e-4
    )
    feats, _ = static_features(c["static"], NAMES)
    for passthrough in ("landuse_2", "wall_aspect_sin"):
        np.testing.assert_array_equal(
            enc[names.index(passthrough)], feats[names.index(passthrough)]
        )

    v = frame.encode_conditioning(c["conditioning"][0])
    sin = frame.conditioning_names.index("wind_dir_sin_+0h")
    assert v[sin] == c["conditioning"][0][sin]


def test_a_constant_scaled_channel_is_refused():
    c = city(0, 0.0)
    c["static"][NAMES.index("hgt_minus_dem")] = 30.0
    with pytest.raises(ValueError, match="hgt_minus_dem"):
        fit_frame([c], NAMES, conditioning_names(), spatial_stride=1)


def test_the_frame_round_trips_through_yaml(tmp_path):
    frame = fit_frame([city(0, 0.0)], NAMES, conditioning_names(), spatial_stride=1)
    path = tmp_path / "frame.yaml"
    frame.save(path, provenance={"training_cities": ["X"]})

    back = Frame.load(path)
    assert back.static_names == frame.static_names
    np.testing.assert_allclose(back.static_mean, frame.static_mean)
    np.testing.assert_allclose(back.conditioning_std, frame.conditioning_std)
    assert back.provenance["training_cities"] == ["X"]


def test_inputs_in_another_channel_order_are_refused():
    frame = fit_frame([city(0, 0.0)], NAMES, conditioning_names(), spatial_stride=1)
    with pytest.raises(ValueError, match="channel"):
        frame.encode_static(city(0, 0.0)["static"], names=NAMES[::-1])


def test_a_conditioning_vector_the_frame_was_not_fitted_on_is_refused():
    """A frame fitted on another window would standardize the wrong entries; when the
    lengths happen to match nothing else would notice (ADR 0011 amendment changed the
    window from -6..+2 to -3..0 plus day-level terms)."""
    frame = fit_frame([city(0, 0.0)], NAMES, conditioning_names(), spatial_stride=1)
    frame.require_conditioning(conditioning_names())
    with pytest.raises(ValueError, match="conditioning"):
        frame.require_conditioning(conditioning_names()[::-1])
    with pytest.raises(ValueError, match="conditioning"):
        frame.require_conditioning(conditioning_names((-6, 2)))


def test_only_lagged_entries_share_a_series_statistic():
    """`t2m_c_-3h` .. `t2m_c_+0h` share one statistic; an entry without a lag suffix is
    its own series even when its name starts like another (a day-level term named
    `t2m_c_day` must not borrow the hourly T2M statistic)."""
    names = ["t2m_c_-1h", "t2m_c_+0h", "t2m_c_day"]
    rng = np.random.default_rng(0)
    cond = np.stack([rng.normal(20, 5, 50), rng.normal(20, 5, 50), rng.normal(80, 1, 50)], 1)
    c = city(0, 0.0) | {"conditioning": cond}
    frame = fit_frame([c], NAMES, names, spatial_stride=1)
    assert frame.conditioning_mean[0] == frame.conditioning_mean[1]
    assert frame.conditioning_mean[2] == pytest.approx(cond[:, 2].mean(), rel=1e-6)


def test_a_frame_with_the_current_static_channels_loads(tmp_path):
    frame = fit_frame([city(0, 0.0)], NAMES, conditioning_names(), spatial_stride=1)
    frame.save(tmp_path / "current.yaml")

    assert Frame.load(tmp_path / "current.yaml").static_names == frame.static_names


def test_a_frame_fitted_with_the_terrain_height_is_refused():
    # A frame (or checkpoint) from before ADR 0018 standardizes `dem` too, which the
    # encoder no longer emits: refuse it at load, not with a shape error in the network.
    frame = fit_frame([city(0, 0.0)], NAMES, conditioning_names(), spatial_stride=1)
    old = frame.to_dict()
    i = old["static_names"].index("trees")
    for key, value in (("static_names", "dem"), ("static_mean", 70.0), ("static_std", 116.0)):
        old[key] = old[key][:i] + [value] + old[key][i:]
    with pytest.raises(ValueError, match="refit the frame"):
        Frame.from_dict(old)
