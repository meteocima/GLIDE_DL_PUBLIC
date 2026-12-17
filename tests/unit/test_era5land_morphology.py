"""Street-scale morphological classes of ADR 0019 (§11-15, thresholds of the tagged
expectations file), on hand-built 3 m rasters."""

import numpy as np
import pytest
import yaml

EXPECTATIONS = "docs/research/issue23_attribution/expectations.yaml"


@pytest.fixture
def spec():
    return yaml.safe_load(open(EXPECTATIONS))["classes"]


def _scene():
    """A 120 × 120 scene: a street between two 15 m blocks, a courtyard, a pond by a
    building, open sea far away, a tree, open land."""
    n = 120
    height = np.zeros((n, n))
    trees = np.zeros((n, n))
    landuse = np.full((n, n), 2)  # vegetation
    svf = np.full((n, n), 0.95)
    height[5:15, 5:40] = 15.0  # block north
    height[19:29, 5:40] = 15.0  # block south: street rows 15-18 (4 px, 12 m)
    landuse[15:19, 5:40] = 1
    svf[15:19, 5:40] = 0.3
    height[40:47, 60:67] = 8.0  # ring of buildings around a 3 × 3 courtyard
    height[42:45, 62:65] = 0.0
    landuse[42:45, 62:65] = 1
    landuse[50:53, 5:8] = 3  # pond 2 px south of a building
    height[47:50, 5:8] = 6.0
    landuse[100:120, 100:120] = 3  # sea, > 100 m from any building
    trees[80, 80] = 6.0
    return height, trees, landuse, svf


def test_classify_puts_each_pixel_of_the_scene_in_its_class(spec):
    from src.era5land.morphology import classify

    height, trees, landuse, svf = _scene()
    out = classify(height, trees, landuse, svf, spec["thresholds"])
    names = out.names
    at = lambda r, c: names[out.codes[r, c]]  # noqa: E731

    assert at(10, 10) == "roof"
    assert at(16, 20) == "canyon" and out.deep_canyon[16, 20]  # H/W = 15/12
    assert at(43, 63) == "courtyard"
    assert at(51, 6) == "inland_water"
    assert at(110, 110) == "sea_open_water"
    assert at(80, 80) == "under_canopy"
    assert at(29, 20) == "against_building"  # 3 m south of the south block
    assert at(80, 100) == "open_field"
    assert list(names) == ["roof", *spec["order"]]


def test_a_wide_street_is_not_a_canyon_and_a_low_one_not_deep(spec):
    from src.era5land.morphology import classify

    height, trees, landuse, svf = _scene()
    height[19:29, 5:40] = 0.0
    height[25:35, 5:40] = 4.0  # street now 10 px = 30 m: beyond the 20 m search
    landuse[15:25, 5:40] = 1
    svf[15:25, 5:40] = 0.6
    out = classify(height, trees, landuse, svf, spec["thresholds"])
    assert out.names[out.codes[20, 20]] == "urban_open_space"
    height[25:35, 5:40] = 0.0
    height[19:29, 5:40] = 7.0  # back to 12 m wide, H = (15 + 7)/2 = 11: H/W 0.92
    out = classify(height, trees, landuse, svf, spec["thresholds"])
    assert out.names[out.codes[16, 20]] == "canyon" and not out.deep_canyon[16, 20]
