"""Full-domain maps from patches (`src.era5land.blending`, ADR 0017 Q26)."""

import numpy as np


def test_blending_patches_cut_from_one_field_gives_that_field_back_edges_included():
    """Patches that agree where they overlap must blend into exactly the field they came
    from: any offset, missed edge strip or weight that does not sum to one shows up."""
    from src.era5land.blending import blend, domain_origins

    shape, patch = (300, 520), 256
    rng = np.random.default_rng(0)
    field = rng.normal(size=(2, *shape)).astype("float32")  # e.g. one member's mu and sigma
    origins = domain_origins(shape, patch=patch, stride=128)
    patches = np.stack([field[:, r : r + patch, c : c + patch] for r, c in origins])
    np.testing.assert_allclose(blend(patches, origins, shape), field, rtol=1e-5, atol=1e-6)


def test_overlapping_patches_are_weighted_towards_their_centres():
    from src.era5land.blending import blend

    patches = np.stack([np.zeros((1, 256, 256)), np.ones((1, 256, 256))]).astype("float32")
    out = blend(patches, np.array([[0, 0], [0, 128]]), (256, 384))[0]
    # the overlap runs from the second half of patch 0 to the first half of patch 1
    assert out[128, 129] < 0.05 and out[128, 254] > 0.95
    np.testing.assert_allclose(out[:, 192], 0.5, atol=0.01)
