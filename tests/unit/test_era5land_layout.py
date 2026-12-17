import pytest

from src.era5land.layout import VARIANTS, store_paths, variant_paths


def test_each_reference_variant_names_its_inputs_and_its_runs(tmp_path):
    p = variant_paths("fc", "NAPOLI", tmp_path)
    assert p.inputs == tmp_path / "NAPOLI_for_solweig_fc"
    assert p.runs == tmp_path / "runs_fc" / "NAPOLI"
    assert variant_paths("base", "NAPOLI", tmp_path).inputs == tmp_path / "NAPOLI_for_solweig"
    assert set(VARIANTS) == {"base", "uhi", "fc"}


def test_only_the_first_delivery_lacks_the_uhi_cycle():
    assert [v for v, spec in VARIANTS.items() if not spec.has_uhi] == ["base"]


def test_an_unknown_variant_is_an_error(tmp_path):
    with pytest.raises(KeyError):
        variant_paths("v9", "NAPOLI", tmp_path)
    with pytest.raises(KeyError):
        store_paths("v9", tmp_path)


def test_each_variant_has_its_own_store_and_shadows(tmp_path):
    p = store_paths("fc", tmp_path)
    assert (p.root, p.shadows) == (tmp_path / "fc", tmp_path / "fc" / "shadows")


def test_only_the_fc_rerun_reads_its_tiles_from_the_metfiles():
    assert [v for v, spec in VARIANTS.items() if spec.tiles_from_metfiles] == ["fc"]
