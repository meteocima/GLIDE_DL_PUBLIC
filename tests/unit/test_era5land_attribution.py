"""Input attribution (ADR 0019, issue #23): the pure pieces, on toy models."""

import numpy as np
import pytest


def _orderings(n_groups, n_pairs, seed=0):
    from src.era5land.attribution import antithetic_orderings

    return antithetic_orderings(n_groups, n_pairs, np.random.default_rng(seed))


def test_group_shapley_of_an_additive_model_is_each_groups_own_effect():
    """v(S) = Σ_{g∈S} c_g: whatever the orderings, each group gets exactly c_g, per pixel."""
    from src.era5land.attribution import group_shapley

    c = np.array([[1.0, -2.0], [0.5, 0.0], [3.0, 4.0]])  # 3 groups, 2 "pixels"

    def value(coalitions, ref):
        return coalitions.astype(float) @ c

    phi = group_shapley(value, 3, _orderings(3, 2))
    assert phi == pytest.approx(c)


def test_group_shapley_splits_a_pure_interaction_evenly_and_is_efficient():
    """v(S) = 1 if both a and b are in S: Shapley gives 1/2 each and 0 to the bystander,
    exactly with one antithetic pair; the values sum to v(all) − v(none)."""
    from src.era5land.attribution import group_shapley

    def value(coalitions, ref):
        return (coalitions[:, 0] & coalitions[:, 2]).astype(float)[:, None]

    phi = group_shapley(value, 3, _orderings(3, 1, seed=3))
    assert phi[:, 0] == pytest.approx([0.5, 0.0, 0.5])
    assert phi.sum(axis=0) == pytest.approx([1.0])


def test_each_antithetic_pair_shares_its_reference_and_reverses_the_order():
    orderings = _orderings(5, 3)
    assert len(orderings) == 6
    for (p, r), (q, s) in zip(orderings[::2], orderings[1::2]):
        assert r == s
        assert list(q) == list(p)[::-1]
        assert sorted(p) == list(range(5))
    assert len({r for _, r in orderings}) == 3


EXPECTATIONS = "docs/research/issue23_attribution/expectations.yaml"


def _sample(fill, p=4):
    import torch

    from src.era5land.forcing import conditioning_names
    from src.era5land.statics import channel_names

    return {
        "static": torch.full((1, len(channel_names()), p, p), fill),
        "svf": torch.full((1, 1, p, p), fill),
        "shadow": torch.full((1, 6, p, p), fill),
        "conditioning": torch.full((1, len(conditioning_names())), fill),
    }


def test_the_seventeen_groups_partition_every_input_channel():
    from src.era5land.attribution import load_groups

    groups = load_groups(EXPECTATIONS)
    assert [g.name for g in groups][:3] == ["buildings", "trees", "landuse"]
    assert len(groups) == 17
    for key, n in (("static", 22), ("svf", 1), ("shadow", 6), ("conditioning", 53)):
        owned = sorted(i for g in groups for i in g.channels.get(key, ()))
        assert owned == list(range(n)), key


def test_compose_takes_a_groups_channels_from_the_sample_and_the_rest_from_the_reference():
    import numpy as np

    from src.era5land.attribution import compose, load_groups
    from src.era5land.forcing import conditioning_names
    from src.era5land.statics import channel_names

    groups = load_groups(EXPECTATIONS)
    names = [g.name for g in groups]
    coalitions = np.zeros((2, len(groups)), dtype=bool)
    coalitions[1, names.index("buildings")] = True
    coalitions[1, names.index("shadow_memory")] = True
    coalitions[1, names.index("temperature")] = True
    out = compose(_sample(1.0), _sample(0.0), coalitions, groups)

    assert float(out["static"][0].sum()) == 0  # empty coalition: all reference
    static = out["static"][1, :, 0, 0].tolist()
    from_sample = {n for n, v in zip(channel_names(), static) if v == 1}
    assert from_sample == {"building_dsm", "dem", "walls", "wall_aspect"}
    assert out["svf"][1].sum() == 0
    assert out["shadow"][1, :, 0, 0].tolist() == [0, 0, 1, 1, 1, 1]
    cond = {n for n, v in zip(conditioning_names(), out["conditioning"][1].tolist()) if v == 1}
    assert cond == {f"t2m_c_{lag}h" for lag in ("-3", "-2", "-1", "+0")}


@pytest.mark.parametrize("nu", [2.3, 5.0, 31.0])
def test_survival_table_matches_scipy_within_1e6(nu):
    import torch
    from scipy.stats import t

    from src.era5land.attribution import SurvivalTable

    table = SurvivalTable(nu)
    mu = torch.tensor([30.0, 30.0, 40.0, 20.0, 31.9, 32.0], dtype=torch.float64)
    sigma = torch.tensor([0.01, 0.5, 2.0, 0.03, 0.2, 1e-4], dtype=torch.float64)
    got = table(mu, sigma, 32.0)
    want = t.sf((32.0 - mu.numpy()) / sigma.numpy(), nu)
    assert got.numpy() == pytest.approx(want, abs=1e-6)
    far = float(table(torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.01]), 32.0))
    assert far == pytest.approx(t.sf(3200.0, nu), rel=1e-3)  # far beyond the table


def test_expected_gradients_of_a_linear_model_sum_weight_times_displacement_per_region():
    """f(x) = Σ_channels w·x per pixel: EG over a region is Σ_region w·(x − r) per group,
    whatever α and the number of draws."""
    import numpy as np
    import torch

    from src.era5land.attribution import expected_gradients, load_groups

    groups = load_groups(EXPECTATIONS)
    torch.manual_seed(0)
    x, r = _sample(0.0), _sample(0.0)
    w = {}
    for key in x:
        x[key] = torch.randn_like(x[key])
        r[key] = torch.randn_like(r[key])
        w[key] = torch.randn(x[key].shape[1:])

    def fn(batch):
        out = sum(
            (batch[k] * w[k]).sum(dim=1)
            if batch[k].dim() == 4
            else (batch[k] * w[k]).sum(dim=1)[:, None, None].expand(-1, 4, 4)
            for k in batch
        )
        return out[:, None]  # [B, 1 output, H, W]

    regions = torch.zeros(2, 4, 4, dtype=torch.bool)
    regions[0, :2] = True
    regions[1, 2:] = True
    eg = expected_gradients(fn, x, [r], groups, regions, n_draws=3, rng=np.random.default_rng(0))
    assert eg.shape == (2, 1, len(groups))

    contrib = {}
    for k in x:
        d = (x[k] - r[k])[0] * w[k]
        contrib[k] = d if d.dim() == 3 else d[:, None, None].expand(-1, 4, 4)
    for ri in range(2):
        for gi, g in enumerate(groups):
            want = sum(
                float(contrib[k][list(idx)][:, regions[ri]].sum()) for k, idx in g.channels.items()
            )
            assert float(eg[ri, 0, gi]) == pytest.approx(want, rel=1e-4, abs=1e-4)


def test_cascading_randomization_resets_layers_from_the_output_side():
    import torch

    from src.era5land.attribution import cascade_randomize

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
    before = [p.detach().clone() for p in model.parameters()]
    once = cascade_randomize(model, 1, seed=1)
    twice = cascade_randomize(model, 2, seed=1)
    changed = lambda m: [not torch.equal(a, b) for a, b in zip(before, m.parameters())]  # noqa: E731
    assert changed(once) == [False, False, False, False, True, True]
    assert changed(twice) == [False, False, True, True, True, True]
    assert not any(changed(model))  # the original is untouched


def test_class_sums_weight_pixels_and_pool_cities_below_the_minimum():
    import numpy as np

    from src.era5land.attribution import ClassSums

    sums = ClassSums(group_names=["a", "b"], outputs=["median"])
    codes = np.array([[5, 5], [1, 0]], dtype=np.uint8)  # canyon, canyon, inland water, roof
    deep = np.array([[True, False], [False, False]])
    phi = np.zeros((2, 1, 2, 2))
    phi[0, 0] = [[2.0, -4.0], [1.0, 9.0]]
    phi[1, 0] = [[1.0, 1.0], [0.0, 9.0]]
    weight = np.array([[1.0, 3.0], [1.0, 1.0]])
    sums.add(phi, codes, deep, weight, city="ROMA", stratum="daytime")
    cell = sums.cell("canyon", "daytime", "median", city="ROMA")
    assert cell.mean_abs == pytest.approx([(2 + 12) / 4, 1.0])
    assert cell.mean_signed == pytest.approx([(2 - 12) / 4, 1.0])
    assert (cell.patches, cell.pixels) == (1, 2)
    assert sums.cell("deep_canyon", "daytime", "median", city="ROMA").mean_abs == pytest.approx(
        [2, 1]
    )
    assert sums.cell("canyon", "all", "median", city="ROMA").pixels == 2  # strata pooled
    pooled = sums.cell("canyon", "daytime", "median")
    assert pooled.mean_abs == pytest.approx(cell.mean_abs)
    assert not pooled.meets(patches=20, pixels=5000)
    assert pooled.share(["a", "b"]) == pytest.approx([3.5 / 4.5, 1 / 4.5])


def _cell(**mean_abs):
    from src.era5land.attribution import Cell

    names = list(mean_abs)
    return Cell(
        names, np.array(list(mean_abs.values())), np.array(list(mean_abs.values())), 30, 9000
    )


class _Member:
    """A member's summary: `cells[(class, stratum, output, city)]`."""

    def __init__(self, cells):
        self.cells = cells

    def cell(self, cls, stratum, output, city=None):
        return self.cells[(cls, stratum, output, city)]

    def cities(self):
        return ["ROMA", "TRENTO"]


def test_judge_reads_held_not_robust_and_not_held_from_the_members():
    from src.era5land.expectations import judge

    expectation = {
        "id": "E4",
        "class": "under_canopy",
        "stratum": "daytime",
        "output": "median",
        "among": "static",
        "claim": {"greater": ["trees", "buildings"]},
    }
    families = {"static": ["trees", "buildings"]}

    def member(trees, buildings):
        return _Member(
            {("under_canopy", "daytime", "median", None): _cell(trees=trees, buildings=buildings)}
        )

    held = judge(expectation, [member(2, 1)] * 3 + [member(1, 2)], families)
    assert held["outcome"] == "held" and held["members_true"] == 3
    weak = judge(expectation, [member(9, 1)] + [member(1, 2)] * 3, families)
    assert weak["outcome"] == "not robust"  # mean 3 > 1.75, one member of four
    assert judge(expectation, [member(1, 2)] * 4, families)["outcome"] == "not held"


def test_judge_needs_every_class_of_a_list_and_reports_cells_below_the_minimum():
    from src.era5land.attribution import Cell
    from src.era5land.expectations import judge

    expectation = {
        "id": "E7",
        "class": "land",
        "stratum": "night",
        "output": "median",
        "among": "conditioning",
        "claim": {"first_two": ["longwave", "temperature"]},
    }
    families = {"conditioning": ["longwave", "temperature", "wind"]}
    land = ["under_canopy", "open_field"]
    good = _cell(longwave=3, temperature=2, wind=1)
    bad = _cell(longwave=3, temperature=1, wind=2)
    cells = {(c, "night", "median", None): good for c in land}
    assert (
        judge(expectation, [_Member(cells)] * 4, families, classes={"land": land})["outcome"]
        == "held"
    )
    cells[("open_field", "night", "median", None)] = bad
    assert (
        judge(expectation, [_Member(cells)] * 4, families, classes={"land": land})["outcome"]
        == "not held"
    )
    thin = Cell(["longwave", "temperature", "wind"], np.ones(3), np.ones(3), 3, 100)
    cells = {(c, "night", "median", None): thin for c in land}
    out = judge(
        expectation,
        [_Member(cells)] * 4,
        families,
        classes={"land": land},
        minimum={"patches": 20, "pixels": 5000},
    )
    assert out["outcome"] == "not evaluated"


def test_judge_reads_the_city_with_the_largest_share():
    from src.era5land.expectations import judge

    expectation = {
        "id": "E10",
        "class": "all",
        "stratum": "all",
        "output": "median",
        "among": "static",
        "claim": {"city_with_largest_share": {"group": "height_offset", "city": "TRENTO"}},
    }
    families = {"static": ["height_offset", "svf"]}
    cells = {
        ("all", "all", "median", "ROMA"): _cell(height_offset=1, svf=9),
        ("all", "all", "median", "TRENTO"): _cell(height_offset=5, svf=5),
    }
    assert judge(expectation, [_Member(cells)] * 4, families)["outcome"] == "held"


def test_select_patches_takes_n_per_city_and_utc_hour_from_the_evaluation_sample():
    import numpy as np
    import pandas as pd

    from src.era5land.attribution import select_patches

    times = [
        pd.date_range("2022-06-01", periods=24 * 5, freq="h").values,  # 5 days
        pd.date_range("2023-07-01", periods=24 * 2, freq="h").values,  # 2 days
    ]
    idx = select_patches(["ROMA", "TRENTO"], times, k=4, per_hour=3, seed=0)
    assert len(idx) == 2 * 24 * 3 and idx == sorted(set(idx))
    first = [i for i in idx if i < 24 * 5 * 4]
    hours = pd.DatetimeIndex(times[0][[i // 4 for i in first]]).hour
    assert np.bincount(hours, minlength=24).tolist() == [3] * 24
    assert all(24 * 5 * 4 <= i < 24 * 7 * 4 for i in idx if i not in first)
    assert idx == select_patches(["ROMA", "TRENTO"], times, k=4, per_hour=3, seed=0)
    assert idx != select_patches(["ROMA", "TRENTO"], times, k=4, per_hour=3, seed=1)


def test_every_claim_of_the_tagged_file_is_judged_without_error():
    """Each expectation of the tagged file runs through `judge` on cells that exist (all
    shares equal), so no claim kind is unknown to the code."""
    import yaml

    from src.era5land.attribution import load_groups
    from src.era5land.expectations import judge

    spec = yaml.safe_load(open(EXPECTATIONS))
    groups = load_groups(EXPECTATIONS)
    names = [g.name for g in groups]
    families = {f: [g.name for g in groups if g.family == f] for f in ("static", "conditioning")}

    class Everywhere:
        def cell(self, cls, stratum, output, city=None):
            return _cell(**{n: 1.0 for n in names})

        def cities(self):
            return ["ROMA", "TRENTO"]

    classes = {k: spec["classes"][k] for k in ("land", "urban")}
    for e in spec["expectations"]:
        out = judge(e, [Everywhere()] * 4, families, classes, spec["minimum_per_cell"])
        assert out["outcome"] in {"held", "not robust", "not held"}, (e["id"], out)


def test_a_class_list_is_judged_on_the_classes_that_meet_the_minimum():
    """The file: a claim is "not evaluated" only when all its cells are below the minimum."""
    from src.era5land.attribution import Cell
    from src.era5land.expectations import judge

    expectation = {
        "id": "E7",
        "class": "land",
        "stratum": "night",
        "output": "median",
        "among": "conditioning",
        "claim": {"first_two": ["longwave", "temperature"]},
    }
    families = {"conditioning": ["longwave", "temperature", "wind"]}
    thin = Cell(["longwave", "temperature", "wind"], np.array([1.0, 2, 3]), np.ones(3), 3, 100)
    cells = {
        ("open_field", "night", "median", None): _cell(longwave=3, temperature=2, wind=1),
        ("courtyard", "night", "median", None): thin,  # would fail, but is too small
    }
    out = judge(
        expectation,
        [_Member(cells)] * 4,
        families,
        classes={"land": ["open_field", "courtyard"]},
        minimum={"patches": 20, "pixels": 5000},
    )
    assert out["outcome"] == "held"
    assert [s.split(":")[0] for s in out["skipped"]] == ["courtyard"]


def test_compose_refuses_a_channel_owned_by_two_groups():
    from src.era5land.attribution import Group, compose, load_groups

    groups = load_groups(EXPECTATIONS)
    clash = [*groups, Group("again", "static", {"svf": (0,)})]
    with pytest.raises(ValueError, match="two groups"):
        compose(_sample(1.0), _sample(0.0), np.zeros((1, len(clash)), dtype=bool), clash)


def test_the_hot_stratum_is_kept_apart_from_the_pooled_one():
    from src.era5land.attribution import ClassSums

    sums = ClassSums(group_names=["a"], outputs=["median"])
    codes = np.array([[5, 5]], dtype=np.uint8)
    phi = np.ones((1, 1, 1, 2))
    w = np.ones((1, 2))
    sums.add(phi, codes, np.zeros((1, 2), bool), w, city="ROMA", stratum="daytime")
    sums.add(phi, codes, np.zeros((1, 2), bool), w, city="ROMA", stratum="hot", pool=False)
    assert sums.cell("canyon", "hot", "median").pixels == 2
    assert sums.cell("canyon", "all", "median").pixels == 2  # not 4


def test_e3_memory_must_weigh_at_least_one_percent_of_the_static_groups():
    """ADR 0019 §25 (clarification of 2026-12-16, before any attribution): E3's
    `memory_positive` reads share(shadow_memory) >= 1 % among the static groups."""
    from src.era5land.expectations import judge

    expectation = {
        "id": "E3",
        "class": "canyon",
        "stratum": "daytime",
        "output": "median",
        "among": "static",
        "claim": {"ordered": ["current_shadow", "shadow_memory"], "memory_positive": True},
    }
    families = {"static": ["current_shadow", "shadow_memory", "svf"]}

    def members(memory):
        cell = _cell(current_shadow=50.0, shadow_memory=memory, svf=50.0 - memory)
        return [_Member({("canyon", "daytime", "median", None): cell})] * 4

    assert judge(expectation, members(2.0), families)["outcome"] == "held"  # 2 %
    assert judge(expectation, members(0.5), families)["outcome"] == "not held"  # 0.5 %


def test_an_ablated_group_is_needed_when_its_mae_worsens_by_more_than_three_percent():
    """ADR 0019 §22: needed = MAE above the same-hardware control by more than 3 %."""
    from src.era5land.attribution import ablation_verdicts

    out = ablation_verdicts({"control": 0.100, "no_svf": 0.1031, "no_lags": 0.1029}, "control")
    assert out["no_svf"] == {"mae": 0.1031, "ratio": pytest.approx(1.031), "needed": True}
    assert out["no_lags"]["needed"] is False
    assert "control" not in out
