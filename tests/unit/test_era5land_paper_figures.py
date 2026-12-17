"""Data seams of the manuscript's figures (src/era5land/paper_figures.py), agreed with the
user on 2026-12-14: fidelity_rows, bss_rows, pooled_reliability, arm_rows, and a smoke
run of the figures on the repository's result files."""

from pathlib import Path

import pytest

from src.era5land.paper_figures import Interval, fidelity_rows


def _cmp(city, est, lo, hi):
    return {"strata": {"daytime": {city: {"mae_ratio": [est, lo, hi]}}}}


def test_fidelity_rows_reads_mae_and_both_references_per_city_and_population():
    verdict = {"mae": {"NAPOLI": 0.0855, "ROMA": 0.1020}}
    rows = fidelity_rows(
        verdict,
        single=(_cmp("NAPOLI", 0.93, 0.92, 0.94), _cmp("ROMA", 0.94, 0.93, 0.95)),
        ridge=(_cmp("NAPOLI", 0.07, 0.06, 0.08), _cmp("ROMA", 0.09, 0.08, 0.10)),
    )
    assert [(r.city, r.population) for r in rows] == [("NAPOLI", "training"), ("ROMA", "held_out")]
    assert rows[0].mae == 0.0855
    assert rows[1].vs_single == Interval(0.94, 0.93, 0.95)
    assert rows[1].vs_ridge == Interval(0.09, 0.08, 0.10)


def test_bss_rows_keep_an_unscored_threshold_with_its_event_days_and_no_score():
    from src.era5land.paper_figures import bss_rows

    verdict = {
        "event_days": {"ROMA": {"days": {"38.0": 169, "46.0": 2}}},
        "probabilistic": {
            "daytime": {
                "ROMA": {
                    "scored": {"38.0": {"bss": [0.969, 0.965, 0.973]}},
                    "not_evaluated": {"46.0": 2},
                }
            }
        },
    }
    rows = bss_rows(verdict)
    assert [(r.city, r.threshold, r.event_days) for r in rows] == [
        ("ROMA", 38.0, 169),
        ("ROMA", 46.0, 2),
    ]
    assert rows[0].bss == Interval(0.969, 0.965, 0.973)
    assert rows[1].bss is None


def _diagram(f, o, w, key="reference"):
    return {"diagram": {"forecast": f, key: o, "weight": w}}


def test_pooled_reliability_weights_each_bin_by_its_pixel_hours_and_skips_unscored_cities():
    from src.era5land.paper_figures import pooled_reliability

    verdict = {
        "probabilistic": {
            "daytime": {
                "A": {"scored": {"38.0": _diagram([0.1, 0.9], [0.0, 1.0], [1.0, 2.0])}},
                "B": {"scored": {"38.0": _diagram([0.3, 0.7], [1.0, 0.5], [3.0, 2.0])}},
                "C": {"scored": {}, "not_evaluated": {"38.0": 4}},
            }
        }
    }
    pooled = pooled_reliability(verdict, ["A", "B", "C"], 38.0)
    assert pooled.cities == ("A", "B")
    assert pooled.forecast == pytest.approx([0.25, 0.8])  # (0.1·1 + 0.3·3)/4, (0.9·2 + 0.7·2)/4
    assert pooled.reference == pytest.approx([0.75, 0.75])  # (0·1 + 1·3)/4, (1·2 + 0.5·2)/4
    assert pooled.weight == [4.0, 4.0]


def test_pooled_reliability_reads_verdicts_written_before_the_reference_key():
    """Verdicts on disk before issue #1 carry the frequency under the old key: one city
    in each spelling pools exactly as two in the new one."""
    from src.era5land.paper_figures import LEGACY_FREQUENCY_KEY, pooled_reliability

    verdict = {
        "probabilistic": {
            "daytime": {
                "A": {"scored": {"38.0": _diagram([0.1, 0.9], [0.0, 1.0], [1.0, 2.0])}},
                "B": {
                    "scored": {
                        "38.0": _diagram(
                            [0.3, 0.7], [1.0, 0.5], [3.0, 2.0], key=LEGACY_FREQUENCY_KEY
                        )
                    }
                },
            }
        }
    }
    pooled = pooled_reliability(verdict, ["A", "B"], 38.0)
    assert pooled.reference == pytest.approx([0.75, 0.75])


def test_pooled_reliability_is_none_when_no_city_scores_the_threshold():
    from src.era5land.paper_figures import pooled_reliability

    verdict = {"probabilistic": {"daytime": {"C": {"scored": {}, "not_evaluated": {"46.0": 0}}}}}
    assert pooled_reliability(verdict, ["C"], 46.0) is None


def test_arm_rows_give_both_criteria_per_held_out_city_with_each_arms_verdict_and_collapse():
    from src.era5land.paper_figures import arm_rows

    def verdict(c1, c2, collapse=None):
        v = {
            "daytime": {
                "criterion_1": {
                    "verdict": c1,
                    "cities": {"ROMA": {"spread_at_equal_distance": 0.99, "lo": 0.96, "hi": 1.01}},
                },
                "criterion_2": {
                    "verdict": c2,
                    "cities": {"ROMA": {"gap": -0.003, "lo": -0.004, "hi": -0.002}},
                },
            }
        }
        if collapse is not None:
            v["collapse"] = {"ratio": collapse, "collapsed": False}
        return v

    rows = arm_rows(
        {"ensemble": verdict("mixed", "fail"), "MC dropout": verdict("pass", "fail", 0.78)}
    )
    assert [(r.arm, r.city, r.criterion, r.verdict) for r in rows] == [
        ("ensemble", "ROMA", 1, "mixed"),
        ("ensemble", "ROMA", 2, "fail"),
        ("MC dropout", "ROMA", 1, "pass"),
        ("MC dropout", "ROMA", 2, "fail"),
    ]
    assert rows[0].value == Interval(0.99, 0.96, 1.01)
    assert rows[1].value == Interval(-0.003, -0.004, -0.002)
    assert rows[0].collapse_ratio is None
    assert rows[2].collapse_ratio == 0.78


@pytest.mark.skipif(
    not (Path(__file__).parents[2] / "docs/cee_manuscript/figures/data").is_dir(),
    reason="the paper's result files are archived on Zenodo, not in the public release",
)
def test_figures_render_from_the_repositorys_result_files(tmp_path):
    from scripts.make_paper_figures import main

    main(["--figures", "1", "2", "3", "4", "8", "--out", str(tmp_path)])
    for name in (
        "fig1_study_design",
        "fig2_example_maps",
        "fig3_fidelity",
        "fig4_calibration",
        "fig8_place_axis_arms",
    ):
        for ext in ("pdf", "svg", "png"):
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 0


def test_densest_window_finds_the_stride_aligned_window_with_most_hot_pixels_first_on_ties():
    import numpy as np

    from src.era5land.paper_figures import densest_window

    hot = np.zeros((8, 8), bool)
    hot[5:7, 5:7] = True  # 4 hot pixels in the window at (4, 4)
    hot[0, 0] = True  # 1 in the window at (0, 0)
    assert densest_window(hot, size=4, stride=4) == (4, 4)
    # overlapping windows: only those starting at row and column 4 reach rows/cols 5-6
    assert densest_window(hot, size=4, stride=2) == (4, 4)
    tie = np.zeros((8, 8), bool)
    tie[0, 0] = tie[7, 7] = True  # one pixel in (0, 0)'s window, one in (4, 4)'s
    assert densest_window(tie, size=4, stride=4) == (0, 0)
