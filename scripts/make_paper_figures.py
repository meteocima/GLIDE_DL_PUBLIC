"""Figures of the GLIDE-DL manuscript that come from the protocol's result files.

    uv run python scripts/make_paper_figures.py [--figures 1 2 3 4 5 6 7 8] [--style nature|copernicus]

Each figure is written as PDF and SVG (vector) and PNG at 600 dpi into
docs/cee_manuscript/figures/. Sources (docs/cee_manuscript/manuscript_plan.md §5):
- 1, study design: `figures/data/city_centres.json`, written by
  `scripts/compute_city_centres.py` from the store; coastlines Natural Earth 1:50m (cartopy);
- 2, what the emulator returns: `figures/data/fig2_roma_2022072611.npz`, written on a GPU by
  `scripts/compute_example_maps.py`;
- 3, deterministic fidelity: `ens_verdict.json` (MAE) and the `compare_arms.py` reports of
  the delivered ensemble against a single member and the ridge
  (docs/research/ens_fc_v5_evaluation/);
- 4, exceedance probabilities: `ens_verdict.json` (BSS, event days, reliability bins);
- 5, confirmatory criterion 1 (forcing and new-city axes) and 7, errors under WRF-Italy by
  lead band (secondary): the confirmatory run's `verdict.json`
  (docs/research/issue55_confirmatory/);
- 6, confirmatory criterion 2 on the new cities: `figures/data/fig6_discard_curves.json`,
  written by `scripts/compute_discard_curves.py` from the run's `days.pkl` (CPU), and the
  verdict;
- 8, the place axis per arm (exploratory): `ens_verdict.json` and the second round's
  `*_verdict.json` (docs/research/issue56_round2/eval/results/).
Daytime, the primary stratum, throughout. Tables: src/era5land/paper_figures.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402

from src.era5land.evaluation import LEAD_BANDS as EVALUATION_LEAD_BANDS  # noqa: E402
from src.era5land.paper_figures import (  # noqa: E402
    PRIMARY,
    Interval,
    arm_rows,
    bss_rows,
    error_rows,
    fidelity_rows,
    forcing_axis_rows,
    new_city_rows,
    pooled_reliability,
)
from src.era5land.sampling import store_city  # noqa: E402
from src.utils.cee_protocol import (  # noqa: E402
    CEE_HELD_OUT_CITIES,
    CEE_THRESHOLDS,
    CEE_TRAINING_CITIES,
)

REPO = Path(__file__).resolve().parents[1]
V5 = REPO / "docs/research/ens_fc_v5_evaluation"
ROUND2 = REPO / "docs/research/issue56_round2/eval/results"
CONFIRMATORY = REPO / "docs/research/issue55_confirmatory/verdict.json"

# Cities in the store's spelling (the reports' keys), named as the protocol names them.
NAMES = {store_city(c): c for c in (*CEE_TRAINING_CITIES, *CEE_HELD_OUT_CITIES)}
TRAINING = tuple(map(store_city, CEE_TRAINING_CITIES))
HELD_OUT = tuple(map(store_city, CEE_HELD_OUT_CITIES))
POPULATION_OF = {c: "training" for c in TRAINING} | {c: "held_out" for c in HELD_OUT}
QUANTIZATION_MAE = 0.075  # °C, the reference's LERC bound (ADR 0017 "Quantities")

# Reference palette (dataviz skill, light mode): two categorical slots, neutral inks.
COLOUR = {"training": "#257de0", "held_out": "#f47230", "new": "#00b894"}  # slots 1-3
INK, INK_2, GRID = "#191919", "#666666", "#d9d9d9"
POPULATION = {"training": "training cities", "held_out": "held-out cities", "new": "new cities"}

# Figure rules: CEE's formatting guidelines (manuscript_plan.md §16, 2026-12-17; they prevail:
# lettering 8-12 pt, no titles inside the illustration, lines ≥ 0.3 pt) over the rules of
# 2026-12-14 (manuscript_plan.md §12): Nature Research figure guide (vector with
# editable text, Arial/Helvetica, panel letters bold lowercase, width
# 89/183 mm, height ≤ 170 mm, no background gridlines, RGB, colour-blind safe) and
# Copernicus (≥ 300 dpi, width ≥ 8 cm, one font family, legend inside the figure, panels
# "(a)", PDF figure ≤ 2 MB). Nimbus Sans is the Helvetica-metric URW font of this host.
_HELVETICA = (
    "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
    "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
)
FONT = "DejaVu Sans"
if all(Path(f).exists() for f in _HELVETICA):
    for f in _HELVETICA:
        font_manager.fontManager.addfont(f)
    FONT = "Nimbus Sans"
WIDTH = 183 / 25.4  # in, double column
# CEE formatting guidelines (manuscript_plan.md §16): lettering Helvetica or Arial 8-12 pt,
# minimal variation of type size; the panel letters one point larger.
TEXT, LETTER = 8, 9
PANEL = {"nature": "{}", "copernicus": "({})"}
STYLE = {"panel": PANEL["nature"]}

plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": TEXT,
        "xtick.labelsize": TEXT,
        "ytick.labelsize": TEXT,
        "legend.fontsize": TEXT,
        "svg.fonttype": "none",
        "svg.hashsalt": "glide-dl",
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": TEXT,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _panel(ax, letter: str, title: str = "", pad: float = 4):
    """Panel letter (`LETTER` pt bold, lowercase; "(a)" for Copernicus) left of a `TEXT` pt
    title, `pad` points above the axes."""
    ax.set_title(title, loc="left", pad=pad)
    ax.annotate(  # on the title's baseline: `pad` points above the axes, like the title
        STYLE["panel"].format(letter) + " ",
        xy=(0, 1.0),
        xycoords="axes fraction",
        xytext=(0, pad - 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=LETTER,
        fontweight="bold",
        color=INK,
    )


def _city_axis(ax, cities, gap_before=(HELD_OUT[0],)):
    """Cities top to bottom, training first, a gap before each group (held-out, new)."""
    y = {}
    pos = 0.0
    for c in cities:
        if c in gap_before and pos:
            pos += 0.6
        y[c] = -pos
        pos += 1
    ax.set_yticks(list(y.values()), [NAMES.get(c, c.title()) for c in y])
    ax.set_ylim(min(y.values()) - 0.7, 0.7)
    return y


def _dot(ax, x, y, colour, interval=None):
    if interval is not None:
        ax.plot(
            [interval.lo, interval.hi], [y, y], color=colour, linewidth=2, solid_capstyle="round"
        )
    ax.plot(
        [x], [y], "o", color=colour, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6
    )


def _key(marker: str, label: str, filled: bool = True):
    """A legend entry for a marker shape in the neutral ink, filled or hollow."""
    return plt.Line2D(
        [],
        [],
        marker=marker,
        linestyle="",
        color=INK_2,
        markersize=3.5,
        markerfacecolor=INK_2 if filled else "white",
        label=label,
    )


def _legend(fig, populations=("training", "held_out"), extra=()):
    """The populations' colours, then any marker keys, below the panels."""
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=COLOUR[p], label=POPULATION[p])
        for p in populations
    ] + list(extra)
    if not extra:
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
        return
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.16, 1, 1))


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):  # vector for the journal, PNG at 600 dpi for drafts
        # no date and a fixed SVG id salt, so an unchanged figure rewrites the same bytes
        meta = {"svg": {"Date": None}, "pdf": {"CreationDate": None}, "png": {}}[ext]
        fig.savefig(out / f"{name}.{ext}", dpi=600, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def figure_3(out: Path):
    """Deterministic fidelity: daytime MAE per city, and the paired MAE ratio of the
    ensemble to a single member and to the ridge baseline, 2022-2023."""
    rows = fidelity_rows(
        _load(V5 / "ens_verdict.json"),
        single=(_load(V5 / "ens_vs_single_test.json"), _load(V5 / "ens_vs_single_held.json")),
        ridge=(_load(V5 / "ens_vs_ridge_test.json"), _load(V5 / "ens_vs_ridge_held.json")),
    )
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.6), sharey=True)
    y = _city_axis(axes[0], [r.city for r in rows])
    for r in rows:
        c = COLOUR[r.population]
        _dot(axes[0], r.mae, y[r.city], c)
        _dot(axes[1], r.vs_single.estimate, y[r.city], c, r.vs_single)
        _dot(axes[2], r.vs_ridge.estimate, y[r.city], c, r.vs_ridge)
    axes[0].axvline(QUANTIZATION_MAE, color=INK_2, linestyle="--", linewidth=0.8)
    axes[0].text(QUANTIZATION_MAE, 0.55, " quantization", color=INK_2, fontsize=TEXT, va="bottom")
    axes[0].set_xlim(0, None)
    axes[1].axvline(1.0, color=INK_2, linewidth=0.8)
    _panel(axes[0], "a", "MAE of the median")
    _panel(axes[1], "b", "ensemble / single member")
    _panel(axes[2], "c", "ensemble / ridge regression")
    axes[0].set_xlabel("MAE (°C)")
    axes[1].set_xlabel("MAE ratio")
    axes[2].set_xlabel("MAE ratio")
    _legend(fig)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, "fig3_fidelity")


def figure_4(out: Path):
    """Exceedance probabilities: (a) Brier skill against the hourly sample climatology per
    city and threshold, unscored thresholds marked with their event days; (b) reliability
    diagrams pooled over the training and the held-out cities."""
    verdict = _load(V5 / "ens_verdict.json")
    rows = bss_rows(verdict)
    fig, axes = plt.subplots(
        2, len(CEE_THRESHOLDS), figsize=(WIDTH, 5.3), gridspec_kw={"height_ratios": [1.25, 1]}
    )
    cities = TRAINING + HELD_OUT
    for k, t in enumerate(CEE_THRESHOLDS):
        ax = axes[0, k]
        y = _city_axis(ax, cities)
        if k:
            ax.set_yticklabels([])
        scored = [r for r in rows if r.threshold == t and r.bss is not None]
        for r in rows:
            if r.threshold != t:
                continue
            population = POPULATION_OF[r.city]
            if r.bss is None:
                ax.text(
                    0.98,
                    y[r.city],
                    f"n.e. ({r.event_days} d)",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    color=INK_2,
                    fontsize=TEXT,
                )
            else:
                _dot(ax, r.bss.estimate, y[r.city], COLOUR[population], r.bss)
        if scored:
            lo = min(r.bss.lo for r in scored)
            ax.set_xlim(max(0.0, lo - 0.02), 1.0)
        if k == 0:
            _panel(ax, "a", f"{t:g} °C")
        else:
            ax.set_title(f"{t:g} °C", loc="left", pad=4)
        ax.set_xlabel("BSS")
        ax.tick_params(axis="x", labelsize=TEXT)

        ax = axes[1, k]
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8)
        for population, group in (("training", TRAINING), ("held_out", HELD_OUT)):
            pooled = pooled_reliability(verdict, group, t)
            # a population that does not score the threshold, or a partial pool, is named
            # in the legend, not inside the illustration (CEE, manuscript_plan.md §16)
            if pooled is None:
                continue
            pts = [
                (f, r) for f, r, w in zip(pooled.forecast, pooled.reference, pooled.weight) if w > 0
            ]
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                "-o",
                color=COLOUR[population],
                linewidth=1.5,
                markersize=3.5,
                markeredgecolor="white",
                markeredgewidth=0.5,
            )
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted probability")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=TEXT)
        if k == 0:
            ax.set_ylabel("reference frequency")
            _panel(ax, "b", "reliability", pad=9)
        else:
            ax.set_yticklabels([])
    _legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, out, "fig4_calibration")


ARMS = {
    "ensemble": V5 / "ens_verdict.json",
    "MC dropout": ROUND2 / "mcdrop_verdict.json",
    "concrete dropout": ROUND2 / "concrete_verdict.json",
    "SDE U-Net": ROUND2 / "sdeunet_verdict.json",
    "LOCO": ROUND2 / "loco_verdict.json",
}
# The free-g SDE U-Net (a declared ablation) collapsed: its spread is below the floor, so it
# has no verdict and no held-out run (docs/research/issue56_round2/README.md, step 4).
COLLAPSED = {"SDE U-Net, free g": (ROUND2 / "sde_collapse_test.json", "sdeunetfree_fc_v5")}
ARM_INK = {"ensemble": INK}  # the delivered model; comparators in the secondary ink


def figure_8(out: Path):
    """The place axis, exploratory: criterion 1 (spread at equal static distance, held-out
    over training) and criterion 2 (discard gap, residual scale minus spread, °C) per arm
    and held-out city; labels are the arms' names, their verdicts and spreads relative to the
    ensemble's are in the text and legend (CEE: no captions inside the illustration). The
    free-g SDE U-Net collapsed: listed, its criteria "not read"."""
    rows = arm_rows({arm: _load(path) for arm, path in ARMS.items()})
    collapsed = list(COLLAPSED)  # listed without a verdict; their spread ratio is in the Results
    arms = list(ARMS) + list(collapsed)
    fig, axes = plt.subplots(2, len(HELD_OUT), figsize=(WIDTH, 4.9), sharey="row")
    # criterion 2's gaps are thousandths of a degree: plotted in 10⁻³ °C
    panels = (
        (1, 1.0, 1.0, "spread ratio at equal distance"),
        (2, 0.0, 1e3, "discard gap (10$^{-3}$ °C)"),
    )
    for i, (criterion, ref, scale, label) in enumerate(panels):
        for j, city in enumerate(HELD_OUT):
            ax = axes[i, j]
            ax.axvline(ref, color=INK_2, linewidth=0.8)
            for r in rows:
                if r.criterion == criterion and r.city == city:
                    colour = ARM_INK.get(r.arm, INK_2)
                    v = Interval(r.value.estimate * scale, r.value.lo * scale, r.value.hi * scale)
                    _dot(ax, v.estimate, -arms.index(r.arm), colour, v)
            labels = list(ARMS) + list(collapsed)
            ax.set_yticks([-k for k in range(len(arms))], labels)
            ax.set_ylim(-len(arms) + 0.4, 0.6)
            for a in collapsed:
                ax.text(
                    ref,
                    -arms.index(a),
                    "not read  ",
                    ha="right",
                    va="center",
                    color=INK_2,
                    fontsize=TEXT,
                )
            ax.set_xlabel(label)
            ax.tick_params(labelsize=TEXT)
            if j == 0:
                _panel(ax, "ab"[i], f"criterion {criterion}, {NAMES[city]}")
            else:
                ax.set_title(NAMES[city], loc="left", pad=4)
    fig.tight_layout()
    _save(fig, out, "fig8_place_axis_arms")


# Lead bands of the forecast cycles, as `evaluation.py` names their strata inside daytime.
def _lead_label(name: str) -> str:
    """'lead_00-24' -> '0-24 h'."""
    first, last = name.removeprefix("lead_").split("-")
    return f"{int(first)}-{int(last)} h"


LEAD_BANDS = tuple(
    (f"{PRIMARY}|{name}", _lead_label(name), marker)
    for (name, _), marker in zip(EVALUATION_LEAD_BANDS, ("^", "s"))
)


def _secondary(ax, x, y, colour, marker, interval, filled=True):
    """An estimate without verdict: smaller, thin interval, hollow when `filled` is False."""
    ax.plot([interval.lo, interval.hi], [y, y], color=colour, linewidth=0.8, alpha=0.8)
    ax.plot(
        [x],
        [y],
        marker,
        color=colour,
        markersize=3,
        markerfacecolor=colour if filled else "white",
        markeredgewidth=0.7,
    )


def _protocol_order(rows):
    """Rows in the protocol's city order (training, then held-out), as Figs. 3 and 4 list them."""
    order = {c: k for k, c in enumerate(TRAINING + HELD_OUT)}
    return sorted(rows, key=lambda r: order[r.city])


def figure_5(out: Path):
    """Confirmatory criterion 1: (a) forcing axis, spread under WRF-Italy over spread under
    ERA5-Land at the same city and hours, per reference city, with the lead bands beside it
    (no verdict); (b) new-city axis, spread at equal static distance against the training
    cities, with the registered ratio of mean spreads beside it (no verdict)."""
    verdict = _load(CONFIRMATORY)
    forcing = _protocol_order(forcing_axis_rows(verdict))
    bands = {s: {r.city: r for r in forcing_axis_rows(verdict, s)} for s, _, _ in LEAD_BANDS}
    new = new_city_rows(verdict)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    ax = axes[0]
    y = _city_axis(ax, [r.city for r in forcing])
    ax.axvline(1.0, color=INK_2, linewidth=0.8)
    for r in forcing:
        _dot(ax, r.value.estimate, y[r.city], COLOUR[r.population], r.value)
        for k, (s, _, marker) in enumerate(LEAD_BANDS):
            b = bands[s][r.city].value
            _secondary(ax, b.estimate, y[r.city] - 0.22 - 0.16 * k, COLOUR[r.population], marker, b)
    ax.set_xlabel("spread ratio, WRF-Italy over ERA5-Land")
    _panel(ax, "a", "forcing axis")

    ax = axes[1]
    y = _city_axis(ax, [r.city for r in new], gap_before=())
    ax.axvline(1.0, color=INK_2, linewidth=0.8)
    for r in new:
        _dot(ax, r.value.estimate, y[r.city], COLOUR["new"], r.value)
        _secondary(
            ax, r.registered.estimate, y[r.city] - 0.25, COLOUR["new"], "o", r.registered, False
        )
    ax.set_xlabel("spread ratio at equal static distance")
    _panel(ax, "b", "new-city axis")
    _legend(
        fig,
        ("training", "held_out", "new"),
        [_key(m, f"lead {lab}") for _, lab, m in LEAD_BANDS]
        + [_key("o", "registered ratio", False)],
    )
    _save(fig, out, "fig5_confirmatory_criterion1")


FIG6_DATA = REPO / "docs/cee_manuscript/figures/data/fig6_discard_curves.json"
DISCARD_STYLE = {  # key: (label, colour, line style, width)
    "scale": ("by residual scale", INK, "-", 1.2),
    "spread": ("by ensemble spread", COLOUR["new"], "-", 1.5),
    "error": ("by the error itself", INK_2, ":", 1.0),
    "random": ("at random", INK_2, "--", 0.8),
}


def figure_6(out: Path):
    """Confirmatory criterion 2 on the new cities: mean daytime error retained against the
    fraction discarded, discarding by residual scale, by ensemble spread, by the error itself
    and at random, from `scripts/compute_discard_curves.py` (checked against the verdict when
    written); the gap and its interval are in the Results, not in the figure. Daytime, thinned 1 in 4 × 4, coverage-weighted pixel-hours."""
    data = _load(FIG6_DATA)
    fractions = np.asarray(data["fractions"]) * 100
    cities = list(data["cities"])
    fig, axes = plt.subplots(1, len(cities), figsize=(WIDTH, 3.4))
    for k, (ax, city) in enumerate(zip(axes, cities)):
        c = data["cities"][city]
        for key, (label, colour, style, width) in DISCARD_STYLE.items():
            ax.plot(fractions, c[key], style, color=colour, linewidth=width, label=label)
        ax.set_xlim(0, 50)
        ax.set_xlabel("discarded (%)")
        if k == 0:
            ax.set_ylabel("MAE of retained pixel-hours (°C)")
        _panel(ax, "abcd"[k], city.title())
    handles = [
        plt.Line2D([], [], color=colour, linestyle=style, linewidth=width, label=label)
        for label, colour, style, width in DISCARD_STYLE.values()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _save(fig, out, "fig6_confirmatory_criterion2")


def figure_7(out: Path):
    """Errors of the delivered median under forecast forcing (secondary, no verdict): daytime
    MAE (a) and bias (b) per city and lead band against GLIDE-SOL run on the same WRF-Italy
    cycles (filled), beside the same against GLIDE-SOL run on ERA5-Land on the same dates
    (hollow; reference cities only), each side scored against GLIDE-SOL on its own forcing."""
    verdict = _load(CONFIRMATORY)
    new_cities = tuple(verdict["new_city_axis"]["cities"])
    cities = TRAINING + HELD_OUT + new_cities
    population = POPULATION_OF | {c: "new" for c in new_cities}
    sides = {
        side: {s: {r.city: r for r in error_rows(verdict, s, side)} for s, _, _ in LEAD_BANDS}
        for side in ("wrf", "era5land")
    }
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True)
    for ax, field, label, letter, title in (
        (axes[0], "mae", "MAE (°C)", "a", "mean absolute error"),
        (axes[1], "bias", "bias (°C)", "b", "bias"),
    ):
        y = _city_axis(ax, cities, gap_before=(HELD_OUT[0], new_cities[0]))
        if field == "bias":
            ax.axvline(0.0, color=INK_2, linewidth=0.8)
        for c in cities:
            for k, (s, _, marker) in enumerate(LEAD_BANDS):
                yk = y[c] + 0.15 - 0.3 * k
                for side, colour, filled in (
                    ("wrf", COLOUR[population[c]], True),
                    ("era5land", INK_2, False),
                ):
                    row = sides[side][s].get(c)
                    if row is None:  # the ERA5-Land side holds the reference cities only
                        continue
                    ax.plot(
                        [getattr(row, field)],
                        [yk],
                        marker,
                        color=colour,
                        markersize=4 if filled else 3,
                        markerfacecolor=colour if filled else "white",
                        markeredgecolor="white" if filled else colour,
                        markeredgewidth=0.5 if filled else 0.7,
                    )
        ax.set_xlabel(label)
        ax.margins(x=0.06)
        _panel(ax, letter, title)
        if field == "mae":
            ax.set_xlim(left=0)
    _legend(
        fig,
        ("training", "held_out", "new"),
        [_key(m, f"WRF-Italy, lead {lab}") for _, lab, m in LEAD_BANDS]
        + [_key(m, f"ERA5-Land, lead {lab}", False) for _, lab, m in LEAD_BANDS],
    )
    _save(fig, out, "fig7_forecast_errors")


FIG2_DATA = REPO / "docs/cee_manuscript/figures/data/fig2_roma_2022072611.npz"
ROOF = "#7f7f7f"  # buildings carry no UTCI: a mid grey no colour map reaches


def _field(ax, data, cmap, vmin, vmax, label, fig):
    import matplotlib as mpl

    cm = mpl.colormaps[cmap].copy()
    cm.set_bad(ROOF)
    im = ax.imshow(data, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    bar.set_label(label)
    bar.ax.tick_params(labelsize=TEXT)
    return im


def figure_2(out: Path):
    """What the emulator returns for one hour of a held-out city (Roma, 2022-07-26, 11 UTC,
    the hour the registered rule chose): reference, median, signed error, residual scale,
    ensemble spread, P(UTCI > 32 °C) and P(UTCI > 38 °C) on a 512² crop (1.5 km) with the most
    reference pixels within ±1 °C of 38 °C, with the
    domain and the crop in the first panel. Data: scripts/compute_example_maps.py."""
    import numpy as np
    from matplotlib.patches import Rectangle

    d = np.load(FIG2_DATA)
    r0, c0 = (int(v) for v in d["crop_origin"])
    size = int(d["crop_size"])
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.6))
    ax = axes[0, 0]
    dom = d["domain_reference_1_8"]
    _field(
        ax, dom, "Oranges", np.nanpercentile(dom, 1), np.nanpercentile(dom, 99), "UTCI (°C)", fig
    )
    ax.add_patch(
        Rectangle((c0 / 8, r0 / 8), size / 8, size / 8, fill=False, edgecolor=INK, linewidth=0.8)
    )
    _panel(ax, "a", "reference, Roma domain")
    lo = float(np.nanpercentile(d["reference"], 1))
    hi = float(np.nanpercentile(d["reference"], 99))
    error = d["median"] - d["reference"]  # signed: where the emulator runs warm or cold
    e99 = float(np.nanpercentile(np.abs(error), 99))
    panels = [
        (axes[0, 1], d["reference"], "Oranges", lo, hi, "UTCI (°C)", "b", "reference"),
        (axes[0, 2], d["median"], "Oranges", lo, hi, "UTCI (°C)", "c", "median"),
        (
            axes[0, 3],
            error,
            "RdBu_r",
            -e99,
            e99,
            "median − reference (°C)",
            "d",
            "error",
        ),
        (
            axes[1, 0],
            d["residual_scale"],
            "Blues",
            0,
            float(np.nanpercentile(d["residual_scale"], 99)),
            "scale (°C)",
            "e",
            "residual scale",
        ),
        (
            axes[1, 1],
            d["ensemble_spread"],
            "Blues",
            0,
            float(np.nanpercentile(d["ensemble_spread"], 99)),
            "spread (°C)",
            "f",
            "ensemble spread",
        ),
        (axes[1, 2], d["p_exceed_32"], "Purples", 0, 1, "probability", "g", "P(UTCI > 32 °C)"),
        (axes[1, 3], d["p_exceed_38"], "Purples", 0, 1, "probability", "h", "P(UTCI > 38 °C)"),
    ]
    for ax, data, cmap, vmin, vmax, unit, letter, title in panels:
        _field(ax, data, cmap, vmin, vmax, unit, fig)
        _panel(ax, letter, title)
    # scale bars from the grid spacing: 300 m on the crop, 5 km on the domain (1/8 resolution)
    px = float(d["pixel_m"])
    for ax, metres, step, label in ((axes[0, 1], 300, 1, "300 m"), (axes[0, 0], 5000, 8, "5 km")):
        n = metres / px / step
        h, w = ax.images[0].get_array().shape
        x1 = w - 0.06 * w
        ax.plot([x1 - n, x1], [h - 0.06 * h] * 2, color=INK, linewidth=1.5)
        ax.text(
            x1 - n / 2,
            h - 0.08 * h,
            label,
            ha="center",
            va="bottom",
            fontsize=TEXT,
            color=INK,
            path_effects=[patheffects.withStroke(linewidth=2, foreground="white")],
        )
    fig.tight_layout()
    _save(fig, out, "fig2_example_maps")


CITY_DATA = REPO / "docs/cee_manuscript/figures/data/city_centres.json"
ROLE_STYLE = {  # colour and marker: identity never by colour alone
    "training": (COLOUR["training"], "o", "training cities"),
    "held_out": (COLOUR["held_out"], "s", "held-out cities"),
    "new": (COLOUR["new"], "^", "new cities (no reanalysis reference)"),
}
# Panel b of Fig. 1: each axis of unseenness, what it compares, under which forcing and
# when (ADR 0017 and its amendments of 2026-10-27, 2026-11-11 second, 2026-12-01).
AXES_COLUMNS = ("axis", "role", "compares", "forcing", "period")
AXES_ROWS = (
    ("place", "exploratory", "5 training → 3 held-out cities", "ERA5-Land", "May–Sep. 2022–23"),
    (
        "forcing",
        "confirmatory",
        "8 reference cities, same hours",
        "ERA5-Land → WRF-Italy",
        "6 agreed cycles",
    ),
    ("new city", "confirmatory", "5 training → 4 new cities", "WRF-Italy", "6 agreed cycles"),
)
AXES_X = (0.0, 0.12, 0.30, 0.62, 0.84)  # column starts, fraction of panel b's width
MAP_EXTENT = (6.4, 18.8, 36.4, 47.2)  # lon, lat: mainland Italy, Sicily, Sardinia
# Label offsets (points) where the default, right of the marker, would overprint a coast
LABEL_OFFSETS = {
    "Venezia-Mestre": (5, 2),
    "Bologna": (5, -1),
    "Firenze": (5, -5),
    "Palermo": (-5, 3),
}


def figure_1(out: Path):
    """Study design: (a) the twelve cities by role, at the centre of their GLIDE-SOL domain;
    (b) the three axes of unseenness, which of them decide the thesis, what they compare and
    with which data. Data: scripts/compute_city_centres.py; coastlines and borders Natural
    Earth 1:50m via cartopy (1:10m made the vector file 4 MB, over Copernicus' 2 MB)."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    cities = _load(CITY_DATA)["cities"]
    geo = ccrs.PlateCarree()
    fig = plt.figure(figsize=(WIDTH, 4.2))
    ax = fig.add_axes([0.02, 0.04, 0.40, 0.86], projection=geo)
    ax.set_extent(MAP_EXTENT, crs=geo)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f2f2f2", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=INK_2, linewidth=0.4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=GRID, linewidth=0.4)
    for name, c in cities.items():
        colour, marker, _ = ROLE_STYLE[c["role"]]
        ax.plot(
            c["lon"],
            c["lat"],
            marker,
            color=colour,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            transform=geo,
        )
        dx, dy = LABEL_OFFSETS.get(name, (5, 1))
        ax.annotate(
            name,
            (c["lon"], c["lat"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=TEXT,
            color=INK,
            ha="right" if dx < 0 else "left",
            va="center",
            xycoords=geo._as_mpl_transform(ax),
        )
    # 200 km scale bar in the sea south-west of Sardinia (1° of longitude = 111.32 km · cos φ)
    lat0, lon0 = 37.6, 6.9
    deg = 200 / (111.32 * np.cos(np.radians(lat0)))
    ax.plot([lon0, lon0 + deg], [lat0, lat0], color=INK, linewidth=1.5, transform=geo)
    ax.text(
        lon0 + deg / 2,
        lat0 + 0.15,
        "200 km",
        ha="center",
        va="bottom",
        fontsize=TEXT,
        color=INK,
        transform=geo,
    )
    handles = [
        plt.Line2D([], [], marker=m, linestyle="", color=col, label=lab, markeredgecolor="white")
        for col, m, lab in ROLE_STYLE.values()
    ]

    tab = fig.add_axes([0.47, 0.04, 0.52, 0.86])
    tab.axis("off")
    tab.set_xlim(0, 1)
    tab.set_ylim(0, 1)
    for x, h in zip(AXES_X, AXES_COLUMNS):
        tab.text(x, 0.86, h, fontsize=TEXT, fontweight="bold", color=INK, va="center")
    tab.plot([0, 1], [0.81, 0.81], color=INK_2, linewidth=0.6)
    for i, row in enumerate(AXES_ROWS):
        y = 0.70 - i * 0.17  # one row every 0.17 of the panel's height
        muted = row[1] == "exploratory"  # the place axis decides nothing
        for x, v in zip(AXES_X, row):
            text = v.replace(" → ", " →\n").replace(", ", ",\n") if len(v) > 12 else v
            tab.text(x, y, text, fontsize=TEXT, color=INK_2 if muted else INK, va="center")
    tab.plot([0, 1], [0.27, 0.27], color=INK_2, linewidth=0.6)
    # the split years and the thesis rule are in the legend (CEE: no captions inside the figure)
    # the map's legend sits under the table, where it covers no city
    tab.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        fontsize=TEXT,
        handletextpad=0.3,
        ncol=3,
        columnspacing=1.2,
        frameon=False,
    )
    for axis, letter, title in ((ax, "a", "cities"), (tab, "b", "axes of unseenness")):
        fig.text(
            axis.get_position().x0,
            0.965,
            STYLE["panel"].format(letter),
            fontsize=LETTER,
            fontweight="bold",
            color=INK,
            ha="left",
            va="bottom",
        )
        fig.text(
            axis.get_position().x0 + 0.018,
            0.965,
            title,
            fontsize=TEXT,
            color=INK,
            ha="left",
            va="bottom",
        )
    _save(fig, out, "fig1_study_design")


FIGURES = {
    "1": figure_1,
    "2": figure_2,
    "3": figure_3,
    "4": figure_4,
    "5": figure_5,
    "6": figure_6,
    "7": figure_7,
    "8": figure_8,
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--figures", nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES))
    ap.add_argument("--out", default=str(REPO / "docs/cee_manuscript/figures"))
    ap.add_argument(
        "--style",
        choices=sorted(PANEL),
        default="nature",
        help="panel letters: a (Nature), (a) (Copernicus)",
    )
    args = ap.parse_args(argv)
    STYLE["panel"] = PANEL[args.style]
    for f in args.figures:
        FIGURES[f](Path(args.out))


if __name__ == "__main__":
    main()
