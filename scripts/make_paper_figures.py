"""Figures of the GLIDE-DL manuscript that come from the protocol's result files.

    uv run python scripts/make_paper_figures.py [--figures 1 2 3 4 8] [--style nature|copernicus]

Each figure is written as PDF and SVG (vector) and PNG at 600 dpi into
docs/cee_manuscript/figures/. Sources (docs/cee_manuscript/manuscript_plan.md §5):
- 1, study design: `figures/data/city_centres.json`, written by
  `scripts/compute_city_centres.py` from the store; coastlines Natural Earth 1:10m (cartopy);
- 2, what the emulator returns: `figures/data/fig2_roma_2022072611.npz`, written on a GPU by
  `scripts/compute_example_maps.py`;
- 3, deterministic fidelity: `ens_verdict.json` (MAE) and the `compare_arms.py` reports of
  the delivered ensemble against a single member and the ridge
  (docs/research/ens_fc_v5_evaluation/);
- 4, exceedance probabilities: `ens_verdict.json` (BSS, event days, reliability bins);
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
from matplotlib import font_manager  # noqa: E402

from src.era5land.paper_figures import (  # noqa: E402
    Interval,
    arm_rows,
    bss_rows,
    fidelity_rows,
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

# Cities in the store's spelling (the reports' keys), named as the protocol names them.
NAMES = {store_city(c): c for c in (*CEE_TRAINING_CITIES, *CEE_HELD_OUT_CITIES)}
TRAINING = tuple(map(store_city, CEE_TRAINING_CITIES))
HELD_OUT = tuple(map(store_city, CEE_HELD_OUT_CITIES))
POPULATION_OF = {c: "training" for c in TRAINING} | {c: "held_out" for c in HELD_OUT}
QUANTIZATION_MAE = 0.075  # °C, the reference's LERC bound (ADR 0017 "Quantities")

# Reference palette (dataviz skill, light mode): two categorical slots, neutral inks.
COLOUR = {"training": "#257de0", "held_out": "#f47230", "new": "#00b894"}  # slots 1-3
INK, INK_2, GRID = "#191919", "#666666", "#d9d9d9"
POPULATION = {"training": "training cities", "held_out": "held-out cities"}

# Figure rules of both candidate journals, checked 2026-12-14
# (docs/cee_manuscript/manuscript_plan.md §12): Nature Research figure guide (vector with
# editable text, fonts 5-7 pt, Arial/Helvetica, panel letters 8 pt bold lowercase, width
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
PANEL = {"nature": "{}", "copernicus": "({})"}
STYLE = {"panel": PANEL["nature"]}

plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 7,
        "svg.fonttype": "none",
        "svg.hashsalt": "glide-dl",
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 7,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _sci(x: float) -> str:
    m, e = f"{x:.1e}".split("e")
    return f"{m} × 10$^{{{int(e)}}}$"


def _panel(ax, letter: str, title: str = ""):
    """Panel letter (8 pt bold, lowercase; "(a)" for Copernicus) left of a 7 pt title."""
    ax.set_title(title, loc="left", pad=4)
    ax.text(
        0,
        1.0,
        STYLE["panel"].format(letter) + " ",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=INK,
    )


def _city_axis(ax, cities):
    """Cities top to bottom, training first, a gap before the held-out ones."""
    y = {}
    pos = 0.0
    for c in cities:
        if c == HELD_OUT[0]:
            pos += 0.6
        y[c] = -pos
        pos += 1
    ax.set_yticks(list(y.values()), [NAMES[c] for c in y])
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


def _legend(fig):
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=COLOUR[p], label=POPULATION[p])
        for p in ("training", "held_out")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))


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
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.8), sharey=True)
    y = _city_axis(axes[0], [r.city for r in rows])
    for r in rows:
        c = COLOUR[r.population]
        _dot(axes[0], r.mae, y[r.city], c)
        _dot(axes[1], r.vs_single.estimate, y[r.city], c, r.vs_single)
        _dot(axes[2], r.vs_ridge.estimate, y[r.city], c, r.vs_ridge)
    axes[0].axvline(QUANTIZATION_MAE, color=INK_2, linestyle="--", linewidth=0.8)
    axes[0].text(QUANTIZATION_MAE, 0.55, " quantization", color=INK_2, fontsize=6, va="bottom")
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
        2, len(CEE_THRESHOLDS), figsize=(WIDTH, 4.6), gridspec_kw={"height_ratios": [1.25, 1]}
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
                    fontsize=6,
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
        ax.tick_params(axis="x", labelsize=6)

        ax = axes[1, k]
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8)
        for population, group in (("training", TRAINING), ("held_out", HELD_OUT)):
            pooled = pooled_reliability(verdict, group, t)
            if pooled is None:
                ax.text(
                    0.97,
                    0.11 if population == "training" else 0.03,
                    f"{POPULATION[population]}: n.e.",
                    ha="right",
                    va="bottom",
                    color=INK_2,
                    fontsize=6,
                )
                continue
            if len(pooled.cities) < len(group):  # name the pool when cities are missing
                ax.text(
                    0.97,
                    0.11 if population == "training" else 0.03,
                    f"{POPULATION[population]}: " + ", ".join(NAMES[c] for c in pooled.cities),
                    ha="right",
                    va="bottom",
                    color=INK_2,
                    fontsize=6,
                )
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
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="forecast probability")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        if k == 0:
            ax.set_ylabel("reference frequency")
            _panel(ax, "b", "reliability")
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
    and held-out city, with the arm's verdict and its spread on the training cities over the
    delivered ensemble's. The free-g SDE U-Net collapsed: listed, with no verdict."""
    rows = arm_rows({arm: _load(path) for arm, path in ARMS.items()})
    collapsed = {
        a: _load(p)["collapse_daytime_test"][run]["ratio"] for a, (p, run) in COLLAPSED.items()
    }
    arms = list(ARMS) + list(collapsed)
    spread = {r.arm: r.collapse_ratio for r in rows}
    fig, axes = plt.subplots(2, len(HELD_OUT), figsize=(WIDTH, 3.8), sharey="row")
    # criterion 2's gaps are thousandths of a degree: plotted in 10⁻³ °C
    panels = (
        (1, 1.0, 1.0, "spread ratio at equal distance"),
        (2, 0.0, 1e3, "discard gap (10$^{-3}$ °C)"),
    )
    for i, (criterion, ref, scale, label) in enumerate(panels):
        verdicts = {r.arm: r.verdict for r in rows if r.criterion == criterion}
        for j, city in enumerate(HELD_OUT):
            ax = axes[i, j]
            ax.axvline(ref, color=INK_2, linewidth=0.8)
            for r in rows:
                if r.criterion == criterion and r.city == city:
                    colour = ARM_INK.get(r.arm, INK_2)
                    v = Interval(r.value.estimate * scale, r.value.lo * scale, r.value.hi * scale)
                    _dot(ax, v.estimate, -arms.index(r.arm), colour, v)
            labels = [
                f"{a} ({verdicts[a]})"
                if spread[a] is None
                else f"{a} ({verdicts[a]}; {spread[a]:.2f}×)"
                for a in ARMS
            ] + [f"{a} (collapsed; {_sci(r)}×)" for a, r in collapsed.items()]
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
                    fontsize=6,
                )
            ax.set_xlabel(label)
            ax.tick_params(labelsize=6)
            if j == 0:
                _panel(ax, "ab"[i], f"criterion {criterion}, {NAMES[city]}")
            else:
                ax.set_title(NAMES[city], loc="left", pad=4)
    fig.tight_layout()
    _save(fig, out, "fig8_place_axis_arms")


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
    bar.ax.tick_params(labelsize=6)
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
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.3))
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
        ax.text(x1 - n / 2, h - 0.08 * h, label, ha="center", va="bottom", fontsize=6, color=INK)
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
    ("place", "exploratory", "5 training → 3 held-out cities", "ERA5-Land", "MJJAS 2022–2023"),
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
    fig = plt.figure(figsize=(WIDTH, 3.2))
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
            fontsize=6,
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
        fontsize=6,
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
        tab.text(x, 0.86, h, fontsize=7, fontweight="bold", color=INK, va="center")
    tab.plot([0, 1], [0.81, 0.81], color=INK_2, linewidth=0.6)
    for i, row in enumerate(AXES_ROWS):
        y = 0.70 - i * 0.17  # one row every 0.17 of the panel's height
        muted = row[1] == "exploratory"  # the place axis decides nothing
        for x, v in zip(AXES_X, row):
            text = v.replace(" → ", " →\n") if len(v) > 20 else v
            tab.text(x, y, text, fontsize=6, color=INK_2 if muted else INK, va="center")
    tab.plot([0, 1], [0.27, 0.27], color=INK_2, linewidth=0.6)
    tab.text(
        0.0,
        0.22,
        "Training cities: training 2013–2020, validation 2021, test 2022–2023.\n"
        "The thesis is claimed only if criterion 1 passes on both confirmatory axes\n"
        "and criterion 2 passes on the new cities.",
        fontsize=6,
        color=INK_2,
        va="top",
    )
    # the map's legend sits under the table, where it covers no city
    tab.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        fontsize=6,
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
            fontsize=8,
            fontweight="bold",
            color=INK,
            ha="left",
            va="bottom",
        )
        fig.text(
            axis.get_position().x0 + 0.018,
            0.965,
            title,
            fontsize=7,
            color=INK,
            ha="left",
            va="bottom",
        )
    _save(fig, out, "fig1_study_design")


FIGURES = {"1": figure_1, "2": figure_2, "3": figure_3, "4": figure_4, "8": figure_8}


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
