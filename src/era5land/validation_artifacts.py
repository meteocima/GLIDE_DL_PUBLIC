"""Validation artifacts of one emulator member (issue #22), written every epoch to fixed
paths so a running member always shows its latest state.

Input: `EmulatorModule.validation_scores()` and `.validation_diagnostics()`. Figures
follow the dataviz skill: one °C axis for the hourly profile (MAE, bias and σ share the
unit), one panel per threshold for reliability rather than a colour per threshold,
single-hue sequential maps for median and σ, a diverging map centred on zero for the
error, and an explicit grey for pixels with no reference.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HISTORY = "val_metric_history.csv"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # reference palette slots 1-3, all-pairs safe
MISSING = "#b9b8b2"


def _append_history(scores: dict, epoch: int, path: Path) -> None:
    row = pd.DataFrame([{"epoch": epoch, **scores}])
    if path.exists():
        old = pd.read_csv(path)
        row = pd.concat([old[old["epoch"] != epoch], row], ignore_index=True)
    row.sort_values("epoch").to_csv(path, index=False)


def _axes(ncols=1, width=5.0, height=4.0):
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, height), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    return fig, axes.flat


def _save(fig, path: Path, title: str) -> Path:
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return path


def _qq(qq: dict, path: Path, epoch: int) -> Path:
    fig, (ax,) = _axes(width=4.5, height=4.5)
    th, em = np.asarray(qq["theoretical"]), np.asarray(qq["empirical"])
    lim = np.nanmax(np.abs(np.concatenate([th, em]))) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1, linestyle="--")
    ax.plot(th, em, color=SERIES[0], linewidth=2, marker="o", markersize=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("fitted Student-t quantile", color=MUTED)
    ax.set_ylabel("standardized residual quantile", color=MUTED)
    return _save(fig, path, f"QQ of (reference − median) / σ, epoch {epoch}")


def _hourly(hourly: dict, path: Path, epoch: int) -> Path:
    fig, (ax,) = _axes(width=7.0)
    hours = np.arange(len(hourly["n"]))
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for (key, label), color in zip(
        (("mae", "MAE"), ("bias", "bias (median − reference)"), ("sigma_mean", "mean σ")), SERIES
    ):
        y = np.asarray(hourly[key])
        ax.plot(hours, y, color=color, linewidth=2, marker="o", markersize=4, label=label)
        last = np.flatnonzero(np.isfinite(y))
        if last.size:
            i = last[-1]
            ax.annotate(
                label,
                (hours[i], y[i]),
                xytext=(6, 0),
                textcoords="offset points",
                color=INK,
                fontsize=8,
                va="center",
            )
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("hour (UTC)", color=MUTED)
    ax.set_ylabel("°C", color=MUTED)
    ax.legend(
        frameon=False, fontsize=8, labelcolor=INK, ncol=3, loc="lower left", bbox_to_anchor=(0, 1)
    )
    return _save(fig, path, f"Validation error and scale by hour, epoch {epoch}")


def _reliability(reliability: dict, path: Path, epoch: int) -> Path:
    fig, axes = _axes(ncols=len(reliability), width=3.6, height=3.8)
    for ax, (t, r) in zip(axes, sorted(reliability.items())):
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
        ax.plot(
            r["predicted"], r["reference"], color=SERIES[0], linewidth=2, marker="o", markersize=5
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"> {t} °C   (n = {int(np.sum(r['count'])):,})", color=INK, fontsize=10)
        ax.set_xlabel("predicted probability", color=MUTED)
    axes[0].set_ylabel("frequency in the reference", color=MUTED)
    return _save(fig, path, f"Reliability of the analytic exceedance, epoch {epoch}")


def _example(example: dict, path: Path, epoch: int) -> Path:
    fig, axes = _axes(ncols=3, width=4.2, height=4.0)
    err = np.asarray(example["error"])
    # 99th percentile: a few extreme pixels would otherwise wash the whole map out
    lim = float(np.nanpercentile(np.abs(err), 99)) if np.isfinite(err).any() else 1.0
    lim = lim if lim > 0 else 1.0
    panels = (
        ("median", "median (°C)", plt.get_cmap("Oranges").copy(), None, None),
        ("sigma", "σ (°C)", plt.get_cmap("Blues").copy(), None, None),
        ("error", "median − reference (°C)", plt.get_cmap("RdBu_r").copy(), -lim, lim),
    )
    for ax, (key, title, cmap, vmin, vmax) in zip(axes, panels):
        cmap.set_bad(MISSING)
        im = ax.imshow(np.ma.masked_invalid(example[key]), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        extend = "both" if key == "error" else "neither"
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend=extend)
        bar.ax.tick_params(labelsize=8)
    where = " ".join(str(example.get(k, "")) for k in ("city", "time")).strip()
    return _save(fig, path, f"First validation patch, {where}, epoch {epoch} (grey: no reference)")


def write_validation_artifacts(diagnostics: dict, scores: dict, epoch: int, out_dir) -> list:
    """Write the epoch's artifacts under `out_dir`; return their paths. The example map
    is skipped when `diagnostics["example"]` is None."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = out_dir / HISTORY
    _append_history(scores, epoch, history)
    paths = [
        history,
        _qq(diagnostics["qq"], out_dir / "val_qq.png", epoch),
        _hourly(diagnostics["hourly"], out_dir / "val_hourly.png", epoch),
        _reliability(diagnostics["reliability"], out_dir / "val_reliability.png", epoch),
    ]
    if diagnostics.get("example") is not None:
        paths.append(_example(diagnostics["example"], out_dir / "val_example_map.png", epoch))
    return paths
