"""Shared matplotlib styling and grid-map drawing for the analysis script and the demo app."""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# validated categorical slots 1-3 (blue, orange, aqua) and a neutral grey for reference lines
C_CLIMAX, C_LOGISTIC, C_CAL, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fc", "#9cc3ee", "#2a78d6", "#0d3b75"])
DIV = LinearSegmentedColormap.from_list("div", ["#c2481a", "#eb6834", "#e6e5e1", "#2a78d6", "#0d3b75"])
OBS = LinearSegmentedColormap.from_list("obs", ["#f3f2ef", "#3a3936"])
WARM = LinearSegmentedColormap.from_list("seq_orange", ["#fdf0e9", "#f5b08f", "#eb6834", "#8f330f"])  # temperatures
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e2e1dc"
ALERT = "#e34948"
NICE = {"heatwave": "Heatwave", "extreme_wind": "Extreme wind", "extreme_precip": "Extreme rainfall"}


def apply_style() -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "figure.facecolor": "white"})


def cell_edges(c: np.ndarray) -> np.ndarray:
    d = np.diff(c).mean()
    return np.concatenate([c - d / 2, [c[-1] + d / 2]])


def draw_map(ax, field, lat, lon, cmap, vmin, vmax, annotate=True, fmt="{:.2f}", outline=None, alerts=None):
    """Cell map with values written in each cell. ``outline``: (i, j) cells to box; ``alerts``: bool (H, W) to mark with a dot."""
    im = ax.pcolormesh(cell_edges(lon), cell_edges(lat), np.ma.masked_invalid(field), cmap=cmap, vmin=vmin, vmax=vmax,
                       edgecolors="white", linewidth=1.5)
    if annotate:
        for i in range(len(lat)):
            for j in range(len(lon)):
                v = field[i, j]
                if np.isfinite(v):
                    frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                    dark = abs(v) > 0.6 * vmax if cmap is DIV else frac > 0.6
                    ax.text(lon[j], lat[i], fmt.format(v), ha="center", va="center", fontsize=7, color="white" if dark else TEXT)
    d = np.diff(lon).mean()
    for i, j in outline or []:
        ax.add_patch(plt.Rectangle((lon[j] - d / 2, lat[i] - d / 2), d, d, fill=False, ec=TEXT, lw=1.4))
    if alerts is not None:  # thick red frame inside each alert cell
        for i, j in zip(*np.nonzero(alerts)):
            ax.add_patch(plt.Rectangle((lon[j] - d * 0.44, lat[i] - d * 0.44), d * 0.88, d * 0.88, fill=False, ec=ALERT, lw=2.4, zorder=5))
    ax.set_aspect("equal")
    ax.set_xticks(lon[::2]); ax.set_yticks(lat[::2])
    ax.set_xticklabels([f"{x:.0f}°E" for x in lon[::2]]); ax.set_yticklabels([f"{y:.0f}°N" for y in lat[::2]])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


GROUP_COLORS = {"surface temperature": "#8f330f", "temperature (levels)": "#eb6834",
                "geopotential (levels)": "#2a78d6", "surface wind": "#1baf7a"}


def explanation_figure(res: dict, lat, lon, i: int, j: int, title: str, top: int = 10):
    """Three panels for one explained warning: per-variable contributions (bars, occlusion as dots), where the
    evidence came from (attribution summed over variables, per box), and the map of the top variable.
    ``res`` is ``HazardExplainer.explain`` output; values are shown in percentage points of probability."""
    apply_style()
    tab = res["table"].head(top).iloc[::-1]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    y = np.arange(len(tab))
    ax[0].barh(y, tab["contribution"] * 100, color=[GROUP_COLORS[g] for g in tab["group"]])
    if "occlusion_drop" in tab:
        ax[0].scatter(tab["occlusion_drop"] * 100, y, s=14, color=TEXT, zorder=3, label="occlusion check")
    ax[0].set_yticks(y, tab["name"])
    ax[0].axvline(0, color=MUTED, lw=0.8)
    ax[0].set_xlabel("contribution (percentage points)")
    ax[0].set_title("Which variables")
    ax[0].grid(axis="x", color=GRID, lw=0.6)
    for g, c in GROUP_COLORS.items():
        ax[0].bar(0, 0, color=c, label=g)
    ax[0].legend(loc="lower right", fontsize=7, frameon=False)
    m = res["map"] * 100
    v = max(float(np.abs(m).max()), 1e-6)
    draw_map(ax[1], m, lat, lon, DIV, -v, v, fmt="{:+.1f}", outline=[(i, j)])
    ax[1].set_title("Where (all variables)")
    pos = res["table"][res["table"]["contribution"] > 0]
    top_var = (pos if len(pos) else res["table"]).iloc[0]          # strongest variable that pushed the warning up
    vi = res["variables"].index(top_var["variable"])
    mt = res["attr"][vi] * 100
    vt = max(float(np.abs(mt).max()), 1e-6)
    draw_map(ax[2], mt, lat, lon, DIV, -vt, vt, fmt="{:+.1f}", outline=[(i, j)])
    ax[2].set_title(f"Where: {top_var['name']}\n(strongest variable pushing the warning up)")
    fig.suptitle(title, fontsize=10, fontweight="bold")
    return fig
