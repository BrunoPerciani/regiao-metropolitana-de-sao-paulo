"""Phase C, step C2: figures of the noise, the change map and the municipalities."""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import phase_c_ndvi_change as N

INK, MUTED = "#191919", "#666666"
# Brown = NDVI loss, teal = NDVI gain, light grey = urban area without significant change.
LOSS, GAIN, CITY = "#a6611a", "#00897b", "#dcdcdc"
TEXT = {"loss": "NDVI loss", "gain": "NDVI gain", "city": "Urban area without change (IBGE, 2022)"}


def _clean(ax):
    """Remove the frame lines and ticks that carry no information."""
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)


def noise_plot(px, period, limit):
    """Distribution of the change over stable forest and stable urban pixels, with the threshold."""
    delta, valid = N.change(px, period)
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor="white")
    # Histogram of the change of pseudo-invariant forest and urban pixels: what "no real change" looks
    # like. Changes beyond the dashed lines (the threshold) are counted as loss or gain.
    bins = np.arange(-0.3, 0.3001, 0.01)
    for code, color, label in ((N.FOREST, GAIN, "Stable forest"), (N.URBAN, "#6a4ce2", "Stable urban area")):
        x = delta[valid & px["stable"] & (px["code"][2010] == code)]
        h = 100 * np.histogram(x, bins)[0] / len(x)
        ax.plot((bins[:-1] + bins[1:]) / 2, h, color=color, lw=2, label=label)
    for s in (-1, 1):
        ax.axvline(s * limit, color=INK, lw=1, ls="--")
    ax.text(limit + 0.006, ax.get_ylim()[1] * 0.93, f"threshold ±{limit:.3f}", fontsize=9, color=INK)
    ax.set_xlabel("NDVI change, 2010–2022", color=INK)
    ax.set_ylabel("% of pixels", color=INK)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace("-", "−"))
    ax.set_ylim(0)
    ax.legend(frameon=False, loc="upper left")
    _clean(ax)
    fig.tight_layout()
    return fig


def change_map(px, folder, limits):
    """Loss and gain above the threshold in 2010-2022 and 2000-2022 (EPSG:31983)."""
    (h, w), tr = px["inside"].shape, px["transform"]
    extent = np.array([tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]) / 1000
    mun = gpd.read_file(folder / "municipalities_2022.gpkg").to_crs(px["crs"])
    mun = mun.assign(geometry=mun.scale(0.001, 0.001, origin=(0, 0)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), facecolor="white")
    for ax, p in zip(axes, N.PERIODS[:2]):
        delta, valid = N.change(px, p)
        # Map codes: 1 urban area (background), 2 loss, 3 gain; 0 (rest of the SPMR) is left blank.
        code = np.where(px["urban_2022"], 1, 0)
        code[valid & (delta < -limits[p])] = 2
        code[valid & (delta > limits[p])] = 3
        grid = np.zeros((h, w), "uint8")
        grid[px["inside"]] = code
        ax.imshow(np.ma.masked_equal(grid, 0), cmap=ListedColormap([CITY, LOSS, GAIN]), vmin=0.5, vmax=3.5,
                  extent=extent, interpolation="nearest")
        mun.boundary.plot(ax=ax, color="#9a9a9a", lw=0.4)
        ax.set_title(f"{p[0]}–{p[1]} (threshold ±{limits[p]:.3f})", fontsize=12, color=INK)
        ax.set_aspect("equal")
        ax.axis("off")
        x, y = extent[1] - 32, extent[2] + 5
        ax.plot([x, x + 20], [y, y], color=INK, lw=2)
        ax.text(x + 10, y + 1.2, "20 km", ha="center", va="bottom", fontsize=9, color=INK)
        x, y = extent[0] + 6, extent[3] - 12
        ax.annotate("", (x, y + 9), (x, y), arrowprops={"arrowstyle": "-|>", "color": INK})
        ax.text(x, y - 0.5, "N", ha="center", va="top", fontsize=11, color=INK)
    fig.legend(handles=[Patch(fc=LOSS, label=TEXT["loss"]), Patch(fc=GAIN, label=TEXT["gain"]), Patch(fc=CITY, label=TEXT["city"])],
               loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(0.01, 0.09, 0.99, 0.94, wspace=0.02)
    return fig


def municipality_bars(table):
    """Loss (left) and gain (right) as % of each municipality, sorted by the net change."""
    t = table.assign(net=table.gain_pct - table.loss_pct).sort_values("net", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 8.6), facecolor="white")
    ax.barh(t.municipality, -t.loss_pct, color=LOSS, height=0.72, label=TEXT["loss"])
    ax.barh(t.municipality, t.gain_pct, color=GAIN, height=0.72, label=TEXT["gain"])
    for i, (a, b) in enumerate(zip(t.loss_pct, t.gain_pct)):
        ax.text(-a - 0.15, i, f"{a:.1f}", ha="right", va="center", fontsize=8, color=INK)
        ax.text(b + 0.15, i, f"{b:.1f}", ha="left", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-t.loss_pct.max() - 1.5, t.gain_pct.max() + 1.5)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}")
    ax.set_xlabel("% of the municipal area without water, 2010–2022 (sorted by the net change, gain − loss)", color=INK)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2)
    _clean(ax)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
    fig.tight_layout()
    return fig
