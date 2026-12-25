"""Phase C, step C3: maps of the Gi* hot spots and of the kernel density of the losses."""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import phase_c_hotspots as H
from phase_c_change_figures import GAIN, INK, LOSS

# CORE (dark brown) marks loss hot spots found with every radius; DENSITY is the colour ramp of the kernel map.
NEUTRAL, CORE = "#ececec", "#4f2a05"
DENSITY = LinearSegmentedColormap.from_list("loss", ["#f7f3ee", "#e3c39b", "#c98a4b", "#a6611a", "#5e2f05"])


def base(n, grid, folder, titles, size):
    """`n` panels side by side with the municipal boundaries, scale bar and north arrow (IBGE Albers, km)."""
    mun = gpd.read_file(folder / "municipalities_2022.gpkg").to_crs(H.ALBERS)
    # Coordinates divided by 1,000: the maps are drawn in km.
    mun = mun.assign(geometry=mun.scale(0.001, 0.001, origin=(0, 0)))
    x0, y1, (h, w) = grid["west"] / 1000, grid["north"] / 1000, grid["shape"]
    extent = (x0, x0 + w * grid["cell"] / 1000, y1 - h * grid["cell"] / 1000, y1)
    fig, axes = plt.subplots(1, n, figsize=size, facecolor="white", squeeze=False)
    for ax, title in zip(axes[0], titles):
        mun.boundary.plot(ax=ax, color="#8c8c8c", lw=0.4, zorder=3)
        ax.set_xlim(extent[0] - 1, extent[1] + 1), ax.set_ylim(extent[2] - 1, extent[3] + 1)
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_aspect("equal")
        ax.axis("off")
        x, y = extent[1] - 32, extent[2] + 5
        ax.plot([x, x + 20], [y, y], color=INK, lw=2)
        ax.text(x + 10, y + 1.2, "20 km", ha="center", va="bottom", fontsize=9, color=INK)
        x, y = extent[0] + 6, extent[3] - 12
        ax.annotate("", (x, y + 9), (x, y), arrowprops={"arrowstyle": "-|>", "color": INK})
        ax.text(x, y - 0.5, "N", ha="center", va="top", fontsize=11, color=INK)
    return fig, axes[0], extent


def hotspot_map(classes, grid, folder, core, labels=None, gains=False):
    """`classes`: {title: array of -1, 0, 1}. `core`: {title: cells common to all radii}, whose losses are darker. `labels`: {title: table of `foci`} to number the largest ones.
    Gain hot spots are weak in the severe test, so they are drawn only when `gains` is True (supplement)."""
    fig, axes, extent = base(len(classes), grid, folder, classes, (6.5 * len(classes), 5.0))
    for ax, (title, a) in zip(axes, classes.items()):
        # Main maps show losses only; the common core is coded -2 so it gets the darker colour.
        a = a if gains else np.where(a == H.GAIN, H.NOT_SIGNIFICANT, a)
        a = np.where((a == H.LOSS) & (core[title] == H.LOSS), -2, a)
        ax.imshow(np.ma.masked_invalid(a), cmap=ListedColormap([CORE, LOSS, NEUTRAL, GAIN]), vmin=-2.5, vmax=1.5,
                  extent=extent, interpolation="nearest")
        for r in (labels[title].itertuples() if labels else ()):
            ax.text(extent[0] + (r.col + 0.5) * grid["cell"] / 1000, extent[3] - (r.row + 0.5) * grid["cell"] / 1000,
                    r.focus, ha="center", va="center", fontsize=8.5, color=INK, zorder=5,
                    bbox={"boxstyle": "circle,pad=0.18", "fc": "white", "ec": INK, "lw": 0.6})
    handles = [Patch(fc=CORE, label="Loss hot spot with every radius (400 m to 3 km)"), Patch(fc=LOSS, label="Loss hot spot, radius of 1 km")]
    if gains:
        handles.append(Patch(fc=GAIN, label="Gain hot spot, radius of 1 km"))
    handles.append(Patch(fc=NEUTRAL, label="Not significant" if gains else "Not a loss hot spot"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.subplots_adjust(0.01, 0.09, 0.99, 0.94, wspace=0.02)
    return fig


def kernel_map(densities, grid, folder, foci=None, vmax=None):
    """`densities`: {title: % of the land that lost NDVI}. `foci`: {title: Gi* classes}, drawn as outlines."""
    fig, axes, extent = base(len(densities), grid, folder, densities, (6.5 * len(densities), 5.2))
    # Same colour scale for every panel: up to the 99.5th percentile, rounded up to a multiple of 5%.
    vmax = vmax or np.ceil(max(np.nanpercentile(d, 99.5) for d in densities.values()) / 5) * 5
    for ax, (title, d) in zip(axes, densities.items()):
        im = ax.imshow(np.ma.masked_invalid(d), cmap=DENSITY, vmin=0, vmax=vmax, extent=extent)
        if foci:
            ax.contour((foci[title] == H.LOSS).astype(float), [0.5], colors=INK, linewidths=0.6, extent=extent, origin="upper")
    if foci:
        fig.legend(handles=[Line2D([], [], color=INK, lw=0.8, label="Loss hot spot (Gi*)")], loc="lower right",
                   bbox_to_anchor=(0.95, 0.03), frameon=False, fontsize=10)
    fig.subplots_adjust(0.01, 0.17, 0.99, 0.94, wspace=0.02)
    bar = fig.colorbar(im, cax=fig.add_axes([0.33, 0.12, 0.34, 0.025]), orientation="horizontal", extend="max")
    bar.set_label("% of the surrounding land with NDVI loss above the threshold", color=INK, fontsize=10)
    bar.outline.set_visible(False)
    return fig
