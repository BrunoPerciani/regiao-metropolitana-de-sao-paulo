"""Phase C read for urban management: where, how many people and which kind of action.

Nothing here is a new method. It crosses results that already exist: the NDVI change with the C2 threshold,
the C1 land-cover classes and the 2022 priority levels of Phase A (step 7).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

import phase_c_hotspots as H
import phase_c_ndvi_change as N
import phase_c_transitions as T
from phase_c_change_figures import INK, LOSS, _clean
from phase_c_hotspot_figures import base

# Five groups of the action framework, from the 2022 priority level of the cell and whether its NDVI
# fell above the C2 threshold in 2010-2022. Labels and colours are used in tables and maps.
ACTIONS = ["recent_loss", "old_deficit", "moderate_deficit", "prevent", "maintain"]
ACTION_LABELS = {"recent_loss": "Priority 4 with recent loss", "old_deficit": "Old deficit: priority 4, no loss",
                 "moderate_deficit": "Moderate deficit: priority 3, no loss",
                 "prevent": "Prevent: priorities 1–3 with recent loss", "maintain": "Maintain: priorities 1–2, no loss"}
ACTION_COLORS = {"recent_loss": "#ec4647", "old_deficit": "#6a4ce2", "moderate_deficit": "#c3b8f4", "prevent": "#f2a600",
                 "maintain": "#dcdcdc"}
OTHER_CELLS = "#e2e2e2"
PANEL_COLORS = {**ACTION_COLORS, "moderate_deficit": "#a08fee"}        # a little darker, to stand out from the grey
# What was behind each pixel that lost NDVI, from its land-cover classes at the start and end of the
# period; each group points to a different policy tool.
DRIVERS = ["became_urban", "already_urban", "natural_lost", "other_land"]
DRIVER_LABELS = {"became_urban": "Became urban in the period", "already_urban": "Already urban in 2010",
                 "natural_lost": "Natural vegetation replaced by other uses (not urban)", "other_land": "Other land"}
DRIVER_COLORS = {"became_urban": "#ec4647", "already_urban": "#6a4ce2", "natural_lost": "#008a17", "other_land": "#b5b5b5"}


def priority_cells(path, grid, change_, valid):
    """2022 priority table with the mean NDVI change of each cell (same valid pixels as C2 and C3)."""
    t = pd.read_csv(path, dtype={"CD_MUN": str})
    # Column with the main priority level (NDVI rule 0.3); the name changed with the translation, so both
    # the English and the earlier name are accepted.
    column = next(c for c in t.columns if c == "priority_main" or "0,3" in c)          # English or original name
    t = t.rename(columns={column: "priority"})[["ID_UNICO", "CD_MUN", "pop", "priority"]]
    # Position of each 200 m cell on the C3 lattice from its IBGE code: E and N are in units of 100 m
    # (west and north edges of the cell).
    code = t.ID_UNICO.str.extract(r"^200ME(\d+)N(\d+)$").astype(int).to_numpy() * 100
    row, col = (grid["north"] - code[:, 1]) // grid["cell"], (code[:, 0] - grid["west"]) // grid["cell"]
    mean = H.cell_mean(grid, change_, valid)
    return t.assign(change=mean[row, col], row=row, col=col)


def action(cells, limit):
    """Priority level x mean NDVI change of the cell below -limit or not. Cells without a valid change: no loss."""
    # Order matters in np.select: the first rule that applies wins. Priority 4 with loss -> recent_loss;
    # other priority 4 -> old_deficit; priority 3 without loss -> moderate_deficit; any other cell with
    # loss -> prevent; the rest (priorities 1-2 without loss) -> maintain.
    lost = cells.change < -limit
    top, third = cells.priority == 4, cells.priority == 3
    return pd.Series(np.select([top & lost, top, third & ~lost, lost], ACTIONS[:4], ACTIONS[4]), cells.index)


def action_table(cells, by):
    """Cells, area (km2), population and their shares for each group in `by`."""
    t = cells.groupby(by).agg(cells=("pop", "size"), population=("pop", "sum"))
    t.insert(1, "area_km2", t.cells * (H.CELL / 1000) ** 2)
    return t.assign(pct_area=100 * t.area_km2 / t.area_km2.sum(), pct_population=100 * t.population / t.population.sum())


def _paint(ax, cells, groups, grid, extent, colors):
    """One colour per group of cells; the few cells with recent loss also get a ring, too small to see without it."""
    a = np.zeros((*grid["shape"], 4))
    for k in groups:
        t = cells[cells.action == k]
        a[t.row, t.col] = to_rgba(colors[k])
    ax.imshow(a, extent=extent, interpolation="nearest", zorder=1)
    if "recent_loss" in groups and colors["recent_loss"] == ACTION_COLORS["recent_loss"]:
        t, step = cells[cells.action == "recent_loss"], grid["cell"] / 1000
        ax.scatter(extent[0] + (t.col + 0.5) * step, extent[3] - (t.row + 0.5) * step, s=26, fc="none",
                   ec=colors["recent_loss"], lw=0.8, zorder=4)


def _size(cells, k):
    t = cells[cells.action == k]
    return f"{len(t) * (H.CELL / 1000) ** 2:,.0f} km², {t['pop'].sum() / 1e6:.2f} million people"


def deficit_maps(cells, grid, folder):
    """Main figure: one panel for each group that lacks vegetation today, over all the analysed cells in grey."""
    groups = ["recent_loss", "old_deficit", "moderate_deficit"]
    titles = [f"{ACTION_LABELS[k]}\n{_size(cells, k)}" for k in groups]
    fig, axes, extent = base(3, grid, folder, titles, (18, 4.8))
    grey = dict.fromkeys(ACTIONS, OTHER_CELLS)
    for ax, k in zip(axes, groups):
        _paint(ax, cells, ACTIONS, grid, extent, {**grey, k: PANEL_COLORS[k]})
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=9, color=OTHER_CELLS, label="Other inhabited urban cells analysed")],
               loc="lower center", frameon=False, fontsize=11)
    fig.subplots_adjust(0.01, 0.07, 0.99, 0.9, wspace=0.02)
    return fig


def action_map(cells, grid, folder):
    """Supplement: the five groups in one map."""
    fig, (ax,), extent = base(1, grid, folder, [""], (9, 7.0))
    _paint(ax, cells, ACTIONS, grid, extent, ACTION_COLORS)
    handles = [Line2D([], [], marker="s", ls="", ms=9, color=ACTION_COLORS[k], label=f"{ACTION_LABELS[k]}\n{_size(cells, k)}")
               for k in ACTIONS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10, columnspacing=3)
    fig.subplots_adjust(0.01, 0.22, 0.99, 0.99)
    return fig


def drivers(px, period):
    """Which land-cover history each pixel had in the period: the four groups point to different tools."""
    # The first rule that applies wins: became urban; was already urban; natural vegetation replaced by a
    # non-urban use; any other land (mostly farming and plantations).
    a, b = (px["class"][y] for y in period)
    urban, natural = T.NAMES.index("urban"), T.NAMES.index("natural")
    return np.select([(a != urban) & (b == urban), a == urban, (a == natural) & (b != natural)], [0, 1, 2], 3)


def loss_by_driver(px, lost, driver):
    """NDVI loss (km2) by municipality and driver."""
    k = len(DRIVERS)
    # Count the lost pixels per (municipality, driver) and convert to km2 (one pixel = 0.0009 km2).
    m = np.bincount(px["mun"][lost].astype(int) * k + driver[lost], minlength=len(px["mun_names"]) * k).reshape(-1, k)
    return pd.DataFrame(m * N.PIXEL_KM2, pd.Index(px["mun_names"], name="municipality"), DRIVERS)


def driver_bars(table):
    """Two panels, one row per municipality, largest total loss first.

    Left: share of each driver in the loss of the municipality (bars of 100%). Right: total loss in km2."""
    t = table[DRIVERS].assign(total=table[DRIVERS].sum(axis=1)).sort_values("total")
    fig, (ax, total) = plt.subplots(1, 2, figsize=(11, 10), facecolor="white", sharey=True, width_ratios=(3, 1.3))
    left = np.zeros(len(t))
    for k in DRIVERS:
        share = (100 * t[k] / t.total).to_numpy()
        ax.barh(t.index, share, left=left, color=DRIVER_COLORS[k], height=0.76, label=DRIVER_LABELS[k], ec="white", lw=0.8)
        for i, v in enumerate(share):
            if v >= 6:                                              # smaller parts have no room for the number
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                        color=INK if k == "other_land" else "white")
        left += share
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_title("What happened to the land: share of the municipality's NDVI loss", fontsize=10.5, color=INK, loc="left")
    total.barh(t.index, t.total, color=LOSS, height=0.76)
    for i, v in enumerate(t.total):
        total.text(v + 1, i, f"{v:.1f} km²", va="center", fontsize=8, color=INK)
    total.set_xlim(0, t.total.max() * 1.25)
    total.set_title("Total NDVI loss, 2010–2022 (km²)", fontsize=10.5, color=INK, loc="left")
    for a in (ax, total):
        _clean(a)
        a.tick_params(axis="y", labelcolor=INK, labelsize=9)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
