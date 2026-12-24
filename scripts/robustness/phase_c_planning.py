"""Phase C read for urban management: where, how many people and which kind of action.

Nothing here is a new method. It crosses results that already exist: the NDVI change with the C2 threshold,
the C1 land-cover classes and the 2022 priority levels of Phase A (step 7).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import phase_c_hotspots as H
import phase_c_ndvi_change as N
import phase_c_transitions as T
from phase_c_change_figures import INK, _clean
from phase_c_hotspot_figures import base

ACTIONS = ["act_first", "old_deficit", "prevent", "maintain"]
ACTION_LABELS = {"act_first": "Act first: priority 4, NDVI fell", "old_deficit": "Old deficit: priority 4, no loss",
                 "prevent": "Prevent: priorities 1–3, NDVI fell", "maintain": "Maintain: priorities 1–3, no loss"}
ACTION_COLORS = {"act_first": "#ec4647", "old_deficit": "#6a4ce2", "prevent": "#f2a600", "maintain": "#dcdcdc"}
DRIVERS = ["became_urban", "already_urban", "natural_lost", "other_land"]
DRIVER_LABELS = {"became_urban": "Became urban in the period", "already_urban": "Already urban in 2010",
                 "natural_lost": "Natural vegetation replaced by other uses (not urban)", "other_land": "Other land"}
DRIVER_COLORS = {"became_urban": "#ec4647", "already_urban": "#6a4ce2", "natural_lost": "#008a17", "other_land": "#b5b5b5"}


def priority_cells(path, grid, change_, valid):
    """2022 priority table with the mean NDVI change of each cell (same valid pixels as C2 and C3)."""
    t = pd.read_csv(path, dtype={"CD_MUN": str})
    column = next(c for c in t.columns if c == "priority_main" or "0,3" in c)          # English or original name
    t = t.rename(columns={column: "priority"})[["ID_UNICO", "CD_MUN", "pop", "priority"]]
    code = t.ID_UNICO.str.extract(r"^200ME(\d+)N(\d+)$").astype(int).to_numpy() * 100
    row, col = (grid["north"] - code[:, 1]) // grid["cell"], (code[:, 0] - grid["west"]) // grid["cell"]
    mean = H.cell_mean(grid, change_, valid)
    return t.assign(change=mean[row, col], row=row, col=col)


def action(cells, limit):
    """Priority 4 or not x mean NDVI change of the cell below -limit or not. Cells without change: no loss."""
    top, lost = cells.priority == 4, cells.change < -limit
    return pd.Series(np.select([top & lost, top, lost], ACTIONS[:3], ACTIONS[3]), cells.index)


def action_table(cells, by):
    t = cells.groupby(by).agg(cells=("pop", "size"), population=("pop", "sum"))
    t.insert(1, "area_km2", t.cells * (H.CELL / 1000) ** 2)
    return t.assign(pct_area=100 * t.area_km2 / t.area_km2.sum(), pct_population=100 * t.population / t.population.sum())


def action_map(cells, grid, folder):
    fig, (ax,), extent = base(1, grid, folder, [""], (9, 6.6))
    step = grid["cell"] / 1000
    for k in reversed(ACTIONS):
        t = cells[cells.action == k]
        a = np.full((*grid["shape"], 4), 0.0)
        a[t.row, t.col] = [int(ACTION_COLORS[k][i:i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0]
        ax.imshow(a, extent=extent, interpolation="nearest", zorder=1 + ACTIONS[::-1].index(k) * 0.1)
    t = cells[cells.action == "act_first"]                                # too small to see without a ring
    ax.scatter(extent[0] + (t.col + 0.5) * step, extent[3] - (t.row + 0.5) * step, s=26, fc="none", ec=ACTION_COLORS["act_first"], lw=0.8, zorder=4)
    s = cells.groupby("action").agg(n=("pop", "size"), p=("pop", "sum"))
    handles = [Line2D([], [], marker="s", ls="", ms=9, color=ACTION_COLORS[k],
                      label=f"{ACTION_LABELS[k]}\n{s.n[k] * step ** 2:,.0f} km², {s.p[k] / 1e6:.2f} million people") for k in ACTIONS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10, columnspacing=3)
    fig.subplots_adjust(0.01, 0.17, 0.99, 0.99)
    return fig


def drivers(px, period):
    """Which land-cover history each pixel had in the period: the four groups point to different tools."""
    a, b = (px["class"][y] for y in period)
    urban, natural = T.NAMES.index("urban"), T.NAMES.index("natural")
    return np.select([(a != urban) & (b == urban), a == urban, (a == natural) & (b != natural)], [0, 1, 2], 3)


def loss_by_driver(px, lost, driver):
    """NDVI loss (km2) by municipality and driver."""
    k = len(DRIVERS)
    m = np.bincount(px["mun"][lost].astype(int) * k + driver[lost], minlength=len(px["mun_names"]) * k).reshape(-1, k)
    return pd.DataFrame(m * N.PIXEL_KM2, pd.Index(px["mun_names"], name="municipality"), DRIVERS)


def driver_bars(table):
    """Stacked bars, km2 of NDVI loss, largest total first."""
    t = table[DRIVERS].assign(total=table[DRIVERS].sum(axis=1)).sort_values("total")
    fig, ax = plt.subplots(figsize=(8.5, 9), facecolor="white")
    left = np.zeros(len(t))
    for k in DRIVERS:
        ax.barh(t.index, t[k], left=left, color=DRIVER_COLORS[k], height=0.74, label=DRIVER_LABELS[k], ec="white", lw=0.8)
        left += t[k].to_numpy()
    for i, v in enumerate(left):
        ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("NDVI loss above the threshold, 2010–2022 (km²)", color=INK)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    _clean(ax)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
    fig.tight_layout()
    return fig
