"""
Favelas and urban communities x 2022 priority map (Phase A, step 8, reading for the text).

How much of each priority level, and of each income group of priority 4, lies in favelas and urban
communities (Favelas e Comunidades Urbanas, FCU, IBGE, Demographic Census 2022). The FCU layer does
not change any classification: it is only crossed with the cells that are already classified.

Steps
-----
1. The FCU polygons (tract-based and non-tract-based, ``data/census/favelas/``) are repaired
   (``make_valid``) and merged into one geometry (``union_all``), so that overlapping polygons are
   not counted twice.
2. Areas are measured in the Albers equal-area projection of the IBGE Statistical Grid (the CRS of
   ``cells_2022.parquet``), where each 200 m cell has exactly 0.04 km2. A UTM projection would distort
   areas slightly across the region; an equal-area one does not.
3. Each analysed urban cell gets ``favela_km2``, the area of the merged FCU geometry inside it.
4. Two readings per group of cells:
   * cells that **touch** a favela (``favela_km2 > 0``), and
   * cells that are **at least 50% favela** (``favela_km2 >= 0.02`` km2, half of a 0.04 km2 cell),
     the stricter reading, comparable to the 50% rule used for the urban mask.
   The population of a group is the population of its cells (Statistical Grid 2022); "population in
   touching cells" is not the population living inside favelas, only in cells that overlap them.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

CELL_KM2 = 0.04          # area of a 200 m cell
HALF_CELL_KM2 = 0.02     # "at least 50% of the cell is favela"


def favela_area_per_cell(cells_geom_path: str | Path, ids, favelas_path: str | Path) -> tuple[np.ndarray, float]:
    """Area of favela (km2) inside each cell of `ids` (array, same order), and the area of all SPMR
    favelas (km2, merged polygons).

    cells_geom_path  cells_2022.parquet (IBGE Statistical Grid, Albers equal-area)
    ids              ID_UNICO of the analysed cells
    favelas_path     SPMR FCU GeoPackage (any CRS; reprojected to the grid CRS)
    """
    cells = gpd.read_parquet(cells_geom_path)[["ID_UNICO", "geometry"]]
    cells = cells[cells["ID_UNICO"].isin(set(ids))]
    fav = gpd.read_file(favelas_path).to_crs(cells.crs)
    # Repair invalid polygons and merge all of them: overlapping polygons are counted once.
    merged = fav.make_valid().union_all()
    merged = gpd.GeoDataFrame(geometry=[merged], crs=cells.crs).explode(index_parts=False)
    inter = gpd.overlay(cells, merged, how="intersection", keep_geom_type=True)
    km2 = inter.assign(km2=inter.area / 1e6).groupby("ID_UNICO")["km2"].sum()
    # Same order as `ids` (cells with no favela get 0); returned as a plain array to avoid index alignment.
    out = pd.Series(np.asarray(ids)).map(km2).fillna(0.0).to_numpy()
    return out, float(merged.area.sum() / 1e6)


def describe(d: pd.DataFrame, total_favela_urban_km2: float, n_urban: int) -> dict:
    """Favela readings of one group of cells (rows of the cell table with pop and favela_km2)."""
    touch = d["favela_km2"] > 0
    half = d["favela_km2"] >= HALF_CELL_KM2
    return {"cells": len(d), "area_km2": len(d) * CELL_KM2, "pct_urban_area": 100 * len(d) / n_urban,
            "population": float(d["pop"].sum()),
            "favela_km2": float(d["favela_km2"].sum()),
            # share of the group's area that is favela
            "pct_area_favela": 100 * d["favela_km2"].sum() / (len(d) * CELL_KM2) if len(d) else np.nan,
            # share of all favela area inside analysed urban cells that falls in this group
            "pct_of_urban_favela_area": 100 * d["favela_km2"].sum() / total_favela_urban_km2,
            "pct_cells_touching": 100 * touch.mean() if len(d) else np.nan,
            "cells_at_least_50pct": int(half.sum()),
            "population_touching": float(d.loc[touch, "pop"].sum()),
            "population_at_least_50pct": float(d.loc[half, "pop"].sum())}


def tables(t: pd.DataFrame, low_income_threshold: float):
    """Two tables from the cell table `t` (columns pop, PD, NDVI, priority_main, income_median,
    priority4_income_group, favela_km2): by priority level, and by income group of priority 4 with
    reference groups."""
    F, n = t["favela_km2"].sum(), len(t)
    by_level = pd.DataFrame([{"priority": k, **describe(t[t.priority_main == k], F, n)} for k in (1, 2, 3, 4)]
                            + [{"priority": "all analysed urban cells", **describe(t, F, n)}])
    p4 = t[t.priority_main == 4]
    high_pd = t[t.PD >= 158.9]
    low = t["income_median"] <= low_income_threshold
    rows = [("Priority 4, low income", p4[p4.priority4_income_group == "low"]),
            ("Priority 4, other", p4[p4.priority4_income_group == "other"]),
            ("Priority 4, no income data", p4[p4.priority4_income_group == "none"]),
            ("Priority 4, all", p4),
            ("High PD with NDVI >= 0.3 (not priority 4)", high_pd[high_pd.NDVI >= 0.3]),
            ("Low income, all urban cells", t[low]),
            ("Low income, not priority 4", t[low & (t.priority_main != 4)]),
            ("Not priority 4", t[t.priority_main != 4]),
            ("All analysed urban cells", t)]
    by_group = pd.DataFrame([{"group": g, **describe(d, F, n)} for g, d in rows])
    return by_level, by_group


# --------------------------------------------------------------------------- supplementary figure
def contact_shares(t: pd.DataFrame) -> pd.DataFrame:
    """Share of the priority 4 cells of each income group by contact with favelas: half or more of the
    cell is favela (favela_km2 >= 0.02), less than half (0 < favela_km2 < 0.02), no favela (0)."""
    rows = []
    for g, name in (("low", "Priority 4, low income"), ("other", "Priority 4, other")):
        d = t[(t.priority_main == 4) & (t.priority4_income_group == g)]
        half = d.favela_km2 >= HALF_CELL_KM2
        some = (d.favela_km2 > 0) & ~half
        none = d.favela_km2 == 0
        for lab, m in (("half or more of the cell is favela", half), ("less than half is favela", some),
                       ("no favela in the cell", none)):
            rows.append({"group": name, "contact": lab, "cells": int(m.sum()), "cells_total": len(d),
                         "pct_cells": 100 * m.mean(), "population": float(d.loc[m, "pop"].sum())})
    return pd.DataFrame(rows)


def overlap_windows(low: gpd.GeoDataFrame, inside_km2: np.ndarray, size_m: float = 7000, step_m: float = 500,
                    min_sep_m: float = 12000, n: int = 3):
    """The `n` square windows (side `size_m`) with the largest area of low-income priority 4 inside
    favelas. Candidate windows start every `step_m` on a grid; a cell counts in a window when the west
    and north edges of the cell (from its ID_UNICO) fall in it. Windows are taken in decreasing order
    of area, skipping any whose origin is closer than `min_sep_m` on both axes to one already taken
    (so the windows are at least 12 km apart along x or along y). Returns (area_m2, x0, y0) tuples."""
    xy = low["ID_UNICO"].str.extract(r"E(\d+)N(\d+)$").astype(float) * 100   # west and north edges (m)
    x, y, a = xy[0].to_numpy(), xy[1].to_numpy(), np.asarray(inside_km2) * 1e6
    gx = np.arange(x.min(), x.max(), step_m)
    gy = np.arange(y.min(), y.max(), step_m)
    cand = sorted(((a[(x >= x0) & (x < x0 + size_m) & (y >= y0) & (y < y0 + size_m)].sum(), x0, y0)
                   for x0 in gx for y0 in gy), reverse=True)
    win = []
    for s, x0, y0 in cand:
        if all(max(abs(x0 - q[1]), abs(y0 - q[2])) >= min_sep_m for q in win):
            win.append((float(s), float(x0), float(y0)))
        if len(win) == n:
            break
    return win


def overlap_figure(t: pd.DataFrame, cells_geom_path, favelas_path, mun, path: Path, source: str,
                   size_m: float = 7000):
    """Supplementary figure: (a)-(c) the three 7 km windows with most low-income priority 4 inside
    favelas (purple = part of the cell inside a favela, light pink = part outside, orange = favela
    outline, black = municipal boundaries), with a location map; (d) contact of the priority 4 cells of
    each income group with favelas (% of cells). Maps in the Albers equal-area CRS of the grid.
    Returns the windows and the table of (d)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from shapely.geometry import Point, box

    PUR, PINK, OR = "#5e1675", "#e7a6c4", "#e66101"
    cells = gpd.read_parquet(cells_geom_path)[["ID_UNICO", "geometry"]]
    low = cells.merge(t.loc[(t.priority_main == 4) & (t.priority4_income_group == "low"), ["ID_UNICO"]], on="ID_UNICO")
    fav = gpd.read_file(favelas_path).to_crs(cells.crs)
    merged = fav.make_valid().union_all()
    inside = gpd.GeoSeries(low.geometry.intersection(merged), crs=cells.crs)
    win = overlap_windows(low, inside.area.to_numpy() / 1e6, size_m)
    mun_a = mun.to_crs(cells.crs)
    contact = contact_shares(t)

    fig = plt.figure(figsize=(13, 7.9))
    axes = [fig.add_axes([0.02 + i * 0.325, 0.4, 0.305, 0.555]) for i in range(3)]
    for ax, (s, x0, y0), letter in zip(axes, win, "abc"):
        low.plot(ax=ax, color=PINK, edgecolor="white", lw=0.4)
        inside[~inside.is_empty].plot(ax=ax, color=PUR)
        gpd.GeoSeries([merged], crs=cells.crs).boundary.plot(ax=ax, color=OR, lw=0.9)
        mun_a.boundary.plot(ax=ax, color="black", lw=0.8)
        ax.set_xlim(x0, x0 + size_m); ax.set_ylim(y0, y0 + size_m)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel(""); ax.set_aspect("equal")
        name = mun_a[mun_a.contains(Point(x0 + size_m / 2, y0 + size_m / 2))]["NM_MUN"]
        ax.set_title(f"({letter}) {name.iloc[0] if len(name) else ''}", loc="left", fontsize=11)
        # 2 km scale bar
        ax.plot([x0 + 400, x0 + 2400], [y0 + 400] * 2, color="black", lw=3)
        ax.text(x0 + 1400, y0 + 550, "2 km", ha="center", va="bottom", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    # Location map of the three windows in the SPMR.
    loc = fig.add_axes([0.02, 0.075, 0.16, 0.22])
    gpd.GeoSeries([mun_a.union_all()], crs=cells.crs).plot(ax=loc, color="#eeeeee", edgecolor="black", lw=0.6)
    for (s, x0, y0), letter in zip(win, "abc"):
        gpd.GeoSeries([box(x0, y0, x0 + size_m, y0 + size_m)], crs=cells.crs).boundary.plot(ax=loc, color="red", lw=1)
        loc.text(x0 + size_m / 2, y0 + size_m + 1500, letter, ha="center", va="bottom", fontsize=8, color="red")
    loc.set_xticks([]); loc.set_yticks([]); loc.set_xlabel(""); loc.set_ylabel(""); loc.set_aspect("equal"); loc.set_title("Location of (a)-(c)", fontsize=8)
    fig.legend(handles=[Patch(facecolor=PUR, label="Priority 4, low income: part inside a favela"),
                        Patch(facecolor=PINK, label="Priority 4, low income: part outside favelas"),
                        Patch(facecolor="none", edgecolor=OR, label="Favelas and urban communities (IBGE, 2022)"),
                        Patch(facecolor="none", edgecolor="black", label="Municipal boundaries")],
               loc="lower left", bbox_to_anchor=(0.02, 0.325), ncol=4, frameon=False, fontsize=9)
    # (d) contact of the cells with favelas, % of cells
    ax = fig.add_axes([0.32, 0.135, 0.62, 0.15])
    cols = {"half or more of the cell is favela": (PUR, "white"), "less than half is favela": (PINK, "black"),
            "no favela in the cell": ("#e6e6e6", "black")}
    for yv, g in zip((1, 0), ("Priority 4, low income", "Priority 4, other")):
        left = 0
        for lab, (fc, tc) in cols.items():
            r = contact[(contact.group == g) & (contact.contact == lab)].iloc[0]
            ax.barh(yv, r.pct_cells, 0.6, left=left, color=fc, edgecolor="white", lw=2)
            ax.text(left + r.pct_cells / 2, yv if r.pct_cells > 5 else yv - 0.45, f"{r.pct_cells:.0f}%",
                    ha="center", va="center", color=tc if r.pct_cells > 5 else "black", fontsize=9)
            left += r.pct_cells
    ax.set_yticks((1, 0), ("Priority 4, low income\n(3,619 cells)".replace("3,619", f"{contact.cells_total.iloc[0]:,}"),
                           f"Priority 4, other\n({contact.cells_total.iloc[3]:,} cells)"))
    ax.set_xticks([]); ax.set_xlim(0, 100); ax.set_ylim(-0.7, 1.45)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("(d) Contact of the priority 4 cells with favelas (% of cells)", loc="left", fontsize=11)
    fig.legend(handles=[Patch(facecolor=c[0], label=lab.capitalize()) for lab, c in cols.items()],
               loc="lower left", bbox_to_anchor=(0.32, 0.065), ncol=3, frameon=False, fontsize=9)
    fig.text(0.02, 0.005, source + " Windows (a)-(c): the three 7 km squares with the largest area of low-income "
             "priority 4 inside favelas (windows on a 500 m grid, at least 12 km apart along one axis); titles give the municipality at the "
             "window centre; the windows do not represent the whole SPMR.", fontsize=7.5, va="bottom", wrap=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return win, contact
