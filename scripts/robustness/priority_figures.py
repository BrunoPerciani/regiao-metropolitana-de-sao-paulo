"""
Figures of the 2022 priority map (Phase A, step 7), in the layout of Figures 6 and 7 of the
published papers: priority levels on the IBGE Statistical Grid cells, and the cells of the
highest priority (priority 4), with the municipal boundaries, the sea, a coordinate grid
(UTM 23S, SIRGAS 2000), a north arrow and a scale bar.

Also the share of each municipality's area in priority cells (denominator = municipal area).

Inputs:
  * cell table with ``ID_UNICO`` and the priority level (notebook 07);
  * cell polygons ``cells_2022.parquet`` (IBGE Statistical Grid, Albers; Release data-v2.0);
  * RMSP municipalities ``municipalities_2022.gpkg`` (IBGE 2022, with AREA_KM2);
  * optional: municipalities of the state (for the background) as a zip or GeoPackage.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrow, Patch, Rectangle
from shapely.geometry import box

UTM = "EPSG:31983"  # SIRGAS 2000 / UTM zone 23S
# Colour of each priority level (green = low ... red = highest), as in the published figures.
PRIORITY_COLORS = {1: "#2ecc40", 2: "#f1e740", 3: "#f39c12", 4: "#d7191c"}
PRIORITY_NAMES = {1: "Priority 1 (low)", 2: "Priority 2", 3: "Priority 3", 4: "Priority 4 (highest)"}
SEA = "#91bbe9"


def load_layers(cells_geom: Path, municipalities: Path, state: Path | None = None):
    """Read the cell polygons, the municipalities and (optionally) the state, all in UTM 23S (metres),
    so that distances on the map and the scale bar are in metres.
    """
    cells = gpd.read_parquet(cells_geom)[["ID_UNICO", "geometry"]].to_crs(UTM)
    mun = gpd.read_file(municipalities).to_crs(UTM)
    st = gpd.read_file(state).to_crs(UTM) if state is not None else None
    return cells, mun, st


def _decorate(ax, extent, mun, st, rmsp):
    """Common map layout: sea, boundaries, coordinate grid every 60 km, north arrow and scale bar."""
    x0, y0, x1, y1 = extent
    frame = box(x0, y0, x1, y1)
    if st is not None:
        land = st.union_all() if hasattr(st, "union_all") else st.unary_union
        # The sea is drawn as the part of the map frame that is not land of the state.
        sea = frame.difference(land)
        gpd.GeoSeries([sea], crs=UTM).plot(ax=ax, color=SEA, edgecolor="#4d6f99", lw=0.4, zorder=0)
        st.boundary.plot(ax=ax, color="#555555", lw=0.3, zorder=1)
    mun.boundary.plot(ax=ax, color="#222222", lw=0.45, zorder=3)
    gpd.GeoSeries([rmsp], crs=UTM).boundary.plot(ax=ax, color="black", lw=1.6, zorder=4)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    xt = np.arange(np.ceil(x0 / 60000) * 60000, x1, 60000)
    yt = np.arange(np.ceil(y0 / 60000) * 60000, y1, 60000)
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels([f"{v:.0f}E" for v in xt], fontsize=8)
    ax.set_yticklabels([f"{v:.0f}N" for v in yt], fontsize=8, rotation=90, va="center")
    ax.xaxis.tick_top()
    ax.grid(color="#777777", lw=0.4, zorder=2)
    ax.set_xlabel(""); ax.set_ylabel("")
    # north arrow
    ax.add_patch(FancyArrow(x0 + 0.06 * (x1 - x0), y1 - 0.17 * (y1 - y0), 0, 0.09 * (y1 - y0),
                            width=0.012 * (x1 - x0), head_width=0.035 * (x1 - x0), head_length=0.05 * (y1 - y0),
                            color="black", zorder=6, length_includes_head=True))
    ax.text(x0 + 0.06 * (x1 - x0), y1 - 0.055 * (y1 - y0), "N", ha="center", va="bottom", fontsize=11, zorder=6)
    # scale bar, 0-20 km in 4 segments
    sx, sy, seg = x0 + 0.62 * (x1 - x0), y0 + 0.05 * (y1 - y0), 5000
    for i in range(4):
        ax.add_patch(Rectangle((sx + i * seg, sy), seg, 0.012 * (y1 - y0), facecolor="black" if i % 2 == 0 else "white",
                               edgecolor="black", lw=0.6, zorder=6))
    for i in (0, 2, 4):
        ax.text(sx + i * seg, sy + 0.02 * (y1 - y0), f"{i * 5}", ha="center", fontsize=8, zorder=6)
    ax.text(sx + 4 * seg + 2500, sy + 0.02 * (y1 - y0), "km", fontsize=8, zorder=6)


def priority_maps(levels: pd.DataFrame, level_col: str, cells, mun, st, out_prefix: Path,
                  title_all: str, title_top: str, source: str):
    """Two figures: all levels (Figure 6 layout) and priority 4 only (Figure 7 layout)."""
    # Only cells with a priority level are drawn; the rest of the map stays white ("not analysed").
    g = cells.merge(levels[["ID_UNICO", level_col]], on="ID_UNICO", how="inner")
    rmsp = mun.union_all() if hasattr(mun, "union_all") else mun.unary_union
    xa, ya, xb, yb = rmsp.bounds
    pad = 0.06 * (xb - xa)
    extent = (xa - pad, ya - pad, xb + pad, yb + pad)
    outs = []
    for kind in ("all", "top"):
        fig, ax = plt.subplots(figsize=(13, 7.4))
        if kind == "all":
            for k, col in PRIORITY_COLORS.items():
                g[g[level_col] == k].plot(ax=ax, color=col, lw=0, zorder=2.5)
            handles = [Patch(facecolor=c, edgecolor="none", label=PRIORITY_NAMES[k]) for k, c in PRIORITY_COLORS.items()]
            handles.append(Patch(facecolor="white", edgecolor="#999999",
                                 label="Not analysed (outside the urban\narea, no population or\n< 50% valid pixels)"))
            title = title_all
        else:
            g[g[level_col] == 4].plot(ax=ax, color="#9400d3", lw=0, zorder=2.5)
            handles = [Patch(facecolor="#9400d3", edgecolor="none", label="Priority 4: high PD and low NDVI")]
            title = title_top
        _decorate(ax, extent, mun, st, rmsp)
        handles = [Patch(facecolor="white", edgecolor="black", lw=1.6, label="SPMR boundary"),
                   Patch(facecolor="white", edgecolor="#222222", lw=0.5, label="SPMR municipalities")] + handles
        leg = fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.74, 0.45), frameon=False, fontsize=9,
                         title="LEGEND", title_fontsize=11, alignment="left")
        fig.text(0.745, 0.88, title, fontsize=13, va="top", wrap=True)
        fig.text(0.745, 0.08, source, fontsize=7.5, va="bottom", wrap=True)
        fig.subplots_adjust(left=0.04, right=0.73, top=0.93, bottom=0.03)
        path = Path(f"{out_prefix}_{kind}.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        outs.append(path)
    return outs


def municipal_shares(levels: pd.DataFrame, level_col: str, cells, mun) -> pd.DataFrame:
    """Area of priority 3 and priority 4 cells in each municipality (cells cut by the municipal
    boundary), as a share of the municipal area (IBGE AREA_KM2) and of its analysed urban area."""
    g = cells.merge(levels[["ID_UNICO", level_col, "pop"]], on="ID_UNICO", how="inner")
    # Cut the cells by the municipal boundaries, so a cell on a border is split between municipalities.
    # The population of each piece is proportional to its area (a full 200 m cell = 0.04 km2).
    inter = gpd.overlay(g, mun[["CD_MUN", "NM_MUN", "AREA_KM2", "geometry"]], how="intersection", keep_geom_type=True)
    inter["km2"] = inter.area / 1e6
    inter["pop_part"] = inter["pop"] * inter["km2"] / 0.04
    rows = []
    for (cd, nm, area), d in inter.groupby(["CD_MUN", "NM_MUN", "AREA_KM2"]):
        row = {"CD_MUN": cd, "municipality": nm, "area_km2": area, "analysed_urban_km2": d.km2.sum()}
        for k in (1, 2, 3, 4):
            row[f"priority{k}_km2"] = d.loc[d[level_col] == k, "km2"].sum()
        row["priority4_pop"] = d.loc[d[level_col] == 4, "pop_part"].sum()
        rows.append(row)
    s = pd.DataFrame(rows)
    # Start from all 39 municipalities, so those with no priority cells appear with 0 instead of missing.
    s = mun[["CD_MUN", "NM_MUN", "AREA_KM2"]].rename(columns={"NM_MUN": "municipality", "AREA_KM2": "area_km2"}).merge(
        s.drop(columns=["municipality", "area_km2"]), on="CD_MUN", how="left").fillna(0)
    # Two denominators: the whole municipal area (IBGE AREA_KM2) and the urban area analysed.
    s["pct_area_priority4"] = 100 * s.priority4_km2 / s.area_km2
    s["pct_area_priority3"] = 100 * s.priority3_km2 / s.area_km2
    s["pct_urban_priority4"] = 100 * s.priority4_km2 / s.analysed_urban_km2.where(s.analysed_urban_km2 > 0)
    return s.sort_values("pct_area_priority4", ascending=False).reset_index(drop=True)


def municipal_chart(s: pd.DataFrame, path: Path, title: str):
    """Horizontal bars: share of the municipal area in priority 4 and priority 3 (stacked).
    Each segment carries its own share; the label at the end of the bar is the sum of the two."""
    s = s.sort_values(["pct_area_priority4", "pct_area_priority3"])
    fig, ax = plt.subplots(figsize=(9.5, 11), constrained_layout=True)
    y = np.arange(len(s))
    ax.barh(y, s.pct_area_priority4, color=PRIORITY_COLORS[4], label="Priority 4 (highest priority)")
    ax.barh(y, s.pct_area_priority3, left=s.pct_area_priority4, color=PRIORITY_COLORS[3], label="Priority 3")
    for yi, (a4, a3) in enumerate(zip(s.pct_area_priority4, s.pct_area_priority3)):
        # A share is written inside its segment only when the segment is wide enough to hold it.
        if a4 >= 2.5:
            ax.text(a4 / 2, yi, f"{a4:.1f}", va="center", ha="center", fontsize=7, color="white")
        if a3 >= 2.5:
            ax.text(a4 + a3 / 2, yi, f"{a3:.1f}", va="center", ha="center", fontsize=7, color="black")
        if a4 + a3 > 0:
            ax.text(a4 + a3 + 0.4, yi, f"3 + 4 = {a4 + a3:.1f}%", va="center", fontsize=7.5, color="0.25")
    ax.set_yticks(y); ax.set_yticklabels(s.municipality, fontsize=8.5)
    ax.set_xlabel("Share of the municipal area (%)  [numbers inside the bars: share of each level; "
                  "at the end: sum of priorities 3 and 4]", fontsize=8.5)
    ax.set_xlim(0, (s.pct_area_priority4 + s.pct_area_priority3).max() * 1.22)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(title, fontsize=11, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- reading for managers
def municipal_ranking_chart(sheet: pd.DataFrame, path: Path, title: str, min_km2: float = 0.05) -> pd.DataFrame:
    """Ranking of the municipalities with priority 4, sorted by the share of the municipal population
    living in priority 4 cells (denominator: total population of the municipality in the 2022
    Statistical Grid, column population_2022 of the municipal sheet). Two more panels give the
    population and the area in priority 4. The share of the municipal area is in municipal_chart.
    Returns the table drawn."""
    s = sheet[sheet.priority4_km2 >= min_km2].sort_values("pct_population_priority4", ascending=True)
    s = s[["CD_MUN", "municipality", "population_2022", "priority4_pop", "pct_population_priority4",
           "priority4_km2", "pct_area_priority4"]]
    fig, ax = plt.subplots(1, 3, figsize=(13, 0.3 * len(s) + 2.0), sharey=True, constrained_layout=True,
                           gridspec_kw={"width_ratios": [1.4, 1, 1]})
    y = np.arange(len(s))
    for a, col, lab, fmt, scale in ((ax[0], "pct_population_priority4", "Share of the municipal population (%)", "{:.1f}%", 1),
                                    (ax[1], "priority4_pop", "Population in priority 4 (thousands)", "{:,.0f}", 1000),
                                    (ax[2], "priority4_km2", "Area in priority 4 (km²)", "{:.1f}", 1)):
        v = s[col] / scale
        a.barh(y, v, color=PRIORITY_COLORS[4] if a is ax[0] else "#e8898a")
        for yi, vi in zip(y, v):
            a.text(vi, yi, " " + fmt.format(vi), va="center", fontsize=7.5)
        a.set_xlabel(lab, fontsize=9); a.set_xlim(0, v.max() * 1.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].set_yticks(y); ax[0].set_yticklabels(s.municipality, fontsize=8.5)
    fig.suptitle(title, fontsize=10.5, x=0.01, ha="left")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return s.sort_values("pct_population_priority4", ascending=False).reset_index(drop=True)


def concentration_curve(t: pd.DataFrame, level_col: str, path: Path, title: str, marks=(10, 50, 100)):
    """Cumulative population reached by acting on the priority 4 cells, densest first
    (cells sorted by population). A reading of the existing map, with no new threshold."""
    # All cells have the same area (0.04 km2), so sorting by population is the same as sorting by PD.
    # The curve shows how much of the priority-4 population is reached by acting on the first km2.
    c = t.loc[t[level_col] == 4, ["pop"]].sort_values("pop", ascending=False)
    area = np.arange(1, len(c) + 1) * 0.04
    cum = c["pop"].cumsum().to_numpy()
    tot4, tot = cum[-1], t["pop"].sum()
    # Values at the marked areas (10, 50 and 100 km2), read on the curve by linear interpolation.
    rows = [{"area_km2": m, "population": float(np.interp(m, area, cum)),
             "pct_priority4_population": 100 * np.interp(m, area, cum) / tot4,
             "pct_urban_population": 100 * np.interp(m, area, cum) / tot} for m in marks if m <= area[-1]]
    rows.append({"area_km2": area[-1], "population": tot4, "pct_priority4_population": 100.0,
                 "pct_urban_population": 100 * tot4 / tot})
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(area, cum / 1e6, color=PRIORITY_COLORS[4], lw=2)
    ax.plot([0, area[-1]], [0, tot4 / 1e6], color="grey", ls=":", lw=1, label="uniform population")
    for r in rows[:-1]:
        ax.plot([r["area_km2"]] * 2, [0, r["population"] / 1e6], color="k", lw=0.6, ls="--")
        ax.text(r["area_km2"] + 0.015 * area[-1], r["population"] / 1e6, f"{r['area_km2']:.0f} km²: {r['population']/1e6:.2f} M "
                f"({r['pct_priority4_population']:.0f}%)", fontsize=8, va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1), zorder=5)
    ax.set_xlabel("Area of priority 4 cells acted on, densest first (km²)")
    ax.set_ylabel("Population reached (millions)")
    ax.set_title(title, fontsize=10, loc="left"); ax.legend(frameon=False, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return pd.DataFrame(rows)


def robustness_map(t: pd.DataFrame, rule_cols: list[str], cells, mun, st, path: Path, title: str, source: str):
    """Priority 4 cells by how many NDVI rules (0.3, 0.2, tertiles) put them in priority 4.
    The strictest core (all rules) is the same as the NDVI < 0.2 rule, because the rules are nested."""
    # For each cell, how many of the NDVI rules put it in priority 4 (0 to 3).
    n4 = sum((t[c] == 4).astype(int) for c in rule_cols)
    d = t.assign(n_rules=n4)[["ID_UNICO", "n_rules"]]
    g = cells.merge(d[d.n_rules > 0], on="ID_UNICO", how="inner")
    rmsp = mun.union_all() if hasattr(mun, "union_all") else mun.unary_union
    xa, ya, xb, yb = rmsp.bounds
    pad = 0.06 * (xb - xa)
    extent = (xa - pad, ya - pad, xb + pad, yb + pad)
    colors = {1: "#fcbba1", 2: "#fb6a4a", 3: "#99000d"}
    labels = {1: "Priority 4 under 1 of the 3 NDVI rules", 2: "under 2 of the 3 rules",
              3: "under all 3 rules (strictest core)"}
    fig, ax = plt.subplots(figsize=(13, 7.4))
    for k, col in colors.items():
        g[g.n_rules == k].plot(ax=ax, color=col, lw=0, zorder=2.5)
    _decorate(ax, extent, mun, st, rmsp)
    handles = [Patch(facecolor="white", edgecolor="black", lw=1.6, label="SPMR boundary"),
               Patch(facecolor="white", edgecolor="#222222", lw=0.5, label="SPMR municipalities")] + \
              [Patch(facecolor=c, edgecolor="none", label=labels[k]) for k, c in colors.items()]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.74, 0.45), frameon=False, fontsize=9,
               title="LEGEND", title_fontsize=11, alignment="left")
    fig.text(0.745, 0.88, title, fontsize=13, va="top", wrap=True)
    fig.text(0.745, 0.08, source, fontsize=7.5, va="bottom", wrap=True)
    fig.subplots_adjust(left=0.04, right=0.73, top=0.93, bottom=0.03)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    out = t.assign(n_rules=n4).groupby("n_rules").agg(cells=("pop", "size"), population=("pop", "sum"))
    out["area_km2"] = out.cells * 0.04
    return out.reset_index()


def municipal_sheet(shares: pd.DataFrame, cells_all: pd.DataFrame, robust: pd.DataFrame | None = None) -> pd.DataFrame:
    """One line per municipality: total population (Statistical Grid 2022), analysed urban area,
    priority 4 area, population and shares. NDVI loss and gain are joined later by CD_MUN
    (they come from the land-use change analysis, Phase C)."""
    # Total population of each municipality from all grid cells (not only the analysed ones), used as
    # the denominator of the share of the population in priority 4.
    pop = cells_all.groupby("CD_MUN")["pop"].sum().rename("population_2022")
    s = shares.copy()
    s["CD_MUN"] = s["CD_MUN"].astype(str)
    pop.index = pop.index.astype(str)
    s = s.merge(pop, left_on="CD_MUN", right_index=True, how="left")
    s["pct_population_priority4"] = 100 * s.priority4_pop / s.population_2022
    if robust is not None:
        s = s.merge(robust, on="CD_MUN", how="left")
    cols = ["CD_MUN", "municipality", "population_2022", "area_km2", "analysed_urban_km2", "priority4_km2",
            "pct_area_priority4", "pct_urban_priority4", "priority4_pop", "pct_population_priority4",
            "priority3_km2", "pct_area_priority3"] + ([c for c in robust.columns if c != "CD_MUN"] if robust is not None else [])
    return s[cols].sort_values("priority4_pop", ascending=False).reset_index(drop=True)
