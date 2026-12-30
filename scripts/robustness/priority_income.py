"""
Income split of priority 4 (2022 priority map, Phase A, step 8).

Priority 4 (PD >= 158.9 inhab/ha and NDVI < 0.3) is split by the income of the census tract,
with no new priority level:

  * "Priority 4, low income": cells whose income is in the lower third of the income of the
    analysed urban cells, weighted by population;
  * "Priority 4, other": the remaining priority 4 cells with income data;
  * "Priority 4, no income data": priority 4 cells whose tract has no income value
    (tract absent from the table, value suppressed, "X", or no value, ".").

Income = Demographic Census 2022, aggregates by census tract, "Rendimento do Responsavel" (IBGE):
V06006 = median nominal monthly income of the householders with income (main) and V06004 =
mean (test). It is the income of the householder, by tract, not the income of the whole family.

Each 200 m cell takes the tract that covers the largest part of its area (main). As a test, the
cell takes the area-weighted mean of the tracts it overlaps (only tracts with a value count).

Inputs:
  * income table ``Agregados_por_setores_renda_responsavel_BR.csv`` (IBGE FTP, separator ";",
    decimal point "."; "X" = suppressed);
  * census tracts 2022 of the state, e.g. ``SP_setores_CD2022.zip`` (IBGE, SIRGAS 2000);
  * cell polygons and municipalities as in priority_figures.load_layers.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from priority_figures import UTM, _decorate

INCOME_VARS = {"V06006": "income_median", "V06004": "income_mean"}
GROUPS = {"low": "Priority 4, low income", "other": "Priority 4, other", "none": "Priority 4, no income data"}
GROUP_COLORS = {"low": "#5e1675", "other": "#e7a6c4", "none": "#9e9e9e"}


def read_income(path: str | Path, mun_codes) -> pd.DataFrame:
    """Income of each census tract of the SPMR municipalities. "X" (value suppressed by IBGE) and "."
    (no value, e.g. no householder with income) become missing."""
    d = pd.read_csv(path, sep=";", dtype=str)
    # The first seven digits of the tract code are the municipality code.
    d = d[d["CD_SETOR"].str[:7].isin({str(c) for c in mun_codes})].copy()
    for v in ("V06001", *INCOME_VARS):
        d[v] = pd.to_numeric(d[v].replace({"X": np.nan, ".": np.nan}))
    return d.rename(columns=INCOME_VARS | {"V06001": "householders"})[
        ["CD_SETOR", "householders", *INCOME_VARS.values()]]


def read_tracts(path: str | Path, mun_codes) -> gpd.GeoDataFrame:
    """Census tracts 2022 of the SPMR municipalities, in UTM 23S."""
    src = f"zip://{path}" if str(path).endswith(".zip") else str(path)
    t = gpd.read_file(src, columns=["CD_SETOR", "CD_MUN"])
    t = t[t["CD_MUN"].astype(str).isin({str(c) for c in mun_codes})]
    return t[["CD_SETOR", "geometry"]].to_crs(UTM)


def link_cells(cells: gpd.GeoDataFrame, tracts: gpd.GeoDataFrame, income: pd.DataFrame) -> pd.DataFrame:
    """Income of each cell from the census tracts it overlaps.

    Returns one row per cell (ID_UNICO) with, for each income variable:
      <var>          value of the tract that covers the largest part of the cell (main);
      <var>_areaw    area-weighted mean over the overlapped tracts that have a value (test);
    and CD_SETOR (largest tract) and frac_area_with_income (share of the cell area in tracts with a
    median value).
    """
    inter = gpd.overlay(cells[["ID_UNICO", "geometry"]], tracts, how="intersection", keep_geom_type=True)
    inter["m2"] = inter.area
    inter = inter.drop(columns="geometry").merge(income, on="CD_SETOR", how="left")
    # Main: the tract with the largest overlap (ties: first by tract code).
    major = inter.sort_values(["ID_UNICO", "m2", "CD_SETOR"], ascending=[True, False, True]) \
                 .drop_duplicates("ID_UNICO").set_index("ID_UNICO")
    out = major[["CD_SETOR", *INCOME_VARS.values()]].copy()
    # Test: area-weighted mean over the overlapped tracts with a value of that variable.
    for v in INCOME_VARS.values():
        ok = inter[v].notna()
        w = inter[ok].assign(wv=inter[ok][v] * inter[ok]["m2"]).groupby("ID_UNICO")[["wv", "m2"]].sum()
        out[f"{v}_areaw"] = w["wv"] / w["m2"]
    total = inter.groupby("ID_UNICO")["m2"].sum()
    with_income = inter[inter["income_median"].notna()].groupby("ID_UNICO")["m2"].sum()
    out["frac_area_with_income"] = (with_income / total).reindex(out.index).fillna(0.0)
    return out.reset_index()


def weighted_quantile(values, weights, q: float) -> float:
    """Quantile of `values` with weights (here: population), cells without a value left out.
    Uses the cumulative weight: the value at which the cumulative share of the weight reaches q."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(v) & (w > 0)
    v, w = v[ok], w[ok]
    order = np.argsort(v)
    cw = np.cumsum(w[order]) / w.sum()
    return float(v[order][np.searchsorted(cw, q)])


def split_priority4(t: pd.DataFrame, level_col: str, income_col: str, q: float = 1 / 3):
    """Group of each cell ("low", "other", "none"; empty for cells not in priority 4) and the
    income threshold: the q-quantile of the income of all analysed urban cells, weighted by population."""
    thr = weighted_quantile(t[income_col], t["pop"], q)
    p4 = t[level_col] == 4
    group = np.where(~p4, "", np.where(t[income_col].isna(), "none", np.where(t[income_col] <= thr, "low", "other")))
    return pd.Series(group, index=t.index), thr


def summary(t: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Cells, area (0.04 km2 per cell), population and shares of each priority 4 group."""
    p4_pop, p4_n = t.loc[group != "", "pop"].sum(), int((group != "").sum())
    rows = []
    for g, name in GROUPS.items():
        m = group == g
        rows.append({"group": name, "cells": int(m.sum()), "area_km2": m.sum() * 0.04,
                     "population": float(t.loc[m, "pop"].sum()),
                     "pct_priority4_cells": 100 * m.sum() / p4_n,
                     "pct_priority4_population": 100 * t.loc[m, "pop"].sum() / p4_pop,
                     "pct_urban_population": 100 * t.loc[m, "pop"].sum() / t["pop"].sum()})
    return pd.DataFrame(rows)


def income_map(t: pd.DataFrame, group: pd.Series, cells, mun, st, path: Path, title: str, source: str):
    """Map of the three priority 4 groups, in the layout of the published Figures 6 and 7."""
    g = cells.merge(t.assign(group=group.to_numpy())[["ID_UNICO", "group"]], on="ID_UNICO", how="inner")
    g = g[g.group != ""]
    rmsp = mun.union_all() if hasattr(mun, "union_all") else mun.unary_union
    x0, y0, x1, y1 = mun.total_bounds
    pad = 0.04 * (x1 - x0)
    extent = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    fig = plt.figure(figsize=(13, 7.4))
    ax = fig.add_axes([0.04, 0.03, 0.69, 0.9])
    for k in ("other", "none", "low"):          # low income drawn last, on top
        g[g.group == k].plot(ax=ax, color=GROUP_COLORS[k], lw=0, zorder=2.5)
    _decorate(ax, extent, mun, st, rmsp)
    handles = [Patch(facecolor="white", edgecolor="black", lw=1.6, label="SPMR boundary"),
               Patch(facecolor="white", edgecolor="#222222", lw=0.5, label="SPMR municipalities")] + \
              [Patch(facecolor=GROUP_COLORS[k], edgecolor="none", label=GROUPS[k]) for k in GROUPS]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.74, 0.45), frameon=False, fontsize=9,
               title="LEGEND", title_fontsize=11, alignment="left")
    fig.text(0.745, 0.88, title, fontsize=13, va="top", wrap=True)
    fig.text(0.745, 0.06, source, fontsize=7.5, va="bottom", wrap=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def read_favelas(path: str | Path) -> gpd.GeoDataFrame:
    """Favelas and urban communities (Favelas e Comunidades Urbanas, IBGE, Census 2022) of the SPMR,
    tract-based and non-tract-based ones together, in UTM 23S. Context layer only."""
    return gpd.read_file(path).to_crs(UTM)


def income_maps_pair(t: pd.DataFrame, group: pd.Series, cells, mun, st, path: Path, titles: tuple[str, str],
                     source: str, favelas: gpd.GeoDataFrame | None = None):
    """Figure for the main text: two maps side by side, in the layout of the published Figure 7.
    Left: all priority 4 cells. Right: priority 4 split by income, with the outline of the favelas and
    urban communities (thin line, no fill) as context."""
    g = cells.merge(t.assign(group=group.to_numpy())[["ID_UNICO", "group"]], on="ID_UNICO", how="inner")
    g = g[g.group != ""]
    rmsp = mun.union_all() if hasattr(mun, "union_all") else mun.unary_union
    x0, y0, x1, y1 = mun.total_bounds
    pad = 0.04 * (x1 - x0)
    extent = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.6))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.86, bottom=0.2, wspace=0.06)
    # Left: every priority 4 cell in one colour (as in the published Figure 7).
    g.plot(ax=ax[0], color="#9400d3", lw=0, zorder=2.5)
    # Right: the income groups; low income drawn last, on top.
    for k in ("other", "none", "low"):
        g[g.group == k].plot(ax=ax[1], color=GROUP_COLORS[k], lw=0, zorder=2.5)
    if favelas is not None:
        favelas.boundary.plot(ax=ax[1], color="#e66101", lw=0.18, zorder=5)
    for a, (title, letter) in zip(ax, zip(titles, "ab")):
        _decorate(a, extent, mun, st, rmsp)
        a.set_title(f"({letter}) {title}", fontsize=11, loc="left", pad=18)
    common = [Patch(facecolor="white", edgecolor="black", lw=1.6, label="SPMR boundary"),
              Patch(facecolor="white", edgecolor="#222222", lw=0.5, label="SPMR municipalities")]
    fig.legend(handles=common + [Patch(facecolor="#9400d3", edgecolor="none", label="Priority 4: high PD and low NDVI")],
               loc="lower left", bbox_to_anchor=(0.03, 0.06), frameon=False, fontsize=9, ncol=1, title="(a)",
               alignment="left")
    right = [Patch(facecolor=GROUP_COLORS[k], edgecolor="none", label=GROUPS[k]) for k in GROUPS]
    if favelas is not None:
        right.append(Patch(facecolor="none", edgecolor="#e66101", lw=0.8, label="Favelas and urban communities (IBGE, 2022)"))
    fig.legend(handles=right, loc="lower left", bbox_to_anchor=(0.52, 0.04), frameon=False, fontsize=9, ncol=2,
               title="(b)", alignment="left")
    fig.text(0.03, 0.005, source, fontsize=7.5, va="bottom", wrap=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def zoom_extent(g: gpd.GeoDataFrame, q: float = 0.005, pad_m: float = 2000.0):
    """Map frame around the urban core: the q and 1 - q quantiles of the cell centres in x and y,
    plus a margin. Returns the frame (x0, y0, x1, y1)."""
    c = g.geometry.centroid
    x0, x1 = np.quantile(c.x, [q, 1 - q])
    y0, y1 = np.quantile(c.y, [q, 1 - q])
    return (x0 - pad_m, y0 - pad_m, x1 + pad_m, y1 + pad_m)


def income_maps_pair_zoom(t: pd.DataFrame, group: pd.Series, cells, mun, st, path: Path, titles: tuple[str, str],
                          source: str, favelas: gpd.GeoDataFrame | None = None, q: float = 0.005):
    """Figure for the main text, zoomed on the urban core (same frame in both maps), with a small location
    map of the SPMR. (a) all priority 4 cells in light pink; (b) only the low-income priority 4 cells,
    with the outline of the favelas and urban communities on top (no fill). Returns the number of
    priority 4 cells outside the frame and of those not shown in (b), for the figure note."""
    g = cells.merge(t.assign(group=group.to_numpy())[["ID_UNICO", "group", "pop"]], on="ID_UNICO", how="inner")
    g = g[g.group != ""]
    rmsp = mun.union_all() if hasattr(mun, "union_all") else mun.unary_union
    x0, y0, x1, y1 = zoom_extent(g, q)
    c = g.geometry.centroid
    outside = ~((c.x >= x0) & (c.x <= x1) & (c.y >= y0) & (c.y <= y1))
    w, h = x1 - x0, y1 - y0
    fig, ax = plt.subplots(1, 2, figsize=(16, 16 * 0.46 * h / w + 2.2))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.17, wspace=0.06)
    # Left: every priority 4 cell in the light pink of "Priority 4, other" (Bruno, 30/12/2026).
    g.plot(ax=ax[0], color=GROUP_COLORS["other"], lw=0, zorder=2.5)
    # Right: only the low-income cells (Bruno, 30/12/2026); the favela outline is drawn on top, thick
    # enough to read at print size (about 17 cm wide) and without fill, so the cells stay visible.
    g[g.group == "low"].plot(ax=ax[1], color=GROUP_COLORS["low"], lw=0, zorder=2.5)
    if favelas is not None:
        favelas.boundary.plot(ax=ax[1], color="#ff7f00", lw=0.7, zorder=5)
    for a, (title, letter) in zip(ax, zip(titles, "ab")):
        _decorate(a, (x0, y0, x1, y1), mun, st, rmsp)
        a.set_title(f"({letter}) {title}", fontsize=11, loc="left", pad=18)
        # Write the unit with the last number of the scale bar ("20 km"), so it does not sit on the
        # boundaries to the right of the bar.
        for txt in list(a.texts):
            if txt.get_text() == "km":
                txt.remove()
            elif txt.get_text() == "20":
                txt.set_text("20 km")
                txt.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.8))
    # Location map: the SPMR and the frame of the two maps.
    loc = fig.add_axes([0.03, 0.02, 0.12, 0.12])
    gpd.GeoSeries([rmsp], crs=UTM).plot(ax=loc, color="#eeeeee", edgecolor="black", lw=0.6)
    loc.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="red", lw=1)
    loc.set_xticks([]); loc.set_yticks([]); loc.set_xlabel(""); loc.set_ylabel(""); loc.set_aspect("equal"); loc.set_title("SPMR and map frame", fontsize=7)
    fig.legend(handles=[Patch(facecolor="white", edgecolor="#222222", lw=0.5, label="Municipalities"),
                        Patch(facecolor=GROUP_COLORS["other"], edgecolor="none", label="Priority 4: high PD and low NDVI")],
               loc="lower left", bbox_to_anchor=(0.17, 0.06), frameon=False, fontsize=9, title="(a)", alignment="left")
    right = [Patch(facecolor=GROUP_COLORS["low"], edgecolor="none", label=GROUPS["low"])]
    if favelas is not None:
        right.append(Patch(facecolor="none", edgecolor="#ff7f00", lw=1.2, label="Favelas and urban communities (IBGE, 2022)"))
    fig.legend(handles=right, loc="lower left", bbox_to_anchor=(0.52, 0.05), frameon=False, fontsize=9, ncol=2,
               title="(b)", alignment="left")
    n_out, pop_out = int(outside.sum()), float(g.loc[outside, "pop"].sum())
    n_other, n_none = int((g.group == "other").sum()), int((g.group == "none").sum())
    note = (f"{source} Map frame: urban core; {n_out} priority 4 cells ({n_out * 0.04:.1f} km², "
            f"{pop_out:,.0f} people) are outside the frame. Map (b) leaves out {n_other + n_none:,} of the "
            f"{len(g):,} priority 4 cells: {n_other:,} not of low income and {n_none} with no income data.")
    fig.text(0.17, 0.005, note, fontsize=7.5, va="bottom", wrap=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return {"cells_outside": n_out, "km2_outside": n_out * 0.04, "population_outside": pop_out,
            "cells_not_in_b_other": n_other, "cells_not_in_b_no_income": n_none,
            "frame": (x0, y0, x1, y1)}
