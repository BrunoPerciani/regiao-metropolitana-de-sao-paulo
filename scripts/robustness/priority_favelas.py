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
