"""
Phase A, data preparation: the analysis table of IBGE Statistical Grid cells.

Input: the Phase B cell table (``cells_long.parquet``, Release data-v2.0), one row per cell and
NDVI window (W2000, W2010, W2022), and ``data/census/grid/cells_2010.csv`` (to know which cells
are 200 m in 2010).

Main rule (methodology text, sections 3.2.1, 3.2.3 and 3.2.4):
  * windows W2010 and W2022 only (2000 has no population density);
  * 200 m cells that are 200 m in both censuses;
  * cell inside the urban mask: at least 50% of the cell in MapBiomas class 24 of the year, in
    2010 and in 2022 (decision of 24/12/2026; the IBGE Urbanized Areas in 2022 are a
    sensitivity test, ``urban_source="ibge"``);
  * population > 0 (PD > 0, needed for log PD);
  * at least 50% valid pixels (``excluir_menos_50pct`` False) and NDVI of the pixels with no
    land-use change in the window (``ndvi_media_estavel``), with at least 50% valid stable pixels;
  * NDVI inside [-1, 1].

Every option of the sensitivity tests is a parameter of :func:`analysis_table`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CELL = 200.0
WINDOWS = {2010: "W2010", 2022: "W2022"}
NDVI_COLUMNS = {
    "stable": ("ndvi_media_estavel", "frac_validos_estavel"),  # main
    "all": ("ndvi_media", "frac_validos"),                     # land-use change included
    "dry": ("ndvi_seca", "frac_validos_seca"),                 # April-September composite
    "single_year": ("ndvi_ano_unico", "frac_validos"),         # 2010 or 2022 only
    "window_median": ("ndvi_mediana_janela", "frac_validos"),
}


def read_cells(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"CD_MUN": str})


def cell_xy(ids: pd.Series) -> pd.DataFrame:
    """Cell centre (Albers, m). The IBGE code gives the west edge (E x 100 m) and north edge (N x 100 m)."""
    p = ids.str.extract(r"^(?P<size>200M|1KM)E(?P<e>\d+)N(?P<n>\d+)$")
    west = p["e"].astype(float) * 100
    north = p["n"].astype(float) * 100
    size = np.where(p["size"] == "1KM", 1000.0, 200.0)
    return pd.DataFrame({"x": west + size / 2, "y": north - size / 2}, index=ids.index)


def grid_index(x: pd.Series, y: pd.Series, cell: float = CELL):
    """Row and column of each cell centre on a regular grid (row 0 = north)."""
    col = np.rint((x - x.min()) / cell).astype(int)
    row = np.rint((y.max() - y) / cell).astype(int)
    return row.to_numpy(), col.to_numpy()


def analysis_table(cells: pd.DataFrame, year: int, *, cells_2010: pd.DataFrame | None = None,
                   ndvi: str = "stable", valid_min: float = 0.5, urban_min: float | None = None,
                   urban_source: str = "mapbiomas", only_200_both: bool = True) -> pd.DataFrame:
    """Cells used in the NDVI x PD analysis of one census year.

    ndvi         key of NDVI_COLUMNS ("stable" = main)
    valid_min    minimum fraction of valid pixels (0.5 main, 0.75 test)
    urban_min    minimum urban fraction of the cell; None = the 50% rule of the Phase B table
    urban_source "mapbiomas" (class 24 of the year, main) or "ibge" (IBGE Urbanized Areas in
                 2022, class 24 in 2010: sensitivity test)
    """
    w = cells[cells["janela"] == WINDOWS[year]].copy()
    n0 = len(w)
    log = [("cells in the window", n0)]

    if only_200_both:
        w = w[w["tamanho_celula"] == 200]
        if year == 2022 and cells_2010 is not None:
            ids200 = set(cells_2010.loc[cells_2010["tamanho_celula"] == 200, "ID_UNICO"])
            w = w[w["ID_UNICO"].isin(ids200)]
        log.append(("200 m in both censuses", len(w)))

    if urban_source == "mapbiomas":
        frac_urb = w["frac_urbana"]
    elif urban_source == "ibge":
        frac_urb = w["frac_area_urbanizada_2022"] if year == 2022 else w["frac_urbana"]
    else:
        raise ValueError(urban_source)
    w["frac_urban_mask"] = frac_urb
    w = w[frac_urb >= (0.5 if urban_min is None else urban_min)]
    log.append((f"urban fraction >= {0.5 if urban_min is None else urban_min:.0%} ({urban_source})", len(w)))

    w = w[w["pop"] > 0]
    log.append(("population > 0", len(w)))

    col, frac_col = NDVI_COLUMNS[ndvi]
    w = w[(w["frac_validos"] >= valid_min) & (w[frac_col] >= valid_min)]
    log.append((f"valid pixels >= {valid_min:.0%} ({frac_col})", len(w)))

    w["NDVI"] = w[col]
    w = w[np.isfinite(w["NDVI"]) & w["NDVI"].between(-1, 1) & np.isfinite(w["dp_hab_ha"])]
    log.append(("finite NDVI in [-1, 1]", len(w)))

    w["DP"] = w["dp_hab_ha"]
    w["log_DP"] = np.log(w["DP"])
    w[["x", "y"]] = cell_xy(w["ID_UNICO"])
    w = w.reset_index(drop=True)
    w.attrs.update(year=year, ndvi=col, valid_min=valid_min, urban_source=urban_source,
                   urban_min=0.5 if urban_min is None else urban_min, filter_log=log)
    return w


def aggregate_1km(cells: pd.DataFrame, year: int, *, ndvi: str = "stable", valid_min: float = 0.5,
                  urban_min: float = 0.5, urban_source: str = "mapbiomas") -> pd.DataFrame:
    """MAUP test: 200 m cells of the window summed to 1 km cells.

    Population is summed (PD = pop / 100 ha, over the 200 m cells present); NDVI is the mean of
    the 200 m cells weighted by their number of valid pixels; the urban fraction is the mean
    over the 25 sub-cells (missing sub-cells count as 0). A 1 km cell enters if its urban
    fraction, valid fraction and population follow the same rules as the 200 m cells.
    """
    w = cells[(cells["janela"] == WINDOWS[year]) & (cells["tamanho_celula"] == 200)].copy()
    col, frac_col = NDVI_COLUMNS[ndvi]
    xy = cell_xy(w["ID_UNICO"])
    w["kx"] = np.floor((xy["x"]) / 1000).astype(int)
    w["ky"] = np.floor((xy["y"]) / 1000).astype(int)
    w["frac_urb"] = w["frac_area_urbanizada_2022"] if (year == 2022 and urban_source == "ibge") else w["frac_urbana"]
    w["valid_w"] = w[frac_col].fillna(0)
    w["ndvi_w"] = w[col].fillna(0) * w["valid_w"]
    g = w.groupby(["kx", "ky"]).agg(pop=("pop", "sum"), n=("pop", "size"), frac_urb=("frac_urb", "sum"),
                                     valid=("valid_w", "sum"), ndvi_w=("ndvi_w", "sum"))
    g = g.reset_index()
    g["frac_urban_mask"] = g["frac_urb"] / 25
    g["frac_valid"] = g["valid"] / 25
    g["NDVI"] = g["ndvi_w"] / g["valid"].where(g["valid"] > 0)
    g["DP"] = g["pop"] / 100.0
    g = g[(g["frac_urban_mask"] >= urban_min) & (g["pop"] > 0) & (g["frac_valid"] >= valid_min)
          & g["NDVI"].between(-1, 1)].copy()
    g["log_DP"] = np.log(g["DP"])
    g["x"] = g["kx"] * 1000 + 500.0
    g["y"] = g["ky"] * 1000 + 500.0
    g = g.reset_index(drop=True)
    g.attrs.update(year=year, cell=1000.0)
    return g
