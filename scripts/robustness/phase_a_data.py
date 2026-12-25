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
  * at least 50% valid pixels (``exclude_below_50pct`` False) and NDVI of the pixels with no
    land-use change in the window (``ndvi_mean_stable``), with at least 50% valid stable pixels;
  * NDVI inside [-1, 1].

Every option of the sensitivity tests is a parameter of :func:`analysis_table`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Side of the analysis cells in metres.
CELL = 200.0
WINDOWS = {2010: "W2010", 2022: "W2022"}
# NDVI variant -> (column with the NDVI of the cell, column with its share of valid pixels).
# Both are columns of cells_long (scripts/gee/build_cell_table.py).
NDVI_COLUMNS = {
    "stable": ("ndvi_mean_stable", "frac_valid_stable"),  # main
    "all": ("ndvi_mean", "frac_valid"),                     # land-use change included
    "dry": ("ndvi_dry", "frac_valid_dry"),                 # April-September composite
    "single_year": ("ndvi_single_year", "frac_valid"),         # 2010 or 2022 only
    "window_median": ("ndvi_window_median", "frac_valid"),
}


# Portuguese column names of Release data-v2.0 (and of data/census/grid before the translation)
# -> English names of the repository glossary. Tables that already use the English names pass
# through unchanged.
PT_TO_EN = {
    'janela': 'window',
    'ndvi_media_com_agua': 'ndvi_mean_with_water',
    'ndvi_media_estavel': 'ndvi_mean_stable',
    'ndvi_media': 'ndvi_mean',
    'n_pixels_validos': 'n_valid_pixels',
    'frac_validos_estavel': 'frac_valid_stable',
    'frac_validos_seca': 'frac_valid_dry',
    'frac_validos': 'frac_valid',
    'ndvi_seca': 'ndvi_dry',
    'ndvi_mediana_janela': 'ndvi_window_median',
    'ndvi_ano_unico': 'ndvi_single_year',
    'frac_mudanca': 'frac_change',
    'frac_silvicultura': 'frac_forest_plantation',
    'frac_agropecuaria': 'frac_farming',
    'frac_urbana': 'frac_urban',
    'frac_agua': 'frac_water',
    'frac_outras_nao_vegetadas': 'frac_other_non_vegetated',
    'flag_mudanca': 'change_flag',
    'excluir_menos_50pct': 'exclude_below_50pct',
    'dentro_area_urbanizada': 'inside_urbanized_area',
    'tamanho_celula': 'cell_size_m',
    'frac_rmsp': 'frac_spmr',
    'dp_hab_ha': 'pd_inhab_ha',
    'classe_degurba': 'degurba_class',
    'frac_area_urbanizada_2019': 'frac_urbanized_area_2019',
    'frac_area_urbanizada_2022': 'frac_urbanized_area_2022',
}


def to_english(df: pd.DataFrame) -> pd.DataFrame:
    """Rename any Portuguese column to its English name; other columns are untouched."""
    return df.rename(columns={k: v for k, v in PT_TO_EN.items() if k in df.columns})


def read_cells(path: str | Path) -> pd.DataFrame:
    """Phase B cell table (cells_long), with the English column names."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"CD_MUN": str})
    return to_english(df)


def read_cells_2010(path: str | Path) -> pd.DataFrame:
    """ID_UNICO and cell size of the 2010 grid (data/census/grid/cells_2010.csv)."""
    head = pd.read_csv(path, nrows=0).columns
    # Read only the header first to know which name the size column has.
    size = "cell_size_m" if "cell_size_m" in head else "tamanho_celula"
    return to_english(pd.read_csv(path, usecols=["ID_UNICO", size]))


def cell_xy(ids: pd.Series) -> pd.DataFrame:
    """Cell centre (Albers, m), from the IBGE code.

    200 m cells (200ME56990N86542): E and N in units of 100 m, taken as the west and north edges.
    1 km cells (1KME5695N8656): E and N in units of 1 km; with N as the south edge, the 1 km cells
    tile exactly with the 200 m cells (no overlap with the 200 m cells of 2010, and every 200 m
    cell of 2022 that was 1 km in 2010 falls inside that 1 km cell; checked on 24/12/2026).
    """
    # Split the ID into size, E and N, e.g. "200ME56990N86542" -> size 200M, E 56990, N 86542.
    p = ids.str.extract(r"^(?P<size>200M|1KM)E(?P<e>\d+)N(?P<n>\d+)$")
    km = (p["size"] == "1KM").to_numpy()
    e, n = p["e"].astype(float).to_numpy(), p["n"].astype(float).to_numpy()
    west = np.where(km, e * 1000, e * 100)
    north = np.where(km, n * 1000 + 1000, n * 100)
    size = np.where(km, 1000.0, 200.0)
    return pd.DataFrame({"x": west + size / 2, "y": north - size / 2}, index=ids.index)


def grid_index(x: pd.Series, y: pd.Series, cell: float = CELL):
    """Row and column of each cell centre on a regular grid (row 0 = north)."""
    # Distance from the westmost / northmost centre divided by the cell size, rounded.
    col = np.rint((x - x.min()) / cell).astype(int)
    row = np.rint((y.max() - y) / cell).astype(int)
    return row.to_numpy(), col.to_numpy()


def analysis_table(cells: pd.DataFrame, year: int, *, cells_2010: pd.DataFrame | None = None,
                   ndvi: str = "stable", valid_min: float = 0.5, urban_min: float | None = None,
                   urban_source: str = "mapbiomas", only_200_both: bool = True,
                   area: str = "urban", min_pop: float = 0.0, keep_zero: bool = False) -> pd.DataFrame:
    """Cells used in the NDVI x PD analysis of one census year.

    ndvi         key of NDVI_COLUMNS ("stable" = main)
    valid_min    minimum fraction of valid pixels (0.5 main, 0.75 test)
    urban_min    minimum urban fraction of the cell; None = the 50% rule of the Phase B table
    urban_source "mapbiomas" (class 24 of the year, main) or "ibge" (IBGE Urbanized Areas in
                 2022, class 24 in 2010: sensitivity test)
    area         "urban" (urban fraction >= urban_min, main), "rural" (urban fraction < urban_min:
                 outside the urban area) or "all" (whole RMSP, no urban filter); step 6
    keep_zero    keep cells with population 0 (PD = 0, log PD undefined): sensitivity of step 6
    """
    # Each step below removes cells; "log" keeps how many are left after each one (filter_log), so
    # the number of cells lost at every rule can be reported.
    w = cells[cells["window"] == WINDOWS[year]].copy()
    n0 = len(w)
    log = [("cells in the window", n0)]

    # Rule: 200 m cells in both censuses. In 2022 some places that had 1 km cells in 2010 have 200 m
    # cells; they are left out so that 2010 and 2022 cover the same kind of cells.
    if only_200_both:
        w = w[w["cell_size_m"] == 200]
        if year == 2022 and cells_2010 is not None:
            ids200 = set(cells_2010.loc[cells_2010["cell_size_m"] == 200, "ID_UNICO"])
            w = w[w["ID_UNICO"].isin(ids200)]
        log.append(("200 m in both censuses", len(w)))

    # Urban fraction of the cell: MapBiomas class 24 (main) or IBGE Urbanized Areas 2022 (test).
    if urban_source == "mapbiomas":
        frac_urb = w["frac_urban"]
    elif urban_source == "ibge":
        frac_urb = w["frac_urbanized_area_2022"] if year == 2022 else w["frac_urban"]
    else:
        raise ValueError(urban_source)
    w["frac_urban_mask"] = frac_urb
    umin = 0.5 if urban_min is None else urban_min
    if area == "urban":
        w = w[frac_urb >= umin]
        log.append((f"urban fraction >= {umin:.0%} ({urban_source})", len(w)))
    elif area == "rural":
        w = w[frac_urb < umin]
        log.append((f"urban fraction < {umin:.0%} ({urban_source})", len(w)))
    elif area != "all":
        raise ValueError(area)

    # Population rule. log PD is undefined for PD = 0, so zeros are dropped unless keep_zero.
    if keep_zero:
        w = w[w["pop"] >= 0]
        log.append(("population >= 0 (zeros kept)", len(w)))
    else:
        w = w[w["pop"] > min_pop]
        log.append(("population > 0", len(w)))

    # Valid-pixel rule: at least valid_min of all pixels AND of the pixels used by the NDVI variant
    # (e.g. the stable pixels in the main analysis).
    col, frac_col = NDVI_COLUMNS[ndvi]
    w = w[(w["frac_valid"] >= valid_min) & (w[frac_col] >= valid_min)]
    log.append((f"valid pixels >= {valid_min:.0%} ({frac_col})", len(w)))

    # Standard names used by every analysis step: NDVI, PD, log_PD, x, y.
    w["NDVI"] = w[col]
    w["PD"] = w["pd_inhab_ha"].where(w["pop"] > 0, 0.0)
    w = w[np.isfinite(w["NDVI"]) & w["NDVI"].between(-1, 1) & np.isfinite(w["PD"])]
    log.append(("finite NDVI in [-1, 1]", len(w)))

    with np.errstate(divide="ignore"):
        w["log_PD"] = np.log(w["PD"])
    w[["x", "y"]] = cell_xy(w["ID_UNICO"])
    w = w.reset_index(drop=True)
    # The table carries its own settings and filter log (pandas .attrs), for the run_info files.
    w.attrs.update(year=year, ndvi=col, valid_min=valid_min, urban_source=urban_source, area=area,
                   urban_min=0.5 if urban_min is None else urban_min, filter_log=log)
    return w


def aggregate_1km(cells: pd.DataFrame, year: int, *, ndvi: str = "stable", valid_min: float = 0.5,
                  urban_min: float = 0.5, urban_source: str = "mapbiomas", area: str = "urban",
                  native_1km: bool = False) -> pd.DataFrame:
    """MAUP test: 200 m cells of the window summed to 1 km cells.

    Population is summed (PD = pop / 100 ha, over the 200 m cells present); NDVI is the mean of
    the 200 m cells weighted by their number of valid pixels; the urban fraction is the mean
    over the 25 sub-cells (missing sub-cells count as 0). A 1 km cell enters if its urban
    fraction, valid fraction and population follow the same rules as the 200 m cells.
    area         "urban", "rural" or "all", as in :func:`analysis_table` (step 6)
    native_1km   also take the cells that are already 1 km in the census grid (rural area)
    """
    w = cells[(cells["window"] == WINDOWS[year]) & (cells["cell_size_m"] == 200)].copy()
    col, frac_col = NDVI_COLUMNS[ndvi]
    xy = cell_xy(w["ID_UNICO"])
    # Index of the 1 km cell that contains each 200 m cell (a 1 km cell holds 5 x 5 = 25 cells).
    w["kx"] = np.floor((xy["x"]) / 1000).astype(int)
    w["ky"] = np.floor((xy["y"]) / 1000).astype(int)
    w["frac_urb"] = w["frac_urbanized_area_2022"] if (year == 2022 and urban_source == "ibge") else w["frac_urban"]
    # NDVI of the 1 km cell = sum(NDVI x valid share) / sum(valid share) over its 200 m cells.
    w["valid_w"] = w[frac_col].fillna(0)
    w["ndvi_w"] = w[col].fillna(0) * w["valid_w"]
    g = w.groupby(["kx", "ky"]).agg(pop=("pop", "sum"), n=("pop", "size"), frac_urb=("frac_urb", "sum"),
                                     valid=("valid_w", "sum"), ndvi_w=("ndvi_w", "sum"))
    g = g.reset_index()
    g["frac_urban_mask"] = g["frac_urb"] / 25
    g["frac_valid"] = g["valid"] / 25
    g["NDVI"] = g["ndvi_w"] / g["valid"].where(g["valid"] > 0)
    g["PD"] = g["pop"] / 100.0
    # Optional: add the cells that are already 1 km in the census grid (rural areas), unless a 1 km cell
    # built from 200 m cells already occupies the same place.
    if native_1km:
        k = cells[(cells["window"] == WINDOWS[year]) & (cells["cell_size_m"] == 1000)].copy()
        kxy = cell_xy(k["ID_UNICO"])
        fu = k["frac_urbanized_area_2022"] if (year == 2022 and urban_source == "ibge") else k["frac_urban"]
        nat = pd.DataFrame({"kx": np.floor(kxy["x"] / 1000).astype(int), "ky": np.floor(kxy["y"] / 1000).astype(int),
                            "pop": k["pop"].to_numpy(), "n": 25, "frac_urban_mask": fu.to_numpy(),
                            "frac_valid": np.minimum(k["frac_valid"], k[frac_col]).to_numpy(),
                            "NDVI": k[col].to_numpy()})
        nat = nat[~nat.set_index(["kx", "ky"]).index.isin(g.set_index(["kx", "ky"]).index)]
        g = pd.concat([g, nat.assign(native=True)], ignore_index=True)
        g["native"] = g["native"].fillna(False).astype(bool)
        g["PD"] = g["pop"] / 100.0
    # Same urban / rural / all rule as in analysis_table, now on the 1 km cells.
    if area == "urban":
        keep = g["frac_urban_mask"] >= urban_min
    elif area == "rural":
        keep = g["frac_urban_mask"] < urban_min
    else:
        keep = pd.Series(True, index=g.index)
    g = g[keep & (g["pop"] > 0) & (g["frac_valid"] >= valid_min) & g["NDVI"].between(-1, 1)].copy()
    g["log_PD"] = np.log(g["PD"])
    g["x"] = g["kx"] * 1000 + 500.0
    g["y"] = g["ky"] * 1000 + 500.0
    g = g.reset_index(drop=True)
    g.attrs.update(year=year, cell=1000.0)
    return g
