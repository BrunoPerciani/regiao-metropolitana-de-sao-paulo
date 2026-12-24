"""
Table per IBGE grid cell and land-cover transition matrices, from the Earth Engine exports.

Usage:
    python scripts/gee/build_cell_table.py --gee gee_exports --ibge ibge_rmsp --out phase_b

Inputs : --gee    ndvi_W2000_local.tif, ndvi_W2010_local.tif, ndvi_W2022_local.tif and
                  mapbiomas_c11_1998_2024.tif (landsat_mapbiomas_export.js)
         --ibge   output folder of prepare_ibge.py
Outputs (in --out):
    cells_long.csv, cells_long.parquet   one row per cell and window
    transitions.csv                      scope, period, from, to, km2, % of scope, % of origin
    checks.json                          area and pixel checks

How the cell values are computed
- Every pixel is weighted by the exact fraction of it that lies inside the cell (exactextract),
  on the native Landsat grid: the NDVI is never resampled.
- Water (group "agua" in the map year of the window) is left out of every NDVI value and counts as
  not valid; frac_agua keeps its share. ndvi_media_com_agua is the mean with water, to compare.
- frac_validos = valid area / cell area. Cells below 50% get excluir_menos_50pct = True and
  stay in the table, so the 75% test needs no new run.
- A pixel is flagged as changed when its MapBiomas class differs between any two years of the
  window (original classes). ndvi_media_estavel leaves those pixels out.
- The Statistical Grid and DEGURBA do not exist for 2000: W2000 uses the 2010 cells, with no
  PD and no DEGURBA class.
- dentro_area_urbanizada: at least 50% of the cell is urban in the year of the window
  (MapBiomas class 24 in 2000 and 2010, IBGE Urbanized Areas in 2022).
"""
import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from exactextract import exact_extract
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.warp import Resampling, reproject

UTM = "EPSG:31983"
WINDOWS = {"W2000": (1998, 2002, 2000, 2010), "W2010": (2008, 2012, 2010, 2010),
           "W2022": (2020, 2024, 2022, 2022)}       # first, last, map year, grid year
# MapBiomas Collection 11 legend, grouped into the six classes of the methodology
CLASSES = {
    "natural": [1, 3, 4, 5, 6, 7, 49, 10, 11, 12, 29, 32, 50, 77, 84],
    "silvicultura": [9],
    "agropecuaria": [14, 15, 18, 19, 20, 21, 35, 36, 39, 40, 41, 46, 47, 48, 62],
    "urbana": [24],
    "agua": [26, 31, 33],
    "outras_nao_vegetadas": [22, 23, 25, 30, 75, 91],
}
NAMES = list(CLASSES)
LOOKUP = np.zeros(256, "uint8")                     # 0 = not observed
for i, codes in enumerate(CLASSES.values(), 1):
    LOOKUP[codes] = i


def pixel_weights(cells, profile):
    """Every pixel touched by each cell and the fraction of the pixel inside it (one-off step)."""
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", count=1, dtype="uint8", **profile) as d:
            d.write(np.ones((1, profile["height"], profile["width"]), "uint8"))
        with mem.open() as d:
            r = exact_extract(d, cells[["geometry"]], ["cell_id", "coverage"], output="pandas")
    size = r.cell_id.map(len).to_numpy()
    return (np.repeat(np.arange(len(r)), size), np.concatenate(r.cell_id.to_numpy()).astype(np.int64),
            np.concatenate(r.coverage.to_numpy()))


def cell_means(layers, weights, cells):
    """Area-weighted mean of each layer per cell, ignoring missing pixels."""
    cell, pixel, w = weights
    out = {}
    for name, layer in layers.items():
        v = np.asarray(layer, "float32").ravel()[pixel]
        ok = ~np.isnan(v)
        total = np.bincount(cell[ok], w[ok] * v[ok], len(cells))
        area = np.bincount(cell[ok], w[ok], len(cells))
        out[name] = np.divide(total, area, out=np.full(len(cells), np.nan), where=area > 0)
    return pd.DataFrame(out, index=pd.Index(cells.ID_UNICO, name="ID_UNICO"))


def pixel_area_km2(transform, crs, shape):
    """Area of the pixels of each row; geographic grids use the GRS80 ellipsoid."""
    if not crs.is_geographic:
        return np.full(shape[0], abs(transform.a * transform.e) / 1e6)
    a, e2 = 6378.137, 0.00669438002290
    e = np.sqrt(e2)
    lat = np.radians(transform.f + transform.e * np.arange(shape[0] + 1))
    s = np.sin(lat)
    q = a ** 2 * (1 - e2) / 2 * (s / (1 - e2 * s ** 2) + np.arctanh(e * s) / e)
    return np.abs(np.diff(q)) * np.radians(abs(transform.a))


def transitions(path, ibge):
    with rasterio.open(path) as d:
        years = {y: LOOKUP[d.read(d.descriptions.index(f"class_{y}") + 1)] for y in (2000, 2010, 2022)}
        area = np.repeat(pixel_area_km2(d.transform, d.crs, d.shape)[:, None], d.width, 1)
        mun = gpd.read_file(ibge / "municipalities_2022.gpkg").to_crs(d.crs)
        urban = gpd.read_file(ibge / "urban_mask_2022.gpkg").to_crs(d.crs)
        opt = {"out_shape": d.shape, "transform": d.transform}
        mun_id = rasterize(zip(mun.geometry, range(1, 40)), dtype="uint8", **opt)
        in_urban = rasterize(urban.geometry, dtype="uint8", **opt).astype(bool)
    rows = []
    for first, last in ((2000, 2010), (2010, 2022)):
        key = mun_id.astype(int) * 98 + in_urban * 49 + years[first] * 7 + years[last]
        km2 = np.bincount(key.ravel(), weights=area.ravel(), minlength=40 * 98).reshape(40, 2, 7, 7)
        scopes = {"RMSP": km2[1:].sum((0, 1)), "area_urbana_2022": km2[1:, 1].sum(0),
                  **{n: km2[i].sum(0) for i, n in enumerate(mun.NM_MUN, 1)}}
        for scope, m in scopes.items():
            for i, j in np.argwhere(m > 0):
                rows.append({"recorte": scope, "periodo": f"{first}-{last}",
                             "de": (["nao_observado"] + NAMES)[i], "para": (["nao_observado"] + NAMES)[j],
                             "km2": m[i, j], "pct_recorte": 100 * m[i, j] / m.sum(),
                             "pct_origem": 100 * m[i, j] / m[i].sum()})
    return pd.DataFrame(rows).round(4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gee", type=Path, required=True)
    ap.add_argument("--ibge", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("phase_b"))
    ap.add_argument("--mapbiomas", default="mapbiomas_c11_1998_2024.tif")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    checks, tables, weights = {}, [], {}
    lulc = rasterio.open(args.gee / args.mapbiomas)
    for window, (first, last, map_year, grid_year) in WINDOWS.items():
        cells = gpd.read_parquet(args.ibge / f"cells_{grid_year}.parquet").to_crs(UTM)
        with rasterio.open(args.gee / f"ndvi_{window}_local.tif") as d:
            profile, bands = d.profile, d.descriptions
            # The exports of 23 Dec 2026 hold 0 outside the clipped area, in every band.
            outside = (d.read(bands.index("ndvi_window") + 1) == 0) & (d.read(bands.index("years_window") + 1) == 0)
            def band(name):
                a = d.read(bands.index(name) + 1).astype("float32")
                return np.where((a == d.nodata) | outside, np.nan, a / 1e4)
            ndvi, dry = band("ndvi_window"), band("ndvi_dry")
            median, single = band("ndvi_median_all"), band(f"ndvi_{map_year}")
        profile = {k: profile[k] for k in ("height", "width", "crs", "transform")}

        # MapBiomas classes at the NDVI pixels (nearest neighbour; categorical data)
        classes = np.zeros((last - first + 1, *ndvi.shape), "uint8")
        for i, y in enumerate(range(first, last + 1)):
            reproject(rasterio.band(lulc, lulc.descriptions.index(f"class_{y}") + 1), classes[i],
                      dst_transform=profile["transform"], dst_crs=UTM, resampling=Resampling.nearest)
        changed = classes.min(0) != classes.max(0)
        group = LOOKUP[classes[map_year - first]]

        with_water = ndvi
        water = group == NAMES.index("agua") + 1
        ndvi, dry, median, single = (np.where(water, np.nan, a) for a in (ndvi, dry, median, single))

        layers = {"ndvi_media": ndvi, "ndvi_media_com_agua": with_water, "frac_validos": ~np.isnan(ndvi),
                  "ndvi_media_estavel": np.where(changed, np.nan, ndvi),
                  "frac_validos_estavel": ~np.isnan(ndvi) & ~changed,
                  "ndvi_seca": dry, "frac_validos_seca": ~np.isnan(dry),
                  "ndvi_mediana_janela": median, "ndvi_ano_unico": single,
                  "frac_mudanca": changed,
                  **{f"frac_{n}": group == i for i, n in enumerate(NAMES, 1)}}
        key = (grid_year, profile["height"], profile["width"], profile["transform"])
        if key not in weights:
            weights[key] = pixel_weights(cells, profile)
        t = cell_means(layers, weights[key], cells)
        t.insert(1, "n_pixels_validos", t.frac_validos * cells.set_index("ID_UNICO").tamanho_celula ** 2 / 900)
        t["flag_mudanca"] = t.frac_mudanca > 0
        t["excluir_menos_50pct"] = t.frac_validos < 0.5

        info = cells.drop(columns="geometry").set_index("ID_UNICO")
        if window == "W2000":
            info[["pop", "dp_hab_ha", "classe_degurba"]] = np.nan
        t = info.join(t)
        urban = t.frac_area_urbanizada_2022 if window == "W2022" else t.frac_urbana
        t["dentro_area_urbanizada"] = urban >= 0.5
        t.insert(0, "janela", window)
        tables.append(t.reset_index())

        checks[window] = {
            "cells": len(t), "cells_below_50pct": int(t.excluir_menos_50pct.sum()),
            "class_fractions_sum_min": round(float(t[[f"frac_{n}" for n in NAMES]].sum(axis=1).min()), 4),
            "cells_below_50pct_because_of_water": int((t.excluir_menos_50pct & (t.frac_validos + t.frac_agua >= 0.5)).sum()),
            "changed_pixels_pct": round(float(100 * changed[group > 0].mean()), 2)}
    lulc.close()

    table = pd.concat(tables, ignore_index=True)
    num = table.select_dtypes("float").columns
    table[num] = table[num].round(5)
    table.to_parquet(args.out / "cells_long.parquet", index=False)
    table.to_csv(args.out / "cells_long.csv", index=False)

    m = transitions(args.gee / args.mapbiomas, args.ibge)
    m.to_csv(args.out / "transitions.csv", index=False)
    checks["transitions_km2"] = m[m.recorte.isin(["RMSP", "area_urbana_2022"])].groupby(
        ["recorte", "periodo"]).km2.sum().round(2).unstack().to_dict("index")
    checks["expected_km2"] = {k: v for k, v in json.loads(
        (args.ibge / "totals.json").read_text()).items() if k.endswith("km2")}
    (args.out / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False))
    print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
