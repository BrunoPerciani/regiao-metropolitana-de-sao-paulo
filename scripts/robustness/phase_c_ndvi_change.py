"""Phase C, step C2: NDVI change between windows, counted only above the noise.

Change = window NDVI (last) - window NDVI (first), harmonized Phase B rasters, 30 m, EPSG:31983.
Loss and gain are pixels whose change passes the threshold. Threshold = the larger of 2 sigma and 0.03,
where sigma is the standard deviation of the change over pseudo-invariant pixels (same MapBiomas class
in every year from 1998 to 2024). Water in either reference year is left out, as in Phase B.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject

import phase_c_transitions as T

PERIODS = ((2010, 2022), (2000, 2022), (2000, 2010))     # the third one only supports the reading of the others
FLOOR = 0.03
PIXEL_KM2 = 900 / 1e6
PD_LIMITS = (20.7, 158.9)
PD_NAMES = ["sem_populacao", "<20,7", "20,7-158,9", ">=158,9"]
WINDOWS = {2000: range(1998, 2003), 2010: range(2008, 2013), 2022: range(2020, 2025)}
FOREST, URBAN = 3, 24
SCOPES = ("RMSP", "area_urbana_2022", "fora_da_area_urbana")


def load(folder):
    """One flat array per variable, for the pixels whose centre is inside the SPMR."""
    bands = {"janela": "ndvi_window", "seca": "ndvi_dry"}
    grids = {}
    for y in T.YEARS:
        with rasterio.open(folder / f"ndvi_W{y}_local.tif") as d:
            transform, shape, crs = d.transform, d.shape, d.crs
            for key, band in {**bands, "ano_unico": f"ndvi_{y}"}.items():
                a = d.read(d.descriptions.index(band) + 1)
                grids[key, y] = np.where(a == d.nodata, np.nan, a / 1e4).astype("float32")
    grid = {"out_shape": shape, "transform": transform}
    mun = gpd.read_file(folder / "municipalities_2022.gpkg").to_crs(crs)
    urban = gpd.read_file(folder / "urban_mask_2022.gpkg").to_crs(crs)
    mun_id = rasterize(zip(mun.geometry, range(1, len(mun) + 1)), dtype="uint8", **grid)
    inside = mun_id > 0
    px = {"ndvi": {k: v[inside] for k, v in grids.items()}, "mun": mun_id[inside] - 1, "mun_names": mun.NM_MUN.tolist(),
          "urban_2022": rasterize(urban.geometry, dtype="uint8", **grid)[inside].astype(bool),
          "inside": inside, "transform": transform, "crs": crs}

    # MapBiomas classes at the NDVI pixels (nearest neighbour), kept only as what the analysis needs
    lo, hi, code = np.full(shape, 255, "uint8"), np.zeros(shape, "uint8"), {}
    window = {y: [lo.copy(), hi.copy()] for y in T.YEARS}
    with rasterio.open(folder / "mapbiomas_c11_1998_2024.tif") as d:
        for i, name in enumerate(d.descriptions, 1):
            year, c = int(name[-4:]), np.zeros(shape, "uint8")
            reproject(rasterio.band(d, i), c, dst_transform=transform, dst_crs=crs, resampling=Resampling.nearest)
            np.minimum(lo, c, out=lo), np.maximum(hi, c, out=hi)
            for y, (a, b) in window.items():
                if year in WINDOWS[y]:
                    np.minimum(a, c, out=a), np.maximum(b, c, out=b)
            if year in T.YEARS:
                code[year] = c[inside]
    lookup = np.full(256, 255, "uint8")
    for i, codes in enumerate(T.CLASSES.values()):
        lookup[codes] = i
    px["code"], px["class"] = code, {y: lookup[c] for y, c in code.items()}
    px["stable"] = (lo == hi)[inside]
    px["changed_in_window"] = {y: (a != b)[inside] for y, (a, b) in window.items()}

    # PD class of the Statistical Grid cell under each pixel
    px["pd_class"] = {}
    for y in (2010, 2022):
        cells = gpd.read_parquet(folder / f"cells_{y}.parquet").to_crs(crs)
        k = np.where(cells["pop"] > 0, 1 + np.digitize(cells.dp_hab_ha, PD_LIMITS), 0)
        px["pd_class"][y] = rasterize(zip(cells.geometry, k.tolist()), fill=255, dtype="uint8", **grid)[inside]
    return px


def change(px, period, series="janela"):
    """NDVI change and the mask of valid pixels (NDVI in both windows, no water in either map)."""
    a, b = period
    delta = px["ndvi"][series, b] - px["ndvi"][series, a]
    water = T.NAMES.index("agua")
    return delta, ~np.isnan(delta) & (px["class"][a] != water) & (px["class"][b] != water)


def noise(px, delta, valid):
    """Spread of the change over pseudo-invariant pixels: all together and per original class."""
    rows, ref = [], valid & px["stable"]
    groups = {"todas": ref, **{int(c): ref & (px["code"][2010] == c) for c in np.unique(px["code"][2010][ref])}}
    for name, w in groups.items():
        x = delta[w].astype("float64")
        if len(x) >= 1000:
            rows.append({"classe_mapbiomas": name, "pixels": len(x), "media": x.mean(), "sigma": x.std(ddof=1),
                         "dois_sigma": 2 * x.std(ddof=1), "p2_5": np.percentile(x, 2.5), "p97_5": np.percentile(x, 97.5)})
    return pd.DataFrame(rows)


def threshold(noise_table, group="todas", floor=FLOOR):
    return max(float(noise_table.set_index("classe_mapbiomas").dois_sigma[group]), floor)


def scope_mask(px, scope):
    return {"RMSP": np.ones(len(px["mun"]), bool), "area_urbana_2022": px["urban_2022"],
            "fora_da_area_urbana": ~px["urban_2022"]}[scope]


def summary(delta, where, limit, centre=0.0):
    """Area valid, lost and gained (km2 and %) and mean change over the pixels in `where`."""
    x = delta[where].astype("float64")
    n, loss, gain = len(x), (x - centre < -limit).sum(), (x - centre > limit).sum()
    pct = 100 / n if n else np.nan
    return {"area_valida": n * PIXEL_KM2, "perda": loss * PIXEL_KM2, "ganho": gain * PIXEL_KM2,
            "saldo": (int(gain) - int(loss)) * PIXEL_KM2, "perda_pct": loss * pct, "ganho_pct": gain * pct,
            "delta_medio": x.mean() if n else np.nan}


def sensitivity(px, period, noise_table):
    """Loss and gain per scope under other thresholds and other NDVI series."""
    delta, valid = change(px, period)
    main = threshold(noise_table)
    centre = float(noise_table.set_index("classe_mapbiomas").media["todas"])
    in_window = px["changed_in_window"][period[0]] | px["changed_in_window"][period[1]]
    other = {}
    for s in ("seca", "ano_unico"):
        d, v = change(px, period, s)
        other[s] = (d, v, threshold(noise(px, d, v)), 0.0)
    cases = {"principal: maior entre 2 sigma e 0,03": (delta, valid, main, 0.0),
             "só 2 sigma": (delta, valid, threshold(noise_table, floor=0), 0.0),
             "só 0,03": (delta, valid, FLOOR, 0.0),
             "2 sigma da floresta estável": (delta, valid, threshold(noise_table, FOREST), 0.0),
             "2 sigma da cidade estável": (delta, valid, threshold(noise_table, URBAN), 0.0),
             "descontando a média dos pixels estáveis": (delta, valid, main, centre),
             "sem pixels que mudaram de classe na janela": (delta, valid & ~in_window, main, 0.0),
             "NDVI da estação seca": other["seca"], "NDVI de um só ano": other["ano_unico"]}
    return pd.DataFrame([{"teste": name, "recorte": s, "limiar": lim, **summary(d, v & scope_mask(px, s), lim, c)}
                         for name, (d, v, lim, c) in cases.items() for s in SCOPES])
