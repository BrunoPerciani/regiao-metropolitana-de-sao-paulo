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

# FLOOR = minimum threshold of NDVI change, whatever sigma is; one Landsat pixel = 900 m2 =
# 0.0009 km2. FOREST and URBAN are the MapBiomas codes used for class-specific noise tests.
PERIODS = ((2010, 2022), (2000, 2022), (2000, 2010))     # the third one only supports the reading of the others
FLOOR = 0.03
PIXEL_KM2 = 900 / 1e6
PD_LIMITS = (20.7, 158.9)
PD_NAMES = ["no_population", "<20.7", "20.7-158.9", ">=158.9"]
WINDOWS = {2000: range(1998, 2003), 2010: range(2008, 2013), 2022: range(2020, 2025)}
FOREST, URBAN = 3, 24
SCOPES = ("SPMR", "urban_area_2022", "outside_urban_area")


def load(folder):
    """One flat array per variable, for the pixels whose centre is inside the SPMR."""
    # Read the window mean, the dry-season mean and the single-year NDVI of each window (integer x 10,000
    # in the files).
    bands = {"window": "ndvi_window", "dry": "ndvi_dry"}
    grids = {}
    for y in T.YEARS:
        with rasterio.open(folder / f"ndvi_W{y}_local.tif") as d:
            transform, shape, crs = d.transform, d.shape, d.crs
            for key, band in {**bands, "single_year": f"ndvi_{y}"}.items():
                a = d.read(d.descriptions.index(band) + 1)
                grids[key, y] = np.where(a == d.nodata, np.nan, a / 1e4).astype("float32")
    grid = {"out_shape": shape, "transform": transform}
    mun = gpd.read_file(folder / "municipalities_2022.gpkg").to_crs(crs)
    urban = gpd.read_file(folder / "urban_mask_2022.gpkg").to_crs(crs)
    mun_id = rasterize(zip(mun.geometry, range(1, len(mun) + 1)), dtype="uint8", **grid)
    inside = mun_id > 0
    px = {"ndvi": {k: v[inside] for k, v in grids.items()}, "mun": mun_id[inside] - 1, "mun_names": mun.NM_MUN.tolist(),
          "mun_codes": mun.CD_MUN.astype(str).tolist(),
          "urban_2022": rasterize(urban.geometry, dtype="uint8", **grid)[inside].astype(bool),
          "inside": inside, "transform": transform, "crs": crs}

    # MapBiomas classes at the NDVI pixels (nearest neighbour), kept only as what the analysis needs
    # Running minimum and maximum of the class code over the years: a pixel is "stable" (pseudo-invariant)
    # when the minimum equals the maximum over 1998-2024, and "changed in the window" when they differ
    # over the years of that window. The class of 2000, 2010 and 2022 is also kept.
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
    # PD class of the grid cell under each pixel: 0 = no population, 1 = < 20.7, 2 = 20.7-158.9,
    # 3 = >= 158.9 inhab/ha; 255 = no cell.
    px["pd_class"] = {}
    for y in (2010, 2022):
        cells = gpd.read_parquet(folder / f"cells_{y}.parquet").to_crs(crs)
        density = cells["pd_inhab_ha" if "pd_inhab_ha" in cells else "dp_hab_ha"]      # data-v2.1 or data-v2.0
        k = np.where(cells["pop"] > 0, 1 + np.digitize(density, PD_LIMITS), 0)
        px["pd_class"][y] = rasterize(zip(cells.geometry, k.tolist()), fill=255, dtype="uint8", **grid)[inside]
    return px


def change(px, period, series="window"):
    """NDVI change and the mask of valid pixels (NDVI in both windows, no water in either map)."""
    a, b = period
    # A pixel is valid only if both windows have an NDVI and it is not water in either year.
    delta = px["ndvi"][series, b] - px["ndvi"][series, a]
    water = T.NAMES.index("water")
    return delta, ~np.isnan(delta) & (px["class"][a] != water) & (px["class"][b] != water)


def noise(px, delta, valid):
    """Spread of the change over pseudo-invariant pixels: all together and per original class."""
    # Pseudo-invariant pixels had the same class for 27 years, so their NDVI change is mostly noise
    # (sensor, atmosphere, harmonization). Its spread sets how big a change must be to count as real.
    # The spread is computed for all of them and per original class (classes with >= 1,000 pixels).
    rows, ref = [], valid & px["stable"]
    groups = {"all": ref, **{int(c): ref & (px["code"][2010] == c) for c in np.unique(px["code"][2010][ref])}}
    for name, w in groups.items():
        x = delta[w].astype("float64")
        if len(x) >= 1000:
            rows.append({"mapbiomas_class": name, "pixels": len(x), "mean": x.mean(), "sigma": x.std(ddof=1),
                         "two_sigma": 2 * x.std(ddof=1), "p2_5": np.percentile(x, 2.5), "p97_5": np.percentile(x, 97.5)})
    return pd.DataFrame(rows)


def threshold(noise_table, group="all", floor=FLOOR):
    """Threshold = the larger of 2 sigma (of the chosen group) and the floor."""
    return max(float(noise_table.set_index("mapbiomas_class").two_sigma[group]), floor)


def scope_mask(px, scope):
    """True for the pixels of the scope: whole SPMR, inside or outside the IBGE 2022 urban area."""
    return {"SPMR": np.ones(len(px["mun"]), bool), "urban_area_2022": px["urban_2022"],
            "outside_urban_area": ~px["urban_2022"]}[scope]


def summary(delta, where, limit, centre=0.0):
    """Area valid, lost and gained (km2 and %) and mean change over the pixels in `where`."""
    x = delta[where].astype("float64")
    # Loss = change below -limit; gain = change above +limit (after subtracting `centre`, 0 by default).
    n, loss, gain = len(x), (x - centre < -limit).sum(), (x - centre > limit).sum()
    pct = 100 / n if n else np.nan
    return {"valid_area": n * PIXEL_KM2, "loss": loss * PIXEL_KM2, "gain": gain * PIXEL_KM2,
            "net": (int(gain) - int(loss)) * PIXEL_KM2, "loss_pct": loss * pct, "gain_pct": gain * pct,
            "mean_change": x.mean() if n else np.nan}


def sensitivity(px, period, noise_table):
    """Loss and gain per scope under other thresholds and other NDVI series."""
    delta, valid = change(px, period)
    main = threshold(noise_table)
    centre = float(noise_table.set_index("mapbiomas_class")["mean"]["all"])
    in_window = px["changed_in_window"][period[0]] | px["changed_in_window"][period[1]]
    other = {}
    for s in ("dry", "single_year"):
        d, v = change(px, period, s)
        other[s] = (d, v, threshold(noise(px, d, v)), 0.0)
    # Each case: (change, valid mask, threshold, centre). The main result must keep its sign under all of
    # them to be called firm.
    cases = {"main: larger of 2 sigma and 0.03": (delta, valid, main, 0.0),
             "2 sigma only": (delta, valid, threshold(noise_table, floor=0), 0.0),
             "0.03 only": (delta, valid, FLOOR, 0.0),
             "2 sigma of stable forest": (delta, valid, threshold(noise_table, FOREST), 0.0),
             "2 sigma of stable urban area": (delta, valid, threshold(noise_table, URBAN), 0.0),
             "minus the mean of stable pixels": (delta, valid, main, centre),
             "without pixels that changed class in the window": (delta, valid & ~in_window, main, 0.0),
             "dry-season NDVI": other["dry"], "single-year NDVI": other["single_year"]}
    return pd.DataFrame([{"test": name, "scope": s, "threshold": lim, **summary(d, v & scope_mask(px, s), lim, c)}
                         for name, (d, v, lim, c) in cases.items() for s in SCOPES])
