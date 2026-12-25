"""Phase C, step C1: land-cover transition matrices and their measures (MapBiomas Collection 11).

Cross-tabulation is pixel by pixel on the native MapBiomas grid; every pixel carries its area on
the GRS80 ellipsoid (equal-area), so nothing is resampled.

Matrices are 6 x 6 arrays in km2: rows = class in the first year, columns = class in the last year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize

# Map years compared and the two periods of the transition matrices.
YEARS = (2000, 2010, 2022)
PERIODS = ((2000, 2010), (2010, 2022))
# Same grouping of the Collection 11 legend as scripts/gee/build_cell_table.py
CLASSES = {
    "natural": [1, 3, 4, 5, 6, 7, 49, 10, 11, 12, 29, 32, 50, 77, 84],
    "forest_plantation": [9],
    "farming": [14, 15, 18, 19, 20, 21, 35, 36, 39, 40, 41, 46, 47, 48, 62],
    "urban": [24],
    "water": [26, 31, 33],
    "other_non_vegetated": [22, 23, 25, 30, 75, 91],
}
# Class names in a fixed order; a class is coded by its position (0-5) in the arrays below.
NAMES = list(CLASSES)
K = len(NAMES)


def pixel_area_km2(transform, height):
    """Area of one pixel in each row of a geographic grid (GRS80 ellipsoid)."""
    # GRS80 semi-major axis (km) and squared eccentricity. q is the authalic-latitude function: the area
    # between two latitudes is proportional to the difference of q, which gives an exact equal-area
    # pixel size for each row of the latitude/longitude grid.
    a, e2 = 6378.137, 0.00669438002290
    e = np.sqrt(e2)
    s = np.sin(np.radians(transform.f + transform.e * np.arange(height + 1)))
    q = a ** 2 * (1 - e2) / 2 * (s / (1 - e2 * s ** 2) + np.arctanh(e * s) / e)
    return np.abs(np.diff(q)) * np.radians(abs(transform.a))


def load(folder):
    """Classes (0-5) of the three years, municipality, urban mask and area of every SPMR pixel.

    A pixel belongs to the SPMR when its centre is inside a municipality."""
    # Original code -> class position (0-5); 255 marks a code with no group, which stops the run below
    # so that no pixel is silently dropped.
    lookup = np.full(256, 255, "uint8")
    for i, codes in enumerate(CLASSES.values()):
        lookup[codes] = i
    with rasterio.open(folder / "mapbiomas_c11_1998_2024.tif") as d:
        raw = {y: d.read(d.descriptions.index(f"class_{y}") + 1) for y in YEARS}
        grid = {"out_shape": d.shape, "transform": d.transform}
        mun = gpd.read_file(folder / "municipalities_2022.gpkg").to_crs(d.crs)
        urban = gpd.read_file(folder / "urban_mask_2022.gpkg").to_crs(d.crs)
        crs = d.crs
    mun_id = rasterize(zip(mun.geometry, range(1, len(mun) + 1)), dtype="uint8", **grid)
    in_urban = rasterize(urban.geometry, dtype="uint8", **grid).astype(bool)
    # From here on every variable is a flat array with one value per SPMR pixel (same order in all of
    # them), which keeps the memory small and the counting simple.
    inside = mun_id > 0
    row = np.nonzero(inside)[0]
    pixels = {y: lookup[raw[y][inside]] for y in YEARS}
    unknown = {y: np.unique(raw[y][inside][pixels[y] == 255]) for y in YEARS}
    if any(len(u) for u in unknown.values()):
        raise ValueError(f"MapBiomas codes without a group: {unknown}")
    return {"class": pixels, "code": {y: raw[y][inside] for y in YEARS}, "mun": mun_id[inside] - 1, "mun_names": mun.NM_MUN.tolist(),
            "urban_2022": in_urban[inside], "km2": pixel_area_km2(grid["transform"], grid["out_shape"][0])[row],
            "inside": inside, "transform": grid["transform"], "crs": crs}


def matrix(px, first, last, where=slice(None)):
    """Transition matrix in km2: each pixel gets the key (class in first year x 6 + class in last year) and
    bincount adds the pixel areas per key; reshaped to 6 x 6 (rows = from, columns = to).
    """
    key = px["class"][first][where].astype(int) * K + px["class"][last][where]
    return np.bincount(key, px["km2"][where], K * K).reshape(K, K)


def matrices(px, periods=PERIODS):
    """{(scope, (first, last)): matrix} for the SPMR, the fixed 2022 urban area and each municipality."""
    out = {}
    for p in periods:
        out["SPMR", p] = matrix(px, *p)
        out["urban_area_2022", p] = matrix(px, *p, where=px["urban_2022"])
        for i, name in enumerate(px["mun_names"]):
            out[name, p] = matrix(px, *p, where=px["mun"] == i)
    return out


def long_table(mats):
    """Every non-zero transition: km2, % of the scope and % of the class of origin."""
    rows = []
    for (scope, (a, b)), m in mats.items():
        for i, j in np.argwhere(m > 0):
            rows.append({"scope": scope, "period": f"{a}-{b}", "from": NAMES[i], "to": NAMES[j], "km2": m[i, j],
                         "pct_scope": 100 * m[i, j] / m.sum(), "pct_from": 100 * m[i, j] / m[i].sum()})
    return pd.DataFrame(rows)


def components(m):
    """Gain, loss, persistence, net change and swap per class (Pontius, Shusas & McEachern 2004), km2."""
    # Diagonal = area that stayed in the class; row sums = area at the start, column sums = area at the
    # end. Swap = area that a class gained in one place and lost in another (2 x the smaller of the two),
    # which a net change of zero would hide.
    keep, start, end = np.diag(m), m.sum(1), m.sum(0)
    gain, loss = end - keep, start - keep
    return pd.DataFrame({"area_start": start, "area_end": end, "persistence": keep, "gain": gain, "loss": loss,
                         "net": gain - loss, "swap": 2 * np.minimum(gain, loss), "total_change": gain + loss},
                        index=pd.Index(NAMES, name="class"))


def intensity(m, years):
    """Intensity analysis (Aldwaik & Pontius 2012); every value is an annual rate in %.

    category:   gain / final area and loss / initial area of each class, against the uniform rate S.
    transition: for each class gained n, the rate at which it takes area from each class i, against
                the uniform rate W_n (gain of n spread over all the area that was not n)."""
    # Rates are % of area per year. S = uniform rate of change of the whole map; a class whose gain or
    # loss intensity is above S is "active", below S is "dormant". For transitions, W_n is the rate that
    # would apply if class n took its gain evenly from every other class; R above W means that n
    # targets class i.
    keep, start, end = np.diag(m), m.sum(1), m.sum(0)
    gain, loss, total = end - keep, start - keep, m.sum()
    rate = 100 / years
    s = rate * (total - keep.sum()) / total
    category = pd.DataFrame({"class": NAMES, "gain_intensity": rate * gain / end,
                             "loss_intensity": rate * loss / start, "uniform_S": s})
    rows = []
    for n in range(K):
        w = rate * gain[n] / (total - start[n])
        for i in range(K):
            if i != n:
                r = rate * m[i, n] / start[i]
                rows.append({"to": NAMES[n], "from": NAMES[i], "km2": m[i, n], "intensity_R": r,
                             "uniform_W": w, "ratio_R_W": r / w})
    return s, category, pd.DataFrame(rows)


def original_codes(px, origin, target, first, last):
    """MapBiomas codes behind one grouped transition, km2 (code in the first and in the last year)."""
    w = (px["class"][first] == NAMES.index(origin)) & (px["class"][last] == NAMES.index(target))
    t = pd.DataFrame({"code_start": px["code"][first][w], "code_end": px["code"][last][w], "km2": px["km2"][w]})
    t = t.groupby(["code_start", "code_end"], as_index=False).km2.sum()
    return t.assign(pct=100 * t.km2 / t.km2.sum()).sort_values("km2", ascending=False, ignore_index=True)


def trajectories(px):
    """Area of every 2000-2010-2022 sequence of classes in the SPMR."""
    c = px["class"]
    # Same counting trick with three years: 6 x 6 x 6 possible sequences. Types: stable (same class all
    # the time), back and forth (changed and returned), changed once in either period, changed twice.
    key = (c[2000].astype(int) * K + c[2010]) * K + c[2022]
    cube = np.bincount(key, px["km2"], K ** 3).reshape(K, K, K)
    rows = []
    for i, j, k in np.argwhere(cube > 0):
        kind = ("stable" if i == j == k else "back_and_forth" if i == k else
                "changed_2000_2010" if j == k else "changed_2010_2022" if i == j else "changed_twice")
        rows.append({"class_2000": NAMES[i], "class_2010": NAMES[j], "class_2022": NAMES[k],
                     "km2": cube[i, j, k], "type": kind})
    return pd.DataFrame(rows).sort_values("km2", ascending=False, ignore_index=True)
