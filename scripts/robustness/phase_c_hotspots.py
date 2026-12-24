"""Phase C, step C3: hot spots of NDVI loss and gain (Getis-Ord Gi*) and kernel density of the losses.

The unit is a regular 200 m lattice aligned with the IBGE Statistical Grid. Where the Grid has 1 km cells
(rural areas), the lattice keeps splitting them into 200 m squares, so every unit has the same support.
The value of a cell is the mean NDVI change of its valid 30 m pixels (no water in either map, as in C2).

Gi* (Getis & Ord 1992; Ord & Getis 1995): binary weights for the cells whose centre is within `radius`,
the cell itself included, standardized with the mean and variance of the scope. Two-sided normal
p-values, corrected with the false discovery rate of Benjamini & Hochberg (1995), as Caldas de Castro &
Singer (2006) propose for local statistics.

Gi* compares each neighbourhood with the mean of the scope. A neighbourhood far below a positive mean may
still have gained NDVI, so a loss hot spot also needs a negative mean change, and a gain one a positive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rasterio.warp import transform as warp_points
from scipy.ndimage import label
from scipy.signal import fftconvolve
from scipy.stats import norm

import phase_c_ndvi_change as N

CELL = 200                # m
RADIUS = 1000             # m, main neighbourhood of Gi*
RADII = (400, 600, 1000, 2000, 3000)       # m, main and test neighbourhoods
BANDWIDTH = 2000          # m, main radius of the kernel
ALPHA = 0.05
MIN_VALID = 0.5           # minimum fraction of valid pixels in a cell
ALBERS = ("+proj=aea +lat_1=-2 +lat_2=-22 +lat_0=-12 +lon_0=-54 +x_0=5000000 +y_0=10000000 "
          "+ellps=GRS80 +units=m +no_defs")          # projection of the IBGE Statistical Grid
LOSS, NOT_SIGNIFICANT, GAIN = -1, 0, 1


def lattice(px, cell=CELL):
    """Cell of every pixel (by its centre). Returns the shape and the flat cell index of each pixel."""
    row, col = np.nonzero(px["inside"])
    t = px["transform"]
    x, y = t.c + (col + 0.5) * t.a, t.f + (row + 0.5) * t.e
    x, y = (np.asarray(v) for v in warp_points(px["crs"], ALBERS, x, y))
    c, r = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
    west, south = c.min(), r.min()
    r = r.max() - r                                                      # row 0 = north
    shape = (r.max() + 1, c.max() - west + 1)
    return {"shape": shape, "cell": cell, "index": r * shape[1] + c - west, "west": west * cell,
            "north": (south + shape[0]) * cell}


def cell_mean(grid, values, where, min_valid=MIN_VALID):
    """Mean per cell of the pixels in `where` (valid and inside the scope); NaN where they are less than
    `min_valid` of the cell, or where less than half of the cell is inside the SPMR."""
    size = grid["shape"][0] * grid["shape"][1]
    n_all = np.bincount(grid["index"], minlength=size)
    n = np.bincount(grid["index"][where], minlength=size)
    total = np.bincount(grid["index"][where], values[where].astype("float64"), size)
    full = (grid["cell"] ** 2) / 900                                    # pixels of a whole cell
    ok = (n >= min_valid * n_all) & (n_all >= 0.5 * full)               # drops slivers on the SPMR border
    out = np.full(size, np.nan)
    out[ok] = total[ok] / n[ok]
    return out.reshape(grid["shape"])


def disk(radius, cell):
    k = int(radius // cell)
    y, x = np.mgrid[-k:k + 1, -k:k + 1]
    return np.hypot(x, y) * cell, (np.hypot(x, y) * cell <= radius + 1e-6)


def gi_star(z, radius=RADIUS, cell=CELL):
    """Gi* z-scores of a 2-D array with NaN outside the scope, and the mean value of each neighbourhood."""
    ok = ~np.isnan(z)
    w = disk(radius, cell)[1].astype("float64")
    n, mean, s = ok.sum(), z[ok].mean(), z[ok].std()
    count = np.rint(fftconvolve(ok.astype("float64"), w, "same"))
    total = fftconvolve(np.where(ok, z - mean, 0.0), w, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        g = total / (s * np.sqrt((n * count - count ** 2) / (n - 1)))
        local = total / count + mean
    return np.where(ok, g, np.nan), np.where(ok, local, np.nan)


def fdr(p, alpha=ALPHA):
    """Benjamini-Hochberg: largest p-value declared significant (0 if none)."""
    p = np.sort(p)
    passed = p <= alpha * np.arange(1, len(p) + 1) / len(p)
    return p[passed].max() if passed.any() else 0.0


def hotspots(z, radius=RADIUS, cell=CELL, alpha=ALPHA, correction="fdr", rescale=False):
    """Class of each cell (LOSS, NOT_SIGNIFICANT, GAIN; NaN outside), the z-scores and the z limit used.

    `rescale` divides the z-scores by their own robust spread (1.4826 x MAD, around the median): a severe test,
    which asks for clusters that stand out from the general spatial autocorrelation and not only from
    a random arrangement of the cells."""
    g, local = gi_star(z, radius, cell)
    ok = ~np.isnan(g)
    if rescale:
        centre = np.median(g[ok])
        g = (g - centre) / (1.4826 * np.median(np.abs(g[ok] - centre)))
    p = 2 * norm.sf(np.abs(g[ok]))
    cut = {"fdr": lambda: fdr(p, alpha), "bonferroni": lambda: alpha / len(p),
           "fdr_dependent": lambda: fdr(p, alpha / np.sum(1 / np.arange(1, len(p) + 1)))}[correction]()
    out = np.full(z.shape, np.nan)
    out[ok] = np.where((p <= cut) & (np.sign(g[ok]) == np.sign(local[ok])), np.sign(g[ok]), 0)
    return out, g, norm.isf(cut / 2) if cut else np.inf


def common_core(z, radii=RADII, cell=CELL):
    """Cells that are a hot spot of the same sign with every radius (same coding as `hotspots`)."""
    runs = np.stack([hotspots(z, r, cell)[0] for r in radii])
    same = (runs == runs[0]).all(axis=0)
    return np.where(np.isnan(z), np.nan, np.where(same, runs[0], 0))


def foci(classes, grid, px, where, delta, limit, kind=LOSS, top=10):
    """Largest contiguous hot spots (8 neighbours): area, NDVI loss or gain inside and main municipalities."""
    label_, n = label(classes == kind, np.ones((3, 3)))
    at = np.where(where, to_pixels(grid, label_), 0)
    km2 = np.bincount(at, minlength=n + 1)[1:] * N.PIXEL_KM2
    rows = []
    for rank, k in enumerate(np.argsort(-km2)[:top], 1):
        w = at == k + 1
        by_mun = pd.Series(np.bincount(px["mun"][w], minlength=len(px["mun_names"])) * N.PIXEL_KM2, px["mun_names"])
        by_mun = by_mun[by_mun >= 0.1 * km2[k]].sort_values(ascending=False)
        r, c = np.nonzero(label_ == k + 1)
        mid = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
        rows.append({"focus": rank, "area_km2": km2[k], **{a: b for a, b in N.summary(delta, w, limit).items() if a in ("loss", "gain", "mean_change")},
                     "municipalities": "; ".join(f"{m} ({v:.1f})" for m, v in by_mun.items()), "row": r[mid], "col": c[mid]})
    return pd.DataFrame(rows), n


def kernel_density(grid, lost, inside, radius=BANDWIDTH):
    """Quartic kernel: share (%) of the land around each cell that lost NDVI above the threshold.

    Lost area over valid area, both smoothed with the same kernel, so the SPMR border and the reservoirs
    do not lower the density."""
    size = grid["shape"][0] * grid["shape"][1]
    d, w = disk(radius, grid["cell"])
    w = np.where(w, (1 - (d / radius) ** 2) ** 2, 0.0)
    a, b = (fftconvolve(np.bincount(grid["index"][m], minlength=size).reshape(grid["shape"]).astype("float64"), w, "same")
            for m in (lost, inside))
    has = np.bincount(grid["index"], minlength=size).reshape(grid["shape"]) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(has & (b > 1e-6), 100 * np.clip(a, 0, None) / b, np.nan)


def to_pixels(grid, cells):
    return cells.ravel()[grid["index"]]
