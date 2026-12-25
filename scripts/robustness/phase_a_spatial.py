"""
Phase A, spatial autocorrelation (A3).

* Correlograms on the regular 200 m grid, with exact pair counts for every lag computed by FFT
  cross-correlation (no subsampling).
* Range of autocorrelation: first distance class in which the correlogram of the residuals
  falls below 0.05; used to set the size of the spatial blocks.
* Effective sample size (Dutilleul N_eff of NDVI x log PD), used in the BIC of A2.
* Modified t-test for the correlation of two variables (Clifford, Richardson and Hemon 1989;
  Dutilleul 1993), as formulated in SpatialPack::modified.ttest [to be checked]:
      var(r) = sum_k n_k I_x(k) I_y(k) / n^2   (lag 0 included: n pairs with I = 1)
      N_eff = 1 + 1 / var(r), capped at n;  F = (N_eff - 2) r^2 / (1 - r^2), df = (1, N_eff - 2)
  Spearman's rho is tested the same way on ranks.
* Moran's I (esda) with k nearest neighbours (k = 8, main) and a 500 m distance band.
* Spatial error and spatial lag models by GMM (spreg), slope of NDVI on log(PD).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CELL = 200.0


def _xcorr(a, b):
    """sum_p a[p] b[p + lag] for every 2-D lag; output centred on lag 0."""
    # Zero-padding to (2n - 1) avoids wrap-around, so every lag is counted exactly once. The product of
    # the FFTs computes the sums for all lags at once, much faster than looping over pairs of cells.
    s0 = (a.shape[0] * 2 - 1, a.shape[1] * 2 - 1)
    c = np.fft.irfft2(np.conj(np.fft.rfft2(a, s0)) * np.fft.rfft2(b, s0), s0)
    return np.fft.fftshift(c)


def _lag_dist(shape, cell):
    """Distance (m) of every 2-D lag (row shift, column shift) of the grid."""
    r = np.arange(-(shape[0] - 1), shape[0]) * cell
    c = np.arange(-(shape[1] - 1), shape[1]) * cell
    return np.hypot(*np.meshgrid(r, c, indexing="ij"))


class Grid:
    """Cells of one analysis table placed on a regular grid (row 0 = north)."""

    def __init__(self, x, y, cell=CELL):
        x, y = np.asarray(x), np.asarray(y)
        self.cell = cell
        self.col = np.rint((x - x.min()) / cell).astype(int)
        self.row = np.rint((y.max() - y) / cell).astype(int)
        self.shape = (self.row.max() + 1, self.col.max() + 1)
        self.mask = np.zeros(self.shape)
        self.mask[self.row, self.col] = 1.0
        self.dist = _lag_dist(self.shape, cell)
        # Number of pairs of cells at each lag: cross-correlating the presence mask with itself.
        self.pairs = np.rint(_xcorr(self.mask, self.mask))

    def field(self, v):
        """Values centred on their mean, placed on the grid (0 where there is no cell)."""
        f = np.zeros(self.shape)
        v = np.asarray(v, dtype=float)
        f[self.row, self.col] = v - v.mean()
        return f

    def classes(self, width=None, n_classes=None, max_dist=None):
        """Distance classes: fixed width (m) or a number of equal classes up to max_dist; returns the edges
        and the mask of the lags that hold at least one pair.
        """
        valid = (self.pairs > 0) & (self.dist > 0)
        dmax = self.dist[valid].max() if max_dist is None else max_dist
        if width is not None:
            edges = np.arange(0, dmax + width, width)
        else:
            edges = np.linspace(0, dmax, n_classes + 1)
        return edges, valid & (self.dist <= edges[-1])

    def correlogram(self, values, edges, valid, other=None):
        """Moran-type correlation per distance class (cross-correlogram with `other`)."""
        fx = self.field(values)
        fy = fx if other is None else self.field(other)
        n = int(self.mask.sum())
        sx = np.sqrt((fx[self.mask > 0] ** 2).mean())
        sy = np.sqrt((fy[self.mask > 0] ** 2).mean())
        # For each distance class: sum of the products of centred values over all pairs in the class, divided
        # by the number of pairs and the two standard deviations (a correlation, like Moran's I).
        prod = _xcorr(fx, fy)
        cls = np.digitize(self.dist, edges[1:-1])
        rows = []
        for k in range(len(edges) - 1):
            m = valid & (cls == k)
            nk = self.pairs[m].sum()
            rows.append({"d_from": edges[k], "d_to": edges[k + 1], "pairs": nk,
                         "I": prod[m].sum() / (nk * sx * sy) if nk else np.nan})
        out = pd.DataFrame(rows)
        out.attrs["n"] = n
        return out


def autocorrelation_range(grid: Grid, resid, threshold=0.05, width=CELL, max_dist=30_000):
    """First distance (upper edge of the class) where the residual correlogram is < threshold."""
    edges, valid = grid.classes(width=width, max_dist=max_dist)
    cg = grid.correlogram(resid, edges, valid)
    below = cg.index[cg["I"] < threshold]
    rng = float(cg.loc[below[0], "d_to"]) if len(below) else np.nan
    return rng, cg


def effective_n(grid: Grid, vx, vy, n_classes=None):
    """Effective sample size of the association of vx and vy (Dutilleul N_eff, see modified_ttest).

    Used in the BIC of the threshold models with vx = log(PD) and vy = NDVI. (The sum of the
    correlogram of a single centred variable over all lags is -1 by construction, so a
    one-variable version would need a truncation distance; the two-variable N_eff avoids it.)
    """
    return modified_ttest(grid, vx, vy, n_classes)["n_eff"]


def modified_ttest(grid: Grid, vx, vy, n_classes=None):
    n = int(grid.mask.sum())
    n_classes = n_classes or int(np.ceil(np.log2(n) + 1))
    edges, valid = grid.classes(n_classes=n_classes)
    cx = grid.correlogram(vx, edges, valid)
    cy = grid.correlogram(vy, edges, valid)
    # The variance of r grows when both variables are autocorrelated at the same distances; N_eff is the
    # number of independent cells that would give the same variance. A smaller N_eff gives a larger,
    # more honest p-value than the naive test.
    var_r = (n + float((cx["pairs"] * cx["I"] * cy["I"]).sum())) / n ** 2
    n_eff_raw = 1 + 1 / var_r
    n_eff = min(n_eff_raw, n)  # an effective size above n (negative cross-terms) is capped at n
    r = float(np.corrcoef(vx, vy)[0, 1])
    F = (n_eff - 2) * r ** 2 / (1 - r ** 2)
    p = float(stats.f.sf(F, 1, n_eff - 2)) if n_eff > 2 else np.nan
    return {"coef": r, "n": n, "n_eff": n_eff, "n_eff_raw": n_eff_raw, "F": F, "p_modified": p, "n_classes": n_classes}


def modified_tests_by_group(df, group=None, cell=CELL, min_n=30):
    """Pearson (PD) and Spearman (ranks) with naive and modified p-values, per group."""
    groups = [("all", df)] + ([] if group is None else [(k, df[group == k]) for k in pd.unique(group.dropna())])
    rows = []
    for name, g in groups:
        if len(g) < min_n:
            rows.append({"group": name, "n": len(g)})
            continue
        grid = Grid(g["x"], g["y"], cell)
        for method, vx, vy, naive in (
                ("pearson", g["PD"].to_numpy(), g["NDVI"].to_numpy(), stats.pearsonr),
                ("spearman", stats.rankdata(g["PD"]), stats.rankdata(g["NDVI"]), stats.spearmanr)):
            mt = modified_ttest(grid, vx, vy)
            rows.append({"group": name, "method": method, "n": len(g), "coef": mt["coef"],
                         "p_naive": float(naive(g["PD"], g["NDVI"])[1]), "n_eff": mt["n_eff"], "n_eff_raw": mt["n_eff_raw"],
                         "p_modified": mt["p_modified"]})
    return pd.DataFrame(rows)


def moran_table(coords, variables: dict, k=8, band=500.0, permutations=999, seed=0):
    """Moran's I of each variable with two neighbour definitions: the 8 nearest cells (main) and all cells
    within 500 m. Weights are row-standardised; the permutation p-value uses 999 random relabellings.
    """
    from esda.moran import Moran
    from libpysal.weights import KNN, DistanceBand
    np.random.seed(seed)
    w_knn = KNN.from_array(coords, k=k)
    w_knn.transform = "r"
    w_band = DistanceBand.from_array(coords, threshold=band + 1e-6, binary=True, silence_warnings=True)
    w_band.transform = "r"
    rows = []
    for wname, w in ((f"kNN k={k}", w_knn), (f"distance {band:.0f} m", w_band)):
        for vname, v in variables.items():
            m = Moran(np.asarray(v), w, permutations=permutations)
            rows.append({"weights": wname, "variable": vname, "I": m.I, "z": m.z_norm,
                         "p_normal": m.p_norm, "p_permutation": m.p_sim})
    return pd.DataFrame(rows), w_knn


def spatial_regression(y, x, w):
    """Slope of NDVI on log PD in three models: plain OLS, a spatial error model (correlated errors between
    neighbours) and a spatial lag model (NDVI of neighbours enters the model). If the slope holds in the
    spatial models, it is not an artefact of spatial autocorrelation.
    """
    import spreg
    Y, X = np.asarray(y).reshape(-1, 1), np.asarray(x).reshape(-1, 1)
    models = [("OLS", spreg.OLS(Y, X, w=w, name_x=["log_pd"])),
              ("Spatial error (GMM, heteroskedastic)", spreg.GM_Error_Het(Y, X, w=w, name_x=["log_pd"])),
              ("Spatial lag (GMM)", spreg.GM_Lag(Y, X, w=w, name_x=["log_pd"]))]
    rows = []
    for name, m in models:
        b, se = float(m.betas[1, 0]), float(np.sqrt(m.vm[1, 1]))
        rows.append({"model": name, "slope_log_pd": b, "se": se, "ci_lo": b - 1.96 * se,
                     "ci_hi": b + 1.96 * se,
                     "spatial_param": np.nan if name == "OLS" else float(m.betas[-1, 0])})
    return pd.DataFrame(rows)
