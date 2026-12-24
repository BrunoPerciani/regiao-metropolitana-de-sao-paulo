"""
Phase A statistics: correlations (A1/A4 tables), thresholds (A2) and spatial-block resampling.

A2 - threshold in NDVI as a function of x = log(PD):
  * segmented regression with 1 and 2 breakpoints, estimated with the iterative algorithm of
    Muggeo (2003), started from the best point of a grid search;
  * sup-Wald test for a change of slope (largest |t| of the slope-change term over a grid of
    candidate breakpoints; Davies 1987; Hansen 1996 [conferir]). The p-value comes from a
    wild cluster bootstrap under the linear model, with one Rademacher weight per spatial block
    (Cameron, Gelbach and Miller 2008 [conferir]); Webb's six-point weights are used when there
    are fewer than 50 blocks;
  * 95% confidence intervals of the breakpoints by a spatial block bootstrap of pairs: square
    blocks aligned to the grid are resampled whole, with replacement (Lahiri 2003;
    Roberts et al. 2017 [conferir]);
  * choice of 0, 1 or 2 breakpoints by BIC with the effective sample size of the residuals
    (Dutilleul) and by spatial block cross-validation;
  * GAM (pygam, penalised spline, smoothing by GCV grid search) with the first derivative and its
    95% interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# PD classes (inhab/ha). Main (decision of 24/12/2026): the two breakpoints common to 2010 and
# 2022 (joint segmented model, MapBiomas class 24 mask; notebook 05). 47/95 = classes of the
# published papers, kept as a sensitivity test.
MAIN_CLASSES = (20.7, 158.9)
PAPER_THRESHOLDS = (47.0, 95.0)


# --------------------------------------------------------------------------- correlations
def pd_class(dp: pd.Series, thresholds=MAIN_CLASSES) -> pd.Series:
    lo, hi = thresholds
    return pd.Series(np.select([dp < lo, dp < hi], ["low", "medium"], "high"), index=dp.index)


DEGURBA = {11: "11 very low density rural", 12: "12 low density rural", 13: "13 rural cluster",
           21: "21 suburban", 22: "22 semi-dense urban cluster", 23: "23 dense urban cluster",
           30: "30 urban centre"}


def correlations(df: pd.DataFrame, group: pd.Series | None = None, min_n: int = 10) -> pd.DataFrame:
    """N, Pearson r (NDVI x PD), Spearman rho, naive p-values and OLS slopes, per group."""
    groups = [("all", df)] if group is None else [("all", df)] + [
        (k, df[group == k]) for k in pd.unique(group.dropna())]
    rows = []
    for name, g in groups:
        row = {"group": name, "n": len(g)}
        if len(g) >= min_n:
            r, pr = stats.pearsonr(g["DP"], g["NDVI"])
            rho, ps = stats.spearmanr(g["DP"], g["NDVI"])
            row.update(pearson_r=r, pearson_p=pr, spearman_rho=rho, spearman_p=ps,
                       slope_per_inhab_ha=np.polyfit(g["DP"], g["NDVI"], 1)[0],
                       slope_per_log_pd=np.polyfit(g["log_DP"], g["NDVI"], 1)[0],
                       mean_ndvi=g["NDVI"].mean(), median_pd=g["DP"].median())
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {"all": 0, "low": 1, "medium": 2, "high": 3}
    def key(v):
        if v in order:
            return order[v]
        return 10 + int(str(v)[:2]) if str(v)[:2].isdigit() else 99
    out["_o"] = out["group"].map(key)
    return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


# --------------------------------------------------------------------------- segmented regression
def design(x, psis):
    return np.column_stack([np.ones_like(x), x] + [np.maximum(x - p, 0) for p in psis])


def ols(X, y):
    XtX = X.T @ X
    try:
        beta = np.linalg.solve(XtX, X.T @ y)
    except np.linalg.LinAlgError:  # e.g. a breakpoint beyond the data of a small subsample
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    return beta, resid, float(resid @ resid), XtX


def grid_start(x, y, k, grid):
    best, best_rss = None, np.inf
    cands = [(g,) for g in grid] if k == 1 else [(a, b) for i, a in enumerate(grid) for b in grid[i + 2:]]
    for c in cands:
        rss = ols(design(x, c), y)[2]
        if rss < best_rss:
            best, best_rss = c, rss
    return np.array(best, dtype=float)


def muggeo(x, y, psi0, max_iter=60, tol=1e-7, bounds=None):
    """Muggeo (2003) iterative estimate of the breakpoints psi (on the x scale)."""
    psi = np.sort(np.asarray(psi0, dtype=float))
    lo, hi = bounds if bounds is not None else np.quantile(x, [0.01, 0.99])
    for _ in range(max_iter):
        k = len(psi)
        X = np.column_stack([np.ones_like(x), x] + [np.maximum(x - p, 0) for p in psi]
                            + [-(x > p).astype(float) for p in psi])
        try:
            beta = ols(X, y)[0]
        except np.linalg.LinAlgError:
            break
        delta, gamma = beta[2:2 + k], beta[2 + k:]
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.sort(np.clip(psi + gamma / delta, lo, hi))
        if not np.all(np.isfinite(new)):
            break
        done = np.max(np.abs(new - psi)) < tol
        psi = new
        if done:
            break
    return psi


def fit_segmented(x, y, k, grid):
    psi = np.array([]) if k == 0 else muggeo(x, y, grid_start(x, y, k, grid))
    beta, resid, rss, _ = ols(design(x, psi), y)
    n = len(y)
    n_par = 2 + 2 * k + 1  # intercept, slope, k slope changes, k breakpoints, variance
    return {"k": k, "psi": psi, "beta": beta, "rss": rss, "resid": resid, "n_par": n_par,
            "bic": n * np.log(rss / n) + n_par * np.log(n), "aic": n * np.log(rss / n) + 2 * n_par,
            "slopes": np.cumsum(beta[1:])}


def bic_effective(fit, n, n_eff):
    """BIC with the effective sample size: n_eff log(RSS/n) + p log(n_eff)."""
    return n_eff * np.log(fit["rss"] / n) + fit["n_par"] * np.log(n_eff)


def sup_wald(x, y, grid):
    """Largest |t| of the slope-change coefficient over the candidate breakpoints."""
    best, n = 0.0, len(y)
    for g in grid:
        X = design(x, [g])
        beta, resid, rss, XtX = ols(X, y)
        var = rss / (n - 3) * np.linalg.inv(XtX)[2, 2]
        best = max(best, abs(beta[2]) / np.sqrt(var))
    return best


# --------------------------------------------------------------------------- spatial blocks
def block_ids(x, y, size, origin=None):
    """Square blocks of side `size` (m), aligned to the grid; returns 0..n_blocks-1."""
    x0, y0 = origin if origin is not None else (np.min(x), np.max(y))
    bx = np.floor((np.asarray(x) - x0) / size).astype(np.int64)
    by = np.floor((y0 - np.asarray(y)) / size).astype(np.int64)
    _, ids = np.unique(bx * 1_000_003 + by, return_inverse=True)
    return ids


def _block_members(blocks):
    order = np.argsort(blocks, kind="stable")
    counts = np.bincount(blocks)
    return np.split(order, np.cumsum(counts)[:-1])


def wild_weights(n_blocks, rng):
    if n_blocks >= 50:
        return rng.choice([-1.0, 1.0], size=n_blocks)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    return rng.choice(webb, size=n_blocks)


def sup_wald_test(x, y, grid, blocks, B=999, rng=None):
    """sup-Wald statistic and wild cluster bootstrap p-value under the linear model."""
    rng = rng or np.random.default_rng(0)
    stat = sup_wald(x, y, grid)
    beta, resid, _, _ = ols(design(x, []), y)
    fitted = y - resid
    nb = blocks.max() + 1
    exceed = 0
    for _ in range(B):
        yb = fitted + resid * wild_weights(nb, rng)[blocks]
        exceed += sup_wald(x, yb, grid) >= stat
    return {"sup_abs_t": stat, "p_bootstrap": (exceed + 1) / (B + 1), "B": B, "n_blocks": int(nb),
            "weights": "Rademacher" if nb >= 50 else "Webb"}


def block_bootstrap_breakpoints(x, y, psi_hat, blocks, B=999, rng=None):
    """Spatial block bootstrap of pairs: breakpoint replicates (B x k)."""
    rng = rng or np.random.default_rng(0)
    members = _block_members(blocks)
    nb = len(members)
    bounds = np.quantile(x, [0.01, 0.99])
    reps = np.full((B, len(psi_hat)), np.nan)
    for b in range(B):
        idx = np.concatenate([members[i] for i in rng.integers(0, nb, nb)])
        reps[b] = muggeo(x[idx], y[idx], psi_hat, bounds=bounds)
    return reps


def block_cv(x, y, blocks, grid, folds=5, repeats=10, rng=None):
    """Mean squared prediction error of 0, 1, 2 breakpoints with spatial block folds."""
    rng = rng or np.random.default_rng(0)
    nb = blocks.max() + 1
    rows = []
    for r in range(repeats):
        fold_of_block = rng.permutation(np.arange(nb) % folds)
        f = fold_of_block[blocks]
        for k in (0, 1, 2):
            sse = 0.0
            for j in range(folds):
                tr, te = f != j, f == j
                fit = fit_segmented(x[tr], y[tr], k, grid)
                sse += float(((y[te] - design(x[te], fit["psi"]) @ fit["beta"]) ** 2).sum())
            rows.append({"repeat": r, "k": k, "mse": sse / len(y)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- GAM
def fit_gam(x, y, n_splines=20):
    from pygam import LinearGAM, s
    X = x.reshape(-1, 1)
    gam = LinearGAM(s(0, n_splines=n_splines)).gridsearch(X, y, progress=False)
    xs = np.linspace(np.quantile(x, 0.005), np.quantile(x, 0.995), 300)
    fit = gam.predict(xs.reshape(-1, 1))
    ci = gam.confidence_intervals(xs.reshape(-1, 1), width=0.95)
    h = (xs[1] - xs[0]) / 2
    D = (gam._modelmat((xs + h).reshape(-1, 1)).toarray()
         - gam._modelmat((xs - h).reshape(-1, 1)).toarray()) / (2 * h)
    deriv = D @ gam.coef_
    se = np.sqrt(np.einsum("ij,jk,ik->i", D, gam.statistics_["cov"], D))
    curve = pd.DataFrame({"log_pd": xs, "pd_inhab_ha": np.exp(xs), "ndvi_fit": fit,
                          "ndvi_lo": ci[:, 0], "ndvi_hi": ci[:, 1], "slope": deriv,
                          "slope_lo": deriv - 1.96 * se, "slope_hi": deriv + 1.96 * se})
    return gam, curve
