"""
Phase A, choice of the PD classes from the estimated breakpoints.

* Joint model of 2010 and 2022: intercept and slopes by year, breakpoints common to both years,
      NDVI = a_t + b_t x + sum_j c_tj (x - psi_j)+,  x = log(PD), t = year,
  fitted by minimising the residual sum of squares over (psi_1, psi_2) (grid search, then
  Nelder-Mead). Compared with the separate fits by an F statistic and, mainly, by the
  difference of the breakpoints between years with a spatial block bootstrap.
* Stability: share of block-bootstrap replicates in which 2 breakpoints beat 1 in spatial
  block cross-validation.
* Split-sample check: breakpoints estimated in half of the blocks, correlations per class in the
  other half, so the classes do not come from the same NDVI that is then compared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

import phase_a_stats as S


# --------------------------------------------------------------------------- joint model
def joint_design(x, d, psis):
    """Columns: intercept, year dummy d (0 = 2010, 1 = 2022), x, d*x, and for each common breakpoint the
    hinge u = max(x - psi, 0) and d*u. So each year has its own line and slope changes, but the
    breakpoints psi are shared.
    """
    cols = [np.ones_like(x), d, x, d * x]
    for p in psis:
        u = np.maximum(x - p, 0)
        cols += [u, d * u]
    return np.column_stack(cols)


def joint_rss(x, y, d, psis):
    """Residual sum of squares of the joint model for given breakpoints."""
    return S.ols(joint_design(x, d, psis), y)[2]


def fit_joint(x, y, d, psi0=None, grid=None):
    """Common breakpoints for both years (2 breakpoints)."""
    if psi0 is None:
        best, best_rss = None, np.inf
        for i, a in enumerate(grid):
            for b in grid[i + 2:]:
                r = joint_rss(x, y, d, (a, b))
                if r < best_rss:
                    best, best_rss = (a, b), r
        psi0 = best
    # Nelder-Mead refines the grid start; breakpoints outside the 1-99% range of x, or closer than 0.05
    # in log PD, get a huge penalty so the search stays in a meaningful region.
    lo, hi = np.quantile(x, [0.01, 0.99])

    def f(p):
        p = np.sort(p)
        if p[0] < lo or p[1] > hi or p[1] - p[0] < 0.05:
            return 1e30
        return joint_rss(x, y, d, p)
    res = optimize.minimize(f, np.asarray(psi0, float), method="Nelder-Mead",
                            options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 400})
    psi = np.sort(res.x)
    return {"psi": psi, "rss": joint_rss(x, y, d, psi)}


def separate_fits(x, y, d, psi0):
    """2-breakpoint Muggeo fit per year, started from psi0 = {0: psi_2010, 1: psi_2022}."""
    out = {}
    for t in (0, 1):
        m = d == t
        out[t] = S.muggeo(x[m], y[m], psi0[t])
    return out


def joint_vs_separate(x, y, d, fit_joint_, psi_sep):
    """F test of common vs year-specific breakpoints (naive: treats cells as independent)."""
    rss_c = fit_joint_["rss"]
    rss_s = sum(S.ols(S.design(x[d == t], psi_sep[t]), y[d == t])[2] for t in (0, 1))
    # Counting parameters: the common model has the same line terms but shares the two breakpoints, so
    # the separate model has q = 2 more parameters. The p-value is "naive" because neighbouring cells are
    # not independent; the block bootstrap below is the main comparison.
    n, p_s = len(y), 2 * (2 + 2 + 2)  # per year: intercept, slope, 2 changes, 2 breakpoints
    q = 2                              # 2 extra breakpoints in the separate model
    F = ((rss_c - rss_s) / q) / (rss_s / (n - p_s))
    return {"rss_common": rss_c, "rss_separate": rss_s, "F": F, "p_naive": float(stats.f.sf(F, q, n - p_s))}


def bootstrap_joint(x, y, d, blocks, psi_joint, psi_sep, B=999, rng=None):
    """Block bootstrap (blocks hold the cells of both years): common and per-year breakpoints."""
    rng = rng or np.random.default_rng(0)
    members = S._block_members(blocks)
    nb = len(members)
    rows = []
    for b in range(B):
        idx = np.concatenate([members[i] for i in rng.integers(0, nb, nb)])
        # A block holds the cells of both years, so a replicate keeps 2010 and 2022 of the same places together.
        xb, yb, db = x[idx], y[idx], d[idx]
        j = fit_joint(xb, yb, db, psi0=psi_joint)["psi"]
        s = separate_fits(xb, yb, db, psi_sep)
        rows.append({"rep": b, "common_1": j[0], "common_2": j[1], "y2010_1": s[0][0], "y2010_2": s[0][1],
                     "y2022_1": s[1][0], "y2022_2": s[1][1]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- stability
def cv_2_vs_1(x, y, blocks, psi1, psi2, folds=5, rng=None):
    """Block CV mean squared error of 1 and 2 breakpoints (Muggeo started from psi1/psi2)."""
    rng = rng or np.random.default_rng(0)
    nb = blocks.max() + 1
    f = rng.permutation(np.arange(nb) % folds)[blocks]
    sse = {1: 0.0, 2: 0.0}
    for j in range(folds):
        tr, te = f != j, f == j
        for k, p0 in ((1, psi1), (2, psi2)):
            psi = S.muggeo(x[tr], y[tr], p0)
            beta = S.ols(S.design(x[tr], psi), y[tr])[0]
            sse[k] += float(((y[te] - S.design(x[te], psi) @ beta) ** 2).sum())
    return sse[1] / len(y), sse[2] / len(y)


def stability(x, y, blocks, psi1, psi2, B=199, rng=None):
    """Share of block-bootstrap replicates in which the 2-breakpoint model predicts held-out blocks better
    than the 1-breakpoint model ("two_beats_one").
    """
    rng = rng or np.random.default_rng(0)
    members = S._block_members(blocks)
    nb = len(members)
    rows = []
    for b in range(B):
        pick = rng.integers(0, nb, nb)
        idx = np.concatenate([members[i] for i in pick])
        # new block labels for the replicate (repeated blocks become distinct blocks)
        lab = np.concatenate([np.full(len(members[i]), k) for k, i in enumerate(pick)])
        p1 = S.muggeo(x[idx], y[idx], psi1)
        p2 = S.muggeo(x[idx], y[idx], psi2)
        m1, m2 = cv_2_vs_1(x[idx], y[idx], lab, p1, p2, rng=rng)
        rows.append({"rep": b, "psi1": p1[0], "psi2_1": p2[0], "psi2_2": p2[1], "mse_1": m1, "mse_2": m2,
                     "two_beats_one": m2 < m1})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- split-sample check
def split_sample(df, blocks, thresholds_fixed=(47.0, 95.0), repeats=50, rng=None, psi2_start=None):
    """Breakpoints from half of the blocks; correlations per class in the other half."""
    rng = rng or np.random.default_rng(0)
    nb = blocks.max() + 1
    x, y = df["log_PD"].to_numpy(), df["NDVI"].to_numpy()
    rows = []
    for r in range(repeats):
        # Half of the blocks (chosen at random) estimate the breakpoints, the other half test the classes;
        # repeated `repeats` times. The same test cells are also classified with 47/95, for comparison.
        half = rng.permutation(nb) < nb // 2
        est, test = half[blocks], ~half[blocks]
        psi = S.muggeo(x[est], y[est], psi2_start)
        lims = tuple(np.exp(psi))
        t = df[test]
        for name, th in (("estimated breaks", lims), ("47/95", thresholds_fixed)):
            c = S.correlations(t, S.pd_class(t["PD"], th))
            for _, row in c.iterrows():
                rows.append({"repeat": r, "classes": name, "lim_1": th[0], "lim_2": th[1], "group": row["group"],
                             "n": row["n"], "pearson_r": row.get("pearson_r"), "spearman_rho": row.get("spearman_rho"),
                             "slope_per_log_pd": row.get("slope_per_log_pd"), "mean_ndvi": row.get("mean_ndvi")})
    return pd.DataFrame(rows)
