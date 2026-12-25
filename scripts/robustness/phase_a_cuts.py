"""
Phase A, step 6: the same analysis in three spatial cuts of the RMSP (decision of 24/12/2026).

  * "all"   - whole RMSP (city and countryside): every 200 m cell with population;
  * "urban" - only the urban area (at least 50% of the cell in MapBiomas class 24): the main base;
  * "rural" - only outside the urban area (less than 50% in class 24).

Unit: 200 m cells that are 200 m in both censuses in all three cuts. The cells that are 1 km in
the census grid (rural area) stay out; their number, area and population are reported, and a
1 km analysis (200 m cells summed to 1 km plus the native 1 km cells) is a sensitivity test.

:func:`run_cut` repeats, for one cut and one year, the main analysis of steps 1 to 5: correlations
per PD class with the Dutilleul test, segmented regression, sup-Wald test, block bootstrap
confidence intervals of the breakpoints, choice of the number of breakpoints, GAM, Moran's I,
spatial regression and the split-sample check.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import common as C
import phase_a_breaks as K
import phase_a_spatial as P
import phase_a_stats as S

# Code of each cut -> label used in tables and figures.
CUTS = {"all": "whole SPMR", "urban": "urban area only", "rural": "outside the urban area"}


def _cache(cache: Path, tag: str, name: str, fn, *a, **kw):
    """Cache file per cut, year and step: A6_<tag>_<name>.pkl (delete it to recompute)."""
    return C.cached(cache / f"A6_{tag}_{name}.pkl", fn, *a, **kw)


def run_cut(t: pd.DataFrame, tag: str, cache: Path, *, B: int = 999, grid_size: int = 40,
            seed: int = 20261224, split_repeats: int = 50) -> dict:
    """Main analysis of one cut and one year. `tag` names the cache files (e.g. "all_2010")."""
    out = {}
    x, v = t["log_PD"].to_numpy(), t["NDVI"].to_numpy()
    # Candidate breakpoints: 40 quantiles of log PD between 5% and 95%. Each cut and year gets its own
    # random seed (seed + letters of the tag), so results are reproducible and independent.
    grid = np.quantile(x, np.linspace(0.05, 0.95, grid_size))
    rs = int(seed) + sum(map(ord, tag))

    # correlations, naive and Dutilleul
    # --- Correlations per PD class (main classes and 47/95), naive and with the Dutilleul test ---
    out["corr"] = pd.concat([S.correlations(t, S.pd_class(t["PD"], th)).assign(classes=name)
                             for name, th in (("20.7/158.9", S.MAIN_CLASSES), ("47/95", S.PAPER_THRESHOLDS))],
                            ignore_index=True)
    out["dutilleul"] = _cache(cache, tag, "dutilleul", lambda: pd.concat(
        [P.modified_tests_by_group(t, S.pd_class(t["PD"], th)).assign(classes=name)
         for name, th in (("20.7/158.9", S.MAIN_CLASSES), ("47/95", S.PAPER_THRESHOLDS))], ignore_index=True))

    # segmented fits
    # --- Segmented regression with 0, 1 and 2 breakpoints ---
    fits = _cache(cache, tag, "fits", lambda: [S.fit_segmented(x, v, k, grid) for k in (0, 1, 2)])
    out["fits"] = fits

    # block size = range of the residual autocorrelation
    # --- Size of the spatial blocks ---
    # Blocks must be larger than the distance at which residuals stop being correlated; that distance
    # is rounded to a multiple of 200 m (at least one cell).
    g = P.Grid(t.x, t.y)
    best = min(fits, key=lambda f: f["bic"])
    rng_, cg = _cache(cache, tag, "range", P.autocorrelation_range, g, best["resid"])
    block = max(200.0, np.round(rng_ / 200) * 200)
    bl = S.block_ids(t.x, t.y, block)
    out["block_m"], out["n_blocks"], out["correlogram"] = block, int(bl.max() + 1), cg

    out["supwald"] = _cache(cache, tag, "supwald", S.sup_wald_test, x, v, grid, bl, B=B,
                            rng=np.random.default_rng(rs))

    # --- How many breakpoints? BIC (naive and with N_eff) and spatial block cross-validation ---
    n_eff = _cache(cache, tag, "neff", P.effective_n, g, x, v)
    cv = _cache(cache, tag, "cv", S.block_cv, x, v, bl, grid, rng=np.random.default_rng(rs + 1))
    cvm = cv.groupby("k")["mse"].mean()
    sel = pd.DataFrame([{"k": f["k"], "bic_naive": f["bic"], "bic_neff": S.bic_effective(f, len(x), n_eff),
                         "cv_mse": cvm.loc[f["k"]]} for f in fits])
    out["n_eff"] = n_eff
    out["selection"] = sel
    out["k_choice"] = {c: int(sel.loc[sel[c].idxmin(), "k"]) for c in ("bic_naive", "bic_neff", "cv_mse")}

    # --- 95% intervals of the breakpoints (block bootstrap), back on the PD scale (exp of log PD) ---
    # contains_<limit> says whether an interval includes the main limits or the 47/95 of the papers.
    ci = []
    for f in fits[1:]:
        reps = _cache(cache, tag, f"boot_k{f['k']}", S.block_bootstrap_breakpoints, x, v, f["psi"], bl, B=B,
                      rng=np.random.default_rng(rs + 10 * f["k"]))
        for j, p in enumerate(f["psi"]):
            lo, hi = np.nanquantile(reps[:, j], [0.025, 0.975])
            ci.append({"k": f["k"], "breakpoint": j + 1, "pd_inhab_ha": np.exp(p), "ci_lo": np.exp(lo),
                       "ci_hi": np.exp(hi), "failed_reps": int(np.isnan(reps[:, j]).sum())})
    ci = pd.DataFrame(ci)
    for th in (20.7, 158.9, 47.0, 95.0):
        ci[f"contains_{th:g}"] = (ci.ci_lo <= th) & (ci.ci_hi >= th)
    out["ci"] = ci

    # GAM curve; "steepest" = PD where NDVI falls fastest with PD.
    curve = _cache(cache, tag, "gam", lambda: S.fit_gam(x, v)[1])
    out["gam"] = curve
    out["gam_steepest_inhab_ha"] = float(np.exp(curve.loc[curve["slope"].idxmin(), "log_pd"]))

    # --- Moran's I of the linear residuals and spatial regression models ---
    moran, w = P.moran_table(t[["x", "y"]].to_numpy(), {"OLS residuals": v - np.polyval(np.polyfit(x, v, 1), x)})
    out["moran"] = moran
    out["spatial_reg"] = _cache(cache, tag, "spreg", P.spatial_regression, v, x, w)

    # --- Split-sample check (classes estimated and tested on different blocks) ---
    out["split"] = _cache(cache, tag, "split", K.split_sample, t, bl, repeats=split_repeats,
                          rng=np.random.default_rng(rs + 2), psi2_start=fits[2]["psi"])
    return out


def zero_population(cells_cut: pd.DataFrame) -> dict:
    """Cells of the cut with population 0 (they pass every other filter)."""
    # A 200 m cell has 0.04 km2; frac_spmr discounts the part outside the SPMR.
    z = cells_cut[cells_cut["PD"] == 0]
    return {"cells_pop0": len(z), "area_km2_pop0": float((0.04 * z["frac_spmr"]).sum()),
            "ndvi_mean_pop0": float(z["NDVI"].mean()), "ndvi_mean_pop_pos": float(cells_cut.loc[cells_cut["PD"] > 0, "NDVI"].mean()),
            "share_cells_pop0": len(z) / len(cells_cut)}


def with_zeros(t: pd.DataFrame) -> pd.DataFrame:
    """Pearson (PD) and Spearman with the cells of PD = 0 included, naive and Dutilleul p."""
    return P.modified_tests_by_group(t)


def excluded_1km(cells: pd.DataFrame, window: str) -> dict:
    """Cells that are 1 km in the census grid (left out of the 200 m analysis): count, km2 and people."""
    k = cells[(cells["window"] == window) & (cells["cell_size_m"] == 1000)]
    return {"cells_1km": len(k), "area_km2": float(k["frac_spmr"].sum()), "population": float(k["pop"].sum()),
            "cells_1km_pop_pos": int((k["pop"] > 0).sum())}


def summary_row(res: dict, t: pd.DataFrame) -> dict:
    """One line per cut and year for the comparison table."""
    d = res["dutilleul"]
    d = d[(d.classes == "20.7/158.9") & (d.method == "pearson")].set_index("group")
    ci = res["ci"].set_index(["k", "breakpoint"])
    reg = res["spatial_reg"].set_index("model")["slope_log_pd"]
    row = {"n": len(t), "population": float(t["pop"].sum()), "ndvi_mean": float(t["NDVI"].mean()),
           "pd_median": float(t["PD"].median()), "r_all": d.loc["all", "coef"], "p_mod_all": d.loc["all", "p_modified"],
           "n_eff": d.loc["all", "n_eff"]}
    for c in ("low", "medium", "high"):
        if c in d.index:
            row[f"n_{c}"] = int(d.loc[c, "n"])
            row[f"r_{c}"] = d.loc[c, "coef"]
            row[f"p_mod_{c}"] = d.loc[c, "p_modified"]
    row.update(supwald_p=res["supwald"]["p_bootstrap"], block_km=res["block_m"] / 1000, n_blocks=res["n_blocks"],
               break_k1=ci.loc[(1, 1), "pd_inhab_ha"], break_k1_ci=f"{ci.loc[(1, 1), 'ci_lo']:.1f}–{ci.loc[(1, 1), 'ci_hi']:.1f}",
               break_k2_1=ci.loc[(2, 1), "pd_inhab_ha"], break_k2_1_ci=f"{ci.loc[(2, 1), 'ci_lo']:.1f}–{ci.loc[(2, 1), 'ci_hi']:.1f}",
               break_k2_2=ci.loc[(2, 2), "pd_inhab_ha"], break_k2_2_ci=f"{ci.loc[(2, 2), 'ci_lo']:.1f}–{ci.loc[(2, 2), 'ci_hi']:.1f}",
               k_bic=res["k_choice"]["bic_naive"], k_bic_neff=res["k_choice"]["bic_neff"], k_cv=res["k_choice"]["cv_mse"],
               gam_steepest=res["gam_steepest_inhab_ha"], moran_resid=float(res["moran"]["I"].iloc[0]),
               slope_ols=reg.iloc[0], slope_error=reg.iloc[1], slope_lag=reg.iloc[2])
    sp = res["split"]
    sp = sp[sp.classes == "estimated breaks"].groupby("group")["pearson_r"].median()
    for c in ("low", "medium", "high"):
        row[f"split_r_{c}"] = sp.get(c, np.nan)
    return row
