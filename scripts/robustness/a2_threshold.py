"""
A2 - Is there a threshold in the NDVI x population density (PD) relation?

Model: NDVI as a function of x = log(PD) (main: PD > 0 only; sensitivity: log(PD + 1)).

1. Segmented (broken-line) regression with 1 and 2 breakpoints, fitted with the iterative
   algorithm of Muggeo (2003, Stat. Med. 22:3055-3071), started from the best point of a
   grid search. The number of breakpoints (0, 1 or 2) is chosen by BIC.
   * Test for the existence of a breakpoint: sup-Wald test of Davies (1987) type (largest |t|
     of the slope-change term over a grid of candidate breakpoints), with the p-value obtained
     by a residual bootstrap under the linear (no-break) model, so no analytic approximation
     is needed.
   * 95% confidence intervals of the breakpoints: case bootstrap (percentile).
2. GAM (pygam, penalised spline on x, smoothing chosen by gridsearch/GCV): fitted curve,
   its first derivative and 95% intervals of the derivative (from the coefficient covariance).
   The derivative shows where the slope changes, without assuming a broken line.
3. The breakpoints are compared with the PD class limits of the papers (47/95 inhab/ha) and
   with the resident-based tertiles (110.8/227.0 inhab/ha).

Usage (from the repository root):
    python scripts/robustness/a2_threshold.py --sample data/sample_2022.csv --year 2022 --out OUT/A2
    (optional: --min-urban-share 0.5 with a sample that has the column urban_share, see A4)

Outputs (in --out/<year>/): segmented_fits.csv, breakpoints.csv, davies_test.csv,
gam_curve.csv, figure a2_<year>.png, resumo.md, run_info.json
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import fint, PAPER_THRESHOLDS, RESIDENT_TERTILES, fmt, load_sample, md_table, write_run_info, write_summary

RNG = np.random.default_rng(20261213)


# ---------------------------------------------------------------- segmented regression
def design(x, psis):
    cols = [np.ones_like(x), x] + [np.maximum(x - p, 0) for p in psis]
    return np.column_stack(cols)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, resid, float(resid @ resid)


def grid_start(x, y, k, grid):
    """Best breakpoint(s) on a grid (pairs for k = 2)."""
    best, best_rss = None, np.inf
    cands = [(g,) for g in grid] if k == 1 else [(a, b) for i, a in enumerate(grid) for b in grid[i + 2:]]
    for c in cands:
        rss = ols(design(x, c), y)[2]
        if rss < best_rss:
            best, best_rss = c, rss
    return np.array(best, dtype=float)


def muggeo(x, y, psi0, max_iter=50, tol=1e-6):
    """Muggeo (2003) iterative estimation of the breakpoints psi."""
    psi = np.sort(np.asarray(psi0, dtype=float))
    lo, hi = np.quantile(x, [0.01, 0.99])
    for _ in range(max_iter):
        U = [np.maximum(x - p, 0) for p in psi]
        V = [-(x > p).astype(float) for p in psi]
        X = np.column_stack([np.ones_like(x), x] + U + V)
        beta = ols(X, y)[0]
        k = len(psi)
        gamma, delta = beta[2 + k:], beta[2:2 + k]
        new = np.clip(psi + gamma / np.where(delta == 0, np.nan, delta), lo, hi)
        if not np.all(np.isfinite(new)):
            break
        new = np.sort(new)
        if np.max(np.abs(new - psi)) < tol:
            psi = new
            break
        psi = new
    return psi


def fit_segmented(x, y, k, grid):
    if k == 0:
        beta, resid, rss = ols(design(x, []), y)
        psi = np.array([])
    else:
        psi = muggeo(x, y, grid_start(x, y, k, grid))
        beta, resid, rss = ols(design(x, psi), y)
    n = len(y)
    p = 2 + 2 * k  # intercept, slope, k slope changes, k breakpoints
    sigma2 = rss / n
    loglik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)
    return {"k": k, "psi": psi, "beta": beta, "rss": rss, "bic": -2 * loglik + (p + 1) * np.log(n),
            "aic": -2 * loglik + 2 * (p + 1), "resid": resid}


def sup_wald(x, y, grid):
    """Largest |t| of the slope-change coefficient over the candidate breakpoints."""
    best = 0.0
    n = len(y)
    for g in grid:
        X = design(x, [g])
        beta, resid, rss = ols(X, y)
        cov = rss / (n - X.shape[1]) * np.linalg.inv(X.T @ X)
        best = max(best, abs(beta[2] / np.sqrt(cov[2, 2])))
    return best


# ---------------------------------------------------------------- GAM
def fit_gam(x, y, n_splines=20):
    from pygam import LinearGAM, s
    gam = LinearGAM(s(0, n_splines=n_splines)).gridsearch(x.reshape(-1, 1), y, progress=False)
    xs = np.linspace(np.quantile(x, 0.005), np.quantile(x, 0.995), 200)
    fit = gam.predict(xs.reshape(-1, 1))
    ci = gam.confidence_intervals(xs.reshape(-1, 1), width=0.95)
    h = (xs[1] - xs[0]) / 2
    D = (gam._modelmat(xs.reshape(-1, 1) + h).toarray() - gam._modelmat(xs.reshape(-1, 1) - h).toarray()) / (2 * h)
    deriv = D @ gam.coef_
    se = np.sqrt(np.einsum("ij,jk,ik->i", D, gam.statistics_["cov"], D))
    return gam, pd.DataFrame({"log_pd": xs, "pd_inhab_ha": np.exp(xs), "ndvi_fit": fit,
                              "ndvi_lo": ci[:, 0], "ndvi_hi": ci[:, 1], "slope": deriv,
                              "slope_lo": deriv - 1.96 * se, "slope_hi": deriv + 1.96 * se})


# ---------------------------------------------------------------- main
def run(df, label, args, out):
    x = np.log(df["DP"].to_numpy() + (1.0 if args.log1p else 0.0))
    y = df["NDVI"].to_numpy()
    grid = np.quantile(x, np.linspace(0.05, 0.95, args.grid_size))

    fits = [fit_segmented(x, y, k, grid) for k in (0, 1, 2)]
    best = min(fits, key=lambda f: f["bic"])
    seg = pd.DataFrame([{"k": f["k"], "rss": f["rss"], "aic": f["aic"], "bic": f["bic"],
                         "breakpoints_log": ";".join(f"{p:.4f}" for p in f["psi"]),
                         "breakpoints_inhab_ha": ";".join(f"{np.exp(p) - (1 if args.log1p else 0):.1f}" for p in f["psi"]),
                         "slopes": ";".join(f"{v:.5f}" for v in np.cumsum(f["beta"][1:]))}
                        for f in fits])
    seg.to_csv(out / "segmented_fits.csv", index=False)

    # Davies-type test, p-value by residual bootstrap under the linear model
    stat = sup_wald(x, y, grid)
    f0 = fits[0]
    yhat0 = y - f0["resid"]
    exceed, B = 0, 0
    for target in (args.boot_test, 999):
        while B < target:
            yb = yhat0 + RNG.choice(f0["resid"], size=len(y), replace=True)
            exceed += sup_wald(x, yb, grid) >= stat
            B += 1
        p_boot = (exceed + 1) / (B + 1)
        if not 0.01 <= p_boot <= 0.10:  # near 0.05: raise B to 999
            break
    args.boot_test_used = B
    pd.DataFrame([{"sup_abs_t": stat, "p_bootstrap": p_boot, "B": B,
                   "grid_size": len(grid)}]).to_csv(out / "davies_test.csv", index=False)

    # case bootstrap CI for the breakpoints of the 1- and 2-break models
    bp_rows = []
    for f in fits[1:]:
        boots = []
        for _ in range(args.boot_ci):
            i = RNG.integers(0, len(y), len(y))
            boots.append(muggeo(x[i], y[i], f["psi"]))
        boots = np.array(boots)
        for j, p in enumerate(f["psi"]):
            lo, hi = np.quantile(boots[:, j], [0.025, 0.975])
            off = 1 if args.log1p else 0
            bp_rows.append({"k": f["k"], "breakpoint": j + 1, "log_pd": p, "log_lo": lo, "log_hi": hi,
                            "pd_inhab_ha": np.exp(p) - off, "pd_lo": np.exp(lo) - off, "pd_hi": np.exp(hi) - off})
    bps = pd.DataFrame(bp_rows)
    bps.to_csv(out / "breakpoints.csv", index=False)

    gam, curve = fit_gam(x, y)
    curve.to_csv(out / "gam_curve.csv", index=False)

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    sub = RNG.choice(len(x), size=min(20000, len(x)), replace=False)
    ax[0].scatter(x[sub], y[sub], s=2, alpha=0.2, color="grey", rasterized=True)
    xs = curve["log_pd"].to_numpy()
    for f, c in zip(fits[1:], ("tab:blue", "tab:red")):
        ax[0].plot(xs, design(xs, f["psi"]) @ f["beta"], color=c, lw=1.8, label=f"{f['k']} quebra(s)")
    ax[0].plot(xs, curve["ndvi_fit"], color="black", lw=1.5, ls="--", label="GAM")
    ax[1].plot(xs, curve["slope"], color="black")
    ax[1].fill_between(xs, curve["slope_lo"], curve["slope_hi"], color="grey", alpha=0.3)
    ax[1].axhline(0, color="k", lw=0.6)
    for a in ax:
        for t, ls in zip(PAPER_THRESHOLDS + RESIDENT_TERTILES, (":", ":", "-.", "-.")):
            a.axvline(np.log(t + (1 if args.log1p else 0)), color="tab:green", ls=ls, lw=1)
        a.set_xlabel("log(DP)" + (" + 1" if args.log1p else "") + " [DP em hab/ha]")
    ax[0].set_ylabel("NDVI"); ax[0].legend(fontsize=8)
    ax[1].set_ylabel("Derivada do GAM (dNDVI / dlog DP)")
    fig.suptitle(f"{label}: verde pontilhado = 47/95; traço-ponto = 110,8/227,0")
    fig.savefig(out / f"a2_{label}.png", dpi=150)
    plt.close(fig)

    return seg, bps, stat, p_boot, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--year", required=True)
    ap.add_argument("--log1p", action="store_true", help="sensitivity: x = log(PD + 1)")
    ap.add_argument("--min-urban-share", type=float, help="keep cells with urban_share >= value (A4)")
    ap.add_argument("--grid-size", type=int, default=40)
    ap.add_argument("--boot-test", type=int, default=199)
    ap.add_argument("--boot-ci", type=int, default=199)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    label = f"{args.year}" + ("_log1p" if args.log1p else "") + \
            (f"_urban{int(args.min_urban_share * 100)}" if args.min_urban_share is not None else "")
    out = Path(args.out) / label
    out.mkdir(parents=True, exist_ok=True)
    df = load_sample(args.sample)
    if args.min_urban_share is not None:
        df = df[df["urban_share"] >= args.min_urban_share].reset_index(drop=True)
    seg, bps, stat, p_boot, best = run(df, label, args, out)

    write_run_info(out, "A2", {"sample": args.sample},
                   {k: v for k, v in vars(args).items() if k not in ("sample", "out")})
    write_summary(out, f"A2: ponto de ruptura NDVI × log(DP), {label}", [
        f"- N = {fint(len(df))} pontos (excluídos {fint(df.attrs.get('dropped', 0))} sem NDVI válido ou com DP nula)"
        + (f"; recorte urbano: células com ≥ {fmt(100 * args.min_urban_share, 0)}% da área na classe 24."
           if args.min_urban_share is not None else "."),
        f"- Modelo escolhido pelo BIC: {best['k']} quebra(s).",
        f"- Teste sup-Wald para mudança de inclinação, p por bootstrap de resíduos sob o modelo linear"
        f" (B = {args.boot_test_used}; B sobe para 999 se p ficar entre 0,01 e 0,10): max|t| = {fmt(stat, 2)},"
        f" p = {fmt(p_boot, 4)}. Grade de {args.grid_size} quebras candidatas (quantis 5–95% de log DP)."
        " Referências: Davies (1987) e Hansen (1996) [conferir]; estimação das quebras: Muggeo (2003).",
        "",
        "## Ajustes segmentados", "", md_table(seg), "",
        "## Pontos de ruptura (IC 95% por bootstrap de casos)", "", md_table(bps), "",
        "Limites das classes dos artigos: 47/95 hab/ha; tercis com pessoas: 110,8/227,0 hab/ha.",
        f"Curva e derivada do GAM em gam_curve.csv; figura a2_{label}.png.",
    ])
    print((out / "resumo.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
