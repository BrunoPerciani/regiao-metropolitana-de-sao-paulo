"""
Local Landsat-7 -> Landsat-8 coefficients for the SPMR, from the pairs exported by STEP 1 of
landsat_mapbiomas_export.js.

Usage:
    python scripts/gee/fit_harmonization.py pairs_l7_l8_8days_2013_2016.csv --out harmonization

Fits OLI = intercept + slope * ETM+ by ordinary least squares, per band, without the pixels that
differ by 0.05 or more in red or 0.10 or more in NIR (residual cloud, shadow or real change).
The checks use all pixels. The Landsat-5 receives the same coefficients (TM taken as ETM+). Confidence intervals
come from a bootstrap over pairs of dates (not pixels), because pixels of the same pair share
the same atmosphere and geometry. The reduced major axis (RMA) fit and the coefficients of
Roy et al. (2016) are reported for comparison only.

Outputs (in --out):
    coefficients.json   values to copy to LOCAL in the Earth Engine script
    coefficients.csv    local OLS, local RMA and Roy et al. (2016), side by side
    ndvi_check.csv      NDVI difference (Landsat-7 minus Landsat-8) before and after, for all
                        pixels, the pseudo-invariant ones (same class 1998-2024) and each
                        MapBiomas class, with the coefficients fitted on the other pairs
                        (leave-pairs-out, 10 folds)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Pixels whose reflectance differs this much between the two sensors are left out of the fit
# (likely cloud, shadow or real change between the two dates, which are up to 8 days apart).
MAX_DIFF = {"red": 0.05, "nir": 0.10}
# (intercept, slope) of the published ETM+ -> OLI coefficients, used only for comparison.
ROY = {"red": (0.0061, 0.9047), "nir": (0.0412, 0.8462)}   # Roy et al. (2016), Table 2, OLS


def ols(x, y):
    """Ordinary least squares: y = intercept + slope * x (errors assumed only in y)."""
    slope = np.cov(x, y, bias=True)[0, 1] / x.var()
    return y.mean() - slope * x.mean(), slope


def rma(x, y):
    """Reduced major axis: slope = sd(y) / sd(x), symmetric in x and y (errors in both)."""
    slope = np.sign(np.corrcoef(x, y)[0, 1]) * y.std() / x.std()
    return y.mean() - slope * x.mean(), slope


def bootstrap(df, band, n, rng):
    """95% interval of (intercept, slope), resampling pairs of dates."""
    x, y = df[f"{band}7"], df[f"{band}8"]
    # Sums per pair of dates (n, x, y, x2, xy). Resampling whole pairs and adding their sums gives the
    # OLS fit of each bootstrap sample without touching the pixels again.
    s = pd.DataFrame({"n": 1, "x": x, "y": y, "xx": x * x, "xy": x * y}).groupby(df.pair).sum().values
    fits = []
    for _ in range(n):
        k, sx, sy, sxx, sxy = s[rng.integers(0, len(s), len(s))].sum(axis=0)
        slope = (sxy - sx * sy / k) / (sxx - sx ** 2 / k)
        fits.append((sy / k - slope * sx / k, slope))
    return np.percentile(fits, [2.5, 97.5], axis=0)


def ndvi(red, nir):
    """NDVI = (NIR - red) / (NIR + red)."""
    return (nir - red) / (nir + red)


def check(df, name, red, nir):
    """NDVI difference (corrected Landsat-7 minus Landsat-8): mean bias, spread, RMSE and 5-95% range."""
    d = ndvi(red, nir) - ndvi(df.red8, df.nir8)
    return {"correction": name, "n": len(d), "bias": d.mean(), "sd": d.std(),
            "rmse": np.sqrt((d ** 2).mean()), "p05": d.quantile(.05), "p95": d.quantile(.95)}


def main():
    """Fit the local coefficients, bootstrap their intervals and check the corrected NDVI out of sample."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("harmonization"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Fixed seed: the bootstrap and the folds give the same numbers on every run.
    rng = np.random.default_rng(2026)

    df = pd.read_csv(args.pairs).dropna(subset=["red7", "nir7", "red8", "nir8"])
    cols = ["red7", "nir7", "red8", "nir8"]
    df[cols] = df[cols] / 10000                     # exported as integers
    # A "pair" = one Landsat-8 date, its offset to the Landsat-7 date and the path; all pixels of a pair
    # share the same atmosphere, so they are not independent.
    df["pair"] = df.off.astype(str) + "_" + df.date_l8.astype(str) + "_" + df.path.astype(str)
    df["keep"] = ((df.red7 - df.red8).abs() < MAX_DIFF["red"]) & ((df.nir7 - df.nir8).abs() < MAX_DIFF["nir"])
    pairs = df.pair.unique()
    if len(pairs) < 10:
        raise SystemExit(f"Only {len(pairs)} pairs of dates: too few to fit and check.")
    print(f"{len(df)} pixels, {len(pairs)} pairs of dates, "
          f"{(df.invariant == 1).sum()} pseudo-invariant pixels; fit on {df.keep.sum()} pixels")
    fit = df[df.keep]

    # --- Fit per band: local OLS (the one used), local RMA and Roy et al. (2016) side by side ---
    rows, coef = [], {}
    for band in ("red", "nir"):
        x, y = fit[f"{band}7"], fit[f"{band}8"]
        a, b = ols(x, y)
        lo, hi = bootstrap(fit, band, args.bootstrap, rng)
        coef[band] = [round(float(a), 5), round(float(b), 5)]
        rows.append({"band": band, "fit": "local OLS", "intercept": a, "slope": b,
                     "intercept_lo": lo[0], "intercept_hi": hi[0], "slope_lo": lo[1],
                     "slope_hi": hi[1], "r2": np.corrcoef(x, y)[0, 1] ** 2, "n": len(x)})
        a, b = rma(x, y)
        rows.append({"band": band, "fit": "local RMA", "intercept": a, "slope": b})
        rows.append({"band": band, "fit": "Roy et al. (2016) OLS",
                     "intercept": ROY[band][0], "slope": ROY[band][1]})
    pd.DataFrame(rows).round(5).to_csv(args.out / "coefficients.csv", index=False)
    (args.out / "coefficients.json").write_text(json.dumps(
        {**coef, "pixels": len(fit), "pairs_of_dates": int(fit.pair.nunique())}, indent=2))

    # Out-of-sample correction: each fold of pairs is corrected with the other pairs.
    # Each pair of dates goes to one of 10 folds at random; the pixels of a fold are corrected with
    # the coefficients fitted on the other 9 folds, so the check does not reuse the fitted data.
    fold = df.pair.map(dict(zip(rng.permutation(pairs), np.arange(len(pairs)) % 10)))
    for band in ("red", "nir"):
        df[f"{band}_local"] = np.nan
        for k in range(10):
            a, b = ols(*(df.loc[(fold != k) & df.keep, f"{band}{s}"] for s in (7, 8)))
            df.loc[fold == k, f"{band}_local"] = a + b * df.loc[fold == k, f"{band}7"]
        df[f"{band}_roy"] = ROY[band][0] + ROY[band][1] * df[f"{band}7"]
    out = []
    # Checks for all pixels, for the pseudo-invariant ones and for each MapBiomas class with at least
    # 500 pixels: no correction, local correction and Roy et al. (2016).
    for group, d in (("all", df), ("pseudo-invariant", df[df.invariant == 1]),
                     *((f"class {c}", g) for c, g in df.groupby("class") if len(g) >= 500)):
        if len(d):
            for name, s in (("none", "7"), ("local", "_local"), ("Roy", "_roy")):
                out.append({"pixels": group, **check(d, name, d[f"red{s}"], d[f"nir{s}"])})
    out = pd.DataFrame(out).round(4)
    out.to_csv(args.out / "ndvi_check.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False), out.to_string(index=False), sep="\n\n")
    print("\nCopy to the Earth Engine script:\nvar LOCAL = "
          f"{{red: {coef['red']}, nir: {coef['nir']}}};")


if __name__ == "__main__":
    main()
