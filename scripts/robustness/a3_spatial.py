"""
A3 - Spatial autocorrelation: does it change the significance of the NDVI x PD relation?

The sample points are cells of a regular 250 m grid (row_index, col_index), so neighbouring
points are not independent and the naive p-values of r and rho are too small.

1. Moran's I (global) of the OLS residuals of NDVI ~ log(PD), with k-nearest neighbours
   (k = 8, main) and a distance band of 500 m (sensitivity); permutation p-value (esda).
2. Modified t-test (Clifford et al. 1989; Dutilleul et al. 1993) for Pearson r and, on ranks,
   for Spearman rho, overall and per PD class (47/95):
       var(r) ~ sum_k n_k I_x(k) I_y(k) / n^2 , effective N = 1 + 1 / var(r)
       F = (N_eff - 2) r^2 / (1 - r^2) with (1, N_eff - 2) degrees of freedom
   where I(k) is the spatial autocorrelation (Moran-type) of each variable in the distance
   class k and n_k the number of ordered pairs in the class (lag 0 included). Pairs are
   counted exactly for every grid lag with FFT cross-correlations, so no subsampling is used.
   This follows the formulation implemented in SpatialPack::modified.ttest [conferir].
3. Spatial regression of NDVI on log(PD): spatial error and spatial lag models estimated by
   GMM (spreg GM_Error_Het / GM_Lag, k = 8), to compare the slope and its standard error
   with OLS.

Usage (from the repository root):
    python scripts/robustness/a3_spatial.py --sample data/sample_2022.csv --year 2022 --out OUT/A3
Outputs (in --out/<year>/): moran_residuals.csv, modified_ttest.csv, spatial_regression.csv,
correlogram.csv, resumo.md, run_info.json
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import fint, PAPER_THRESHOLDS, corr_table, fmt, load_sample, md_table, pd_classes, write_run_info, write_summary

CELL = 250.0


# ---------------------------------------------------------------- lag sums on the grid
def _xcorr(a, b):
    """sum over all positions of a[p] * b[p + lag], for every 2-D lag (via FFT)."""
    s0 = a.shape[0] * 2 - 1, a.shape[1] * 2 - 1
    fa = np.fft.rfft2(a, s0)
    fb = np.fft.rfft2(b, s0)
    c = np.fft.irfft2(np.conj(fa) * fb, s0)
    return np.fft.fftshift(c, axes=(0, 1))[: s0[0], : s0[1]]


def lag_distances(shape):
    r = np.arange(-(shape[0] - 1), shape[0])
    c = np.arange(-(shape[1] - 1), shape[1])
    # fftshift of an odd-length axis puts lag 0 at the centre
    return np.hypot(*np.meshgrid(r * CELL, c * CELL, indexing="ij"))


def class_autocorr(fields, mask, n_classes):
    """Moran-type autocorrelation of each field per distance class and pair counts.

    fields: list of 2-D arrays (centred values on the grid, 0 outside mask)
    Returns edges, n_k (ordered pairs, lag 0 excluded) and I_k per field.
    """
    m = mask.astype(float)
    pairs = np.rint(_xcorr(m, m))
    dist = lag_distances(mask.shape)
    valid = (pairs > 0) & (dist > 0)
    dmax = dist[valid].max()
    edges = np.linspace(0, dmax, n_classes + 1)
    cls = np.digitize(dist, edges[1:-1])
    n_k = np.array([pairs[valid & (cls == k)].sum() for k in range(n_classes)])
    I = []
    for f in fields:
        var = (f[mask] ** 2).mean()
        prod = _xcorr(f, f)
        I.append(np.array([prod[valid & (cls == k)].sum() / (n_k[k] * var) if n_k[k] else 0.0
                           for k in range(n_classes)]))
    return edges, n_k, I


def modified_ttest(df, shape, value_x, value_y, n_classes):
    rows, cols = df["row_index"].to_numpy() - 1, df["col_index"].to_numpy() - 1
    mask = np.zeros(shape, bool)
    mask[rows, cols] = True
    fx, fy = np.zeros(shape), np.zeros(shape)
    fx[rows, cols] = value_x - value_x.mean()
    fy[rows, cols] = value_y - value_y.mean()
    edges, n_k, (Ix, Iy) = class_autocorr([fx, fy], mask, n_classes)
    n = mask.sum()
    var_r = (n + (n_k * Ix * Iy).sum()) / n ** 2  # lag 0 contributes n (I = 1)
    n_eff = 1 + 1 / var_r
    r = np.corrcoef(value_x, value_y)[0, 1]
    F = (n_eff - 2) * r ** 2 / (1 - r ** 2)
    p = stats.f.sf(F, 1, n_eff - 2) if n_eff > 2 else np.nan
    return r, n_eff, F, p, pd.DataFrame({"d_from": edges[:-1], "d_to": edges[1:], "pairs": n_k,
                                         "I_x": Ix, "I_y": Iy})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--year", required=True)
    ap.add_argument("--log1p", action="store_true")
    ap.add_argument("--min-urban-share", type=float)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--band", type=float, default=500.0, help="distance band (m), sensitivity")
    ap.add_argument("--n-classes", type=int, default=0,
                    help="distance classes for the modified t-test (0 = Sturges rule on N)")
    ap.add_argument("--permutations", type=int, default=999)
    ap.add_argument("--skip-regression", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    label = f"{args.year}" + ("_log1p" if args.log1p else "") + \
            (f"_urban{int(args.min_urban_share * 100)}" if args.min_urban_share is not None else "")
    out = Path(args.out) / label
    out.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(args.sample, usecols=["row_index", "col_index"])
    shape = (int(full["row_index"].max()), int(full["col_index"].max()))
    df = load_sample(args.sample)
    if args.min_urban_share is not None:
        df = df[df["urban_share"] >= args.min_urban_share].reset_index(drop=True)
    x = np.log(df["DP"].to_numpy() + (1.0 if args.log1p else 0.0))
    y = df["NDVI"].to_numpy()
    n_classes = args.n_classes or int(np.ceil(np.log2(len(df)) + 1))

    # 1. Moran's I of OLS residuals
    from esda.moran import Moran
    from libpysal.weights import DistanceBand, KNN
    coords = df[["x", "y"]].to_numpy()
    beta = np.polyfit(x, y, 1)
    resid = y - np.polyval(beta, x)
    w_knn = KNN.from_array(coords, k=args.k)
    w_knn.transform = "r"
    w_band = DistanceBand.from_array(coords, threshold=args.band + 1e-6, binary=True, silence_warnings=True)
    w_band.transform = "r"
    moran_rows = []
    for name, w in ((f"kNN k={args.k}", w_knn), (f"distance {args.band:.0f} m", w_band)):
        for var, v in (("OLS residuals", resid), ("NDVI", y), ("log(DP)", x)):
            m = Moran(v, w, permutations=args.permutations)
            moran_rows.append({"weights": name, "variable": var, "I": m.I, "z_norm": m.z_norm,
                               "p_norm": m.p_norm, "p_perm": m.p_sim})
    moran = pd.DataFrame(moran_rows)
    moran.to_csv(out / "moran_residuals.csv", index=False)

    # 2. modified t-test, overall and per PD class (Pearson on DP; Spearman on ranks)
    from scipy.stats import rankdata
    naive = corr_table(df, PAPER_THRESHOLDS, label=label).set_index("pd_class")
    cls = pd_classes(df["DP"], PAPER_THRESHOLDS)
    rows, cgrams = [], []
    for name in ("all", "low", "medium", "high"):
        g = df if name == "all" else df[cls == name]
        if len(g) < 10:
            continue
        for kind, vx, vy in (("pearson", g["DP"].to_numpy(), g["NDVI"].to_numpy()),
                             ("spearman", rankdata(g["DP"]), rankdata(g["NDVI"]))):
            r, n_eff, F, p, cg = modified_ttest(g, shape, vx, vy, n_classes)
            rows.append({"pd_class": name, "method": kind, "n": len(g), "coef": r,
                         "p_naive": naive.at[name, f"{kind}_p"], "n_eff": n_eff, "F": F, "p_modified": p})
            cg.insert(0, "method", kind); cg.insert(0, "pd_class", name)
            cgrams.append(cg)
    mt = pd.DataFrame(rows)
    mt.to_csv(out / "modified_ttest.csv", index=False, float_format="%.6g")
    pd.concat(cgrams).to_csv(out / "correlogram.csv", index=False, float_format="%.6g")

    # 3. spatial regression (GMM)
    reg = pd.DataFrame()
    if not args.skip_regression:
        import spreg
        Y, X = y.reshape(-1, 1), x.reshape(-1, 1)
        res = [("OLS", spreg.OLS(Y, X, w=w_knn, name_x=["log_dp"])),
               ("Spatial error (GMM, het.)", spreg.GM_Error_Het(Y, X, w=w_knn, name_x=["log_dp"])),
               ("Spatial lag (GMM)", spreg.GM_Lag(Y, X, w=w_knn, name_x=["log_dp"]))]
        reg = pd.DataFrame([{"model": n, "slope_log_dp": float(m.betas[1, 0]),
                             "se": float(np.sqrt(m.vm[1, 1])),
                             "spatial_param": float(m.betas[-1, 0]) if n != "OLS" else np.nan}
                            for n, m in res])
        reg.to_csv(out / "spatial_regression.csv", index=False, float_format="%.6g")

    write_run_info(out, "A3", {"sample": args.sample},
                   {k: v for k, v in vars(args).items() if k not in ("sample", "out")} | {"n_classes_used": n_classes})
    write_summary(out, f"A3: autocorrelação espacial, {label}", [
        f"- N = {fint(len(df))}; x = log(DP{' + 1' if args.log1p else ''}); grade de 250 m; {n_classes} classes de distância no teste t modificado.",
        "",
        "## Moran's I (resíduos do OLS e variáveis)", "", md_table(moran), "",
        "## Teste t modificado (Clifford/Dutilleul): p ingênuo × p corrigido", "",
        "Implementação em Python da formulação do SpatialPack::modified.ttest [conferir contra o R]:"
        " var(r) = Σ_k n_k·I_x(k)·I_y(k) / n², com o lag 0 incluído (n pares, I = 1);"
        " N_eff = 1 + 1/var(r); F = (N_eff − 2)·r²/(1 − r²), gl = (1, N_eff − 2)."
        f" {n_classes} classes de distância de mesma largura (regra de Sturges); pares contados"
        " exatamente por FFT na grade de 250 m. Spearman = mesmo teste sobre os postos.", "",
        md_table(mt), "",
        "## Regressão espacial (inclinação de NDVI sobre log DP)", "",
        md_table(reg) if len(reg) else "não executada (--skip-regression)",
    ])
    print((out / "resumo.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
