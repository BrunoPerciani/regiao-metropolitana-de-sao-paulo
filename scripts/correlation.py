"""
NDVI x population density (PD) correlation, stratified by PD class.

Reproduces Table 5 and Figure 5 of the GEOINFO 2026 paper
"Analysis of Population Density and Vegetation in the Sao Paulo Metropolitan Region".

Usage (from the repository root):
    python scripts/correlation.py
    python scripts/correlation.py --data data --out results/correlation

Input : data/sample_2010.csv and data/sample_2022.csv (columns NDVI and DP, DP in inhab/ha)
Output: results/correlation/correlation_summary.csv  (Pearson r / Spearman rho per class and year)
        results/correlation/ndvi_pd_scatter.png      (scatterplots, 2010 top row, 2022 bottom row)
"""
import argparse
from pathlib import Path

import matplotlib
# Non-interactive backend: the figure is written to a file, no window is opened.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

# Census years analysed; one sample file per year (data/sample_<year>.csv).
YEARS = (2010, 2022)

# PD classes (inhab/ha). 47 and 95 are the tertiles (equal-count classes) of
# census-tract PD in 2022 (47.3 and 94.7, rounded), kept fixed for 2010.
# Each entry is (label, rule). The rule is a function that takes the table and returns
# True for the rows (grid points) in that class.
CLASSES = [
    ("Low (PD < 47)", lambda d: d["DP"] < 47),
    ("Medium (47 ≤ PD < 95)", lambda d: (d["DP"] >= 47) & (d["DP"] < 95)),
    ("High (PD ≥ 95)", lambda d: d["DP"] >= 95),
]


def load_sample(path):
    """Read a sample CSV and apply the paper's cleaning rules."""
    d = pd.read_csv(path, usecols=["NDVI", "DP"])
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["NDVI", "DP"])
    d = d[(d["NDVI"] >= -1) & (d["NDVI"] <= 1)]  # valid NDVI range
    d = d[d["DP"] > 0]                           # drop PD = 0 (unpopulated cells)
    return d


def main():
    """Compute the correlations per PD class and year, save the table and draw the 2 x 3 scatterplots."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with sample_2010.csv and sample_2022.csv")
    ap.add_argument("--out", default="results/correlation", help="output folder")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # One row of the summary table per (year, PD class); one panel of the figure per (year, PD class).
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True, constrained_layout=True)

    for i, year in enumerate(YEARS):
        data = load_sample(Path(args.data) / f"sample_{year}.csv")
        # Keep only the points of this PD class.
        for j, (name, mask) in enumerate(CLASSES):
            g = data[mask(data)]
            # Pearson r measures a linear association; Spearman rho uses ranks and also captures monotonic,
            # non-linear associations. Both p-values assume independent points, which spatial autocorrelation
            # violates (the journal re-analysis corrects this; see results/reanalysis/phase_a/).
            r_p, p_p = pearsonr(g["DP"], g["NDVI"])
            r_s, p_s = spearmanr(g["DP"], g["NDVI"])
            # OLS line: descriptive, non-causal trend within the class
            X = g["DP"].to_numpy().reshape(-1, 1)
            model = LinearRegression().fit(X, g["NDVI"].to_numpy())
            rows.append({"year": year, "pd_class": name, "n": len(g),
                         "pearson_r": r_p, "pearson_p": p_p,
                         "spearman_rho": r_s, "spearman_p": p_s,
                         "ols_slope_ndvi_per_inhab_ha": model.coef_[0],
                         "ols_intercept": model.intercept_})
            # 200 evenly spaced PD values to draw the fitted line across the class range.
            xs = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)

            # Panel for this year (row i) and class (column j). rasterized=True stores the many points as an
            # image inside the PNG, which keeps the file small.
            ax = axes[i, j]
            ax.scatter(g["DP"], g["NDVI"], s=4, alpha=0.35, color="teal",
                       edgecolors="none", rasterized=True, label="Sample points")
            ax.plot(xs, model.predict(xs), color="black", lw=2,
                    label=f"Linear trend (r = {r_p:.2f})")
            ax.set_title(f"{year} – {name}\nN = {len(g):,}")
            ax.set_ylim(-1, 1)
            ax.grid(alpha=0.3)
            ax.legend(loc="lower left")
            if i == 1:
                ax.set_xlabel("Population density (inhab/ha)")
            if j == 0:
                ax.set_ylabel("NDVI")

    fig.suptitle("NDVI × population density by density class")
    fig.savefig(out / "ndvi_pd_scatter.png", dpi=200)

    # Save the table (6 significant digits) and print it to the screen.
    table = pd.DataFrame(rows)
    table.to_csv(out / "correlation_summary.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 140):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    print(f"\nSaved: {out / 'correlation_summary.csv'} and {out / 'ndvi_pd_scatter.png'}")


if __name__ == "__main__":
    main()
