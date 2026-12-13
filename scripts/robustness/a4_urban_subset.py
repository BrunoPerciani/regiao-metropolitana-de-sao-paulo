"""
A4 - Urban subset: share of urban area (MapBiomas class 24) in each 250 m sample cell.

For each cell of the sample (left, top, right, bottom in EPSG:31983) the share of its area
mapped as urban in the MapBiomas raster of the same year is computed. MapBiomas is kept in
its own grid (WGS 84) and resampled by nearest neighbour onto a 25 m grid aligned with the
250 m cells (10 x 10 sub-pixels per cell), so each cell share is the mean of 100 sub-pixels.

The script writes the sample with a new column urban_share and a before x after table
(all cells x cells with urban_share >= 25%, 50% (main) and 75%). The threshold and spatial
analyses on the subset are run with A2/A3 and --min-urban-share.

Usage (from the repository root):
    python scripts/robustness/a4_urban_subset.py --sample data/sample_2022.csv \
        --lulc data/lulc/mapbiomas_c9_2022.tif --year 2022 --out OUT/A4
Outputs (in --out/<year>/): sample_<year>_urban_share.csv, subset_correlations.csv,
resumo.md, run_info.json
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from common import fint, corr_table, fmt, load_sample, md_table, write_run_info, write_summary

SUB = 10  # sub-pixels per cell side (250 m / 10 = 25 m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--lulc", required=True)
    ap.add_argument("--year", required=True)
    ap.add_argument("--urban-classes", type=int, nargs="+", default=[24])
    ap.add_argument("--shares", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--crs", default="EPSG:31983", help="CRS of the sample coordinates")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out) / str(args.year)
    out.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(args.sample)
    cell = float((s["right"] - s["left"]).median())
    left0, top0 = s["left"].min(), s["top"].max()
    nrow = int(np.rint((top0 - s["bottom"].min()) / cell))
    ncol = int(np.rint((s["right"].max() - left0) / cell))
    sub = cell / SUB
    fine = np.zeros((nrow * SUB, ncol * SUB), dtype="uint8")
    with rasterio.open(args.lulc) as src:
        reproject(rasterio.band(src, 1), fine, dst_transform=from_origin(left0, top0, sub, sub),
                  dst_crs=CRS.from_user_input(args.crs), resampling=Resampling.nearest)
    urb = np.isin(fine, args.urban_classes).reshape(nrow, SUB, ncol, SUB).mean(axis=(1, 3))
    has = (fine > 0).reshape(nrow, SUB, ncol, SUB).mean(axis=(1, 3))

    r = np.rint((top0 - s["top"]) / cell).astype(int)
    c = np.rint((s["left"] - left0) / cell).astype(int)
    s["urban_share"] = urb[r, c]
    s["lulc_coverage"] = has[r, c]
    sp = out / f"sample_{args.year}_urban_share.csv"
    s.to_csv(sp, index=False)

    df = load_sample(sp)
    tabs = [corr_table(df, label="all cells")]
    for t in args.shares:
        tabs.append(corr_table(df[df["urban_share"] >= t], label=f"urban_share >= {t:.0%}"))
    corr = pd.concat(tabs, ignore_index=True)
    corr.to_csv(out / "subset_correlations.csv", index=False, float_format="%.6g")

    write_run_info(out, "A4", {"sample": args.sample, "lulc": args.lulc},
                   {"urban_classes": args.urban_classes, "shares": args.shares,
                    "cell_m": cell, "subpixel_m": sub, "resampling": "nearest"})
    n_by = {t: int((df["urban_share"] >= t).sum()) for t in args.shares}
    write_summary(out, f"A4: recorte urbano (classe {args.urban_classes}), {args.year}", [
        f"- Células com NDVI e DP válidos: {fint(len(df))}; " +
        "; ".join(f"com ≥ {fmt(100 * t, 0)}% urbano: {fint(n)}" for t, n in n_by.items()) + ".",
        f"- Células com cobertura incompleta do MapBiomas (< 100% dos subpixels): {fint(int((s['lulc_coverage'] < 1).sum()))}.",
        "",
        "## Correlações: todas as células × recorte urbano (p ingênuo; classes 47/95)", "",
        md_table(corr), "",
        "Ruptura e autocorrelação no recorte: rodar A2/A3 com --sample desta saída e --min-urban-share.",
    ])
    print((out / "resumo.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
