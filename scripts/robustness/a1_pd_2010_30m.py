"""
A1 - Population density (PD) of 2010 rasterized at 30 m and a new 2010 grid sample.

Why: the PD raster used for 2010 in the papers (DP_2010.tif) has ~154 x 98 m pixels, while
2022 is at 30 m. This script rebuilds the 2010 PD with the same choropleth rule used for 2022
(PD of the tract burned into every 30 m pixel whose centre falls in the tract) on the same
30 m grid as the 2022 raster, and re-samples it on the 250 m grid points.

PD (inhab/ha) = resident population / tract area (ha). The 2010 layer stores the PD per tract
in DENS_HAB and the area in AREA_HEC; population = DENS_HAB * AREA_HEC is reported as a check
against the IBGE total for the SPMR.

Usage (from the repository root):
    python scripts/robustness/a1_pd_2010_30m.py TRACTS_2010.shp \
        --reference DP_2022_30m.tif --sample data/sample_2010.csv \
        --old-raster DP_2010.tif --out "OUT/A1"

Outputs (in --out):
    pd_2010_30m_inhab_ha.tif   PD 2010 at 30 m (0 = no data)
    sample_2010_pd30m.csv      the 2010 sample with DP replaced by the 30 m value
                               (old value kept in DP_old) - NDVI is not changed
    comparison_old_new.csv     summary of old vs new PD at the sample points
    correlation_old_new.csv    N, r, rho (naive p) and OLS slope per PD class, old vs new
    resumo.md, run_info.json
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import rowcol

from common import fint, corr_table, fmt, load_sample, md_table, write_run_info, write_summary


def sample_raster(arr, transform, x, y):
    rows, cols = rowcol(transform, x, y)
    rows, cols = np.asarray(rows), np.asarray(cols)
    ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
    val = np.full(len(x), np.nan)
    val[ok] = arr[rows[ok], cols[ok]]
    return val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracts", help="2010 census-tract polygons with DENS_HAB (EPSG:31983)")
    ap.add_argument("--pd-column", default="DENS_HAB")
    ap.add_argument("--area-column", default="AREA_HEC")
    ap.add_argument("--reference", required=True, help="30 m raster that defines the grid (PD 2022)")
    ap.add_argument("--sample", required=True, help="current 2010 sample CSV (left, top, NDVI, DP)")
    ap.add_argument("--old-raster", help="PD 2010 raster used in the papers, for comparison")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tracts = gpd.read_file(args.tracts)
    with rasterio.open(args.reference) as ref:
        profile = ref.profile.copy()
        shape_, transform, crs = (ref.height, ref.width), ref.transform, ref.crs
    if tracts.crs != crs:
        tracts = tracts.to_crs(crs)

    pd_ = tracts[args.pd_column].astype(float)
    pop = (pd_ * tracts[args.area_column].astype(float)).sum()
    shapes = ((g, float(v)) for g, v in zip(tracts.geometry, pd_) if np.isfinite(v) and v > 0)
    arr = rasterize(shapes, out_shape=shape_, transform=transform, fill=0, dtype="float32")
    profile.update(dtype="float32", count=1, nodata=0, compress="deflate")
    with rasterio.open(out / "pd_2010_30m_inhab_ha.tif", "w", **profile) as dst:
        dst.write(arr, 1)

    cell_ha = abs(transform.a * transform.e) / 10_000
    pop_raster = float(arr.astype("float64").sum() * cell_ha)

    s = pd.read_csv(args.sample)
    x, y = s["left"].to_numpy(), s["top"].to_numpy()  # same sampling point as population_density.py
    new = sample_raster(arr, transform, x, y)
    s["DP_old"] = s["DP"]
    s["DP"] = np.where(new > 0, new, np.nan)
    s.to_csv(out / "sample_2010_pd30m.csv", index=False)

    both = s["DP"].notna() & s["DP_old"].notna()
    diff = s.loc[both, "DP"] - s.loc[both, "DP_old"]
    comp = {
        "points_total": len(s),
        "points_new_valid": int(s["DP"].notna().sum()),
        "points_old_valid": int(s["DP_old"].notna().sum()),
        "points_both_valid": int(both.sum()),
        "share_equal_within_0.01": float((diff.abs() < 0.01).mean()) if both.any() else np.nan,
        "median_abs_diff": float(diff.abs().median()) if both.any() else np.nan,
        "tracts": len(tracts),
        "tracts_without_pd": int((~np.isfinite(pd_) | (pd_ <= 0)).sum()),
        "population_from_tracts": float(pop),
        "population_from_raster": pop_raster,
        "points_pd_zero_or_nodata_new": int(s["DP"].isna().sum()),
    }
    if args.old_raster:
        with rasterio.open(args.old_raster) as old:
            comp["old_raster_pixel_size"] = f"{old.res[0]:.2f} x {old.res[1]:.2f}"
    pd.Series(comp).to_csv(out / "comparison_old_new.csv", header=["value"])

    new_path = out / "sample_2010_pd30m.csv"
    old_tab = corr_table(load_sample(args.sample), label="old (DP_2010 ~154x98 m)")
    new_tab = corr_table(load_sample(new_path), label="new (30 m)")
    corr = pd.concat([old_tab, new_tab], ignore_index=True)
    corr.to_csv(out / "correlation_old_new.csv", index=False, float_format="%.6g")

    write_run_info(out, "A1", {"tracts": args.tracts, "reference": args.reference,
                               "sample": args.sample, "old_raster": args.old_raster},
                   {"pd_column": args.pd_column, "area_column": args.area_column,
                    "rule": "choropleth, pixel centre in tract", "sampling_point": "left, top"})
    write_summary(out, "A1: DP 2010 em 30 m e nova amostra", [
        f"- Setores 2010: {fint(comp['tracts'])} ({fint(comp['tracts_without_pd'])} sem DP).",
        f"- População somada dos setores (DENS_HAB × AREA_HEC): {fmt(pop, 0)} hab; "
        f"no raster de 30 m (soma DP × 0,09 ha): {fmt(pop_raster, 0)} hab. Comparar com o total do Censo 2010 da RMSP.",
        f"- Pontos da grade: {fint(comp['points_total'])}; com DP nova válida: {fint(comp['points_new_valid'])};"
        f" com DP antiga válida: {fint(comp['points_old_valid'])}.",
        f"- Pontos com DP igual (±0,01 hab/ha) entre o raster antigo e o novo: "
        f"{fmt(100 * comp['share_equal_within_0.01'], 1)}%; mediana da diferença absoluta: "
        f"{fmt(comp['median_abs_diff'], 2)} hab/ha.",
        f"- Pontos com DP nula ou sem dado na amostra nova: {fint(comp['points_pd_zero_or_nodata_new'])} (excluídos das correlações).",
        "- O NDVI da amostra não foi alterado.",
        "",
        "## Correlações antes × depois (p ingênuo; classes 47/95)",
        "",
        md_table(corr),
    ])
    print((out / "resumo.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
