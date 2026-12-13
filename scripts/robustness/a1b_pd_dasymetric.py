"""
A1 (sensitivity) - Dasymetric population density at 30 m, for 2010 or 2022.

The population of each census tract is spread only over the tract's pixels mapped as urban
(MapBiomas class 24 by default) in the same year, instead of over the whole tract
(choropleth rule used in the papers). Tracts with no urban pixel keep the choropleth value
(PD of the tract in all its pixels); their number and population are reported.

    PD_pixel (inhab/ha) = population of the tract / (urban pixels of the tract x pixel area)

Population per tract, either
  * from the tract layer: --pd-column DENS_HAB --area-column AREA_HEC  (2010 layer), or
  * from a table joined by tract code: --table data/census/tracts_2022_population.csv
    --id-column CD_SETOR --table-pop-column v0001                       (2022, residents)

Usage (from the repository root), e.g. 2010:
    python scripts/robustness/a1b_pd_dasymetric.py TRACTS_2010.shp --year 2010 \
        --pd-column DENS_HAB --area-column AREA_HEC \
        --lulc data/lulc/mapbiomas_c9_2010.tif --reference DP_2022_30m.tif \
        --sample OUT/A1/sample_2010_pd30m.csv --out OUT/A1/dasymetric_2010

Outputs (in --out): pd_<year>_dasymetric_30m.tif, sample_<year>_dasymetric.csv
(DP = dasymetric value, DP_choropleth = value of the input sample), correlation table
choropleth x dasymetric, resumo.md, run_info.json.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import rowcol
from rasterio.warp import Resampling, reproject

from common import fint, corr_table, fmt, load_sample, md_table, write_run_info, write_summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracts")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--pd-column", help="PD per tract in the tract layer (inhab/ha)")
    ap.add_argument("--area-column", default="AREA_HEC", help="tract area (ha), used with --pd-column")
    ap.add_argument("--table", help="CSV with population per tract (alternative to --pd-column)")
    ap.add_argument("--id-column", default="CD_SETOR")
    ap.add_argument("--table-pop-column", default="v0001")
    ap.add_argument("--lulc", required=True, help="MapBiomas raster of the same year")
    ap.add_argument("--urban-classes", type=int, nargs="+", default=[24])
    ap.add_argument("--reference", required=True, help="30 m raster that defines the grid")
    ap.add_argument("--sample", required=True, help="sample CSV (left, top, NDVI, DP choropleth)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with rasterio.open(args.reference) as ref:
        profile = ref.profile.copy()
        shp, transform, crs = (ref.height, ref.width), ref.transform, ref.crs
    cell_ha = abs(transform.a * transform.e) / 10_000

    tracts = gpd.read_file(args.tracts)
    if tracts.crs != crs:
        tracts = tracts.to_crs(crs)
    if args.table:
        tab = pd.read_csv(args.table, dtype={args.id_column: str})
        tracts[args.id_column] = tracts[args.id_column].astype(str)
        tracts = tracts.merge(tab[[args.id_column, args.table_pop_column]], on=args.id_column, how="left")
        pop = tracts[args.table_pop_column].astype(float).to_numpy()
    elif args.pd_column:
        pop = (tracts[args.pd_column].astype(float) * tracts[args.area_column].astype(float)).to_numpy()
    else:
        ap.error("give --pd-column or --table")
    pop = np.where(np.isfinite(pop) & (pop > 0), pop, 0.0)

    # tract index per pixel (1..n; 0 = outside every tract)
    idx = rasterize(((g, i + 1) for i, g in enumerate(tracts.geometry)), out_shape=shp,
                    transform=transform, fill=0, dtype="int32")
    # LULC on the same grid (nearest neighbour: class codes)
    lulc = np.zeros(shp, dtype="uint8")
    with rasterio.open(args.lulc) as src:
        reproject(rasterio.band(src, 1), lulc, dst_transform=transform, dst_crs=crs,
                  resampling=Resampling.nearest)
    urban = np.isin(lulc, args.urban_classes) & (idx > 0)

    n = len(tracts) + 1
    n_all = np.bincount(idx.ravel(), minlength=n)
    n_urb = np.bincount(idx[urban], minlength=n)
    pop1 = np.concatenate([[0.0], pop])
    dens_urb = np.divide(pop1, n_urb * cell_ha, out=np.zeros(n), where=n_urb > 0)
    dens_all = np.divide(pop1, n_all * cell_ha, out=np.zeros(n), where=n_all > 0)
    no_urban = (n_urb == 0) & (pop1 > 0)
    no_urban[0] = False
    arr = np.where(urban, dens_urb[idx], 0.0)
    fallback = no_urban[idx]
    arr = np.where(fallback, dens_all[idx], arr).astype("float32")

    profile.update(dtype="float32", count=1, nodata=0, compress="deflate")
    with rasterio.open(out / f"pd_{args.year}_dasymetric_30m.tif", "w", **profile) as dst:
        dst.write(arr, 1)

    s = pd.read_csv(args.sample)
    rows, cols = rowcol(transform, s["left"].to_numpy(), s["top"].to_numpy())
    rows, cols = np.asarray(rows), np.asarray(cols)
    ok = (rows >= 0) & (rows < shp[0]) & (cols >= 0) & (cols < shp[1])
    val = np.full(len(s), np.nan)
    val[ok] = arr[rows[ok], cols[ok]]
    s["DP_choropleth"] = s["DP"]
    s["DP"] = np.where(val > 0, val, np.nan)
    sp = out / f"sample_{args.year}_dasymetric.csv"
    s.to_csv(sp, index=False)

    corr = pd.concat([corr_table(load_sample(args.sample), label="choropleth"),
                      corr_table(load_sample(sp), label="dasymetric")], ignore_index=True)
    corr.to_csv(out / "correlation_choropleth_dasymetric.csv", index=False, float_format="%.6g")

    pop_raster = float(arr.astype("float64").sum() * cell_ha)
    pop_unplaced = float(pop1[(n_all == 0) & (pop1 > 0)].sum())
    write_run_info(out, f"A1-dasymetric-{args.year}",
                   {"tracts": args.tracts, "table": args.table, "lulc": args.lulc,
                    "reference": args.reference, "sample": args.sample},
                   {"urban_classes": args.urban_classes, "pd_column": args.pd_column,
                    "table_pop_column": args.table_pop_column, "fallback": "choropleth"})
    write_summary(out, f"A1 (sensibilidade): DP dasimétrica {args.year}", [
        f"- População dos setores: {fmt(pop.sum(), 0)} hab; no raster dasimétrico: {fmt(pop_raster, 0)} hab"
        f" (diferença = setores menores que um pixel: {fmt(pop_unplaced, 0)} hab sem pixel).",
        f"- Classes urbanas do MapBiomas: {args.urban_classes}.",
        f"- Setores com população e sem pixel urbano (mantida a DP coroplética): {fint(int(no_urban.sum()))},"
        f" com {fmt(pop1[no_urban].sum(), 0)} hab.",
        f"- Pontos da amostra com DP dasimétrica nula (fora da classe urbana): {fint(int(s['DP'].isna().sum()))}.",
        "",
        "## Correlações coroplética × dasimétrica (p ingênuo; classes 47/95)",
        "",
        md_table(corr),
    ])
    print((out / "resumo.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
