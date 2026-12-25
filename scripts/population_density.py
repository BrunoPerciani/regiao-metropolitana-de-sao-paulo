"""
Population density (PD) per census tract, rasterized and sampled on the 250 m grid.

PD = resident population / tract area (ha)

For the 2022 Census, the resident population is variable V0001 ("pessoas") of the IBGE
file "Agregados por setores censitários - básico". Variable V0002 is the number of
households ("domicílios") and must NOT be used: an earlier version of the 2022 layer used
V0002 by mistake (corrected on 10/12/2026, see CHANGELOG.md).

Usage (from the repository root):
    python scripts/population_density.py TRACTS_2022.shp \
        --table data/census/tracts_2022_population.csv \
        --reference ndvi_2022_landsat9.tif --grid data/sample_2022.csv \
        --out results/population_density

Inputs : TRACTS_2022.shp  census-tract polygons of the SPMR (IBGE), with CD_SETOR,
                          in a projected CRS (the papers use EPSG:31983)
         --table          CSV with CD_SETOR, AREA_HEC and V0001 (included in data/census/)
         --reference      optional raster whose extent is used for the 30 m output grid
         --grid           optional CSV with the grid points (left, top) to sample
Outputs: pd_2022_inhab_ha.tif     PD rasterized at 30 m (0 = no data)
         tracts_pd.csv            PD per tract
         sample_pd.csv            PD at each grid point (when --grid is given)
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin, rowcol

# Output grid: 30 m pixels, the same size as the Landsat NDVI used in the papers, so that PD and NDVI
# can be compared pixel by pixel.
CELL = 30.0  # output pixel size in metres


def main():
    # --- 1. Command-line arguments (see the module docstring for an example) ---
    """Read the tract table and polygons, compute PD, rasterize it at 30 m and sample it on the grid."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracts", help="census-tract polygons (shapefile, GeoPackage...)")
    ap.add_argument("--table", default="data/census/tracts_2022_population.csv")
    ap.add_argument("--population-column", default="v0001", help="V0001 = residents (default)")
    ap.add_argument("--reference", help="raster defining the output extent (optional)")
    ap.add_argument("--grid", help="CSV with grid points (left, top) to sample (optional)")
    ap.add_argument("--out", default="results/population_density")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- 2. PD per tract ---
    # CD_SETOR is read as text: the 15-digit IBGE codes would lose leading zeros or precision as numbers.
    # PD (inhabitants per hectare) = residents (V0001 by default) / tract area in hectares (AREA_HEC).
    tab = pd.read_csv(args.table, dtype={"CD_SETOR": str})
    tab["PD"] = tab[args.population_column] / tab["AREA_HEC"]
    tab.to_csv(out / "tracts_pd.csv", index=False)

    # --- 3. Join PD to the tract polygons ---
    # A left join keeps every polygon; tracts with no row in the table get PD = NaN and are reported.
    tracts = gpd.read_file(args.tracts)[["CD_SETOR", "geometry"]]
    tracts["CD_SETOR"] = tracts["CD_SETOR"].astype(str)
    tracts = tracts.merge(tab[["CD_SETOR", "PD"]], on="CD_SETOR", how="left")
    missing = tracts["PD"].isna().sum()
    if missing:
        print(f"Warning: {missing} tracts without population data (left as no data)")

    # --- 4. Output grid ---
    # With --reference the 30 m grid covers the extent of that raster (e.g. the NDVI image), so the PD
    # raster lines up with it; otherwise it covers the bounding box of the tracts.
    if args.reference:
        with rasterio.open(args.reference) as ref:
            left, bottom, right, top = ref.bounds
    else:
        left, bottom, right, top = tracts.total_bounds
    width, height = int(np.ceil((right - left) / CELL)), int(np.ceil((top - bottom) / CELL))
    transform = from_origin(left, top, CELL, CELL)
    # Burn each tract's PD into the pixels whose centre falls inside it. Tracts without PD are skipped,
    # and pixels outside every tract get 0, which is declared as "no data" in the GeoTIFF. Note that a
    # tract with PD = 0 (no residents) also becomes 0 and is therefore read as "no data" later.
    shapes = ((g, float(v)) for g, v in zip(tracts.geometry, tracts["PD"]) if np.isfinite(v))
    pd_arr = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype="float32")
    profile = dict(driver="GTiff", width=width, height=height, count=1, dtype="float32",
                   crs=tracts.crs, transform=transform, nodata=0, compress="deflate")
    with rasterio.open(out / "pd_2022_inhab_ha.tif", "w", **profile) as dst:
        dst.write(pd_arr, 1)

    # Summary for the log: number of tracts, total population and the tertiles of tract PD (the 47/95
    # inhab/ha classes of the published papers came from tertiles like these; see docs/methodology.md).
    print(f"Tracts: {len(tab):,}; total population ({args.population_column}): {tab[args.population_column].sum():,.0f}")
    print(f"Tract PD tertiles: {tab['PD'].quantile([1/3, 2/3]).round(1).tolist()} inhab/ha")

    # --- 5. Optional: sample PD at the grid points used in the papers ---
    # rowcol converts the coordinates (left, top) of each point into the row and column of the raster;
    # points outside the raster stay NaN, and PD = 0 (no data) is also stored as NaN.
    if args.grid:
        g = pd.read_csv(args.grid)
        rows, cols = rowcol(transform, g["left"].to_numpy(), g["top"].to_numpy())
        rows, cols = np.asarray(rows), np.asarray(cols)
        ok = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        val = np.full(len(g), np.nan)
        val[ok] = pd_arr[rows[ok], cols[ok]]
        g["DP"] = np.where(val > 0, val, np.nan)
        g.to_csv(out / "sample_pd.csv", index=False)
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
