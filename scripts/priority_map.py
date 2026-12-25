"""
Priority map for green urban infrastructure (NDVI x population density).

Reclassifies NDVI and population density (PD) rasters into three classes each,
combines them into a code (Code = 10 x NDVI class + PD class) and assigns a
priority level with the matrix adapted from the Urban Neighborhood Green Index
(Gupta et al., 2012), as in Table 4 of the GEOINFO 2026 paper.

Usage (from the repository root):
    python scripts/priority_map.py ndvi_2022_landsat9.tif pd_2022_inhab_ha.tif --out results/priority

Inputs : NDVI raster (continuous, -1..1) and PD raster (inhab/ha), any CRS.
         The NDVI raster is resampled (nearest neighbour) onto the PD grid.
         The rasters used in the paper are published with the repository release
         (see README, "Full rasters").
Outputs: priority_code.tif   code 11..33 (0 = no data)
         priority_level.tif  1 = low, 2 = medium, 3 = high priority (0 = no data)
         priority_summary.csv  pixel count and area per code and per priority level
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

# NDVI classes: low < 0.3, medium 0.3-0.6, high >= 0.6
# Class limits. np.digitize puts a value equal to a limit in the upper class (e.g. NDVI 0.3 is
# "medium"); see classify() below.
NDVI_BREAKS = (0.3, 0.6)
# PD classes (inhab/ha): low < 47, medium 47-95, high >= 95
PD_BREAKS = (47, 95)

# Priority matrix (Table 4): rows = NDVI class, columns = PD class
#                 PD low  PD medium  PD high
# How to read a code: the tens digit is the NDVI class, the units digit the PD class. Example:
# code 13 = NDVI low (1) and PD high (3) -> high priority (3), the most densely populated places
# with the least vegetation.
PRIORITY = {11: 2, 12: 3, 13: 3,   # NDVI low
            21: 1, 22: 2, 23: 3,   # NDVI medium
            31: 1, 32: 1, 33: 2}   # NDVI high
LEVEL_NAME = {1: "Low priority", 2: "Medium priority", 3: "High priority"}


def classify(a, breaks):
    """1/2/3 classes for finite values, 0 elsewhere."""
    # np.digitize returns 0, 1 or 2 depending on how many limits the value reaches; +1 gives classes
    # 1, 2, 3. NaN (no data) becomes 0 in the next line.
    c = np.digitize(a, breaks) + 1
    return np.where(np.isfinite(a), c, 0).astype(np.uint8)


def main():
    """Reclassify NDVI and PD, build the code and priority rasters, and summarise the areas."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ndvi", help="NDVI raster (GeoTIFF)")
    ap.add_argument("pd", help="population density raster, inhab/ha (GeoTIFF)")
    ap.add_argument("--out", default="results/priority", help="output folder")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- 1. Read PD; its grid (size, position, CRS) is the reference for all outputs ---
    # Masked (no-data) pixels become NaN so that they fall into class 0.
    with rasterio.open(args.pd) as src:
        pd_arr = src.read(1, masked=True).astype("float32").filled(np.nan)
        profile, transform, crs = src.profile, src.transform, src.crs
    pd_arr[pd_arr <= 0] = np.nan  # PD = 0: unpopulated, excluded as in the paper

    # --- 2. Bring NDVI onto the PD grid ---
    # reproject() copies each NDVI value to the PD pixel it falls in (nearest neighbour, no averaging),
    # reprojecting if the two rasters use different CRSs. Values outside -1..1 are invalid and dropped.
    ndvi = np.full(pd_arr.shape, np.nan, dtype="float32")
    with rasterio.open(args.ndvi) as src:
        reproject(src.read(1, masked=True).astype("float32").filled(np.nan), ndvi,
                  src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                  resampling=Resampling.nearest)
    ndvi[(ndvi < -1) | (ndvi > 1)] = np.nan

    # --- 3. Classes, code and priority level ---
    # A pixel gets a code only if both NDVI and PD are valid. The lookup table (lut) turns each code
    # (11..33) into its priority level (1..3) in one step for the whole raster; 0 stays 0.
    n_cls, p_cls = classify(ndvi, NDVI_BREAKS), classify(pd_arr, PD_BREAKS)
    valid = (n_cls > 0) & (p_cls > 0)
    code = np.where(valid, n_cls.astype(np.uint8) * 10 + p_cls, 0).astype(np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    for k, v in PRIORITY.items():
        lut[k] = v
    level = lut[code]

    # --- 4. Write the two rasters (same grid as the PD input, 0 = no data) ---
    profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
    for name, arr in (("priority_code.tif", code), ("priority_level.tif", level)):
        with rasterio.open(out / name, "w", **profile) as dst:
            dst.write(arr, 1)

    # --- 5. Area per code and per priority level ---
    # Pixel area = width x height of a pixel (from the transform), in m2, / 10,000 = ha. It is only
    # meaningful in a projected CRS (metres); in a geographic CRS (degrees) the area is left as NaN.
    px_area_ha = abs(transform.a * transform.e) / 10_000 if crs and crs.is_projected else np.nan
    rows = []
    for k in sorted(PRIORITY):
        n = int((code == k).sum())
        rows.append({"code": k, "ndvi_class": k // 10, "pd_class": k % 10,
                     "priority": LEVEL_NAME[PRIORITY[k]], "pixels": n, "area_ha": n * px_area_ha})
    table = pd.DataFrame(rows)
    by_level = table.groupby("priority", sort=False)[["pixels", "area_ha"]].sum().reset_index()
    by_level["share_pct"] = 100 * by_level["pixels"] / by_level["pixels"].sum()
    table.to_csv(out / "priority_summary.csv", index=False, float_format="%.2f")
    print(table.to_string(index=False))
    print()
    print(by_level.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
