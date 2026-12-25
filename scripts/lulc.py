"""
Land use and land cover (LULC): MapBiomas Collection 9 regrouped into the five
classes used in the papers (Table 3 of the GEOINFO 2026 paper).

Usage (from the repository root):
    python scripts/lulc.py

Input : data/lulc/mapbiomas_c9_<year>.tif        MapBiomas C9 classification clipped to the SPMR
        data/lulc/mapbiomas_c9_area_<year>.csv   area per MapBiomas class (km2), exported from GEE
Output: results/lulc/lulc_5classes_<year>.tif    reclassified raster (1-5, 0 = outside the SPMR)
        results/lulc/lulc_area_5classes.csv      area (km2 and %) per class and year
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

# Map years used in the papers (one raster and one area table per year in data/lulc/).
YEARS = (2000, 2010, 2022)

# Table 3: original MapBiomas codes -> reclassified value
# value: (class name, MapBiomas codes that go into it). Codes not listed here become 0 and are
# reported as a warning. In this grouping, forest plantation (code 9) is part of "Native
# vegetation"; the journal re-analysis keeps it apart (scripts/robustness/phase_c_transitions.py).
RECLASS = {
    1: ("Native vegetation", list(range(3, 13))),                               # 3-12
    2: ("Agriculture and pasture", list(range(15, 22)) + list(range(36, 42))),  # 15-21; 36-41
    3: ("Urban areas", [24]),
    4: ("Water bodies", [33]),
    5: ("Others", [25, 29, 30, 31, 46, 47, 48]),                                # 25; 29-31; 46-48
}


def main():
    """Reclassify each year's raster into the five classes and sum the area of each class."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/lulc")
    ap.add_argument("--out", default="results/lulc")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Lookup table: position = original MapBiomas code (0-255), content = new class (1-5, 0 if not
    # listed). lut[raw] then reclassifies the whole raster in one step.
    lut = np.zeros(256, dtype=np.uint8)
    code_to_class = {}
    for value, (name, codes) in RECLASS.items():
        for c in codes:
            lut[c] = value
            code_to_class[c] = name

    rows = []
    for year in YEARS:
        # raster
        with rasterio.open(data / f"mapbiomas_c9_{year}.tif") as src:
            raw = src.read(1)
            profile = src.profile
        # Codes present in the raster that the table above does not cover (0 = outside the SPMR).
        unknown = sorted(set(np.unique(raw)) - set(code_to_class) - {0})
        if unknown:
            print(f"Warning: {year} has MapBiomas codes outside Table 3: {unknown}")
        profile.update(dtype="uint8", nodata=0, compress="deflate")
        with rasterio.open(out / f"lulc_5classes_{year}.tif", "w", **profile) as dst:
            dst.write(lut[raw], 1)

        # area table (areas computed by MapBiomas/GEE, in km2)
        # The areas come from the table exported from Google Earth Engine, not from counting pixels of the
        # raster: the raster is in degrees (EPSG:4326), where pixel areas are not constant.
        area = pd.read_csv(data / f"mapbiomas_c9_area_{year}.csv")
        area["lulc_class"] = area["class"].map(code_to_class)
        missing = area[area["lulc_class"].isna()]
        if len(missing):
            print(f"Warning: {year} area table has codes outside Table 3: {missing['class'].tolist()}")
        # Sum the area of the original codes inside each class; share_pct is relative to the total of the
        # five classes.
        g = area.groupby("lulc_class")["area_km2"].sum()
        for value, (name, _) in RECLASS.items():
            rows.append({"year": year, "class_value": value, "lulc_class": name,
                         "area_km2": g.get(name, 0.0), "share_pct": 100 * g.get(name, 0.0) / g.sum()})

    # Save the long table and print a wide version (classes in rows, years in columns).
    table = pd.DataFrame(rows)
    table.to_csv(out / "lulc_area_5classes.csv", index=False, float_format="%.2f")
    wide = table.pivot(index="lulc_class", columns="year", values="area_km2").reindex(
        [n for n, _ in RECLASS.values()])
    print("Area (km2) per LULC class:\n")
    print(wide.to_string(float_format=lambda v: f"{v:,.1f}"))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
