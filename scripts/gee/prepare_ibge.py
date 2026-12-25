"""
IBGE layers of the SPMR on the Statistical Grid (2010 and 2022 Censuses).

Downloads the public IBGE files, keeps the cells that intersect the 39 municipalities and
writes one row per cell with the population, PD, municipality, DEGURBA class and the fraction
of the cell inside the IBGE Urbanized Areas.

Usage:
    python scripts/gee/prepare_ibge.py --cache ibge_downloads --out ibge_rmsp

Outputs (in --out):
    cells_2010.parquet, cells_2022.parquet   cell polygons (IBGE Albers) and attributes
    cells_2010.csv, cells_2022.csv           same attributes, no geometry
    municipalities_2022.gpkg                 the 39 municipalities
    urban_mask_2019.gpkg, urban_mask_2022.gpkg   dense + sparse urbanized areas
    totals.json                              checks: population, area, number of cells

Notes
- The population field is POP in the 2010 grid and TOTAL in the 2022 grid.
- "Loteamento vazio" (empty subdivision) is a separate density class in the Urbanized Areas
  and is not part of the mask (dense + sparse).
- frac_spmr is the fraction of the cell inside the SPMR, so border cells can be filtered.
"""
import argparse
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.transform
import shapely

# --- Sources: public IBGE files (geoftp). Each one is downloaded once into --cache. ---
GEOFTP = "https://geoftp.ibge.gov.br"
GRID = f"{GEOFTP}/recortes_para_fins_estatisticos/grade_estatistica"
TYPOLOGY = f"{GEOFTP}/organizacao_do_territorio/tipologias_do_territorio"
URBAN = f"{TYPOLOGY}/areas_urbanizadas_do_brasil/2022/Shapefile"
# The Statistical Grid is distributed in tiles (grade_idNN.zip); these four cover the SPMR.
TILES = (25, 26, 35, 36)          # the SPMR falls on the corner of these four tiles
FILES = {
    "municipalities.zip": f"{GEOFTP}/organizacao_do_territorio/malhas_territoriais/"
                          "malhas_municipais/municipio_2022/UFs/SP/SP_Municipios_2022.zip",
    "urban_2019.zip": f"{URBAN}/AreasUrbanizadas_2019_Brasil_Revisado.zip",
    "urban_2022.zip": f"{URBAN}/AreasUrbanizadas2022_Brasil.zip",
    "degurba_2010.zip": f"{TYPOLOGY}/DEGURBA/2010/Grids_1km_BR_2010.zip",
    "degurba_2022.zip": f"{TYPOLOGY}/DEGURBA/2022/Grids_1km_BR_2022.zip",
    **{f"grid_2010_{t}.zip": f"{GRID}/censo_2010/grade_id{t}.zip" for t in TILES},
    **{f"grid_2022_{t}.zip": f"{GRID}/censo_2022/grade_estatistica/grade_id{t}.zip" for t in TILES},
}
# Name of the resident-population field in each grid year (renamed to "pop" below).
POPULATION = {2010: "POP", 2022: "TOTAL"}
# Projection of the grid (IBGE, Notas metodológicas da Grade Estatística 2022)
ALBERS = ("+proj=aea +lat_0=-12 +lon_0=-54 +lat_1=-2 +lat_2=-22 +x_0=5000000 +y_0=10000000 "
          "+ellps=GRS80 +towgs84=0,0,0 +units=m +no_defs")
# IBGE codes of the 39 municipalities of the São Paulo Metropolitan Region (SPMR).
SPMR = """3503901 3505708 3506607 3509007 3509205 3510609 3513009 3513801 3515004 3515103 3515707
3516309 3516408 3518305 3518800 3522208 3522505 3523107 3525003 3526209 3528502 3529401 3530607
3534401 3539103 3539806 3543303 3544103 3545001 3546801 3547304 3547809 3548708 3548807 3549953
3550308 3552502 3552809 3556453""".split()


def fetch(cache):
    """Download each file once and unzip it in its own folder."""
    folders = {}
    for name, url in FILES.items():
        target, folder = cache / name, cache / Path(name).stem
        for attempt in range(5):
            if folder.exists():
                break
            try:
                if not target.exists():
                    part = target.with_suffix(".part")
                    # Download to a ".part" file and rename only when complete, so that an interrupted
                    # download is never mistaken for a finished one (the same is done with ".tmp" below).
                    urllib.request.urlretrieve(url, part)
                    part.rename(target)
                with zipfile.ZipFile(target) as z:
                    tmp = folder.with_suffix(".tmp")
                    z.extractall(tmp)
                tmp.rename(folder)
            except (OSError, zipfile.BadZipFile):      # the IBGE server resets connections
                target.unlink(missing_ok=True)
                time.sleep(2 * (attempt + 1))
        if not folder.exists():
            raise SystemExit(f"Could not download {url}")
        folders[Path(name).stem] = folder
    return folders


def read(folder, bbox=None):
    """Read the shapefile inside an unzipped folder; bbox limits the reading to the SPMR area."""
    return gpd.read_file(next(folder.rglob("*.shp")), bbox=bbox)


def fraction_inside(cells, polygons, name):
    """Fraction of each cell covered by the polygons (union, so overlaps count once)."""
    # Exact method: for each cell, sum the area of its intersection with the polygons and divide
    # by the cell area. Cells fully inside a polygon piece take the fast path (whole cell area).
    area = polygons.union_all()
    # Cut into 5 km tiles, so that each cell is compared with a small piece of the polygons.
    x0, y0, x1, y1 = area.bounds
    x, y = np.meshgrid(np.arange(x0 // 5000 * 5000, x1, 5000), np.arange(y0 // 5000 * 5000, y1, 5000))
    tiles = shapely.box(x.ravel(), y.ravel(), x.ravel() + 5000, y.ravel() + 5000)
    shapely.prepare(area)
    tiles = tiles[shapely.intersects(area, tiles)]
    parts = shapely.get_parts(shapely.intersection(area, tiles))
    parts = parts[shapely.get_dimensions(parts) == 2]
    shapely.prepare(parts)
    # STRtree finds, for every cell, the polygon pieces it touches (pairs i = cell, j = piece).
    geoms = cells.geometry.values.to_numpy()
    i, j = shapely.STRtree(parts).query(geoms, predicate="intersects")
    overlap = shapely.area(geoms[i])
    partial = ~shapely.contains(parts[j], geoms[i])
    overlap[partial] = shapely.area(shapely.intersection(geoms[i[partial]], parts[j[partial]]))
    # Add the overlaps of each cell; the fraction is clipped to 0-1 against rounding errors.
    total = np.bincount(i, weights=overlap, minlength=len(cells))
    cells[name] = (total / cells.area.values).clip(0, 1).round(4)


def main():
    """Build the cell tables of 2010 and 2022 and the IBGE masks; write totals.json with checks."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("ibge_downloads"))
    ap.add_argument("--out", type=Path, default=Path("ibge_rmsp"))
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    src = fetch(args.cache)

    # --- 1. Municipalities of the SPMR (2022 territorial grid) ---
    # The GeoPackage keeps the original IBGE CRS; the analysis below uses the grid's Albers projection,
    # whose units are metres, so areas come out in m2.
    mun = read(src["municipalities"])
    mun = mun[mun.CD_MUN.isin(SPMR)][["CD_MUN", "NM_MUN", "AREA_KM2", "geometry"]]
    assert len(mun) == 39
    bbox = tuple(mun.total_bounds)
    mun.to_file(args.out / "municipalities_2022.gpkg", driver="GPKG")
    mun = mun.to_crs(ALBERS)
    totals = {"area_rmsp_km2": round(mun.area.sum() / 1e6, 2)}

    # --- 2. IBGE Urbanized Areas (2019 and 2022) ---
    # Only the "dense" and "sparse" (pouco densa) classes form the urban mask. make_valid() repairs
    # invalid polygons before clipping them to the SPMR.
    urban = {}
    for year in (2019, 2022):
        u = read(src[f"urban_{year}"], bbox)
        u["geometry"] = u.make_valid()
        u = gpd.clip(u[u.Densidade.isin(["Densa", "Pouco densa"])].to_crs(ALBERS), mun)
        # Clipping can return collections with stray lines: keep every polygon part.
        u = u.explode(index_parts=False)
        u = u[u.geom_type == "Polygon"]
        u.drop(columns="fid").to_file(args.out / f"urban_mask_{year}.gpkg", driver="GPKG")
        urban[year] = u
        totals[f"urban_mask_{year}_km2"] = round(u.union_all().area / 1e6, 2)

    # --- 3. Statistical Grid cells, one year at a time ---
    # The tiles mix 200 m cells (urban areas) and 1 km cells (rural areas); the size is read from
    # the ID (IDs of 1 km cells start with "1KM").
    for year, field in POPULATION.items():
        g = pd.concat([read(src[f"grid_{year}_{t}"], bbox) for t in TILES], ignore_index=True)
        g = g[["ID_UNICO", field, "geometry"]].rename(columns={field: "pop"}).to_crs(ALBERS)
        # Vertices rounded to the metre: the cells are exact squares in the grid projection.
        g["geometry"] = shapely.set_precision(g.geometry.values, 1)
        g["cell_size_m"] = np.where(g.ID_UNICO.str.startswith("1KM"), 1000, 200)
        assert g.ID_UNICO.is_unique and np.allclose(g.area, g.cell_size_m ** 2)
        # Keep only the cells that touch the SPMR (fraction > 0); border cells keep their fraction.
        fraction_inside(g, mun, "frac_spmr")
        g = g[g.frac_spmr > 0].reset_index(drop=True)
        g["pop"] = g["pop"].astype(int)
        # PD in inhabitants per hectare: a 200 m cell has 4 ha and a 1 km cell 100 ha.
        g["pd_inhab_ha"] = g["pop"] / (g.cell_size_m ** 2 / 1e4)

        # Municipality of the cell centre (border cells with the centre outside: nearest one)
        c = gpd.GeoDataFrame(geometry=g.centroid, crs=ALBERS)
        g["CD_MUN"] = None
        for code, polygon in zip(mun.CD_MUN, mun.geometry):
            shapely.prepare(polygon)
            g.loc[shapely.contains_xy(polygon, c.geometry.x, c.geometry.y), "CD_MUN"] = code
        centre_inside = g.CD_MUN.notna()
        out = c[~centre_inside].sjoin_nearest(mun[["CD_MUN", "geometry"]])
        g.loc[~centre_inside, "CD_MUN"] = out.groupby(level=0).CD_MUN.first()
        # DEGURBA level-2 class (IBGE 1 km raster) read at the centre of each cell; 0 where the raster
        # has no data.
        with rasterio.open(next(src[f"degurba_{year}"].glob("CLASSE_L2_*.tif"))) as d:
            row, col = rasterio.transform.rowcol(d.transform, c.geometry.x, c.geometry.y)
            cls = d.read(1)[np.asarray(row), np.asarray(col)]
            g["degurba_class"] = np.where(cls == d.nodata, 0, cls).astype(int)
        for u_year, u in urban.items():
            fraction_inside(g, u, f"frac_urbanized_area_{u_year}")

        g.to_parquet(args.out / f"cells_{year}.parquet")
        g.drop(columns="geometry").to_csv(args.out / f"cells_{year}.csv", index=False)
        # Checks for totals.json: number of cells by size, inhabited cells, population of all the cells
        # that touch the SPMR and of those whose centre is inside it, and cells by DEGURBA class.
        inside = g[centre_inside]
        size = g.cell_size_m.value_counts()
        totals[str(year)] = {
            "cells_200m": int(size[200]), "cells_1km": int(size[1000]),
            "cells_inhabited": int((g["pop"] > 0).sum()),
            "population_cells_touching": int(g["pop"].sum()),
            "population_cells_centre_inside": int(inside["pop"].sum()),
            "cells_by_degurba": {int(k): int(v) for k, v in
                                 g.degurba_class.value_counts().sort_index().items()},
            "urban_cells_200m_ge50pct": int(((g.frac_urbanized_area_2022 >= .5)
                                             & (g.cell_size_m == 200)).sum()),
        }
    # --- 4. Cells present in both grids (200 m), used for the 2010-2022 comparison ---
    a, b = (pd.read_csv(args.out / f"cells_{y}.csv") for y in POPULATION)
    both = a.merge(b, on="ID_UNICO", suffixes=("_10", "_22"))
    both = both[both.cell_size_m_10 == 200]
    totals["cells_200m_in_both"] = len(both)
    totals["cells_200m_inhabited_in_both"] = int(((both.pop_10 > 0) & (both.pop_22 > 0)).sum())
    (args.out / "totals.json").write_text(json.dumps(totals, indent=2, ensure_ascii=False))
    print(json.dumps(totals, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
