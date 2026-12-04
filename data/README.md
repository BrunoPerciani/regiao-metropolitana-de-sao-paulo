# Data

## Point samples (correlation and bivariate analysis)

`sample_2010.csv` and `sample_2022.csv` are the point samples used in the correlation
analysis of the paper. Each file has **127,135 points** from a regular **250 m grid** over the
São Paulo Metropolitan Region (SPMR), created in QGIS (*Create Grid*) and filled with the raster
values of average NDVI and population density (*Sample Raster Values*).

- Coordinate reference system: **SIRGAS 2000 / UTM zone 23S (EPSG:31983)**, units in metres.
- License: CC BY 4.0 (see [`../LICENSE-DATA.md`](../LICENSE-DATA.md)).

### Columns

| Column | Description |
|---|---|
| `fid`, `id` | Feature identifiers from QGIS |
| `left`, `top`, `right`, `bottom` | Coordinates written by QGIS *Create Grid* (EPSG:31983). The sampled point is at (`left`, `top`) |
| `row_index`, `col_index` | Row and column of the cell in the grid (used to rebuild maps) |
| `NDVI` | Annual average NDVI (Landsat-7 ETM+ for 2010, Landsat-9 OLI-2 for 2022, via Climate Engine) |
| `DP` | Population density in **inhabitants per hectare** (IBGE census tract population / tract area). *DP* is the Portuguese abbreviation (*densidade populacional*) |

Empty cells mean no value at that point (for example, outside populated census tracts).

### Cleaning applied by the scripts

`scripts/correlation.py` keeps only points with:

1. both `NDVI` and `DP` present and finite;
2. `NDVI` between −1 and 1;
3. `DP` greater than 0.

After cleaning, 116,640 points remain for 2010 and 112,471 for 2022.

## Land use and land cover (`lulc/`)

| File | Content |
|---|---|
| `mapbiomas_c9_<year>.tif` | MapBiomas Collection 9 classification (original class codes), clipped to the SPMR, WGS 84 (EPSG:4326), ~30 m |
| `mapbiomas_c9_area_<year>.csv` | Area (km²) of each MapBiomas class inside the SPMR, exported from Google Earth Engine |

These are MapBiomas data, covered by MapBiomas' own open license and terms of use (not by this
repository's license). Cite the MapBiomas Project, Collection 9, when reusing them.
`scripts/lulc.py` regroups them into the five classes of the papers.

## Full rasters

The full-resolution rasters (NDVI 2000/2010/2022, population density 2010/2022 and the 2022
priority map) are too large for the repository; see the README section "Full rasters".
The original sources are:

- NDVI: [Climate Engine](https://climateengine.org/) (Landsat annual composites)
- Census tracts and population: [IBGE](https://www.ibge.gov.br/)
- Land use and land cover: [MapBiomas](https://brasil.mapbiomas.org/) Collection 9
