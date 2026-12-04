# Data samples

`sample_2010.csv` and `sample_2022.csv` are the point samples used in the correlation
analysis of the paper. Each file has **127,135 points** from a regular **250 m grid** over the
São Paulo Metropolitan Region (SPMR), created in QGIS (*Create Grid*) and filled with the raster
values of average NDVI and population density (*Sample Raster Values*).

- Coordinate reference system: **SIRGAS 2000 / UTM zone 23S (EPSG:31983)**, units in metres.
- License: CC BY 4.0 (see [`../LICENSE-DATA.md`](../LICENSE-DATA.md)).

## Columns

| Column | Description |
|---|---|
| `fid`, `id` | Feature identifiers from QGIS |
| `left`, `top`, `right`, `bottom` | Extent coordinates of the 250 m grid cell (EPSG:31983), as written by QGIS *Create Grid* |
| `row_index`, `col_index` | Row and column of the cell in the grid (used to rebuild maps) |
| `NDVI` | Annual average NDVI (Landsat-7 ETM+ for 2010, Landsat-9 OLI-2 for 2022, via Climate Engine) |
| `DP` | Population density in **inhabitants per hectare** (IBGE census tract population / tract area). *DP* is the Portuguese abbreviation (*densidade populacional*) |

Empty cells mean no value at that point (for example, outside populated census tracts).

## Cleaning applied by the scripts

`scripts/correlation.py` keeps only points with:

1. both `NDVI` and `DP` present and finite;
2. `NDVI` between −1 and 1;
3. `DP` greater than 0.

After cleaning, 116,640 points remain for 2010 and 112,471 for 2022.

## Not included

The full rasters (NDVI, LULC, population density) and census-tract shapefiles are not stored
here because of their size. They can be obtained from the original sources:

- NDVI: [Climate Engine](https://climateengine.org/) (Landsat annual composites)
- Census tracts and population: [IBGE](https://www.ibge.gov.br/)
- Land use and land cover: [MapBiomas](https://brasil.mapbiomas.org/) Collection 9
