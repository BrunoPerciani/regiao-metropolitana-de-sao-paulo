# Methodology: step by step

This document describes the full processing chain, from the source data to the tables and maps
of the papers. Steps 1 to 4 were done in **QGIS** (the papers report version 3.42); steps 5 to 7
can be reproduced with the Python scripts in [`../scripts`](../scripts).

All layers were brought to **SIRGAS 2000 / UTM zone 23S (EPSG:31983)**, except the MapBiomas
rasters, which are kept in their original WGS 84 (EPSG:4326) grid.

![Methodological workflow](../figures/fig02_methodology.png)

## 1. Study area

- Boundary of the São Paulo Metropolitan Region (SPMR, 39 municipalities) and municipal limits
  from IBGE (vector).
- The boundary is used to clip every dataset.

## 2. NDVI (2000, 2010, 2022)

1. Annual average NDVI composites were obtained from
   [Climate Engine](https://climateengine.org/), which runs on Google Earth Engine:
   Landsat-7 ETM+ for 2000 and 2010, Landsat-9 OLI-2 for 2022 (30 m). NDVI is computed per pixel
   from the near-infrared and red bands:

   NDVI = (NIR − RED) / (NIR + RED)

2. The NDVI tiles downloaded from Climate Engine were mosaicked, reprojected to EPSG:31983 and
   clipped to the SPMR in QGIS.

Using annual averages reduces seasonal effects (phenology, cloud gaps) in the comparison between years.

## 3. Population density (2010, 2022)

1. The census tables (resident population per census tract, IBGE Demographic Census 2010 and 2022)
   were joined to the census-tract polygons by the tract ID.
2. Population density (PD) was computed for each tract in **inhabitants per hectare**:

   PD = Population / Area (ha)

3. The tract layer was rasterized (attribute PD) for cell-based operations.

## 4. Point sampling (250 m grid)

1. A regular grid of points spaced **250 m** apart was created over the SPMR
   (QGIS *Create Grid*, point type).
2. NDVI and PD values were extracted at each point (*Sample Raster Values*) for 2010 and 2022.
   Each point lies at the (`left`, `top`) coordinates written by *Create Grid*.
3. The attribute tables were exported to CSV: [`data/sample_2010.csv`](../data/sample_2010.csv)
   and [`data/sample_2022.csv`](../data/sample_2022.csv) (127,135 points each).

## 5. Correlation by density class → [`scripts/correlation.py`](../scripts/correlation.py)

1. Cleaning: remove missing or infinite values, keep NDVI in [−1, 1], drop PD = 0.
2. PD is split into three classes: **low (< 47)**, **medium (47–95)**, **high (≥ 95 inhab/ha)**.
   47 and 95 are the tertiles (equal-count classes) of census-tract PD in 2022
   (47.3 and 94.7, rounded). They were kept fixed for 2010 so that both years use the same classes.
3. Within each class: Pearson's *r* (linear association) and Spearman's *ρ* (monotonic,
   rank-based association), two-tailed, α = 0.05.
4. An ordinary least squares line is drawn in each scatterplot only as a descriptive trend.

## 6. Bivariate maps → [`scripts/bivariate_maps.py`](../scripts/bivariate_maps.py)

1. NDVI and PD of the 250 m samples are each split into tertiles (low, medium, high) of the
   sampled values of the same year, giving a 3 × 3 bivariate legend.
2. Maps for 2010 and 2022 are drawn from the grid row and column indices.
3. Change map 2010–2022: for each point, the change in percentile rank of NDVI and of PD between
   the two years. Using ranks makes the comparison robust to differences in units or sensors.
   Changes within ±10 percentile points are treated as "stable".
4. The share of points in each of the 9 combinations is saved to
   [`results/bivariate/bivariate_class_shares.csv`](../results/bivariate/bivariate_class_shares.csv).

## 7. Land use and land cover → [`scripts/lulc.py`](../scripts/lulc.py)

1. MapBiomas Collection 9 classification for 2000, 2010 and 2022, clipped to the SPMR in
   Google Earth Engine ([`data/lulc`](../data/lulc)).
2. Original classes regrouped into five classes:

| Original MapBiomas classes | Value | Class |
|---|---|---|
| 3–12 | 1 | Native vegetation |
| 15–21; 36–41 | 2 | Agriculture and pasture |
| 24 | 3 | Urban areas |
| 33 | 4 | Water bodies |
| 25; 29–31; 46–48 | 5 | Others |

## 8. Priority map (2022) → [`scripts/priority_map.py`](../scripts/priority_map.py)

1. NDVI reclassified as low (< 0.3), medium (0.3–0.6) and high (≥ 0.6).
2. PD reclassified with the same classes as step 5 (47 and 95 inhab/ha).
3. Combined code: **Code = 10 × NDVI class + PD class** (11 to 33).
4. Priority assigned by the matrix below, adapted from the Urban Neighborhood Green Index
   (Gupta et al., 2012):

| NDVI \ PD | Low (1) | Medium (2) | High (3) |
|---|---|---|---|
| **Low (1)** | Medium | **High** | **High** |
| **Medium (2)** | Low | Medium | **High** |
| **High (3)** | Low | Low | Medium |

The published map (Figure 6 of the GEOINFO paper) shows the **high-priority** zones
(codes 12, 13 and 23).

The script reproduces the QGIS result closely: with the 2022 rasters, 96.9% of the pixels get
the same code, and the high-priority zones overlap at 97.9% (intersection over union).
The small differences come from resampling the 28.6 m NDVI grid onto the 30 m PD grid.

## Software

QGIS (processing and maps); Python with pandas, NumPy, SciPy, scikit-learn, Matplotlib and
rasterio (statistics, bivariate maps, LULC and priority scripts); Climate Engine and
Google Earth Engine (image composites and MapBiomas data).
