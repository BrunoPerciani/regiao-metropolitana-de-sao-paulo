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

## 3. Population density (2010, 2022) → [`scripts/population_density.py`](../scripts/population_density.py)

1. The census tables (resident population per census tract, IBGE Demographic Census 2010 and 2022)
   were joined to the census-tract polygons by the tract ID. For 2022 the population is variable
   **V0001** (residents) of the IBGE file *Agregados por setores censitários – básico*;
   V0002 is the number of households and must not be used (see [`CHANGELOG.md`](../CHANGELOG.md)).
   The 2022 tract table is in [`data/census/`](../data/census).
2. Population density (PD) was computed for each tract in **inhabitants per hectare**:

   PD = Population / Area (ha)

3. The tract layer was rasterized (attribute PD) for cell-based operations: 30 m for 2022.
   The 2010 layer was rasterized with cells of about 154 × 98 m.
4. Check: the 2022 tracts of the SPMR add up to 20,731,920 residents.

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
   The same limits are used for both years. They are consistent with the densities reported for
   suburban (up to about 100 inhab/ha) and urban fabrics (Pozzi & Small, 2002).
   Origin: they were first computed as the tertiles of census-tract PD in 2022 (47.3 and 94.7)
   when that layer still used households; with residents, the tertiles would be 110.8 and 227.0.
   The limits were kept to preserve comparability with the earlier results.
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

The published maps show the **high-priority** zones (codes 12, 13 and 23):
about **1,067 km²** in 2022 with the updated population density (SBSR 2027, Figure 5).

With the data-v1.1 rasters, the script reproduces the priority raster of the SBSR 2027 paper:
every pixel that has a code in both gets the same code; the script assigns a code to 3,680 more
pixels (0.05%) at the edge of the NDVI data, 13 of them high priority. The GEOINFO 2026 map (Figure 6) was made with the earlier
2022 population density layer (data-v1.0).

## 9. Re-analysis for the journal version (in progress) → [`scripts/gee/`](../scripts/gee)

Steps 1–8 describe the published papers. For the journal version the method is being revised
(population on the IBGE Statistical Grid, harmonized NDVI, MapBiomas Collection 11, urban mask from
the IBGE Urbanized Areas). Phase B, the data extraction, was run on 23 December 2026:

1. **NDVI.** Landsat-5, 7, 8 and 9 Collection 2 surface reflectance in Google Earth Engine, five-year windows 1998–2002,
   2008–2012 and 2020–2024 (centred on 2000, 2010 and 2022). Landsat-5/7 red and NIR are
   harmonized to Landsat-8/9 with coefficients fitted locally on Landsat-7 × Landsat-8 pairs 8 days
   apart on the same path/row, 2013–2016 (OLS; red −0.00139 + 0.94126x, NIR −0.00172 + 1.03858x;
   [`coefficients.csv`](../results/reanalysis/phase_b/harmonization/coefficients.csv)).
   Versions without correction and with the Roy et al. (2016) coefficients are kept for comparison.
   The same coefficients are applied to Landsat-5 TM. A Landsat-5 × Landsat-7 test (pairs 8 days
   apart) showed that, after harmonization, TM reads forest 0.032–0.036 lower than ETM+ and urban
   land 0.007–0.008 higher; Landsat-5 was kept and this difference is reported as a limitation.
2. **Land cover.** MapBiomas Collection 11, 1998–2024; transitions 2000–2010 and 2010–2022 in
   [`transitions.csv`](../results/reanalysis/phase_b/transitions.csv).
3. **Table per grid cell.** For each IBGE cell ([`data/census/grid/`](../data/census/grid)) and
   window: mean NDVI without water pixels, share of valid pixels, land-cover fractions and change
   flag. Cells with fewer than 50% valid pixels are flagged for exclusion (2.3% of the cells, almost
   all water). Checks in [`checks.json`](../results/reanalysis/phase_b/checks.json).

Details and the run log: [`scripts/gee/README.md`](../scripts/gee/README.md).

**Phase A (analyses on the grid), run on 24 December 2026** →
[`scripts/robustness/`](../scripts/robustness) and [`notebooks/phase_a/`](../notebooks/phase_a).
Input: `cells_long.parquet` (release data-v2.0). Base: 200 m cells that are at least 50% urban
(MapBiomas class 24, in both years), with population and at least 50% valid stable pixels.
**Density classes:** < 20.7, 20.7–158.9 and ≥ 158.9 inhab/ha, the breaks estimated on the grid that
are common to 2010 and 2022 (notebook `05_choice_of_classes`). They replace the 47/95 limits used in the GEOINFO 2026 and
SBSR 2027 papers (steps 5–8 above, release data-v1.1), which do not appear as breaks in the grid
data. The IBGE Urbanized Areas mask (2022) and the 47/95 classes are kept as sensitivity tests.
The fixed urban area used in the land-cover change analyses (Phase C) is the IBGE Urbanized Areas
of 2022; the correlations use MapBiomas class 24.
The steps are correlations by density class, tertile and DEGURBA stratum, with
p-values corrected for spatial autocorrelation (Dutilleul); a search for thresholds (segmented
regression with block bootstrap, GAM); Moran's I of the residuals and spatial error and lag
models; and sensitivity tests (urban cut-off, valid pixels, NDVI variant, mask source, 1 km).
Results and open points: [`results/reanalysis/phase_a/summary.md`](../results/reanalysis/phase_a/summary.md)
and [`summary_A5.md`](../results/reanalysis/phase_a/summary_A5.md). Validated by the author on
30 December 2026.

**Phase A, steps 6 and 7 (cuts and 2022 priority map)** → notebooks
[`06_city_and_countryside`](../notebooks/phase_a/06_city_and_countryside.ipynb) and
[`07_priority_map_2022`](../notebooks/phase_a/07_priority_map_2022.ipynb). The same method is run
on 200 m cells in three cuts: the whole SPMR, the urban area (at least 50% of the cell in MapBiomas
class 24 of the year) and the land outside it. The 2022 priority map adds a fourth level, Priority 4
(PD ≥ 158.9 inhab/ha and NDVI < 0.3); NDVI 0.2 and PD tertiles are sensitivity tests. Results by
municipality (share of area and population in priority) and a robustness map:
[`summary_A6.md`](../results/reanalysis/phase_a/summary_A6.md). `scripts/priority_map.py` stays as
used in the published papers (47/95, three levels).

**Phase A, step 8 (income of Priority 4 and favelas), 30 December 2026; validated** → notebook
[`08_priority4_income`](../notebooks/phase_a/08_priority4_income.ipynb),
[`scripts/robustness/priority_income.py`](../scripts/robustness/priority_income.py) and
[`priority_favelas.py`](../scripts/robustness/priority_favelas.py). Priority 4 is split by income,
with no new level. Each 200 m cell takes the 2022 census tract that covers most of its area and
that tract's median income of the householders (IBGE, V06006; the mean V06004 and an area-weighted
link are tests). "Priority 4, low income" is the lower third of the urban cells, weighted by
population (R$ 1,800); the median and the lower quartile are tests. Limitation: this is the income
of the householder, summarised by census tract, not the income of the whole family. The favelas and
urban communities of the 2022 Census (IBGE) are then crossed with the classified cells (area of
favela per cell, measured in the equal-area projection of the grid); they do not change any
classification. Data sources in [`data/README.md`](../data/README.md); results in
[`summary_A8.md`](../results/reanalysis/phase_a/summary_A8.md).

**Phase C, step 1 (land-cover transitions), run on 24 December 2026** →
[`scripts/robustness/phase_c_*.py`](../scripts/robustness) and
[`notebooks/phase_c/`](../notebooks/phase_c). MapBiomas Collection 11 regrouped into six classes
(natural vegetation, forest plantation, farming, urban area, water, other non-vegetated), crossed pixel
by pixel for 2000–2010 and 2010–2022 over the whole SPMR (7,946.92 km²): transition matrices, gains,
losses and swaps, intensity analysis, trajectories 2000–2010–2022, results per municipality and a
Sankey diagram. Forest plantation is kept apart from native vegetation, which the published papers grouped
together. Results and cautions (MapBiomas mosaic class 21, back-and-forth changes):
[`results/reanalysis/phase_c/summary_C1.md`](../results/reanalysis/phase_c/summary_C1.md).
Validated by the author on 30 December 2026. Limitation: natural vegetation lost 307 km² net from
2000 to 2022 in Collection 11, the only collection used; the value depends on the MapBiomas
collection (a test with Collection 9, not in this repository, gave −10.4 km²).

**Phase C, steps 2 and 3 (NDVI change and hot spots), 24 December 2026; validated on 30 December** →
notebooks [`02_ndvi_change`](../notebooks/phase_c/02_ndvi_change.ipynb) and
[`03_loss_hotspots`](../notebooks/phase_c/03_loss_hotspots.ipynb). C2 compares the harmonized mean
NDVI of the 5-year windows at 30 m and counts only changes larger than the greater of 2σ of
pseudo-invariant pixels and 0.03 (±0.109 for 2010–2022, ±0.145 for 2000–2022); water pixels in either
year are left out. Results are given for the whole SPMR, the IBGE Urbanized Area 2022 and the land
outside it: [`summary_C2.md`](../results/reanalysis/phase_c/summary_C2.md). C3 applies Getis-Ord
Gi\* to the mean NDVI change of the 200 m cells (1 km neighbourhood, two-sided test at 5% with FDR
correction). The main result is the core of loss hot spots common to every neighbourhood radius
from 400 m to 3 km (`C3_common_core.csv`); the 1 km radius is reported beside it. Shares are of the
valid area (7,672.3 km² in the SPMR), not of the whole 7,946.95 km². A kernel density of the losses
(2 km radius) is only a visual complement:
[`summary_C3.md`](../results/reanalysis/phase_c/summary_C3.md).

**Reading for urban management** → notebook
[`04_planning_view`](../notebooks/phase_c/04_planning_view.ipynb). It arranges C1, C2 and the 2022
priority map by the questions of a planner (priority × NDVI change, what was behind the loss, results
per municipality), with no new method, data or threshold:
[`summary_planning.md`](../results/reanalysis/phase_c/summary_planning.md).

## Software

QGIS (processing and maps); Python with pandas, NumPy, SciPy, scikit-learn, Matplotlib and
rasterio (statistics, bivariate maps, LULC and priority scripts); Climate Engine and
Google Earth Engine (image composites and MapBiomas data).
