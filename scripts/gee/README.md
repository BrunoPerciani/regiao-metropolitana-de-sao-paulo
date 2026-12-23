# Phase B: NDVI and land cover from Google Earth Engine

Harmonized Landsat NDVI for three five-year windows (1998–2002, 2008–2012, 2020–2024) and
MapBiomas Collection 11, summarized per cell of the IBGE Statistical Grid.

**Status (23 Dec 2026):** scene list, Landsat-7 × Landsat-8 pairs, MapBiomas and the NDVI of 2000
and 2010 with `none` and `roy` have been exported. The main NDVI (`local`) has not: the one-day
pairs do not cover the urban area (see the run log), so the harmonization is under review. The IBGE cells are in [`data/census/grid/`](../../data/census/grid/).

| Order | Where | What to run | Result |
|---|---|---|---|
| 1 | Computer | `prepare_ibge.py` | Grid cells 2010 and 2022 with population, PD, DEGURBA and urban fraction |
| 2 | Earth Engine | `landsat_mapbiomas_export.js`, `STEP = 0` | Scene list, pixel grid and MapBiomas check |
| 3 | Earth Engine | `STEP = 1` | `pairs_l7_l8_2013_2016.csv` |
| 4 | Computer | `fit_harmonization.py` | Local coefficients, to copy to `LOCAL` in the script |
| 5 | Earth Engine | `STEP = 2` with `local`, then `roy` and `none` | NDVI rasters per window |
| 6 | Earth Engine | `STEP = 3` | MapBiomas classes, 1998–2024 |
| test | Earth Engine | `STEP = 4` | Exploratory pairs 8 days apart, not the adopted method |
| 7 | Computer | `build_cell_table.py` | Table per cell and transition matrices |

Exports are started in the **Tasks** tab of the Code Editor and saved to the Google Drive folder
`GEE_RMSP_FaseB`. Nothing has to be uploaded to Earth Engine.

```
pip install -r requirements.txt -r requirements-gee.txt
python scripts/gee/prepare_ibge.py --cache ibge_downloads --out ibge_rmsp
python scripts/gee/fit_harmonization.py pairs_l7_l8_2013_2016.csv --out harmonization
python scripts/gee/build_cell_table.py --gee gee_exports --ibge ibge_rmsp --out phase_b
```

NDVI bands are integers: divide by 10,000. No data is −32768.

## Run log (Earth Engine, 23 Dec 2026)

| Export | Step and setting | Result |
|---|---|---|
| `scenes.csv` | 0 | 2,118 scenes, no duplicates; 2012 has Landsat-7 only |
| `pairs_l7_l8_2013_2016.csv` | 1 | 114,920 pixels, 92 pairs of dates |
| `ndvi_W2000_none.tif`, `ndvi_W2010_none.tif` | 2, `none` | Done |
| `ndvi_W2000_roy.tif`, `ndvi_W2010_roy.tif` | 2, `roy` | Done |
| `mapbiomas_c11_1998_2024.tif` | 3 | Done |
| `test_pairs_8days_2013_2016.csv` | 4 | Exploratory test |

- The first NDVI exports failed with "Expected a homogeneous image collection". The NDVI band is
  now cast with `toFloat()`; the method did not change.
- Pairs up to one day apart exist only where paths 218 and 219 overlap: 9.9% of the area, in the
  east. Only 0.6% of the sampled pixels are urban.

## Checks on the IBGE layers (SPMR)

| Check | Value |
|---|---:|
| Area of the 39 municipalities (IBGE 2022) | 7,946.95 km² |
| Urbanized Areas, dense + sparse, 2019 (revised) / 2022 | 2,161.72 / 2,227.41 km² |
| 200 m cells, 2010 / 2022 | 132,685 / 140,651 |
| 1 km cells, 2010 / 2022 | 2,884 / 2,558 |
| 200 m cells inhabited in both censuses | 57,948 |
| Population of the cells with centre in the SPMR, 2010 / 2022 | 19,197,288 / 20,719,588 |

The 2010 grid holds fewer people than the census: IBGE states that records without location are
not represented in it, and that part of the 2010 population was allocated by disaggregation
instead of address (IBGE 2016, *Grade Estatística*).
