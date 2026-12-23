# Phase B: NDVI and land cover from Google Earth Engine

Harmonized Landsat NDVI for three five-year windows (1998–2002, 2008–2012, 2020–2024) and
MapBiomas Collection 11, summarized per cell of the IBGE Statistical Grid.

**Status:** tested with synthetic rasters and with the real IBGE files. On Earth Engine only the
catalogue check (`STEP 0`) has run; it confirmed that MapBiomas Collection 11 is available. There
are no NDVI results yet. The IBGE cells are in [`data/census/grid/`](../../data/census/grid/).

| Order | Where | What to run | Result |
|---|---|---|---|
| 1 | Computer | `prepare_ibge.py` | Grid cells 2010 and 2022 with population, PD, DEGURBA and urban fraction |
| 2 | Earth Engine | `landsat_mapbiomas_export.js`, `STEP = 0` | Scene list, pixel grid and MapBiomas check |
| 3 | Earth Engine | `STEP = 1` | `pairs_l7_l8_2013_2016.csv` |
| 4 | Computer | `fit_harmonization.py` | Local coefficients, to copy to `LOCAL` in the script |
| 5 | Earth Engine | `STEP = 2` with `local`, then `roy` and `none` | NDVI rasters per window |
| 6 | Earth Engine | `STEP = 3` | MapBiomas classes, 1998–2024 |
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
