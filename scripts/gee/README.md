# Phase B: NDVI and land cover from Google Earth Engine

Harmonized Landsat NDVI for three five-year windows (1998–2002, 2008–2012, 2020–2024) and
MapBiomas Collection 11, summarized per cell of the IBGE Statistical Grid.

**Status (23 Dec 2026):** scene list, Landsat-7 × Landsat-8 pairs, MapBiomas and the NDVI of 2000
and 2010 with `none` and `roy` have been exported. The main NDVI (`local`) of the three
windows has been exported too. The IBGE cells are in [`data/census/grid/`](../../data/census/grid/).

| Order | Where | What to run | Result |
|---|---|---|---|
| 1 | Computer | `prepare_ibge.py` | Grid cells 2010 and 2022 with population, PD, DEGURBA and urban fraction |
| 2 | Earth Engine | `landsat_mapbiomas_export.js`, `STEP = 0` | Scene list, pixel grid and MapBiomas check |
| 3 | Earth Engine | `STEP = 1` | `pairs_l7_l8_8days_2013_2016.csv` |
| 4 | Computer | `fit_harmonization.py` | Local coefficients, to copy to `LOCAL` in the script |
| 5 | Earth Engine | `STEP = 2` with `local`, then `roy` and `none` | NDVI rasters per window |
| 6 | Earth Engine | `STEP = 3` | MapBiomas classes, 1998–2024 |
| test | Earth Engine | `STEP = 5` | `pairs_l5_l7_8days.csv`, to check TM against ETM+ |
| test | Earth Engine | `test_l7_only.js` | `test_l7_only_by_class.csv`: window NDVI with and without Landsat-5 |
| 7 | Computer | `build_cell_table.py` | Table per cell and transition matrices |

Exports are started in the **Tasks** tab of the Code Editor and saved to the Google Drive folder
`GEE_RMSP_FaseB`. Nothing has to be uploaded to Earth Engine.

```
pip install -r requirements.txt -r requirements-gee.txt
python scripts/gee/prepare_ibge.py --cache ibge_downloads --out ibge_rmsp
python scripts/gee/fit_harmonization.py pairs_l7_l8_8days_2013_2016.csv --out harmonization
python scripts/gee/build_cell_table.py --gee gee_exports --ibge ibge_rmsp --out phase_b
```

NDVI bands are integers: divide by 10,000. No data is −32768. In the cell table, water pixels (MapBiomas
water classes in the map year) are left out of the NDVI and count as not valid; `frac_agua` keeps
their share.

## Run log (Earth Engine, 23 Dec 2026)

| Export | Step and setting | Result |
|---|---|---|
| `scenes.csv` | 0 | 2,118 scenes, no duplicates; 2012 has Landsat-7 only |
| `pairs_l7_l8_2013_2016.csv` | 4 (then numbered 1) | 114,920 pixels, 92 pairs of dates; design discarded |
| `ndvi_W2000_none.tif`, `ndvi_W2010_none.tif` | 2, `none` | Done |
| `ndvi_W2000_roy.tif`, `ndvi_W2010_roy.tif` | 2, `roy` | Done |
| `ndvi_W2000_local.tif`, `ndvi_W2010_local.tif`, `ndvi_W2022_local.tif` | 2, `local` | Done |
| `mapbiomas_c11_1998_2024.tif` | 3 | Done |
| `pairs_l7_l8_8days_2013_2016.csv` | 1 (then numbered 4, exported as `test_pairs_8days_2013_2016.csv`) | 111,629 pixels, 179 pairs of dates |
| `pairs_l5_l7_8days.csv` | 5 | 125,035 pixels, 232 pairs of dates |
| `test_l7_only_by_class.csv` | `test_l7_only.js` | Done |

- The NDVI rasters of this run hold 0, not −32768, outside the clipped area, because `clip` came after
  `unmask`. `build_cell_table.py` discards those pixels, and the script now exports them as no data.
- The first NDVI exports failed with "Expected a homogeneous image collection". The NDVI band is
  now cast with `toFloat()`; the method did not change.

## Harmonization of Landsat-5/7 to Landsat-8/9

The first design used pairs up to one day apart. They exist only where paths 218 and 219 overlap:
9.9% of the area, in the east, with 0.6% of urban pixels. Their coefficients raised the NDVI of
urban land by 0.08. They were replaced by pairs 8 days apart on the same path/row, which cover the
whole region (24% of urban pixels).

OLI = intercept + slope × ETM+, ordinary least squares: red −0.00139 + 0.94126x; NIR −0.00172 +
1.03858x. Mean NDVI difference (Landsat-7 minus Landsat-8) in the 8-day pairs, outside the
fitting sample:

| Class | No correction | Roy et al. (2016) | One-day pairs | 8-day pairs (adopted) |
|---|---:|---:|---:|---:|
| Urban (24) | −0.037 | +0.013 | +0.078 | +0.010 |
| Forest (3) | −0.030 | −0.050 | −0.017 | −0.005 |

Limits: in 2016 the forest difference is −0.034 when that year is left out of the fit, driven by a
few Landsat-7 dates; water is distorted by any correction; the same coefficients are applied to
Landsat-5, which reads vegetation lower than Landsat-7 (next section).

## Landsat-5 against Landsat-7

Mean NDVI difference (Landsat-5 minus Landsat-7) in same path/row pairs 8 days apart, after the
harmonization and without the 7.0% of discrepant pixels:

| Class | 1999–2002 | 2008–2011 |
|---|---:|---:|
| Forest (3) | −0.032 | −0.036 |
| Silviculture (9) | −0.027 | −0.026 |
| Pasture (15) | −0.012 | −0.021 |
| Mosaic of uses (21) | −0.016 | −0.021 |
| Urban (24) | +0.007 | +0.008 |

Mean NDVI of the pixels whose class did not change in 1998–2024, with and without Landsat-5 (the
2020–2024 window uses Landsat-8/9 in both cases):

| Class | 2000, L5+L7 | 2000, L7 | 2010, L5+L7 | 2010, L7 | 2022 |
|---|---:|---:|---:|---:|---:|
| Forest (3) | 0.810 | 0.821 | 0.832 | 0.844 | 0.840 |
| Silviculture (9) | 0.844 | 0.856 | 0.866 | 0.878 | 0.863 |
| Pasture (15) | 0.618 | 0.617 | 0.650 | 0.655 | 0.636 |
| Mosaic of uses (21) | 0.640 | 0.640 | 0.680 | 0.688 | 0.696 |
| Urban (24) | 0.286 | 0.279 | 0.291 | 0.291 | 0.284 |

Landsat-5 is kept. Leaving it out changes these means by up to 0.012, loses 1998 and leaves 2008–2012
with scan-line gaps in every image. It accounts for about 0.011 of the 0.031 rise of forest NDVI from
2000 to 2022 and for none of the rise from 2000 to 2010, whose cause was not identified. The
effect per cell was not tested.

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
