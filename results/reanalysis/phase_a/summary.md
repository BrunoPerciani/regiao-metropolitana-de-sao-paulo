# Phase A: NDVI × population density on the IBGE Statistical Grid (version of 24/12/2026)

The main analysis follows Bruno's decisions of 24/12/2026:
- **PD classes:** 20.7 and 158.9 inhab/ha, the breakpoints common to 2010 and 2022 (step 5);
- **urban mask:** MapBiomas class 24 in both years;
- **sensitivity:** the IBGE Urbanized Areas in 2022 and the classes 47/95 of the published papers.

The run is reproduced by `notebooks/phase_a/00` to `07`. In the p-values, "naive" treats the cells as independent and "corrected" (Dutilleul) accounts for spatial autocorrelation. Steps 5, 6 and 7 have their own summaries (`summary_A5.md`, `summary_A6.md`).

## Base
- **Rules:**
  - cells that are 200 m in both censuses;
  - at least 50% of the cell in class 24 of the year;
  - population > 0;
  - at least 50% valid stable pixels;
  - NDVI = `ndvi_mean_stable`.

| | 2010 | 2022 |
|---|---:|---:|
| Cells | 41,317 | 43,471 |
| Population in the cells | 18,311,135 | 19,876,084 |
| Median PD (inhab/ha) | 95.75 | 98.00 |
| Mean NDVI | 0.307 | 0.309 |
| Cells per class (< 20.7 / 20.7–158.9 / ≥ 158.9) | 6,518 / 24,586 / 10,213 | 6,426 / 25,846 / 11,199 |

- **Urban cells with no population (left out):** 4,888 in 2010 and 6,071 in 2022, with mean NDVI 0.360 and 0.368.
- **Agreement of the masks in 2022:** class 24 and the IBGE Urbanized Areas (≥ 50%) agree on 92.6% of the 200 m cells: 46,937 cells are urban in both, 3,088 only in MapBiomas and 7,261 only in IBGE.

## Correlations and Dutilleul test (classes 20.7/158.9)

| Year | Class | N | r | ρ | corrected p (r) | Effective N |
|---|---|---:|---:|---:|---:|---:|
| 2010 | all | 41,317 | −0.438 | −0.472 | 1.6 × 10⁻¹⁴ | 279 |
| 2010 | < 20.7 | 6,518 | +0.014 | +0.025 | 0.58 | 1,519 |
| 2010 | 20.7–158.9 | 24,586 | −0.384 | −0.364 | 8.0 × 10⁻¹⁴ | 352 |
| 2010 | ≥ 158.9 | 10,213 | −0.074 | −0.089 | 0.013 | 1,111 |
| 2022 | all | 43,471 | −0.416 | −0.467 | 2.4 × 10⁻¹³ | 286 |
| 2022 | < 20.7 | 6,426 | +0.009 | +0.013 | 0.62 | 3,381 |
| 2022 | 20.7–158.9 | 25,846 | −0.402 | −0.386 | 1.3 × 10⁻¹⁵ | 364 |
| 2022 | ≥ 158.9 | 11,199 | −0.005 | −0.019 | 0.86 | 1,454 |

- **Where the relation is:**
  - the negative relation is in the intermediate range;
  - below 20.7 inhab/ha there is no relation in either year;
  - above 158.9 inhab/ha the relation is weak in 2010 (r = −0.07, p = 0.013) and absent in 2022.
  - This held out of sample (step 5): with the breakpoints estimated in half of the blocks and the correlations in the other half, the median r is ≈ 0.00 in the low class, −0.37/−0.39 in the medium class and −0.08/−0.01 in the high class.
- **Caveat:** the classes come from the same NDVI × PD data. The split-sample check confirms the design of the classes, but it is not independent evidence of cause.
- **2010 vs 2022:** with the same mask, r is −0.438 and −0.416, and the breakpoints do not differ between the years (step 5). There is no basis to say that the relation intensified.
- **DEGURBA:** in the urban centre (30), r = −0.383 (2010) and −0.360 (2022), corrected p < 0.001. In the rural strata 11 and 12 the correlation is not significant.
- **Sensitivity with 47/95:** the three classes are negative and weak, with r from −0.09 to −0.19, all significant after the correction. The limits 47/95 cut through the middle of the range where the relation happens.

## Thresholds (A2)
- **Test of a change of slope:** sup-Wald, with the p-value from a wild bootstrap by blocks (B = 999).
  - 2010: max |t| = 50.7, p = 0.001.
  - 2022: max |t| = 49.3, p = 0.001.
  - With half and double the block size the p-value is the same.
- **Blocks:** the range of the residual autocorrelation, 15.8 km in 2010 and 14.8 km in 2022 (36 and 41 blocks, Webb weights).
- **Breakpoints per year, 95% block CI (inhab/ha):**
  - 2 breakpoints:
    - 2010: 21.8 (16.3–34.4) and 168.6 (132.7–225.7);
    - 2022: 20.3 (16.4–34.7) and 155.8 (138.8–192.9);
    - the CIs contain the adopted classes (20.7 and 158.9) and contain neither 47 nor 95.
  - 1 breakpoint: 15.6 (11.3–26.1) in 2010 and 13.8 (11.0–19.2) in 2022.
- **Breakpoints common to both years (step 5):** 20.7 (16.5–34.0) and 158.9 (132.6–202.8). The differences between years are not significant: 1st breakpoint −1.5 (−8.0 to 2.9); 2nd −13.5 (−44.2 to 6.7).
- **Number of breakpoints:** the ordinary BIC and block cross-validation choose 2. The BIC with effective N (246 and 287) chooses 1.
  - In the block resamples, 2 breakpoints beat 1 in cross-validation in 99.5% (2010) and 100% (2022) of cases.
  - The gain in prediction is small: 0.6% and 1.5% of the mean squared error.
- **GAM:**
  - significant negative slope between ~9 and ~316 inhab/ha (2010) and between ~6 and ~185 inhab/ha (2022);
  - steepest near 84 and 79 inhab/ha;
  - smooth curve, with no step.
- **Scale:** at 1 km the breakpoints are unstable: 8.1/42.4 in 2010 and 26.1/126.9 in 2022, with very wide CIs. The pair holds at 200 m, and the MAUP is a limitation.

## Autocorrelation (A3)
- **Moran:** Moran's I of the OLS residuals, k = 8: 0.60 (2010) and 0.54 (2022), p = 0.001.
- **Slope of NDVI on log(PD):**

| Model | 2010 | 2022 |
|---|---:|---:|
| OLS | −0.040 | −0.045 |
| Spatial error | −0.027 (λ = 0.85) | −0.029 (λ = 0.83) |
| Spatial lag | −0.026 (ρ = 0.49) | −0.028 (ρ = 0.60) |

- The slope stays negative, with a CI far from zero, but at about 2/3 of the OLS value.

## 2022 priority map, three-level matrix of the published papers (NDVI low < 0.3)

The new matrix with priority 4 is in step 7 (`summary_A6.md`).

| Class | 20.7/158.9 (adopted) | 47/95 (sensitivity) |
|---|---|---|
| High PD | 11,199 cells; 448.0 km²; 10,763,018 inhab (54.2%) | 22,346; 893.8 km²; 16,333,680 (82.2%) |
| Medium PD | 25,846; 1,033.8 km²; 8,884,719 (44.7%) | 9,023; 360.9 km²; 2,559,535 (12.9%) |
| Low PD | 6,426; 257.0 km²; 228,347 (1.1%) | 12,102; 484.1 km²; 982,869 (4.9%) |
| High PD and low NDVI | 9,190; 367.6 km²; 8,828,710 | 17,179; 687.2 km²; 12,865,700 |
| Priority 3 of the three-level matrix | 25,170; 1,006.8 km²; 16,284,997 | 26,655; 1,066.2 km²; 17,584,298 |

- With the new classes, the high class has half the area.
- Priority 3 barely changes, because in that matrix medium PD with low NDVI is also 3.
- With the IBGE mask, the numbers of the adopted pair are almost the same (448.2 km² in high PD and 1,006.5 km² in priority 3).

## Sensitivity (`A4_sensitivity.csv`)
- **Urban cut-off:** with 25%, r is −0.50 (2010) and −0.48 (2022); with 75%, −0.39 and −0.36.
- **Other variants:** 75% valid pixels, NDVI with land-use change, dry-season NDVI and single-year NDVI change r by at most 0.01 and the breakpoints by less than 1 inhab/ha.
- **IBGE mask in 2022:** N = 47,024, r = −0.498. The 1st breakpoint drops to 4.8 inhab/ha, and the BIC with effective N chooses 0 breakpoints. The difference from 2010 comes from the change of mask.
- **1 km (preliminary):** r = −0.54 (2010) and −0.57 (2022).
