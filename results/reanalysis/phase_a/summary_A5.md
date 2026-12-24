# Phase A, step 5: choice of the PD classes from the breakpoints (24/12/2026)

Notebook `notebooks/phase_a/05_choice_of_classes.ipynb`. **Decision of Bruno (24/12/2026):** classes 20.7/158.9 and the class 24 mask in both years. The CIs are from a bootstrap by blocks of 16 km (36–37 blocks, B = 999). The stability check uses B = 199.

## 1. Common vs separate breakpoints (joint model 2010 + 2022)

| 2022 mask | Common breakpoints (inhab/ha) | 2010 separate | 2022 separate | Difference 2022 − 2010 (95% CI) |
|---|---|---|---|---|
| Class 24 (same as 2010) | **20.7 (16.5–34.0) and 158.9 (132.6–202.8)** | 21.8 and 169.3 | 20.3 and 155.8 | 1st: −1.5 (−8.0 to 2.9); 2nd: −13.5 (−44.2 to 6.7) |
| IBGE | 6.5 (4.9–9.7) and 147.0 (118.2–171.3) | 21.8 and 169.3 | 4.8 and 146.7 | 1st: −17.0 (−28.8 to −11.4); 2nd: −22.7 (−61.2 to −2.5) |

- **With the same mask in both years:**
  - the CIs of the differences contain zero, so the breakpoints of 2010 and 2022 do not differ;
  - the naive F test agrees: p = 0.079;
  - one common pair, ≈ 21/159 inhab/ha, serves both years.
- **With the IBGE mask in 2022:**
  - the breakpoints differ, mainly the 1st (4.8 against 21.8);
  - this difference comes from the change of mask, not from a change between the years.

## 2. Stability: do 2 breakpoints beat 1 in block cross-validation?

| Dataset | N | 2 breakpoints (95% CI) | Share of resamples with 2 > 1 | Median MSE gain |
|---|---:|---|---:|---:|
| 2010, 200 m | 41,317 | 21.8 (16.4–33.5) / 168.6 (131.2–223.0) | 99.5% | 0.6% |
| 2022 class 24, 200 m | 43,471 | 20.3 (16.3–34.0) / 155.8 (129.8–188.2) | 100% | 1.5% |
| 2022 IBGE, 200 m | 47,024 | 4.8 (4.0–6.2) / 146.9 (124.6–185.7) | 100% | 2.1% |
| 2010, 1 km | 1,786 | 8.1 (1.0–49.1) / 42.4 (12.2–280.8) | 59% | 0.1% |
| 2022 class 24, 1 km | 1,905 | 26.1 (15.0–33.4) / 126.9 (38.9–237.0) | 67% | 0.3% |
| 2022 IBGE, 1 km | 1,929 | 9.6 (5.1–28.2) / 159.2 (108.6–255.7) | 72% | 0.2% |

- At 200 m, the 2-breakpoint model almost always wins, but the gain in prediction is small, 0.6% to 2%.
- At 1 km, the breakpoints are unstable: the CIs cover almost the whole PD range, and 2 breakpoints win in only 59–72% of the resamples.
- **The pair depends on the scale:** it holds for 200 m cells, and the 1 km result (MAUP) should be reported as a limitation.

## 3. Impact on the 2022 priority map

Recomputed on the main base with the class 24 mask; the table is in `summary.md`. With the IBGE mask, the numbers of the adopted pair are almost the same: high PD 448.2 km² and priority 3 1,006.5 km².

## 4. Spatial split-sample check (breakpoints in half of the blocks, correlations in the other half; 50 repeats)

| Dataset | Classes | r low class | r medium | r high |
|---|---|---:|---:|---:|
| 2010 | breakpoints (≈ 22/170) | 0.00 (−0.07 to 0.06) | −0.37 (−0.42 to −0.32) | −0.08 (−0.13 to −0.03) |
| 2010 | 47/95 | −0.12 | −0.16 | −0.17 |
| 2022 class 24 | breakpoints (≈ 20/156) | 0.00 (−0.05 to 0.04) | −0.39 (−0.44 to −0.35) | −0.01 (−0.07 to 0.04) |
| 2022 class 24 | 47/95 | −0.15 | −0.19 | −0.09 |
| 2022 IBGE | breakpoints (≈ 5/144) | +0.12 | −0.54 | −0.02 |

The values in brackets go from the 5th to the 95th percentile of the repeats.

- Out of the sample where the breakpoints were estimated, the pattern holds:
  - below ~21 inhab/ha and above ~160 inhab/ha, NDVI hardly varies with PD;
  - almost all the negative relation lies between the two breakpoints.
- With 47/95, the three classes show weak and similar relations.
- **Caveat:** this confirms the design of the classes out of sample. It is not independent evidence of cause, because the relation still comes from the same NDVI × PD data.
