# Phase A, steps 6 and 7: city and countryside, and the priority map with priority 4 (24/12/2026)

Notebooks: `notebooks/phase_a/06_city_and_countryside.ipynb` and `07_priority_map_2022.ipynb`. Code: `scripts/robustness/phase_a_cuts.py` and `priority_figures.py`. Tables: `A6_*.csv` and `A7_*.csv`.

## Step 6: three cuts with the same method

| Cut | What enters |
|---|---|
| Whole SPMR | every 200 m cell with population (city and countryside) |
| Urban area only | at least 50% of the cell in MapBiomas class 24 of the year (main base) |
| Outside the urban area | less than 50% in class 24 |

- Unit: 200 m cells in both censuses, in all three cuts.
- PD classes: 20.7/158.9 inhab/ha. The classes 47/95 are a sensitivity test.
- Same rigour as the main analysis: Dutilleul, sup-Wald and breakpoint CIs by block bootstrap (B = 999), BIC, BIC with effective N, block CV, GAM, Moran, spatial error, spatial lag and the split-sample check.

### Left out

- **1 km cells of the Grid** (rural area): 2,884 cells, 2,672 km² and 84,618 inhab in 2010 (0.4% of the population); 2,558 cells, 2,356 km² and 42,155 inhab in 2022.
- **Cells with no population** (they pass the other filters):

| Cut | 2010 | 2022 |
|---|---|---|
| Whole SPMR | 59,635 cells; 2,359 km²; NDVI 0.736 | 60,519; 2,395 km²; 0.737 |
| Urban area only | 4,888 cells; 195 km²; NDVI 0.360 | 6,071; 243 km²; 0.368 |
| Outside the urban area | 54,747 cells; 2,163 km²; NDVI 0.770 | 54,448; 2,152 km²; 0.779 |

### Base and overall correlation (Pearson NDVI × PD, Dutilleul corrected p)

| Cut | Year | N | Population | Mean NDVI | Median PD | r | Effective N | corrected p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Whole SPMR | 2010 | 66,234 | 19,062,610 | 0.454 | 33.5 | −0.651 | 35 | 2.2e−5 |
| Whole SPMR | 2022 | 66,467 | 20,584,152 | 0.446 | 41.0 | −0.637 | 41 | 8.5e−6 |
| Urban area only | 2010 | 41,317 | 18,311,135 | 0.307 | 95.8 | −0.438 | 279 | 1.6e−14 |
| Urban area only | 2022 | 43,471 | 19,876,084 | 0.309 | 98.0 | −0.416 | 286 | 2.4e−13 |
| Outside the urban area | 2010 | 24,917 | 751,475 | 0.698 | 3.0 | −0.304 | 4,222 | < 1e−90 |
| Outside the urban area | 2022 | 22,996 | 708,068 | 0.704 | 3.0 | −0.368 | 3,371 | < 1e−100 |

For the whole SPMR the effective N falls to 35–41. The city–countryside gradient is one large spatial structure, so the high r rests on few "independent observations". It is still significant.

### Per PD class 20.7/158.9 (r; corrected p)

| Cut | Year | Low (< 20.7) | Medium (20.7–158.9) | High (≥ 158.9) |
|---|---|---|---|---|
| Whole SPMR | 2010 | −0.371 (p < 1e−13; n 29,303) | −0.473 (p < 1e−13) | −0.071 (p 0.015) |
| Whole SPMR | 2022 | −0.395 (p < 1e−13; n 27,331) | −0.483 (p < 1e−13) | −0.009 (p 0.74) |
| Urban area only | 2010 | +0.014 (p 0.58) | −0.384 | −0.074 (p 0.013) |
| Urban area only | 2022 | +0.009 (p 0.62) | −0.402 | −0.005 (p 0.86) |
| Outside the urban area | 2010 | −0.252 (n 22,785) | −0.309 (n 2,103) | 29 cells (not tested) |
| Outside the urban area | 2022 | −0.334 (n 20,905) | −0.245 (n 2,066) | 25 cells (not tested) |

- The low class only shows a relation when the countryside enters. Inside the city it is null.
- The high class is weak or null in every cut. For the whole SPMR it is practically the same as in the urban area.
- **Sensitivity with 47/95:** the class < 47 gives r = −0.538 (2010) and −0.560 (2022) for the whole SPMR, against −0.122 and −0.152 in the urban area only.

### Breakpoints (segmented regression on log PD; 95% block CI)

| Cut | Year | Blocks | 1 breakpoint | 2 breakpoints | Number of breakpoints (BIC / BIC-N_eff / CV) | Steepest GAM |
|---|---|---|---|---|---|---|
| Whole SPMR | 2010 | 17.6 km; 34 | 2.9 (1.8–4.9) | 4.1 (2.6–6.0) and 133.0 (104.8–198.2) | 2 / 0 / 2 | 22 |
| Whole SPMR | 2022 | 16.8 km; 38 | 3.4 (2.3–5.3) | 4.9 (3.6–7.1) and 139.3 (113.3–167.5) | 2 / 0 / 2 | 68 |
| Urban area only | 2010 | 15.8 km; 36 | 15.6 (10.8–27.5) | 21.8 (16.3–33.8) and 168.6 (131.9–228.3) | 2 / 1 / 2 | 84 |
| Urban area only | 2022 | 14.8 km; 41 | 13.8 (10.9–19.2) | 20.3 (16.6–31.2) and 155.8 (138.1–195.6) | 2 / 1 / 2 | 79 |
| Outside the urban area | 2010 | 19.6 km; 29 | 2.1 (1.6–4.2) | 2.0 (0.7–2.7) and 19.4 (2.0–67.2) | 2 / 1 / 1 | 39 |
| Outside the urban area | 2022 | 15.6 km; 42 | 3.4 (2.4–4.6) | 0.9 (0.2–3.1) and 4.2 (3.1–8.8) | 1 / 1 / 2 | 29 |

- The sup-Wald test gives p = 0.001 in all six cases.
- **Breakpoints of the whole SPMR** (information only):
  - the 2nd breakpoint, 133 to 139, has a CI that contains 158.9;
  - the 1st sits at ~4–5 inhab/ha, well below 20.7: it marks the passage from countryside to settlement, not a change inside the city;
  - the BIC with effective N chooses 0 breakpoints: with N_eff ≈ 40, the gain does not pay for the parameters.
- **Outside the urban area:** the breakpoints are unstable (wide CIs, the criteria disagree). There is no clear threshold.

The urban-area CIs differ slightly from those of `A2_break_ci.csv` (e.g. 131.9–228.3 against 132.7–225.7). The point estimates are the same; the bootstrap seed changes with the cut.

### Autocorrelation and spatial regression (slope of NDVI on log PD)

| Cut | Year | Moran of the residuals (k = 8) | OLS | Spatial error | Spatial lag |
|---|---|---:|---:|---:|---:|
| Whole SPMR | 2010 | 0.58 | −0.090 | −0.045 | −0.037 |
| Whole SPMR | 2022 | 0.50 | −0.089 | −0.048 | −0.039 |
| Urban area only | 2010 | 0.60 | −0.040 | −0.027 | −0.026 |
| Urban area only | 2022 | 0.54 | −0.045 | −0.029 | −0.028 |
| Outside the urban area | 2010 | 0.50 | −0.028 | −0.023 | −0.023 |
| Outside the urban area | 2022 | 0.36 | −0.029 | −0.025 | −0.025 |

All Moran tests have p = 0.001. For the whole SPMR the spatial models halve the slope, more than in the urban area (about 2/3).

### Split-sample check

Breakpoints estimated in half of the blocks and correlations measured in the other half, 50 repeats; median r. The classes come from each cut's own breakpoints.

| Cut | Year | Low | Medium | High |
|---|---|---:|---:|---:|
| Whole SPMR (≈ 4 / 133) | 2010 | −0.09 | −0.63 | −0.08 |
| Whole SPMR | 2022 | −0.14 | −0.62 | −0.03 |
| Urban area only (≈ 21 / 160) | 2010 | 0.00 | −0.38 | −0.09 |
| Urban area only | 2022 | 0.00 | −0.38 | −0.01 |
| Outside the urban area | 2010 | −0.03 | −0.23 | −0.24 |
| Outside the urban area | 2022 | −0.04 | −0.13 | −0.35 |

### Reading for urban managers: NDVI per PD class (`A6_ndvi_by_pd_class.png`)

Median NDVI (interquartile range) and share of the cut's population, 2022:

| Cut | Low PD | Medium PD | High PD |
|---|---|---|---|
| Whole SPMR | 0.69 (0.58–0.76); 2.9% of pop. | 0.30 (0.22–0.43); 44.8% | 0.23 (0.20–0.28); 52.4% |
| Urban area only | 0.44 (0.31–0.53); 1.1% | 0.29 (0.21–0.39); 44.7% | 0.23 (0.20–0.28); 54.2% |

More than half of the urban population lives in the high-PD class, where the median NDVI is 0.23 and does not fall further with density. The decline of NDVI happens across the medium class.

### Sensitivity

- **PD = 0 included:** whole SPMR r = −0.674 (2010) and −0.660 (2022), ρ = −0.744 and −0.748; urban area only r = −0.426 and −0.403; outside the urban area r = −0.275 and −0.290. All significant with Dutilleul.
- **1 km cells** (200 m cells summed + native 1 km cells): whole SPMR r = −0.81 / −0.83 (N 6,137 / 6,198); urban area only −0.54 / −0.57; outside −0.54 / −0.57. At 1 km the breakpoints are unstable in every cut.

**Technical note.** The 1 km IDs are in km units, and their N is the south edge (the 200 m IDs give the north edge in units of 100 m). Checked against the cell polygons of the Grid: the 1 km cells tile with the 200 m cells without overlap. `cell_xy` was fixed; earlier results did not change, because they used only 200 m cells.

## Step 7: 2022 priority map with priority 4

Base: urban area of 2022 only, class 24, 200 m cells (0.04 km²), PD 20.7/158.9. Matrix of the published papers with the new priority 4 (code 13, high PD and low NDVI).

| NDVI \ PD | low | medium | high |
|---|---|---|---|
| low | 2 | 3 | **4** |
| medium | 1 | 2 | 3 |
| high | 1 | 1 | 2 |

| NDVI rule | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
|---|---|---|---|---|
| < 0.3 / 0.6 (main) | 5,167 cells; 206.7 km²; 223,048 inhab (1.1%) | 13,134; 525.4 km²; 3,368,039 (16.9%) | 15,980; 639.2 km²; 7,456,287 (37.5%) | **9,190; 367.6 km²; 8,828,710 (44.4%)** |
| < 0.2 / 0.6 | 6,145; 245.8 km²; 256,180 (1.3%) | 21,053; 842.1 km²; 6,821,505 (34.3%) | 13,007; 520.3 km²; 9,630,988 (48.5%) | 3,266; 130.6 km²; 3,167,411 (15.9%) |
| Tertiles 0.228 / 0.346 | 14,596; 583.8 km²; 2,557,995 (12.9%) | 10,771; 430.8 km²; 4,376,503 (22.0%) | 12,397; 495.9 km²; 7,441,625 (37.4%) | 5,707; 228.3 km²; 5,499,961 (27.7%) |

Total: 43,471 cells, 1,738.8 km² and 19,876,084 inhab.

### Maps and reading for urban managers

- **Maps in the layout of Figures 6 and 7:** `A7_priority_2022_map_all.png` (all levels) and `A7_priority_2022_map_top.png` (priority 4 only).
- **Share of the municipal area** (denominator = municipal area, IBGE 2022; `A7_priority_2022_municipalities.png/.csv`): the largest shares in priority 4 are Taboão da Serra 33.7%, Carapicuíba 31.1%, Diadema 29.4% and Osasco 25.4%. São Paulo has 15.3% of its area in priority 4, but holds 233.2 of the 367.6 km² and 5.70 million of the 8.83 million people.
- **Ranking with three measures** (`A7_priority4_ranking_municipalities.png`): the share alone misleads. Ranked by population in priority 4: São Paulo 5.70 M, Guarulhos 0.51 M, Osasco 0.41 M, São Bernardo do Campo 0.35 M, Santo André 0.26 M. São Bernardo has only 3.3% of its area in priority 4 (much forest), but ranks 4th in population. In Carapicuíba, Diadema and Taboão da Serra, more than 60% of the population lives in priority 4 cells (`A7_municipal_sheet_2022.csv`).
- **Concentration curve** (`A7_priority4_concentration_curve.png`): acting on the densest priority 4 cells first, 10 km² reach 0.56 M people (6% of the priority 4 population), 50 km² reach 2.03 M (23%) and 100 km² reach 3.47 M (39%). The population of priority 4 is only mildly concentrated: 27% of the area holds 39% of the people. Targeting by density inside priority 4 gains little; the choice of where to start should use other criteria (feasibility, land, income).
- **Robustness to the NDVI rule** (`A7_priority4_robustness_map.png`): 130.6 km² (3.17 M people) are priority 4 under all three rules, 97.6 km² under two and 139.3 km² under one. The three rules are nested (0.2 < 0.228 < 0.3), so the robust core is the same as the NDVI < 0.2 rule. It is the safest recommendation.
- **Municipal sheet** (`A7_municipal_sheet_2022.csv`, supplementary material): population 2022, municipal and analysed urban area, priority 4 area, population and shares, the robust core, priority 3, and the NDVI loss, gain and net change 2010–2022 (km², Phase C step C2) for the whole municipality and for the 2022 urban area.
- **Cell table:** `A7_priority_2022_cells.csv`, with the priority under each NDVI rule, to join to the Grid by `ID_UNICO`.

**Limitation.** The map does not consider income, access to parks or space available for planting. It shows where vegetation is scarce for many people, not where an intervention is feasible. The 200 m cells point to neighbourhoods, not streets or plots.

## Not done (needs a decision: new data or method)

- **Income** (census tract income, IBGE 2022): without it the map shows the green deficit but not inequality. It is the most serious gap for a manager and would be a new analysis; to decide with Prof. Victor.
- **Access to parks** (distance to the nearest public green area) and **space for planting** (impervious surface, street width): need new layers.
