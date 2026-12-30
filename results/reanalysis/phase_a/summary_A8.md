# Phase A, step 8: income split of priority 4 (2022)

Notebook `notebooks/phase_a/08_priority4_income.ipynb`. Decision of Bruno (30/12/2026): priority 4 is split by income, with no priority 5. Numbers validated by Bruno on 30/12/2026.

**Data:** IBGE, Demographic Census 2022, aggregates by census tract, *Rendimento do Responsável*. V06006 is the median nominal monthly income of the householders with income (main); V06004, the mean, is a test. In the SPMR there are 47,293 tract polygons. 832 are missing from the income table, and 498 tracts have no V06006 value ("X" = suppressed; "." = no value).

**Link:** each 200 m cell takes the tract that covers the largest part of its area. As a test, it takes the area-weighted mean of the tracts with a value.

**Threshold:** the lower third of the income of the 43,471 analysed urban cells, weighted by population: **R$ 1,800**. Many tracts have round medians, so the cells at or below R$ 1,800 hold 34.1% of the urban population with income data.

## Main result (V06006, largest tract, lower third)

| Group | Cells | km² | Population | % of priority 4 population |
|---|---:|---:|---:|---:|
| Priority 4, low income | 3,619 | 144.8 | 3,564,931 | 40.4 |
| Priority 4, other | 5,480 | 219.2 | 5,162,017 | 58.5 |
| Priority 4, no income data | 91 | 3.6 | 101,762 | 1.2 |
| Total priority 4 | 9,190 | 367.6 | 8,828,710 | 100 |

Priority 4 is poorer than the urban area as a whole: 40% of its population is in the lower income third of the urban population, against about 34% for the urban area.

## Sensitivity

| Rule | Threshold (R$) | Urban pop. at or below (%) | Low income km² | Low income population | % of priority 4 pop. |
|---|---:|---:|---:|---:|---:|
| V06006, largest tract, lower third (main) | 1,800 | 34.1 | 144.8 | 3.56 M | 40.4 |
| V06006, largest tract, median | 2,000 | 54.1 | 227.7 | 5.41 M | 61.3 |
| V06006, largest tract, lower quartile | 1,600 | 25.3 | 107.1 | 2.70 M | 30.6 |
| V06004 (mean), largest tract, lower third | 2,245 | 33.3 | 142.8 | 3.55 M | 40.2 |
| V06006, area-weighted mean, lower third | 1,818 | 33.3 | 147.9 | 3.67 M | 41.5 |

The mean and the area-weighted link barely change the result. The share of the group depends mostly on the cut-off. The "median" rule puts 54% of the population below the cut-off, because a large group of tracts has a median of exactly R$ 2,000.

## Municipalities (population in priority 4, low income)

São Paulo has 2.26 M (39% of its priority 4 population), Guarulhos 0.26 M (50%), Osasco 0.15 M (35%), São Bernardo do Campo 0.12 M (33%) and Diadema 0.11 M (47%). Among the municipalities with at least 10,000 people in priority 4, the low-income share is highest in Embu das Artes (83%), Ferraz de Vasconcelos (79%), Itapecerica da Serra (73%) and Itapevi (71%). Full table: `A8_priority4_income_municipalities.csv`. Cells are assigned to the municipality by the `CD_MUN` of the grid cell.

## Limitation

This is the income of the householder, summarised by census tract. It is not the income of the whole family, and it is not the income of each household. Values are nominal (2022).

## Files

`A8_priority4_income_split.csv`, `A8_priority4_income_sensitivity.csv`, `A8_priority4_income_municipalities.csv`, `A8_priority4_income_cells.csv`, `A8_priority4_income_map.png`, `A8_priority4_income_maps_pair.png` (figure for the main text: (a) all priority 4, (b) priority 4 by income with the outline of the favelas and urban communities of the 2022 Census, IBGE, as a context layer only), `A8_priority4_income_maps_pair_zoom.png` (main-text version, zoomed on the urban core with a location map: (a) all priority 4, (b) only priority 4 low income with the favela outline; 79 priority 4 cells, 3.2 km² and 60,909 people, fall outside the frame, and (b) leaves out 5,571 cells: 5,480 not of low income and 91 with no income data), `run_info_A8.json`.

## Favelas and urban communities by priority level and income group

Validated by Bruno on 30/12/2026. `scripts/robustness/priority_favelas.py`, section 7 of notebook 08. The favela polygons (FCU, IBGE, Census 2022, 2,836 in the SPMR) are repaired and merged, and their area inside each analysed urban cell is measured in the Albers equal-area projection of the Statistical Grid. Two readings: cells that **touch** a favela, and cells that are **at least 50% favela** (≥ 0.02 km² of a 0.04 km² cell). The layer does not change any classification. 112.7 km² of favela lie inside the analysed urban cells.

| Group | Cells | km² | % of the area that is favela | % of urban favela area | % of cells touching | Cells ≥ 50% favela | Population in touching cells |
|---|---:|---:|---:|---:|---:|---:|---:|
| Priority 4, low income | 3,619 | 144.8 | 26.3 | 33.7 | 66.1 | 797 | 2,516,184 |
| Priority 4, other | 5,480 | 219.2 | 5.8 | 11.3 | 29.5 | 111 | 1,560,441 |
| Priority 4, all | 9,190 | 367.6 | 13.9 | 45.4 | 44.0 | 913 | 4,114,006 |
| Not priority 4 | 34,281 | 1,371.2 | 4.5 | 54.6 | 17.4 | 1,079 | 2,497,358 |
| All analysed urban cells | 43,471 | 1,738.8 | 6.5 | 100 | 23.0 | 1,992 | 6,611,364 |

Priority 4 is 21% of the urban area but holds 45% of the favela area inside it. Two thirds of the low-income priority 4 cells (66%) touch a favela. Of the 1,992 cells that are at least half favela, 913 (46%) are priority 4. "Population in touching cells" is the population of cells that overlap a favela, not the population living inside favelas. Full tables: `A8_favelas_by_priority.csv` and `A8_favelas_by_income_group.csv`, which also has priority 4 with no income data, high PD with NDVI ≥ 0.3 and the low-income cells outside priority 4.

Supplementary figure `A8_priority4_favelas_overlap.png`: (a)–(c) the three 7 km windows with the largest area of low-income priority 4 inside favelas (windows on a 500 m grid, at least 12 km apart along one axis; all three fall in São Paulo; they show where the overlap is strongest and do not represent the whole SPMR), with the part of each cell inside a favela in purple and the part outside in light pink; (d) contact of the priority 4 cells with favelas, table in `A8_priority4_favelas_contact.csv`:

| Group | Half or more of the cell is favela | Less than half | No favela |
|---|---|---|---|
| Priority 4, low income (3,619 cells) | 797 (22%) | 1,594 (44%) | 1,228 (34%) |
| Priority 4, other (5,480 cells) | 111 (2%) | 1,504 (27%) | 3,865 (71%) |
