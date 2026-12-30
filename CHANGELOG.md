# Changelog

Updates to the data and results of this repository.

## Unreleased: re-analysis results validated

- 30 Dec 2026: the author validated the method and the results of Phases A and C (journal
  version); the "preliminary" notes are removed from the README and `docs/methodology.md`. The
  urban mask of the correlations stays MapBiomas class 24 in 2010 and 2022. In C1, the net loss of
  natural vegetation (−307 km², Collection 11) is reported with its dependence on the MapBiomas
  collection as a limitation (author's decision, 30 Dec 2026).
- Phase A, step 8 (validated 30 Dec 2026): Priority 4 split by householder income (IBGE Census
  2022, V06006, lower third = R$ 1,800) and crossed with the favelas and urban communities of the
  2022 Census (`summary_A8.md`, notebook 08, `priority_income.py`, `priority_favelas.py`). New data
  in `data/census/income/` (SPMR extract of the IBGE income table) and `data/census/favelas/`; the
  2022 tract polygons are downloaded from the IBGE (link and SHA-256 in `data/README.md`).
- Figures revised after the review (presentation only, no number changed): "Priority X" in labels.

## Unreleased: comments in the code

- Every script (`scripts/`, `scripts/gee/`, `scripts/robustness/`) and every notebook of Phases A
  and C now explains, in comments and docstrings, what each step does and why. Comments only: the
  code and the saved notebook outputs are unchanged (checked by comparing the parsed code before
  and after).

## Unreleased: English names

- Column and class names of the re-analysis data are now in English (glossary in
  `scripts/gee/README.md`): e.g. `janela` → `window`,
  `ndvi_media_estavel` → `ndvi_mean_stable`, `dp_hab_ha` → `pd_inhab_ha`, `tamanho_celula` →
  `cell_size_m`; classes `natural`, `forest_plantation`, `farming`, `urban`, `water`,
  `other_non_vegetated`; scopes `SPMR`, `urban_area_2022`. Changed: `scripts/gee/prepare_ibge.py`,
  `scripts/gee/build_cell_table.py`, `data/census/grid/cells_*.csv`,
  `results/reanalysis/phase_b/transitions.csv` and `checks.json`. Values are unchanged.
- Release **data-v2.1**: `cells_long` and the IBGE cell polygons with the English column names.
  The rasters and the other files stay in data-v2.0.

## Unreleased: IBGE Statistical Grid for the re-analysis

- New: `data/census/grid/` with the IBGE Statistical Grid (200 m and 1 km cells) for 2010 and 2022,
  population, PD, DEGURBA class and share of IBGE Urbanized Areas, built by `scripts/gee/prepare_ibge.py`.
- In 2010 the grid adds up to 19,197,288 residents, 2.1% below the census tracts (19,601,264),
  because IBGE leaves records without location out of the grid. In 2022 the gap is 0.06%.
- These data are for the journal-version re-analysis; the published results are unchanged.
- New (24 Dec 2026): Phase A of the re-analysis (`scripts/robustness/`, `notebooks/phase_a/`,
  results in `results/reanalysis/phase_a/`), run on the table per grid cell of release data-v2.0.
  For the journal version the density classes are < 20.7, 20.7–158.9 and ≥ 158.9 inhab/ha (breaks
  estimated on the grid), replacing 47/95; the urban mask is MapBiomas class 24. Preliminary; the
  published results (47/95, release data-v1.1) are unchanged.
- New (24 Dec 2026): Phase C, step 1 of the re-analysis: MapBiomas Collection 11 transitions
  2000–2010–2022 in six classes (`scripts/robustness/phase_c_*.py`, `notebooks/phase_c/`,
  results in `results/reanalysis/phase_c/`). Preliminary.
- New (24 Dec 2026): Phase A, steps 6 and 7 (three cuts: whole SPMR, urban area, outside it; 2022
  priority map with priority 4, ranking and sheet per municipality, concentration curve, robustness
  map; `summary_A6.md`) and Phase C, steps 2 and 3 (NDVI change above the noise, hot spots of loss
  and gain with Getis-Ord Gi\* and kernel map; `summary_C2.md`, `summary_C3.md`) plus a reading for
  urban management (`summary_planning.md`). Notebooks, outputs, figures and summaries are now in
  English (`summary*.md` replace `resumo*.md`). Preliminary, under review by the author.
- New (23 Dec 2026): Phase B of the re-analysis, run in Google Earth Engine (`scripts/gee/`).
  Local harmonization coefficients, MapBiomas Collection 11 transitions and checks in
  `results/reanalysis/phase_b/`; harmonized NDVI rasters, MapBiomas Collection 11 raster, the table
  per grid cell and window (414,347 rows) and the IBGE polygons in release **data-v2.0**.

## 2026-12-11: OLS slope added to the correlation table

- `scripts/correlation.py` now writes the OLS slope and intercept of each density class to
  `results/correlation/correlation_summary.csv` (data unchanged).
- README: the correlation table shows the slope, and a note explains that the low-density relationship
  did not intensify between 2010 and 2022 (Pearson slightly stronger, Spearman weaker, slope less steep).

## 2026-12-10: 2022 population density recomputed

- The 2022 population density (PD) is now computed from the **resident population** of each census
  tract (IBGE 2022 Census, variable V0001, *Agregados por setores censitários – básico*) divided by the
  tract area in hectares. The 2022 tracts of the SPMR add up to 20,731,920 residents.
- Updated: `data/sample_2022.csv`, the correlation table and scatterplots, the bivariate maps,
  the 2022 priority map, and the full rasters (release **data-v1.1**).
- New: `scripts/population_density.py` and `data/census/tracts_2022_population.csv`, so the PD layer
  can be rebuilt and checked.
- 2010 data are unchanged.
- The PD class limits (47 and 95 inhab/ha) are unchanged and are used for both years.

Effect on the 2022 results:

| 2022, PD class | N points | Pearson *r* | Spearman *ρ* |
|---|---:|---:|---:|
| Low (< 47) | 93,245 | −0.470 | −0.397 |
| Medium (47–95) | 6,071 | −0.142 | −0.131 |
| High (≥ 95) | 13,015 | −0.040 | −0.058 |

High-priority zones for green urban infrastructure in 2022: about 1,067 km².

These values differ from Table 5 and Figure 6 of the GEOINFO 2026 paper, which used the earlier
2022 PD layer (available in release data-v1.0 and in the Git history). The SBSR 2027 paper uses the
updated data. The main conclusion is unchanged: the NDVI–PD relationship is moderately negative only
in low-density areas and weak or close to zero above that.

## 2026-12-04: repository reorganized

- New structure (`data/`, `scripts/`, `results/`, `figures/`, `docs/`), README, licenses and
  citation file. Full rasters published in release data-v1.0.
