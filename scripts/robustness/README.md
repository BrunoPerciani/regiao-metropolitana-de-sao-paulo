# Robustness re-analyses: Phase A

Phase A tests the NDVI × population density (PD) relation on the cells of the IBGE Statistical
Grid (200 m), inside the urban mask of each census year (2010 and 2022). It answers the
methodological criticism received in 2026: there was no test of the threshold, the spatial
autocorrelation was not handled, and the sampling was inconsistent. The method is in the
methodology text of the action plan. These analyses are for the journal version. They do not
replace the results published in SBSR 2027 and GEOINFO 2026.

The analysis is in notebooks, one per step, in [`../../notebooks/phase_a/`](../../notebooks/phase_a).
The functions they call are here:

| File | Content |
|---|---|
| [`phase_a_data.py`](phase_a_data.py) | Analysis table: filters, NDVI variants, cell coordinates, 1 km aggregation |
| [`phase_a_stats.py`](phase_a_stats.py) | Correlations; segmented regression (Muggeo 2003); sup-Wald test with wild cluster bootstrap; spatial block bootstrap; block cross-validation; GAM |
| [`phase_a_spatial.py`](phase_a_spatial.py) | Correlograms by FFT on the grid; range of autocorrelation; Dutilleul modified t-test; Moran's I; spatial error and lag models (GMM) |
| [`phase_a_breaks.py`](phase_a_breaks.py) | Joint 2010+2022 segmented model, stability of 2 vs 1 breakpoints, split-sample check (step 5) |
| [`priority_figures.py`](priority_figures.py) | Step 7: priority maps in the layout of the published figures, municipal shares, ranking, concentration curve, robustness map, municipal sheet |
| [`priority_income.py`](priority_income.py) | Step 8: income of each cell from the 2022 census tracts and the income split of priority 4 |
| [`priority_favelas.py`](priority_favelas.py) | Step 8: area of favelas and urban communities (IBGE 2022) in each cell, by priority level and income group, and the supplementary overlap figure (three 7 km windows + contact of the cells with favelas) (no effect on the classification) |
| [`phase_a_cuts.py`](phase_a_cuts.py) | Step 6: the main analysis repeated in three cuts (whole RMSP, urban area only, outside the urban area) |
| [`common.py`](common.py) | Paths, cache, run log, number formatting |

## How to run

1. `pip install -r requirements.txt -r requirements-robustness.txt`
2. Download `cells_long.parquet` from Release **data-v2.0** to `data/phase_b/`. You can also set
   the environment variable `RMSP_PHASE_B` to the folder that holds it.
3. Open the notebooks in VS Code and run them in order (00 to 07; 02 needs the cache written by 00). Outputs go to
   `results/reanalysis/phase_a/` (or to `RMSP_PHASE_A_OUT`). Slow results are kept in `cache/`
   inside that folder. Delete a file there to compute it again.

Steps 6 and 7 (24/12/2026):

- `06_city_and_countryside` repeats the analysis for the whole SPMR (city and countryside), the
  urban area only (main base) and outside the urban area. All three use 200 m cells. The cells
  that are 1 km in the census grid (rural area, 0.4% of the 2010 population) are left out, and a
  1 km analysis is a sensitivity test.
- `07_priority_map_2022` builds the 2022 priority map with a new priority 4 (PD ≥ 158.9 inhab/ha
  and NDVI < 0.3) on the urban base, with NDVI < 0.2 and the NDVI terciles as sensitivity tests.
  It draws the maps in the layout of Figures 6 and 7 of the published papers, the share of each
  municipality's area in priority 4, a ranking of municipalities, a concentration curve, a
  robustness map and a municipal sheet ([`priority_figures.py`](priority_figures.py)). It needs
  `cells_2022.parquet` and `municipalities_2022.gpkg` (Release data-v2.0) in `data/ibge/` or
  `RMSP_IBGE`; `RMSP_STATE` (IBGE municipalities of the state) adds the background and the sea,
  and `RMSP_PHASE_C` points to `C2_municipalities.csv` for the NDVI loss and gain per municipality.
- `08_priority4_income` splits priority 4 by income, with no new level: "Priority 4, low income"
  (median householder income of the census tract, V06006, in the lower third of the analysed urban
  cells, weighted by population), "Priority 4, other" and "Priority 4, no income data". Each cell
  takes the tract that covers most of its area (area-weighted mean = test); median, lower quartile and
  V06004 (mean) are tests. Inputs: `A7_priority_2022_cells.csv` (notebook 07), the SPMR extract of the IBGE
  table *Rendimento do Responsável* (Census 2022), `data/census/income/income_householder_tracts_2022_spmr.csv`
  (`RMSP_INCOME`), and the 2022 census tracts of the state, `SP_setores_CD2022.zip` (`RMSP_TRACTS`;
  download link and SHA-256 in [`data/README.md`](../../data/README.md)).

Column names: the data-v2.0 tables use Portuguese column names. `phase_a_data.read_cells` renames
them to the English names of the repository glossary (`PT_TO_EN`), so the notebooks run with
data-v2.0 and with later releases that already use the English names.

Summaries: [`summary.md`](../../results/reanalysis/phase_a/summary.md),
[`summary_A5.md`](../../results/reanalysis/phase_a/summary_A5.md) and
[`summary_A6.md`](../../results/reanalysis/phase_a/summary_A6.md).

The functions were first checked on simulated data with a known answer: a known breakpoint, a
known autocorrelation range, and independent data, for which N_eff ≈ N. The FFT pair counts were
checked against a brute-force count.
