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
| [`common.py`](common.py) | Paths, cache, run log, number formatting |

## How to run

1. `pip install -r requirements.txt -r requirements-robustness.txt`
2. Download `cells_long.parquet` from Release **data-v2.0** to `data/phase_b/`. You can also set
   the environment variable `RMSP_PHASE_B` to the folder that holds it.
3. Open the notebooks in VS Code and run them in order (00 to 04). Outputs go to
   `results/reanalysis/phase_a/` (or to `RMSP_PHASE_A_OUT`). Slow results are kept in `cache/`
   inside that folder. Delete a file there to compute it again.

The functions were first checked on simulated data with a known answer: a known breakpoint, a
known autocorrelation range, and independent data, for which N_eff ≈ N. The FFT pair counts were
checked against a brute-force count.
