# Robustness re-analyses

Code for the re-analyses that answer the methodological criticism received in 2026
(threshold not tested, no spatial autocorrelation, sampling inconsistencies, NDVI from two
sensors without a comparability check). The method of each stage is decided before it is
coded; a stage is only run after the author approves it.

Each script takes its input paths on the command line and writes one folder per stage with
the outputs, a `resumo.md` (summary in Portuguese) and a `run_info.json` (inputs, parameters,
package versions, date). Shared helpers are in [`common.py`](common.py).

All of Phase A, with the project's data paths: [`run_phase_a.sh`](run_phase_a.sh).
These are robustness analyses for the journal version; they do not replace the results
published in the SBSR 2027 and GEOINFO 2026 papers.

Install the extra packages with `pip install -r requirements-robustness.txt` (repository root).

| Stage | What | Script | Status |
|---|---|---|---|
| A1 | PD 2010 at 30 m (same choropleth rule and grid as 2022) and new 2010 sample | [`a1_pd_2010_30m.py`](a1_pd_2010_30m.py) | written, tested on synthetic data, not run |
| A1 (sens.) | Dasymetric PD (tract population only on urban pixels), 2010 and 2022 | [`a1b_pd_dasymetric.py`](a1b_pd_dasymetric.py) | idem |
| A2 | Threshold on log(PD): segmented regression (Muggeo 2003) with 1–2 breaks chosen by BIC, Davies-type sup-Wald test (bootstrap p), bootstrap CIs; GAM with derivative | [`a2_threshold.py`](a2_threshold.py) | idem |
| A3 | Spatial autocorrelation: Moran's I of residuals (kNN k=8; 500 m band), modified t-test (Clifford et al. 1989; Dutilleul et al. 1993) for r and rho per class, spatial error/lag models (GMM) | [`a3_spatial.py`](a3_spatial.py) | idem |
| A4 | Urban subset: share of class 24 in each 250 m cell (≥ 25/50/75%) | [`a4_urban_subset.py`](a4_urban_subset.py) | idem |
| B1 | NDVI by LULC class and stable pixels | — | planned |
| B2 | Landsat-7 × Landsat-9 NDVI in 2022 | — | needs the L7 2022 download |
| C | Change: LULC transition matrix per municipality, ΔNDVI above noise, Gi* hotspots | — | planned |
| D | Silviculture separated from native vegetation | — | planned |
