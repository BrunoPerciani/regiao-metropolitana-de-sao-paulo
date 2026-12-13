#!/usr/bin/env bash
# Phase A of the robustness re-analyses, with the project's data paths.
# Run from the repository root:  bash scripts/robustness/run_phase_a.sh "PROJECT_FILES" "OUT"
#   PROJECT_FILES = folder with ARQUIVOS/ and "SBSR 2027/" (the project's shared files)
#   OUT           = output folder (one subfolder per stage)
set -euo pipefail
P="$1"; OUT="$2"; S=scripts/robustness
TR10="$P/ARQUIVOS/SHAPEFILES/Setores Censitários (RMSP) 2010.shp"
TR22="$P/ARQUIVOS/SHAPEFILES/Setores Censitários (RMSP) 2022.shp"
REF="$P/SBSR 2027/Versão final/Dados corrigidos (DP 2022 com pessoas)/DP_2022_pessoas.tif"
OLD10="$P/ARQUIVOS/RASTER/2010/DP_2010.tif"

# A1: PD 2010 at 30 m (choropleth, main) + dasymetric sensitivity for both years
python $S/a1_pd_2010_30m.py "$TR10" --reference "$REF" --sample data/sample_2010.csv --old-raster "$OLD10" --out "$OUT/A1"
S10="$OUT/A1/sample_2010_pd30m.csv"; S22=data/sample_2022.csv
python $S/a1b_pd_dasymetric.py "$TR10" --year 2010 --pd-column DENS_HAB --area-column AREA_HEC \
  --lulc data/lulc/mapbiomas_c9_2010.tif --reference "$REF" --sample "$S10" --out "$OUT/A1/dasymetric_2010"
python $S/a1b_pd_dasymetric.py "$TR22" --year 2022 --table data/census/tracts_2022_population.csv \
  --lulc data/lulc/mapbiomas_c9_2022.tif --reference "$REF" --sample "$S22" --out "$OUT/A1/dasymetric_2022"

# A4 first builds urban_share; A2/A3 then run on all cells and on the urban subset
python $S/a4_urban_subset.py --sample "$S10" --lulc data/lulc/mapbiomas_c9_2010.tif --year 2010 --out "$OUT/A4"
python $S/a4_urban_subset.py --sample "$S22" --lulc data/lulc/mapbiomas_c9_2022.tif --year 2022 --out "$OUT/A4"

for Y in 2010 2022; do
  SU="$OUT/A4/$Y/sample_${Y}_urban_share.csv"
  python $S/a2_threshold.py --sample "$SU" --year $Y --out "$OUT/A2"            # main: log(PD), PD > 0
  python $S/a2_threshold.py --sample "$SU" --year $Y --log1p --out "$OUT/A2"    # sensitivity
  python $S/a3_spatial.py   --sample "$SU" --year $Y --out "$OUT/A3"            # kNN k=8 + band 500 m
  python $S/a2_threshold.py --sample "$SU" --year $Y --min-urban-share 0.5 --out "$OUT/A2"
  python $S/a3_spatial.py   --sample "$SU" --year $Y --min-urban-share 0.5 --out "$OUT/A3"
done
