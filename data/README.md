# Data

## Point samples (correlation and bivariate analysis)

`sample_2010.csv` and `sample_2022.csv` are the point samples used in the correlation
analysis of the paper. Each file has **127,135 points** from a regular **250 m grid** over the
São Paulo Metropolitan Region (SPMR), created in QGIS (*Create Grid*) and filled with the raster
values of average NDVI and population density (*Sample Raster Values*).

- Coordinate reference system: **SIRGAS 2000 / UTM zone 23S (EPSG:31983)**, units in metres.
- License: CC BY 4.0 (see [`../LICENSE-DATA.md`](../LICENSE-DATA.md)).

### Columns

| Column | Description |
|---|---|
| `fid`, `id` | Feature identifiers from QGIS |
| `left`, `top`, `right`, `bottom` | Coordinates written by QGIS *Create Grid* (EPSG:31983). The sampled point is at (`left`, `top`) |
| `row_index`, `col_index` | Row and column of the cell in the grid (used to rebuild maps) |
| `NDVI` | Annual average NDVI (Landsat-7 ETM+ for 2010, Landsat-9 OLI-2 for 2022, via Climate Engine) |
| `DP` | Population density in **inhabitants per hectare** (IBGE census tract population / tract area). *DP* is the Portuguese abbreviation (*densidade populacional*) |

Empty cells mean no value at that point (for example, outside populated census tracts).

### Cleaning applied by the scripts

`scripts/correlation.py` keeps only points with:

1. both `NDVI` and `DP` present and finite;
2. `NDVI` between −1 and 1;
3. `DP` greater than 0.

After cleaning, 116,640 points remain for 2010 and 112,331 for 2022.

`sample_2022.csv` was updated on 10/12/2026: its `DP` column now uses the resident population
of each census tract (see [`../CHANGELOG.md`](../CHANGELOG.md)). In this file, `DP = 0` means
no population data at that point. The earlier version is kept in the Git history and in the
release data-v1.0.

## 2022 census tracts (`census/`)

`tracts_2022_population.csv`: one row per census tract of the SPMR (47,293 tracts), from the
IBGE 2022 Demographic Census (*Agregados por setores censitários – básico*).

| Column | Description |
|---|---|
| `CD_SETOR`, `CD_MUN` | IBGE codes of the census tract and municipality |
| `AREA_HEC` | Tract area in hectares |
| `v0001` | Resident population (used for PD) |
| `v0002` | Number of households (not used) |

PD = `v0001` / `AREA_HEC`. Total residents: 20,731,920.

## Householder income by census tract, 2022 (`census/income/`)

`income_householder_tracts_2022_spmr.csv`: the 46,461 census tracts of the 39 SPMR municipalities
in the IBGE table *Agregados por setores censitários – Rendimento do Responsável* (Demographic
Census 2022, published 08/05/2026), in the original format (separator `;`, decimal point `.`). It is
the SPMR part of `Agregados_por_setores_renda_responsavel_BR_20260508_csv.zip`, from
<https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/Agregados_por_Setores_Censitarios_Rendimento_do_Responsavel/>
(dictionary: `dicionario_de_dados_renda_responsavel_20260508.xlsx`, same folder). Used by step 8 of
the Phase A re-analysis (income split of Priority 4).

| Column | Description |
|---|---|
| `CD_SETOR` | IBGE code of the census tract (the first 7 digits are the municipality) |
| `V06001` | Householders in permanent private occupied households |
| `V06002` | Residents in those households |
| `V06003` | Variance of the number of residents |
| `V06004` | Mean nominal monthly income of the householders with income, R$ (test) |
| `V06005` | Variance of that income |
| `V06006` | Median nominal monthly income of the householders with income, R$ (**main**) |

`X` = value suppressed by the IBGE; `.` = no value. 832 SPMR tract polygons are not in the table.

**Limitation:** the income is that of the householder (*responsável pelo domicílio*), summarised by
census tract. It is not the income of the whole family.

These are public IBGE data, not covered by this repository's license. Cite the IBGE (Demographic
Census 2022) when reusing them.

**Tract polygons (not in the repository, 80 MB):** step 8 also needs the 2022 census tracts of the
state of São Paulo, `SP_setores_CD2022.zip`, from
<https://geoftp.ibge.gov.br/organizacao_do_territorio/malhas_territoriais/malhas_de_setores_censitarios__divisoes_intramunicipais/censo_2022/setores/shp/UF/SP_setores_CD2022.zip>
(Last-Modified 12/11/2024; SHA-256
`8896aabba6c2ee140b25e05253638cc467b977005c8a3a16e61b199e2de50aa7`, also recorded in
`results/reanalysis/phase_a/run_info_A8.json`). Save it in `data/census/income/` or set `RMSP_TRACTS`.

## Favelas and urban communities, 2022 (`census/favelas/`)

`favelas_comunidades_urbanas_2022_spmr.gpkg`: the 2,836 favelas and urban communities (*Favelas e
Comunidades Urbanas*, FCU) of the 39 SPMR municipalities in the IBGE Demographic Census 2022
(*Favelas e comunidades urbanas – Resultados do universo*), from
<https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/Favelas_e_comunidades_urbanas_Resultados_do_universo/arquivos_vetoriais/>:
2,473 tract-based polygons from `poligonos_FCUs_shp.zip` (Last-Modified 08/11/2024; SHA-256
`db65c89c2fd90b67df6d8726a920bb73eaffe59a1cccc7ac963ac4422c5bc2d9`) and 363 non-tract-based ones from
`FCUs_nao_setorizadas_shp_20260410.zip` (Last-Modified 10/04/2026; SHA-256
`40131c9e32d015fc583ba79e0fa1eb18f5b4079a31da6401c2d44ab943aed8e6`). Columns: `cd_fcu`, `nm_fcu`,
`cd_mun`, `nm_mun`, `setorizado` (`SIM` = tract-based, `NAO` = not); SIRGAS 2000 (EPSG:4674).

It does not change any classification. It is drawn as an outline on the income figures of step 8 and
is crossed with the already classified cells (area of favela inside each 200 m cell, measured in the
Albers equal-area projection of the Statistical Grid) to describe each priority level and income
group (`scripts/robustness/priority_favelas.py`; `A8_favelas_*.csv`). Public IBGE data, not covered by this repository's license; cite the IBGE (Demographic
Census 2022) when reusing them.

## IBGE Statistical Grid (`census/grid/`)

Cells of the IBGE Statistical Grid (200 m and 1 km) for 2010 and 2022, with population, PD,
DEGURBA class and share of the IBGE Urbanized Areas. Used by the re-analysis for the journal
version (in progress). Fields, sources and the difference between grid and tract totals in 2010
(−2.1%) are described in [`census/grid/README.md`](census/grid/README.md). The cell polygons and
the urbanized-area masks will be attached to the next data release.

## Land use and land cover (`lulc/`)

| File | Content |
|---|---|
| `mapbiomas_c9_<year>.tif` | MapBiomas Collection 9 classification (original class codes), clipped to the SPMR, WGS 84 (EPSG:4326), ~30 m |
| `mapbiomas_c9_area_<year>.csv` | Area (km²) of each MapBiomas class inside the SPMR, exported from Google Earth Engine |

These are MapBiomas data, covered by MapBiomas' own open license and terms of use (not by this
repository's license). Cite the MapBiomas Project, Collection 9, when reusing them.
`scripts/lulc.py` regroups them into the five classes of the papers.

## Full rasters

The full-resolution rasters (NDVI 2000/2010/2022, population density 2010/2022 and the 2022
priority map) are too large for the repository; see the README section "Full rasters".
The original sources are:

- NDVI: [Climate Engine](https://climateengine.org/) (Landsat annual composites)
- Census tracts and population: [IBGE](https://www.ibge.gov.br/)
- Land use and land cover: [MapBiomas](https://brasil.mapbiomas.org/) Collection 9
