# Population Density and Vegetation in the São Paulo Metropolitan Region

Research project on how **vegetation (NDVI)** relates to **population density** in the
São Paulo Metropolitan Region (SPMR), Brazil, in **2000, 2010 and 2022**, and on where green
urban infrastructure is most needed. This repository gathers the code, data, results and
figures behind all the papers and presentations of the project.

Bruno Zomignani Perciani · Victor Fernandez Nascimento · Angela Terumi Fushita
Laboratório de Gestão de Riscos (LABGRIs), Universidade Federal do ABC (UFABC)

> **Update (10 December 2026):** the 2022 population density was recomputed from the resident
> population of each census tract (IBGE variable V0001). The 2022 results below therefore differ
> from Table 5 of the GEOINFO 2026 paper. The SBSR 2027 paper uses the updated data.
> Details in [`CHANGELOG.md`](CHANGELOG.md).

[🇧🇷 Resumo em português](#resumo-em-português) ·
[Key findings](#key-findings) ·
[Publications](#publications-and-presentations) ·
[Reproduce](#reproduce-the-results) ·
[How to cite](#how-to-cite)

---

## In one minute

Green areas make cities cooler, cleaner and healthier. As a city grows, does it lose vegetation
at the same pace everywhere? We looked at the **São Paulo Metropolitan Region** (39 municipalities,
about 21 million people) using satellite images and census data.

- **Vegetation** was measured with **NDVI**, a satellite index that goes from −1 to 1:
  the higher the value, the more (and greener) vegetation.
- **Population density** was measured as **inhabitants per hectare** for each census tract.

**Main message:** vegetation falls sharply where a neighbourhood *starts* to densify
(below about 47 inhabitants per hectare). In already dense areas there is little green left to
lose, so the relationship flattens out. We also mapped the places where adding green
infrastructure (parks, street trees, green roofs) is most urgent.

![High-priority zones for green urban infrastructure in 2022](figures/fig06_priority_zones_2022.jpg)
*High-priority zones for green urban infrastructure in the SPMR, 2022 (purple: scarce vegetation
combined with medium or high population density). Source: the authors (2026).*

## Key findings

1. **The urban area expanded and low-NDVI areas spread outwards** between 2000 and 2022.
   The urban core (São Paulo, Guarulhos, Osasco, Santo André, São Bernardo do Campo, Diadema)
   has low NDVI, while peripheral and protected areas (e.g. Cajamar, Mairiporã, Cotia, Juquitiba)
   keep their cover. In MapBiomas, urban areas grew from 1,716 to 1,948 km², mostly over
   agriculture and pasture ([`results/lulc/lulc_area_5classes.csv`](results/lulc/lulc_area_5classes.csv)).
2. **The NDVI–density relationship is non-linear.** It is clearly negative only in low-density
   areas and close to zero in medium- and high-density areas (saturation).
3. **High-priority zones** cover about 1,067 km² in 2022 and concentrate in the central core
   (São Paulo, Guarulhos, Osasco and the ABC region) and in peripheral urban centres such as
   Itaquaquecetuba and Embu das Artes.

Correlation between NDVI and population density (PD), by density class
(reproduced by [`scripts/correlation.py`](scripts/correlation.py)):

| Year | PD class (inhab/ha) | N points | Pearson *r* | Spearman *ρ* | OLS slope (NDVI per inhab/ha) |
|---|---|---:|---:|---:|---:|
| 2010 | Low (< 47) | 98,550 | −0.422 | −0.470 | −0.0116 |
| 2010 | Medium (47–95) | 5,983 | −0.171 | −0.162 | −0.0022 |
| 2010 | High (≥ 95) | 12,107 | −0.027 | −0.073 | −0.00002 |
| 2022 | Low (< 47) | 93,245 | −0.470 | −0.397 | −0.0099 |
| 2022 | Medium (47–95) | 6,071 | −0.142 | −0.131 | −0.0016 |
| 2022 | High (≥ 95) | 13,015 | −0.040 | −0.058 | −0.00003 |

All coefficients are statistically significant (*p* < 0.01), but outside the low-density class
they are weak or close to zero. With samples this large, significance alone says little about
the strength of the relationship. The correlations match Table 2 of the SBSR 2027 paper.
In the low-density class, Pearson *r* is slightly stronger in 2022 than in 2010, but Spearman *ρ*
is weaker and the OLS slope is less steep, so the data do not show that the relationship
intensified between 2010 and 2022. The slope is a descriptive trend within each class, not a causal effect.
Exact values and *p*-values: [`results/correlation/correlation_summary.csv`](results/correlation/correlation_summary.csv).

![NDVI versus population density by density class](results/correlation/ndvi_pd_scatter.png)

<details>
<summary><b>More figures: study area, NDVI, land use and bivariate maps</b></summary>

![Study area](figures/fig01_study_area.jpg)
*Location of the São Paulo Metropolitan Region (SPMR).*

![Average NDVI 2000, 2010, 2022](figures/fig03_ndvi_2000_2010_2022.jpg)
*Average NDVI in 2000, 2010 and 2022.*

![Land use and land cover 2000, 2010, 2022](figures/fig04_lulc_2000_2010_2022.jpg)
*Land use and land cover (MapBiomas Collection 9) in 2000, 2010 and 2022.*

![Bivariate NDVI x PD 2010 and 2022](results/bivariate/bivariate_ndvi_pd_2010_2022.png)
*Bivariate classification of NDVI and PD (tertiles) in 2010 and 2022.*

![Bivariate change 2010-2022](results/bivariate/bivariate_delta_ndvi_pd.png)
*Change in NDVI and PD between 2010 and 2022 (percentile ranks).*

Source of all figures: the authors (2026).
</details>

## Publications and presentations

| Year | Output | Status |
|---|---|---|
| 2026 | Perciani, Nascimento & Fushita. *Analysis of Population Density and Vegetation in the São Paulo Metropolitan Region*. XXVI Brazilian Symposium on Geoinformatics (GEOINFO 2026), INPE. Full paper and oral presentation | Presented |
| 2027 | Perciani, Nascimento & Fushita. *Relationship between population density and vegetation cover in the São Paulo Metropolitan Region*. XXII Brazilian Symposium on Remote Sensing (SBSR 2027), Fortaleza. Adds the bivariate analysis; uses the updated 2022 population density | Accepted (poster) |
| 2025 | Perciani & Nascimento. Undergraduate research final report (CNPq, UFABC Call 01/2024) and poster at the XV Encontro de Iniciação Científica da UFABC | Completed |

Which part of the repository supports each paper:

| Analysis | Script | GEOINFO 2026 | SBSR 2027 |
|---|---|:---:|:---:|
| Population density per census tract | `scripts/population_density.py` | ✓ | ✓ |
| NDVI × PD correlation by density class | `scripts/correlation.py` | ✓ | ✓ |
| Priority map for green infrastructure | `scripts/priority_map.py` | ✓ | ✓ |
| LULC in five classes | `scripts/lulc.py` | ✓ | ✓ |
| Bivariate maps and 2010–2022 change | `scripts/bivariate_maps.py` | | ✓ |

## Data

| Data | Source | Years | Resolution |
|---|---|---|---|
| Annual average NDVI, Landsat-7 ETM+ | [Climate Engine](https://climateengine.org/) | 2000, 2010 | 30 m |
| Annual average NDVI, Landsat-9 OLI-2 | [Climate Engine](https://climateengine.org/) | 2022 | 30 m |
| Population by census tract | IBGE Demographic Census | 2010, 2022 | Census tract |
| Administrative boundaries | IBGE | — | Municipality / tract |
| Land use and land cover (LULC) | MapBiomas Collection 9 | 2000, 2010, 2022 | 30 m |

There is no correlation analysis for 2000 because tract-level population for that year was not
used; 2000 appears only in the NDVI and LULC maps.

What is in this repository ([`data/README.md`](data/README.md) describes every column):

- **Point samples** of NDVI and PD on a 250 m grid, 2010 and 2022 (127,135 points each).
- **2022 census tracts** with area, residents (V0001) and households (V0002), used to compute PD.
- **MapBiomas Collection 9** rasters clipped to the SPMR and the area of each class.
- **IBGE Statistical Grid** (200 m and 1 km cells), 2010 and 2022, with population, PD, DEGURBA
  class and share of IBGE Urbanized Areas per cell (`data/census/grid/`). These feed the
  re-analysis for the journal version, which is in progress; the results above do not use them yet.
- **Re-analysis, Phase B** (`results/reanalysis/phase_b/`): local Landsat-7 → Landsat-8 harmonization
  coefficients, MapBiomas Collection 11 transitions and data checks. The harmonized NDVI rasters and
  the table per grid cell are in release data-v2.0.
- **Re-analysis, Phase A** (`results/reanalysis/phase_a/`): correlations, thresholds, spatial
  autocorrelation and sensitivity tests on the IBGE grid, with density classes estimated from the
  data (20.7 and 158.9 inhab/ha) and MapBiomas class 24 as urban mask (`summary.md`, `summary_A5.md`);
  three cuts (whole SPMR, urban area, outside it) and the 2022 priority map with Priority 4
  (PD ≥ 158.9 inhab/ha and NDVI < 0.3), with ranking, concentration curve, robustness map and a sheet
  per municipality (`summary_A6.md`); Priority 4 split by householder income (Census 2022, lower
  third, R$ 1,800) and crossed with the favelas and urban communities of the 2022 Census
  (`summary_A8.md`). Validated by the author on 30 Dec 2026; the published results above are
  unchanged.
- **Re-analysis, Phase C1** (`results/reanalysis/phase_c/`): MapBiomas Collection 11 land-cover
  transitions 2000–2010–2022 in six classes (matrices, intensity analysis, municipalities, Sankey),
  summary in `summary_C1.md`. Validated by the author on 30 Dec 2026. Natural
  vegetation lost 307 km² net from 2000 to 2022 in Collection 11, the only collection used; the
  value depends on the MapBiomas collection (a test with Collection 9, not in this repository, gave
  −10.4 km²), which is reported as a limitation.
- **Re-analysis, Phase C2 and C3** (`results/reanalysis/phase_c/`): NDVI change 2000–2022 and
  2010–2022 above the noise of the harmonized series (`summary_C2.md`), hot spots of NDVI loss and
  gain with Getis-Ord Gi\* and a kernel map of the losses (`summary_C3.md`), and a reading for urban
  management that crosses the 2022 priority map with the NDVI change (`summary_planning.md`).
  Validated by the author on 30 Dec 2026.

### Full rasters

The full-resolution rasters (NDVI 2000/2010/2022, population density 2010/2022, priority map 2022)
are larger than GitHub allows in a repository. They are published as files attached to the
repository's [Releases](https://github.com/BrunoPerciani/regiao-metropolitana-de-sao-paulo/releases)
(GeoTIFF, EPSG:31983), with a description of each file and SHA-256 checksums:

- **data-v2.1** (re-analysis, English column names): the table per grid cell (`cells_long`) and the
  IBGE cell polygons with column and class names in English; values identical to data-v2.0.
- **data-v2.0** (re-analysis for the journal version, in progress): harmonized Landsat NDVI for the
  windows 1998–2002, 2008–2012 and 2020–2024, MapBiomas Collection 11 (1998–2024), the table per
  IBGE grid cell and window, and the IBGE cell polygons and Urbanized Areas.
- **data-v1.1** (current for the published papers): updated 2022 population density and priority map.
- **data-v1.0**: rasters as used in the GEOINFO 2026 paper.

## Method

![Methodological workflow](figures/fig02_methodology.png)

1. **NDVI**: annual average NDVI composites from Landsat, NDVI = (NIR − RED) / (NIR + RED),
   obtained from Climate Engine and mosaicked, reprojected and clipped in QGIS.
2. **Population density (PD)**: resident population of each census tract (IBGE; V0001 in 2022)
   divided by tract area (hectares), then rasterized at 30 m
   ([`scripts/population_density.py`](scripts/population_density.py)).
3. **Sampling**: a 250 m point grid over the SPMR; NDVI and PD values extracted at each point.
4. **Correlation**: points with missing values, NDVI outside [−1, 1] or PD = 0 are removed. PD is
   split into three classes: **low (< 47)**, **medium (47–95)** and **high (≥ 95 inhab/ha)**.
   The same limits are used for both years so they can be compared; they are consistent with
   the densities reported for suburban (up to about 100 inhab/ha) and urban fabrics
   (Pozzi & Small, 2002). See [`CHANGELOG.md`](CHANGELOG.md) for their origin.
   These are the limits of the GEOINFO 2026 and SBSR 2027 papers. The re-analysis for the journal
   version uses classes estimated on the IBGE grid (< 20.7, 20.7–158.9 and ≥ 158.9 inhab/ha; see
   [`docs/methodology.md`](docs/methodology.md), section 9).
   Within each class, Pearson's *r* and Spearman's *ρ* are computed (α = 0.05). The straight
   line in the scatterplots is a descriptive trend, not a causal model.
5. **LULC**: MapBiomas classes regrouped into native vegetation, agriculture and pasture,
   urban areas, water bodies and others.
6. **Priority map (2022)**: NDVI (low < 0.3, medium 0.3–0.6, high ≥ 0.6) and PD classes are
   combined (Code = 10 × NDVI class + PD class) in a matrix adapted from the Urban Neighborhood
   Green Index (Gupta et al., 2012). Low vegetation with medium/high density, or medium
   vegetation with high density, is **high priority**.
7. **Bivariate maps**: NDVI and PD split into tertiles of each year, combined in a 3 × 3 legend,
   plus a map of change in percentile rank between 2010 and 2022.

The full step-by-step description, including QGIS tools and the priority matrix, is in
[`docs/methodology.md`](docs/methodology.md).

## Reproduce the results

Requirements: Python 3.9 or newer.

```bash
git clone https://github.com/BrunoPerciani/regiao-metropolitana-de-sao-paulo.git
cd regiao-metropolitana-de-sao-paulo
pip install -r requirements.txt

python scripts/correlation.py      # correlation table and scatterplots (a few seconds)
python scripts/bivariate_maps.py   # bivariate maps and class shares
python scripts/lulc.py             # LULC in five classes and area per class
```

The priority map needs the full 2022 rasters from the latest release:

```bash
python scripts/priority_map.py ndvi_2022_landsat9.tif pd_2022_inhab_ha.tif
```

With the data-v1.1 rasters, the script reproduces the priority raster of the SBSR 2027 paper:
every pixel that has a code in both gets the same code, and the high-priority area is the same
(1,067 km²; 13 pixels of difference, at the edge of the NDVI data).

The population density layer can be rebuilt from the IBGE census-tract polygons
(not included, available from IBGE) and the table in `data/census/`:

```bash
python scripts/population_density.py TRACTS_2022.shp --reference ndvi_2022_landsat9.tif
```
The final map layouts (legends, scale bars, insets) were made in QGIS.

## Repository structure

```
├── data/
│   ├── sample_2010.csv, sample_2022.csv   NDVI and PD point samples (250 m grid)
│   ├── census/                            2022 census tracts: area, residents, households
│   │   └── grid/                          IBGE Statistical Grid 2010/2022 (re-analysis)
│   ├── lulc/                              MapBiomas C9 rasters and class areas
│   └── README.md                          Data dictionary
├── scripts/
│   ├── population_density.py              PD per census tract, rasterized and sampled
│   ├── gee/                               Earth Engine and IBGE extraction (re-analysis)
│   ├── robustness/                        Phase A and C analyses (re-analysis)
│   ├── correlation.py                     NDVI × PD correlation by density class
│   ├── bivariate_maps.py                  Bivariate maps and 2010–2022 change
│   ├── lulc.py                            LULC regrouped into five classes
│   └── priority_map.py                    Priority map for green infrastructure
├── notebooks/                             Executed notebooks of the re-analysis (phase_a/, phase_c/)
├── results/                               Outputs of the scripts (tables, plots, rasters)
│   └── reanalysis/                        Re-analysis for the journal version (phases A, B and C)
├── figures/                               Maps and workflow (priority map with updated data)
├── docs/methodology.md                    Step-by-step method
├── CHANGELOG.md                           Data and results updates
├── CITATION.cff                           Citation metadata
├── LICENSE                                MIT (code)
└── LICENSE-DATA.md                        CC BY 4.0 (samples, results, figures)
```

## Limitations

- Correlation describes association, not cause and effect.
- The 2000 and 2010 NDVI come from Landsat-7 and the 2022 NDVI from Landsat-9; the comparison
  between years assumes that the annual composites are comparable.
- Sample points on a regular grid are spatially close to each other, so they are not fully
  independent; *p*-values should be read with this in mind.

## How to cite

Please cite the SBSR 2027 paper, which uses the updated data, or the GEOINFO 2026 paper:

> Perciani, B. Z., Nascimento, V. F., & Fushita, A. T. (2027). Relationship between population
> density and vegetation cover in the São Paulo Metropolitan Region. In *Anais do XXII Simpósio
> Brasileiro de Sensoriamento Remoto (SBSR 2027)*. Fortaleza, CE, Brazil: INPE.

> Perciani, B. Z., Nascimento, V. F., & Fushita, A. T. (2026). Analysis of Population Density
> and Vegetation in the São Paulo Metropolitan Region. In *Proceedings of the XXVI Brazilian
> Symposium on Geoinformatics (GEOINFO 2026)*. São José dos Campos, SP, Brazil: INPE.

```bibtex
@inproceedings{Perciani2026GEOINFO,
  author    = {Perciani, Bruno Zomignani and Nascimento, Victor Fernandez and Fushita, Angela Terumi},
  title     = {Analysis of Population Density and Vegetation in the S{\~a}o Paulo Metropolitan Region},
  booktitle = {Proceedings of the XXVI Brazilian Symposium on Geoinformatics (GEOINFO 2026)},
  address   = {S{\~a}o Jos{\'e} dos Campos, SP, Brazil},
  year      = {2026}
}

@inproceedings{Perciani2027SBSR,
  author    = {Perciani, Bruno Zomignani and Nascimento, Victor Fernandez and Fushita, Angela Terumi},
  title     = {Relationship between population density and vegetation cover in the S{\~a}o Paulo Metropolitan Region},
  booktitle = {Anais do XXII Simp{\'o}sio Brasileiro de Sensoriamento Remoto (SBSR 2027)},
  address   = {Fortaleza, CE, Brazil},
  year      = {2027}
}
```

GitHub also offers a ready citation through the **"Cite this repository"** button (from `CITATION.cff`).
When reusing the land use data, also cite the MapBiomas Project (Collection 9).

## License

- Code (`scripts/`): [MIT](LICENSE)
- Point samples, results and figures: [CC BY 4.0](LICENSE-DATA.md)
- MapBiomas data in `data/lulc/`: MapBiomas' own terms (see [LICENSE-DATA.md](LICENSE-DATA.md))

## Authors and contact

- **Bruno Zomignani Perciani** (corresponding author), UFABC ·
  [ORCID 0009-0009-4558-6301](https://orcid.org/0009-0009-4558-6301) ·
  bruno.perciani@aluno.ufabc.edu.br
- **Victor Fernandez Nascimento** (supervisor), UFABC ·
  [ORCID 0000-0002-3311-8190](https://orcid.org/0000-0002-3311-8190)
- **Angela Terumi Fushita**, UFABC ·
  [ORCID 0000-0001-6595-708X](https://orcid.org/0000-0001-6595-708X)

**Funding:** this work was supported by CNPq, grants No. 139650/2024-5 and No. 161140/2026-2, and by the Federal
University of ABC (UFABC).

---

## Resumo em português

Este repositório reúne o código, os dados, os resultados e as figuras do projeto sobre
**vegetação (NDVI) e densidade populacional (DP) na Região Metropolitana de São Paulo (RMSP)**
em 2000, 2010 e 2022. Ele serve de base para todos os trabalhos do projeto: o artigo completo
do **GEOINFO 2026**, o artigo aceito no **SBSR 2027** e o relatório e o pôster da Iniciação
Científica (CNPq/UFABC).

**Atualização (10/12/2026):** a densidade populacional de 2022 foi recalculada com a população
residente de cada setor censitário (variável V0001 do IBGE). Por isso, os resultados de 2022 aqui
diferem da Tabela 5 do GEOINFO 2026; o artigo do SBSR 2027 já usa os dados atualizados.
Detalhes em [`CHANGELOG.md`](CHANGELOG.md).

Principais resultados:

- a área urbana cresceu entre 2000 e 2022 (de 1.716 para 1.948 km² no MapBiomas), sobretudo
  sobre agricultura e pastagem, e as áreas de NDVI baixo avançaram do centro para a periferia;
- a relação entre NDVI e DP não é linear: é negativa e moderada só nas áreas de baixa densidade
  (DP < 47 hab/ha; r = −0,47 em 2022) e fraca ou próxima de zero nas faixas média e alta;
- as zonas de alta prioridade para infraestrutura verde (cerca de 1.067 km² em 2022) se concentram no centro da metrópole
  e em núcleos urbanos periféricos, como Itaquaquecetuba e Embu das Artes.

Para reproduzir: `pip install -r requirements.txt` e depois `python scripts/correlation.py`,
`python scripts/bivariate_maps.py` e `python scripts/lulc.py`. O passo a passo completo do
método está em [`docs/methodology.md`](docs/methodology.md) e a descrição dos dados em
[`data/README.md`](data/README.md).
