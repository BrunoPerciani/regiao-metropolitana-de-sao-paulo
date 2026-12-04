# Population Density and Vegetation in the São Paulo Metropolitan Region

Research project on how **vegetation (NDVI)** relates to **population density** in the
São Paulo Metropolitan Region (SPMR), Brazil, in **2000, 2010 and 2022**, and on where green
urban infrastructure is most needed. This repository gathers the code, data, results and
figures behind all the papers and presentations of the project.

Bruno Zomignani Perciani · Victor Fernandez Nascimento · Angela Terumi Fushita
Laboratório de Gestão de Riscos (LABGRIs), Universidade Federal do ABC (UFABC)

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
3. **High-priority zones** concentrate in the central core and in peripheral urban centres such as
   Itaquaquecetuba and Embu das Artes.

Correlation between NDVI and population density (PD), by density class
(reproduced by [`scripts/correlation.py`](scripts/correlation.py)):

| Year | PD class (inhab/ha) | N points | Pearson *r* | Spearman *ρ* |
|---|---|---:|---:|---:|
| 2010 | Low (< 47) | 98,550 | −0.422 | −0.470 |
| 2010 | Medium (47–95) | 5,983 | −0.171 | −0.162 |
| 2010 | High (≥ 95) | 12,107 | −0.027 | −0.073 |
| 2022 | Low (< 47) | 101,460 | −0.605 | −0.470 |
| 2022 | Medium (47–95) | 8,123 | −0.056 | −0.052 |
| 2022 | High (≥ 95) | 2,888 | −0.017 (n.s.) | 0.001 (n.s.) |

All coefficients are significant at α = 0.05 except those marked *n.s.*
(high class in 2022: *p* = 0.372 for Pearson and *p* = 0.963 for Spearman).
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
| 2026 | Perciani, Nascimento & Fushita. *Analysis of Population Density and Vegetation in the São Paulo Metropolitan Region*. XXVI Brazilian Symposium on Geoinformatics (GEOINFO 2026), INPE. Full paper and oral presentation | Accepted |
| 2027 | Perciani, Nascimento & Fushita. *Relationship Between Population Density and Vegetation Cover in the São Paulo Metropolitan Region*. XXII Brazilian Symposium on Remote Sensing (SBSR 2027). Adds the bivariate analysis | Submitted |
| 2025 | Perciani & Nascimento. Undergraduate research final report (CNPq, UFABC Call 01/2024) and poster at the XV Encontro de Iniciação Científica da UFABC | Completed |

Which part of the repository supports each paper:

| Analysis | Script | GEOINFO 2026 | SBSR 2027 |
|---|---|:---:|:---:|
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
- **MapBiomas Collection 9** rasters clipped to the SPMR and the area of each class.

### Full rasters

The full-resolution rasters (NDVI 2000/2010/2022, population density 2010/2022, priority map 2022)
are larger than GitHub allows in a repository. They are published as files attached to the release
[**data-v1.0**](https://github.com/BrunoPerciani/regiao-metropolitana-de-sao-paulo/releases/tag/data-v1.0)
(GeoTIFF, EPSG:31983, ~92 MB in total), with a description of each file and SHA-256 checksums.

## Method

![Methodological workflow](figures/fig02_methodology.png)

1. **NDVI**: annual average NDVI composites from Landsat, NDVI = (NIR − RED) / (NIR + RED),
   obtained from Climate Engine and mosaicked, reprojected and clipped in QGIS.
2. **Population density (PD)**: census population divided by tract area (hectares), then rasterized.
3. **Sampling**: a 250 m point grid over the SPMR; NDVI and PD values extracted at each point.
4. **Correlation**: points with missing values, NDVI outside [−1, 1] or PD = 0 are removed. PD is
   split into three classes: **low (< 47)**, **medium (47–95)** and **high (≥ 95 inhab/ha)**.
   The limits 47 and 95 are the tertiles (equal-count classes) of census-tract PD in 2022
   (47.3 and 94.7, rounded) and were kept fixed for 2010 so the years can be compared.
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

The priority map needs the full 2022 rasters from the release:

```bash
python scripts/priority_map.py ndvi_2022_landsat9.tif pd_2022_inhab_ha.tif
```

With the 2022 rasters, the script matches the QGIS result used in the papers for 96.9% of the
pixels, and the high-priority zones overlap at 97.9%; see [`docs/methodology.md`](docs/methodology.md).
The final map layouts (legends, scale bars, insets) were made in QGIS.

## Repository structure

```
├── data/
│   ├── sample_2010.csv, sample_2022.csv   NDVI and PD point samples (250 m grid)
│   ├── lulc/                              MapBiomas C9 rasters and class areas
│   └── README.md                          Data dictionary
├── scripts/
│   ├── correlation.py                     NDVI × PD correlation by density class
│   ├── bivariate_maps.py                  Bivariate maps and 2010–2022 change
│   ├── lulc.py                            LULC regrouped into five classes
│   └── priority_map.py                    Priority map for green infrastructure
├── results/                               Outputs of the scripts (tables, plots, rasters)
├── figures/                               GEOINFO 2026 paper figures 1–6
├── docs/methodology.md                    Step-by-step method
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

Please cite the GEOINFO 2026 paper:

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

**Funding:** CNPq (undergraduate research grant nº 139650/2024-5). The authors thank UFABC for
institutional support.

---

## Resumo em português

Este repositório reúne o código, os dados, os resultados e as figuras do projeto sobre
**vegetação (NDVI) e densidade populacional (DP) na Região Metropolitana de São Paulo (RMSP)**
em 2000, 2010 e 2022. Ele serve de base para todos os trabalhos do projeto: o artigo completo
do **GEOINFO 2026** (aceito), o manuscrito submetido ao **SBSR 2027** e o relatório e o pôster
da Iniciação Científica (CNPq/UFABC).

Principais resultados:

- a área urbana cresceu entre 2000 e 2022 (de 1.716 para 1.948 km² no MapBiomas), sobretudo
  sobre agricultura e pastagem, e as áreas de NDVI baixo avançaram do centro para a periferia;
- a relação entre NDVI e DP não é linear: é negativa e forte só nas áreas de baixa densidade
  (DP < 47 hab/ha) e fica próxima de zero nas faixas média e alta;
- as zonas de alta prioridade para infraestrutura verde se concentram no centro da metrópole
  e em núcleos urbanos periféricos, como Itaquaquecetuba e Embu das Artes.

Para reproduzir: `pip install -r requirements.txt` e depois `python scripts/correlation.py`,
`python scripts/bivariate_maps.py` e `python scripts/lulc.py`. O passo a passo completo do
método está em [`docs/methodology.md`](docs/methodology.md) e a descrição dos dados em
[`data/README.md`](data/README.md).
