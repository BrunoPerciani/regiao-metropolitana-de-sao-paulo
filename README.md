# Population Density and Vegetation in the São Paulo Metropolitan Region

Code, data samples and results of the paper **"Analysis of Population Density and Vegetation in
the São Paulo Metropolitan Region"**, presented at the
**XXVI Brazilian Symposium on Geoinformatics (GEOINFO 2026)**, INPE, São José dos Campos, Brazil.

Bruno Zomignani Perciani · Victor Fernandez Nascimento · Angela Terumi Fushita
Laboratório de Gestão de Riscos (LABGRIs), Universidade Federal do ABC (UFABC)

[🇧🇷 Resumo em português](#resumo-em-português) ·
[Key findings](#key-findings) ·
[Reproduce the results](#reproduce-the-results) ·
[How to cite](#how-to-cite)

---

## In one minute

Green areas make cities cooler, cleaner and healthier. As a city grows, does it lose vegetation
at the same pace everywhere? We looked at the **São Paulo Metropolitan Region** (39 municipalities,
about 21 million people) using satellite images and census data for **2000, 2010 and 2022**.

- **Vegetation** was measured with **NDVI**, a satellite index that goes from −1 to 1:
  the higher the value, the more (and greener) vegetation.
- **Population density** was measured as **inhabitants per hectare** for each census tract.

**Main message:** vegetation falls sharply where a neighbourhood *starts* to densify
(below about 47 inhabitants per hectare). In already dense areas there is little green left to
lose, so the relationship flattens out. The paper also maps the places where adding green
infrastructure (parks, street trees, green roofs) is most urgent.

![High-priority zones for green urban infrastructure in 2022](figures/fig06_priority_zones_2022.jpg)
*High-priority zones for green urban infrastructure in the SPMR, 2022 (purple: high population
density with little vegetation). Source: the authors (2026).*

## Key findings

1. **Vegetation declined as the urban area expanded** between 2000 and 2022. The urban core
   (São Paulo, Guarulhos, Osasco, Santo André, São Bernardo do Campo, Diadema) has low NDVI,
   while peripheral and protected areas (e.g. Cajamar, Mairiporã, Cotia, Juquitiba) keep their cover.
2. **The NDVI–density relationship is non-linear.** It is clearly negative only in low-density
   areas and close to zero in medium- and high-density areas (saturation).
3. **High-priority zones** concentrate in the central core and in peripheral urban centres such as
   Itaquaquecetuba and Embu das Artes.

Correlation between NDVI and population density (PD), by density class
(Table 5 of the paper, reproduced by [`scripts/correlation.py`](scripts/correlation.py)):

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
Exact values and *p*-values are in [`results/correlation/correlation_summary.csv`](results/correlation/correlation_summary.csv).

![NDVI versus population density by density class](results/correlation/ndvi_pd_scatter.png)

<details>
<summary><b>More figures: study area, NDVI and land use maps</b></summary>

![Study area](figures/fig01_study_area.jpg)
*Location of the São Paulo Metropolitan Region (SPMR).*

![Average NDVI 2000, 2010, 2022](figures/fig03_ndvi_2000_2010_2022.jpg)
*Average NDVI in 2000, 2010 and 2022.*

![Land use and land cover 2000, 2010, 2022](figures/fig04_lulc_2000_2010_2022.jpg)
*Land use and land cover (MapBiomas Collection 9) in 2000, 2010 and 2022.*

Source of all figures: the authors (2026).
</details>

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

This repository includes the **point samples** used in the correlation (2010 and 2022).
The full rasters and shapefiles are not included because of their size; see
[`data/README.md`](data/README.md) for the column descriptions and where to get the original data.

## Method

![Methodological workflow](figures/fig02_methodology.png)

1. **NDVI**: annual average composites from Landsat (Climate Engine), processed in QGIS.
   NDVI = (NIR − RED) / (NIR + RED).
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
   combined in a matrix adapted from the Urban Neighborhood Green Index (Gupta et al., 2012).
   Low vegetation with medium/high density, or medium vegetation with high density,
   is **high priority**. Code = NDVI class × 10 + PD class.

## Reproduce the results

Requirements: Python 3.9 or newer.

```bash
git clone https://github.com/BrunoPerciani/regiao-metropolitana-de-sao-paulo.git
cd regiao-metropolitana-de-sao-paulo
pip install -r requirements.txt

# Table 5 and the scatterplots (about 10 seconds)
python scripts/correlation.py
```

This writes `results/correlation/correlation_summary.csv` and
`results/correlation/ndvi_pd_scatter.png`, and prints the table above.

The maps (NDVI, LULC, PD and priority zones) were produced in QGIS from the full rasters and
are not regenerated by the scripts.

### Exploratory extension: bivariate maps

[`scripts/bivariate_maps.py`](scripts/bivariate_maps.py) builds bivariate maps of NDVI × PD for
2010 and 2022 and of their change between the two years. It is **not part of the GEOINFO 2026
paper** and uses tertiles of the sampled values instead of the fixed 47/95 limits.

```bash
python scripts/bivariate_maps.py
```

Outputs are in [`results/bivariate/`](results/bivariate/).

## Repository structure

```
├── data/                     Point samples (2010, 2022) and data dictionary
├── scripts/
│   ├── correlation.py        NDVI × PD correlation by density class (paper, Table 5)
│   └── bivariate_maps.py     Exploratory bivariate maps (not in the paper)
├── results/
│   ├── correlation/          Correlation table and scatterplots
│   └── bivariate/            Bivariate maps and class shares
├── figures/                  Paper figures (maps and workflow)
├── CITATION.cff              Citation metadata
├── LICENSE                   MIT (code)
└── LICENSE-DATA.md           CC BY 4.0 (data, results and figures)
```

## Limitations

- Correlation describes association, not cause and effect.
- The 2000 and 2010 NDVI come from Landsat-7 and the 2022 NDVI from Landsat-9; the comparison
  between years assumes that the annual composites are comparable.
- Sample points on a regular grid are spatially close to each other, so they are not fully
  independent; *p*-values should be read with this in mind.

## How to cite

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

## License

- Code (`scripts/`): [MIT](LICENSE)
- Data samples, results and figures: [CC BY 4.0](LICENSE-DATA.md)

## Authors and contact

- **Bruno Zomignani Perciani** (corresponding author), UFABC ·
  [ORCID 0009-0009-4558-6301](https://orcid.org/0009-0009-4558-6301) ·
  bruno.perciani@aluno.ufabc.edu.br
- **Victor Fernandez Nascimento** (supervisor), UFABC ·
  [ORCID 0000-0002-3311-8190](https://orcid.org/0000-0002-3311-8190)
- **Angela Terumi Fushita**, UFABC ·
  [ORCID 0000-0001-6595-708X](https://orcid.org/0000-0001-6595-708X)

**Funding:** CNPq (grant nº 139650/2024-5). The authors thank UFABC for institutional support.

---

## Resumo em português

Este repositório reúne o código, as amostras de dados e os resultados do artigo
**"Analysis of Population Density and Vegetation in the São Paulo Metropolitan Region"**,
apresentado no **XXVI Simpósio Brasileiro de Geoinformática (GEOINFO 2026)**, no INPE.

O estudo usa imagens Landsat (NDVI médio anual) e dados do Censo do IBGE para analisar a
vegetação e a densidade populacional (DP) na Região Metropolitana de São Paulo (RMSP) em 2000,
2010 e 2022. Os principais resultados são:

- a vegetação diminuiu com a expansão urbana entre 2000 e 2022;
- a relação entre NDVI e DP não é linear: é negativa e forte só nas áreas de baixa densidade
  (DP < 47 hab/ha) e fica próxima de zero nas faixas média e alta;
- as zonas de alta prioridade para infraestrutura verde se concentram no centro da metrópole
  e em núcleos urbanos periféricos, como Itaquaquecetuba e Embu das Artes.

Para reproduzir a Tabela 5 do artigo: `pip install -r requirements.txt` e
`python scripts/correlation.py`. A descrição das colunas das amostras está em
[`data/README.md`](data/README.md).
