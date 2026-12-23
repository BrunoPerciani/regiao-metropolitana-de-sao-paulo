# IBGE Statistical Grid of the SPMR, 2010 and 2022

One row per cell of the IBGE Statistical Grid that touches the 39 municipalities, with the census
population and population density (PD). Built by [`scripts/gee/prepare_ibge.py`](../../../scripts/gee/prepare_ibge.py)
from files downloaded from IBGE on 22 December 2026 (São Paulo time).

| File | Content |
|---|---|
| `cells_2010.csv` | 135,569 cells: 132,685 of 200 m and 2,884 of 1 km |
| `cells_2022.csv` | 143,209 cells: 140,651 of 200 m and 2,558 of 1 km |
| `totals.json` | Checks: areas, number of cells and population. `cells_by_degurba` counts 200 m and 1 km cells together |

## Fields

| Field | Meaning |
|---|---|
| `ID_UNICO` | IBGE cell identifier (`200ME…N…` or `1KME…N…`) |
| `pop` | Residents in the cell (IBGE field `POP` in 2010, `TOTAL` in 2022) |
| `tamanho_celula` | Cell side in metres: 200 or 1000 |
| `frac_rmsp` | Fraction of the cell inside the SPMR (border cells are below 1) |
| `dp_hab_ha` | PD in inhabitants per hectare: `pop` / 4 ha or 100 ha |
| `CD_MUN` | Municipality of the cell centre (nearest one when the centre is outside the SPMR) |
| `classe_degurba` | DEGURBA level 2 in the year of the grid: 11 very low density rural, 12 low density rural, 13 rural cluster, 21 suburban, 22 semi-dense urban cluster, 23 dense urban cluster, 30 urban centre |
| `frac_area_urbanizada_2019`, `_2022` | Fraction of the cell inside the IBGE Urbanized Areas (dense + sparse; empty subdivisions are left out) |

**Coordinates.** The CSV files have no geometry. The cells are squares in the IBGE Albers
equal-area projection (SIRGAS 2000; central meridian −54°, latitude of origin −12°, standard
parallels −2° and −22°, false easting 5,000,000 m, false northing 10,000,000 m). Join them to the
IBGE grid by `ID_UNICO`, or run the script to get the polygons.

## Read before comparing the two censuses

- **2010 total.** The cells with centre in the SPMR add up to 19,197,288 residents, against
  19,601,264 in the 2010 census tracts used in this project (−2.1%). IBGE (2016) states that census
  records without location are not represented in the 2010 grid, and that part of the population was
  allocated by disaggregation rather than by address. In 2022 the grid adds up to 20,719,588,
  against 20,731,920 in the tracts (−0.06%).
- **Cell size.** Some 1 km cells of 2010 were split into 200 m cells in 2022.

## Sources (IBGE)

- Statistical Grid 2010: <https://geoftp.ibge.gov.br/recortes_para_fins_estatisticos/grade_estatistica/censo_2010/>
- Statistical Grid 2022: <https://geoftp.ibge.gov.br/recortes_para_fins_estatisticos/grade_estatistica/censo_2022/grade_estatistica/>
- Urbanized Areas 2022 and 2019 (revised): <https://geoftp.ibge.gov.br/organizacao_do_territorio/tipologias_do_territorio/areas_urbanizadas_do_brasil/2022/Shapefile/>
- DEGURBA 2010 and 2022: <https://geoftp.ibge.gov.br/organizacao_do_territorio/tipologias_do_territorio/DEGURBA/>
- Municipalities 2022: <https://geoftp.ibge.gov.br/organizacao_do_territorio/malhas_territoriais/malhas_municipais/municipio_2022/UFs/SP/>

These are IBGE data and keep IBGE's terms: cite IBGE when reusing them.
