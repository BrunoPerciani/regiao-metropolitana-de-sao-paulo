# Data and figures license: CC BY 4.0

The point samples in `data/` (`sample_2010.csv`, `sample_2022.csv`), the results in `results/`
and the figures in `figures/` are © 2026 Bruno Zomignani Perciani, Victor Fernandez Nascimento and Angela Terumi Fushita,
and are licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.

You may share and adapt this material for any purpose, including commercially,
as long as you give appropriate credit (cite the paper, see `CITATION.cff`),
provide a link to the license and indicate if changes were made.

Full legal text: https://creativecommons.org/licenses/by/4.0/legalcode

The LULC rasters and areas in `results/lulc/` are derived from MapBiomas data; when reusing them,
also cite the MapBiomas Project (see below).

The code in `scripts/` is licensed separately under the MIT License (see `LICENSE`).

## Third-party sources

The samples were derived from public datasets, which keep their own terms:

- Landsat-7 ETM+ and Landsat-9 OLI-2 imagery (USGS/NASA), accessed through Climate Engine.
- Demographic Census 2010 and 2022 and territorial boundaries: IBGE. `data/census/` reproduces
  IBGE 2022 census-tract counts (area, residents, households) for the SPMR; cite IBGE when reusing them.
- IBGE Statistical Grid 2010 and 2022, IBGE Urbanized Areas (2019 and 2022) and IBGE DEGURBA
  classification: `data/census/grid/` reproduces and summarizes these IBGE datasets for the SPMR.
  They keep IBGE's terms, not this repository's license; cite IBGE when reusing them.
- Land use and land cover: MapBiomas Project, Collection 9. The files in `data/lulc/` are
  MapBiomas data, redistributed under MapBiomas' own open license and
  [terms of use](https://sites.mapbiomas.org/conheca-o-mapbiomas/termos-de-uso/), not under this repository's license.
  Cite as: MapBiomas Project, Collection 9 of the Annual Series of Land Use and Land Cover Maps of Brazil.
  The re-analysis (`results/reanalysis/`, release data-v2.0) uses MapBiomas Collection 11 under the same terms.
- Landsat-5, 7, 8 and 9 Collection 2 surface reflectance (USGS), processed in Google Earth Engine, for the
  re-analysis NDVI (release data-v2.0).
