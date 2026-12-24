# Phase C, step 3 (C3): hot spots of NDVI loss and gain

Getis-Ord Gi\* on the mean NDVI change of 200 m cells, neighbourhood of 1 km, two-sided test at 5% with FDR correction. The
kernel density of the losses is only a visual complement.
Notebook: `notebooks/phase_c/03_loss_hotspots.ipynb`. Functions: `scripts/robustness/phase_c_hotspots.py` and `phase_c_hotspot_figures.py`.

## Main result: the common core

The area of the hot spots depends on the radius, so the result to interpret is the **core**: the cells that are hot spots with every
radius tested (400 m, 600 m, 1, 2 and 3 km). The 1 km version is beside it.

| Period | Scope | Loss core (km²) | % of the scope | % of all the loss there | Mean change | Hot spots, 1 km (km²) |
|---|---|---:|---:|---:|---:|---:|
| 2010–2022 | Whole SPMR | 377.5 | 4.9% | 28.0% | −0.088 | 1,447.4 |
| | Urban area (IBGE 2022) | 86.7 | 3.9% | 19.4% | −0.162 | 311.0 |
| 2000–2022 | Whole SPMR | 404.4 | 5.3% | 30.9% | −0.094 | 1,511.8 |
| | Urban area (IBGE 2022) | 102.1 | 4.6% | 22.6% | −0.202 | 345.8 |

In 2010–2022, **5% of the SPMR holds 28% of the loss**. The core is mostly in São Paulo (77.9 km²), Guarulhos (50.3), Cotia (31.6),
Cajamar (28.0), Itaquaquecetuba (26.9) and Santana de Parnaíba (24.6).

**Denominator.** The percentages are over the valid area (no water and no pixels without data): 7,672.3 km² in the SPMR in
2010–2022. Over the 7,946.95 km² of the study area, the 1,447.4 km² would be 18.2%, not 18.9%.

## Results with the 1 km neighbourhood

| Period | Scope | Loss hot spots (km²) | % of the scope | % of all the loss there | Gain hot spots (km²) |
|---|---|---:|---:|---:|---:|
| 2010–2022 | Whole SPMR | 1,447.4 | 18.9% | 52.4% | 1,808.3 |
| | Urban area (IBGE 2022) | 311.0 | 14.0% | 36.9% | 534.7 |
| 2000–2022 | Whole SPMR | 1,511.8 | 19.7% | 57.5% | 2,040.4 |
| | Urban area (IBGE 2022) | 345.8 | 15.6% | 41.4% | 548.0 |

"All the loss" is the loss above the C2 threshold.

- **Loss forms a ring around the consolidated city.** The three largest hot spots of 2010–2022 are Guarulhos, the east of São Paulo
  and Itaquaquecetuba (407 km²); Cajamar and Santana de Parnaíba (146 km²); and Franco da Rocha, Caieiras and Francisco Morato
  (132 km²).
- **By municipality (2010–2022):** São Paulo (298.5 km²), Guarulhos (135.6) and Cotia (104.7) have the largest area in loss hot
  spots; Ferraz de Vasconcelos (80%), Poá (78%) and Itaquaquecetuba (72%) have the largest share of their territory.
- **The kernel map (radius of 2 km) shows the same places.** On average, 12.8% of the surrounding land lost NDVI inside the
  loss hot spots, against 3.9% in the cells that are not significant.

## Cautions for the text

1. **Say where, not how much.** The place of the hot spots is stable, but their area depends on the radius: 548 km² with
   400 m, 1,447 with 1 km and 2,521 with 3 km (2010–2022, whole SPMR). Use the core for areas. The severe test leaves 233 km².
2. **Gi\* tests against a random arrangement of the cells.** NDVI change is spatially autocorrelated almost everywhere, so many
   neighbourhoods pass. The severe test divides the z-scores by their own spread and keeps only what stands out from that.
3. **A hot spot is not an area cleared from end to end.** Inside the loss hot spots of 2010–2022, 14.8% of the land lost NDVI above
   the threshold and the mean change is −0.036.
4. **Gain hot spots are weak.** Their mean change in 2010–2022 is +0.026 and only 34 km² pass the severe test. In the urban area,
   the large one over central São Paulo has a small change: it stands out because the rest of the city fell. In 2000–2022
   part of the gain may be the rise without a known cause (C2, caution 4). Do not present them as proven recovery of vegetation. They are only in the supplementary maps.
5. **Each scope has its own reference.** The mean of the urban area is lower than that of the SPMR, so the two maps differ.
6. **The kernel map has no significance**, and its look depends on the radius (`C3_kernel_radius_test.png`).

## Choices

The plan set Gi\* on the cells with FDR. These details were needed to run it. Bruno accepted the 1 km
neighbourhood and the 2 km kernel on 24 December 2026:

- neighbourhood of **1 km** (tests: 400 m, 600 m, 2 and 3 km);
- in the rural 1 km cells of the Grid, the 200 m lattice goes on, so all units have the same size (test: without that area);
- a loss hot spot must also have a negative mean change, and a gain one a positive, because Gi\* only says "below the mean";
- kernel: quartic, radius of **2 km** (tests: 1 and 5 km).

## Sensitivity (loss hot spots, whole SPMR, 2010–2022)

| Test | km² | % of the main hot spots kept |
|---|---:|---:|
| Main | 1,447.4 | 100.0 |
| Radius 400 m / 600 m | 547.6 / 898.9 | 32.7 / 56.0 |
| Radius 2 km / 3 km | 2,193.9 / 2,521.4 | 86.4 / 82.4 |
| FDR valid for any dependence (Benjamini-Yekutieli) | 1,033.2 | 71.4 |
| Bonferroni | 564.7 | 39.0 |
| Common core of all radii | 377.5 | 26.1 |
| Severe test | 232.7 | 16.1 |
| 1 km cells, radius 2 km | 725.4 | 43.4 |
| Valid pixels ≥ 75% | 1,432.3 | 98.2 |
| Without the area of the 1 km Grid cells | 986.3 | 67.9 |
| Without pixels that changed class in the window | 1,367.3 | 78.8 |
| Dry-season NDVI / single-year NDVI | 1,589.6 / 1,383.3 | 90.3 / 71.3 |

## Checks

- The mean change of the lattice cells matches the Phase B table: r = 0.996 (2010–2022) and 0.997 (2000–2022) in 128,603 and
  128,509 cells.
- The Gi\* z-scores are equal to those of the `esda` library in 7,755 cells of 1 km (largest difference: 7 × 10⁻¹³).

## References

Getis & Ord (1992); Ord & Getis (1995); Benjamini & Hochberg (1995); Caldas de Castro & Singer (2006), as in the methodology.
The Benjamini-Yekutieli correction, used only as a test, is Benjamini & Yekutieli (2001) [to check before citing].

## Files (`C3_*`)

| File | Content |
|---|---|
| `hotspot_areas.csv` | Area, loss, gain and mean change by period, scope and class |
| `common_core.csv` | The common core, same columns |
| `hotspot_municipalities.csv` | Area in loss and gain hot spots, and in the common core (`loss_core`), by municipality |
| `largest_hotspots.csv` | The ten largest of each type and period |
| `sensitivity.csv` | All the tests |
| `hotspot_map.png`, `hotspot_map_urban.png` | Maps of the two main scopes; loss only, the common core is the darkest tone |
| `hotspot_map_with_gain.png`, `hotspot_map_urban_with_gain.png` | The same with the gain hot spots (supplement) |
| `kernel_loss_map.png`, `kernel_radius_test.png` | Kernel density of the losses |
