# Phase C, step 1 (C1): land-cover transitions 2000–2010–2022

MapBiomas Collection 11, six classes, cross-tabulated pixel by pixel over the whole SPMR (7,946.92 km²; IBGE: 7,946.95 km²).
Notebook: `notebooks/phase_c/01_transitions_and_sankey.ipynb`. Functions: `scripts/robustness/phase_c_transitions.py` and `phase_c_figures.py`.

## Results (whole SPMR)

| Class | 2000 (km²) | 2010 (km²) | 2022 (km²) | Net 2000–2010 | Net 2010–2022 |
|---|---:|---:|---:|---:|---:|
| Natural vegetation | 3,930.3 | 3,753.5 | 3,623.2 | −176.7 | −130.3 |
| Forest plantation | 86.9 | 168.5 | 219.1 | +81.6 | +50.6 |
| Farming | 1,882.2 | 1,824.4 | 1,760.2 | −57.9 | −64.1 |
| Urban area | 1,757.8 | 1,899.1 | 2,041.2 | +141.3 | +142.1 |
| Water | 249.0 | 255.2 | 245.1 | +6.2 | −10.1 |
| Other non-vegetated | 40.7 | 46.2 | 58.0 | +5.4 | +11.8 |

- **The city grew mostly over farming:** 114.4 of the 147.4 km² gained in 2000–2010 (78%) and 119.4 of 148.2 km² in
  2010–2022 (81%). Natural vegetation gave 31.5 (21%) and 27.8 km² (19%).
- **Natural vegetation lost 307 km² net in 22 years (−7.8%).** Most of the gross loss went to farming: 278.5 of 377.7 km²
  (74%) and 264.1 of 340.3 km² (78%).
- **The net change hides a lot of swap:** natural vegetation lost 377.7 km² and gained 201.0 km² in 2000–2010 (340.3 and
  210.0 km² in 2010–2022).
- **The pace of change slowed:** 0.98% of the SPMR per year in 2000–2010 and 0.80% in 2010–2022. Urban gain went from 14.7
  to 12.4 km² per year.
- **Intensity:** urban expansion takes farming 2.6 and 2.7 times more than it would if it grew evenly over all non-urban
  land, and natural vegetation only 0.3 times.
- **Forest plantation went from 87 to 219 km²**, with the largest increase in Salesópolis in both periods. Grouped with native
  vegetation, as in the published version, it would hide part of the loss.
- **Municipalities:** the largest net losses of natural vegetation were in Salesópolis and Cajamar (2000–2010) and in São
  Paulo and São Bernardo do Campo (2010–2022). Cajamar lost 19% and then 18% of its own.

## Cautions for the text

1. **Mosaic of Uses.** From 81% to 90% of the flows between natural vegetation and farming, in both directions, and 87% of the
   farming that became urban go through code 21, in which MapBiomas does not separate pasture from agriculture. These numbers
   do not support "forest became cropland (or pasture)".
2. **Back and forth.** 19.7% of what changed in 2000–2010 was back to its original class in 2022 (153.6 km²). It may be real
   rotation or classification error; these data do not separate the two. Almost all of it (120.9 km²) is between natural
   vegetation and farming.
3. **Forest plantation in the Sankey diagram.** No origin of forest plantation reaches 1% of the SPMR (79.5 km²). Its gains are
   an exception to that rule and are shown apart: +83.7 km² in 2000–2010 (46.8 from natural vegetation and 36.9 from farming) and
   +61.8 km² in 2010–2022 (30.9 and 30.8). These are gross gains; the net changes are +81.6 and +50.6. The other small
   transitions add up to 118.2 and 124.7 km² in "Other transitions". The caption must state the exception.
4. **Urban area of 2022.** The fixed boundary uses the IBGE Urbanized Areas. Class 24 of 2022, the main mask of the
   NDVI × density analysis, does not work here: everything inside it ends as "urban" by definition. Even with IBGE, the
   boundary selects areas that ended up urban, so it does not measure the typical loss of the SPMR. Inside it, natural
   vegetation fell from 145.3 to 56.1 km².
5. **Collection 11 × Collection 9.** The urban area is now 1,758 → 2,041 km²; the published papers say 1,716 → 1,948.
6. **No mapping error.** Areas are pixel counts, without confidence intervals. Small transitions need caution.

## Check

The 1,889 transitions of the two periods (SPMR, urban area and 39 municipalities) are equal to those of
`phase_b/transitions.csv`, made earlier by another script (largest difference: 0.00005 km², the rounding). The grouping of
the classes is the same in both, so this checks the calculation, not the choice of classes.

## Files

| File | Content |
|---|---|
| `C1_transition_matrices.csv` | from, to, km², % of the scope, % of the origin; SPMR, urban area and 39 municipalities; includes the direct 2000–2022 |
| `C1_gain_loss_swap.csv` | Gain, loss, net, swap and persistence by class |
| `C1_intensity_*.csv` | Intensity by period, class and transition (% per year) |
| `C1_municipalities.csv` | Net changes by municipality and period |
| `C1_trajectories_2000_2010_2022.csv`, `C1_mosaic_weight.csv` | Basis of cautions 1 and 2 |
| `C1_sankey.png/.svg`, `C1_transition_map.png` | Sankey diagram and map of the main transitions |
