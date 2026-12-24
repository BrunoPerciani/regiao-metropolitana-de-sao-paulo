# Phase C, step 2 (C2): NDVI change above the noise

Harmonized mean NDVI of 5-year windows (Phase B), 30 m. Only changes larger than the greater of 2σ of the pseudo-invariant
pixels and 0.03 count. Pixels that are water in either year are left out.
Notebook: `notebooks/phase_c/02_ndvi_change.ipynb`. Functions: `scripts/robustness/phase_c_ndvi_change.py` and `phase_c_change_figures.py`.

## Main result

| Period (threshold) | Scope | Loss (km²) | Gain (km²) | Net (km²) | Loss | Gain |
|---|---|---:|---:|---:|---:|---:|
| 2010–2022 (±0.109) | Whole SPMR | 408.1 | 287.3 | −120.8 | 5.3% | 3.7% |
| | Urban area (IBGE 2022) | 223.5 | 130.6 | −92.9 | 10.1% | 5.9% |
| | Outside the urban area | 184.6 | 156.7 | −27.9 | 3.4% | 2.9% |
| 2000–2022 (±0.145) | Whole SPMR | 364.7 | 469.8 | +105.1 | 4.8% | 6.1% |
| | Urban area (IBGE 2022) | 239.3 | 160.0 | −79.3 | 10.8% | 7.2% |
| | Outside the urban area | 125.3 | 309.8 | +184.4 | 2.3% | 5.7% |

- **In the urban area, loss exceeds gain in every version of the calculation** (the main one and 7 different tests, in both
  periods). It is the firmest result of this step.
- **For the whole SPMR, the sign of the net change is not firm.** It changes with the threshold, the series and the
  correction of the mean. The text must not say that the SPMR "lost" or "gained" vegetation overall.
- **The loss is in the expansion.** Inside the 2022 urban area, what was already urban in 2000 almost broke even in 2010–2022
  (loss of 106.2 and gain of 101.0 km²). The rest, 24% of the area, holds 52% of the loss (117.3 km²; 22% of it lost NDVI).
- **Transitions** (2010–2022, without pixels that changed class inside the windows): from farming to urban, 52% of the area
  lost NDVI above the threshold. Where natural vegetation remained, 0.4%.
- **Density** (2010–2022, urban area, 2010 class): loss covered 15.3% of the area below 20.7 inhab/ha, 7.5% between 20.7 and
  158.9 and 2.7% from 158.9 up. In cells without population, 19.5%.
- **Municipalities** (2010–2022): the largest shares of loss are Itaquaquecetuba (17.0%), Vargem Grande Paulista (12.9%) and
  Ferraz de Vasconcelos (12.7%). The largest negative net changes in km² are Cotia (−15.4), Guarulhos (−12.1) and Cajamar (−11.6).

## Cautions for the text

1. **The "noise" includes real change.** σ of the city that kept its class (0.081 in 2010–2022) is more than three times that
   of stable forest (0.024), because a neighbourhood can lose or gain trees and stay "urban". The main threshold is therefore
   conservative and leaves out moderate changes. With 2σ of the forest only (0.048), loss in the urban area in 2010–2022
   goes from 223.5 to 549.6 km².
2. **0.03 alone is too little.** With it, the SPMR would have 1,453.6 km² of loss and 1,806.7 km² of gain in 2010–2022, much of it
   within the variation of the stable pixels.
3. **Part of the change is the tail of the distribution.** In 2010–2022, 36% of the loss and 50% of the gain of the SPMR fall on
   pixels that never changed class; in the urban area, 48% and 80%. It may be urban trees or residual noise; the data do not
   separate them.
4. **A rise without a known cause since 2000.** Stable pixels rose 0.022 on average between 2000 and 2022 (forest, 0.031).
   Without that mean, the net change of the SPMR goes from +105.1 to −115.6 km². The gain outside the city in 2000–2022 may come
   partly from this.
5. **The periods are not directly comparable.** Each has its own threshold (0.109 and 0.145).
6. **Density is a description, not a cause.** Where there was already little green, there is less NDVI to lose. The 2010 class is
   that of the start of the period; the 2022 class is in the same file for comparison, and there too the high class has the
   smallest loss (5.4%).
7. **The 2022 IBGE boundary includes areas that became urban in the period**, so it tends to show more loss than the old city.
   The "old city × expansion" test shows the size of this.
8. **NDVI is not green area.** A fall in NDVI can be clearing, drought, construction or crop change.

## Check

The mean changes over stable pixels repeat those of Phase B, calculated earlier by another script: forest +0.031 (2000–2022)
and +0.009 (2010–2022; Phase B: +0.008 with rounded values); urban −0.002 and −0.008.

## Files (`C2_*`)

| File | Content |
|---|---|
| `noise_pseudo_invariant.csv`, `noise.png` | σ by class and thresholds |
| `loss_gain_scopes.csv`, `loss_gain_in_stable.csv` | Totals by scope, and caution 3 |
| `old_city_expansion.csv` | Urban in 2000 × the rest |
| `municipalities.csv`, `municipalities.png` | 39 municipalities (`CD_MUN`), whole and urban area only |
| `transitions.csv`, `change_origin.csv` | By land-cover transition |
| `density_classes.csv` | By density class of 2010 and of 2022 |
| `sensitivity.csv` | The main version and the tests, by period ("2 sigma only" equals the main one) |
| `loss_gain_map.png` | Map |
