# Phase C for urban management

The results of C1, C2 and the 2022 priority map, arranged by the questions of a planner. No new method, data or threshold.
Notebook: `notebooks/phase_c/04_planning_view.ipynb`. Functions: `scripts/robustness/phase_c_planning.py`.

## 1. Action framework (2022 priority × NDVI change 2010–2022)

| Group | Rule | Area (km²) | People | % of the people |
|---|---|---:|---:|---:|
| Priority 4 with recent loss | Priority 4 and NDVI fell | 6.4 | 185,593 | 0.9% |
| Old deficit | Priority 4, no loss | 361.2 | 8,643,117 | 43.5% |
| Moderate deficit | Priority 3, no loss | 622.4 | 7,222,365 | 36.3% |
| Prevent | Priorities 1–3 and NDVI fell | 69.3 | 472,027 | 2.4% |
| Maintain | Priorities 1–2, no loss | 679.5 | 3,352,982 | 16.9% |

"NDVI fell" means that the mean change of the 200 m cell passes the C2 threshold (−0.109). Only inhabited urban cells.

- **The problem of the priority areas is mostly an old deficit.** Of the 8.8 million people in priority 4, 98% live in cells without
  recent loss. They need new trees and green areas; stopping the loss is not enough.
- **Another 7.2 million people live in a moderate deficit** (priority 3, no recent loss): old and moderate deficit together hold 80% of
  the people in the urban cells.
- **Recent loss is mostly outside priority 4**, in 69.3 km² where prevention still works.
- **This holds with a lower threshold, but less strongly.** With 2σ of stable forest (0.048), "Priority 4 with recent loss" goes to 33.3 km²
  and 834,096 people, and the old deficit still has 91% of the people in priority 4.
- With the Gi\* hot spots in place of the threshold, 3.2 million people in priority 4 live inside a loss hot spot. The fall there is
  small on average (−0.030), so this is a list to watch, not of proven loss.
  With the core common to all radii, it is 577,172 people in 26.0 km²: a firmer list to look at first.

## 2. What was behind the loss (2010–2022, 408.1 km²)

| Land | Loss (km²) | % | Tool |
|---|---:|---:|---|
| Already urban in 2010 | 140.9 | 35% | Urban forestry |
| Other land (mostly farming and plantations) | 140.8 | 34% | Read with care: it can be harvest or crop change |
| Became urban in the period | 77.7 | 19% | Licensing, control of expansion |
| Natural vegetation replaced by other uses, not urban | 48.8 | 12% | Environmental protection |

The mix changes the policy: the city that already existed answers for most of the loss in Guarulhos (62%), Itaquaquecetuba (63%)
and São Paulo (55%); in Cajamar, new urban area is the largest part (36%).

## 3. What the city grew over (2010–2022, 148.2 km²)

119.4 km² over farming and 27.8 over natural vegetation. Cajamar stands out: 45% of its expansion was over natural
vegetation, against 19% in the SPMR.

## Limits

- Priority 4 uses NDVI below 0.3, so a cell that lost vegetation is more likely to be priority 4. The framework describes; it does not prove a cause.
- A 200 m cell points to a neighbourhood, not to a street or a plot, and does not say whether there is room to plant.
- There is no income, park access or land ownership here: the maps show a deficit of vegetation, not inequality.

## Files (`planning_*`)

`action_framework.csv`, `action_by_priority.csv`, `action_municipalities.csv`, `action_sensitivity.csv`, `action_map.png` (the three deficit groups), `action_map_five_groups.png` (supplement), `loss_drivers.csv`,
`loss_drivers.png`, `urban_growth.csv`.
