# Recompute check

Each summary cell is re-derived from the per-fold rows (mean, sample SD with ddof = 1) and compared to the committed summary.

- `armA` / `fc`: 20 summary rows -- match
- `armA` / `ff`: 20 summary rows -- match
- `armB` / `fc`: 20 summary rows -- match
- `armB` / `ff`: 20 summary rows -- match

**Result: match**
