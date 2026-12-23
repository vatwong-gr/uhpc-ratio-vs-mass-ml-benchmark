# Fold integrity

Counts are computed from the committed fold files, not asserted. Both arms use the same folds by design.


## fc

- **group arm**: 613 rows, 198 groups, fold sizes {0: 123, 1: 123, 2: 123, 3: 122, 4: 122}, groups crossing outer folds = 0 (must be 0)
- **random arm**: 613 rows, 198 groups, fold sizes {0: 123, 1: 123, 2: 123, 3: 122, 4: 122}, groups crossing outer folds = 145 (> 0 expected)
- row counts: width != length = 331; fibre rows zeroed by the dia = len = 0 rule = 0; rows carrying coarse aggregate = 211

## ff

- **group arm**: 316 rows, 137 groups, fold sizes {0: 64, 1: 63, 2: 63, 3: 63, 4: 63}, groups crossing outer folds = 0 (must be 0)
- **random arm**: 316 rows, 137 groups, fold sizes {0: 64, 1: 63, 2: 63, 3: 63, 4: 63}, groups crossing outer folds = 82 (> 0 expected)
- row counts: width != length = 316; fibre rows zeroed by the dia = len = 0 rule = 5; rows carrying coarse aggregate = 81
