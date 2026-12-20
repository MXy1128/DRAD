# DRAD evaluation records for Grid 1 and mixed simulation

## Grid 1

The archive contains the original score and label arrays for runs Seed1–Seed5, archived thresholds, and confusion matrices and unadjusted binary metrics recomputed from the archived scores. The five runs use 3,344 scored positions and 1,089 annotated positives per run. Positions in the NPZ arrays are in archive order. The historical Grid 1 evaluator selected the cutoff using test labels and then used a strict greater-than comparison. These records are suitable for auditing the historical calculation.

## Mixed simulation

The archive contains both recorded DRAD variants (ellipsoid temporal consistency alone and with physical score) for runs Seed1–Seed5. Per-point files retain grid ID, timestamp, simulation label, score and prediction. All ten files use the same 741 scored positions and 37 injected positives. The evaluator selected each threshold by maximizing F1 on the validation split, then used the fixed threshold on the test split with a greater-than-or-equal comparison. PR-AUC is reported as average precision.

## Recompute and verify

Install NumPy and scikit-learn, then run these commands from the extracted folder:

    python grid1/recompute.py grid1
    python mixed/verify.py

The bundle covers DRAD only. It verifies archived operating-point metrics and includes the raw data needed to recalculate them. Mapping to manuscript table rows, SPOT calibration provenance and cross-model paired comparisons require additional evidence.

Seed1 through Seed5 are dataset-specific run identifiers. The numerical training seeds are omitted from this release. Archived metric calculations can be reproduced from the included arrays and prediction tables.
