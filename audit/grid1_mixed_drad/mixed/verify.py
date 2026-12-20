import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "grid1"))
from recompute import measure


def main(folder):
    reference = None
    with (folder / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            with (folder / row["predictions"]).open(newline="", encoding="utf-8") as source:
                points = list(csv.DictReader(source))
            keys = [(point["grid_id"], point["timestamp"], point["label"]) for point in points]
            if reference is None:
                reference = keys
            if keys != reference or len({key[:2] for key in keys}) != len(keys):
                raise ValueError(f"Point alignment failure: {row['predictions']}")
            labels = np.array([int(point["label"]) for point in points])
            scores = np.array([float(point["score"]) for point in points])
            if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
                raise ValueError(f"Invalid values: {row['predictions']}")
            prediction = scores >= float(row["threshold"])
            if not np.array_equal(prediction, [point["prediction"] == "True" for point in points]):
                raise ValueError(f"Prediction mismatch: {row['predictions']}")
            actual = measure(labels, scores, prediction)
            fields = ("tp", "fp", "fn", "tn", "Precision", "Recall", "F1", "Accuracy",
                      "ROC_AUC", "PR_AUC", "points", "positives")
            for field in fields:
                key = "average_precision" if field == "PR_AUC" else field.lower()
                if not np.isclose(actual[key], float(row[field]), rtol=0, atol=1e-10):
                    raise ValueError(f"{field} mismatch: {row['predictions']}")
    print(f"Verified mixed-simulation predictions on {len(reference)} aligned points")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
