"""Recompute pooled, unadjusted DRAD archive metrics from manifest and NPZ files."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(bundle):
    with (bundle / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    groups = defaultdict(list)
    entity_rows = []
    for run in manifest:
        with np.load(bundle / run["file"], allow_pickle=False) as data:
            score = data["scores"]
            label = data["labels"]
            if score.ndim != 1 or score.shape != label.shape:
                raise ValueError(run["file"])
            if not np.isfinite(score).all() or not np.isin(label, [0, 1]).all():
                raise ValueError(run["file"])
            if "test_index" in data and (
                data["test_index"].shape != label.shape
                or np.any(np.diff(data["test_index"]) <= 0)
            ):
                raise ValueError(f"Invalid index in {run['file']}")
            threshold = float(run["threshold"])
            scores64 = score.astype(np.float64)
            if run["dataset"] == "GRID":
                pred = scores64 > threshold
            else:
                pred = scores64 >= threshold
            if "predictions" in data and not np.array_equal(pred, data["predictions"]):
                raise ValueError(f"Archived prediction mismatch in {run['file']}")
        row = measure(label, score, pred)
        for metric in ("precision", "recall", "f1", "accuracy"):
            if not np.isclose(row[metric], float(run[metric]), atol=1e-7):
                raise ValueError(f"{metric} does not match archive in {run['file']}")
        entity_rows.append({**run, **row})
        groups[run["dataset"], run["seed"]].append((label, score, pred))
    pooled = []
    for (dataset, seed), arrays in sorted(groups.items()):
        label, score, pred = map(np.concatenate, zip(*arrays))
        pooled.append(dict(dataset=dataset, seed=seed, entities=len(arrays),
                           **measure(label, score, pred)))
    write_csv(bundle / "per_entity_metrics.csv", entity_rows)
    write_csv(bundle / "pooled_metrics.csv", pooled)


def measure(label, score, pred):
    tp = int(np.count_nonzero((label == 1) & pred))
    fp = int(np.count_nonzero((label == 0) & pred))
    fn = int(np.count_nonzero((label == 1) & ~pred))
    tn = len(label) - tp - fp - fn
    positives = tp + fn
    both_classes = 0 < positives < len(label)
    return dict(
        points=len(label), positives=positives, prevalence=positives / len(label),
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=tp / (tp + fp) if tp + fp else 0,
        recall=tp / positives if positives else 0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        accuracy=(tp + tn) / len(label),
        roc_auc=roc_auc_score(label, score) if both_classes else None,
        average_precision=average_precision_score(label, score) if both_classes else None,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
