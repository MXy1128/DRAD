import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("raw_run", type=Path)
args = parser.parse_args()

old = pd.read_csv("dataset/grid1_data.csv", parse_dates=["date"])
x = old["grid1_loss_rate"]
y = old["is_anomaly"].to_numpy()
assert np.isin(y, [0, 1]).all() and np.isfinite(x).all()
assert old.date.is_monotonic_increasing and old.date.is_unique
train_end, test_start = int(.6 * len(old)), int(.8 * len(old))
train = x.iloc[:train_end]
q1, q3 = train.quantile([.25, .75])
sigma = (x - train.mean()).abs() > 3 * train.std()
iqr = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
rules = {"3sigma": sigma, "iqr": iqr, "either": sigma | iqr, "both": sigma & iqr}
print(f"Training-only proxy rules, train_end={train_end}, test_start={test_start}")
print(f"mean={train.mean()} std={train.std()} q1={q1} q3={q3}")

def counts(truth, prediction):
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                recall=float(tp / (tp + fn)) if tp + fn else None,
                f1=float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None)

report = {"rule_overlap": [], "raw_detector": [], "weak_labels": []}
for split, start, stop in [("all", 0, len(y)), ("train", 0, train_end),
                           ("val", train_end, test_start), ("test", test_start, len(y)),
                           ("test_scoreable", test_start + 10, len(y))]:
    for name, mask in rules.items():
        report["rule_overlap"].append(dict(split=split, rule=name,
                                           **counts(y[start:stop], mask.iloc[start:stop])))
with np.load(args.raw_run / "val_test_scores_labels.npz") as archive:
    scores = archive["test_scores"]
    truth = archive["test_labels"]
np.testing.assert_array_equal(truth, y[test_start + 10:])
metrics = pd.read_csv(args.raw_run / "metrics.csv")
# IQR is a prespecified comparison shared with the rule baseline.
threshold = metrics.loc[metrics.Model.eq("IQR"), "Threshold"].item()
pred = scores > threshold
assert np.isclose(counts(truth, pred)["f1"], metrics.loc[metrics.Model.eq("IQR"), "F1"].item())
hit = rules["either"].to_numpy()[test_start + 10:]
for name, mask in [("all", np.ones(len(truth), dtype=bool)), ("rule_hit", hit), ("rule_miss", ~hit)]:
    report["raw_detector"].append(dict(group=name, points=int(mask.sum()),
                                      **counts(truth[mask], pred[mask])))
report["raw_average_precision"] = average_precision_score(truth, scores)
report["raw_run"] = str(args.raw_run)
for split in ("train", "test"):
    frame = pd.read_csv(f"prepared_data/{split}_prepared.csv")
    for grid in (1, 2, 3):
        label = frame[f"grid{grid}_label"]
        positive = label.eq(1)
        uncertain = label.eq(-1)
        report["weak_labels"].append(dict(split=split, grid=grid, total=len(label),
            positive=int(positive.sum()), negative=int(label.eq(0).sum()),
            uncertain=int(uncertain.sum()), retained_fraction=float(1-uncertain.mean()),
            events=int((positive & ~positive.shift(fill_value=False)).sum()),
            positive_reasons=frame.loc[positive, f"grid{grid}_label_reason"].value_counts().to_dict()))
(args.output / "label_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(pd.DataFrame(report["rule_overlap"]).query("split == 'test_scoreable'").to_string(index=False))
print(pd.DataFrame(report["raw_detector"]).to_string(index=False))
print(pd.DataFrame(report["weak_labels"]).to_string(index=False))
print("PASS: archived raw-input labels match chronological indices and IQR F1 replays")
