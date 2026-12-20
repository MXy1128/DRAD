"""Join archived Grid 1 labels to source measurements and audit provenance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MEASURED = ["grid1-load", "grid1-loss", "grid1-temp", "demand"]


def read(path):
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame.date.isna().any() or not frame.date.is_unique:
        raise ValueError(f"Missing or duplicate timestamps: {path}")
    return frame.sort_values("date").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "annotations", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    inputs = {name: getattr(args, name) for name in ("train", "test", "annotations")}
    train, test, annotations = [read(path) for path in inputs.values()]
    if train.date.max() >= test.date.min():
        raise ValueError("Publisher train and test periods overlap or are reversed")
    if not annotations.is_anomaly.isin([0, 1]).all():
        raise ValueError("Archived labels must be binary")
    if not annotations.date.isin(train.date).all():
        raise ValueError("Some annotations have no publisher-training timestamp")

    joined = train[["date", "has incorrect data", *MEASURED]].merge(
        annotations[["date", "is_anomaly"]], on="date", how="left", validate="one_to_one")
    joined["has_reference_label"] = joined.is_anomaly.notna()
    joined["finite_inputs"] = np.isfinite(joined[MEASURED]).all(axis=1)
    joined["positive_load"] = joined["grid1-load"].gt(0)
    joined["eligible"] = joined.has_reference_label & joined.finite_inputs & joined.positive_load
    joined["disposition"] = np.select(
        [~joined.has_reference_label, ~joined.finite_inputs, ~joined.positive_load],
        ["no_archived_label", "nonfinite_input", "nonpositive_load"], default="included")
    # Preserve source quality flags for the audit. They are not detector inputs.
    ready = joined.loc[joined.eligible, ["date", *MEASURED, "is_anomaly"]].copy()
    ready["is_anomaly"] = ready.is_anomaly.astype(int)
    ready["hour"] = ready.date.dt.hour
    ready["weekday"] = ready.date.dt.dayofweek
    ready["grid1_loss_rate"] = 100 * ready["grid1-loss"] / ready["grid1-load"]

    n = len(ready)
    train_end, val_end = int(.6*n), int(.8*n)
    joined["experiment_split"] = ""
    for name, part in (("train",ready.iloc[:train_end]),
                       ("validation",ready.iloc[train_end:val_end]),("test",ready.iloc[val_end:])):
        joined.loc[joined.date.isin(part.date),"experiment_split"] = name
    splits = joined.loc[joined.eligible].groupby("experiment_split").is_anomaly.agg(
        rows="size", anomalies="sum", prevalence="mean")
    derived = {
        "hour": "Hour extracted from source date",
        "weekday": "Day of week extracted from source date (Monday=0)",
        "grid1_loss_rate": "100 times publisher Grid 1 loss divided by Grid 1 load",
    }
    ledger = [{"field": column, "source": ("archived manual label" if column=="is_anomaly"
        else derived.get(column,"publisher training CSV")), "role": (
        "target" if column=="is_anomaly" else "timestamp" if column=="date" else "input")}
        for column in ready.columns]
    comparison = annotations.merge(train[["date","grid1-loss","grid1-load"]],on="date")
    ratio = 100*comparison["grid1-loss"]/comparison["grid1-load"]
    finite = np.isfinite(ratio) & np.isfinite(comparison.grid1_loss_rate)
    difference = (ratio[finite]-comparison.loc[finite,"grid1_loss_rate"]).abs()
    report = dict(
        source_url="https://www.kaggle.com/datasets/trnderenergikraft/grid-loss-time-series-dataset",
        inputs={name:dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                for name,path in inputs.items()},
        publisher_train_rows=len(train),publisher_test_rows=len(test),publisher_columns=len(train.columns),
        publisher_train_dates=[str(train.date.min()),str(train.date.max())],
        publisher_test_dates=[str(test.date.min()),str(test.date.max())],
        archived_label_rows=len(annotations),archived_anomalies=int(annotations.is_anomaly.sum()),
        labelled_test_overlap=int(test.date.isin(annotations.date).sum()),
        selected_rows=n,selected_features=len(MEASURED)+len(derived),
        disposition=joined.disposition.value_counts().to_dict(),
        old_input_columns=[c for c in annotations if c not in {"date","is_anomaly"}],
        excluded_old_inputs=[c for c in annotations if c not in ready],
        loss_rate_matched_rows=int(finite.sum()),
        old_loss_rate_median_abs_difference=float(difference.median()),
        old_loss_rate_max_abs_difference=float(difference.max()))
    args.output.mkdir(parents=True,exist_ok=False)
    ready.to_csv(args.output/"grid1_source_features.csv",index=False)
    joined.to_csv(args.output/"row_audit.csv",index=False)
    splits.to_csv(args.output/"split_summary.csv")
    pd.DataFrame(ledger).to_csv(args.output/"feature_lineage.csv",index=False)
    (args.output/"provenance.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    assert len(ready)==int(joined.eligible.sum())
    np.testing.assert_array_equal(ready.is_anomaly,annotations.set_index("date").loc[ready.date,"is_anomaly"])
    print(json.dumps({k:v for k,v in report.items() if k not in {"inputs","old_input_columns","excluded_old_inputs"}},indent=2))
    print(splits.to_string())


if __name__ == "__main__":
    main()
