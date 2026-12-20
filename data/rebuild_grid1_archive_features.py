"""Rebuild and verify documented Grid 1 feature transformations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = pd.read_csv(args.source, parse_dates=["date"]).set_index("date").sort_index()
    old = pd.read_csv(args.archived, parse_dates=["date"]).set_index("date")
    if not source.index.is_unique or not old.index.is_unique or not old.index.isin(source.index).all():
        raise ValueError("Expected unique, aligned timestamps in both files")
    if not old.is_anomaly.isin([0, 1]).all():
        raise ValueError("Expected archived point-level binary labels")

    rate = 100 * source["grid1-loss"] / source["grid1-load"].where(source["grid1-load"] > 0)
    phase = 2 * np.pi * source.index.hour / 24
    stock = {
        "grid1_loss_rate": [(rate, "100 * grid1-loss / grid1-load")],
        "grid1-temp": [(source["grid1-temp"], "Source grid1-temp")],
        "demand": [(source.demand, "Source demand")],
        "hour": [(source.index.hour, "Timestamp hour"), (np.sin(phase), "sin(2*pi*hour/24)"),
                 (np.cos(phase), "cos(2*pi*hour/24)")],
        "weekday": [(source.index.dayofweek, "Timestamp weekday, Monday=0"),
                    (source.index.dayofweek+1, "Timestamp weekday, Monday=1")],
        "hour_sin": [(np.sin(phase), "sin(2*pi*hour/24)"), (np.cos(phase), "cos(2*pi*hour/24)")],
        "hour_cos": [(np.cos(phase), "cos(2*pi*hour/24)"), (np.sin(phase), "sin(2*pi*hour/24)")],
    }
    if "holiday" in source:
        stock["is_holiday"] = [(source.holiday, "Source holiday")]
    for name in ("weekday_x", "weekday_y"):
        if name in source:
            stock["weekday"].append((source[name], f"Source {name}"))
    if "grid1-loss-prophet-pred" in source:
        forecast = source["grid1-loss-prophet-pred"]
        error = source["grid1-loss"] - forecast
        stock["grid1_prophet_abs_error"] = [(error.abs(), "Absolute observed loss minus Prophet prediction")]
        for denominator, label in ((forecast, "prediction"), (source["grid1-loss"], "observed loss")):
            relative = error / denominator.replace(0, np.nan)
            stock.setdefault("grid1_prophet_rel_error", []).extend(
                [(relative, f"Signed error divided by {label}"),
                 (100*relative, f"Signed error divided by {label}, percent")])
    for offset in (1, 2, 7):
        previous = rate.reindex(rate.index - pd.Timedelta(hours=offset)).to_numpy()
        delta = rate - previous
        stock[f"grid1_loss_rate_diff_{offset}"] = [
            (delta, f"Rate minus rate {offset} hours earlier"),
            (delta.abs(), f"Absolute difference from rate {offset} hours earlier")]
    rebuilt = pd.DataFrame(index=old.index)
    report = []
    for name in old.columns.drop("is_anomaly"):
        actual = old[name].to_numpy(dtype=float)
        candidates = []
        for values, formula in stock.get(name, []):
            computed = pd.Series(np.asarray(values, dtype=float),index=source.index).loc[old.index]
            matches = np.isclose(actual,computed,atol=1e-6,rtol=1e-7,equal_nan=True)
            candidates.append((int(matches.sum()),formula,computed))
        if not candidates:
            report.append(dict(field=name,status="formula_unverified",formula="",matched_rows=0,total_rows=len(old)))
            continue
        count, formula, computed = max(candidates,key=lambda c:c[0])
        status = "verified_match" if count==len(old) else "candidate_mismatch"
        report.append(dict(field=name,status=status,formula=formula,matched_rows=count,total_rows=len(old)))
        if status=="verified_match":
            rebuilt[name] = computed
    rebuilt["is_anomaly"] = old.is_anomaly
    args.output.mkdir(parents=True,exist_ok=False)
    rebuilt.to_csv(args.output/"verified_features.csv")
    pd.DataFrame(report).to_csv(args.output/"feature_audit.csv",index=False)
    print(pd.DataFrame(report).to_string(index=False))


if __name__=="__main__":
    main()
