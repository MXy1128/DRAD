"""Prepare hourly grid data and create auditable, confidence-aware weak labels.

The source flag ``has incorrect data`` is retained as evidence, but is not treated
as ground truth by itself.  Labels are based on causal weekly references, physical
checks, cross-signal agreement and the source flag.  ``is_anomaly`` uses -1 for
uncertain rows so these rows can be excluded from both training and evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


GRID_IDS = (1, 2, 3)
WEEK = 24 * 7
HISTORY_WEEKS = 8


def _seasonal_robust_score(series: pd.Series) -> pd.Series:
    """Absolute robust z-score against the preceding eight same-hour weeks."""
    history = pd.concat(
        [series.shift(WEEK * lag) for lag in range(1, HISTORY_WEEKS + 1)], axis=1
    )
    reference = history.median(axis=1, skipna=True)
    mad = history.sub(reference, axis=0).abs().median(axis=1, skipna=True)
    # A scale floor prevents nearly constant periods from producing huge scores.
    scale_floor = max(float(series.diff().abs().median(skipna=True)) * 0.25, 1e-6)
    scale = (1.4826 * mad).clip(lower=scale_floor)
    score = (series - reference).abs() / scale
    return score.where(history.notna().sum(axis=1) >= 3)


def _short_gap_fill(series: pd.Series) -> pd.Series:
    """Fill only short gaps first, then use causal seasonal/forward fallbacks."""
    filled = series.interpolate(method="linear", limit=3, limit_area="inside")
    filled = filled.fillna(filled.shift(WEEK))
    return filled.ffill().bfill()


def prepare(train_path: Path, test_path: Path, output_dir: Path) -> dict:
    frames = []
    for split, path in (("train", train_path), ("test", test_path)):
        frame = pd.read_csv(path)
        frame["source_split"] = split
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    # The supplied files use two equivalent timestamp string formats.
    data["date"] = pd.to_datetime(data["date"], format="mixed", errors="raise")
    data = data.sort_values("date", kind="stable").reset_index(drop=True)
    if data["date"].duplicated().any():
        raise ValueError("Duplicate timestamps found; resolve them before labeling.")
    gaps = data["date"].diff().dropna()
    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("The combined series is not strictly hourly.")

    legacy = data["has incorrect data"].astype(bool)
    critical = [f"grid{g}-{kind}" for g in GRID_IDS for kind in ("load", "loss")]
    grid_available = pd.concat(
        [data[[f"grid{g}-load", f"grid{g}-loss"]].notna().all(axis=1) for g in GRID_IDS],
        axis=1,
    )
    data["partial_measurement_missing"] = data[critical].isna().any(axis=1)
    # Grid 3 is absent for a long historical block.  Two complete grids still
    # provide enough evidence; fewer than two is treated as unusable quality.
    data["data_quality_issue"] = grid_available.sum(axis=1).lt(2)

    grid_scores = []
    physical_flags = []
    grid_labels = []
    for grid in GRID_IDS:
        load_col, loss_col = f"grid{grid}-load", f"grid{grid}-loss"
        load, loss = data[load_col], data[loss_col]
        rate = loss / load.where(load > 0)
        data[f"grid{grid}_loss_rate"] = rate
        rate_score = _seasonal_robust_score(rate)
        loss_score = _seasonal_robust_score(loss)
        # Requiring agreement between rate and absolute loss suppresses load-driven
        # false alarms.  A single extreme signal can still trigger review.
        combined = pd.concat([rate_score, loss_score], axis=1).min(axis=1)
        combined = combined.where(rate_score.notna() & loss_score.notna())
        data[f"grid{grid}_weak_score"] = combined
        physical = (load <= 0) | (loss < 0) | (rate < 0) | (rate > 0.25)
        data[f"grid{grid}_physical_violation"] = physical.fillna(False)
        grid_scores.append(combined)
        physical_flags.append(physical.fillna(False))

        available = load.notna() & loss.notna()
        enough_grid_history = combined.notna()
        # Six robust standard deviations in both loss rate and loss energy is a
        # conservative per-grid pseudo-label.  The 3--6 band remains uncertain.
        grid_anomaly = (
            physical.fillna(False) | combined.ge(6.0)
        ) & available & enough_grid_history
        grid_normal = (
            ~legacy & available & enough_grid_history & combined.lt(3.0)
        )
        grid_label = pd.Series(
            np.select([grid_anomaly, grid_normal], [1, 0], default=-1).astype(int),
            index=data.index,
        )
        data[f"grid{grid}_label"] = grid_label
        data[f"grid{grid}_label_confidence"] = np.select(
            [grid_anomaly, grid_normal], ["high", "high"], default="uncertain"
        )
        data[f"grid{grid}_label_reason"] = np.select(
            [~available, ~enough_grid_history, physical.fillna(False),
             grid_anomaly & legacy, grid_anomaly, grid_normal],
            ["missing_grid_measurement", "insufficient_history", "physical_violation",
             "source_flag_and_grid_signal", "grid_robust_signal", "stable_weekly_pattern"],
            default="ambiguous_grid_signal",
        )
        # Consecutive anomalous hours form one event; non-anomalous rows have id 0.
        starts = grid_label.eq(1) & ~grid_label.shift(fill_value=-1).eq(1)
        data[f"grid{grid}_event_id"] = starts.cumsum().where(grid_label.eq(1), 0).astype(int)
        grid_labels.append(grid_label)

    score_table = pd.concat(grid_scores, axis=1)
    max_score = score_table.max(axis=1, skipna=True)
    signal_count = score_table.ge(6.0).sum(axis=1)
    physical_any = pd.concat(physical_flags, axis=1).any(axis=1)
    data["weak_anomaly_score"] = max_score
    data["weak_signal_count"] = signal_count

    enough_history = score_table.notna().sum(axis=1).ge(2)
    high_conf_anomaly = (
        physical_any
        | (legacy & ((max_score >= 6.0) | (signal_count >= 2)))
        | (max_score >= 10.0)
        | (signal_count >= 2)
    ) & ~data["data_quality_issue"] & enough_history
    high_conf_normal = (
        ~legacy
        & ~physical_any
        & ~data["data_quality_issue"]
        & enough_history
        & (max_score < 3.0)
    )

    data["is_anomaly"] = np.select(
        [high_conf_anomaly, high_conf_normal], [1, 0], default=-1
    ).astype(int)
    data["label_confidence"] = np.select(
        [high_conf_anomaly, high_conf_normal], ["high", "high"], default="uncertain"
    )
    data["label_reason"] = np.select(
        [physical_any, high_conf_anomaly & legacy, high_conf_anomaly,
         data["data_quality_issue"], ~enough_history, high_conf_normal],
        ["physical_violation", "source_flag_and_robust_signal", "robust_signal_consensus",
         "missing_critical_measurement", "insufficient_history", "stable_weekly_pattern"],
        default="ambiguous_signal",
    )
    data["system_label"] = data["is_anomaly"]
    data["system_label_confidence"] = data["label_confidence"]
    data["system_label_reason"] = data["label_reason"]

    # Preserve raw values and add clean model columns.  Missing indicators remain
    # available so imputation does not silently erase data-quality information.
    numeric_inputs = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    excluded = {"is_anomaly", "system_label", "has incorrect data"}
    for col in numeric_inputs:
        if col in excluded or col.endswith("_physical_violation"):
            continue
        if data[col].isna().any():
            data[f"{col}__missing"] = data[col].isna().astype(int)
            data[f"{col}__clean"] = _short_gap_fill(data[col])

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {}
    for split in ("train", "test"):
        out = data.loc[data["source_split"].eq(split)].drop(columns="source_split")
        path = output_dir / f"{split}_prepared.csv"
        out.to_csv(path, index=False, encoding="utf-8-sig")
        output_paths[split] = str(path.resolve())

    summary = {
        "method": "causal weekly robust consensus weak labeling",
        "label_definition": {"1": "high-confidence anomaly", "0": "high-confidence normal", "-1": "uncertain/exclude"},
        "outputs": output_paths,
        "splits": {},
    }
    for split in ("train", "test"):
        part = data[data["source_split"].eq(split)]
        split_summary = {
            "rows": int(len(part)),
            "legacy_flagged": int(part["has incorrect data"].sum()),
            "high_conf_anomaly": int(part["is_anomaly"].eq(1).sum()),
            "high_conf_normal": int(part["is_anomaly"].eq(0).sum()),
            "uncertain": int(part["is_anomaly"].eq(-1).sum()),
            "data_quality_issue": int(part["data_quality_issue"].sum()),
        }
        split_summary["per_grid"] = {
            f"grid{grid}": {
                "high_conf_anomaly": int(part[f"grid{grid}_label"].eq(1).sum()),
                "high_conf_normal": int(part[f"grid{grid}_label"].eq(0).sum()),
                "uncertain": int(part[f"grid{grid}_label"].eq(-1).sum()),
                "events": int(part.loc[part[f"grid{grid}_event_id"].gt(0),
                                          f"grid{grid}_event_id"].nunique()),
            }
            for grid in GRID_IDS
        }
        summary["splits"][split] = split_summary
    summary_path = output_dir / "labeling_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("prepared_data"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.train, args.test, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
