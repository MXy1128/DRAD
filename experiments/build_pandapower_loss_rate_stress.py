"""Create an explicit observed-loss-rate stress scenario with a training-IQR offset."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def add_stress_feature(frame, multiplier):
    feed = frame.feeder_input_kw
    if not feed.gt(0).all():
        raise ValueError("Feeder input must be positive")
    rate = (feed - frame.metered_load_kw) / feed
    flagged = frame.technical_anomaly.astype(bool) | frame.ntl_anomaly.astype(bool)
    np.testing.assert_array_equal(flagged, frame.loss_type.ne("normal"))
    reference = rate.loc[frame.split.eq("train") & ~flagged]
    iqr = reference.quantile(.75) - reference.quantile(.25)
    offset = multiplier * iqr
    stress = rate + offset * flagged
    if not np.isfinite(offset) or offset <= 0 or not stress.between(0, 1).all():
        raise ValueError("Invalid stress offset or rate")
    np.testing.assert_array_equal((stress - rate).abs().gt(1e-12), flagged)
    frame["stress_observed_loss_rate"] = stress
    return dict(training_normal_iqr=iqr, multiplier=multiplier,
                offset=offset, modified_hours=int(flagged.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iqr-multiplier", type=float, default=3.0)
    args = parser.parse_args()
    paths = sorted(args.source.glob("*_line_loss.csv"))
    if not paths or not np.isfinite(args.iqr_multiplier) or args.iqr_multiplier <= 0:
        parser.error("supply scenario CSVs and a finite positive IQR multiplier")
    args.output.mkdir(parents=True)
    report = {}
    for path in paths:
        frame = pd.read_csv(path)
        report[path.stem] = add_stress_feature(frame, args.iqr_multiplier)
        frame.to_csv(args.output / path.name, index=False)
    (args.output / "generation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
