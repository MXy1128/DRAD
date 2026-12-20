"""Reduce intervention frequency while preserving the original v2 feature schema."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from build_pandapower_loss_rate_stress import add_stress_feature


KINDS = ("technical", "non_technical", "mixed")


def init_generator(path):
    global generator
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    spec = importlib.util.spec_from_file_location("linerca", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)


def normal_row(task):
    profile, kind = task
    row = generator.make_row(SimpleNamespace(**profile), kind, "normal", "normal")
    if row is None or row["loss_type"] != "normal":
        raise ValueError(f"Normal simulation failed for {kind} at {profile['timestamp']}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rate", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=311)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stress-iqr-multiplier", type=float,
                        help="Add an observed loss rate stress column after physical simulation")
    args = parser.parse_args()
    if not 0 < args.rate < 1:
        parser.error("--rate must be between zero and one")
    if args.stress_iqr_multiplier is not None and (
        not np.isfinite(args.stress_iqr_multiplier) or args.stress_iqr_multiplier <= 0
    ):
        parser.error("--stress-iqr-multiplier must be finite and positive")

    init_generator(args.generator)
    profiles = generator.load_profiles(6000).set_index(["grid_id", "timestamp"], drop=False)
    args.output.mkdir(parents=True)
    report = {"target_rate": args.rate, "selection_seed": args.seed, "datasets": {},
              "generator_sha256": hashlib.sha256(args.generator.read_bytes()).hexdigest()}
    rng = np.random.default_rng(args.seed)
    with ProcessPoolExecutor(args.workers, initializer=init_generator,
                             initargs=(args.generator,)) as pool:
        for kind in KINDS:
            filename = f"{kind}_line_loss.csv"
            path = args.source / filename
            frame = pd.read_csv(path, parse_dates=["timestamp"])
            normal = frame.loss_type.eq("normal")
            replace = []
            for split, partition in frame.groupby("split", sort=False):
                budget = round(len(partition) * args.rate)
                anomalous = partition.loc[~normal.loc[partition.index]]
                # Keep original event groups, truncating only the final group at the split quota.
                groups = list(anomalous.groupby("event_id", sort=False).indices.values())
                if len(anomalous) < budget:
                    raise ValueError(f"Insufficient source anomalies for {kind} {split}")
                ordered = np.concatenate([groups[i] for i in rng.permutation(len(groups))])
                replace.extend(anomalous.index[ordered[budget:]])
            keys = pd.MultiIndex.from_frame(frame.loc[replace, ["grid_id", "timestamp"]])
            matched = profiles.loc[keys]
            tasks = ((profile, kind) for profile in matched.to_dict("records"))
            print(f"{kind}: re-simulating {len(replace)} hours under normal conditions", flush=True)
            generated = pd.DataFrame(pool.map(normal_row, tasks, chunksize=32), index=replace)
            frame.loc[replace, generated.columns] = generated
            positive = frame.loss_type.ne("normal")
            np.testing.assert_array_equal(positive, frame.technical_anomaly.astype(bool) | frame.ntl_anomaly.astype(bool))
            energy = frame.feeder_input_kw - frame.metered_load_kw - frame.total_loss_kw
            if frame.isna().any().any() or energy.abs().max() > 1e-6:
                raise ValueError(f"Missing values or inconsistent energy balance in {kind}")
            stats = frame.assign(anomaly=positive).groupby("split").anomaly.agg(["size", "sum"])
            report["datasets"][kind] = {
                "rows": len(frame), "columns": len(frame.columns), "anomalies": int(positive.sum()),
                "rate": float(positive.mean()), "splits": stats.to_dict("index"),
                "loss_types": frame.loss_type.value_counts().to_dict(),
                "max_abs_balance_residual_kw": float(energy.abs().max()),
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            if args.stress_iqr_multiplier is not None:
                report["datasets"][kind]["stress_feature"] = add_stress_feature(
                    frame, args.stress_iqr_multiplier)
                report["datasets"][kind]["columns"] = len(frame.columns)
            frame.to_csv(args.output / filename, index=False)
            (args.output / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(report["datasets"][kind], flush=True)


if __name__ == "__main__":
    main()
