"""Prepare and finalize human point-level grid-loss annotation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["row_id", "timestamp"]


def prepare(args):
    source = pd.read_csv(args.source)
    times = pd.to_datetime(source[args.timestamp], errors="raise")
    if times.isna().any() or times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError("Timestamps must be present, unique and chronological")
    columns = list(dict.fromkeys([args.signal, *args.context]))
    evidence = source[columns].apply(pd.to_numeric, errors="raise")
    values = evidence[args.signal]
    reference = values if args.reference_end is None else values[times < pd.Timestamp(args.reference_end)]
    reference = reference.dropna()
    if len(reference) < 2 or not np.isfinite(reference).all():
        raise ValueError("Need at least two finite reference values")
    mean, std = reference.mean(), reference.std(ddof=1)
    q1, q3 = reference.quantile([.25, .75])
    iqr = q3 - q1
    keys = pd.DataFrame({"row_id": np.arange(len(source)), "timestamp": times})
    review = pd.concat([keys, evidence], axis=1)
    review["candidate_3sigma"] = (values - mean).abs() > 3 * std
    review["candidate_iqr"] = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    by_time = pd.Series(values.to_numpy(), index=times)
    for hours in (1, 24, 168):
        previous = by_time.reindex(times - pd.Timedelta(hours=hours)).to_numpy()
        review[f"change_vs_{hours}h_ago"] = values - previous
    for field in ("domain_evidence", "temporal_evidence", "label", "notes"):
        review[field] = ""
    args.output.mkdir(parents=True, exist_ok=False)
    for reviewer in ("reviewer_a", "reviewer_b"):
        review.to_csv(args.output / f"{reviewer}.csv", index=False)
    review[KEYS + ["candidate_3sigma", "candidate_iqr"]].to_csv(
        args.output / "screening.csv", index=False)
    config = dict(source=str(args.source.resolve()), signal=args.signal, context=args.context,
                  reference_end=args.reference_end, reference_n=len(reference),
                  mean=float(mean), sample_sd=float(std), q1=float(q1), q3=float(q3))
    (args.output / "screening_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Prepared {len(review)} points for two independent reviewers")


def read_labels(path, expected):
    data = pd.read_csv(path, dtype={"timestamp": str})
    if not data[KEYS].equals(expected[KEYS]):
        raise ValueError(f"Row IDs or timestamps differ: {path}")
    if not data["label"].isin([0, 1]).all():
        raise ValueError(f"Complete every label with 0 or 1: {path}")
    return data


def reconcile(args):
    screening = pd.read_csv(args.screening, dtype={"timestamp": str})
    a = read_labels(args.reviewer_a, screening)
    b = read_labels(args.reviewer_b, screening)
    different = a.label.ne(b.label)
    disputes = screening.loc[different, KEYS].assign(
        reviewer_a=a.label[different], reviewer_b=b.label[different],
        label="", consensus_reason="")
    if args.consensus is None:
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            disputes.to_csv(handle, index=False)
        print(f"Exported {len(disputes)} disagreements for manual consensus")
        return

    consensus = read_labels(args.consensus, disputes.reset_index(drop=True))
    if consensus["consensus_reason"].fillna("").str.strip().eq("").any():
        raise ValueError("Document a reason for every consensus decision")
    final = screening[KEYS].copy()
    final["is_anomaly"] = a.label.astype(int)
    final.loc[different, "is_anomaly"] = consensus.label.to_numpy(dtype=int)
    observed = float((~different).mean())
    pa, pb = a.label.mean(), b.label.mean()
    expected = pa * pb + (1 - pa) * (1 - pb)
    positive_total = int(a.label.sum() + b.label.sum())
    result = dict(points=len(final), disagreements=int(different.sum()),
                  observed_agreement=observed,
                  cohens_kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
                  positive_agreement=2 * int((a.label.eq(1) & b.label.eq(1)).sum()) / positive_total
                  if positive_total else None,
                  anomalies=int(final.is_anomaly.sum()), anomaly_rate=float(final.is_anomaly.mean()))
    sigma, iqr = screening.candidate_3sigma, screening.candidate_iqr
    for name, mask in {"3sigma": sigma, "iqr": iqr, "union": sigma | iqr,
                       "intersection": sigma & iqr}.items():
        if not pd.api.types.is_bool_dtype(mask):
            raise ValueError("Invalid candidate flags")
        result[name] = dict(candidates=int(mask.sum()),
                            overlap=int((mask & final.is_anomaly.eq(1)).sum()))
    args.output.mkdir(parents=True, exist_ok=False)
    final.to_csv(args.output / "labels.csv", index=False)
    disputes.assign(label=consensus.label.to_numpy(),
                    consensus_reason=consensus.consensus_reason.to_numpy()).to_csv(
                        args.output / "consensus_audit.csv", index=False)
    (args.output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--timestamp", default="date")
    prep.add_argument("--signal", required=True)
    prep.add_argument("--context", nargs="*", default=[])
    prep.add_argument("--reference-end", help="Optional exclusive endpoint for screening reference")
    prep.set_defaults(action=prepare)
    rec = commands.add_parser("reconcile")
    for name in ("screening", "reviewer_a", "reviewer_b", "output"):
        rec.add_argument(name, type=Path)
    rec.add_argument("--consensus", type=Path)
    rec.set_defaults(action=reconcile)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
