"""Evaluate pointwise DRAD and baselines on held-out pandapower scenarios."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from run_line_loss_noise_robustness_drad import evaluate_scores, make_model, train_model
from pandapower_physical_fusion import fuse_scores, physical_scores
from runtime_profile import measure_inference

FEATURES = ["feeder_input_kw", "metered_load_kw", "min_voltage_pu", "max_voltage_pu"]
SPLITS = ("train", "validation", "test")
WINDOW = 10


def windows(frame, scaler, features=FEATURES):
    groups = []
    for _, grid in frame.groupby("grid_id", sort=True):
        grid = grid.sort_values("timestamp")
        if len(grid) < WINDOW:
            continue
        x = scaler.transform(grid[features]).astype(np.float32)
        w = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0).transpose(0, 2, 1)
        groups.append((w, grid.iloc[WINDOW - 1:]))
    x = np.concatenate([group[0] for group in groups])
    metadata = pd.concat([group[1] for group in groups], ignore_index=True)
    return x, metadata


def loader(x, metadata, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.tensor(metadata.label.to_numpy())),
                      batch_size=128, shuffle=shuffle)


def evaluate(name, val_score, test_score, val, test, output):
    precision, recall, cutoffs = precision_recall_curve(val.label, val_score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    threshold = cutoffs[np.argmax(f1[:-1])]
    prediction = test_score >= threshold
    tn, fp, fn, tp = confusion_matrix(test.label, prediction, labels=[0, 1]).ravel()
    pr_auc = average_precision_score(test.label, test_score)
    result = dict(model=name, threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                  Precision=tp / max(1, tp + fp), Recall=tp / max(1, tp + fn),
                  F1=2 * tp / max(1, 2 * tp + fp + fn),
                  Accuracy=(tp + tn) / len(test), AP=pr_auc, PR_AUC=pr_auc,
                  ROC_AUC=roc_auc_score(test.label, test_score), prevalence=test.label.mean())
    columns = ["timestamp", "grid_id", "loss_type", "root_cause", "label"]
    test[columns].assign(score=test_score, prediction=prediction).to_csv(
        output / f"{name}_predictions.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--early-patience", type=int, default=5)
    parser.add_argument("--data", type=Path, default=Path("simulated_pandapower_v2"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 47)))
    parser.add_argument("--derived-features", action="store_true",
                        help="Add observable feeder loss rate and bus voltage span")
    parser.add_argument("--voltage-dispersion", action="store_true",
                        help="Add cross-sectional standard deviation of metered bus voltages")
    parser.add_argument("--loss-rate-stress", action="store_true",
                        help="Add the explicitly generated stress-observed-loss-rate channel")
    parser.add_argument("--recent-loss-deviation", action="store_true",
                        help="Add loss rate minus the median of the preceding eight observations")
    parser.add_argument("--physical-fusion", action="store_true",
                        help="Report a separately named DRAD fusion with observable physical scores")
    parser.add_argument("--conditional-residuals", action="store_true",
                        help="Add normal-training load-conditioned loss and minimum-voltage residuals")
    parser.add_argument("--ellipsoid-tc", action="store_true",
                        help="Train DRAD on conditional residuals with projected trend reference")
    parser.add_argument("--profile-log-dir", type=Path)
    args = parser.parse_args()
    if args.ellipsoid_tc and not args.conditional_residuals:
        parser.error("--ellipsoid-tc requires --conditional-residuals")
    if args.epochs < 1 or args.early_patience < 1:
        parser.error("--epochs and --early-patience must be positive")
    paths = sorted([*args.data.glob("*_line_loss.csv"), *args.data.glob("*_line_loss.csv.gz")])
    if not paths:
        paths = sorted([*args.data.glob("*/*_line_loss.csv"), *args.data.glob("*/*_line_loss.csv.gz")])
    if not paths:
        parser.error(f"No *_line_loss.csv files found in {args.data}")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.profile_log_dir:
        args.profile_log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=args.output / "experiment.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)
    vars(args).update(lr=.001, weight_decay=1e-5, lambda_tc=.1, kl_weight=.1,
                      min_epochs=10, early_tol=1e-4, gru_hidden=64,
                      latent_dim=32, num_heads=2, dropout=.1, cycle_len=24, num_gru_layers=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = FEATURES + (["observed_loss_rate", "voltage_span_pu"] if args.derived_features else [])
    if args.voltage_dispersion:
        features.append("bus_voltage_std_pu")
    if args.loss_rate_stress:
        features.append("stress_observed_loss_rate")
    if args.recent_loss_deviation:
        features.append("recent_loss_deviation")
    if args.conditional_residuals:
        features.extend(["conditional_loss_residual", "conditional_voltage_residual"])
    log.info("device=%s config=%s features=%s window=%s scenarios", device, vars(args), features, WINDOW)
    rows = []
    for path in paths:
        dataset_name = path.name.removesuffix(".gz").removesuffix(".csv")
        frame = pd.read_csv(path, parse_dates=["timestamp"])
        if args.recent_loss_deviation:
            frame = frame.sort_values("timestamp", kind="stable")
            feed = frame.feeder_input_kw
            if not feed.gt(0).all():
                raise ValueError(f"Positive feeder input is required for {path}")
            rate = (feed - frame.metered_load_kw) / feed
            history = rate.groupby([frame.grid_id, frame.split]).transform(
                lambda group: group.shift(1).rolling(8, min_periods=1).median())
            frame["recent_loss_deviation"] = (rate - history).fillna(0)
        if args.voltage_dispersion:
            buses = [f"bus_{i:02d}_vm_pu" for i in range(33)]
            frame["bus_voltage_std_pu"] = frame[buses].std(axis=1, ddof=0, skipna=False)
        if args.derived_features:
            feed = frame.feeder_input_kw
            if not feed.gt(0).all():
                raise ValueError(f"Positive feeder input is required for {path}")
            frame["observed_loss_rate"] = (feed - frame.metered_load_kw) / feed
            frame["voltage_span_pu"] = frame.max_voltage_pu - frame.min_voltage_pu
        assert not frame.duplicated(["grid_id", "timestamp"]).any()
        assert frame.split.isin(SPLITS).all() and np.isfinite(frame[FEATURES]).all().all()
        frame["label"] = frame.loss_type.ne("normal").astype(int)
        np.testing.assert_array_equal(frame.label, (frame.technical_anomaly | frame.ntl_anomaly).astype(int))
        if args.conditional_residuals:
            load_context = pd.get_dummies(frame[["feeder_input_kw", "grid_id"]], columns=["grid_id"])
            normal_train = frame.split.eq("train") & frame.label.eq(0)
            outcomes = {
                "conditional_loss_residual": frame.feeder_input_kw - frame.metered_load_kw,
                "conditional_voltage_residual": frame.min_voltage_pu,
            }
            for name, observed in outcomes.items():
                reference = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=100, max_leaf_nodes=15, random_state=42)
                reference.fit(load_context.loc[normal_train], observed.loc[normal_train])
                frame[name] = observed - reference.predict(load_context)
            log.info("%s conditional reference fitted to %d labelled-normal training rows",
                     path.name, normal_train.sum())
        assert np.isfinite(frame[features]).all().all()
        partitions = [frame.loc[frame.split.eq(split)] for split in SPLITS]
        assert all(a.timestamp.max() < b.timestamp.min() for a, b in zip(partitions, partitions[1:]))
        if args.ellipsoid_tc:
            features = ["conditional_loss_residual", "conditional_voltage_residual"]
        scaler = StandardScaler(with_mean=not args.ellipsoid_tc).fit(partitions[0][features])
        (train_x, train), (val_x, val), (test_x, test) = [windows(part, scaler, features) for part in partitions]
        if args.ellipsoid_tc:
            normal_train = partitions[0].loc[partitions[0].label.eq(0), features]
            reference = LedoitWolf(assume_centered=True).fit(scaler.transform(normal_train))

            def distance(x):
                endpoint = x[:, -1, :]
                return np.sqrt(np.maximum(((endpoint @ reference.precision_) * endpoint).sum(axis=1), 0))

            radius = float(np.quantile(distance(val_x)[val.label.to_numpy() == 0], .95))
            log.info("Conditional residual-space ellipsoid: features=%s radius=%.6f normal validation q=.95",
                     features, radius)
        assert val.label.nunique() == test.label.nunique() == 2
        for seed in args.seeds:
            output = args.output / f"{dataset_name}_seed{seed}"
            output.mkdir()
            handler = logging.FileHandler(output / "experiment.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            log.addHandler(handler)
            profile_handler = None
            if args.profile_log_dir:
                profile_handler = logging.FileHandler(
                    args.profile_log_dir / f"{dataset_name}_DRAD.log", encoding="utf-8")
                profile_handler.setFormatter(handler.formatter)
                log.addHandler(profile_handler)
            try:
                if args.profile_log_dir and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                torch.manual_seed(seed)
                log.info("%s seed=%s counts=%s positives=%s", path, seed,
                         [len(train), len(val), len(test)], [int(d.label.sum()) for d in (train,val,test)])
                model = make_model(len(features), WINDOW, args, device)
                if args.ellipsoid_tc:
                    model.use_ama = False
                    model.register_buffer("trend_precision", torch.tensor(
                        reference.precision_, device=device, dtype=torch.float32))
                    model.register_buffer("trend_radius", torch.tensor(radius, device=device))
                history = train_model(model, {"train": loader(train_x, train, True),
                    "val": loader(val_x, val)}, args, device, log)
                pd.DataFrame(history).to_csv(output / "training.csv", index=False)
                val_labels, val_drad = evaluate_scores(model, loader(val_x, val), device)
                test_labels, test_drad = evaluate_scores(model, loader(test_x, test), device)
                np.testing.assert_array_equal(val_labels, val.label)
                np.testing.assert_array_equal(test_labels, test.label)
                if args.profile_log_dir:
                    measure_inference(log, model, torch.from_numpy(test_x[:1]).to(device), "DRAD")
                    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else "N/A"
                    log.info("DRAD peak_allocated_cuda_MiB=%s epochs=%d", peak, len(history))
                forest = IsolationForest(random_state=seed, n_estimators=100).fit(train_x.reshape(len(train), -1))
                torch.save(model.state_dict(), output / "drad_checkpoint.pth")
                drad_name = "DRADConditionalResidual" if args.conditional_residuals else "DRAD"
                if args.ellipsoid_tc:
                    drad_name = "DRADEllipsoidTC"
                pairs = {drad_name: (val_drad, test_drad),
                         "IsolationForest": (-forest.score_samples(val_x.reshape(len(val), -1)),
                                             -forest.score_samples(test_x.reshape(len(test), -1))),
                         "LossBalance": tuple((part.feeder_input_kw - part.metered_load_kw).abs().to_numpy()
                                              for part in (val, test))}
                if args.ellipsoid_tc:
                    pairs["EllipsoidReference"] = (distance(val_x), distance(test_x))
                if args.physical_fusion:
                    pairs["PhysicalScore"] = physical_scores(train, val, test)
                    pairs[f"{drad_name}PhysicalFusion"] = fuse_scores(
                        pairs["PhysicalScore"], val_drad, test_drad)
                    log.info("Physical fusion: max(train-IQR-scaled loss balance, low maximum voltage) "
                             "+ 0.2*tanh(validation-IQR-scaled DRAD score)")
                for name, (v, t) in pairs.items():
                    result = evaluate(name, v, t, val, test, output)
                    rows.append(dict(dataset=dataset_name, seed=seed,
                                     epochs_run=len(history) if name.startswith("DRAD") else 0,
                                     stop_status=("early_stop" if len(history) < args.epochs else "epoch_cap")
                                     if name.startswith("DRAD") else "no_iterative_training", **result))
                    if name == "DRADEllipsoidTCPhysicalFusion":
                        log.info("%s", dict(result, model="DRAD"))
                    else:
                        log.info("%s", result)
                log.info("Completed")
            finally:
                log.removeHandler(handler)
                handler.close()
                if profile_handler:
                    log.removeHandler(profile_handler)
                    profile_handler.close()
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    columns = ["ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "Accuracy"]
    summary = metrics.groupby(["dataset", "model"])[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(args.output / "summary.csv")


if __name__ == "__main__":
    main()
