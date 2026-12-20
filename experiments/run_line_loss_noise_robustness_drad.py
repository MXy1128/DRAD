import argparse
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.ra_bigru_vae import RA_BiGRU_VAE
from experiments.metric_table import standardize_metric_rows
from experiments.runtime_profile import clock


LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"


def setup_logging(prefix):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger = logging.getLogger(prefix)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding="utf-8-sig")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger, log_file


def make_output_dir(prefix):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = RESULTS_DIR / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WindowDataset(Dataset):
    def __init__(self, x, y, seq_len):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.int64)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.x) - self.seq_len

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.seq_len]
        y = self.y[idx + self.seq_len]
        return torch.from_numpy(x), torch.tensor([float(y)], dtype=torch.float32)


def load_line_loss_data(csv_path, seq_len, scaler_scope="full"):
    df = pd.read_csv(csv_path)
    label_col = "is_anomaly"
    exclude = {"date", label_col}
    feature_cols = [c for c in df.columns if c not in exclude]
    x_raw = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=np.int64)

    n = len(x_raw)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    if scaler_scope == "full":
        scaler = StandardScaler().fit(x_raw)
    elif scaler_scope == "train":
        scaler = StandardScaler().fit(x_raw[:train_end])
    else:
        raise ValueError("--scaler-scope must be 'full' or 'train'")
    x = scaler.transform(x_raw).astype(np.float32)
    splits = {
        "train": (x[:train_end], y[:train_end]),
        "val": (x[train_end:val_end], y[train_end:val_end]),
        "test": (x[val_end:], y[val_end:]),
    }
    datasets = {name: WindowDataset(xs, ys, seq_len) for name, (xs, ys) in splits.items()}
    return {
        "datasets": datasets,
        "splits": splits,
        "input_dim": x.shape[1],
        "feature_cols": feature_cols,
        "scaler_scope": scaler_scope,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def make_model(input_dim, seq_len, args, device):
    return RA_BiGRU_VAE(
        input_dim=input_dim,
        seq_len=seq_len,
        gru_hidden=args.gru_hidden,
        latent_dim=args.latent_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        cycle_len=args.cycle_len,
        num_gru_layers=args.num_gru_layers,
        use_residual=True,
        use_attention=True,
        use_ama=True,
        use_tc=True,
    ).to(device)


def drad_loss(model, x, lambda_tc=0.1, kl_weight=0.1):
    _, mu, logvar = model(x)
    inter = model.intermediate_results
    deviation_comp = inter.get("deviation_comp", x)
    recon_loss = ((inter["recon_dev"] - deviation_comp) ** 2).mean()
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    tc_loss = 0.0
    if model.use_residual and model.use_tc:
        normal_comp = inter["normal_comp"]
        local_smooth = ((normal_comp[:, 1:] - normal_comp[:, :-1]) ** 2).mean() * 0.5
        cycle_smooth = 0.0
        if normal_comp.shape[1] >= model.cycle_len:
            phases = normal_comp.unfold(1, model.cycle_len, model.cycle_len)
            phases = phases.permute(0, 1, 3, 2)
            if phases.shape[1] > 1:
                cycle_smooth = ((phases[:, 1:] - phases[:, :-1]) ** 2).mean()
        tc_loss = local_smooth + cycle_smooth
        if hasattr(model, "trend_precision"):
            tc_loss = tc_loss + normal_comp.square().mean()
            if model.training:
                perturbed = x.clone()
                signs = torch.where(torch.rand_like(x[:, :1, :]) < .5, -2., 2.)
                perturbed[:, -5:] += signs
                tc_loss = tc_loss + (model.project_trend(perturbed) - normal_comp).square().mean()
        if getattr(model, "robust_tc", False):
            # Compute the anchor from observations so the encoder cannot move the target.
            padded = torch.nn.functional.pad(x.detach().transpose(1, 2), (2, 2), mode="replicate")
            anchor = padded.unfold(-1, 5, 1).median(dim=-1).values.transpose(1, 2)
            curvature = normal_comp.diff(n=2, dim=1).abs().mean()
            fidelity = torch.nn.functional.huber_loss(normal_comp, anchor, delta=1.0)
            tc_loss = tc_loss + 0.1 * curvature + fidelity
    return recon_loss + kl_weight * kl_loss + lambda_tc * tc_loss


def train_model(model, loaders, args, device, logger):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_val = float("inf")
    best_train = float("inf")
    wait = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = clock(device) if getattr(args, "profile_log_dir", None) else None
        model.train()
        train_losses = []
        for x, _ in loaders["train"]:
            x = x.to(device)
            opt.zero_grad(set_to_none=True)
            loss = drad_loss(model, x, lambda_tc=args.lambda_tc, kl_weight=args.kl_weight)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.detach().cpu()))

        train_seconds = clock(device) - epoch_start if epoch_start is not None else None
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, _ in loaders["val"]:
                x = x.to(device)
                loss = drad_loss(model, x, lambda_tc=args.lambda_tc, kl_weight=args.kl_weight)
                val_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if train_seconds is not None:
            history[-1]["train_seconds"] = train_seconds
            logger.info("DRAD epoch=%d train_seconds=%.6f", epoch, train_seconds)
        logger.info(f"DRAD | Epoch {epoch}/{args.epochs} | Train Loss={train_loss:.6f}")
        if train_loss < best_train - args.early_tol:
            best_train = train_loss
            wait = 0
        else:
            wait += 1
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch >= args.min_epochs and wait >= args.early_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def add_gaussian_noise(x, sigma, rng):
    if sigma <= 0:
        return x.copy()
    noise = rng.normal(loc=0.0, scale=sigma, size=x.shape).astype(np.float32)
    return (x + noise).astype(np.float32)


def evaluate_scores(model, loader, device):
    model.eval()
    scores = []
    labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _, mu, logvar = model(x)
            inter = model.intermediate_results
            deviation_comp = inter.get("deviation_comp", x)
            recon_error = ((inter["recon_dev"] - deviation_comp) ** 2).mean(dim=(1, 2))
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            scores.append((recon_error + kl).detach().cpu().numpy())
            labels.append(y.numpy().reshape(-1))
    return np.concatenate(labels).astype(int), np.concatenate(scores).astype(float)


def compute_metrics(labels, scores):
    labels = labels.reshape(-1).astype(int)
    scores = scores.reshape(-1).astype(float)
    valid = np.isfinite(labels) & np.isfinite(scores)
    labels = labels[valid]
    scores = scores[valid]

    precision_curve, recall_curve, thresholds = precision_recall_curve(labels, scores)
    f1_curve = 2 * precision_curve * recall_curve / (precision_curve + recall_curve + 1e-12)
    best_idx = int(np.argmax(f1_curve[:-1])) if len(f1_curve) > 1 else 0
    threshold = thresholds[best_idx] if len(thresholds) > best_idx else float(np.median(scores))
    pred = (scores > threshold).astype(int)

    precision = float(precision_score(labels, pred, zero_division=0))
    recall = float(recall_score(labels, pred, zero_division=0))
    f1 = float(2 * precision * recall / (precision + recall + 1e-12))
    return {
        "ROC_AUC": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else float("nan"),
        "PR_AUC": float(average_precision_score(labels, scores)) if len(np.unique(labels)) > 1 else float("nan"),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": float(accuracy_score(labels, pred)),
        "Threshold": float(threshold),
    }


def build_markdown_table(df):
    metric_cols = ["ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "Accuracy"]
    headers = ["Noise Sigma", "Noise Ratio", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "Accuracy"]
    lines = [
        "# DRAD Noise Robustness on Line-loss Data",
        "",
        "Noise is Gaussian perturbation added to standardized test features. Values are percentages except noise sigma.",
        "",
        "| " + " | ".join(headers) + " |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in df.iterrows():
        vals = [
            f"{row['noise_sigma']:.4g}",
            f"{row['noise_ratio'] * 100:.1f}%",
            *[f"{row[c] * 100:.2f}" for c in metric_cols],
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="DRAD noise perturbation robustness analysis on line-loss data.")
    parser.add_argument("--csv-path", default=str(ROOT / "dataset" / "grid1_data.csv"))
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--early-patience", type=int, default=7)
    parser.add_argument("--early-tol", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--noise-sigmas", nargs="+", type=float, default=[0.0, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20])
    parser.add_argument("--noise-repeats", type=int, default=1)
    parser.add_argument("--scaler-scope", choices=["full", "train"], default="full", help="Use 'full' to match the original line-loss load_data protocol.")
    parser.add_argument("--checkpoint", default=str(ROOT / "best_ra_bi_gru_vae_adapted.pth"))
    parser.add_argument("--force-train", action="store_true", help="Train a new model even when --checkpoint exists.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lambda-tc", type=float, default=0.1)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--gru-hidden", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cycle-len", type=int, default=24)
    parser.add_argument("--num-gru-layers", type=int, default=1)
    parser.add_argument("--out-prefix", default="line_loss_noise_robustness_drad")
    args = parser.parse_args()

    logger, log_file = setup_logging(args.out_prefix)
    out_dir = make_output_dir(args.out_prefix)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info("DRAD noise perturbation robustness analysis on line-loss data")
    logger.info(f"Device: {device}")
    logger.info(f"CSV path: {args.csv_path}")
    logger.info(f"Noise sigmas: {args.noise_sigmas}")
    logger.info(f"Noise repeats: {args.noise_repeats}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Result dir: {out_dir}")
    logger.info("=" * 70)

    data = load_line_loss_data(args.csv_path, args.seq_len, scaler_scope=args.scaler_scope)
    loaders = {
        name: DataLoader(ds, batch_size=args.batch_size, shuffle=(name == "train"), num_workers=0)
        for name, ds in data["datasets"].items()
    }
    logger.info(
        f"Data loaded | input_dim={data['input_dim']} | "
        f"train={len(data['datasets']['train'])} | val={len(data['datasets']['val'])} | test={len(data['datasets']['test'])}"
    )

    model = make_model(data["input_dim"], args.seq_len, args, device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    history = []
    if checkpoint and checkpoint.is_file() and not args.force_train:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        logger.info(f"Loaded DRAD checkpoint: {checkpoint}")
    else:
        if checkpoint and not checkpoint.is_file():
            logger.info(f"Checkpoint not found, training from scratch: {checkpoint}")
        start = time.time()
        history = train_model(model, loaders, args, device, logger)
        logger.info(f"Training completed | elapsed={time.time() - start:.2f}s")
        torch.save(model.state_dict(), out_dir / "drad_line_loss_noise_robustness_model.pth")
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8-sig")

    test_x, test_y = data["splits"]["test"]
    clean_std = float(np.std(test_x))
    rows = []
    score_dir = out_dir / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    for sigma in args.noise_sigmas:
        repeat_rows = []
        for repeat in range(args.noise_repeats):
            rng = np.random.default_rng(args.seed + repeat * 1009 + int(round(sigma * 100000)))
            noisy_x = add_gaussian_noise(test_x, sigma, rng)
            noise = noisy_x - test_x
            noise_ratio = float(np.std(noise) / (clean_std + 1e-12))
            noisy_ds = WindowDataset(noisy_x, test_y, args.seq_len)
            noisy_loader = DataLoader(noisy_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            labels, scores = evaluate_scores(model, noisy_loader, device)
            adaptive_metrics = compute_metrics(labels, scores)
            row = {
                "noise_sigma": float(sigma),
                "repeat": int(repeat),
                "noise_ratio": noise_ratio,
                **adaptive_metrics,
            }
            repeat_rows.append(row)
            np.savez_compressed(
                score_dir / f"sigma_{sigma:g}_repeat_{repeat}_scores_labels.npz",
                scores=scores,
                labels=labels,
            )
            logger.info(
                f"sigma={sigma:g} repeat={repeat} | ROC_AUC={row['ROC_AUC']:.4f} | PR_AUC={row['PR_AUC']:.4f} | "
                f"Precision={row['Precision']:.4f} | Recall={row['Recall']:.4f} | F1={row['F1']:.4f} | Accuracy={row['Accuracy']:.4f}"
            )

        avg = pd.DataFrame(repeat_rows).mean(numeric_only=True).to_dict()
        avg["noise_sigma"] = float(sigma)
        avg["repeat"] = "mean"
        rows.append(avg)

    results = pd.DataFrame(rows)
    metric_rows = []
    epochs_run = int(history[-1]["epoch"]) if history else None
    for _, row in results.iterrows():
        metric_rows.append(
            {
                "dataset": "GRID",
                "experiment": "Noise_Robustness",
                "Model": f"sigma_{row['noise_sigma']:g}",
                "ROC_AUC": row["ROC_AUC"],
                "PR_AUC": row["PR_AUC"],
                "Precision": row["Precision"],
                "Recall": row["Recall"],
                "F1": row["F1"],
                "Accuracy": row["Accuracy"],
                "epochs_run": epochs_run,
            }
        )
    standard_metrics = standardize_metric_rows(metric_rows)
    standard_metrics.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    standard_metrics.to_csv(out_dir / "noise_robustness_metrics.csv", index=False, encoding="utf-8-sig")
    percent = standard_metrics.copy()
    for col in ["ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "Accuracy"]:
        percent[col] = percent[col] * 100
    percent.to_csv(out_dir / "noise_robustness_metrics_percent.csv", index=False, encoding="utf-8-sig")
    (out_dir / "noise_robustness_table.md").write_text(build_markdown_table(results), encoding="utf-8")

    summary = {
        "log_file": str(log_file),
        "result_dir": str(out_dir),
        "csv_path": str(args.csv_path),
        "seq_len": args.seq_len,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "noise_sigmas": args.noise_sigmas,
        "noise_repeats": args.noise_repeats,
        "scaler_scope": args.scaler_scope,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "force_train": bool(args.force_train),
        "feature_cols": data["feature_cols"],
        "protocol": "Train DRAD on clean line-loss train/validation data, add Gaussian noise to standardized test features, and evaluate robustness.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Metrics: {out_dir / 'metrics.csv'}")
    logger.info(f"Paper table: {out_dir / 'noise_robustness_table.md'}")


if __name__ == "__main__":
    main()
