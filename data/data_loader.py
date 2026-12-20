import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class TimeSeriesDataset(Dataset):
    """时序数据的Dataset类"""
    def __init__(self, X, y, seq_len):
        self.X = X
        self.y = y
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        import torch
        return (
            torch.FloatTensor(self.X[idx:idx + self.seq_len]),
            torch.FloatTensor([self.y[idx + self.seq_len]])
        )


class IndexedTimeSeriesDataset(Dataset):
    """Sequence dataset whose end points are explicitly selected."""

    def __init__(self, X, y, seq_len, end_indices):
        self.X = X
        self.y = y
        self.seq_len = seq_len
        self.end_indices = np.asarray(end_indices, dtype=int)

    def __len__(self):
        return len(self.end_indices)

    def __getitem__(self, idx):
        import torch
        end = self.end_indices[idx]
        return (
            torch.FloatTensor(self.X[end - self.seq_len:end]),
            torch.FloatTensor([self.y[end]]),
        )


def _prepared_feature_frame(df, include_prophet=False, target_grid=None):
    """Choose finite model inputs without label-generation leakage."""
    metadata = {
        "is_anomaly", "has incorrect data", "data_quality_issue",
        "partial_measurement_missing", "weak_anomaly_score", "weak_signal_count",
    }
    excluded_suffixes = ("_weak_score", "_physical_violation")
    def is_label_derived(col):
        base = col.removesuffix("__clean").removesuffix("__missing")
        return (base in metadata or base.endswith(excluded_suffixes)
                or base in {"system_label", "label_confidence", "label_reason"}
                or base.endswith(("_label", "_event_id", "_label_confidence", "_label_reason")))

    clean_replacements = {c[:-7]: c for c in df.columns if c.endswith("__clean")}
    selected = []
    shared = {"demand", "season_x", "season_y", "month_x", "month_y",
              "week_x", "week_y", "weekday_x", "weekday_y", "holiday",
              "hour_x", "hour_y"}

    def belongs_to_target(col):
        if target_grid is None:
            return True
        base = col.removesuffix("__clean").removesuffix("__missing")
        return (base in shared or base.startswith(f"grid{target_grid}-")
                or base.startswith(f"grid{target_grid}_"))

    for col in df.columns:
        if (col in metadata or col in clean_replacements or col.endswith("__missing")
                or col.endswith("_label") or col.endswith("_event_id")):
            continue
        if is_label_derived(col) or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if not include_prophet and "-prophet-" in col:
            continue
        if not belongs_to_target(col):
            continue
        selected.append(clean_replacements.get(col, col))
    selected.extend(c for c in df.columns if c.endswith("__missing")
                    and "prophet" not in c and belongs_to_target(c)
                    and not is_label_derived(c))
    selected = list(dict.fromkeys(selected))
    X = df[selected].astype(float)
    if not np.isfinite(X.to_numpy()).all():
        bad = X.columns[~np.isfinite(X.to_numpy()).all(axis=0)].tolist()
        raise ValueError(f"Prepared features still contain non-finite values: {bad}")
    return X, selected


def load_prepared_data(train_csv, test_csv, seq_len, val_fraction=0.2,
                       include_prophet=False, label_col="is_anomaly",
                       target_grid=None):
    """Leakage-safe loader for outputs of prepare_line_loss_data.py.

    Training windows must be entirely high-confidence normal. Validation and test
    retain only confidently labeled end points. RobustScaler is fitted only on
    the chronological training portion's high-confidence normal rows.
    """
    from sklearn.preprocessing import RobustScaler

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    train_X, feature_cols = _prepared_feature_frame(train_df, include_prophet, target_grid)
    test_X, test_cols = _prepared_feature_frame(test_df, include_prophet, target_grid)
    if feature_cols != test_cols:
        raise ValueError("Train/test prepared feature columns do not match.")

    if label_col not in train_df or label_col not in test_df:
        raise KeyError(f"Missing requested label column: {label_col}")
    y_train = train_df[label_col].to_numpy(dtype=int)
    y_test = test_df[label_col].to_numpy(dtype=int)
    boundary = int(len(train_df) * (1.0 - val_fraction))
    fit_mask = (np.arange(len(train_df)) < boundary) & (y_train == 0)
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    scaler.fit(train_X.loc[fit_mask])
    X_train = scaler.transform(train_X)
    X_test = scaler.transform(test_X)

    train_ends = [
        end for end in range(seq_len, boundary)
        if np.all(y_train[end - seq_len:end + 1] == 0)
    ]
    val_ends = np.arange(max(boundary, seq_len), len(train_df))
    val_ends = val_ends[y_train[val_ends] >= 0]
    test_ends = np.arange(seq_len, len(test_df))
    test_ends = test_ends[y_test[test_ends] >= 0]
    return {
        "train": IndexedTimeSeriesDataset(X_train, y_train, seq_len, train_ends),
        "val": IndexedTimeSeriesDataset(X_train, y_train, seq_len, val_ends),
        "test": IndexedTimeSeriesDataset(X_test, y_test, seq_len, test_ends),
        "input_dim": len(feature_cols),
        "scaler": scaler,
        "feature_cols": feature_cols,
    }


def load_data(csv_path, seq_len):
    """加载和预处理时序数据"""
    print("=== data/data_loader.py: load_data called ===")
    print(f"CSV path: {csv_path}")
    print(f"Sequence length: {seq_len}")
    df = pd.read_csv(csv_path)
    print(f"DataFrame columns: {list(df.columns)}")
    label_col = "is_anomaly"
    print(f"Using label column: {label_col}")
    exclude = [
        'date', 'is_anomaly',
    ]
    feature_cols = [c for c in df.columns if c not in exclude]
    print(f"Feature columns: {feature_cols}")
    X = df[feature_cols].values
    print(f"X shape: {X.shape}")
    y = df[label_col].values.astype(int)
    print(f"y shape: {y.shape}")

    n = len(X)
    train, val = int(n * 0.6), int(n * 0.8)
    # Fit only on the training period.  The previous full-series fit leaked
    # validation/test distribution information into training.
    scaler = StandardScaler()
    scaler.fit(X[:train])
    X = scaler.transform(X)
    return {
        "train": TimeSeriesDataset(X[:train], y[:train], seq_len),
        "val": TimeSeriesDataset(X[train:val], y[train:val], seq_len),
        "test": TimeSeriesDataset(X[val:], y[val:], seq_len),
        "input_dim": X.shape[1],
        "scaler": scaler,
        "feature_cols": feature_cols  # 保存特征名，方便可视化
    }
