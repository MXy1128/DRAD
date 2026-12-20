"""Shared column order for experiment metric exports."""
import pandas as pd


def standardize_metric_rows(rows):
    return pd.DataFrame(rows).reindex(columns=[
        "dataset", "experiment", "Model", "ROC_AUC", "PR_AUC",
        "Precision", "Recall", "F1", "Accuracy", "epochs_run",
    ])
