from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.common.io_utils import ensure_dir, write_json
from ml.common.schema import (
    CATEGORICAL_COLUMNS,
    DEFAULT_TARGET_COLUMN,
    FEATURE_COLUMNS,
)
from ml.common.tracking import RunTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the DIGAMS LightGBM model.")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--valid-path", required=True)
    parser.add_argument("--artifacts-dir", required=True)
    parser.add_argument("--run-name", default="foundation-run")
    parser.add_argument("--project", default="digams-amr")
    parser.add_argument("--enable-wandb", default="false")
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].astype("category")
    return features


def find_best_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.1, 0.9, 81):
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, float(best_f1)


def compute_metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    roc_auc = (
        float(roc_auc_score(y_true, probabilities))
        if y_true.nunique() > 1
        else None
    )
    metrics = {
        "roc_auc": roc_auc,
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "threshold": float(threshold),
    }
    return metrics


def main() -> None:
    args = parse_args()
    tracker = RunTracker(
        run_name=args.run_name,
        output_dir=args.artifacts_dir,
        enable_wandb=args.enable_wandb,
        project=args.project,
    )

    train_frame = pd.read_csv(args.train_path)
    valid_frame = pd.read_csv(args.valid_path)

    x_train = prepare_features(train_frame)
    y_train = train_frame[args.target_column]
    x_valid = prepare_features(valid_frame)
    y_valid = valid_frame[args.target_column]

    model = LGBMClassifier(
        objective="binary",
        learning_rate=args.learning_rate,
        n_estimators=args.n_estimators,
        num_leaves=args.num_leaves,
        random_state=args.random_state,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    valid_probabilities = model.predict_proba(x_valid)[:, 1]
    threshold, best_f1 = find_best_threshold(y_valid, valid_probabilities)
    metrics = compute_metrics(y_valid, valid_probabilities, threshold)

    artifacts_dir = ensure_dir(args.artifacts_dir)
    joblib.dump(model, Path(artifacts_dir) / "tuned_lgbm.pkl")
    joblib.dump(threshold, Path(artifacts_dir) / "threshold.pkl")
    joblib.dump(FEATURE_COLUMNS, Path(artifacts_dir) / "feature_columns.pkl")
    joblib.dump(CATEGORICAL_COLUMNS, Path(artifacts_dir) / "cat_cols.pkl")
    joblib.dump(sorted(train_frame["antibiotic"].dropna().unique().tolist()), Path(artifacts_dir) / "antibiotics.pkl")

    tracker.log_summary(
        {
            "target_column": args.target_column,
            "train_rows": int(len(train_frame)),
            "valid_rows": int(len(valid_frame)),
            "best_validation_f1": best_f1,
            "artifacts_dir": str(artifacts_dir),
        }
    )
    tracker.log_metrics(metrics)
    write_json(
        Path(artifacts_dir) / "training_metadata.json",
        {
            "run_name": args.run_name,
            "target_column": args.target_column,
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "metrics": metrics,
        },
    )
    tracker.finish()


if __name__ == "__main__":
    main()
