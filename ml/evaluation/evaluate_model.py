from __future__ import annotations

import argparse
from pathlib import Path

import joblib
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

from ml.common.io_utils import write_json
from ml.common.schema import CATEGORICAL_COLUMNS, DEFAULT_TARGET_COLUMN, FEATURE_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a DIGAMS model on a test split.")
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--threshold-path", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    return parser.parse_args()


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].astype("category")
    return features


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.test_path)
    model = joblib.load(args.model_path)
    threshold = joblib.load(args.threshold_path)

    features = prepare_features(frame)
    target = frame[args.target_column]
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    roc_auc = (
        float(roc_auc_score(target, probabilities))
        if target.nunique() > 1
        else None
    )

    report = {
        "test_rows": int(len(frame)),
        "roc_auc": roc_auc,
        "average_precision": float(average_precision_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "threshold": float(threshold),
        "model_path": str(Path(args.model_path)),
    }
    write_json(args.report_path, report)


if __name__ == "__main__":
    main()
