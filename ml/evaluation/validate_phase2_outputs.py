from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REQUIRED_FILES = [
    "run_summary.json",
    "metrics.json",
    "training_metadata.json",
    "evaluation_report.json",
    "tuned_lgbm.pkl",
    "threshold.pkl",
    "feature_columns.pkl",
    "cat_cols.pkl",
    "antibiotics.pkl",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate that the required Phase 2 training outputs exist."
    )
    parser.add_argument(
        "--artifacts-dir",
        default="ml/artifacts/model",
        help="Directory containing training outputs.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)

    missing = [name for name in REQUIRED_FILES if not (artifacts_dir / name).exists()]
    if missing:
        print("Phase 2 validation failed. Missing files:")
        for name in missing:
            print(f"- {name}")
        sys.exit(1)

    metrics = read_json(artifacts_dir / "metrics.json")
    evaluation = read_json(artifacts_dir / "evaluation_report.json")
    summary = read_json(artifacts_dir / "run_summary.json")

    print("Phase 2 validation passed.")
    print(f"Artifacts directory: {artifacts_dir}")
    print(f"Run name: {summary.get('run_name', 'unknown')}")
    print(f"F1: {metrics.get('f1', 'unknown')}")
    print(f"ROC AUC: {evaluation.get('roc_auc', 'unknown')}")
    print(f"Threshold: {evaluation.get('threshold', 'unknown')}")


if __name__ == "__main__":
    main()
