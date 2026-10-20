from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ml.common.io_utils import ensure_dir, write_json
from ml.common.schema import (
    DEFAULT_TARGET_COLUMN,
    FEATURE_COLUMNS,
    required_columns,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the DIGAMS training dataset.")
    parser.add_argument("--input", required=True, help="Path to the ingested raw dataset CSV.")
    parser.add_argument("--output", required=True, help="Path to the cleaned dataset CSV.")
    parser.add_argument("--metadata", required=True, help="Path to the preparation metadata JSON.")
    parser.add_argument(
        "--target-column",
        default=DEFAULT_TARGET_COLUMN,
        help="Name of the training target column.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)

    expected = required_columns(args.target_column)
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(
            "Training dataset is missing required columns: " + ", ".join(missing)
        )

    prepared = frame[expected].copy()
    prepared["phenotype"] = prepared["phenotype"].fillna("unknown").replace("", "unknown")
    prepared["in_out_patient"] = (
        prepared["in_out_patient"].fillna("unknown").replace("", "unknown")
    )
    prepared["dataset"] = prepared["dataset"].fillna("unknown").replace("", "unknown")
    prepared = prepared.drop_duplicates().reset_index(drop=True)
    ensure_dir(Path(args.output).parent)
    prepared.to_csv(args.output, index=False)

    metadata = {
        "input_path": args.input,
        "output_path": args.output,
        "target_column": args.target_column,
        "feature_columns": FEATURE_COLUMNS,
        "row_count": int(len(prepared)),
        "column_count": int(len(prepared.columns)),
    }
    write_json(args.metadata, metadata)


if __name__ == "__main__":
    main()
