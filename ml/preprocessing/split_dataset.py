from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.common.io_utils import ensure_dir, write_json
from ml.common.schema import DEFAULT_TARGET_COLUMN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split DIGAMS training data.")
    parser.add_argument("--input", required=True, help="Path to the prepared dataset CSV.")
    parser.add_argument("--train-output", required=True, help="Path to write the train split.")
    parser.add_argument("--valid-output", required=True, help="Path to write the validation split.")
    parser.add_argument("--test-output", required=True, help="Path to write the test split.")
    parser.add_argument("--metadata", required=True, help="Path to write split metadata JSON.")
    parser.add_argument(
        "--target-column",
        default=DEFAULT_TARGET_COLUMN,
        help="Name of the training target column.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def maybe_stratify(frame: pd.DataFrame, target_column: str):
    target = frame[target_column]
    return target if target.nunique() > 1 else None


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)

    train_valid, test = train_test_split(
        frame,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=maybe_stratify(frame, args.target_column),
    )

    adjusted_valid_size = args.valid_size / (1 - args.test_size)
    train, valid = train_test_split(
        train_valid,
        test_size=adjusted_valid_size,
        random_state=args.random_state,
        stratify=maybe_stratify(train_valid, args.target_column),
    )

    ensure_dir(Path(args.train_output).parent)
    ensure_dir(Path(args.valid_output).parent)
    ensure_dir(Path(args.test_output).parent)
    train.to_csv(args.train_output, index=False)
    valid.to_csv(args.valid_output, index=False)
    test.to_csv(args.test_output, index=False)

    metadata = {
        "input_path": args.input,
        "target_column": args.target_column,
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "test_rows": int(len(test)),
        "test_size": args.test_size,
        "valid_size": args.valid_size,
        "random_state": args.random_state,
    }
    write_json(args.metadata, metadata)


if __name__ == "__main__":
    main()
