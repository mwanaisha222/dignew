from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ml.common.io_utils import ensure_parent, timestamp_utc, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest a raw training dataset.")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the source CSV or Parquet dataset.",
    )
    parser.add_argument("--output", required=True, help="Path to write the managed raw CSV.")
    parser.add_argument(
        "--metadata",
        required=True,
        help="Path to write dataset metadata as JSON.",
    )
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="Human-readable dataset name for traceability.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.input)
    destination = ensure_parent(args.output)

    if not source.exists():
        raise FileNotFoundError(f"Source dataset not found: {source}")

    suffix = source.suffix.lower()
    if suffix == ".csv":
        shutil.copy2(source, destination)
        frame = pd.read_csv(destination)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(source)
        frame.to_csv(destination, index=False)
    else:
        raise ValueError(
            f"Unsupported dataset format '{suffix}'. Expected CSV or Parquet."
        )

    metadata = {
        "dataset_name": args.dataset_name,
        "ingested_at_utc": timestamp_utc(),
        "source_path": str(source),
        "managed_path": str(destination),
        "source_format": suffix,
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": list(frame.columns),
    }
    write_json(args.metadata, metadata)


if __name__ == "__main__":
    main()
