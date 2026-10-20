from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the DIGAMS training workflow outside DVC, including Kaggle."
    )
    parser.add_argument(
        "--params-file",
        default="params.yaml",
        help="Path to the YAML parameter file.",
    )
    parser.add_argument(
        "--output-root",
        default="ml",
        help="Root folder for workflow outputs.",
    )
    return parser.parse_args()


def load_params(path: str) -> dict:
    try:
        import yaml  # type: ignore

        with open(path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    except ImportError:
        return load_simple_yaml(path)


def load_simple_yaml(path: str) -> dict:
    """Fallback parser for the simple nested params files used in this repo."""
    parsed: dict[str, dict[str, object]] = {}
    current_section: str | None = None

    with open(path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n\r")
            stripped = line.strip()
            stripped = stripped.lstrip("\ufeff")
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent == 0 and stripped.endswith(":"):
                key = stripped[:-1].strip()
                parsed[key] = {}
                current_section = key
                continue
            if current_section is None:
                continue
            child_key, child_value = [part.strip() for part in stripped.split(":", 1)]
            parsed[current_section][child_key] = coerce_value(child_value)

    return parsed


def coerce_value(value: str) -> object:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    params = load_params(args.params_file)
    output_root = Path(args.output_root)

    dataset = params["dataset"]
    preprocessing = params["preprocessing"]
    split = params["split"]
    training = params["training"]

    raw_dir = output_root / "datasets" / "raw"
    processed_dir = output_root / "datasets" / "processed"
    splits_dir = output_root / "datasets" / "splits"
    artifacts_dir = output_root / "artifacts" / "model"

    commands = [
        [
            sys.executable,
            "-m",
            "ml.datasets.ingest_dataset",
            "--input",
            dataset["source_path"],
            "--output",
            str(raw_dir / "current.csv"),
            "--metadata",
            str(raw_dir / "metadata.json"),
            "--dataset-name",
            dataset["name"],
        ],
        [
            sys.executable,
            "-m",
            "ml.preprocessing.prepare_dataset",
            "--input",
            str(raw_dir / "current.csv"),
            "--output",
            str(processed_dir / "prepared.csv"),
            "--metadata",
            str(processed_dir / "metadata.json"),
            "--target-column",
            preprocessing["target_column"],
        ],
        [
            sys.executable,
            "-m",
            "ml.preprocessing.split_dataset",
            "--input",
            str(processed_dir / "prepared.csv"),
            "--train-output",
            str(splits_dir / "train.csv"),
            "--valid-output",
            str(splits_dir / "valid.csv"),
            "--test-output",
            str(splits_dir / "test.csv"),
            "--metadata",
            str(splits_dir / "metadata.json"),
            "--target-column",
            preprocessing["target_column"],
            "--test-size",
            str(split["test_size"]),
            "--valid-size",
            str(split["valid_size"]),
            "--random-state",
            str(split["random_state"]),
        ],
        [
            sys.executable,
            "-m",
            "ml.training.train_lgbm",
            "--train-path",
            str(splits_dir / "train.csv"),
            "--valid-path",
            str(splits_dir / "valid.csv"),
            "--artifacts-dir",
            str(artifacts_dir),
            "--run-name",
            str(training["run_name"]),
            "--project",
            str(training["project"]),
            "--enable-wandb",
            str(training["enable_wandb"]).lower(),
            "--target-column",
            preprocessing["target_column"],
            "--learning-rate",
            str(training["learning_rate"]),
            "--n-estimators",
            str(training["n_estimators"]),
            "--num-leaves",
            str(training["num_leaves"]),
            "--random-state",
            str(training["random_state"]),
        ],
        [
            sys.executable,
            "-m",
            "ml.evaluation.evaluate_model",
            "--test-path",
            str(splits_dir / "test.csv"),
            "--model-path",
            str(artifacts_dir / "tuned_lgbm.pkl"),
            "--threshold-path",
            str(artifacts_dir / "threshold.pkl"),
            "--report-path",
            str(artifacts_dir / "evaluation_report.json"),
            "--target-column",
            preprocessing["target_column"],
        ],
    ]

    for command in commands:
        run_command(command)


if __name__ == "__main__":
    main()
