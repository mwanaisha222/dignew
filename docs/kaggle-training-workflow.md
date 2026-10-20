# Kaggle Training Workflow for DIGAMS Global Model

## Purpose

This guide explains how to run the current DIGAMS global-model training workflow in Kaggle while keeping the repository as the source of truth.

## Why Kaggle Still Fits

The first production model was trained on a large combined WHO + ATLAS dataset. If Kaggle remains the most practical place to train that dataset, the redesign does not require changing that immediately.

The key idea is:

- training can still run on Kaggle
- the workflow definition should still live in this repository
- metrics, artifacts, and lineage should still be tracked consistently

## Files To Use

- `params.kaggle.yaml`
- `ml/training/run_pipeline.py`
- `requirements-ml.txt`

## Kaggle Execution Steps

### 1. Upload or mount the repository

The Kaggle notebook should run with the DIGAMS repository available in the working directory.

### 2. Attach the WHO + ATLAS dataset

Set the dataset path in `params.kaggle.yaml` so it points to the actual Kaggle input file.

Example:

`/kaggle/input/amr-final-schema-v1-parquet/amr_final_schema_v1.parquet`

The workflow supports both CSV and Parquet ingestion. For the Kaggle dataset currently identified for Phase 2, Parquet is the expected input format.

### 3. Install workflow dependencies

Recommended command:

```bash
pip install -r requirements.txt -r requirements-ml.txt
```

### 4. Configure W&B if enabled

If `training.enable_wandb` is `true`, authenticate W&B in Kaggle before running the workflow.

For Kaggle notebooks without internet access, set `training.enable_wandb: false` and rely on the local output files for the Phase 2 run.

### 5. Run the training workflow

Recommended command:

```bash
python -m ml.training.run_pipeline --params-file params.kaggle.yaml --output-root ml
```

### 6. Review outputs

Important outputs will be created under:

- `ml/datasets/raw/`
- `ml/datasets/processed/`
- `ml/datasets/splits/`
- `ml/artifacts/model/`

Key review files:

- `ml/artifacts/model/run_summary.json`
- `ml/artifacts/model/metrics.json`
- `ml/artifacts/model/evaluation_report.json`

## What To Bring Back To The Repo Review

After each tracked Kaggle run, capture:

- the params file used
- dataset identity and version notes
- W&B run link if enabled
- evaluation report
- mentor feedback on the run outcome

## Presentation Summary

The DIGAMS redesign does not force training off Kaggle immediately. Instead, it standardizes the workflow so Kaggle training becomes documented, repeatable, and auditable.
