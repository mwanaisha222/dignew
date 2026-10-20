# DIGAMS ML Foundation

## Purpose

This directory holds the training-side foundation for the DIGAMS AMR redesign.

The current production API already serves predictions, but the repository did not yet contain a structured machine learning workflow. This folder introduces that missing foundation so the team can:

- trace how training data moves through the pipeline
- standardize preprocessing and evaluation
- prepare for DVC dataset versioning
- prepare for Weights & Biases experiment tracking

## Current Scope

This foundation includes:

- dataset ingestion
- dataset preparation and validation
- train/validation/test splitting
- LightGBM training
- evaluation and metric reporting
- optional W&B tracking hooks
- DVC stage definitions
- a Kaggle-friendly orchestration script for the current global training workflow

## Important Note

The workflow is scaffolded against the real production model schema, but it still needs the actual source training dataset path and final target column confirmation before the full DVC pipeline can be executed end to end.

## Expected Feature Schema

Model feature columns:

- `species`
- `family`
- `country`
- `age_group`
- `source`
- `antibiotic`
- `year`
- `phenotype`
- `in_out_patient`
- `dataset`

Expected target:

- configurable in `params.yaml`

## Workflow Steps

### 1. Ingest

Copies the source dataset into the managed ML workspace and records dataset metadata.

### 2. Prepare

Validates required columns, fills known defaults used by the serving layer, removes duplicates, and creates a cleaned training table.

### 3. Split

Creates train, validation, and test splits for repeatable experimentation.

### 4. Train

Fits a LightGBM classifier, computes a validation threshold, and saves the same core artifacts used by the inference service.

### 5. Evaluate

Measures model performance on the held-out test set and stores a report for auditability.

## Key Files

- `datasets/ingest_dataset.py`
- `preprocessing/prepare_dataset.py`
- `preprocessing/split_dataset.py`
- `training/train_lgbm.py`
- `evaluation/evaluate_model.py`
- `training/run_pipeline.py`
- `common/schema.py`
- `common/tracking.py`

## DVC and W&B

- DVC stages are defined at the repository root in `dvc.yaml`
- pipeline parameters are defined in `params.yaml`
- W&B logging is optional and controlled through `params.yaml`

## What Still Needs Team Input

- the authoritative raw training dataset location
- the confirmed target column name in the training table
- W&B project and entity naming
- whether artifact storage will stay local first or move directly to remote storage
