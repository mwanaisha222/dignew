# Phase 2: Standardized Global Training Workflow

## Phase Purpose

Phase 2 standardizes the real training process used for the current DIGAMS model.

This phase is focused on the global bootstrap model trained from the combined WHO and ATLAS dataset. The goal is to make that workflow reproducible, documented, and reviewable without forcing an immediate move away from Kaggle compute.

## Why This Phase Matters

At the moment, the current model exists and is useful, but the training path needs to become easier to explain and repeat.

This phase closes that gap by ensuring:

- the current global training process is written down
- the inputs and outputs are explicit
- metrics and artifacts are captured
- the workflow can be reviewed with a mentor or stakeholder after each run

## Scope

This phase covers:

- the combined WHO + ATLAS training dataset
- Kaggle as the practical near-term training environment
- the repo-defined ML workflow as the source of truth
- DVC-based dataset and pipeline structure
- W&B-based experiment tracking

This phase does not yet cover:

- local diagnostics data retraining
- Spark implementation
- model registry promotion
- production monitoring dashboards

## Deliverables

- documented current global training workflow
- Kaggle-aligned parameter file
- executable non-DVC training runner for notebook environments
- defined outputs for artifacts, metrics, and evaluation report
- mentor review checkpoints for the first real tracked run

## Current Assets Added

- `params.kaggle.yaml`
- `ml/training/run_pipeline.py`
- `ml/evaluation/validate_phase2_outputs.py`
- `docs/kaggle-training-workflow.md`
- `docs/phase-2-completion-checklist.md`
- `docs/phase-2-mentor-review.md`
- existing `dvc.yaml` and `params.yaml`

## Verification Status

The Kaggle-friendly runner has been smoke-tested successfully on a synthetic dataset. That means the Phase 2 execution path is wired and ready for the real WHO + ATLAS dataset connection.

Real run status:

- the first real Kaggle WHO + ATLAS training run has completed successfully
- artifact validation passed
- captured metrics:
  - F1: `0.6598459668320191`
  - ROC AUC: `0.8924748973358174`
  - Threshold: `0.6`

## Expected Inputs

- combined WHO + ATLAS dataset file from Kaggle
- confirmed target label column: `target`
- Kaggle dataset mount path
- optional W&B credentials for experiment logging when internet is enabled

## Expected Outputs

- ingested dataset metadata
- prepared dataset metadata
- split metadata
- trained LightGBM model artifact
- threshold artifact
- feature and categorical column artifacts
- antibiotics list artifact
- training metrics
- evaluation report
- run summary

## Mentor Review Questions

After the first real tracked run, the mentor review should answer:

- does this workflow accurately reflect how DIGAMS currently trains the global model?
- are the captured metrics enough to compare runs responsibly?
- is Kaggle still the right temporary training environment?
- what evidence should be required before a model proceeds to governance and approval?

## Exit Criteria

Phase 2 is complete when:

- the real WHO + ATLAS workflow is connected
- one real tracked training run has been completed
- metrics and artifacts have been captured, validated, and reviewed
- mentor feedback has been incorporated into the workflow documentation
