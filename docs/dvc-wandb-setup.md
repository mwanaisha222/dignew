# DVC and W&B Setup Guide

## Purpose

This guide explains what has already been wired into the repository and what still needs to be configured before the training pipeline can run end to end.

## Already Added

- `dvc.yaml` with pipeline stages
- `params.yaml` with workflow parameters
- `requirements-ml.txt` for ML-only tooling
- training scripts that can save local metrics
- optional W&B run tracking hooks

## What Needs To Be Confirmed

- the raw dataset file path
- the training target column name
- whether DVC remote storage will be local-first or cloud-backed
- the W&B project naming convention

## Intended Execution Order

1. install ML workflow dependencies
2. place or connect the raw training dataset
3. update `params.yaml` with the correct dataset path and target column
4. run the DVC pipeline locally
5. validate generated metrics and artifacts
6. enable W&B logging for tracked experiment runs

## Current Verification Note

The workflow logic itself has already been smoke-tested locally with module commands. Full DVC execution is still pending environment setup and the real dataset connection.

## Presentation-Friendly Summary

The repo now contains the plumbing for repeatable model retraining. The remaining work is to connect it to the real source dataset and activate the external tracking tools.
