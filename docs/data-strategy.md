# DIGAMS Data Strategy

## Current State

- the first production model was trained on a combined global dataset built from WHO and ATLAS
- the trained model is currently served as an API inside the DIGAMS system
- local diagnostics-platform data is not yet the main retraining source

## Why That Was Reasonable

Using a global dataset was a practical way to bootstrap the platform:

- it provided enough scale to train the first model
- it allowed the team to ship an API-backed product sooner
- it reduced dependence on local data maturity in the early phase

## Future State

The long-term DIGAMS platform is broader than the current API.

Target direction:

- a connected diagnostics platform collects local patient and microbiology data
- local data is streamed or staged through Spark-based pipelines
- governed retraining combines operational evidence, monitoring signals, and human review
- local data influences the model only through an auditable promotion workflow

## Architecture Meaning

This means DIGAMS should be explained as a two-stage model strategy:

### Stage 1: Global Bootstrap Model

- train on combined WHO and ATLAS data
- serve the model through the current API
- use it to power the initial decision-support workflow

### Stage 2: Locally Informed Clinical ML Platform

- ingest local diagnostics data through platform pipelines
- compare local data behavior against the global baseline
- retrain only when data quality, volume, and governance criteria are met
- promote updated models through review and registry controls

## Implication for the Current Repo

This repository should support both:

- reproducible training from the current global baseline dataset
- a future extension path for local-data retraining workflows

## Recommended Near-Term Execution

1. standardize the current WHO+ATLAS training workflow in this repo
2. run that workflow from Kaggle if that is still the practical compute environment
3. track dataset, metrics, and artifacts through DVC and W&B
4. later add Spark-fed local data staging into the training lifecycle

## Non-Technical Summary

The current model is a global starter model. The end goal is a safer, smarter platform that can eventually learn from local clinical reality without losing governance or traceability.
