# DIGAMS ML Foundation Notes

## What Was Added

The repository now includes the first structured training-side workflow for the redesign.

This work adds:

- an `ml/` directory with clear sub-areas for datasets, preprocessing, training, evaluation, and monitoring
- DVC pipeline definitions in `dvc.yaml`
- pipeline parameters in `params.yaml`
- optional W&B tracking hooks in the training workflow
- documentation to explain the workflow to both technical and non-technical audiences

## Why This Matters

Before this step, the repository could serve predictions but could not clearly show how a production model should be retrained, evaluated, or traced back to its dataset.

This change closes that gap by giving the redesign a visible training foundation.

In DIGAMS terms, this foundation needs to support two data realities:

- the current bootstrap model trained on a combined global WHO and ATLAS dataset
- the future state where local diagnostics and patient data can be incorporated in a governed way

## What DVC Is Doing Here

DVC is now wired as the workflow backbone for:

- ingesting the source dataset
- preparing the training dataset
- splitting the data
- training the model
- evaluating the trained model

At this stage, the DVC files are in place, but the pipeline still needs:

- the exact real source dataset filename and path in Kaggle
- DVC installed in the environment
- the confirmed training target column name

Near-term expected source:

- the combined WHO and ATLAS training dataset used for the first model generation, currently expected from Kaggle in Parquet format

Later expected additional source:

- local platform data delivered through the connected diagnostics workflow, likely staged via Spark pipelines before model retraining

## What W&B Is Doing Here

W&B is introduced as optional run tracking in the training script.

At this stage:

- local metrics and run summaries are always saved
- W&B logging activates only if `wandb` is installed and `training.enable_wandb` is set to `true`

This lets us add tracking without blocking local development.

## Business Translation

For a non-technical audience, the message is simple:

- we have started building the part of the system that governs how models are retrained
- this makes future model updates more traceable and less manual
- we are turning the ML pipeline into a repeatable process instead of a one-off activity

## Current Limitations

- the source training data has not yet been connected
- the target label name still needs confirmation
- DVC and W&B packages are scaffolded but not executed in this environment

## Verification Status

The workflow has been smoke-tested locally with a synthetic CSV dataset by running the Python modules directly:

- ingest completed
- preparation completed
- splitting completed
- training completed
- evaluation completed

This confirms the workflow wiring is functional before the real dataset is connected.

## Next Recommended Step

Connect one real training dataset and run the pipeline end to end, first with local tracking and then with W&B enabled.

For DIGAMS, the best next real dataset is the current combined WHO+ATLAS training asset, even if the compute continues to run on Kaggle.
