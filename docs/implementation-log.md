# DIGAMS AMR Implementation Log

## 2026-06-08

### Objective

Start the redesign in a controlled way while keeping the current API behavior intact.

### Actions Completed

- reviewed the redesign proposal document
- reviewed the current architecture documentation in the repository
- mapped the responsibilities currently concentrated in `app.py`
- created documentation for the implementation plan
- created a presentation brief for non-technical stakeholders
- introduced a new `apps/api_gateway/app` package structure
- moved configuration into a dedicated module
- moved model artifact loading into a dedicated module
- moved request schema creation into a dedicated module
- moved recommendation orchestration into a dedicated service module
- changed top-level `app.py` into a thin application entrypoint
- added structured logging for startup, validation failures, and completed recommendation requests
- added `model_version` to the recommendation response payload
- created the `ml/` foundation for training workflow
- added scripts for dataset ingest, preparation, splitting, training, and evaluation
- added initial DVC pipeline definitions and parameter configuration
- added optional W&B tracking hooks for the training workflow
- added documentation for the ML foundation and DVC/W&B setup
- documented the distinction between the current global WHO+ATLAS model and the future local-data/Spark platform direction
- added a Kaggle-friendly workflow runner and Phase 2 global training documentation
- updated the Phase 2 ingestion workflow to support Kaggle Parquet datasets and set the working target column to `target`
- added a Phase 2 completion checklist, mentor review template, run log template, and artifact validation script

### Verification Completed

- confirmed the FastAPI app imports through the new entrypoint
- confirmed the service still initializes from the current local model artifacts
- confirmed the application title and route registration still load
- ran an end-to-end smoke test of the new ML workflow on a synthetic dataset
- verified ingest, preparation, split, training, artifact generation, and evaluation all complete successfully when run as Python modules
- verified the new Kaggle-friendly `ml.training.run_pipeline` runner completes the full workflow on a synthetic dataset
- completed the first real Kaggle Phase 2 run on the WHO + ATLAS dataset path and validated the outputs

### Issues Observed

- a scikit-learn version warning appears while loading serialized artifacts, which suggests environment and training-time library versions are not fully aligned
- the new ML workflow cannot be executed end to end yet because the real Kaggle run itself is still pending
- LightGBM and joblib emit expected environment warnings during tiny synthetic runs, but the pipeline still completes successfully
- the long-term local-data flow is architecturally clear, but the concrete Spark integration design has not been implemented yet
- mentor review is still pending before Phase 2 can be formally signed off

### Why This Matters

This first change does not yet add DVC, registry, or monitoring. It creates the structure needed to add those capabilities safely and explainably in the next steps.
