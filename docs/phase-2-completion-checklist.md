# Phase 2 Completion Checklist

Use this checklist to mark Phase 2 as complete before presenting to your mentor.

## A. Kaggle Dataset Connection

- confirm `params.kaggle.yaml` points to `/kaggle/input/amr-final-schema-v1-parquet/amr_final_schema_v1.parquet`
- confirm the target column is `target`

## B. Real Training Run

- install dependencies in Kaggle
- run the workflow:

```bash
python -m ml.training.run_pipeline --params-file params.kaggle.yaml --output-root ml
```

- confirm the run completes without fatal errors

## C. Required Outputs

These files must exist under `ml/artifacts/model/`:

- `run_summary.json`
- `metrics.json`
- `training_metadata.json`
- `evaluation_report.json`
- `tuned_lgbm.pkl`
- `threshold.pkl`
- `feature_columns.pkl`
- `cat_cols.pkl`
- `antibiotics.pkl`

Optional validation command:

```bash
python -m ml.evaluation.validate_phase2_outputs --artifacts-dir ml/artifacts/model
```

## D. What To Capture From Kaggle

- final `params.kaggle.yaml` used
- Kaggle dataset path used
- W&B run link if enabled
- `metrics.json`
- `evaluation_report.json`
- any notes about warnings or environment behavior

## E. Mentor Review

- share the run outputs
- review whether the workflow reflects the real global training process
- review whether the captured metrics are enough
- review whether Kaggle remains acceptable as the near-term training environment
- record mentor feedback in `docs/phase-2-mentor-review.md`

## F. Phase 2 Completion Criteria

Phase 2 can be marked complete when:

- the real Kaggle WHO + ATLAS run has completed
- outputs and metrics have been saved
- artifact validation passes
- mentor feedback has been captured
- `docs/current-progress.md` and `docs/implementation-log.md` are updated
