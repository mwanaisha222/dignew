# DIGAMS Current Progress

## Completed

### Phase 1: Foundation and Documentation

- architecture reviewed and documented
- data strategy documented
- presentation brief created
- monolithic API refactored into cleaner modules
- structured logging added
- `model_version` added to API responses
- ML workflow scaffold created
- DVC and W&B scaffolding added
- synthetic smoke test completed successfully

## In Progress

### Phase 2: Standardized Global Training Workflow

- Phase 2 workflow defined
- Kaggle-aligned params file added
- Kaggle-friendly training runner added
- mentor-review documentation added
- Kaggle-friendly runner smoke-tested successfully on synthetic data
- first real Kaggle WHO + ATLAS training cycle completed successfully
- artifact validation passed
- real run metrics captured:
  - F1: `0.6598459668320191`
  - ROC AUC: `0.8924748973358174`
  - Threshold: `0.6`

Still pending:

- collect mentor feedback on the first run

## Not Started

### Phase 3: Governance and Model Control

- model registry workflow
- approval checklist
- promotion criteria

### Phase 4: Observability and Monitoring

- Prometheus
- Grafana
- drift and performance alerts

### Phase 5: Local Data Integration and Spark Path

- local data flow design implementation
- Spark staging implementation
- local-data retraining eligibility rules

### Phase 6: Serving Maturity and Scale

- gateway/inference split maturity
- BentoML or KServe evaluation
- scale-focused deployment approach
