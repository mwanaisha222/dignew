# Digams AMR Pipeline Architecture Redesign

## 1. Why We Need the Redesign

The current AMR pipeline is working in production, but it is still organized as a single inference application:

- `app.py` loads model artifacts directly from local files.
- request validation, prediction, ranking, and rule application happen in one runtime.
- there is no visible experiment tracking pipeline in the repo.
- there is no dataset versioning workflow.
- there is no formal model registry, approval workflow, or monitoring stack.
- the first production model was trained from a global combined dataset rather than a continuously refreshed local clinical stream.

This is good for an early hosted API, but it becomes risky as Digams grows because:

- model changes are harder to audit.
- dataset lineage is not explicit.
- retraining can become manual and inconsistent.
- monitoring is limited to API health instead of model quality.
- the serving layer is tightly coupled to model files on disk.

## 2. Target Outcome

The redesigned architecture should support:

- versioned datasets with DVC
- experiment tracking with Weights & Biases
- model registry and promotion workflow
- human-in-the-loop evaluation before promotion
- production monitoring with Prometheus and Grafana
- retraining triggers based on performance degradation, not only new data arrival
- separation of training, registry, serving, and monitoring concerns
- a transition from globally trained bootstrap models toward locally informed retraining as DIGAMS collects real platform data
- future ingestion of local patient and diagnostics data through a Spark-based streaming layer

## 3. Recommended Architecture

```mermaid
flowchart LR
    A[Global WHO and ATLAS Datasets] --> B[Bootstrap Training Data]
    X[Connected Diagnostics Platform Local Data] --> Y[Spark Streaming and Raw Data Store]
    B --> C[DVC Dataset Versioning]
    Y --> C
    C --> D[Training and Evaluation Pipeline]
    D --> E[Weights and Biases Experiment Tracking]
    D --> F[Validation Metrics and Bias Checks]
    F --> G[Human in the Loop Review]
    G --> H[Model Registry]
    H --> I[Approved Production Model]

    I --> J[Model Serving Layer]
    J --> K[Recommendation Policy Service]
    K --> L[Digams Consumer System]

    L --> M[Prediction Logs and Outcomes]
    M --> N[Monitoring and Drift Detection]
    N --> O[Prometheus Metrics]
    O --> P[Grafana Dashboards]
    N --> Q[Performance Based Retraining Trigger]
    Q --> D
```

## 4. Core Design Decisions

### A. Dataset Versioning with DVC

Use DVC to version:

- raw datasets
- cleaned datasets
- feature-engineered datasets
- train/validation/test splits
- evaluation artifacts

Why:

- every model can be traced back to the exact dataset version used
- training becomes reproducible
- rollbacks become easier

Expected flow:

1. new source data lands in a raw storage location such as S3.
2. DVC tracks the dataset pointer and version metadata.
3. pipeline stages produce cleaned and feature-ready outputs.
4. the final training run references a DVC version tag or commit.

Current DIGAMS interpretation:

- the first model generation used a combined global dataset from WHO and ATLAS
- future retraining should track not only refreshed global reference data, but also local diagnostics data collected through the DIGAMS-connected platform

### B. Experiment Tracking with Weights & Biases

Track every training run in W&B:

- model type and hyperparameters
- dataset version from DVC
- feature set version
- metrics such as AUROC, F1, calibration, precision/recall
- class imbalance and bias metrics
- model artifacts

Why:

- gives visibility into what changed between runs
- allows comparison across experiments
- creates an audit trail for regulated or clinically sensitive workflows

### C. Human-in-the-Loop Evaluation

Before promoting a model:

- compare candidate vs current production model
- review false positives, false negatives, and clinically sensitive cases
- review subgroup behavior by country, specimen source, organism family, and age group
- require a manual approval checkpoint for production promotion

This is important because Digams is clinical decision support, not a low-risk recommendation engine.
It is especially important as the platform shifts from a global bootstrap model toward models influenced by real local usage and outcomes.

### D. Model Registry

Use a model registry to manage states such as:

- `candidate`
- `staging`
- `approved`
- `production`
- `archived`

Best fit here:

- use W&B Model Registry if you want fewer moving parts
- or use MLflow Model Registry if you want a more platform-neutral registry

Recommendation:

- use W&B Registry first, because experiment tracking is already expected there and it reduces operational complexity

### E. Monitoring with Prometheus and Grafana

Monitoring should cover both system metrics and ML metrics.

System metrics:

- request rate
- latency
- error rate
- CPU and memory
- model loading failures

ML metrics:

- distribution drift on input features
- prediction distribution drift
- recommendation category distribution
- top antibiotic recommendation frequency
- delayed performance metrics when outcome labels become available
- divergence between global training distributions and local platform data distributions

Grafana dashboards should show:

- API health
- model version currently serving
- drift trends
- weekly clinical outcome trend
- alert status

### F. Performance-Based Retraining

Do not retrain only because new data arrived.

Retrain when monitored thresholds are crossed, for example:

- AUROC drops below target
- calibration error worsens past threshold
- resistance prediction error rises for key species
- drift is sustained for a defined period
- clinician override rate increases materially

This makes retraining evidence-based instead of schedule-based.
It also supports the expected DIGAMS evolution from a global training baseline to a more locally responsive model lifecycle.

### G. Serving Layer Beyond a Single FastAPI App

FastAPI is fine for the current phase, but it should stop being the whole architecture.

Recommended direction:

- keep FastAPI as an API gateway or orchestration layer in the short term
- move model packaging and inference into a dedicated model serving component

Good options as the system grows:

- BentoML for packaging and serving models cleanly
- KServe if you expect Kubernetes-native multi-model serving
- Seldon Core if you want advanced MLOps patterns in Kubernetes

Practical recommendation:

- short term: keep FastAPI, but split the code into separate service layers
- medium term: use BentoML or KServe for model serving and keep FastAPI only for request orchestration and business rules

## 5. Proposed Logical Architecture

### 1. Data Layer

- Source global reference datasets such as WHO and ATLAS
- Local patient and diagnostics platform data
- Spark-based ingestion and streaming for operational local data
- S3 data lake or raw storage
- DVC-tracked dataset versions

### 2. Training Layer

- preprocessing pipeline
- feature engineering
- training jobs
- evaluation jobs
- bias and slice analysis

### 3. Governance Layer

- W&B experiment tracking
- model registry
- approval workflow
- audit history

### 4. Serving Layer

- API gateway
- model inference service
- recommendation engine
- clinical rules engine

### 5. Observability Layer

- structured logs
- Prometheus metrics
- Grafana dashboards
- drift and outcome monitoring

## 6. Recommended Repository Restructure

Suggested target layout:

```text
pipeline/
  apps/
    api-gateway/
      app/
        routes/
        schemas/
        services/
        config/
    inference-service/
      app/
        model_loader/
        predictors/
        recommenders/
        rules/
  ml/
    datasets/
      dvc.yaml
      params.yaml
    preprocessing/
    training/
    evaluation/
    monitoring/
  registry/
    model_cards/
    approval_checklists/
  infra/
    docker/
    prometheus/
    grafana/
    terraform/
  docs/
    architecture-redesign.md
```

## 7. Mapping from the Current Codebase

Current components:

- `app.py` currently acts as API layer, validation layer, model loader, and orchestration layer.
- `engine/predictor.py` should move into the inference service.
- `engine/recommender.py` should become a recommendation policy component.
- `engine/rules.py` should become a clinical rules module with versioned business rules.
- `models/*.pkl` should no longer be the direct production source of truth; the registry should be.

## 8. Recommended Runtime Flow

### Training Flow

1. ingest global baseline data and local platform data into managed storage
2. version the active training dataset with DVC
3. run preprocessing and feature generation
4. train model
5. log metrics and artifacts to W&B
6. run bias checks and slice evaluation, including local-vs-global slice behavior
7. submit candidate model for review
8. approve and push to model registry
9. deploy approved version to inference service

### Inference Flow

1. Digams sends a recommendation request
2. API gateway validates payload and authenticates caller
3. inference service loads the current approved model from registry-backed artifact storage
4. recommendation service ranks antibiotics
5. clinical rules service adjusts ranking
6. response is returned with model version metadata
7. request, prediction, and recommendation events are logged for monitoring

## 8A. Current-State Clarification

Today:

- the deployed model is trained on a combined global dataset built from WHO and ATLAS
- the model is currently exposed as an API inside the broader DIGAMS system
- local patient data collection exists as a strategic direction, not yet as the main training loop

Target direction:

- keep the current API-serving pattern in the short term
- progressively collect local diagnostics and patient data through the connected platform
- stream or batch that local data through Spark-backed pipelines
- use governed retraining to decide when and how local data should influence the production model

## 9. What Should Change First

Phase 1 should avoid a disruptive rewrite.

### Phase 1: Foundation

- introduce `docs/` and architecture documentation
- split current code into clearer modules
- add structured logging and model version in responses
- add DVC for dataset tracking
- add W&B experiment logging to training jobs
- document the current global-dataset bootstrap model and the future local-data roadmap

### Phase 2: Governance

- add model registry workflow
- define approval checklist and HITL review process
- stop deploying models directly from local `.pkl` files
- define how local data qualifies for retraining and promotion decisions

### Phase 3: Observability

- expose Prometheus metrics from the serving stack
- add Grafana dashboards
- define drift and performance alert thresholds
- add monitoring for divergence between global baseline behavior and local platform behavior

### Phase 4: Serving Maturity

- separate API gateway from inference service
- evaluate BentoML or KServe
- move toward autoscaling and isolated model deployments
- prepare for Spark-connected local data ingestion into the ML lifecycle

## 10. Presentation Summary

If you need to present this simply, the message is:

- the current system works, but it is an inference-first architecture
- the first production model is based on a combined global WHO and ATLAS dataset
- the next version will be an MLOps-governed architecture
- DVC will version data
- W&B will track experiments and manage the model registry
- Grafana and Prometheus will monitor production behavior
- human review will be added before model promotion
- retraining will be triggered by performance degradation, not only data arrival
- local diagnostics data will later become part of a governed retraining loop through Spark-backed ingestion
- FastAPI can remain temporarily, but the long-term serving architecture should separate gateway and model serving concerns

## 11. Recommended Talking Point

This is not a rewrite of Digams. It is a controlled evolution from a single hosted model API into a reproducible, governed, and observable clinical ML platform.
