# DIGAMS AMR Redesign Implementation Plan

## Purpose

This document is the working implementation plan for the DIGAMS AMR pipeline redesign. It is written to support both:

- delivery of the technical changes
- explanation of the work to non-technical stakeholders

The redesign is a controlled evolution of the current production system, not a rewrite.

## Business Goal

Move DIGAMS from a single hosted prediction API into a governed, observable, and scalable clinical AI platform.

Current reality:

- the current production model was bootstrapped from a combined global WHO and ATLAS dataset
- the model is currently consumed as an API inside the DIGAMS system
- the long-term plan is to incorporate local diagnostics-platform data into the learning lifecycle

## What Success Looks Like

By the end of the redesign, the platform should provide:

- clearer separation between API, inference, recommendation, and rules logic
- reproducible training with dataset versioning
- experiment tracking and model promotion history
- human review before production model changes
- monitoring for both API health and model behavior
- evidence-based retraining triggers
- a governed path from global reference training data to locally informed retraining
- compatibility with future Spark-based local data ingestion

## Delivery Principle

We will implement this in phases so the current system keeps working while the architecture matures.

## Phases

### Phase 1: Foundation

Goal:
Create a cleaner serving structure and make the current system easier to understand, operate, and extend.

Deliverables:

- architecture and implementation documentation
- clearer module separation in the serving application
- structured logging
- model version metadata in responses
- initial target repository structure for future services and ML workflows
- preparation for DVC and Weights & Biases integration
- documentation of the global bootstrap dataset and the future local-data roadmap

Definition of done:

- the API behavior remains stable
- the app entrypoint is thin and orchestration concerns are moved into modules
- stakeholders can follow the architecture story from the docs

### Phase 2: Governance

Goal:
Introduce traceability and safer model promotion.

Deliverables:

- dataset versioning with DVC
- experiment tracking with Weights & Biases
- model registry workflow
- approval checklist and review process
- policy for incorporating local platform data into retraining decisions

### Phase 3: Observability

Goal:
Track system health and model behavior in production.

Deliverables:

- Prometheus metrics
- Grafana dashboards
- drift and performance thresholds
- alerting rules
- monitoring views that compare local platform behavior against the global-trained baseline

### Phase 4: Serving Maturity

Goal:
Separate the gateway and inference responsibilities for scale and operational control.

Deliverables:

- API gateway and inference service separation
- evaluation of BentoML or KServe
- deployment approach for isolated model serving
- Spark-aligned ingestion design for local diagnostics data

## Current Implementation Sequence

### Step 1: Document the baseline

Status: complete

What we did:

- reviewed the redesign proposal
- reviewed current architecture documentation
- mapped the main runtime responsibilities in the current FastAPI app
- clarified that the first production model was trained from a combined WHO and ATLAS dataset
- clarified that future local patient data is expected to enter through the connected diagnostics platform

### Step 2: Establish the first architecture seam

Status: complete

What we are doing:

- keeping the existing API behavior
- moving logic out of the top-level `app.py`
- creating modules for configuration, artifact loading, schemas, and orchestration

Why it matters:

- makes the current system easier to explain
- reduces future migration risk
- creates clean extension points for logging, registry integration, and monitoring

### Step 3: Verify the foundation refactor

Status: complete

What we verified:

- the FastAPI application imports successfully through the new thin `app.py` entrypoint
- the refactored service exposes the same API routes
- the recommendation flow now includes model version metadata

Known note:

- model artifact loading raises a scikit-learn version warning, which means the serialized artifacts were created with an older library version than the one currently installed

### Step 4: Prepare for MLOps tooling

Status: complete

What comes next:

- introduce a training workflow area
- add DVC configuration
- add experiment logging hooks

Current progress:

- created the `ml/` foundation structure
- added scripted stages for ingest, preparation, splitting, training, and evaluation
- added initial DVC pipeline and parameter files
- added optional W&B tracking hooks for training runs
- prepared the workflow to support both global baseline data and future local platform data inputs

Still needed to execute fully:

- install DVC and W&B in the working environment if not already available
- define the first Kaggle-aligned tracked training run using the global WHO+ATLAS dataset
- define how Spark-fed local data will later be staged for retraining

### Step 5: Standardize the current global training workflow

Status: execution complete, mentor review pending

What we are doing:

- aligning the repo workflow with the current Kaggle-based WHO + ATLAS training path
- adding a Kaggle-friendly runner outside DVC for notebook execution
- documenting the exact Phase 2 training process and review checkpoints

What still remains:

- review the resulting metrics and artifacts with the mentor
- incorporate mentor feedback into the Phase 2 documentation

## Stakeholder Message

The first implementation work is intentionally focused on structure and traceability, not flashy platform changes. This keeps delivery risk low while laying the foundation for governance, monitoring, and scaling.
It also keeps the current global model useful today while preparing the system for a later transition toward local data feedback.

## Risks We Are Managing

- accidental production behavior changes during refactoring
- unclear ownership between model, recommendation, and rules logic
- premature tooling adoption before the application structure is ready
- confusing the current global bootstrap model with the long-term locally informed platform model

## Change Log

### 2026-06-08

- aligned the proposal with the current repository state
- confirmed `app.py` as the first refactor boundary
- started Phase 1 foundation implementation
- added implementation and presentation documentation to the repository
- refactored the FastAPI entrypoint into configuration, artifact, schema, and service modules
- added model version metadata to recommendation responses
- documented the current model artifact version-compatibility warning
- added the first `ml/` workflow foundation with DVC and optional W&B scaffolding
- documented the current global WHO+ATLAS training baseline and the future Spark/local-data direction
- added a Kaggle-aligned Phase 2 training workflow path for the current global model
