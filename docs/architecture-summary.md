# Digams Architecture Summary

## Current State

- single FastAPI application
- model artifacts loaded from local `models/*.pkl`
- recommendation logic and clinical rules live in the same runtime
- no visible dataset versioning, experiment tracking, registry, or monitoring workflow

## Proposed State

- DVC for dataset versioning
- Weights & Biases for experiment tracking
- model registry with approval gates
- human-in-the-loop model review
- Prometheus and Grafana for monitoring
- performance-based retraining triggers
- separation between API gateway, inference service, and recommendation policy

## One-Line Architecture

Data versioning + experiment tracking + governed model promotion + monitored production inference.

## Short Presentation Script

The current Digams AMR API is already functional in production, but it is still organized like a single inference application. The redesign moves it into a proper MLOps architecture. We will version datasets with DVC, track all experiments and artifacts in Weights & Biases, add a model registry with human approval before promotion, and monitor both API health and model behavior using Prometheus and Grafana. As the platform grows, FastAPI can remain as the API entry point, but model serving should be separated into a dedicated inference layer so deployment, scaling, and retraining are more controlled and auditable.
