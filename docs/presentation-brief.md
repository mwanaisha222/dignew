# DIGAMS AMR Redesign Presentation Brief

## Simple Story

The current DIGAMS system works, but it is still shaped like a single application that does many jobs at once. The redesign turns it into a platform that is easier to govern, monitor, and improve safely over time.

The first production model was trained using a combined global dataset from WHO and ATLAS. That was the right starting point. The long-term platform will go further by learning from local diagnostics data collected through the connected system.

## What Is Changing

- data and training history will become traceable
- model changes will become reviewable
- production behavior will become measurable
- the application will become easier to scale and maintain
- the platform will gradually move from a global bootstrap model toward locally informed retraining

## What We Are Doing First

We are not starting with a full rebuild.

We are starting by cleaning the structure of the current production service so that:

- each responsibility is clearer
- future tools like DVC, Weights & Biases, Prometheus, and Grafana can be added safely
- the team can explain the system more confidently to partners and decision-makers
- the future addition of Spark-fed local data has a place in the architecture

## Phase 1 in Non-Technical Terms

Phase 1 is about creating order.

Today, one application file is doing many things at once. We are separating those responsibilities so the system is easier to understand, easier to audit, and easier to improve without breaking what already works.

## Why This Approach Is Better Than a Rewrite

- lower delivery risk
- easier to keep production running
- easier to show progress in stages
- easier for the team to learn and present the new architecture

## Talking Points for a Non-Technical Audience

- the system is already useful, so we are improving it in place
- the first model was trained on trusted global data to get the platform started
- the future system will add local learning carefully, not all at once
- the redesign is focused on safety, traceability, and scale
- every phase adds control without disrupting current operations
- the first work creates a strong foundation for the later MLOps capabilities

## Current Status

The implementation has started with:

- architecture review
- documentation setup
- first serving-layer refactor to separate application responsibilities
- first ML workflow foundation for governed retraining
