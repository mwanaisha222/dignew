# DIGAMS Schema Compatibility Findings

## Purpose

This note summarizes what was discovered when comparing the data currently collected by the DIGAMS system with the input schema expected by the current AMR model.

## Summary Conclusion

The DIGAMS live system is **partially compatible** with the current model schema.

The main reason is that DIGAMS currently operates with a live laboratory workflow schema, while the deployed model expects an atlas-style prediction schema. These two schemas overlap in some areas, but they are not the same.

## What DIGAMS Currently Collects

From the live operational workflow, DIGAMS currently collects data around:

- specimen and sample details
- culture metadata
- species or isolate information
- antibiotic test details
- phenotype
- patient and facility context

Important live fields include:

- `specimen_type`
- `species` or `specie`
- `antibiotic` or `drug`
- `result_value`
- `unit`
- `interpretation`
- `phenotype`
- `age`
- `sex`
- `facility_id`
- `diagnosis`
- `current_antibiotics`
- `collected_at`

## What the Current Model Expects

The current model schema expects:

- `species`
- `family`
- `country`
- `age_group`
- `source`
- `antibiotic`
- `year`
- `phenotype`
- `in_out_patient`
- `dataset`

## Compatibility Assessment

### Fields That Match Directly or Nearly Directly

- `species`
  - available in DIGAMS, though sometimes stored as `specie`
- `antibiotic`
  - available, though stored as `drug` or `antibiotic_disc`
- `phenotype`
  - collected directly in the live AMR workflow

### Fields That Can Be Derived or Transformed

- `age_group`
  - can be derived from `age`
- `year`
  - can likely be derived from `collected_date` or `collected_at`
- `source`
  - may be approximated from `specimen_type`
- `in_out_patient`
  - may need to be approximated from encounter context

### Fields Currently Missing from Live Collection

- `family`
- `country`
- `dataset`

## Important Mismatches

- The live DIGAMS schema is operational and lab-centered.
- The current model schema is atlas-style and dataset-centered.
- The current prediction interface does not fully reflect the live data collection structure.
- Some fields expected by the model are not collected directly in the live workflow.

## What This Means

This means DIGAMS currently has two different data worlds:

1. a live operational AMR workflow schema
2. a separate model input schema designed around the historical WHO and ATLAS-style dataset

Because of that, local DIGAMS data cannot yet be used directly for retraining without a mapping and transformation step.

## Recommendation

Before moving into local-data learning or streaming integration, DIGAMS should define a schema harmonization step that:

- maps live DIGAMS fields to model features
- identifies fields that need derivation
- identifies fields that need to be newly captured
- defines a clean canonical schema for future retraining

## Supervisor Note

The key message is:

The system is already collecting useful AMR workflow data, but it is not yet collecting it in exactly the same format the current model expects. A schema harmonization step is therefore needed before DIGAMS can safely move toward local-data-based retraining.
