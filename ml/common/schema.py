FEATURE_COLUMNS = [
    "species",
    "family",
    "country",
    "age_group",
    "source",
    "antibiotic",
    "year",
    "phenotype",
    "in_out_patient",
    "dataset",
]

CATEGORICAL_COLUMNS = [
    "species",
    "family",
    "country",
    "age_group",
    "source",
    "antibiotic",
    "phenotype",
    "in_out_patient",
    "dataset",
]

DEFAULT_TARGET_COLUMN = "resistance_outcome"


def required_columns(target_column: str) -> list[str]:
    return FEATURE_COLUMNS + [target_column]
