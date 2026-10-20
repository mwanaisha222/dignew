from typing import Optional

from pydantic import BaseModel, field_validator

from engine.valid_values import (
    MAX_YEAR,
    MIN_YEAR,
    VALID_AGE_GROUP,
    VALID_COUNTRY,
    VALID_FAMILY,
    VALID_PHENOTYPE,
    VALID_SOURCE,
)


def build_patient_input_model(valid_species: set[str]) -> type[BaseModel]:
    """Create the request model with runtime-aware species validation."""

    class PatientInput(BaseModel):
        species: str
        family: str
        country: str
        age_group: str
        source: str
        year: int
        phenotype: Optional[str] = "unknown"
        in_out_patient: str = "unknown"

        @field_validator("species")
        @classmethod
        def validate_species(cls, value: str) -> str:
            if value not in valid_species:
                raise ValueError(
                    f"Unknown species '{value}'. Must be a recognised bacterial species."
                )
            return value

        @field_validator("family")
        @classmethod
        def validate_family(cls, value: str) -> str:
            if value not in VALID_FAMILY:
                raise ValueError(
                    f"Unknown family '{value}'. Must be one of: {VALID_FAMILY}"
                )
            return value

        @field_validator("country")
        @classmethod
        def validate_country(cls, value: str) -> str:
            if value not in VALID_COUNTRY:
                raise ValueError(
                    f"Unknown country '{value}'. Must be a supported country."
                )
            return value

        @field_validator("age_group")
        @classmethod
        def validate_age_group(cls, value: str) -> str:
            if value not in VALID_AGE_GROUP:
                raise ValueError(
                    f"Unknown age_group '{value}'. Must be one of: {VALID_AGE_GROUP}"
                )
            return value

        @field_validator("source")
        @classmethod
        def validate_source(cls, value: str) -> str:
            if value not in VALID_SOURCE:
                raise ValueError(
                    f"Unknown source '{value}'. Must be a recognised specimen source."
                )
            return value

        @field_validator("year")
        @classmethod
        def validate_year(cls, value: int) -> int:
            if not (MIN_YEAR <= value <= MAX_YEAR):
                raise ValueError(
                    f"Year must be between {MIN_YEAR} and {MAX_YEAR}, got {value}."
                )
            return value

        @field_validator("phenotype")
        @classmethod
        def validate_phenotype(cls, value: Optional[str]) -> str:
            if value is None or value == "":
                return "unknown"
            if value not in VALID_PHENOTYPE:
                raise ValueError(
                    f"Unknown phenotype '{value}'. Must be one of: {VALID_PHENOTYPE}"
                )
            return value

        @field_validator("in_out_patient")
        @classmethod
        def validate_in_out_patient(cls, value: str) -> str:
            return "unknown"

    return PatientInput
