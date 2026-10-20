from dataclasses import dataclass

import pandas as pd

from engine.predictor import AMRPredictor
from engine.recommender import AntibioticRecommender
from engine.rules import ClinicalRules
from engine.valid_values import (
    VALID_AGE_GROUP,
    VALID_COUNTRY,
    VALID_DATASET,
    VALID_FAMILY,
    VALID_SOURCE,
)

from .artifacts import ArtifactBundle
from .config import Settings


@dataclass
class RecommendationService:
    predictor: AMRPredictor
    recommender: AntibioticRecommender
    rules: ClinicalRules
    model_version: str
    default_dataset: str

    @classmethod
    def from_artifacts(
        cls, artifacts: ArtifactBundle, settings: Settings
    ) -> "RecommendationService":
        categorical_levels = {
            "species": sorted(artifacts.valid_species),
            "family": list(VALID_FAMILY),
            "country": list(VALID_COUNTRY),
            "age_group": list(VALID_AGE_GROUP),
            "source": list(VALID_SOURCE),
            "antibiotic": list(artifacts.antibiotics),
            "dataset": list(VALID_DATASET),
        }

        predictor = AMRPredictor(
            model=artifacts.model,
            threshold=artifacts.threshold,
            feature_columns=artifacts.feature_columns,
            cat_cols=artifacts.cat_cols,
            model_version=settings.model_version,
            categorical_levels=categorical_levels,
        )
        recommender = AntibioticRecommender(
            predictor,
            artifacts.antibiotics,
            artifacts.species_antibiotic_map,
        )
        rules = ClinicalRules(reserve_drugs=list(settings.reserve_drugs))
        return cls(
            predictor=predictor,
            recommender=recommender,
            rules=rules,
            model_version=settings.model_version,
            default_dataset=settings.default_dataset,
        )

    def recommend(self, patient_payload: dict) -> dict:
        model_payload = {**patient_payload, "dataset": self.default_dataset}
        patient_df = pd.DataFrame([model_payload])

        ranked = self.recommender.recommend(
            patient_df,
            species=patient_payload["species"],
        )
        ranked = self.rules.apply(ranked)

        grouped = {
            "recommended": ranked[ranked["category"] == "Recommended"].to_dict(
                orient="records"
            ),
            "moderate": ranked[ranked["category"] == "Use with Caution"].to_dict(
                orient="records"
            ),
            "avoid": ranked[ranked["category"] == "Avoid"].to_dict(orient="records"),
        }

        return {
            "species": patient_payload["species"],
            "model_version": self.model_version,
            "antibiotics_evaluated": len(ranked),
            "recommendations": grouped,
        }
