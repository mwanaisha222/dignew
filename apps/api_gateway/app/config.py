import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the API gateway."""

    app_title: str = "AMR Clinical Decision Support API"
    application_version: str = os.getenv("DIGAMS_APPLICATION_VERSION", "0.1.0-local")
    model_source: str = os.getenv("MODEL_SOURCE", "wandb").strip().lower()
    model_version: str = os.getenv("DIGAMS_MODEL_VERSION", "local-model-files")
    default_dataset: str = os.getenv("DIGAMS_DEFAULT_DATASET", "atlas")
    local_artifacts_dir: str | None = os.getenv("DIGAMS_LOCAL_ARTIFACTS_DIR")
    reserve_drugs: tuple[str, ...] = ("Meropenem",)
    wandb_api_key: str | None = os.getenv("WANDB_API_KEY")
    wandb_entity: str | None = os.getenv("WANDB_ENTITY")
    wandb_project: str | None = os.getenv("WANDB_PROJECT")
    wandb_model_artifact: str | None = os.getenv("WANDB_MODEL_ARTIFACT")
    wandb_model_alias: str = os.getenv("WANDB_MODEL_ALIAS", "latest")

    @property
    def wandb_artifact_ref(self) -> str:
        if not self.wandb_entity or not self.wandb_project or not self.wandb_model_artifact:
            raise ValueError(
                "WANDB_ENTITY, WANDB_PROJECT, and WANDB_MODEL_ARTIFACT must be set when MODEL_SOURCE=wandb"
            )
        return (
            f"{self.wandb_entity}/{self.wandb_project}/"
            f"{self.wandb_model_artifact}:{self.wandb_model_alias}"
        )


settings = Settings()
