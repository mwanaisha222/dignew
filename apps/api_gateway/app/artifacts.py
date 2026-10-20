from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path

import joblib

from .config import settings

logger = logging.getLogger("digams.api")


class ArtifactLoadError(RuntimeError):
    """Raised when serving artifacts cannot be resolved or loaded."""


@dataclass(frozen=True)
class ArtifactBundle:
    model: object
    threshold: float
    feature_columns: list[str]
    antibiotics: list[str]
    cat_cols: list[str]
    species_antibiotic_map: dict[str, list[str]]
    valid_species: set[str]


EXPECTED_FILES = {
    "model": "tuned_lgbm.pkl",
    "threshold": "threshold.pkl",
    "feature_columns": "feature_columns.pkl",
    "antibiotics": "antibiotics.pkl",
    "cat_cols": "cat_cols.pkl",
    "species_map": "species_antibiotic_map_readable.json",
}


def _resolve_expected_files(base_dir: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    missing: list[str] = []

    for logical_name, filename in EXPECTED_FILES.items():
        matches = sorted({path.resolve() for path in base_dir.rglob(filename) if path.is_file()})
        if not matches:
            missing.append(filename)
            continue
        if len(matches) > 1:
            joined = ", ".join(str(match) for match in matches)
            raise ArtifactLoadError(
                f"Multiple candidates found for '{filename}' under '{base_dir}': {joined}"
            )
        resolved[logical_name] = matches[0]

    if missing:
        raise ArtifactLoadError(
            "Missing required artifact files under "
            f"'{base_dir}': {', '.join(sorted(missing))}"
        )

    return resolved


def _load_bundle_from_dir(base_dir: Path) -> ArtifactBundle:
    files = _resolve_expected_files(base_dir)

    model = joblib.load(files["model"])
    threshold = joblib.load(files["threshold"])
    feature_columns = joblib.load(files["feature_columns"])
    antibiotics = joblib.load(files["antibiotics"])
    cat_cols = joblib.load(files["cat_cols"])

    with files["species_map"].open(encoding="utf-8") as handle:
        species_antibiotic_map = json.load(handle)

    valid_species = _extract_valid_species(model, species_antibiotic_map)

    return ArtifactBundle(
        model=model,
        threshold=threshold,
        feature_columns=feature_columns,
        antibiotics=antibiotics,
        cat_cols=cat_cols,
        species_antibiotic_map=species_antibiotic_map,
        valid_species=valid_species,
    )


def _extract_valid_species(model: object, species_antibiotic_map: dict[str, list[str]]) -> set[str]:
    """Resolve valid species categories from model metadata, with safe fallback."""
    booster = getattr(model, "booster_", None)
    pandas_categorical = getattr(booster, "pandas_categorical", None)

    if isinstance(pandas_categorical, list):
        for categories in pandas_categorical:
            if isinstance(categories, list) and categories and all(
                isinstance(value, str) for value in categories
            ):
                return set(sorted(categories))

    if isinstance(species_antibiotic_map, dict) and species_antibiotic_map:
        return set(sorted(str(key) for key in species_antibiotic_map.keys()))

    raise ArtifactLoadError(
        "Unable to determine valid species from model metadata or species map."
    )


def _load_local_artifacts() -> ArtifactBundle:
    base_dir = (
        Path(settings.local_artifacts_dir).resolve()
        if settings.local_artifacts_dir
        else Path.cwd()
    )
    logger.info("loading_artifacts source=local base_dir=%s", base_dir)
    return _load_bundle_from_dir(base_dir)


def _load_wandb_artifacts() -> ArtifactBundle:
    try:
        import wandb
    except ImportError as exc:
        raise ArtifactLoadError(
            "wandb package is required when MODEL_SOURCE=wandb. Install it in serving dependencies."
        ) from exc

    if settings.wandb_api_key:
        os.environ["WANDB_API_KEY"] = settings.wandb_api_key

    artifact_ref = settings.wandb_artifact_ref
    alias = settings.wandb_model_alias

    try:
        api = wandb.Api()
        artifact = api.artifact(artifact_ref)
        download_dir = Path(artifact.download()).resolve()
    except Exception as exc:
        raise ArtifactLoadError(
            f"Failed to download W&B artifact '{artifact_ref}': {exc}"
        ) from exc

    artifact_name = getattr(artifact, "name", settings.wandb_model_artifact)
    artifact_version = getattr(artifact, "version", "unknown")

    logger.info(
        "loading_artifacts source=wandb artifact_name=%s alias=%s resolved_version=%s download_dir=%s",
        artifact_name,
        alias,
        artifact_version,
        download_dir,
    )

    return _load_bundle_from_dir(download_dir)


def load_artifacts() -> ArtifactBundle:
    """Load production artifacts from local files or W&B Model Registry."""
    source = settings.model_source

    if source == "local":
        return _load_local_artifacts()
    if source == "wandb":
        return _load_wandb_artifacts()

    raise ArtifactLoadError(
        f"Unsupported MODEL_SOURCE '{source}'. Expected 'local' or 'wandb'."
    )
