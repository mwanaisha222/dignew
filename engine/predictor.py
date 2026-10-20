from __future__ import annotations

import logging
from typing import Mapping

import numpy as np
import pandas as pd


logger = logging.getLogger("digams.api")

class AMRPredictor:

    def __init__(
        self,
        model,
        threshold,
        feature_columns,
        cat_cols,
        model_version: str,
        categorical_levels: Mapping[str, list[str]] | None = None,
    ):
        self.model = model
        self.threshold = threshold
        self.feature_columns = feature_columns
        self.cat_cols = cat_cols
        self.model_version = model_version
        self.categorical_levels = dict(categorical_levels or {})

    def _model_expected_feature_count(self) -> int | None:
        n_features = getattr(self.model, "n_features_in_", None)
        if isinstance(n_features, (int, np.integer)):
            return int(n_features)
        booster = getattr(self.model, "booster_", None)
        if booster is not None and hasattr(booster, "num_feature"):
            return int(booster.num_feature())
        return None

    def _compatibility_feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []

        for column in self.feature_columns:
            if column in self.cat_cols:
                categories = self.categorical_levels.get(column)
                if not categories:
                    raise ValueError(f"Missing compatibility categories for column '{column}'")

                values = frame[column].astype(str)
                encoded = pd.DataFrame(
                    {
                        f"{column}__{category}": (values == category).astype("float32")
                        for category in categories
                    },
                    index=frame.index,
                )
                parts.append(encoded)
            else:
                parts.append(pd.DataFrame({column: pd.to_numeric(frame[column], errors="coerce")}, index=frame.index))

        encoded_frame = pd.concat(parts, axis=1)

        model_feature_names = list(getattr(self.model, "feature_name_", []) or [])
        if model_feature_names and len(model_feature_names) == len(encoded_frame.columns):
            encoded_frame.columns = model_feature_names
        else:
            encoded_frame.columns = [f"Column_{i}" for i in range(len(encoded_frame.columns))]

        return encoded_frame

    def _log_feature_diagnostics(self, expected_count: int | None, received_columns: list[str]) -> None:
        expected_names = list(getattr(self.model, "feature_name_", []) or [])
        missing_feature_names: list[str] = []
        extra_feature_names: list[str] = []

        if expected_names:
            missing_feature_names = sorted(set(expected_names) - set(received_columns))
            extra_feature_names = sorted(set(received_columns) - set(expected_names))

        logger.info(
            "predictor_feature_compatibility",
            extra={
                "event_data": {
                    "request_id": "system",
                    "method": "SYSTEM",
                    "route": "predictor",
                    "status_code": 200,
                    "latency_ms": 0.0,
                    "model_version": self.model_version,
                    "prediction_status": "diagnostic",
                    "governance_applied": False,
                    "error_category": "none",
                    "expected_feature_count": expected_count,
                    "received_feature_count": len(received_columns),
                    "missing_feature_names": missing_feature_names,
                    "extra_feature_names": extra_feature_names,
                }
            },
        )

    def preprocess(self, df):
        feature_frame = df[self.feature_columns].copy()
        for col in self.cat_cols:
            feature_frame[col] = feature_frame[col].astype("category")

        expected_count = self._model_expected_feature_count()
        if expected_count is not None and expected_count != len(feature_frame.columns):
            feature_frame = self._compatibility_feature_frame(feature_frame)

        self._log_feature_diagnostics(expected_count, list(feature_frame.columns))
        return feature_frame

    def predict_resistance(self, df):
        df = self.preprocess(df)
        return self.model.predict_proba(df)[:, 1]

    def predict(self, df):
        probs = self.predict_resistance(df)
        return (probs >= self.threshold).astype(int)