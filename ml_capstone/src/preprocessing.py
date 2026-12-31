"""Leakage-safe feature engineering and preprocessing pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data_loader import FEATURE_COLUMNS


class ConcreteFeatureEngineer(BaseEstimator, TransformerMixin):
    """Append mix ratios and transformed curing age to the eight raw inputs."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> ConcreteFeatureEngineer:
        """Validate expected input columns and return this transformer."""
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        missing = set(FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Missing raw concrete features: {sorted(missing)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return engineered numeric features while retaining row indices."""
        frame = pd.DataFrame(X, columns=self.feature_names_in_, index=getattr(X, "index", None)).copy()
        frame["water_cement_ratio"] = frame["water"] / frame["cement"].replace(0, np.nan)
        frame["supplementary_cementitious"] = frame["blast_furnace_slag"] + frame["fly_ash"]
        frame["age_log"] = np.log1p(frame["age"].clip(lower=0))
        return frame.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return names for the eight inputs and three engineered columns."""
        names = list(input_features) if input_features is not None else list(FEATURE_COLUMNS)
        return np.asarray(
            names + ["water_cement_ratio", "supplementary_cementitious", "age_log"],
            dtype=object,
        )


def build_preprocessor(polynomial_degree: int | None = None) -> Pipeline:
    """Create feature engineering, optional polynomial expansion, and scaling."""
    steps: list[tuple[str, Any]] = [
        ("features", ConcreteFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if polynomial_degree is not None:
        if polynomial_degree < 1:
            raise ValueError("polynomial_degree must be at least 1.")
        steps.append(("polynomial", PolynomialFeatures(degree=polynomial_degree, include_bias=False)))
    steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_model_pipeline(estimator: Any, polynomial_degree: int | None = None) -> Pipeline:
    """Wrap an estimator in the shared non-leaking preprocessing pipeline."""
    return Pipeline(
        [
            ("preprocessing", build_preprocessor(polynomial_degree)),
            ("model", estimator),
        ]
    )
