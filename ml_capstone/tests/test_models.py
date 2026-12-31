"""Smoke tests ensuring every model pipeline fits actual UCI records."""

from __future__ import annotations

import pytest
import pandas as pd

from src.data_loader import GRADE_COLUMN, TARGET_COLUMN, load_data, split_data
from src.deploy import predict_endpoint
from src.models_classification import classification_models
from src.models_regression import regression_models


@pytest.fixture(scope="module")
def concrete_frame() -> pd.DataFrame:
    """Load a deterministic subset of the real UCI dataset for quick tests."""
    return load_data(sample_size=350)


@pytest.mark.parametrize("model_name", list(regression_models().keys()))
def test_regression_model_smoke(concrete_frame: pd.DataFrame, model_name: str) -> None:
    """Fit each regression pipeline and check finite strength predictions."""
    split = split_data(concrete_frame, TARGET_COLUMN)
    model = regression_models()[model_name]
    if model_name == "Random Forest Regressor":
        model.set_params(model__n_estimators=20)
    if model_name == "XGBoost Regressor":
        model.set_params(model__n_estimators=20)
    model.fit(split.X_train, split.y_train)
    predictions = model.predict(split.X_test)
    assert len(predictions) == len(split.X_test)
    assert all(value == value for value in predictions)


@pytest.mark.parametrize("model_name", list(classification_models().keys()))
def test_classification_model_smoke(concrete_frame: pd.DataFrame, model_name: str) -> None:
    """Fit each classifier pipeline and ensure predictions use known grades."""
    split = split_data(concrete_frame, GRADE_COLUMN)
    model = classification_models()[model_name]
    if model_name in {"Random Forest Classifier", "AdaBoost", "Bagging Classifier"}:
        model.set_params(model__n_estimators=20)
    if model_name == "MLP Classifier":
        model.set_params(model__max_iter=100)
    model.fit(split.X_train, split.y_train)
    predictions = model.predict(split.X_test)
    assert len(predictions) == len(split.X_test)
    assert set(predictions) <= {"C20", "C30", "C40", "C50", "C60+"}


def test_prediction_endpoint_uses_fitted_regression_pipeline(concrete_frame: pd.DataFrame) -> None:
    """The deploy interface accepts a complete record and returns both outputs."""
    split = split_data(concrete_frame, TARGET_COLUMN)
    model = regression_models()["Ridge"]
    model.fit(split.X_train, split.y_train)
    record = split.X_test.iloc[0].to_dict()
    result = predict_endpoint({"model": model, "task": "regression"}, record)
    assert result["predicted_strength_mpa"] > 0
    assert result["strength_grade"] in {"C20", "C30", "C40", "C50", "C60+"}


def test_pipeline_imputes_missing_values(concrete_frame: pd.DataFrame) -> None:
    """Median imputation is fitted inside the model pipeline."""
    split = split_data(concrete_frame, TARGET_COLUMN)
    features = split.X_train.copy()
    features.iloc[0, 0] = float("nan")
    model = regression_models()["Ridge"]
    model.fit(features, split.y_train)
    assert len(model.predict(split.X_test)) == len(split.X_test)
    assert "imputer" in model.named_steps["preprocessing"].named_steps
