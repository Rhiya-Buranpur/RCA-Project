"""Model-search and diagnostic-curve helpers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    learning_curve,
    validation_curve,
)

from src.models_classification import classification_pipeline
from src.models_regression import regression_pipeline


REGRESSION_SEARCHES: dict[str, dict[str, Sequence[Any]]] = {
    "Ridge": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "Random Forest Regressor": {
        "model__n_estimators": [80, 120, 180],
        "model__max_depth": [None, 8, 14],
        "model__min_samples_leaf": [1, 2, 4],
    },
}
CLASSIFICATION_SEARCHES: dict[str, dict[str, Sequence[Any]]] = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "model__class_weight": [None, "balanced"],
    },
    "Random Forest Classifier": {
        "model__n_estimators": [80, 120, 180],
        "model__max_depth": [None, 8, 14],
        "model__class_weight": [None, "balanced"],
    },
}


def search_model(
    estimator: Any,
    parameters: Mapping[str, Sequence[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    task: str = "regression",
    method: str = "grid",
    random_state: int = 42,
) -> GridSearchCV | RandomizedSearchCV:
    """Run a five-fold grid or randomized search on the supplied training data."""
    if method not in {"grid", "random"}:
        raise ValueError("method must be 'grid' or 'random'.")
    scoring = "neg_root_mean_squared_error" if task == "regression" else "f1_macro"
    if method == "grid":
        search: GridSearchCV | RandomizedSearchCV = GridSearchCV(
            estimator, parameters, cv=5, scoring=scoring, n_jobs=-1, refit=True
        )
    else:
        search = RandomizedSearchCV(
            estimator,
            parameters,
            n_iter=min(12, int(np.prod([len(values) for values in parameters.values()]))),
            cv=5,
            scoring=scoring,
            n_jobs=-1,
            random_state=random_state,
            refit=True,
        )
    search.fit(X, y)
    return search


def learning_curve_figure(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    task: str = "regression",
    cv: int = 5,
    random_state: int = 42,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot cross-validated train and validation scores by training-set size."""
    scoring = "r2" if task == "regression" else "f1_macro"
    sizes, train_scores, validation_scores = learning_curve(
        clone(estimator),
        X,
        y,
        train_sizes=np.linspace(0.2, 1.0, 5),
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        shuffle=True,
        random_state=random_state,
    )
    table = pd.DataFrame(
        {
            "Training samples": sizes,
            "Train score": train_scores.mean(axis=1),
            "Validation score": validation_scores.mean(axis=1),
        }
    )
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(sizes, table["Train score"], marker="o", label="Train")
    axis.plot(sizes, table["Validation score"], marker="o", label="Cross-validation")
    axis.set(xlabel="Training samples", ylabel=scoring, title="Learning curve")
    axis.legend()
    figure.tight_layout()
    return figure, table


def polynomial_degree_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    degrees: Sequence[int] = (1, 2, 3, 5),
) -> pd.DataFrame:
    """Fit polynomial regression variants and compare train/validation R²."""
    from sklearn.linear_model import LinearRegression

    from src.preprocessing import build_model_pipeline

    results: list[dict[str, float | int]] = []
    for degree in degrees:
        model = build_model_pipeline(LinearRegression(), polynomial_degree=degree)
        model.fit(X_train, y_train)
        results.append(
            {
                "Degree": degree,
                "Train R2": float(model.score(X_train, y_train)),
                "Validation R2": float(model.score(X_val, y_val)),
            }
        )
    return pd.DataFrame(results)


def coefficient_shrinkage(
    X: pd.DataFrame, y: pd.Series, alphas: Sequence[float] | None = None
) -> pd.DataFrame:
    """Fit Ridge/Lasso over alpha values and return standardized coefficient paths."""
    from sklearn.linear_model import Lasso, Ridge

    from src.preprocessing import build_model_pipeline

    alpha_values = np.asarray(alphas if alphas is not None else np.logspace(-2, 2, 20))
    records: list[dict[str, float | str]] = []
    for kind, estimator in (("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10_000))):
        for alpha in alpha_values:
            model = build_model_pipeline(clone(estimator).set_params(alpha=float(alpha)))
            model.fit(X, y)
            coefficients = np.asarray(model.named_steps["model"].coef_)
            names = model.named_steps["preprocessing"].get_feature_names_out()
            records.extend(
                {"Model": kind, "Alpha": float(alpha), "Feature": str(name), "Coefficient": float(value)}
                for name, value in zip(names, coefficients, strict=True)
            )
    return pd.DataFrame(records)


def knn_f1_by_k(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    max_k: int = 25,
) -> pd.DataFrame:
    """Fit scaled KNN classifiers for K=1..max_k and report macro F1."""
    from sklearn.metrics import f1_score

    results: list[dict[str, float | int]] = []
    for k in range(1, max_k + 1):
        model = classification_pipeline("KNN Classifier")
        model.set_params(model__n_neighbors=k)
        model.fit(X_train, y_train)
        results.append(
            {"K": k, "Macro F1": float(f1_score(y_val, model.predict(X_val), average="macro"))}
        )
    return pd.DataFrame(results)


def parameterized_models(task: str, random_state: int = 42) -> dict[str, Any]:
    """Return two selected pipelines and parameter grids for the requested task."""
    if task == "regression":
        return {
            name: regression_pipeline(name, random_state)
            for name in REGRESSION_SEARCHES
        }
    if task == "classification":
        return {
            name: classification_pipeline(name, random_state)
            for name in CLASSIFICATION_SEARCHES
        }
    raise ValueError("task must be 'regression' or 'classification'.")
