"""Factory functions for the ten requested regression estimators."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.preprocessing import build_model_pipeline


def regression_estimators(random_state: int = 42) -> dict[str, Any]:
    """Return fresh instances of all ten regression estimators."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=10_000),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10_000),
        "Polynomial Regression (degree 2)": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=2, random_state=random_state
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=1, n_jobs=-1, random_state=random_state
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.05,
            objective="reg:squarederror",
            n_jobs=1,
            random_state=random_state,
            verbosity=0,
        ),
        "Support Vector Regressor": SVR(kernel="rbf", C=30.0, epsilon=0.1),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5, weights="distance"),
    }


def regression_pipeline(name: str, random_state: int = 42) -> Any:
    """Build the named regression model with in-pipeline feature processing."""
    estimators = regression_estimators(random_state)
    if name not in estimators:
        raise KeyError(f"Unknown regression model: {name}")
    degree = 2 if name == "Polynomial Regression (degree 2)" else None
    return build_model_pipeline(estimators[name], polynomial_degree=degree)


def regression_models(random_state: int = 42) -> dict[str, Any]:
    """Return all ten complete regression pipelines keyed by display name."""
    return {
        name: regression_pipeline(name, random_state)
        for name in regression_estimators(random_state)
    }
