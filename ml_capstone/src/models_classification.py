"""Factory functions for the ten requested classification estimators."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_model_pipeline


def classification_estimators(
    random_state: int = 42, class_weight: str | None = None
) -> dict[str, Any]:
    """Return fresh classifier instances, optionally balancing supported classes."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000, class_weight=class_weight, random_state=random_state
        ),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree Classifier": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=2, class_weight=class_weight, random_state=random_state
        ),
        "SVM (RBF)": CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                class_weight=class_weight,
                random_state=random_state,
            ),
            method="sigmoid",
            cv=3,
            ensemble=False,
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=1,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=random_state,
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=80, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Bagging Classifier": BaggingClassifier(
            n_estimators=80, n_jobs=-1, random_state=random_state
        ),
        "MLP Classifier": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=600,
            early_stopping=True,
            random_state=random_state,
        ),
    }


def classification_pipeline(
    name: str,
    random_state: int = 42,
    class_weight: str | None = None,
) -> Any:
    """Build the named classifier with shared, train-only preprocessing."""
    estimators = classification_estimators(random_state, class_weight)
    if name not in estimators:
        raise KeyError(f"Unknown classification model: {name}")
    return build_model_pipeline(estimators[name])


def classification_models(
    random_state: int = 42, class_weight: str | None = None
) -> dict[str, Any]:
    """Return all ten complete classification pipelines."""
    return {
        name: classification_pipeline(name, random_state, class_weight)
        for name in classification_estimators(random_state, class_weight)
    }
