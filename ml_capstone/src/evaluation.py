"""Metrics and visualization helpers for regression and classification."""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Calculate standard continuous-target regression metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    probabilities: np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate accuracy, macro/weighted precision-recall-F1, and OvR ROC-AUC."""
    metrics: dict[str, float] = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision (macro)": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "Recall (macro)": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "F1 (macro)": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "Precision (weighted)": float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "Recall (weighted)": float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "F1 (weighted)": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }
    if probabilities is not None:
        binary = label_binarize(y_true, classes=list(labels))
        metrics["ROC-AUC (OvR macro)"] = float(
            roc_auc_score(binary, probabilities, average="macro", multi_class="ovr")
        )
    return metrics


def confusion_matrix_figure(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> tuple[plt.Figure, np.ndarray]:
    """Return a labeled confusion-matrix plot and its numeric matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted grade",
        ylabel="True grade",
        title="Confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > threshold else "black")
    figure.tight_layout()
    return figure, matrix


def regression_diagnostic_figures(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> tuple[plt.Figure, plt.Figure]:
    """Create residual and actual-versus-predicted diagnostic plots."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = actual - predicted
    residual_figure, residual_axis = plt.subplots(figsize=(7, 4))
    residual_axis.scatter(predicted, residuals, alpha=0.65)
    residual_axis.axhline(0, color="red", linestyle="--")
    residual_axis.set(xlabel="Predicted strength (MPa)", ylabel="Residual (MPa)", title="Residual plot")
    actual_figure, actual_axis = plt.subplots(figsize=(6, 6))
    actual_axis.scatter(actual, predicted, alpha=0.65)
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    actual_axis.plot(limits, limits, color="red", linestyle="--")
    actual_axis.set(xlabel="Actual strength (MPa)", ylabel="Predicted strength (MPa)",
                    title="Actual vs predicted")
    actual_figure.tight_layout()
    return residual_figure, actual_figure


def feature_importance_figure(
    names: Sequence[str], values: Sequence[float], title: str, top_n: int = 15
) -> plt.Figure:
    """Plot the largest absolute feature effects or importances."""
    importance = pd.Series(np.asarray(values, dtype=float), index=list(names))
    importance = importance.reindex(importance.abs().nlargest(top_n).index).sort_values()
    figure, axis = plt.subplots(figsize=(8, max(4, len(importance) * 0.32)))
    axis.barh(importance.index, importance.values, color="steelblue")
    axis.set(title=title, xlabel="Importance / coefficient")
    figure.tight_layout()
    return figure


def correlation_figure(frame: pd.DataFrame) -> plt.Figure:
    """Plot a correlation heatmap for the eight raw mix-design features."""
    correlation = frame.corr(numeric_only=True)
    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    figure.colorbar(image, ax=axis, label="Correlation")
    axis.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(correlation.columns)), correlation.columns)
    axis.set_title("Feature correlation")
    figure.tight_layout()
    return figure


def multiclass_roc_pr_figure(
    y_true: Sequence[str], probabilities: np.ndarray, labels: Sequence[str]
) -> tuple[plt.Figure, dict[str, float]]:
    """Plot one-vs-rest ROC and precision-recall curves for each grade."""
    binary = label_binarize(y_true, classes=list(labels))
    figure, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(12, 5))
    aucs: dict[str, float] = {}
    for index, label in enumerate(labels):
        if len(np.unique(binary[:, index])) < 2:
            continue
        fpr, tpr, _ = roc_curve(binary[:, index], probabilities[:, index])
        precision, recall, _ = precision_recall_curve(binary[:, index], probabilities[:, index])
        auc = float(roc_auc_score(binary[:, index], probabilities[:, index]))
        ap = float(average_precision_score(binary[:, index], probabilities[:, index]))
        aucs[str(label)] = auc
        roc_axis.plot(fpr, tpr, label=f"{label} (AUC={auc:.2f})")
        pr_axis.plot(recall, precision, label=f"{label} (AP={ap:.2f})")
    roc_axis.plot([0, 1], [0, 1], "k--", alpha=0.5)
    roc_axis.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
    pr_axis.set(xlabel="Recall", ylabel="Precision", title="One-vs-rest precision-recall")
    roc_axis.legend(fontsize="small")
    pr_axis.legend(fontsize="small")
    figure.tight_layout()
    return figure, aucs


def best_feature_importances(model: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract transformed feature names and coefficients/importances from a pipeline."""
    if not hasattr(model, "named_steps"):
        return None
    estimator = model.named_steps.get("model")
    preprocessing = model.named_steps.get("preprocessing")
    if estimator is None or preprocessing is None:
        return None
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_)
        values = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else coefficients
    else:
        return None
    try:
        names = preprocessing.get_feature_names_out()
    except (AttributeError, ValueError):
        names = np.asarray([f"feature_{index}" for index in range(len(values))])
    return np.asarray(names), values
