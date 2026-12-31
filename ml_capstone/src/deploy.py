"""Persist fitted models and expose a lightweight local prediction interface."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Mapping

import cloudpickle
import joblib
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, GRADE_ORDER, assign_strength_grade


def save_model(model: Any, path: str | Path, task: str, metadata: Mapping[str, Any] | None = None) -> Path:
    """Persist a fitted pipeline and metadata, including reloaded custom classes."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as artifact:
        cloudpickle.dump(
            {"model": model, "task": task, "metadata": dict(metadata or {})},
            artifact,
        )
    return destination


def load_model(path: str | Path) -> dict[str, Any]:
    """Load a joblib model bundle and validate its required structure."""
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict) or not {"model", "task"} <= bundle.keys():
        raise ValueError(f"Invalid model bundle at {path}.")
    if bundle["task"] not in {"regression", "classification"}:
        raise ValueError(f"Unsupported task in model bundle: {bundle['task']}")
    return bundle


def model_bytes(model: Any, task: str, metadata: Mapping[str, Any] | None = None) -> bytes:
    """Serialize a fitted model bundle for a Streamlit download button."""
    buffer = BytesIO()
    cloudpickle.dump(
        {"model": model, "task": task, "metadata": dict(metadata or {})},
        buffer,
    )
    return buffer.getvalue()


def predict_endpoint(
    model_or_bundle: Any,
    payload: Mapping[str, float] | list[Mapping[str, float]],
) -> dict[str, Any] | list[dict[str, Any]]:
    """Predict strength or grade from one or more eight-feature JSON-like records."""
    bundle = model_or_bundle if isinstance(model_or_bundle, dict) else {"model": model_or_bundle}
    model = bundle["model"]
    task = bundle.get("task", "regression")
    single_record = isinstance(payload, Mapping)
    records = [payload] if single_record else payload
    frame = pd.DataFrame(records)
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction payload is missing features: {sorted(missing)}")
    frame = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    predictions = model.predict(frame)
    results: list[dict[str, Any]] = []
    for prediction in predictions:
        if task == "classification":
            grade = str(prediction)
            results.append({"strength_grade": grade})
        else:
            strength = float(prediction)
            grade = str(assign_strength_grade(pd.Series([strength])).iloc[0])
            results.append({"predicted_strength_mpa": strength, "strength_grade": grade})
    return results[0] if single_record else results
