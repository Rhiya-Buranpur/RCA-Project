"""Download, validate, and split the UCI concrete-strength dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "concrete/compressive/Concrete_Data.csv"
)
UCI_ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/165/"
    "concrete+compressive+strength.zip"
)
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "concrete_data.csv"
FEATURE_COLUMNS = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
    "age",
]
TARGET_COLUMN = "concrete_compressive_strength"
GRADE_COLUMN = "strength_grade"
GRADE_ORDER = ["C20", "C30", "C40", "C50", "C60+"]
COLUMN_RENAME = {
    "Cement": "cement",
    "Blast Furnace Slag": "blast_furnace_slag",
    "Fly Ash": "fly_ash",
    "Water": "water",
    "Superplasticizer": "superplasticizer",
    "Coarse Aggregate": "coarse_aggregate",
    "Fine Aggregate": "fine_aggregate",
    "Age": "age",
    "Concrete compressive strength": TARGET_COLUMN,
}


@dataclass(frozen=True)
class DataSplit:
    """Container for reproducible train, validation, and test partitions."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def _download_dataset(path: Path = DATA_PATH) -> Path:
    """Download the source CSV, falling back to UCI's current official archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cached_spreadsheet = path.with_suffix(".xls")
    if cached_spreadsheet.exists():
        return cached_spreadsheet
    try:
        with urlopen(DATA_URL, timeout=30) as response:
            path.write_bytes(response.read())
        return path
    except (OSError, URLError) as csv_error:
        try:
            with urlopen(UCI_ARCHIVE_URL, timeout=30) as response:
                archive_data = response.read()
            with ZipFile(BytesIO(archive_data)) as archive:
                xls_path = path.with_suffix(".xls")
                xls_path.write_bytes(archive.read("Concrete_Data.xls"))
            return xls_path
        except (OSError, URLError, BadZipFile, KeyError) as archive_error:
            raise RuntimeError(
                f"Unable to download dataset from {DATA_URL} "
                f"(official UCI archive fallback {UCI_ARCHIVE_URL} also failed): "
                f"{csv_error}; {archive_error}"
            ) from archive_error


def assign_strength_grade(strength: pd.Series) -> pd.Series:
    """Map compressive strengths to the five requested IS 456 grade labels."""
    bins = [-float("inf"), 30, 40, 50, 60, float("inf")]
    return pd.cut(
        strength,
        bins=bins,
        labels=GRADE_ORDER,
        right=False,
        ordered=True,
    ).astype("string")


def _canonical_column_name(column: Any) -> str:
    """Map UCI header variants, including measurement suffixes, to canonical names."""
    header = " ".join(str(column).strip().lower().split())
    aliases = {
        "cement": "cement",
        "blast furnace slag": "blast_furnace_slag",
        "fly ash": "fly_ash",
        "water": "water",
        "superplasticizer": "superplasticizer",
        "coarse aggregate": "coarse_aggregate",
        "fine aggregate": "fine_aggregate",
        "age": "age",
        "concrete compressive strength": TARGET_COLUMN,
    }
    for prefix, canonical in aliases.items():
        if header.startswith(prefix):
            return canonical
    return str(column).strip()


def load_data(
    path: Path = DATA_PATH,
    download: bool = True,
    sample_size: int | None = None,
) -> pd.DataFrame:
    """Load the real UCI dataset, normalize columns, and derive strength grade."""
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Dataset not found at {path}; source URL: {DATA_URL}")
        path = _download_dataset(path)
    try:
        frame = pd.read_excel(path) if path.suffix.lower() in {".xls", ".xlsx"} else pd.read_csv(path)
    except (OSError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read dataset at {path}: {exc}") from exc
    frame.columns = [_canonical_column_name(column) for column in frame.columns]
    frame = frame.rename(columns=COLUMN_RENAME)
    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_columns)}")
    frame = frame[FEATURE_COLUMNS + [TARGET_COLUMN]].apply(pd.to_numeric, errors="coerce")
    frame[GRADE_COLUMN] = assign_strength_grade(frame[TARGET_COLUMN])
    if sample_size is not None:
        if sample_size <= 0:
            raise ValueError("sample_size must be a positive integer.")
        frame = frame.sample(n=min(sample_size, len(frame)), random_state=42).reset_index(drop=True)
    return frame


def validate_data(frame: pd.DataFrame) -> dict[str, Any]:
    """Report required-value, duplicate, IQR outlier, and class-count checks."""
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = frame[required].isna().sum().to_dict()
    numeric = frame[required]
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    outliers = ((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()
    grades = frame.get(GRADE_COLUMN, assign_strength_grade(frame[TARGET_COLUMN]))
    return {
        "rows": int(len(frame)),
        "missing_values": {key: int(value) for key, value in missing.items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "iqr_outliers": {key: int(value) for key, value in outliers.items()},
        "class_distribution": {
            str(key): int(value) for key, value in grades.value_counts().items()
        },
    }


def split_data(
    frame: pd.DataFrame,
    target: str = TARGET_COLUMN,
    train_size: float = 0.70,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> DataSplit:
    """Create reproducible 70/15/15 partitions, stratifying classification grades."""
    if target not in {TARGET_COLUMN, GRADE_COLUMN}:
        raise ValueError(f"Unsupported target: {target}")
    if train_size <= 0 or validation_size <= 0 or train_size + validation_size >= 1:
        raise ValueError("train_size and validation_size must be positive and sum to less than 1.")
    X = frame[FEATURE_COLUMNS]
    y = frame[target]
    stratify = y if target == GRADE_COLUMN else None
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_state,
        stratify=stratify,
    )
    val_fraction_of_holdout = validation_size / (1 - train_size)
    holdout_stratify = y_holdout if target == GRADE_COLUMN else None
    X_val, X_test, y_val, y_test = train_test_split(
        X_holdout,
        y_holdout,
        train_size=val_fraction_of_holdout,
        random_state=random_state,
        stratify=holdout_stratify,
    )
    return DataSplit(X_train, X_val, X_test, y_train, y_val, y_test)
