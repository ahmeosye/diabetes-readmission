"""Sklearn preprocessing pipeline for the diabetes readmission dataset.

The entire preprocessing graph is a sklearn Pipeline / ColumnTransformer so it
can be serialised with joblib alongside the model. The same fitted transformer
runs at training AND inference time — no preprocessing is re-implemented in the
API route handler.

ICD-9 grouping is implemented as a custom sklearn transformer (ICD9Grouper)
so it survives serialisation and is part of the Pipeline checkpoint.
"""

import re
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# ICD-9 Clinical Category Grouper
# ---------------------------------------------------------------------------

ICD9_CATEGORIES = {
    "Circulatory": (lambda code: _in_range(code, 390, 459) or code == "785"),
    "Respiratory": (lambda code: _in_range(code, 460, 519) or code == "786"),
    "Digestive": (lambda code: _in_range(code, 520, 579) or code == "787"),
    "Diabetes": (lambda code: bool(re.match(r"^250", str(code)))),
    "Injury": (lambda code: _in_range(code, 800, 999)),
    "Musculoskeletal": (lambda code: _in_range(code, 710, 739)),
    "Genitourinary": (lambda code: _in_range(code, 580, 629) or code == "788"),
    "Neoplasms": (lambda code: _in_range(code, 140, 239)),
}


def _in_range(code: Optional[str], lo: int, hi: int) -> bool:
    """Return True if the numeric prefix of code falls in [lo, hi]."""
    if code is None or pd.isna(code):
        return False
    try:
        numeric_part = re.split(r"[^0-9]", str(code).strip())[0]
        if not numeric_part:
            return False
        return lo <= int(numeric_part) <= hi
    except (ValueError, IndexError):
        return False


def map_icd9_to_group(code: Optional[str]) -> str:
    """Map a single ICD-9 code string to one of 9 clinical category labels."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Other"
    code_str = str(code).strip()
    if not code_str or code_str.lower() in ("nan", "none", "?"):
        return "Other"
    for category, predicate in ICD9_CATEGORIES.items():
        if predicate(code_str):
            return category
    return "Other"


class ICD9Grouper(BaseEstimator, TransformerMixin):
    """Transform diag_1/2/3 ICD-9 code columns into 9 clinical category groups.

    Input: DataFrame with columns named after diag_cols.
    Output: DataFrame with new columns diag_1_group, diag_2_group, diag_3_group
            and the original diag_cols dropped.

    Being a proper sklearn estimator means this is serialised inside the
    Pipeline and the exact same grouping logic runs at inference time.
    """

    def __init__(self, diag_cols: list[str] | None = None):
        self.diag_cols = diag_cols or ["diag_1", "diag_2", "diag_3"]

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.diag_cols:
            if col in X.columns:
                out_col = f"{col}_group"
                X[out_col] = X[col].apply(map_icd9_to_group)
                X.drop(columns=[col], inplace=True)
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"{c}_group" for c in self.diag_cols])
        return np.array([f"{c}_group" if c in self.diag_cols else c for c in input_features])


# ---------------------------------------------------------------------------
# Column prep transformer
# ---------------------------------------------------------------------------

class ColumnCleaner(BaseEstimator, TransformerMixin):
    """Drop unwanted columns and fill medical_specialty / race NaN → 'unknown'.

    This runs before the ColumnTransformer so the column list is stable.
    """

    def __init__(
        self,
        drop_cols: list[str] | None = None,
        missing_as_unknown: list[str] | None = None,
    ):
        self.drop_cols = drop_cols or []
        self.missing_as_unknown = missing_as_unknown or []

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Fill informative missingness before dropping
        for col in self.missing_as_unknown:
            if col in X.columns:
                X[col] = X[col].fillna("unknown")
        # Drop unwanted columns (ignore if already absent — handles inference)
        cols_to_drop = [c for c in self.drop_cols if c in X.columns]
        X.drop(columns=cols_to_drop, inplace=True)
        return X


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(config: dict) -> Pipeline:
    """Return a fitted-able sklearn Pipeline: clean → group ICD-9 → encode.

    The pipeline is designed to be fit on training data and serialised; the
    identical object is loaded at inference time. No preprocessing lives in the
    API handler.

    Args:
        config: merged data_config dict (from configs/data.yaml).

    Returns:
        An unfitted sklearn Pipeline.
    """
    drop_cols = config.get("drop_cols", [])
    missing_as_unknown = config.get("missing_as_unknown", [])
    diag_cols = config.get("diag_cols", ["diag_1", "diag_2", "diag_3"])
    numeric_cols = config.get("numeric_cols", [])
    categorical_cols = config.get("categorical_cols", [])

    # Step 1 — ColumnCleaner: fill unknown + drop junk columns
    cleaner = ColumnCleaner(drop_cols=drop_cols, missing_as_unknown=missing_as_unknown)

    # Step 2 — ICD9Grouper: collapse 700+ ICD-9 codes into 9 clinical buckets
    grouper = ICD9Grouper(diag_cols=diag_cols)

    # Step 3 — ColumnTransformer: numeric scaling + one-hot encoding
    # HistGradientBoostingClassifier handles NaN natively for numeric features,
    # but we scale anyway for compatibility if the model type is switched.
    # OHE with handle_unknown='ignore' ensures unseen categories at inference
    # time produce all-zero rows rather than raising an error.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",  # Drop any remaining columns (e.g. encounter_id if still present)
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline(
        steps=[
            ("cleaner", cleaner),
            ("icd9_grouper", grouper),
            ("preprocessor", preprocessor),
        ]
    )
    return pipeline


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Extract feature names from the fitted ColumnTransformer step."""
    ct = pipeline.named_steps["preprocessor"]
    return list(ct.get_feature_names_out())


def load_data_config(config_path: str = "configs/data.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)
