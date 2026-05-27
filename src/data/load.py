"""Load and validate the raw UCI diabetes dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_raw_data(config: dict) -> pd.DataFrame:
    """Load raw CSV, replace '?' missing markers with NaN."""
    path = Path(config["features_file"])
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Run: python scripts/download_data.py"
        )
    df = pd.read_csv(path, na_values=config["missing_marker"], keep_default_na=True)
    return df


def apply_row_filters(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop rows where readmission is undefined (deceased / hospice discharges).

    Discharge disposition IDs 11, 13, 14, 19, 20, 21 correspond to patients
    who expired or were transferred to hospice. 30-day readmission is undefined
    for these patients; including them would introduce label leakage.
    """
    exclude = set(config["exclude_discharge_dispositions"])
    before = len(df)
    df = df[~df["discharge_disposition_id"].isin(exclude)].copy()
    dropped = before - len(df)
    pct = 100 * dropped / before
    print(f"Leakage filter: dropped {dropped:,} rows ({pct:.1f}%) with expired/hospice discharge.")

    # Drop rows where gender is Unknown/Invalid (tiny — ~3 rows in this dataset)
    before2 = len(df)
    df = df[~df["gender"].isin(["Unknown/Invalid"])].copy()
    dropped2 = before2 - len(df)
    if dropped2:
        print(f"Gender filter: dropped {dropped2} rows with Unknown/Invalid gender.")

    return df


def build_target(df: pd.DataFrame, config: dict) -> pd.Series:
    """Build binary target: readmitted within 30 days → 1, else → 0."""
    target_col = config["target_col"]
    positive_label = config["positive_label"]
    y = (df[target_col] == positive_label).astype(int)
    pos_rate = y.mean()
    print(f"Target: {y.sum():,} positives / {len(y):,} total ({100*pos_rate:.1f}% positive rate)")
    return y


def fill_missing_as_unknown(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """For columns where missingness is informative, fill NaN → 'unknown'."""
    for col in config.get("missing_as_unknown", []):
        if col in df.columns:
            df[col] = df[col].fillna("unknown")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Basic sanity checks on the loaded dataframe."""
    assert len(df) > 0, "Empty dataframe"
    assert "readmitted" in df.columns, "Missing target column 'readmitted'"
    assert "patient_nbr" in df.columns, "Missing patient_nbr (needed for GroupShuffleSplit)"
    assert "discharge_disposition_id" in df.columns, "Missing discharge_disposition_id"


def compute_data_hash(df: pd.DataFrame) -> str:
    """Compute a stable hash of the dataframe for tracking."""
    import hashlib
    return hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()
