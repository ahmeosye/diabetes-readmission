"""Inference wrapper: load artifact once, run predictions."""

import numpy as np
import pandas as pd

from src.registry.artifacts import load_artifact


def load_model(artifact_dir: str = "artifacts", version: str | None = None) -> dict:
    """Load the versioned model artifact. Raises FileNotFoundError if missing."""
    return load_artifact(artifact_dir=artifact_dir, version=version)


def predict_single(artifact: dict, row: pd.DataFrame) -> dict:
    """Run inference on a single-row DataFrame.

    Args:
        artifact: dict returned by load_artifact()
        row: single-row DataFrame with training feature column names

    Returns:
        dict with prediction, probability, model_version, threshold
    """
    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]
    metadata = artifact["metadata"]

    prob = pipeline.predict_proba(row)[:, 1][0]
    # Guard against NaN probability (e.g. all-zero OHE row)
    if np.isnan(prob):
        prob = 0.0
    prediction = int(prob >= threshold)

    return {
        "prediction": prediction,
        "probability": float(prob),
        "model_version": metadata.get("model_version", artifact["version"]),
        "threshold": float(threshold),
    }


def validate_schema_parity(artifact: dict, pydantic_fields: list[str]) -> None:
    """Check that metadata.json feature_cols matches the pydantic schema fields.

    Called at API startup. Raises ValueError if there is a mismatch so the
    service refuses to start rather than silently serving wrong predictions.

    We compare the set of feature_cols in metadata against the pydantic model
    fields (excluding id columns). A mismatch signals that the static schema
    has drifted from the trained artifact's feature set.
    """
    metadata_features = set(artifact["metadata"].get("feature_cols", []))
    schema_features = set(pydantic_fields)

    # Fields in schema but not in training data
    extra_in_schema = schema_features - metadata_features
    # Fields in training data but not in schema
    missing_from_schema = metadata_features - schema_features

    if extra_in_schema or missing_from_schema:
        msg = (
            "Schema parity check FAILED — pydantic schema disagrees with artifact metadata.\n"
            f"  Extra in schema (not in training): {sorted(extra_in_schema)}\n"
            f"  Missing from schema (in training): {sorted(missing_from_schema)}\n"
            "Either retrain the model or update src/data/schema.py to match."
        )
        raise ValueError(msg)
