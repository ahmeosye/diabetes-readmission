"""Versioned local artifact registry.

Design: each model version is a self-contained directory under artifacts/<version>/.
Rollback = set MODEL_VERSION env var to a previous directory and restart the service.
No dependency on MLflow for serving — MLflow is used for experiment tracking only.

Each artifact directory contains:
  - model.joblib       — the full fitted sklearn Pipeline (preprocess + classifier)
  - metadata.json      — version, timestamps, git SHA, data hash, metrics, feature list
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn


def _get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def save_artifact(
    pipeline,
    metrics: dict,
    data_hash: str,
    feature_cols: list[str],
    model_cfg: dict,
    train_cfg: dict,
    artifact_dir: str = "artifacts",
    drop_cols: list[str] | None = None,
) -> str:
    """Save the fitted pipeline and metadata to a versioned artifact directory.

    Args:
        pipeline: fitted sklearn Pipeline
        metrics: evaluation metrics dict from evaluate_model()
        data_hash: MD5 hash of the raw training dataset
        feature_cols: list of feature column names passed to the pipeline
        model_cfg: model configuration dict
        train_cfg: training configuration dict
        artifact_dir: base artifacts directory
        drop_cols: columns that ColumnCleaner drops inside the pipeline;
                   excluded from feature_cols in metadata so the schema parity
                   check compares only the columns the API actually needs to send

    Returns:
        Path to the artifact directory (str).
    """
    version = model_cfg.get("model_version", "v0.1.0")
    version_dir = Path(artifact_dir) / version
    version_dir.mkdir(parents=True, exist_ok=True)

    # Save the full pipeline (preprocess + model)
    model_path = version_dir / "model.joblib"
    joblib.dump(pipeline, model_path, compress=3)

    # Compute effective feature cols: what the API must send to the pipeline.
    # Excludes columns that ColumnCleaner drops internally (weight, payer_code,
    # examide, citoglipton) so the parity check stays meaningful.
    excluded = set(drop_cols) if drop_cols else set()
    effective_feature_cols = [c for c in feature_cols if c not in excluded]

    # Build metadata
    metadata = {
        "model_version": version,
        "model_type": model_cfg.get("model_type", "unknown"),
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "data_hash": data_hash,
        "threshold": model_cfg.get("threshold", 0.15),
        "feature_cols": effective_feature_cols,
        "metrics": {
            "overall": {
                k: v
                for k, v in metrics.get("overall", {}).items()
                if k not in ("tp", "fp", "tn", "fn")
            },
        },
        "sliced_metrics": metrics.get("sliced", {}),
        "python_version": sys.version,
        "sklearn_version": sklearn.__version__,
        "model_params": model_cfg.get("model_params", {}),
    }

    metadata_path = version_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"Artifact saved: {version_dir}")
    print(f"  model.joblib    : {model_path.stat().st_size / 1024:.1f} KB")
    print(f"  metadata.json   : {metadata_path.stat().st_size} bytes")

    return str(version_dir)


def load_artifact(artifact_dir: str = "artifacts", version: str | None = None) -> dict:
    """Load a versioned artifact.

    Args:
        artifact_dir: base artifacts directory
        version: specific version to load (e.g. 'v0.1.0').
                 If None, reads MODEL_VERSION env var, then falls back to
                 the latest version directory (alphabetically last).

    Returns:
        dict with keys: pipeline, metadata, version, threshold
    """
    base = Path(artifact_dir)

    if version is None:
        version = os.environ.get("MODEL_VERSION", None)

    if version is None:
        versions = sorted([d.name for d in base.iterdir() if d.is_dir()])
        if not versions:
            raise FileNotFoundError(
                f"No artifact versions found in {base}. "
                "Run: python scripts/train.py --config configs/training.yaml"
            )
        version = versions[-1]

    version_dir = base / version
    if not version_dir.exists():
        raise FileNotFoundError(f"Artifact version '{version}' not found at {version_dir}")

    model_path = version_dir / "model.joblib"
    metadata_path = version_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"model.joblib not found in {version_dir}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {version_dir}")

    pipeline = joblib.load(model_path)

    with open(metadata_path) as f:
        metadata = json.load(f)

    return {
        "pipeline": pipeline,
        "metadata": metadata,
        "version": version,
        "threshold": metadata.get("threshold", 0.15),
    }


def list_versions(artifact_dir: str = "artifacts") -> list[str]:
    """Return sorted list of available artifact versions."""
    base = Path(artifact_dir)
    if not base.exists():
        return []
    return sorted([d.name for d in base.iterdir() if d.is_dir()])
