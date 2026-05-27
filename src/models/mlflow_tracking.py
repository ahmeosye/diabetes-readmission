"""MLflow experiment tracking integration.

Uses a local file-based backend (./mlruns). MLflow is used for tracking only;
deployment uses the local artifact registry (artifacts/<version>/).
"""

import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import yaml


def setup_mlflow(tracking_uri: str, experiment_name: str) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return experiment_name


def log_training_run(
    pipeline: Any,
    metrics: dict,
    model_cfg: dict,
    data_cfg: dict,
    train_cfg: dict,
    data_hash: str,
    feature_cols: list[str],
    artifact_path: str,
) -> str:
    """Log a complete training run to MLflow. Returns the run ID."""
    with mlflow.start_run() as run:
        # Log parameters
        mlflow.log_params(
            {
                "model_type": model_cfg.get("model_type"),
                "random_seed": model_cfg.get("random_seed"),
                "threshold": model_cfg.get("threshold"),
                "train_size": train_cfg.get("train_size"),
                "val_size": train_cfg.get("val_size"),
                "test_size": train_cfg.get("test_size"),
                **{
                    f"model_{k}": v
                    for k, v in model_cfg.get("model_params", {}).items()
                },
            }
        )

        # Log overall metrics
        overall = metrics.get("overall", {})
        loggable_metrics = {
            k: v
            for k, v in overall.items()
            if isinstance(v, (int, float)) and v is not None
        }
        mlflow.log_metrics(loggable_metrics)

        # Log sliced metrics as a JSON artifact
        sliced = metrics.get("sliced", {})
        if sliced:
            sliced_path = Path("mlflow_sliced_metrics.json")
            with open(sliced_path, "w") as f:
                json.dump(sliced, f, indent=2, default=str)
            mlflow.log_artifact(str(sliced_path), artifact_path="metrics")
            sliced_path.unlink(missing_ok=True)

        # Log dataset hash and feature list as tags
        mlflow.set_tags(
            {
                "data_hash": data_hash,
                "model_version": model_cfg.get("model_version"),
                "num_features": len(feature_cols),
            }
        )

        # Log the feature list as artifact
        feature_path = Path("mlflow_features.json")
        with open(feature_path, "w") as f:
            json.dump(feature_cols, f, indent=2)
        mlflow.log_artifact(str(feature_path), artifact_path="schema")
        feature_path.unlink(missing_ok=True)

        # Log the local artifact path as a tag
        mlflow.set_tag("local_artifact_path", artifact_path)

        # Log the sklearn pipeline as an MLflow artifact
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        run_id = run.info.run_id
        print(f"MLflow run ID: {run_id}")
        return run_id
