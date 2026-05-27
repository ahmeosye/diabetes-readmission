"""Training entry point.

Usage:
    python scripts/train.py --config configs/training.yaml
"""

import argparse
import sys
from pathlib import Path

# Add repo root to sys.path so `src` and `api` are importable without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.mlflow_tracking import log_training_run, setup_mlflow
from src.models.train import train
from src.registry.artifacts import save_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train diabetes readmission model")
    parser.add_argument(
        "--config",
        default="configs/training.yaml",
        help="Path to training config YAML (default: configs/training.yaml)",
    )
    args = parser.parse_args()

    print(f"Starting training with config: {args.config}")
    result = train(args.config)

    print("\nSaving artifact ...")
    artifact_path = save_artifact(
        pipeline=result["pipeline"],
        metrics=result["metrics"],
        data_hash=result["data_hash"],
        feature_cols=result["feature_cols"],
        model_cfg=result["model_cfg"],
        train_cfg=result["train_cfg"],
        artifact_dir=result["train_cfg"]["artifact_dir"],
        drop_cols=result["data_cfg"].get("drop_cols", []),
    )

    # MLflow tracking
    train_cfg = result["train_cfg"]
    setup_mlflow(
        tracking_uri=train_cfg.get("mlflow_tracking_uri", "./mlruns"),
        experiment_name=train_cfg.get("mlflow_experiment_name", "diabetes-readmission"),
    )
    run_id = log_training_run(
        pipeline=result["pipeline"],
        metrics=result["metrics"],
        model_cfg=result["model_cfg"],
        data_cfg=result["data_cfg"],
        train_cfg=result["train_cfg"],
        data_hash=result["data_hash"],
        feature_cols=result["feature_cols"],
        artifact_path=artifact_path,
    )

    print(f"\n=== Training Complete ===")
    print(f"Model version  : {result['model_cfg']['model_version']}")
    overall = result["metrics"]["overall"]
    print(f"AUROC          : {overall.get('roc_auc', 'N/A'):.4f}")
    print(f"AUPRC          : {overall.get('average_precision', 'N/A'):.4f}")
    print(f"Brier score    : {overall.get('brier_score', 'N/A'):.4f}")
    print(f"Threshold      : {result['threshold']}")
    print(f"Artifact path  : {artifact_path}")
    print(f"MLflow run     : {run_id}")


if __name__ == "__main__":
    main()
