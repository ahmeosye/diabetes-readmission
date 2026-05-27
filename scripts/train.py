"""Training entry point.

Usage:
    python scripts/train.py --config configs/training.yaml
"""

import argparse
import sys
from pathlib import Path

# Add repo root to sys.path so `src` and `api` are importable without install
sys.path.insert(0, str(Path(__file__).parent.parent))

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
    )

    print(f"\n=== Training Complete ===")
    print(f"Model version  : {result['model_cfg']['model_version']}")
    overall = result["metrics"]["overall"]
    print(f"AUROC          : {overall.get('roc_auc', 'N/A'):.4f}")
    print(f"AUPRC          : {overall.get('average_precision', 'N/A'):.4f}")
    print(f"Brier score    : {overall.get('brier_score', 'N/A'):.4f}")
    print(f"Threshold      : {result['threshold']}")
    print(f"Artifact path  : {artifact_path}")


if __name__ == "__main__":
    main()
