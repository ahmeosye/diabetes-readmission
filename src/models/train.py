"""Core training logic: load data, split, fit pipeline, evaluate, return results."""

import random
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.data.load import (
    apply_row_filters,
    build_target,
    compute_data_hash,
    fill_missing_as_unknown,
    load_raw_data,
    validate_data,
)
from src.features.preprocess import build_preprocessing_pipeline
from src.models.evaluate import evaluate_model


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def build_model(model_config: dict) -> Any:
    """Instantiate the classifier from config."""
    model_type = model_config.get("model_type", "LogisticRegression")
    params = model_config.get("model_params", {})

    if model_type == "LogisticRegression":
        return LogisticRegression(**params)
    elif model_type == "HistGradientBoostingClassifier":
        return HistGradientBoostingClassifier(**params)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def load_configs(training_config_path: str) -> tuple[dict, dict, dict]:
    with open(training_config_path) as f:
        train_cfg = yaml.safe_load(f)
    with open(train_cfg["data_config"]) as f:
        data_cfg = yaml.safe_load(f)
    with open(train_cfg["model_config"]) as f:
        model_cfg = yaml.safe_load(f)
    return train_cfg, data_cfg, model_cfg


def patient_group_split(
    df: pd.DataFrame,
    y: pd.Series,
    train_size: float,
    val_size: float,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split by patient_nbr using GroupShuffleSplit.

    The same patient never appears in both train and test. We sacrifice
    stratification on y for group integrity — the standard trade-off documented
    in ASSUMPTIONS.md.

    Implementation: two-stage split.
    Stage 1: split off test set (test_size fraction of all patients).
    Stage 2: split the remainder into train / val.
    """
    groups = df["patient_nbr"]

    # Stage 1: split test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(df, y, groups=groups))

    df_trainval = df.iloc[trainval_idx]
    y_trainval = y.iloc[trainval_idx]
    df_test = df.iloc[test_idx]
    y_test = y.iloc[test_idx]

    # Stage 2: split val from trainval
    val_fraction = val_size / (1.0 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed + 1)
    train_idx, val_idx = next(
        gss2.split(df_trainval, y_trainval, groups=df_trainval["patient_nbr"])
    )

    df_train = df_trainval.iloc[train_idx]
    y_train = y_trainval.iloc[train_idx]
    df_val = df_trainval.iloc[val_idx]
    y_val = y_trainval.iloc[val_idx]

    print(
        f"Split: train={len(df_train):,} val={len(df_val):,} test={len(df_test):,} "
        f"(positive rate: train={y_train.mean():.3f} val={y_val.mean():.3f} test={y_test.mean():.3f})"
    )
    return df_train, df_val, df_test, y_train, y_val, y_test


def train(training_config_path: str = "configs/training.yaml") -> dict:
    """Full training run. Returns metrics and artifact metadata."""
    train_cfg, data_cfg, model_cfg = load_configs(training_config_path)
    seed = model_cfg.get("random_seed", 42)
    set_seeds(seed)

    # ------------------------------------------------------------------ data
    print("Loading data ...")
    df = load_raw_data(data_cfg)
    validate_data(df)
    data_hash = compute_data_hash(df)
    df = apply_row_filters(df, data_cfg)
    df = fill_missing_as_unknown(df, data_cfg)
    y = build_target(df, data_cfg)

    # Drop identifier columns AFTER split (patient_nbr needed for GroupShuffleSplit)
    id_cols = data_cfg.get("id_cols", ["encounter_id", "patient_nbr"])
    # Also drop the target column from features
    feature_df = df.drop(columns=[data_cfg["target_col"]], errors="ignore")

    # ------------------------------------------------------------------ split
    print("Splitting by patient group ...")
    df_train, df_val, df_test, y_train, y_val, y_test = patient_group_split(
        feature_df,
        y,
        train_size=train_cfg["train_size"],
        val_size=train_cfg["val_size"],
        test_size=train_cfg["test_size"],
        seed=seed,
    )

    # Drop identifier columns from feature sets (not features, used for split)
    X_train = df_train.drop(columns=id_cols, errors="ignore")
    X_val = df_val.drop(columns=id_cols, errors="ignore")
    X_test = df_test.drop(columns=id_cols, errors="ignore")

    # ------------------------------------------------------------------ pipeline
    print("Building and fitting pipeline ...")
    preprocessing_pipeline = build_preprocessing_pipeline(data_cfg)
    classifier = build_model(model_cfg)

    full_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessing_pipeline),
            ("classifier", classifier),
        ]
    )
    full_pipeline.fit(X_train, y_train)

    # ------------------------------------------------------------------ evaluate
    threshold = model_cfg.get("threshold", 0.15)
    slice_cols = train_cfg.get("slice_cols", ["race", "gender", "age"])

    # We need raw features (with sensitive cols) for sliced evaluation
    X_test_with_slices = df_test.drop(columns=id_cols, errors="ignore")

    print("Evaluating on test set ...")
    metrics = evaluate_model(
        pipeline=full_pipeline,
        X_test=X_test,
        y_test=y_test,
        threshold=threshold,
        X_test_raw=X_test_with_slices,
        slice_cols=slice_cols,
    )

    return {
        "pipeline": full_pipeline,
        "metrics": metrics,
        "data_hash": data_hash,
        "feature_cols": list(X_train.columns),
        "train_cfg": train_cfg,
        "model_cfg": model_cfg,
        "data_cfg": data_cfg,
        "threshold": threshold,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
    }
