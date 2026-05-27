"""ML-system edge-case tests: training/inference parity, determinism, artifact."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.schema import PredictRequest
from src.features.preprocess import build_preprocessing_pipeline
from src.models.train import patient_group_split, set_seeds
from src.registry.artifacts import load_artifact, save_artifact
from src.service.predict import predict_single


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

DATA_CONFIG = {
    "drop_cols": ["weight", "payer_code", "examide", "citoglipton"],
    "missing_as_unknown": ["medical_specialty", "race"],
    "diag_cols": ["diag_1", "diag_2", "diag_3"],
    "numeric_cols": [
        "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency",
        "number_inpatient", "number_diagnoses",
    ],
    "categorical_cols": [
        "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
        "admission_source_id", "medical_specialty", "max_glu_serum", "A1Cresult",
        "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
        "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
        "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
        "insulin", "glyburide-metformin", "glipizide-metformin",
        "glimepiride-pioglitazone", "metformin-rosiglitazone",
        "metformin-pioglitazone", "change", "diabetesMed",
        "diag_1_group", "diag_2_group", "diag_3_group",
    ],
    "target_col": "readmitted",
    "positive_label": "<30",
    "id_cols": ["encounter_id", "patient_nbr"],
    "exclude_discharge_dispositions": [11, 13, 14, 19, 20, 21],
    "missing_marker": "?",
    "missing_as_unknown": ["medical_specialty", "race"],
}

MODEL_CONFIG = {
    "model_type": "HistGradientBoostingClassifier",
    "random_seed": 42,
    "model_params": {
        "max_iter": 20,
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_samples_leaf": 5,
        "random_state": 42,
    },
    "threshold": 0.15,
    "model_version": "v_test",
}

TRAIN_CONFIG = {
    "train_size": 0.7,
    "val_size": 0.15,
    "test_size": 0.15,
    "artifact_dir": "artifacts",
}


def _make_fixture_df(n: int = 60) -> pd.DataFrame:
    """Build a synthetic fixture DataFrame matching the raw CSV structure."""
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        rows.append({
            "encounter_id": 10000 + i,
            "patient_nbr": 20000 + (i % 40),  # ~40 unique patients → duplicates
            "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic", None]),
            "gender": rng.choice(["Male", "Female"]),
            "age": rng.choice(["[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)"]),
            "weight": np.nan,
            "admission_type_id": int(rng.integers(1, 9)),
            "discharge_disposition_id": int(rng.integers(1, 10)),
            "admission_source_id": int(rng.integers(1, 15)),
            "time_in_hospital": int(rng.integers(1, 14)),
            "payer_code": np.nan,
            "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", None]),
            "num_lab_procedures": int(rng.integers(10, 80)),
            "num_procedures": int(rng.integers(0, 6)),
            "num_medications": int(rng.integers(5, 40)),
            "number_outpatient": int(rng.integers(0, 3)),
            "number_emergency": int(rng.integers(0, 2)),
            "number_inpatient": int(rng.integers(0, 3)),
            "diag_1": rng.choice(["250.01", "401", "786", "428", "V58"]),
            "diag_2": rng.choice(["272", "250", "401", None]),
            "diag_3": rng.choice(["530", "305", None]),
            "number_diagnoses": int(rng.integers(1, 12)),
            "max_glu_serum": rng.choice(["None", "Norm", ">200"]),
            "A1Cresult": rng.choice(["None", "Norm", ">7"]),
            "metformin": rng.choice(["No", "Steady", "Up"]),
            "repaglinide": "No", "nateglinide": "No", "chlorpropamide": "No",
            "glimepiride": "No", "acetohexamide": "No", "glipizide": "No",
            "glyburide": "No", "tolbutamide": "No", "pioglitazone": "No",
            "rosiglitazone": "No", "acarbose": "No", "miglitol": "No",
            "troglitazone": "No", "tolazamide": "No",
            "insulin": rng.choice(["No", "Steady", "Up"]),
            "glyburide-metformin": "No", "glipizide-metformin": "No",
            "glimepiride-pioglitazone": "No", "metformin-rosiglitazone": "No",
            "metformin-pioglitazone": "No",
            "change": rng.choice(["Ch", "No"]),
            "diabetesMed": rng.choice(["Yes", "No"]),
            "examide": "No", "citoglipton": "No",
            "readmitted": rng.choice(["<30", ">30", "NO"], p=[0.11, 0.35, 0.54]),
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained_pipeline_and_data():
    """Train a tiny pipeline on synthetic fixture data. Reused across tests."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline

    set_seeds(42)
    df = _make_fixture_df(60)

    # Fill missing_as_unknown
    for col in ["medical_specialty", "race"]:
        df[col] = df[col].fillna("unknown")

    y = (df["readmitted"] == "<30").astype(int)
    feature_df = df.drop(columns=["readmitted"])

    id_cols = ["encounter_id", "patient_nbr"]
    X = feature_df.drop(columns=id_cols)

    preproc = build_preprocessing_pipeline(DATA_CONFIG)
    clf = HistGradientBoostingClassifier(**MODEL_CONFIG["model_params"])
    pipeline = Pipeline([("preprocess", preproc), ("classifier", clf)])
    pipeline.fit(X, y)

    return pipeline, X, y


# ---------------------------------------------------------------------------
# Training / inference parity
# ---------------------------------------------------------------------------

class TestTrainingInferenceParity:
    def test_pipeline_predict_matches_predict_single(self, trained_pipeline_and_data):
        """Direct pipeline.predict_proba() must equal predict_single() on the same row."""
        pipeline, X, y = trained_pipeline_and_data
        row = X.iloc[[0]]

        # Direct sklearn call
        direct_prob = pipeline.predict_proba(row)[:, 1][0]
        direct_pred = int(direct_prob >= MODEL_CONFIG["threshold"])

        # Via predict_single (the path used at inference time)
        artifact = {
            "pipeline": pipeline,
            "threshold": MODEL_CONFIG["threshold"],
            "metadata": {"model_version": "v_test"},
            "version": "v_test",
        }
        result = predict_single(artifact, row)

        assert result["prediction"] == direct_pred
        assert abs(result["probability"] - direct_prob) < 1e-9, (
            f"Probability mismatch: direct={direct_prob:.6f}, via API={result['probability']:.6f}"
        )

    def test_pydantic_row_matches_direct_pipeline(self, trained_pipeline_and_data):
        """A row parsed through PredictRequest → DataFrame must produce the same
        probability as passing the training-format DataFrame directly."""
        pipeline, X, _ = trained_pipeline_and_data

        # Build a request from the first training row
        row = X.iloc[[0]]
        # Direct path
        direct_prob = pipeline.predict_proba(row)[:, 1][0]

        # Via PredictRequest (the inference path)
        payload = {
            "race": str(row["race"].iloc[0]) if pd.notna(row["race"].iloc[0]) else None,
            "gender": str(row["gender"].iloc[0]),
            "age": str(row["age"].iloc[0]),
            "admission_type_id": int(row["admission_type_id"].iloc[0]),
            "discharge_disposition_id": int(row["discharge_disposition_id"].iloc[0]),
            "admission_source_id": int(row["admission_source_id"].iloc[0]),
            "time_in_hospital": int(row["time_in_hospital"].iloc[0]),
            "num_lab_procedures": int(row["num_lab_procedures"].iloc[0]),
            "num_procedures": int(row["num_procedures"].iloc[0]),
            "num_medications": int(row["num_medications"].iloc[0]),
            "number_outpatient": int(row["number_outpatient"].iloc[0]),
            "number_emergency": int(row["number_emergency"].iloc[0]),
            "number_inpatient": int(row["number_inpatient"].iloc[0]),
            "number_diagnoses": int(row["number_diagnoses"].iloc[0]),
            "medical_specialty": str(row["medical_specialty"].iloc[0]) if pd.notna(row.get("medical_specialty", pd.Series([None])).iloc[0]) else None,
            "max_glu_serum": str(row["max_glu_serum"].iloc[0]),
            "A1Cresult": str(row["A1Cresult"].iloc[0]),
            "diag_1": str(row["diag_1"].iloc[0]) if "diag_1" in row.columns and pd.notna(row["diag_1"].iloc[0]) else None,
            "diag_2": str(row["diag_2"].iloc[0]) if "diag_2" in row.columns and pd.notna(row["diag_2"].iloc[0]) else None,
            "diag_3": str(row["diag_3"].iloc[0]) if "diag_3" in row.columns and pd.notna(row["diag_3"].iloc[0]) else None,
            "metformin": str(row["metformin"].iloc[0]),
            "repaglinide": "No", "nateglinide": "No", "chlorpropamide": "No",
            "glimepiride": "No", "acetohexamide": "No", "glipizide": "No",
            "glyburide": "No", "tolbutamide": "No", "pioglitazone": "No",
            "rosiglitazone": "No", "acarbose": "No", "miglitol": "No",
            "troglitazone": "No", "tolazamide": "No",
            "insulin": str(row["insulin"].iloc[0]),
            "glyburide-metformin": "No", "glipizide-metformin": "No",
            "glimepiride-pioglitazone": "No", "metformin-rosiglitazone": "No",
            "metformin-pioglitazone": "No",
            "change": str(row["change"].iloc[0]),
            "diabetesMed": str(row["diabetesMed"].iloc[0]),
        }
        request = PredictRequest.model_validate(payload)
        api_df = request.to_dataframe()
        api_prob = pipeline.predict_proba(api_df)[:, 1][0]

        assert abs(api_prob - direct_prob) < 1e-6, (
            f"Parity failed: direct={direct_prob:.6f}, via pydantic={api_prob:.6f}"
        )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_same_seed_same_predictions(self):
        """Training twice with the same seed on same data yields identical probabilities."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import Pipeline

        df = _make_fixture_df(60)
        for col in ["medical_specialty", "race"]:
            df[col] = df[col].fillna("unknown")
        y = (df["readmitted"] == "<30").astype(int)
        X = df.drop(columns=["readmitted", "encounter_id", "patient_nbr"])

        def _train():
            set_seeds(42)
            preproc = build_preprocessing_pipeline(DATA_CONFIG)
            clf = HistGradientBoostingClassifier(**MODEL_CONFIG["model_params"])
            p = Pipeline([("preprocess", preproc), ("classifier", clf)])
            p.fit(X, y)
            return p.predict_proba(X)[:, 1]

        probs1 = _train()
        probs2 = _train()
        np.testing.assert_array_equal(probs1, probs2)


# ---------------------------------------------------------------------------
# Artifact round-trip
# ---------------------------------------------------------------------------

class TestArtifactRoundTrip:
    def test_save_load_produces_identical_predictions(
        self, trained_pipeline_and_data, tmp_path
    ):
        """Saving a pipeline with save_artifact and loading with load_artifact
        must yield identical predict_proba output on the same input."""
        pipeline, X, _ = trained_pipeline_and_data

        before_probs = pipeline.predict_proba(X)[:, 1]

        save_artifact(
            pipeline=pipeline,
            metrics={"overall": {"roc_auc": 0.7}, "sliced": {}},
            data_hash="abc123",
            feature_cols=list(X.columns),
            model_cfg=MODEL_CONFIG,
            train_cfg=TRAIN_CONFIG,
            artifact_dir=str(tmp_path),
            drop_cols=DATA_CONFIG["drop_cols"],
        )

        artifact = load_artifact(artifact_dir=str(tmp_path), version="v_test")
        after_probs = artifact["pipeline"].predict_proba(X)[:, 1]

        np.testing.assert_array_almost_equal(before_probs, after_probs, decimal=6)

    def test_metadata_json_has_required_keys(self, trained_pipeline_and_data, tmp_path):
        pipeline, X, _ = trained_pipeline_and_data
        save_artifact(
            pipeline=pipeline,
            metrics={"overall": {}, "sliced": {}},
            data_hash="abc123",
            feature_cols=list(X.columns),
            model_cfg=MODEL_CONFIG,
            train_cfg=TRAIN_CONFIG,
            artifact_dir=str(tmp_path),
        )
        meta_path = tmp_path / "v_test" / "metadata.json"
        assert meta_path.exists()
        with open(meta_path) as f:
            meta = json.load(f)
        for key in ["model_version", "threshold", "feature_cols", "training_timestamp",
                    "git_sha", "data_hash", "sklearn_version"]:
            assert key in meta, f"Missing key in metadata.json: {key}"


# ---------------------------------------------------------------------------
# Unknown category and missing field edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_unknown_race_does_not_crash(self, trained_pipeline_and_data):
        """Sending race='ZZZ' at inference time must not raise; OHE ignores it."""
        pipeline, X, _ = trained_pipeline_and_data
        row = X.iloc[[0]].copy()
        row["race"] = "ZZZ_NOVEL_CATEGORY"
        prob = pipeline.predict_proba(row)[:, 1][0]
        assert 0.0 <= prob <= 1.0

    def test_null_diag_codes_handled(self, trained_pipeline_and_data):
        """None/NaN diag codes should map to 'Other' group and not crash."""
        pipeline, X, _ = trained_pipeline_and_data
        row = X.iloc[[0]].copy()
        if "diag_1" in row.columns:
            row["diag_1"] = None
        prob = pipeline.predict_proba(row)[:, 1][0]
        assert 0.0 <= prob <= 1.0
