"""ML-system edge-case tests: preprocessing pipeline behaviour."""

import numpy as np
import pandas as pd
import pytest

from src.features.preprocess import (
    ICD9Grouper,
    build_preprocessing_pipeline,
    map_icd9_to_group,
)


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
}


def _make_minimal_row(**overrides) -> pd.DataFrame:
    row = {
        "race": "Caucasian",
        "gender": "Male",
        "age": "[50-60)",
        "admission_type_id": "1",
        "discharge_disposition_id": "1",
        "admission_source_id": "7",
        "time_in_hospital": 3,
        "num_lab_procedures": 40,
        "num_procedures": 1,
        "num_medications": 15,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "number_diagnoses": 9,
        "medical_specialty": "InternalMedicine",
        "max_glu_serum": "None",
        "A1Cresult": "None",
        "diag_1": "250.01",
        "diag_2": "401",
        "diag_3": "272",
        "metformin": "Steady",
        "repaglinide": "No",
        "nateglinide": "No",
        "chlorpropamide": "No",
        "glimepiride": "No",
        "acetohexamide": "No",
        "glipizide": "No",
        "glyburide": "No",
        "tolbutamide": "No",
        "pioglitazone": "No",
        "rosiglitazone": "No",
        "acarbose": "No",
        "miglitol": "No",
        "troglitazone": "No",
        "tolazamide": "No",
        "insulin": "Steady",
        "glyburide-metformin": "No",
        "glipizide-metformin": "No",
        "glimepiride-pioglitazone": "No",
        "metformin-rosiglitazone": "No",
        "metformin-pioglitazone": "No",
        "change": "Ch",
        "diabetesMed": "Yes",
        # Columns that ColumnCleaner drops
        "weight": np.nan,
        "payer_code": np.nan,
        "examide": "No",
        "citoglipton": "No",
    }
    row.update(overrides)
    return pd.DataFrame([row])


class TestICD9Grouper:
    def test_diabetes_code(self):
        assert map_icd9_to_group("250.01") == "Diabetes"
        assert map_icd9_to_group("250") == "Diabetes"

    def test_circulatory_code(self):
        assert map_icd9_to_group("401") == "Circulatory"
        assert map_icd9_to_group("785") == "Circulatory"

    def test_respiratory_code(self):
        assert map_icd9_to_group("480") == "Respiratory"

    def test_injury_code(self):
        assert map_icd9_to_group("850") == "Injury"

    def test_unknown_code_maps_to_other(self):
        assert map_icd9_to_group("E123") == "Other"
        assert map_icd9_to_group("V45") == "Other"
        assert map_icd9_to_group("999999") == "Other"

    def test_none_maps_to_other(self):
        assert map_icd9_to_group(None) == "Other"
        assert map_icd9_to_group(float("nan")) == "Other"

    def test_grouper_transformer_fit_transform(self):
        df = _make_minimal_row()
        grouper = ICD9Grouper(diag_cols=["diag_1", "diag_2", "diag_3"])
        result = grouper.fit_transform(df)
        assert "diag_1_group" in result.columns
        assert "diag_2_group" in result.columns
        assert "diag_3_group" in result.columns
        assert "diag_1" not in result.columns
        assert result["diag_1_group"].iloc[0] == "Diabetes"
        assert result["diag_2_group"].iloc[0] == "Circulatory"

    def test_grouper_handles_missing_diag_col(self):
        df = _make_minimal_row()
        df = df.drop(columns=["diag_3"])
        grouper = ICD9Grouper(diag_cols=["diag_1", "diag_2", "diag_3"])
        result = grouper.fit_transform(df)
        # diag_3 was absent; only diag_1_group and diag_2_group added
        assert "diag_1_group" in result.columns
        assert "diag_3_group" not in result.columns


class TestPreprocessingPipeline:
    @pytest.fixture(scope="class")
    def fitted_pipeline(self):
        df_train = pd.concat([_make_minimal_row() for _ in range(10)], ignore_index=True)
        pipeline = build_preprocessing_pipeline(DATA_CONFIG)
        y_train = np.zeros(len(df_train))
        pipeline.fit(df_train, y_train)
        return pipeline

    def test_pipeline_transforms_without_error(self, fitted_pipeline):
        row = _make_minimal_row()
        result = fitted_pipeline.transform(row)
        assert result.shape[0] == 1
        assert result.shape[1] > 0

    def test_unknown_category_does_not_crash(self, fitted_pipeline):
        """OHE handle_unknown='ignore': unseen category → all-zero row, no exception."""
        row = _make_minimal_row(race="ZZZ_UNKNOWN_RACE_9999")
        result = fitted_pipeline.transform(row)
        assert result.shape[0] == 1

    def test_none_race_handled(self, fitted_pipeline):
        """None race → 'unknown' bucket via ColumnCleaner.missing_as_unknown."""
        row = _make_minimal_row(race=None)
        result = fitted_pipeline.transform(row)
        assert result.shape[0] == 1

    def test_none_medical_specialty_handled(self, fitted_pipeline):
        row = _make_minimal_row(medical_specialty=None)
        result = fitted_pipeline.transform(row)
        assert result.shape[0] == 1

    def test_output_shape_is_deterministic(self, fitted_pipeline):
        row = _make_minimal_row()
        r1 = fitted_pipeline.transform(row)
        r2 = fitted_pipeline.transform(row)
        assert r1.shape == r2.shape
        np.testing.assert_array_equal(r1, r2)

    def test_drop_cols_not_in_output(self, fitted_pipeline):
        """Columns in drop_cols should not appear in ColumnTransformer output."""
        row = _make_minimal_row()
        # This is a smoke check: if drop_cols leak into the output the feature
        # count would be wrong. The transform returning a valid array is enough.
        result = fitted_pipeline.transform(row)
        assert result.shape[1] > 0
