"""Software-behavior tests: Pydantic schema validation."""

import pytest
from pydantic import ValidationError

from src.data.schema import PredictRequest, PredictResponse


VALID_PAYLOAD = {
    "race": "Caucasian",
    "gender": "Male",
    "age": "[50-60)",
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 3,
    "num_lab_procedures": 40,
    "num_procedures": 1,
    "num_medications": 15,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 0,
    "number_diagnoses": 9,
    "medical_specialty": None,
    "max_glu_serum": "None",
    "A1Cresult": "None",
    "diag_1": "250.01",
    "diag_2": "401",
    "diag_3": None,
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
}


def test_valid_payload_parses():
    req = PredictRequest.model_validate(VALID_PAYLOAD)
    assert req.gender == "Male"
    assert req.age == "[50-60)"
    assert req.metformin == "Steady"


def test_to_dataframe_has_correct_columns():
    req = PredictRequest.model_validate(VALID_PAYLOAD)
    df = req.to_dataframe()
    assert len(df) == 1
    # Hyphenated column names should be present (using aliases)
    assert "glyburide-metformin" in df.columns
    assert "glipizide-metformin" in df.columns


def test_missing_required_field_raises():
    bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "gender"}
    with pytest.raises(ValidationError) as exc_info:
        PredictRequest.model_validate(bad)
    assert "gender" in str(exc_info.value)


def test_wrong_type_raises():
    bad = {**VALID_PAYLOAD, "time_in_hospital": "three"}
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(bad)


def test_out_of_range_numeric_raises():
    # time_in_hospital must be in [1, 14]
    bad = {**VALID_PAYLOAD, "time_in_hospital": 100}
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(bad)


def test_invalid_gender_raises():
    bad = {**VALID_PAYLOAD, "gender": "Unknown/Invalid"}
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(bad)


def test_invalid_age_bucket_raises():
    bad = {**VALID_PAYLOAD, "age": "50-60"}
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(bad)


def test_none_race_is_accepted():
    payload = {**VALID_PAYLOAD, "race": None}
    req = PredictRequest.model_validate(payload)
    assert req.race is None


def test_none_medical_specialty_is_accepted():
    payload = {**VALID_PAYLOAD, "medical_specialty": None}
    req = PredictRequest.model_validate(payload)
    assert req.medical_specialty is None


def test_predict_response_schema():
    resp = PredictResponse(
        prediction=0,
        probability=0.08,
        model_version="v0.1.0",
        threshold=0.15,
    )
    assert resp.prediction == 0
    assert 0.0 <= resp.probability <= 1.0
