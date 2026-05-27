"""Pydantic v2 request schema for the /predict endpoint.

This schema mirrors the training feature set exactly. It is validated at API
startup against the feature list in metadata.json; a mismatch causes the
service to refuse to start — catching schema drift before it reaches requests.

Design decision: we use a static pydantic model (not dynamic field generation)
for clarity and IDE support. The startup check ensures it stays in sync with
the trained artifact's feature list.
"""

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field


# Age buckets as they appear in the raw dataset
AgeBucket = Literal[
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
]

MedChange = Literal["No", "Steady", "Up", "Down"]
YesNo = Literal["Yes", "No"]
GlucoseSerum = Literal["None", "Norm", ">200", ">300"]
A1CResult = Literal["None", "Norm", ">7", ">8"]
Gender = Literal["Male", "Female"]


class PredictRequest(BaseModel):
    """Single-encounter inference request.

    All fields correspond to columns in the UCI diabetes dataset after
    the '?' → NaN replacement and cleaning steps in the training pipeline.
    Unknown categorical values at inference are handled by the preprocessor
    (OneHotEncoder with handle_unknown='ignore') and will not cause errors.
    """

    # Demographics
    race: Optional[str] = Field(None, description="Patient race; None treated as 'unknown'")
    gender: Gender
    age: AgeBucket

    # Admission metadata (integer IDs — kept as categoricals)
    admission_type_id: Annotated[int, Field(ge=1, le=8)]
    discharge_disposition_id: Annotated[int, Field(ge=1, le=29)]
    admission_source_id: Annotated[int, Field(ge=1, le=26)]

    # Stay / procedure counts
    time_in_hospital: Annotated[int, Field(ge=1, le=14)]
    num_lab_procedures: Annotated[int, Field(ge=0, le=132)]
    num_procedures: Annotated[int, Field(ge=0, le=6)]
    num_medications: Annotated[int, Field(ge=1, le=81)]
    number_outpatient: Annotated[int, Field(ge=0)]
    number_emergency: Annotated[int, Field(ge=0)]
    number_inpatient: Annotated[int, Field(ge=0)]
    number_diagnoses: Annotated[int, Field(ge=1, le=16)]

    # Clinical specialty — None maps to 'unknown'
    medical_specialty: Optional[str] = None

    # Lab results
    max_glu_serum: GlucoseSerum = "None"
    A1Cresult: A1CResult = "None"

    # ICD-9 diagnosis codes (strings; grouped into 9 categories by the pipeline)
    diag_1: Optional[str] = None
    diag_2: Optional[str] = None
    diag_3: Optional[str] = None

    # Medications (23 columns — each No/Steady/Up/Down)
    metformin: MedChange = "No"
    repaglinide: MedChange = "No"
    nateglinide: MedChange = "No"
    chlorpropamide: MedChange = "No"
    glimepiride: MedChange = "No"
    acetohexamide: MedChange = "No"
    glipizide: MedChange = "No"
    glyburide: MedChange = "No"
    tolbutamide: MedChange = "No"
    pioglitazone: MedChange = "No"
    rosiglitazone: MedChange = "No"
    acarbose: MedChange = "No"
    miglitol: MedChange = "No"
    troglitazone: MedChange = "No"
    tolazamide: MedChange = "No"
    insulin: MedChange = "No"
    glyburide_metformin: MedChange = Field("No", alias="glyburide-metformin")
    glipizide_metformin: MedChange = Field("No", alias="glipizide-metformin")
    glimepiride_pioglitazone: MedChange = Field("No", alias="glimepiride-pioglitazone")
    metformin_rosiglitazone: MedChange = Field("No", alias="metformin-rosiglitazone")
    metformin_pioglitazone: MedChange = Field("No", alias="metformin-pioglitazone")

    # Summary flags
    change: Literal["Ch", "No"] = "No"
    diabetesMed: YesNo = "No"

    model_config = {"populate_by_name": True}

    def to_dataframe(self) -> "pd.DataFrame":
        """Convert to a single-row DataFrame matching training column names."""
        import pandas as pd

        row = self.model_dump(by_alias=True)
        # Restore hyphenated column names that pydantic aliased
        return pd.DataFrame([row])


class PredictResponse(BaseModel):
    prediction: int = Field(..., description="Binary prediction: 1 = readmitted within 30 days")
    probability: float = Field(..., description="Model probability for positive class")
    model_version: str
    threshold: float = Field(..., description="Decision threshold used for this prediction")
