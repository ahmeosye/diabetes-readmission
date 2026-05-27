"""FastAPI application entry point.

Start with:
    MODEL_VERSION=v0.1.0 uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

# Make src importable when running from repo root without `pip install -e .`
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.routes import router
from src.service.predict import load_model, validate_schema_parity


ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")
MODEL_VERSION = os.environ.get("MODEL_VERSION", None)


def _schema_field_names() -> list[str]:
    """Extract field names (using aliases for hyphenated cols) from PredictRequest."""
    from src.data.schema import PredictRequest

    names = []
    for field_name, field_info in PredictRequest.model_fields.items():
        alias = field_info.alias
        names.append(alias if alias else field_name)
    return names


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model artifact once at startup; release at shutdown.

    Loading once at startup (not per-request) is the primary latency lever:
    joblib.load() on a ~1MB scikit-learn pipeline takes ~50–200 ms; we pay
    that cost once rather than on every request.

    Also runs a schema parity check: if the pydantic model's field names
    disagree with the artifact's feature_cols, startup fails loudly so the
    mismatch is caught before any request is served.
    """
    app.state.model_ready = False
    try:
        artifact = load_model(artifact_dir=ARTIFACT_DIR, version=MODEL_VERSION)

        # Schema parity: pydantic fields must match artifact's feature_cols
        schema_fields = _schema_field_names()
        validate_schema_parity(artifact, schema_fields)

        app.state.artifact = artifact
        app.state.model_ready = True
        version = artifact["metadata"].get("model_version", "unknown")
        print(f"Model loaded: version={version}, threshold={artifact['threshold']}")
        print(f"Schema parity: OK ({len(schema_fields)} fields checked)")
    except FileNotFoundError as exc:
        print(f"WARNING: Could not load model artifact: {exc}")
        print("  /readyz will return 503 until artifact is available.")
        app.state.artifact = None
    except ValueError as exc:
        # Schema mismatch — fail hard so this is caught immediately
        print(f"FATAL: Schema parity check failed:\n{exc}")
        raise SystemExit(1) from exc

    yield

    # Shutdown: nothing to release (joblib objects are in-memory)
    app.state.model_ready = False


app = FastAPI(
    title="Diabetes Readmission Prediction API",
    description=(
        "Binary classifier predicting 30-day hospital readmission for diabetic patients. "
        "NOT for clinical decision-making — demonstration only."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)
