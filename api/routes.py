"""FastAPI route handlers for the diabetes readmission prediction service."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from src.data.schema import PredictRequest, PredictResponse
from src.service.predict import predict_single

router = APIRouter()


@router.get("/healthz", summary="Liveness probe")
async def healthz():
    """Liveness probe — always returns 200 if the process is running."""
    return {"status": "ok"}


@router.get("/readyz", summary="Readiness probe")
async def readyz(request: Request):
    """Readiness probe — returns 200 only after the model has loaded.

    Different from /healthz: /readyz fails during startup before the model
    is ready, so orchestrators can hold traffic until the model is loaded.
    """
    app_state = request.app.state
    if not getattr(app_state, "model_ready", False):
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return {"status": "ready", "model_version": app_state.artifact["metadata"]["model_version"]}


@router.get("/version", summary="Model version info")
async def version(request: Request):
    """Return model version, git SHA, and training timestamp from metadata.json."""
    app_state = request.app.state
    if not getattr(app_state, "model_ready", False):
        raise HTTPException(status_code=503, detail="Model not loaded")
    meta = app_state.artifact["metadata"]
    return {
        "model_version": meta.get("model_version"),
        "git_sha": meta.get("git_sha"),
        "training_timestamp": meta.get("training_timestamp"),
        "model_type": meta.get("model_type"),
        "threshold": meta.get("threshold"),
    }


@router.post("/predict", response_model=PredictResponse, summary="Single-record inference")
async def predict(request: Request, payload: PredictRequest):
    """Run inference on a single hospital encounter.

    The pydantic model validates the request; unknown categorical values are
    handled gracefully by the OneHotEncoder(handle_unknown='ignore') in the
    preprocessing pipeline. Out-of-range numerics are rejected with 422.
    """
    app_state = request.app.state
    if not getattr(app_state, "model_ready", False):
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Convert request to DataFrame (single row, training column names)
    row_df = payload.to_dataframe()

    result = predict_single(app_state.artifact, row_df)
    return PredictResponse(**result)
