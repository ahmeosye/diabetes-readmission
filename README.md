# Diabetes 30-Day Readmission Prediction Service

A binary classifier predicting whether a hospital encounter results in readmission within 30 days, built on the [UCI Diabetes 130-US Hospitals dataset (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008). Packaged as a reproducible training pipeline, versioned model artifact, and containerised REST inference service.

> **Disclaimer:** This is a demonstration system only. It is NOT intended for clinical decision-making.

---

## Project Overview

| | |
|---|---|
| **Dataset** | UCI Diabetes 130-US Hospitals (ID 296), ~100k encounters |
| **Target** | `readmitted == "<30"` → 1, else 0 (~11% positive) |
| **Model** | `HistGradientBoostingClassifier` (sklearn Pipeline) |
| **Tracking** | MLflow (local file backend) |
| **API** | FastAPI + Pydantic v2, OpenAPI docs at `/docs` |
| **Container** | python:3.11-slim, multi-stage, non-root |

---

## Setup

### Prerequisites
- Python 3.11
- [uv](https://docs.astral.sh/uv/) (dependency manager)
- Docker (for containerised serving)

### Install dependencies

```bash
# Clone the repo
git clone <repo-url>
cd diabetes-readmission

# Install with uv (uses pinned uv.lock)
uv sync

# Activate virtual environment
source .venv/bin/activate
```

---

## Data Access

The dataset is fetched from the UCI ML Repository via the `ucimlrepo` package (ID 296). Data is cached locally under `data/raw/` (gitignored).

```bash
python scripts/download_data.py
```

This creates:
- `data/raw/diabetic_data.csv` — the feature matrix
- `data/raw/IDs_mapping.csv` — ID-to-label mapping file

---

## Train

```bash
python scripts/train.py --config configs/training.yaml
```

This will:
1. Load and validate raw data
2. Apply preprocessing (missing-value handling, ICD-9 grouping, leakage filter)
3. Split by patient group (GroupShuffleSplit on `patient_nbr`)
4. Fit `HistGradientBoostingClassifier` inside a sklearn Pipeline
5. Evaluate on hold-out test set (AUROC, AUPRC, Brier score, sliced metrics)
6. Log run to MLflow (`./mlruns`)
7. Write versioned artifact to `artifacts/v0.1.0/`

Expected output:
```
=== Training Complete ===
Model version : v0.1.0
AUROC         : ~0.71
AUPRC         : ~0.34
Brier score   : ~0.09
Threshold     : 0.15
Artifact path : artifacts/v0.1.0/
```

### View experiment tracking

```bash
mlflow ui --backend-store-uri ./mlruns
# open http://localhost:5000
```

---

## Evaluate

Evaluation runs automatically at the end of training and is logged to MLflow. To re-evaluate a saved artifact:

```bash
python -c "
from src.registry.artifacts import load_artifact
from src.models.evaluate import evaluate_pipeline
import pandas as pd, yaml

cfg = yaml.safe_load(open('configs/training.yaml'))
artifact = load_artifact(cfg['artifact_dir'])
# load test data and evaluate
print('See training logs for metrics')
"
```

---

## Serve

### Local (without Docker)

```bash
# Ensure artifact exists (run training first)
MODEL_VERSION=v0.1.0 uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### With Docker

```bash
# Build (from repo root)
docker build -t diabetes-readmission:latest .

# Run
docker run -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts:ro \
  -e MODEL_VERSION=v0.1.0 \
  diabetes-readmission:latest
```

### With Docker Compose

```bash
docker compose up
```

The API is available at `http://localhost:8000`.
- OpenAPI docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/healthz`

---

## Test

```bash
# Run full test suite
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_api.py -v
```

Tests cover:
- Pydantic schema validation (valid, invalid, missing fields)
- API endpoints (`/healthz`, `/readyz`, `/version`, `/predict`)
- ML edge cases (unknown category, missing fields, training/inference parity, determinism)
- Artifact load/save round-trip

---

## Predict (Example)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/sample_request.json
```

Example response:
```json
{
  "prediction": 0,
  "probability": 0.087,
  "model_version": "v0.1.0",
  "threshold": 0.15
}
```

---

## Rollback

Each model version is a self-contained directory under `artifacts/`. To roll back:

```bash
MODEL_VERSION=v0.0.9 docker compose up
```

No redeployment of artifacts needed — just restart with a different version.

---

## Limitations

1. **Not for clinical use** — demonstration only; not validated in a clinical setting.
2. **Dataset shift** — trained on 1999–2008 US hospital data; modern clinical practice differs substantially.
3. **Class imbalance** — ~11% positive; threshold is set deliberately but a business cost ratio would be needed in production.
4. **Patient deduplication** — GroupShuffleSplit prevents leakage but sacrifices stratification; class balance across splits may vary slightly.
5. **Fairness** — sliced metrics (race, gender, age) show performance disparities. Removing sensitive features hides but doesn't fix this bias.
6. **Feature coverage** — weight (~97% missing) and payer_code (~40% missing) are dropped; they may be informative if reliably collected.

---

## Improvements (with more time)

1. **Calibration** — apply Platt scaling or isotonic regression; the raw probabilities may be poorly calibrated.
2. **Feature engineering** — aggregate medication change flags, number of diagnoses, prior visit count.
3. **Threshold tuning** — use a precision-recall curve with a business-defined cost ratio (cost of missed readmission vs. cost of intervention).
4. **MLflow Model Registry** — promote the local artifact scheme to a proper registry with staging/production stages.
5. **Async batch endpoint** — add `POST /predict/batch` for bulk inference workloads.
6. **Monitoring** — add data drift detection (e.g., Evidently) and prediction distribution tracking.
7. **CI/CD** — GitHub Actions pipeline: lint → test → build → push image → deploy.

---

## Repository Structure

```
.
├── README.md
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── Makefile
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   └── training.yaml
├── src/
│   ├── data/         # load + schema
│   ├── features/     # preprocessing pipeline
│   ├── models/       # train + evaluate
│   ├── registry/     # artifact save/load
│   └── service/      # inference wrapper
├── api/              # FastAPI app + routes
├── scripts/          # CLI entry points
├── tests/            # pytest suite + fixtures
└── docs/             # design rationale, assumptions, diary, model card
```
