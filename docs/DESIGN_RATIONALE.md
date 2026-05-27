# Design Rationale

This document covers the key architectural decisions made during development of the diabetes readmission prediction service. It is intended to give a reviewer the reasoning behind every significant choice without having to read the full codebase.

---

## 1. Repository Structure

```
src/          import-only library code; no scripts
api/          FastAPI application entry point + routes
scripts/      thin CLI wrappers (train.py, download_data.py)
configs/      YAML config files (data, model, training)
tests/        pytest suite + fixtures
docs/         design rationale, assumptions, debugging diary, model card
artifacts/    runtime output (gitignored)
mlruns/       MLflow experiment tracking (committed as tracking evidence)
```

**Why this layout:**

- `src/` is import-only — no executable scripts live there. This makes it a clean library boundary. Anything in `src/` can be imported by `api/`, `scripts/`, or `tests/` without circular dependencies.
- `configs/` is separate from code — config changes (e.g. changing the threshold) do not require touching source files. The training script and API load configs at runtime.
- `scripts/` are thin wrappers with no business logic. `scripts/train.py` calls `src.models.train.train()` and `src.registry.artifacts.save_artifact()`. If the logic moves (e.g. to a Luigi/Prefect pipeline), the script changes but the library code does not.
- `api/` is separate from `src/service/` — `api/main.py` and `api/routes.py` handle HTTP concerns; `src/service/predict.py` handles inference logic. The API layer could be swapped to gRPC without touching the inference logic.

---

## 2. Preprocessing Architecture

The entire preprocessing graph is a scikit-learn `Pipeline(ColumnTransformer)` that is serialised with the model. This is the central training/inference parity guarantee.

**Flow:**
```
Raw DataFrame (from API or training split)
  → ColumnCleaner      (drop weight/payer_code/examide/citoglipton; fill NaN → 'unknown')
  → ICD9Grouper        (diag_1/2/3 ICD-9 codes → 9 clinical categories)
  → ColumnTransformer  (StandardScaler for numerics; OHE for categoricals)
  → HistGradientBoostingClassifier
```

**Why a custom `ICD9Grouper` sklearn transformer instead of a preprocessing function:**

The grouping logic must be serialised alongside the model. If it lived as a standalone function in the API route handler, any change to the grouping would require retraining *and* redeploying the API independently — a silent parity break. As a `BaseEstimator` subclass, it is part of `model.joblib` and cannot drift from the trained artifact.

**Why `OneHotEncoder(handle_unknown='ignore')`:**

New categorical values at inference time (e.g. a previously unseen ICD-9 group, or a new medical specialty) produce all-zero rows in the OHE output rather than raising an exception. This is the correct behaviour for a deployed service: return a prediction with reduced signal rather than a 500 error. Tested explicitly in `test_preprocess.py`.

**Why `remainder='drop'` in ColumnTransformer:**

Any column not in `numeric_cols` or `categorical_cols` is silently dropped. This means the pipeline is robust to extra columns being passed at inference time (e.g. if the API gains a new optional field before retraining).

---

## 3. Artifact Strategy

Each model version is a self-contained directory:

```
artifacts/
  v0.1.0/
    model.joblib      # full Pipeline (preprocess + classifier)
    metadata.json     # version, timestamps, git SHA, data hash, metrics, feature list
```

**Why a directory-per-version scheme instead of MLflow Model Registry:**

MLflow Model Registry requires a running MLflow server in production. For this exercise, the local file scheme is simpler, fully reproducible from a clean clone, and doesn't add an infrastructure dependency. In production I would use MLflow Model Registry (or cloud equivalents: AWS Model Registry, Vertex AI Model Registry, Azure ML) with staging/production promotion workflows.

**Rollback story:**

Because each version is a self-contained directory, rollback is:

```bash
MODEL_VERSION=v0.0.9 docker compose up
```

No artifact migration, no database change — just restart the service with a different environment variable pointing to a different directory. The `load_artifact()` function reads `MODEL_VERSION` from the environment at startup.

**`metadata.json` contents:**

| Field | Purpose |
|---|---|
| `model_version` | Semver-ish version string |
| `training_timestamp` | UTC ISO-8601 timestamp |
| `git_sha` | Short SHA of HEAD at training time |
| `data_hash` | MD5 of the training DataFrame (reproducibility check) |
| `threshold` | Decision threshold used (not just 0.5) |
| `feature_cols` | Effective feature columns (after drop_cols filtered out) |
| `metrics.overall` | AUROC, AUPRC, Brier, precision, recall at threshold |
| `sliced_metrics` | Per-group metrics by race, gender, age |
| `sklearn_version` | Version used for training (loaded artifact compatibility) |
| `model_params` | Classifier hyperparameters as trained |

---

## 4. API Design

**Framework choice: FastAPI**

FastAPI gives automatic OpenAPI documentation at `/docs`, pydantic v2 schema validation for free, async-capable request handling, and a well-understood deployment model with uvicorn. The alternative (Flask) requires separate schema validation and lacks built-in OpenAPI generation.

**One-time model load via `lifespan`:**

The artifact is loaded once at startup in the FastAPI `lifespan` context manager. `joblib.load()` on a ~200KB scikit-learn pipeline takes ~50–200ms — paying that cost per-request would add measurable latency. The loaded pipeline is stored in `app.state.artifact` and is read (not written) during each request, making it safe for concurrent requests without locking.

**Schema parity check:**

At startup, `_schema_field_names()` extracts field names (using aliases for hyphenated columns) from `PredictRequest`, and `validate_schema_parity()` compares them against `metadata.json`'s `feature_cols`. If there is a mismatch, the service raises `SystemExit(1)` before serving any request. This catches:
- A developer updating the pydantic model without retraining
- A retraining run that added or removed features without updating the schema

**Endpoint design:**

| Endpoint | Purpose | Design choice |
|---|---|---|
| `GET /healthz` | Liveness | Always 200 if process is alive |
| `GET /readyz` | Readiness | 503 until model is loaded (Kubernetes-compatible) |
| `GET /version` | Observability | Returns metadata.json version/SHA/timestamp |
| `POST /predict` | Inference | Pydantic validation → pipeline → response |

**Request/response schema:**

The pydantic `PredictRequest` uses:
- `Literal` types for categorical fields with fixed value sets (gender, age buckets, medication change values)
- `Optional[str]` for race, medical_specialty, diag_1/2/3 (can be None; handled gracefully)
- `Annotated[int, Field(ge=..., le=...)]` for bounded numeric fields
- Aliases (e.g. `glyburide_metformin` with alias `glyburide-metformin`) to handle hyphenated CSV column names in JSON

---

## 5. Patient-Level Splitting

`GroupShuffleSplit` on `patient_nbr` is used for all data splits. The same patient never appears in both train and test sets. The trade-off: we sacrifice stratification on `y` for group integrity. In a dataset where ~70k unique patients generate ~100k rows, a naive random row-split would leak patient-level information (lab values, comorbidities, medication patterns) from train into test, inflating test performance by an unknown amount. Group-aware splitting is the correct answer for any clinical dataset with repeated patient encounters.

Implementation: two-stage split.
1. Split off test set (`GroupShuffleSplit(test_size=0.15)`)
2. Split val from the remainder (`GroupShuffleSplit(test_size=val/(1-test))`)

This avoids the bias in a single 3-way GroupShuffleSplit (which doesn't exist natively in sklearn).

---

## 6. Experiment Tracking vs. Deployment Registry

MLflow is used for tracking only. Each training run logs:
- Parameters (model type, hyperparams, split sizes, threshold, seed)
- Metrics (AUROC, AUPRC, Brier, precision, recall, confusion matrix)
- Sliced metrics as a JSON artifact
- The feature list as a JSON artifact
- The fitted sklearn pipeline as an MLflow model artifact

The local file-based artifact registry (`artifacts/<version>/`) is the deployment mechanism. The two systems are intentionally decoupled: tracking data lives in `mlruns/` (committed for this exercise); deployment artifacts live in `artifacts/` (gitignored, recreated by `scripts/train.py`).

In production: MLflow Model Registry would replace the local directory scheme, with the API loading models from the registry rather than a local path. The `load_artifact()` function would be updated to call `mlflow.sklearn.load_model()` instead of `joblib.load()`.

---

## 7. Scope Discipline

Target effort is 6–8 hours of a senior engineer. Things intentionally NOT done:
- Hyperparameter search (grid search, Optuna, etc.)
- Feature engineering beyond ICD-9 grouping
- Model calibration (Platt scaling)
- SMOTE or other oversampling
- Async batch endpoint
- Production-grade monitoring (Evidently, Prometheus)
- GitHub Actions CI/CD pipeline

These are documented as "Improvements" in the README. The time saved was spent on tests, documentation, and getting every README command to run cleanly in a fresh environment.

---

## 8. What I Would Do Differently With More Time

1. **Calibration.** Apply isotonic regression or Platt scaling post-training. The raw probabilities from a gradient boosted tree are typically overconfident; calibration matters for threshold setting.

2. **Threshold decision.** Use a business-defined cost matrix to set the threshold rather than visual inspection of the PR curve. The cost of a missed readmission (30-day penalty, patient harm) vs. the cost of an intervention (care coordinator visit) should drive this.

3. **MLflow Model Registry.** Replace the local directory scheme with a proper registry supporting staging/production promotion, model aliases, and audit trails.

4. **CI/CD.** GitHub Actions: `lint → test → docker build → push → deploy`. The Dockerfile is multi-stage and production-ready; what's missing is the automation.

5. **Fairness analysis.** The sliced metrics in the model card show performance disparities by race and age. A proper fairness intervention (reweighting, post-processing, adversarial debiasing) with explicit fairness criteria would be the next step before any production deployment.

6. **Schema versioning.** The current schema parity check is binary (match or fail). A production system would need graceful backward compatibility handling when adding optional fields.
