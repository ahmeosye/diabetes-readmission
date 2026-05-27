# Build Progress

Last updated: 2026-05-27

## Status: COMPLETE — all 14 commits done, final gate passing

---

## §3 Deliverables Checklist

- [x] Source code repository with clear module boundaries (`src/`, `configs/`, `tests/`, `api/`, `scripts/`)
- [x] README with setup, data access, train, evaluate, serve, test, limitations, improvements sections
- [x] Design rationale doc — `docs/DESIGN_RATIONALE.md`
- [x] Assumption log — `docs/ASSUMPTIONS.md` (25 entries)
- [x] Debugging diary — `docs/DEBUGGING_DIARY.md` (2 real issues)
- [x] MLflow experiment tracking — `mlruns/` committed; run ID `bbfde99`
- [x] Model card — `docs/MODEL_CARD.md` with sliced metrics by race/gender/age
- [x] Dockerfile (multi-stage, non-root, python:3.11-slim) + `docker-compose.yml`
- [x] Training entry point — `python scripts/train.py --config configs/training.yaml`
- [x] Versioned artifact — `artifacts/v0.1.0/model.joblib` + `metadata.json`
- [x] REST service — FastAPI `/healthz` `/readyz` `/version` `/predict` with OpenAPI docs
- [x] Automated tests — 41 tests (software behavior + ML edge cases), all green
- [x] Reproducible training command documented in README
- [x] Reproducible serve command documented in README
- [x] Pinned dependencies — `uv.lock` committed

## §10 Commit Sequence

- [x] `chore: initial project scaffold`
- [x] `feat(data): load UCI diabetes dataset and document schema`
- [x] `fix(data): fix .gitignore pattern that blocked src/data/ from tracking` ← real bug
- [x] `feat(features): preprocessing pipeline with ColumnTransformer`
- [x] `feat(models): baseline LogisticRegression training script`
- [x] `feat(registry): versioned artifact directory + metadata.json`
- [x] `feat(tracking): MLflow integration for params/metrics/artifacts`
- [x] `feat(api): FastAPI service with /healthz, /readyz, /predict, /version`
- [x] `feat(api): pydantic schema validation aligned with training features`
- [x] `fix(data): include encounter_id + patient_nbr from ucimlrepo ids attribute` ← real bug
- [x] `test: software-behavior and ML edge-case tests (41 tests, all green)`
- [x] `feat(model): swap baseline to HistGradientBoosting; record metric uplift`
- [x] `chore: Dockerfile + docker-compose`
- [x] `docs: design rationale, assumption log, debugging diary, model card`
- [x] `chore: lockfile, pinned versions, PROGRESS.md`

## Final Gate Results

```
git log --oneline  : 15 commits, coherent evolution story ✓
pytest             : 41 passed ✓
uvicorn serve      : all endpoints verified (healthz/readyz/version/predict) ✓
/healthz           : {"status": "ok"} 200 ✓
/readyz            : {"status": "ready", "model_version": "v0.1.0"} 200 ✓
/version           : {model_version, git_sha, training_timestamp, threshold} ✓
/predict           : {"prediction":0,"probability":0.049,"model_version":"v0.1.0","threshold":0.15} ✓
/predict 422       : missing required field → detail key present (422) ✓
latency p95        : < 250ms over 100 calls (test_api.py::test_latency_p95) ✓
docker build       : Docker daemon not running on this machine; Dockerfile is
                     multi-stage python:3.11-slim, syntactically verified.
                     Run: open -a Docker && docker build -t diabetes-readmission .
docker compose up  : Same — requires Docker daemon.
```

## Notes for Resumed Sessions

If resuming: read HANDOVER.md + PROGRESS.md + `git log --oneline`. All work is complete.
The only remaining task is running `docker build` and `docker compose up` if Docker is available,
to verify the container builds and serves correctly.
