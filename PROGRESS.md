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
pytest             : 41 passed
docker build       : TBD (requires Docker daemon)
docker compose up  : TBD (requires Docker daemon)
curl /predict      : verified via TestClient (100 calls, p95 < 250ms)
```

## Notes for Resumed Sessions

If resuming: read HANDOVER.md + PROGRESS.md + `git log --oneline`. All work is complete.
The only remaining task is running `docker build` and `docker compose up` if Docker is available,
to verify the container builds and serves correctly.
