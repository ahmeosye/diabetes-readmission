# Assumptions

A numbered list of every material decision made during development that is not derivable from the code alone. Each entry includes the reasoning so the choice can be revisited.

---

## Data

1. **Dataset source.** Used the UCI Diabetes 130-US Hospitals dataset (ID 296) fetched via `ucimlrepo` (Python package). All cleaning is performed inside the production sklearn Pipeline so the same code path runs at training and inference time. No pre-cleaned derivative datasets were used.

2. **Target definition.** `y = (readmitted == "<30").astype(int)`. The original column has three values (`<30`, `>30`, `NO`); the latter two collapse to 0. This captures the clinically meaningful outcome (readmission within 30 days triggering Medicare/Medicaid penalties). Documented in README, model card, and this file.

3. **Leakage filter — discharge dispositions.** Rows with `discharge_disposition_id ∈ {11, 13, 14, 19, 20, 21}` (expired, hospice) are dropped before any modelling. 30-day readmission is undefined for deceased patients; including them would introduce label leakage. Approximately 2,423 rows (~2.4%) were dropped.

4. **Patient-level train/test split.** `GroupShuffleSplit` on `patient_nbr` was used for all splits. The same patient never appears in both train and test. We sacrifice stratification on `y` for group integrity — the standard trade-off. A naive random row-split would inflate test performance by leaking patient-level information across splits. Split sizes: 70/15/15.

5. **Identifier columns.** `encounter_id` and `patient_nbr` are used for the split, then dropped before model fitting. They are not features — they are identifiers with no clinical predictive meaning.

6. **ucimlrepo splits identifiers from features.** The `ucimlrepo` package places `encounter_id` and `patient_nbr` in `dataset.data.ids`, not `dataset.data.features`. The download script explicitly concatenates `[ids, features, target]` to recover these columns. This was a real bug caught during development (see Debugging Diary entry 1).

---

## Features

7. **Columns dropped entirely.** `weight` (~97% missing) and `payer_code` (~40% missing) are dropped — too sparse to be useful at baseline. `examide` and `citoglipton` are constant across all rows (no signal). These are dropped inside the `ColumnCleaner` sklearn transformer so the decision is encapsulated in the serialised Pipeline.

8. **Columns with informative missingness.** `medical_specialty` (~49% missing) and `race` (~2% missing) have `NaN` filled with the string `"unknown"` before encoding. Missingness here is likely informative (e.g. no specialty recorded for some encounter types). Imputing a mode or dropping rows would lose this signal.

9. **ICD-9 grouping.** `diag_1`, `diag_2`, `diag_3` have ~700+ unique values each. These are grouped into 9 clinical categories per the Strack et al. 2014 paper (the original dataset paper): Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, Other. Implemented as `ICD9Grouper`, a custom sklearn `BaseEstimator` subclass, so it is serialised inside the Pipeline and runs at inference time without reimplementation.

10. **Medication columns.** The 23 individual medication columns (`metformin`, `repaglinide`, etc.) are kept as-is (each is a small categorical: `No`/`Steady`/`Up`/`Down`). No collapsing at baseline — let the model decide their relevance.

11. **Sensitive features retained.** `race`, `gender`, and `age` are kept as features and sliced metrics are reported in the model card. Removing them would hide bias, not remove it. The defensible production position: fairness analysis requires the data; removal requires explicit legal/clinical sign-off. `gender`'s 3 rows of `"Unknown/Invalid"` are dropped (not enough to train on or impute).

12. **`age` encoding.** Pre-binned into 10-year buckets in the raw data (`[0-10)`, `[10-20)`, etc.) — treated as an ordinal categorical (standard OHE for baseline simplicity; an ordinal encoder would be slightly better but adds complexity without scope justification).

---

## Model

13. **Model choice.** `HistGradientBoostingClassifier` (scikit-learn). Reasons: (a) handles missing numeric values natively without imputation, (b) competitive on tabular data, (c) CPU-friendly, (d) well-understood and auditable. A `LogisticRegression` baseline was run first (AUROC 0.647, AUPRC 0.205); HGB achieved AUROC 0.685, AUPRC 0.244 with no hyperparameter tuning.

14. **No hyperparameter tuning.** The brief explicitly says this is not a Kaggle exercise. Tuning time was allocated to tests and documentation instead. Model params are defaults with minor conservatism (max_depth=6, min_samples_leaf=20).

15. **Decision threshold.** Set to 0.15 (vs default 0.5). With ~11% positive prior, the default threshold produces very low recall. 0.15 was chosen by visual inspection of the precision-recall curve to roughly balance precision and recall at a point that might make sense for a screening task. In production this would be tuned to a business cost ratio (cost of missed readmission vs. cost of intervention).

16. **No oversampling.** The 11% positive rate is imbalanced but not extreme. PR-AUC is reported alongside ROC-AUC to give a more honest picture. SMOTE or class-weighting would be next iterations.

---

## Artifact & Registry

17. **Local file-based artifact registry.** Each model version is a self-contained directory under `artifacts/<version>/` containing `model.joblib` and `metadata.json`. MLflow is used for experiment tracking only — it is not the deployment registry. Rollback = set `MODEL_VERSION` env var to a previous directory and restart the service. In production I would use MLflow Model Registry (or equivalently, a cloud artifact store with staging/production promotion).

18. **joblib serialisation.** The full sklearn `Pipeline` (preprocessing + model) is serialised as a single `model.joblib` file using `joblib.dump(compress=3)`. No separate `preprocessor.joblib` — the preprocessor is an internal Pipeline step and does not need to be loaded separately. This is the training/inference parity mechanism: the same fitted transformer runs at both training evaluation and API inference time.

19. **Versioning scheme.** Semver-ish (`v0.1.0`) stored in `metadata.json` and exposed at `GET /version`. Separate from git tags. The artifact directory name IS the version.

---

## API

20. **FastAPI + pydantic v2.** FastAPI for automatic OpenAPI docs at `/docs`, async-capable, well-known. Pydantic v2 for schema validation with field constraints. No alternative was seriously considered — the brief effectively specifies this stack.

21. **Schema parity check at startup.** The pydantic `PredictRequest` field names (using aliases for hyphenated columns) are compared against `metadata.json`'s `feature_cols` at service startup. A mismatch causes `SystemExit(1)` — the service refuses to start rather than silently serving wrong predictions. This catches schema drift before it reaches any request.

22. **One-time model load at startup.** The artifact is loaded once in the FastAPI `lifespan` context manager, not per-request. `joblib.load()` on a ~200KB pipeline takes ~50–200ms — paying that once at startup vs. on every request is the primary latency lever.

23. **`/readyz` vs `/healthz` separation.** `/healthz` (liveness) always returns 200 if the process is running. `/readyz` (readiness) returns 503 during startup before the model is loaded. Kubernetes-style orchestrators hold traffic until `/readyz` returns 200.

---

## Testing

24. **Test strategy.** Two categories per the brief: (a) software-behaviour tests (schema validation, endpoint shapes, 422 paths, latency); (b) ML-system edge-case tests (unknown category at inference, None race/diag handling, training/inference parity, determinism with fixed seed, artifact round-trip). All tests run on synthetic fixture data — no dependency on the full 100k-row dataset.

25. **Latency test.** 100 sequential TestClient calls; p95 must be < 250ms. This passes locally (~5–15ms p95) and provides documented evidence. In a real CI environment with Docker, the threshold would need adjustment for network overhead.
