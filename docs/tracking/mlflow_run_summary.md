# MLflow Experiment Tracking Evidence

The full `mlruns/` directory is committed to this repository at:
`mlruns/273012465084648357/bbfde99a74be464aa7879ddc3bd604ed/`

## Run Summary

| Field | Value |
|---|---|
| Experiment ID | 273012465084648357 |
| Run ID | bbfde99a74be464aa7879ddc3bd604ed |
| Experiment name | diabetes-readmission |
| Model type | HistGradientBoostingClassifier |
| Model version | v0.1.0 |

## Logged Parameters

| Parameter | Value |
|---|---|
| model_type | HistGradientBoostingClassifier |
| random_seed | 42 |
| threshold | 0.15 |
| train_size | 0.7 |
| val_size | 0.15 |
| test_size | 0.15 |
| model_max_iter | 200 |
| model_max_depth | 6 |
| model_learning_rate | 0.05 |
| model_min_samples_leaf | 20 |
| model_l2_regularization | 0.1 |
| model_random_state | 42 |

## Logged Metrics (Test Set)

| Metric | Value |
|---|---|
| roc_auc | 0.6850 |
| average_precision (AUPRC) | 0.2441 |
| brier_score | 0.0929 |
| precision | 0.2353 |
| recall | 0.3954 |
| specificity | 0.8375 |
| threshold | 0.15 |
| tp | 650 |
| fp | 2112 |
| tn | 11059 |
| fn | 994 |

## Logged Artifacts

- `metrics/mlflow_sliced_metrics.json` — per-group metrics by race/gender/age
- `schema/mlflow_features.json` — list of training feature columns
- `model/` — sklearn pipeline logged as MLflow model artifact

## To view the MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns
# open http://localhost:5000
```
