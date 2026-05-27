# Model Card: Diabetes 30-Day Readmission Classifier

**Version:** v0.1.0  
**Date:** 2026-05-27  
**Model type:** HistGradientBoostingClassifier (scikit-learn Pipeline)  
**Task:** Binary classification — predict whether a hospital encounter results in readmission within 30 days

> **IMPORTANT: This model is NOT intended for clinical decision-making. It is a demonstration system built for a technical exercise. It has not been validated in a clinical setting and should not be used to make any healthcare decisions.**

---

## 1. Intended Use

**Intended use:**
- Demonstrating an end-to-end ML system with reproducible training, versioned artifacts, and a REST inference API.
- Research and educational use — exploring feature importance, fairness analysis, and model behaviour on historical clinical data.
- Prototype for a hospital readmission risk stratification system, subject to rigorous clinical validation before any deployment.

**Out-of-scope use:**
- Clinical decision support in any live healthcare setting
- Any use that influences patient care or treatment decisions
- Use by patients, caregivers, or clinicians to make medical decisions
- Any use outside the demographic and temporal scope of the training data (US hospitals, 1999–2008)

---

## 2. Training Data

**Dataset:** UCI Diabetes 130-US Hospitals (1999–2008), ID 296  
**Source:** Strack et al., 2014. "Impact of HbA1c Measurement on Hospital Readmission Rates" BIOMED RESEARCH INTERNATIONAL.  
**Size:** ~101,766 encounters; 14,815 in the held-out test set  
**Features:** 47 features including demographics (race, gender, age), admission metadata, lab results, diagnosis codes (ICD-9, grouped into 9 categories), and 23 medication change indicators.

**Target:** `readmitted == "<30"` → 1, else 0. Original three-class label (`<30`, `>30`, `NO`) is binarised. The `>30` and `NO` classes are treated identically as "not readmitted within 30 days."

**Preprocessing applied:**
- `'?'` missing markers replaced with NaN before any processing
- `weight` (97% missing) and `payer_code` (40% missing) dropped
- `examide` and `citoglipton` (constant across all rows) dropped
- `medical_specialty` and `race` NaN → `'unknown'` (informative missingness)
- ICD-9 diagnosis codes grouped into 9 clinical categories (Strack et al. 2014 mapping)
- Rows with `discharge_disposition_id ∈ {11, 13, 14, 19, 20, 21}` (deceased/hospice) removed — readmission undefined for these patients
- 3 rows with `gender == "Unknown/Invalid"` removed
- Train/val/test split using `GroupShuffleSplit` on `patient_nbr` to prevent patient-level leakage

**Known data limitations:**
- Data is from 1999–2008 US hospitals. Clinical practice, medication guidelines, and diagnostic criteria have changed substantially.
- The dataset is de-identified but skewed toward certain demographics (majority Caucasian).
- `weight` (97% missing) and `payer_code` (40% missing) could be predictive if reliably collected in a modern system.
- The dataset captures encounters, not patients — patients with multiple encounters appear multiple times (handled by group split at training time).

---

## 3. Model Details

| Parameter | Value |
|---|---|
| Algorithm | HistGradientBoostingClassifier |
| `max_iter` | 200 |
| `max_depth` | 6 |
| `learning_rate` | 0.05 |
| `min_samples_leaf` | 20 |
| `l2_regularization` | 0.1 |
| `random_state` | 42 |
| Decision threshold | 0.15 |

**Why this threshold:** The default 0.5 threshold yields poor recall on an 11% positive-rate dataset. 0.15 was chosen by visual inspection of the precision-recall curve to produce a practically useful balance. In production, this would be set using a business-defined cost matrix.

**Pipeline:** `ColumnCleaner → ICD9Grouper → ColumnTransformer(StandardScaler, OHE) → HistGradientBoostingClassifier`

The full Pipeline is serialised as `model.joblib` — identical preprocessing runs at both training and inference time.

---

## 4. Overall Performance (Test Set, n=14,815)

| Metric | Value |
|---|---|
| **AUROC** | 0.685 |
| **AUPRC** | 0.244 |
| **Brier score** | 0.093 |
| Threshold | 0.15 |
| Precision @ threshold | 0.235 |
| Recall @ threshold | 0.395 |
| Specificity | 0.837 |
| True Positives | 650 |
| False Positives | 2,112 |
| True Negatives | 11,059 |
| False Negatives | 994 |

**Interpretation:** The model identifies ~40% of true 30-day readmissions at the cost of flagging ~16% of non-readmissions as positive. AUPRC of 0.244 vs. a baseline of 0.114 (the positive rate) represents meaningful lift, but also indicates substantial room for improvement. The Brier score of 0.093 indicates the probability estimates are roughly calibrated.

---

## 5. Sliced Metrics (Test Set)

Metrics are reported by `race`, `gender`, and `age` to surface performance disparities. Keeping these features in the model allows this analysis; removing them would hide the bias rather than remove it.

### 5.1 By Race

| Race | n | Pos. Rate | AUROC | AUPRC | Precision | Recall |
|---|---|---|---|---|---|---|
| Caucasian | 11,093 | 11.4% | 0.685 | 0.259 | 0.243 | 0.400 |
| AfricanAmerican | 2,744 | 10.1% | 0.676 | 0.185 | 0.202 | 0.385 |
| Hispanic | 305 | 10.2% | 0.752 | 0.330 | 0.264 | 0.452 |
| Other | 233 | 12.4% | 0.725 | 0.328 | 0.310 | 0.310 |
| Asian | 98 | 9.2% | 0.623 | 0.141 | 0.059 | 0.111 |
| unknown | 342 | 7.9% | 0.673 | 0.180 | 0.268 | 0.407 |

**Observations:**
- AUPRC for `AfricanAmerican` (0.185) is substantially lower than for `Caucasian` (0.259). This likely reflects both lower sample size and the documented biases in US healthcare data.
- `Asian` patients have very low precision and recall, but the group is small (n=98) making estimates unreliable.
- The model performs best on Hispanic patients by AUROC and AUPRC, though again sample sizes are small.
- These disparities do not justify deployment without explicit fairness criteria and intervention strategies.

### 5.2 By Gender

| Gender | n | Pos. Rate | AUROC | AUPRC | Precision | Recall |
|---|---|---|---|---|---|---|
| Female | 8,129 | 11.3% | 0.688 | 0.251 | 0.241 | 0.390 |
| Male | 6,686 | 10.9% | 0.682 | 0.234 | 0.229 | 0.402 |

**Observations:** Performance is similar between genders, with minor AUPRC advantage for Female encounters. No significant concern here, though both groups benefit from further calibration.

### 5.3 By Age Group (Selected)

| Age | n | Pos. Rate | AUROC | AUPRC | Precision | Recall |
|---|---|---|---|---|---|---|
| [30-40) | 492 | 10.2% | 0.641 | 0.181 | 0.176 | 0.360 |
| [40-50) | 1,097 | 12.0% | 0.658 | 0.216 | 0.214 | 0.386 |
| [50-60) | 2,171 | 12.9% | 0.671 | 0.251 | 0.234 | 0.404 |
| [60-70) | 3,368 | 11.3% | 0.688 | 0.246 | 0.237 | 0.389 |
| [70-80) | 4,213 | 10.5% | 0.692 | 0.243 | 0.240 | 0.412 |
| [80-90) | 2,822 | 11.4% | 0.683 | 0.236 | 0.233 | 0.398 |
| [90-100) | 379 | 10.0% | 0.667 | 0.216 | 0.178 | 0.342 |

**Observations:** Performance is broadly similar across age groups with slight advantage in the [70-80) cohort. Younger patients ([30-40)) have lower recall, which may reflect less typical presentation patterns in the training data.

---

## 6. Known Risks and Limitations

1. **Not validated clinically.** This model has not been validated against prospective patient outcomes, reviewed by clinicians, or subjected to regulatory review. It should not influence any clinical decision.

2. **Dataset shift.** Training data is from 1999–2008 US hospitals. Modern clinical practice, diagnostic codes (ICD-10 has replaced ICD-9), and medication availability differ substantially. The model would require retraining on contemporary data before any production use.

3. **Performance disparities.** The model performs materially worse for smaller racial subgroups (Asian, Hispanic) due to limited training data. Any deployment would need explicit fairness requirements and possibly group-specific calibration.

4. **Threshold sensitivity.** The 0.15 threshold was chosen heuristically. A 1-point change in threshold can shift recall by 5–10 percentage points. Production use requires threshold optimisation tied to a documented cost ratio.

5. **Probability calibration.** The model's probability outputs are not explicitly calibrated. A Brier score of 0.093 is reasonable but doesn't guarantee calibration in all subgroups. Platt scaling or isotonic regression should be applied before using probabilities in decision support.

6. **Missing features.** `weight` and `payer_code` were dropped due to high missingness in this dataset. If reliably collected in a target system, they may provide additional predictive signal.

7. **Label quality.** The 30-day readmission label is derived from the encounter data; it may not capture all readmissions (e.g. to a different hospital system).

---

## 7. Ethical Considerations

**Healthcare context:** Automated readmission prediction carries inherent risks. A false negative (missing a patient who will be readmitted) may result in insufficient care transition support. A false positive (flagging a patient who won't be readmitted) consumes care coordinator resources. The choice of threshold is an ethical decision, not just a statistical one.

**Sensitive features:** This model uses race, gender, and age as features. This is defended on the grounds that fairness analysis requires the data — but it also means the model's predictions are influenced by these characteristics. Any deployment must include ongoing monitoring for disparate impact.

**Removing sensitive features:** Removing race/gender/age from features would not remove the correlations embedded in other features (medication patterns, diagnosis codes, admission types correlate with race/ethnicity for structural reasons). It would simply make the bias less visible. The defensible production decision: retain features, report sliced metrics, implement fairness criteria as explicit requirements, and involve legal and ethics review.

**Intended beneficiaries:** Patients who would benefit from post-discharge interventions. The goal of readmission prediction is to direct care resources to patients who need them — the model is a screening tool, not a gatekeeping mechanism.

---

## 8. Maintenance

**Retraining:** Run `python scripts/train.py --config configs/training.yaml` with updated data. The pipeline is fully reproducible from a clean environment. Increment the version in `configs/model.yaml` before retraining.

**Monitoring:** In production, monitor: prediction distribution drift (mean probability over time), feature distribution drift (each input feature), and outcome correlation (retrospective comparison of predictions vs. actual readmissions at 30 days).

**Owner:** Placeholder — no production owner is assigned for this demonstration system.

**Contact:** This is a demonstration artefact submitted as part of a Senior ML Engineer take-home assignment.
