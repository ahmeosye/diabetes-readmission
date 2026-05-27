# Debugging Diary

Real issues encountered during development, not invented. Format per entry: symptom → hypothesis → what I checked → root cause → fix → preventive test added.

---

## Issue 1: `patient_nbr` missing from loaded DataFrame, crashing training

**Date:** Development session, during first training run attempt.

**Symptom:**
```
AssertionError: Missing patient_nbr (needed for GroupShuffleSplit)
```
at `src/data/load.py:72`, despite the download script having completed successfully and the CSV existing on disk.

**Hypothesis:**
The `ucimlrepo` package's `fetch_ucirepo(id=296)` call might separate identifier columns from feature columns — some packages do this to discourage using IDs as features. My `download_data.py` was only concatenating `dataset.data.features` and `dataset.data.targets`.

**What I checked:**
```python
from ucimlrepo import fetch_ucirepo
d = fetch_ucirepo(id=296)
print([k for k in dir(d.data)])          # introspect the data object
ids = getattr(d.data, 'ids', None)
print(ids.columns if ids is not None else "No ids")
# Output: ['encounter_id', 'patient_nbr']
```
Confirmed: `encounter_id` and `patient_nbr` live in `d.data.ids`, not `d.data.features`.

**Root cause:**
`download_data.py` was doing:
```python
df = pd.concat([X, y], axis=1)   # X = features, y = targets
```
This discards the `ids` DataFrame entirely, so `patient_nbr` and `encounter_id` never appear in the saved CSV. The raw CSV on disk had only 48 columns instead of 50.

**Fix:**
```python
ids = dataset.data.ids if hasattr(dataset.data, "ids") and dataset.data.ids is not None else None
parts = [ids, X, y] if ids is not None else [X, y]
df = pd.concat(parts, axis=1)
```
The corrected CSV has 50 columns and includes `encounter_id` and `patient_nbr`. The SHA256 was updated to match the new file.

**Preventive test:**
`validate_data()` in `src/data/load.py` asserts `"patient_nbr" in df.columns` and `"encounter_id" in df.columns` before any further processing. This makes the failure mode loud and immediate in future runs.

**Git commit:** `fix(data): include encounter_id + patient_nbr from ucimlrepo ids attribute`

---

## Issue 2: `.gitignore` pattern `data/` blocking `src/data/` from git tracking

**Date:** After writing `src/data/load.py` and `src/data/schema.py`.

**Symptom:**
After writing and staging `src/data/load.py` and `src/data/schema.py`, the commit only included `scripts/download_data.py`. The `src/data/` files were silently absent from the commit. Noticed only when checking `git show --stat HEAD`.

**Hypothesis:**
The `.gitignore` pattern `data/` was being interpreted as a recursive match rather than an anchored top-level match, catching `src/data/` as well as `/data/`.

**What I checked:**
```bash
git add src/data/
# Output: The following paths are ignored by one of your .gitignore files:
#   src/data
# hint: Use -f if you really want to add them.
```
Confirmed: git was treating `src/data/` as ignored.

Checked `.gitignore`:
```
# Data
data/
artifacts/
```
The unanchored `data/` pattern matches any directory named `data/` at any depth in the tree — including `src/data/`.

**Root cause:**
git's `.gitignore` pattern matching: a pattern without a leading `/` matches at any directory level. `data/` matches both `/data/` (the raw data directory, which we want to ignore) and `/src/data/` (the source code package, which we do not want to ignore).

**Fix:**
Changed the `.gitignore` entry from `data/` to `/data/` (anchored to repo root):
```gitignore
# Data (top-level only — src/data/ is source code, not data files)
/data/
/artifacts/
```
Then force-added the previously ignored files: `git add src/data/`.

**Preventive measure:**
Added an in-line comment in `.gitignore` explaining the anchoring. Reviewed all other ignore patterns for similar ambiguity.

**Git commit:** `fix(data): fix .gitignore pattern that blocked src/data/ from tracking`

---

## TODO: If a third real issue is encountered during final gate validation, it will be added here.

*(The brief asks for at least 2 real issues. Two are documented above. Rather than fabricating a third, this placeholder is left. A production-quality diary grows over time.)*
