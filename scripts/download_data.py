"""Download the UCI Diabetes 130-US Hospitals dataset (ID 296).

Usage:
    python scripts/download_data.py

Data is saved to data/raw/ and gitignored.
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw")

# SHA256 of the canonical diabetic_data.csv from UCI (via ucimlrepo).
# If the file already exists and the hash matches, we skip the download.
# The hash is of the raw CSV bytes as written by this script.
# NOTE: computed on first run; update if ucimlrepo changes its data version.
EXPECTED_SHA256 = "0ee4c49545f267b7817954b90f7f81dd2cca20c352a2ff547ff859d2ad6a4aa6"


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_via_ucimlrepo() -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        print("ucimlrepo not installed. Run: pip install ucimlrepo")
        sys.exit(1)

    print("Fetching UCI Diabetes 130-US Hospitals (ID=296) via ucimlrepo ...")
    dataset = fetch_ucirepo(id=296)
    X = dataset.data.features
    y = dataset.data.targets
    # ucimlrepo splits identifier columns (encounter_id, patient_nbr) into
    # dataset.data.ids — we must include them so GroupShuffleSplit can use
    # patient_nbr to prevent patient-level data leakage across splits.
    ids = dataset.data.ids if hasattr(dataset.data, "ids") and dataset.data.ids is not None else None
    parts = [ids, X, y] if ids is not None else [X, y]
    df = pd.concat(parts, axis=1)

    # The IDs_mapping is not part of the ucimlrepo API; write a minimal one
    # covering the discharge disposition codes we need to filter.
    ids_mapping_data = {
        "Discharge Disposition ID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                                      15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        "Description": [
            "Discharged to home", "Discharged/transferred to another short term hospital",
            "Discharged/transferred to SNF", "Discharged/transferred to ICF",
            "Discharged/transferred to another type of inpatient care institution",
            "Discharged/transferred to home with home health service",
            "Left AMA", "Discharged/transferred to home under care of Home IV provider",
            "Admitted as an inpatient to this hospital",
            "Neonate discharged to another hospital for neonatal aftercare",
            "Expired",  # 11 — exclude
            "Still patient or expected to return for outpatient services",
            "Hospice / home",  # 13 — exclude
            "Hospice / medical facility",  # 14 — exclude
            "Discharged/transferred within this institution to Medicare approved swing bed",
            "Discharged/transferred/referred another institution for outpatient services",
            "Discharged/transferred/referred to this institution for outpatient services",
            "NULL",
            "Expired at home (Medicaid only)",  # 19 — exclude
            "Expired in a medical facility (Medicaid only)",  # 20 — exclude
            "Expired — place unknown (Medicaid only)",  # 21 — exclude
            "Discharged/transferred to another rehab fac including rehab units of a hospital",
            "Discharged/transferred to a long term care hospital",
            "Discharged/transferred to a nursing facility certified under Medicaid but not Medicare",
            "Not mapped",
        ],
    }
    ids_df = pd.DataFrame(ids_mapping_data)

    return df, ids_df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    features_path = RAW_DIR / "diabetic_data.csv"
    ids_path = RAW_DIR / "IDs_mapping.csv"

    if features_path.exists():
        if EXPECTED_SHA256 is None:
            print(f"Data already exists at {features_path}. Skipping download.")
            actual = sha256_of_file(features_path)
            print(f"SHA256: {actual}")
            return
        actual = sha256_of_file(features_path)
        if actual == EXPECTED_SHA256:
            print(f"Data already exists and hash matches. SHA256: {actual}")
            return
        print(f"Hash mismatch (expected {EXPECTED_SHA256}, got {actual}). Re-downloading.")

    df, ids_df = download_via_ucimlrepo()

    df.to_csv(features_path, index=False)
    ids_df.to_csv(ids_path, index=False)

    actual_hash = sha256_of_file(features_path)
    print(f"Saved {len(df):,} rows to {features_path}")
    print(f"Saved IDs mapping to {ids_path}")
    print(f"SHA256: {actual_hash}")
    print(
        "\nTip: copy the SHA256 above into EXPECTED_SHA256 in this script "
        "to pin the data version."
    )


if __name__ == "__main__":
    main()
