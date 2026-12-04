"""Download the assignment's named Kaggle dataset and record a reproducible manifest.

Credentials are consumed by the Kaggle CLI and never read, printed, copied or packaged here.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = "ruqaiyaship/osha-accident-and-injury-data-1517"
SOURCE = f"https://www.kaggle.com/datasets/{DATASET}"
DOWNLOAD_DIR = ROOT / "data" / "download"
RAW_PATH = ROOT / "data" / "raw" / "osha_2015_2017.csv"
MANIFEST = ROOT / "data" / "metadata" / "dataset_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cli_path() -> str:
    candidate = shutil.which("kaggle")
    if candidate:
        return candidate
    scripts = Path(sys.executable).parent / "Scripts"
    candidate = scripts / "kaggle.exe"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError("Kaggle CLI is unavailable. Install it with `python -m pip install kaggle`.")


def main():
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    csv_files = list(DOWNLOAD_DIR.glob("*.csv"))
    if not csv_files:
        command = [cli_path(), "datasets", "download", "-d", DATASET, "-p", str(DOWNLOAD_DIR), "--unzip"]
        subprocess.run(command, cwd=ROOT, check=True)
        csv_files = list(DOWNLOAD_DIR.glob("*.csv"))
    if len(csv_files) != 1:
        raise RuntimeError(f"Expected exactly one dataset CSV in {DOWNLOAD_DIR}, found {len(csv_files)}")
    source_csv = csv_files[0]
    if source_csv.resolve() != RAW_PATH.resolve():
        shutil.copy2(source_csv, RAW_PATH)
    frame = pd.read_csv(RAW_PATH, low_memory=False, encoding_errors="replace")
    date = pd.to_datetime(frame["Event Date"], errors="coerce")
    id_col = "summary_nr"
    manifest = {
        "source": SOURCE,
        "dataset_slug": DATASET,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "file": RAW_PATH.name,
        "sha256_csv": sha256(RAW_PATH),
        "sha256_download_archive": next((sha256(p) for p in DOWNLOAD_DIR.glob("*.zip")), None),
        "source_rows": int(len(frame)),
        "unique_record_ids": int(frame[id_col].nunique(dropna=True)),
        "repeated_id_groups": int((frame[id_col].value_counts() > 1).sum()),
        "date_min": date.min().date().isoformat() if date.notna().any() else None,
        "date_max": date.max().date().isoformat() if date.notna().any() else None,
        "columns": [{"name": str(c), "dtype": str(frame[c].dtype), "missing": int(frame[c].isna().sum()),
                     "unique_non_null": int(frame[c].nunique(dropna=True))} for c in frame.columns],
        "severity_values": frame["Degree of Injury"].value_counts(dropna=False).to_dict(),
        "code_dictionaries": {
            "event_type": dict(zip(frame["event_type"].astype(str), frame["Event type"].fillna("").astype(str))),
            "construction_end_use": dict(zip(frame["con_end"].astype(str), frame["Construction End Use"].fillna("").astype(str))),
            "nature_of_injury": dict(zip(frame["nature_of_inj"].astype(str), frame["Nature of Injury"].fillna("").astype(str))),
        },
        "notes": [
            "The file has injury-report narrative rows; repeated summary_nr rows are joined as fragments into one accident-level record.",
            "Degree of Injury contains Fatal and Nonfatal only; hospitalisation among nonfatal cases is not coded.",
            "The Kaggle listing reports an unknown license; retain attribution and verify reuse terms before redistribution.",
        ],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verified {manifest['source_rows']} source rows / {manifest['unique_record_ids']} unique IDs")
    print(f"Event date range: {manifest['date_min']} through {manifest['date_max']}")
    print(f"CSV SHA-256: {manifest['sha256_csv']}")
    print(f"Manifest: {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
