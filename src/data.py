"""Load accident-level OSHA records, validate source rows, and manage blind label sheets."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import P
from .schema import FIELDS, OPTIONS

ID_C = ["summary_nr", "summary_no", "record_id", "report_id", "inspection_nr", "id"]
TXT_C = ["abstract_text", "narrative", "event_description", "abstract", "summary", "description", "text"]
DEG_C = ["degree_of_injury", "degree", "injury_degree", "severity"]


def _norm(s: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def _detect(cols, candidates):
    by_norm = {_norm(c): c for c in cols}
    return next((by_norm[c] for c in candidates if c in by_norm), None)


def _clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _first_nonempty(values):
    for value in values:
        if not pd.isna(value) and str(value).strip():
            return value
    return ""


def load_records(cfg):
    """Return one row per accident ID and its source-column mapping.

    Repeated source IDs are aggregated, not dropped: distinct narrative fragments are
    retained in source order and coded fields take their first non-empty value.
    """
    path = P(cfg, cfg["raw_csv"])
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path}. Run scripts/download_data.py first.")
    df = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    c = cfg.get("columns", {})
    idc = c.get("id") or _detect(df.columns, ID_C)
    txc = c.get("narrative") or _detect(df.columns, TXT_C)
    dgc = c.get("degree") or _detect(df.columns, DEG_C)
    if not idc:
        raise ValueError("No record ID column detected; set columns.id in config.yaml")
    if not txc:
        raise ValueError("No narrative column detected; set columns.narrative in config.yaml")

    raw_ids = df[idc].astype("string").str.strip()
    valid_id = raw_ids.notna() & raw_ids.ne("")
    invalid_ids = int((~valid_id).sum())
    df = df.loc[valid_id].copy()
    df["_id"] = raw_ids.loc[valid_id].astype(str)
    df["_text"] = df[txc].map(_clean_text)

    coded_cols = list(c.get("coded_extra") or [])
    for col in coded_cols:
        if col not in df.columns:
            raise ValueError(f"Configured coded field {col!r} is not in the CSV")
    fields = [col for col in [dgc, *coded_cols] if col and col in df.columns]

    rows = []
    for rid, group in df.groupby("_id", sort=False, dropna=False):
        fragments = []
        combined_key = ""
        for text in group["_text"]:
            key = re.sub(r"\W+", " ", text.casefold()).strip()
            if not text or not key:
                continue
            # Some rows repeat a short tail of the preceding split fragment (e.g. "cage.").
            if key in combined_key:
                continue
            if text and key:
                fragments.append(text)
                combined_key = (combined_key + " " + key).strip()
        row = {"id": rid, "text": " ".join(fragments)}
        for col in fields:
            row["degree" if col == dgc else "coded_" + _norm(col)] = _first_nonempty(group[col])
        rows.append(row)
    out = pd.DataFrame(rows)
    empty_text = int(out.text.eq("").sum())
    out = out.loc[out.text.ne("")].reset_index(drop=True)
    diagnostics = {
        "id": idc,
        "narrative": txc,
        "degree": dgc,
        "coded_fields": fields,
        "all_columns": list(df.columns.drop(["_id", "_text"], errors="ignore")),
        "source_rows": int(len(pd.read_csv(path, usecols=[idc], low_memory=False))),
        "unique_ids_before_text_filter": int(len(rows)),
        "repeated_id_source_rows": int(raw_ids.loc[valid_id].duplicated(keep=False).sum()),
        "repeated_id_groups": int((raw_ids.loc[valid_id].value_counts() > 1).sum()),
        "invalid_id_rows": invalid_ids,
        "empty_narrative_records": empty_text,
        "records": int(len(out)),
    }
    return out, diagnostics


def save_records(cfg, df):
    df.to_csv(P(cfg, "work_dir", "records.csv"), index=False)


def read_records(cfg):
    path = P(cfg, "work_dir", "records.csv")
    if not path.exists():
        raise FileNotFoundError(f"Prepared records not found: {path}. Run `python -m src.cli prepare` first.")
    return pd.read_csv(path, dtype={"id": str}, keep_default_na=False)


def split_ids(df, cfg):
    """Seeded panel-assignment fallback and a reproducible independent 50-ID subset."""
    if cfg.get("test_ids_file"):
        ids_path = P(cfg, cfg["test_ids_file"])
        ids = [x.strip() for x in ids_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        available = set(df.id.astype(str))
        missing = sorted(set(ids) - available)
        if missing:
            raise ValueError(f"Assigned IDs not found in dataset ({len(missing)}): {missing[:10]}")
    else:
        ids = df.sample(n=min(int(cfg["test_size"]), len(df)), random_state=int(cfg["seed"])).id.astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("Test record ID list contains duplicates")
    n_second = min(int(cfg["second_size"]), len(ids))
    second = pd.Series(ids).sample(n=n_second, random_state=int(cfg["seed"])).tolist()
    return ids, second


def write_label_sheets(cfg, df):
    """Create blank narrative-only sheets; preserve existing human work."""
    ids, second = split_ids(df, cfg)
    base = df.assign(id=df.id.astype(str)).set_index("id").loc[ids, ["text"]].reset_index()
    for f in FIELDS + ["missing_control_status", "notes"]:
        base[f] = ""
    written = []
    for name, subset in (("annotator1.csv", base), ("annotator2.csv", base[base.id.isin(second)])):
        p = P(cfg, "labels_dir", name)
        if p.exists():
            written.append(f"{p} (exists, kept)")
            continue
        subset.to_csv(p, index=False)
        written.append(str(p))
    return written


def load_labels(cfg, name="annotator1.csv", require_complete=True):
    """Validate label vocabulary and completeness, returning labels indexed by ID."""
    path = P(cfg, "labels_dir", name)
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"id", "text", *FIELDS, "missing_control_status"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"{name} missing columns: {sorted(missing_cols)}")
    problems = []
    if df.id.eq("").any() or df.id.duplicated().any():
        problems.append(f"{name}: IDs must be non-empty and unique")
    for f in FIELDS:
        bad = df[~df[f].isin(OPTIONS[f])]
        if require_complete:
            for _, row in bad.iterrows():
                problems.append(f"{name}: id={row['id']} field={f} invalid/blank value {row[f]!r}")
    if require_complete:
        bad_status = df[~df.missing_control_status.isin({"explicit", "inferred", "unclear"})]
        for _, row in bad_status.iterrows():
            problems.append(f"{name}: id={row['id']} missing_control_status must be explicit, inferred, or unclear")
        conflict = ((df.missing_control == "none_unclear") & (df.missing_control_status != "unclear")) | (
            (df.missing_control != "none_unclear") & (df.missing_control_status == "unclear"))
        for _, row in df[conflict].iterrows():
            problems.append(f"{name}: id={row['id']} control label and missing_control_status disagree")
    return df.set_index("id"), problems
