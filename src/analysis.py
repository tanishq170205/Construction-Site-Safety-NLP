"""Descriptive fatality analysis and semantically defensible coded-field checks."""
from __future__ import annotations

import math

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix

from .config import P

EVENT_TO_CAUSE = {
    "fall (from elevation)": "fall_from_height",
    "fall (same level)": "fall_same_level",
    "struck-by": "struck_by",
    "caught in or between": "caught_in_between",
    "shock": "electrocution",
    "inhalation": "harmful_substance",
}


def is_severe(series, explicit=None):
    """For this dataset, severe means fatal only unless hospitalisation is separately coded."""
    values = series.fillna("").astype(str).str.strip().str.casefold()
    if explicit:
        selected = {str(value).strip().casefold() for value in explicit}
        return values.isin(selected)
    fatal = values.isin({"fatal", "fatality", "death", "deceased"})
    hospitalized = values.str.contains(r"hospitali[sz]ed", regex=True) & ~values.str.contains(r"\bnon[- ]?hospital")
    return fatal | hospitalized


def wilson(k, n, z=1.96):
    if n <= 0:
        return (float("nan"), float("nan"))
    if k < 0 or k > n:
        raise ValueError("Wilson interval requires 0 <= successes <= trials")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def task3(cfg, records, ext, min_n=10):
    if "degree" not in records:
        raise SystemExit("No degree-of-injury column detected; set columns.degree in config.yaml.")
    if ext is None or not {"cause", "activity"}.issubset(ext.columns):
        raise SystemExit("Task 3 requires completed extraction labels; run `extract` after Ollama is available.")
    df = records.set_index("id").join(ext[["cause", "activity"]], how="inner", validate="one_to_one")
    df = df[df.cause.notna() & df.activity.notna()].copy()
    df["fatal"] = is_severe(df["degree"], cfg.get("severe_values"))
    grouped = df.groupby(["activity", "cause"], dropna=False).agg(n=("fatal", "size"), n_fatal=("fatal", "sum")).reset_index()
    grouped["fatal_rate"] = grouped.n_fatal / grouped.n
    ci = [wilson(int(row.n_fatal), int(row.n)) for row in grouped.itertuples()]
    grouped["ci_low"], grouped["ci_high"] = [x[0] for x in ci], [x[1] for x in ci]
    grouped["meets_minimum_n"] = grouped.n >= int(min_n)
    grouped = grouped.sort_values(["fatal_rate", "n"], ascending=False)
    res = P(cfg, "results_dir")
    grouped.to_csv(res / "task3_activity_cause_fatality.csv", index=False)
    top = grouped[grouped.meets_minimum_n].head(15).iloc[::-1]
    if len(top):
        fig, ax = plt.subplots(figsize=(10, 6))
        labels = top.activity + " + " + top.cause + " (n=" + top.n.astype(str) + ")"
        ax.barh(labels, top.fatal_rate, xerr=[top.fatal_rate - top.ci_low, top.ci_high - top.fatal_rate], color="#b3443f", capsize=2)
        ax.set_xlabel("Fatal share among these OSHA accident records (95% Wilson interval)")
        ax.set_title(f"Descriptive fatality share by extracted activity and cause (n >= {min_n})")
        ax.set_xlim(left=0)
        fig.tight_layout()
        fig.savefig(res / "task3_pairs.png", dpi=170)
        plt.close(fig)
    total = len(df)
    fatal = int(df.fatal.sum())
    summary = {
        "extraction_records_joined": total,
        "fatal_records": fatal,
        "fatal_share": fatal / total if total else None,
        "min_pair_n": int(min_n),
        "hospitalisation_separately_coded": bool(df.degree.astype(str).str.contains(r"hospitali[sz]ed", case=False, regex=True).any()),
        "interpretation": "Fatality only for the downloaded dataset; Fatal/Nonfatal does not identify hospitalisation among nonfatal cases.",
    }
    (res / "task3_summary.json").write_text(pd.Series(summary).to_json(indent=2) + "\n", encoding="utf-8")
    return grouped, fatal, total


def consistency(cfg, records, ext):
    """Compare extracted cause only to the semantically aligned coded Event type field."""
    if "coded_event_type" not in records:
        return pd.DataFrame([{"coded_field": "coded_event_type", "status": "unavailable; set coded_extra: Event type"}])
    df = records.set_index("id").join(ext[["cause"]], how="inner", validate="one_to_one")
    df["coded_cause"] = df.coded_event_type.astype(str).str.strip().str.casefold().map(EVENT_TO_CAUSE)
    comparable = df[df.coded_cause.notna() & df.cause.notna()].copy()
    rows = [{"coded_field": "Event type", "comparison": "mapped cause alignment (subset only)",
             "n_source": len(df), "n_mapped": len(comparable),
             "mapping_coverage": len(comparable) / len(df) if len(df) else 0.0,
             "accuracy_on_mapped_subset": accuracy_score(comparable.coded_cause, comparable.cause) if len(comparable) else float("nan"),
             "limitation": "partial, non-independent coded consistency check; not human accuracy or annotator agreement"}]
    res = P(cfg, "results_dir")
    if len(comparable):
        labels = sorted(set(comparable.coded_cause) | set(comparable.cause))
        pd.crosstab(comparable.coded_cause, comparable.cause).reindex(index=labels, columns=labels, fill_value=0).to_csv(
            res / "coded_event_type_vs_extracted_cause.csv")
        comparable[["coded_event_type", "coded_cause", "cause"]].to_csv(res / "coded_event_type_mapped_rows.csv", index_label="id")
    pd.DataFrame(rows).to_csv(res / "consistency_summary.csv", index=False)
    return pd.DataFrame(rows)
