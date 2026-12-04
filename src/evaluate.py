"""Leakage-aware field-wise comparison and human agreement reporting."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from . import baseline, llm_extract
from .config import P
from .data import load_labels
from .schema import FIELDS, OPTIONS


def _md(df):
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]) + " |")
    return "\n".join(lines)


def score(gold, pred):
    """Evaluate only IDs with an actual prediction; report scored support explicitly."""
    rows = []
    for field in FIELDS:
        ids = gold.index.intersection(pred.index)
        g = gold.loc[ids, field].astype(str)
        p = pred.loc[ids, field]
        valid = p.notna() & p.astype(str).ne("")
        g, p = g.loc[valid], p.loc[valid].astype(str)
        labels = sorted(set(g) | set(p))
        rows.append({"field": field, "n_scored": len(g), "n_gold": len(gold),
                     "accuracy": accuracy_score(g, p) if len(g) else float("nan"),
                     "macro_f1": f1_score(g, p, labels=labels, average="macro", zero_division=0) if len(g) else float("nan"),
                     "gold_class_count": g.nunique(),
                     "cv_status": pred.attrs.get("cv_status", {}).get(field, "")})
    return pd.DataFrame(rows).set_index("field")


def _class_distribution(gold):
    return pd.concat({field: gold[field].value_counts().rename("support") for field in FIELDS}, names=["field", "label"]).reset_index()


def _write_diagnostics(res, gold, predictions):
    _class_distribution(gold).to_csv(res / "gold_class_distribution.csv", index=False)
    error_rows = []
    for method, pred in predictions.items():
        for field in FIELDS:
            ids = gold.index.intersection(pred.index)
            for rid in ids:
                expected, actual = gold.at[rid, field], pred.at[rid, field]
                if pd.isna(actual) or str(actual) == "":
                    continue
                if str(actual) != str(expected):
                    error_rows.append({"method": method, "id": rid, "field": field, "gold": expected,
                                       "prediction": actual, "text": gold.at[rid, "text"]})
            scored = pred.loc[ids, field].dropna().astype(str)
            common = gold.loc[scored.index, field].astype(str)
            labels = sorted(set(common) | set(scored))
            matrix = confusion_matrix(common, scored, labels=labels)
            pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("gold\\predicted").to_csv(
                res / f"confusion_{method}_{field}.csv")
            class_rows = []
            for label in labels:
                tp = int(((common == label) & (scored == label)).sum())
                support = int((common == label).sum())
                predicted_support = int((scored == label).sum())
                precision = tp / predicted_support if predicted_support else 0.0
                recall = tp / support if support else 0.0
                class_rows.append({"method": method, "field": field, "label": label, "support": support,
                                   "predicted_support": predicted_support, "precision": precision, "recall": recall,
                                   "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                                   "rare_support_lt_5": support < 5})
            pd.DataFrame(class_rows).to_csv(res / f"per_class_{method}_{field}.csv", index=False)
    pd.DataFrame(error_rows, columns=["method", "id", "field", "gold", "prediction", "text"]).to_csv(
        res / "misclassified_records.csv", index=False)


def comparison(cfg, all_records=None):
    gold, problems = load_labels(cfg, "annotator1.csv")
    if problems:
        raise SystemExit("Human annotation is incomplete or invalid; evaluation was not run:\n" + "\n".join(problems[:20]))
    methods = {
        "keyword": baseline.keyword_frame(gold.reset_index()),
        "tfidf_lr_oof": baseline.tfidf_cv(gold, int(cfg["seed"])),
    }
    llm = llm_extract.load(cfg)
    if llm is not None:
        methods["llm_" + cfg["llm"]["backend"]] = llm
    metrics = []
    for name, pred in methods.items():
        measured = score(gold, pred)
        for field, row in measured.iterrows():
            metrics.append({"field": field, "method": name, **row.to_dict()})
    detailed = pd.DataFrame(metrics)
    res = P(cfg, "results_dir")
    detailed.to_csv(res / "comparison.csv", index=False)
    pivot = detailed.pivot(index="field", columns="method", values=["accuracy", "macro_f1", "n_scored"])
    pivot.columns = [f"{method}:{metric}" for metric, method in pivot.columns]
    pivot.index.name = "field"
    lines = [_md(pivot), "", f"Scored against {len(gold)} human-labelled records. TF-IDF scores use stratified out-of-fold predictions;", 
             "the gold label for a record is never used to train the fold that predicts that record.",
             "See per-class support and confusion matrices. A support below five is exploratory and unstable."]
    if llm is not None:
        sub = llm.reindex(gold.index)
        invalid = sub.invalid_fields.fillna(4).astype(float)
        ev = sub.get("evidence_ok", pd.Series(index=sub.index, dtype=object))
        lines.extend(["", f"LLM invalid-field rate (record-level): {(invalid > 0).mean():.1%}.",
                      "Field evidence check rates are reported separately in extraction_validity.csv."])
        validity_rows = []
        for field in FIELDS:
            valid = ev.map(lambda x: bool(x.get(field, False)) if isinstance(x, dict) else False)
            validity_rows.append({"field": field, "n": len(sub), "evidence_supported_n": int(valid.sum()),
                                  "evidence_supported_rate": float(valid.mean()) if len(valid) else 0.0})
        pd.DataFrame(validity_rows).to_csv(res / "extraction_validity.csv", index=False)
        if "control_status" in sub:
            sub["control_status"].value_counts(dropna=False).rename_axis("status").reset_index(name="n").to_csv(
                res / "control_evidence_status.csv", index=False)
    (res / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_diagnostics(res, gold, methods)
    return pivot, "\n".join(lines[2:])


def agreement(cfg):
    a1, p1 = load_labels(cfg, "annotator1.csv")
    a2, p2 = load_labels(cfg, "annotator2.csv")
    if p1 or p2:
        raise SystemExit("Both human annotation files must be complete and valid before agreement:\n" + "\n".join((p1 + p2)[:20]))
    ids = a1.index.intersection(a2.index)
    if len(ids) == 0:
        raise SystemExit("The annotator sheets have no overlapping record IDs")
    rows = []
    disagreement = []
    for field in FIELDS:
        left, right = a1.loc[ids, field], a2.loc[ids, field]
        rows.append({"field": field, "n": len(ids), "raw_agreement": float((left == right).mean()),
                     "cohen_kappa": float(cohen_kappa_score(left, right)),
                     "annotator1_classes": left.nunique(), "annotator2_classes": right.nunique()})
        for rid in ids[left.ne(right)]:
            disagreement.append({"id": rid, "field": field, "annotator1": left[rid], "annotator2": right[rid],
                                 "text": a1.at[rid, "text"]})
    out = pd.DataFrame(rows).set_index("field")
    out.to_csv(P(cfg, "results_dir") / "agreement.csv")
    (P(cfg, "results_dir") / "agreement.md").write_text(_md(out) + f"\n\nIndependent overlap: n={len(ids)}. Kappa may be undefined or unstable for highly imbalanced/rare labels.\n", encoding="utf-8")
    pd.DataFrame(disagreement).to_csv(P(cfg, "results_dir") / "annotation_disagreements.csv", index=False)
    return out
