"""Reproducible CLI for dataset inspection, annotation, extraction, evaluation and warning."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from sklearn.metrics import ndcg_score

from . import analysis, baseline, config, data, evaluate, llm_extract, retrieval, warn
from .config import P
from .schema import FIELDS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def cmd_inspect(cfg, _args):
    records, mapping = data.load_records(cfg)
    print("Detected columns:", {k: v for k, v in mapping.items() if k != "all_columns"})
    print("All source columns:", mapping["all_columns"])
    print("Aggregation/quality diagnostics:", {k: v for k, v in mapping.items() if k not in {"all_columns", "id", "narrative", "degree", "coded_fields"}})
    print(f"Accident-level usable records: {len(records)}")
    print("Narrative length (characters):")
    print(records.text.str.len().describe().round(1).to_string())
    if "degree" in records:
        print("\nActual degree-of-injury values:")
        print(records.degree.value_counts(dropna=False).to_string())
    for field in ("coded_event_type", "coded_construction_end_use", "coded_nature_of_injury"):
        if field in records:
            print(f"\n{field} values:")
            print(records[field].value_counts(dropna=False).head(25).to_string())


def cmd_prepare(cfg, _args):
    records, _ = data.load_records(cfg)
    data.save_records(cfg, records)
    written = data.write_label_sheets(cfg, records)
    for path in written:
        print("label sheet:", path)
    ids, second = data.split_ids(records, cfg)
    note = (
        "# Annotation sample note\n\n"
        f"Source: {cfg['raw_csv']}\n\n"
        f"This workspace has no panel-assigned record ID list. The 150-record sample is therefore a seeded sample (seed={cfg['seed']}); "
        "it is not represented as the panel's assigned test set. The second sheet contains a seeded 50-record overlap for an independent annotator. "
        "Both sheets are blank templates; no human labels or agreement values have been fabricated.\n\n"
        "Give only annotator2.csv and the labelling guide to the second annotator. Keep annotator1.csv private until their labels are complete.\n"
    )
    note_path = P(cfg, "labels_dir", "SAMPLING_NOTE.md")
    if not note_path.exists():
        note_path.write_text(note, encoding="utf-8")
    print(f"Prepared {len(records)} accident-level records; annotator1={len(ids)} rows, annotator2={len(second)} rows.")
    print("No labels have been generated. Hand annotation is required before evaluation.")


def cmd_extract(cfg, args):
    if cfg["llm"]["backend"] == "ollama":
        host = cfg["llm"]["host"].rstrip("/")
        try:
            response = requests.get(host + "/api/tags", timeout=(2, 3))
            response.raise_for_status()
            available = {item.get("name", "") for item in response.json().get("models", [])}
        except (requests.RequestException, ValueError) as exc:
            raise SystemExit(f"Local Ollama preflight failed at {host}: {type(exc).__name__}. No extraction was started.")
        model = cfg["llm"]["model"]
        if not any(name == model or name.startswith(model + ":") or model.startswith(name + ":") for name in available):
            raise SystemExit(f"Ollama is reachable but model {model!r} is not installed. No extraction was started.")
    records = data.read_records(cfg)
    ext = llm_extract.run(cfg, records, limit=args.limit)
    print(f"Extraction checkpoint contains {len(ext)} records -> {llm_extract.out_path(cfg)}")
    print(f"Requested backend={cfg['llm']['backend']} model={cfg['llm'].get('model')}")
    if "error" in ext:
        print(f"Records with failed calls: {int(ext.error.notna().sum())}")


def cmd_evaluate(cfg, _args):
    try:
        table, _ = evaluate.comparison(cfg)
        print(table.round(3).to_string())
    except (SystemExit, ValueError, FileNotFoundError) as exc:
        print(f"Evaluation pending: {exc}")
        return
    try:
        agreement = evaluate.agreement(cfg)
        print("\nInter-annotator agreement:\n", agreement.round(3).to_string())
    except (SystemExit, ValueError, FileNotFoundError) as exc:
        print(f"Inter-annotator agreement pending: {exc}")


def cmd_analyze(cfg, _args):
    records, ext = data.read_records(cfg), llm_extract.load(cfg)
    if ext is None:
        raise SystemExit("Task 3 pending: run extraction first.")
    missing = set(records.id.astype(str)) - set(ext.index.astype(str))
    if missing:
        raise SystemExit(f"Task 3 pending: extraction is incomplete for {len(missing)} records.")
    pairs, n_fatal, n = analysis.task3(cfg, records, ext)
    print(f"Fatal outcomes: {n_fatal}/{n}; hospitalization is not separately encoded by this dataset.")
    print(f"Activity-cause fatality analysis saved ({int(pairs.meets_minimum_n.sum())} pairs meet n>=10).")
    print("Mapped consistency check:")
    print(analysis.consistency(cfg, records, ext).round(3).to_string(index=False))


def cmd_index(cfg, _args):
    records = data.read_records(cfg)
    index = retrieval.build_index(cfg, records)
    print(f"Indexed {len(index.ids)} unique narratives; requested={index.backend_requested}; active={index.backend}; dense={index.dense_status}.")
    print(f"Exact duplicate narratives removed: {index.exact_duplicates_removed}; manifest -> {retrieval.index_dir(cfg) / 'manifest.json'}")


def cmd_warn(cfg, args):
    result = warn.build_warning(warn.Store(cfg), args.text)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else warn.render(result))


def _query_rows(cfg, regen=False):
    store = warn.Store(cfg)
    queries = pd.read_csv(P(cfg, cfg["queries_file"]), dtype=str).fillna("")
    if len(queries) != 20:
        raise ValueError(f"The retrieval evaluation requires exactly 20 queries, found {len(queries)}")
    path = P(cfg, "labels_dir", cfg["retrieval"].get("judgements_file", "query_judgements.csv"))
    if path.exists() and not regen:
        return pd.read_csv(path, dtype=str).fillna(""), path
    rows = []
    for query in queries.itertuples(index=False):
        result = warn.build_warning(store, query.query, k=3)
        for rank, accident in enumerate(result["similar_accidents"], 1):
            rows.append({"query_id": query.query_id, "query": query.query, "rank": rank,
                         "record_id": accident["record_id"], "similarity": accident["similarity"],
                         "similarity_metric": accident["similarity_metric"], "cause": accident["cause"],
                         "activity": accident["activity"], "label_source": result["label_source"],
                         "retrieval_backend": result["retrieval_backend"], "quote": accident["quote"],
                         "relevant": "", "judgement_notes": ""})
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame, path


def _evaluate_query_judgements(frame, cfg):
    res = P(cfg, "results_dir")
    if frame.empty or "relevant" not in frame:
        print("Retrieval metrics pending: no result rows or relevance column is missing.")
        return
    judged = frame[frame.relevant.isin(["0", "1", "2"])].copy()
    complete = []
    per_query = []
    for query_id, group in frame.groupby("query_id", sort=False):
        group = group.sort_values("rank", key=lambda c: c.astype(int))
        is_complete = len(group) == 3 and group.relevant.isin(["0", "1", "2"]).all()
        row = {"query_id": query_id, "n_results": len(group), "all_top3_judged": bool(is_complete)}
        if is_complete:
            labels = group.relevant.astype(int).to_numpy()
            relevant = labels >= 1
            ranks = np.flatnonzero(relevant)
            row.update({"precision_at_3": float(relevant.sum() / 3),
                        "reciprocal_rank": float(1 / (ranks[0] + 1)) if len(ranks) else 0.0,
                        "ndcg_at_3": float(ndcg_score([labels], [3, 2, 1], k=3))})
            complete.append(row)
        per_query.append(row)
    pd.DataFrame(per_query).to_csv(res / "retrieval_query_metrics.csv", index=False)
    if not complete:
        (res / "retrieval_eval.md").write_text("Human relevance judgements are pending. The judging sheet contains no completed top-three query set.\n", encoding="utf-8")
        print(f"Human relevance judgements: {len(judged)}/{len(frame)} result rows. Metrics pending.")
        return
    table = pd.DataFrame(complete)
    metrics = {"complete_queries": len(table), "human_judged_rows": len(judged),
               "precision_at_3": float(table.precision_at_3.mean()),
               "mean_reciprocal_rank_at_3": float(table.reciprocal_rank.mean()),
               "ndcg_at_3": float(table.ndcg_at_3.mean()),
               "recall_at_3": "not estimable from top-three-only judgements; unreturned relevant records were not judged"}
    (res / "retrieval_eval.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (res / "retrieval_eval.md").write_text(
        "# Human-judged retrieval evaluation\n\n" + "\n".join(f"- **{key}:** {value}" for key, value in metrics.items()) +
        "\n\nP@3, MRR@3 and nDCG@3 use only complete human judgements for the three returned records. Recall@3 cannot be estimated because no unreturned corpus records are judged.\n",
        encoding="utf-8")
    print((res / "retrieval_eval.md").read_text(encoding="utf-8"))
    if len(table) < 20:
        print(f"Only {len(table)}/20 queries have complete top-three judgements; overall results are provisional.")


def _ranking_diagnostics(cfg):
    from scipy.stats import spearmanr

    store = warn.Store(cfg)
    if store.retriever.emb is None:
        print("Dense/TF-IDF rank consistency pending: dense embeddings are not active.")
        return
    queries = pd.read_csv(P(cfg, cfg["queries_file"]), dtype=str).fillna("")
    rows = []
    for query in queries.itertuples(index=False):
        scores = store.retriever._scores(query.query)
        dense_order = np.argsort(-scores["dense"], kind="stable")
        tfidf_order = np.argsort(-scores["tfidf"], kind="stable")
        dense_top = dense_order[:3]
        tfidf_top = tfidf_order[:3]
        dense_ids = {store.retriever.ids[i] for i in dense_top}
        tfidf_ids = {store.retriever.ids[i] for i in tfidf_top}
        overlap = len(dense_ids & tfidf_ids)
        rho = float(spearmanr(scores["dense"], scores["tfidf"]).statistic)
        rows.append({"query_id": query.query_id, "spearman_score_correlation_all_records": rho,
                     "top3_overlap_count": overlap, "top3_jaccard": overlap / len(dense_ids | tfidf_ids),
                     "dense_top3": ";".join(store.retriever.ids[i] for i in dense_top),
                     "tfidf_top3": ";".join(store.retriever.ids[i] for i in tfidf_top)})
    frame = pd.DataFrame(rows)
    frame.to_csv(P(cfg, "results_dir") / "retrieval_rank_consistency.csv", index=False)
    summary = {"queries": len(frame), "mean_spearman_score_correlation": float(frame.spearman_score_correlation_all_records.mean()),
               "mean_top3_overlap_count": float(frame.top3_overlap_count.mean()),
               "mean_top3_jaccard": float(frame.top3_jaccard.mean()),
               "interpretation": "Ranking consistency only; neither similarity scores nor rank correlation measure relevance or accuracy."}
    (P(cfg, "results_dir") / "retrieval_rank_consistency.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Dense/TF-IDF rank consistency (not a relevance metric):", json.dumps(summary))


def cmd_eval_queries(cfg, args):
    frame, path = _query_rows(cfg, regen=args.regen)
    print(f"Judging sheet: {path} ({len(frame)} top-three result rows). Use 0=unrelated, 1=partially relevant, 2=strongly relevant.")
    _evaluate_query_judgements(frame, cfg)
    _ranking_diagnostics(cfg)


def cmd_calibrate_threshold(cfg, _args):
    frame, _ = _query_rows(cfg, regen=False)
    judged = frame[frame.relevant.isin(["0", "1", "2"])].copy()
    if len(judged) < 15 or judged.query_id.nunique() < 5:
        raise SystemExit("Threshold calibration pending: judge at least 15 top-three results across at least 5 queries first.")
    if judged.similarity_metric.nunique() != 1:
        raise SystemExit("Threshold calibration requires one consistent similarity metric/backend in the judging sheet.")
    scores = judged.similarity.astype(float).to_numpy()
    labels = judged.relevant.astype(int).ge(1).to_numpy()
    candidates = sorted(set(scores))
    rows = []
    for threshold in candidates:
        pred = scores >= threshold
        tp = int((pred & labels).sum()); fp = int((pred & ~labels).sum()); fn = int((~pred & labels).sum()); tn = int((~pred & ~labels).sum())
        tpr = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        rows.append({"threshold": threshold, "youden_j": tpr - fpr, "sensitivity": tpr, "specificity": 1 - fpr,
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    candidates_df = pd.DataFrame(rows).sort_values(["youden_j", "specificity", "threshold"], ascending=[False, False, False])
    res = P(cfg, "results_dir")
    candidates_df.to_csv(res / "threshold_calibration_candidates.csv", index=False)
    selected = candidates_df.iloc[0]
    recommendation = {"metric": str(judged.similarity_metric.iloc[0]), "threshold": float(selected.threshold),
                      "selection": "maximum Youden J (sensitivity + specificity - 1); ties prefer specificity then higher threshold",
                      "human_judged_rows": len(judged), "queries": int(judged.query_id.nunique()),
                      "youden_j": float(selected.youden_j), "sensitivity": float(selected.sensitivity), "specificity": float(selected.specificity),
                      "limitation": "selected in-sample on top-three retrieved candidates; validate on additional held-out judged queries before operational use"}
    (res / "retrieval_threshold_recommendation.json").write_text(json.dumps(recommendation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recommendation, indent=2))


def cmd_run_all(cfg, args):
    extraction_ok = True
    try:
        cmd_extract(cfg, args)
    except SystemExit as exc:
        extraction_ok = False
        print(f"Extraction pending: {exc}")
    cmd_evaluate(cfg, args)
    if extraction_ok:
        try:
            cmd_analyze(cfg, args)
        except SystemExit as exc:
            print(f"Task 3 pending: {exc}")
    else:
        print("Task 3 pending: a complete local model extraction is required.")
    index_ok = True
    try:
        cmd_index(cfg, args)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        index_ok = False
        print(f"Retrieval index pending: {type(exc).__name__}: {exc}")
    if index_ok:
        try:
            cmd_eval_queries(cfg, argparse.Namespace(regen=False))
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            print(f"Retrieval query evaluation pending: {type(exc).__name__}: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="src.cli")
    parser.add_argument("--config", default=None, help="YAML config (default: config.yaml)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn in [("inspect", cmd_inspect), ("prepare", cmd_prepare), ("evaluate", cmd_evaluate),
                     ("analyze", cmd_analyze), ("index", cmd_index)]:
        sub.add_parser(name).set_defaults(fn=fn)
    for name, fn in [("extract", cmd_extract), ("run-all", cmd_run_all)]:
        command = sub.add_parser(name)
        command.add_argument("--limit", type=int, default=None, help="extract only this many new records")
        command.set_defaults(fn=fn)
    command = sub.add_parser("warn")
    command.add_argument("text")
    command.add_argument("--json", action="store_true")
    command.set_defaults(fn=cmd_warn)
    command = sub.add_parser("eval-queries")
    command.add_argument("--regen", action="store_true", help="rebuild the judging sheet; overwrites human judgements")
    command.set_defaults(fn=cmd_eval_queries)
    sub.add_parser("calibrate-threshold").set_defaults(fn=cmd_calibrate_threshold)
    args = parser.parse_args(argv)
    args.fn(config.load(args.config), args)


if __name__ == "__main__":
    main()
