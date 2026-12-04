"""Automated plumbing tests use synthetic fixtures only, never real human labels/results."""
import json
import os
import pathlib
import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import analysis, baseline, data, llm_extract, retrieval, warn  # noqa: E402


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_clean_validates_every_field_evidence_and_control_basis():
    pred = {
        "cause": "made_up", "activity": "roofing", "equipment": "ladder", "missing_control": "fall_protection",
        "evidence": {"cause": "not present", "activity": "roof", "equipment": "ladder", "missing_control": "not present"},
        "control_status": "explicit",
    }
    out = llm_extract.clean(pred, "A worker on a roof fell from a ladder.")
    assert out["cause"] == "other_unclear"
    assert out["activity"] == "roofing" and out["equipment"] == "ladder"
    assert out["missing_control"] == "none_unclear" and out["control_status"] == "unclear"
    assert out["evidence_ok"]["activity"] and not out["evidence_ok"]["cause"]
    assert out["invalid_fields"] >= 2


def test_keyword_rules_never_assign_control_from_cause_alone():
    assert baseline.keyword_predict("A worker fell from a roof.")["missing_control"] == "none_unclear"
    assert baseline.keyword_predict("He fell from a roof and was not wearing a harness.")["missing_control"] == "fall_protection"


def test_verify_citations_rejects_unretrieved_ids_and_fake_quotes():
    assert warn.verify_citations('See [A1]: "fell from the roof".', ["A1"], ["He fell from the roof today."])
    assert not warn.verify_citations("See [Z9].", ["A1"], ["x"])
    assert not warn.verify_citations('See [A1]: "he was wearing a harness".', ["A1"], ["He fell from the roof today."])


def test_fatality_classifier_does_not_equate_nonfatal_with_hospitalized():
    s = analysis.is_severe(pd.Series(["Fatal", "Nonfatal", "Hospitalized injury", "Non-hospitalized injury"]))
    assert s.tolist() == [True, False, True, False]


def test_wilson_interval_bounds_and_invalid_counts():
    lo, hi = analysis.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    with pytest.raises(ValueError):
        analysis.wilson(11, 10)


def test_duplicate_accident_rows_keep_narrative_fragments_and_do_not_drop_records(tmp_path):
    source = tmp_path / "source.csv"
    pd.DataFrame([
        {"summary_nr": "X1", "Abstract Text": "The worker was using a saw.", "Degree of Injury": "Fatal", "Event type": "Struck-by"},
        {"summary_nr": "X1", "Abstract Text": "The saw kicked back and struck the worker.", "Degree of Injury": "Fatal", "Event type": "Struck-by"},
        {"summary_nr": "X2", "Abstract Text": "A worker fell from a roof.", "Degree of Injury": "Nonfatal", "Event type": "Fall (from elevation)"},
    ]).to_csv(source, index=False)
    cfg = {"raw_csv": str(source), "columns": {"id": "summary_nr", "narrative": "Abstract Text", "degree": "Degree of Injury", "coded_extra": ["Event type"]}}
    records, diagnostics = data.load_records(cfg)
    assert len(records) == 2 and records.id.is_unique
    assert "saw kicked back" in records.loc[records.id == "X1", "text"].iloc[0]
    assert diagnostics["source_rows"] == 3 and diagnostics["repeated_id_groups"] == 1


def test_tfidf_retriever_suppresses_exact_and_near_duplicates():
    r = retrieval.Retriever("tfidf").fit(["A", "B", "C"], [
        "Worker fell from roof while installing sheeting.",
        "Worker fell from roof while installing sheeting.",
        "A worker was injured during a pipe inspection.",
    ])
    assert r.exact_duplicates_removed == 1
    hits = r.search("roof worker fell", k=3, near_duplicate_threshold=0.8)
    assert len(hits) == 2
    assert r.ids[hits[0][0]] == "A"


@pytest.fixture(scope="module")
def sample_pipeline():
    run("scripts/make_sample_data.py", "data")
    run("-m", "src.cli", "--config", "config.sample.yaml", "prepare")
    # These deterministic synthetic fixtures exercise scoring only and are never human ground truth.
    gold = pd.read_csv(ROOT / "data/sample/sample_gold_synthetic.csv", dtype=str).set_index("id")
    path = ROOT / "labels_sample/annotator1.csv"
    labels = pd.read_csv(path, dtype=str).fillna("").set_index("id")
    for field in ("cause", "activity", "equipment", "missing_control"):
        labels[field] = [gold.at[rid, field] for rid in labels.index]
    labels["missing_control_status"] = ["inferred" if value != "none_unclear" else "unclear" for value in labels.missing_control]
    labels.reset_index().to_csv(path, index=False)
    run("-m", "src.cli", "--config", "config.sample.yaml", "run-all")


def test_synthetic_pipeline_outputs_are_created(sample_pipeline):
    for filename in ("comparison.md", "comparison.csv", "task3_pairs.png", "retrieval_eval.md"):
        assert (ROOT / "results_sample" / filename).exists()
    manifest = json.loads((ROOT / "work_sample/index/manifest.json").read_text())
    assert manifest["backend_active"] == "tfidf"


def test_warning_is_grounded_and_unjudged_threshold_is_low_confidence(sample_pipeline, monkeypatch):
    monkeypatch.setenv("SAFETY_CONFIG", str(ROOT / "config.sample.yaml"))
    from src.app import app, store as app_store
    app_store.cache_clear()
    client = TestClient(app)
    response = client.post("/warn", json={"query": "Working in a deep trench next to a live road"})
    assert response.status_code == 200
    result = response.json()
    assert len(result["similar_accidents"]) == 3
    assert result["low_confidence"] and not result["threshold_calibrated"]
    source = pd.read_csv(ROOT / "work_sample/records.csv", dtype={"id": str}).set_index("id").text.to_dict()
    for accident in result["similar_accidents"]:
        assert accident["record_id"] in source
        assert accident["quote"] in source[accident["record_id"]]
    assert client.post("/warn", json={"query": "hi"}).status_code == 422
    assert client.get("/health").json()["retrieval_backend"] == "tfidf"
