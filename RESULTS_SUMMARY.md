# Results summary — Case 5

## Verified real-data results

- Source: [OSHA Accident and Injury Data — 2015–2017 (Kaggle)](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517).
- Retrieval date: 2026-12-03 UTC. SHA-256: `e09a2b4106e024a6dd909eba76f03fa444005e753792ce3bc659d53d617d7a23`.
- 4,847 CSV rows became 4,844 unique `summary_nr` records. Two repeated-ID groups (5 rows) were assembled, not dropped. Narratives and IDs were present for all unique records.
- Observed injury degree: 2,961 Fatal and 1,883 Nonfatal. Fatal share is 61.1% of this selected corpus; hospitalization is not separately coded.
- BAAI/bge-small-en-v1.5 loaded locally and encoded the corpus. Hybrid RRF index contains 4,824 unique narratives after exact duplicate removal (20 duplicates). No dense-to-TF-IDF fallback was used.
- On the same 20 queries, mean dense/TF-IDF all-corpus score Spearman correlation = 0.319; mean top-three overlap = 0.45 of 3; mean Jaccard = 0.10. These are ranking-consistency diagnostics only, not relevance or accuracy measures.
- The hybrid query sheet has 60 actual top-three results with scores and exact source quotes. All human relevance cells are blank. Threshold calibration is pending; API warnings remain low confidence.

## Pending results

- 150-record and independent 50-record human labels are blank. No extraction accuracy, macro F1, confusion matrix, raw agreement, or Cohen's kappa is reportable.
- Ollama was not installed/running and `qwen2.5:7b-instruct` was unavailable. No real LLM extraction was run; Task 3 activity-cause aggregation and coded-field consistency comparison therefore remain pending.
- Human retrieval judgments and calibrated threshold are pending. No Precision@3, Recall@3, MRR, or nDCG values are claimed.
- Synthetic test fixtures are used only by automated tests and are never reported as project results.

## Verification executed

- `python -m pytest -q tests`: 9 passed (synthetic plumbing fixtures only; 6 third-party deprecation warnings).
- `python -m compileall -q src tests scripts`: passed.
- Real API via TestClient: `/health` 200, `/warn` 200 with active hybrid and three records, short query 422. Response remains low confidence and has no unsupported controls.
- PPTX structural/layout finalizer: 14 slides, 14 notes parts, 2 editable charts; 0 findings and 0 warnings. Every slide was rendered and visually reviewed.
- Human fields: both annotation CSVs have zero completed labels; both retrieval sheets have zero human relevance judgments.

See `data/metadata/dataset_manifest.json`, `results/retrieval_rank_consistency.json`, and `SUBMISSION_CHECKLIST.md` for provenance and status detail.
