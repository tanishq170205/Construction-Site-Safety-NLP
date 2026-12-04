# Code walkthrough: Case 5 construction site safety NLP

Author / submitter: **Tanishq Sharma**

This guide follows one incident from the Kaggle CSV through extraction and into a pre-task warning. It is intended to make each module explainable during evaluation.

## End-to-end flow

```text
Kaggle CSV
   │ scripts/download_data.py -> checksum + schema manifest
   ▼
src.data.load_records -> one row per unique summary_nr; narrative fragments joined
   ├── src.data.write_label_sheets -> blank 150 / 50 human annotation templates
   ├── src.llm_extract.run -> local Ollama JSONL predictions, resumable by ID
   ├── src.baseline -> keyword and TF-IDF/Logistic Regression predictions
   ├── src.evaluate -> human-label metrics, per-class support, confusion and error files
   ├── src.analysis -> fatal-share tables, Wilson intervals, mapped coded checks
   └── src.retrieval -> dense / TF-IDF / RRF index with manifest
            ▼
       src.warn.build_warning -> top records, original quotations, evidence-linked controls
            ▼
       src.app -> local FastAPI UI and JSON endpoint
```

## Files and responsibilities

### `src/schema.py` — the label contract

`CAUSES`, `ACTIVITIES`, `EQUIPMENT`, and `CONTROLS` define the allowed values and short definitions. `OPTIONS` groups those mappings by field; `FIELDS` is the required four-field order; `UNKNOWN` defines safe unclear values. This is intentionally a small single-label taxonomy. New labels should be introduced only with a reviewed guide change and a relabeling plan.

### `src/config.py` — portable paths and settings

`load()` reads YAML. `P()` resolves relative paths from the repository root and creates output directories for work, labels, and results. This keeps scripts independent of the current shell directory. `config.yaml` is the real-data configuration; `config.sample.yaml` is explicitly synthetic and mock-only.

### `scripts/download_data.py` — reproducible acquisition

The script calls the Kaggle CLI for `ruqaiyaship/osha-accident-and-injury-data-1517`, copies the dataset CSV to the configured raw-data path, and writes source URL, retrieval timestamp, row/ID counts, date range, schema/missingness, value dictionaries, and SHA-256 checksums. It never reads or copies credential contents. The final ZIP excludes raw data and credentials.

### `src/data.py` — accident-level records and blind labels

- `_norm()` supports predictable coded-column names.
- `_detect()` uses conservative candidate names; missing IDs or narratives raise a clear error instead of choosing an arbitrary longest text column.
- `load_records()` validates IDs and narrative presence. It aggregates repeated `summary_nr` rows: distinct fragments stay in source order, repeated tails are skipped, and coded fields use the first non-empty value. It reports source rows, unique IDs, repeated IDs, invalid IDs, and empty narratives.
- `save_records()` and `read_records()` persist a stable prepared CSV so every downstream command uses identical accident IDs.
- `split_ids()` uses panel IDs if provided and errors if any are absent. Otherwise it draws a reproducible seeded sample and records the assumption.
- `write_label_sheets()` writes only ID, narrative, four labels, control-status metadata, and notes. Existing files are preserved.
- `load_labels()` checks allowed values, completeness, status consistency, and unique IDs before evaluation.

### `src/llm_extract.py` — structured local extraction

`json_schema()` constrains the response fields and label enums. The system prompt requires evidence quotes for cause, activity, equipment, and missing control; the latter also has `explicit`, `inferred`, or `unclear` status. `_call_ollama()` sends a local `/api/chat` request with temperature zero. `clean()` verifies allowed labels and exact quote inclusion, downgrades unsupported labels to their unclear value, and refuses an ungrounded control. `extract_one()` retries malformed, invalid, and failed outputs. `run()` skips checkpointed IDs and flushes each JSONL record, so interruption does not discard completed work. `load()` tolerates malformed checkpoint lines but logs them.

The `mock` backend only exercises tests; it is not a model result. The real config preflights `/api/tags` and stops before extraction if Ollama or the named model is missing.

### `src/baseline.py` — two comparison baselines

- `keyword_predict()` counts ordered regular-expression matches for cause, activity, and equipment. It assigns a missing control only when the narrative contains a direct support phrase; it never maps cause to a presumed control.
- `_pipe()` creates a word unigram/bigram TF-IDF vectorizer plus class-balanced Logistic Regression.
- `tfidf_cv()` produces stratified out-of-fold predictions. Each record's label is excluded from its model fit. If a field has only one observed class, the fold cannot estimate generalization and the prediction is missing instead of copying the gold label.
- `tfidf_fit_predict()` is for downstream descriptive use after all labels are available; do not use its in-sample outputs as the evaluation score.

### `src/evaluate.py` — field-by-field validation

`score()` compares only IDs with predictions. `comparison()` scores keyword, TF-IDF out-of-fold, and available LLM outputs against annotator 1. It writes accuracy, macro F1, scored N, class distributions, per-class scores, confusion matrices, all misclassified records, and evidence validation rates. Supports below five are flagged as unstable. `agreement()` compares the independent annotator 2 labels on overlapping IDs, writing raw agreement, Cohen's kappa, and disagreement records for each of the four required fields.

The outputs are intentionally not generated until human labels pass vocabulary and completeness checks.

### `src/analysis.py` — Task 3 descriptive outcome analysis

`is_severe()` counts fatality and explicitly coded hospitalisation only; in this dataset, the exact severity classes are Fatal/Nonfatal, so only Fatal can be calculated. `wilson()` gives a binomial 95% Wilson interval. `task3()` joins unique accident outcomes with extraction labels, aggregates activity/cause fatal share, and marks cells below the minimum sample size. `consistency()` compares extracted cause only with mapped `Event type` classes; it reports coverage and subset accuracy. It does not compare unrelated fields or call coded agreement model accuracy.

### `src/retrieval.py` — local search index

`Retriever.fit()` removes exact duplicate narratives, fits word TF-IDF, and optionally computes normalized sentence-transformer embeddings. If dense retrieval was requested and model loading fails, it raises an error and marks the backend unavailable; it does not substitute TF-IDF. `search()` ranks by dense cosine, TF-IDF cosine, or reciprocal-rank fusion (RRF) of both rankings. Returned similarity is the raw cosine used for thresholding; RRF rank score is reported separately. Greedy document-to-document cosine filtering suppresses near duplicates. `save()` writes index components and a manifest containing active backend, model, record count, duplicates removed, and an ID checksum. `load()` validates component alignment and refuses a missing dense index.

### `src/warn.py` — evidence-grounded warning assembly

`Store` loads records, extraction labels, index backend, and threshold configuration. When extraction is absent, keyword cause/activity labels can support retrieval display, but missing controls stay unclear. `best_sentences()` selects an unmodified source sentence. `build_warning()` verifies each record ID, evidence quote, and control status; groups explicit and inferred controls separately; returns raw similarity, threshold state, backend, and weak-match messaging. Until human relevance judgements calibrate a threshold, all results are marked exploratory. `verify_citations()` is a helper for checking quoted spans and IDs; the API returns structured evidence directly rather than generating free-form claims.

### `src/app.py` — local demonstration

The FastAPI UI submits to `POST /warn`; Pydantic limits input length and short input returns a validation error. `GET /health` reports index readiness, active backend, record count, and whether the threshold is calibrated. The UI uses text nodes rather than injecting report text as HTML. The intended data path is local to the user's machine: browser to local FastAPI to local index/Ollama.

### `src/cli.py` — reproducible commands

`inspect` validates schema and missingness; `prepare` creates records and annotation sheets; `extract` resumes local inference; `evaluate` waits for completed human labels; `analyze` refuses partial extraction; `index` builds the configured backend; `warn` displays one warning; `eval-queries` generates/preserves the 20-query judging sheet and evaluates complete human judgements; `calibrate-threshold` selects a candidate threshold by maximum Youden J and documents that it needs held-out validation; `run-all` continues independent steps while clearly marking blocked downstream tasks.

### Supporting content

- `LABELLING_GUIDE.md` fixes definitions and boundary decisions.
- `docs/task3_caveats.md` explains outcome and rate interpretation.
- `docs/design_multilingual.md` answers Task 5 with a concrete local architecture.
- `docs/retrieval_judging_guide.md` defines 0/1/2 relevance judgments.
- `scripts/make_sample_data.py` and `data/sample/` contain explicitly synthetic fixtures. They never fill the real label templates.
- `tests/test_smoke.py` checks validation, aggregation, retrieval, API, and synthetic end-to-end plumbing. Passing these tests does not establish real model quality.

## Execution state and what a result means

The real data was acquired and prepared, BGE-small loaded and encoded locally, and the hybrid index plus 20-query judging sheet were generated. Ollama was unavailable, so no Qwen extraction, model accuracy, or activity/cause fatality table is claimed. Human kappa and human relevance metrics remain pending. See `RESULTS_SUMMARY.md` and `SUBMISSION_CHECKLIST.md` for the exact completion boundary.
