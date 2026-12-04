# Configuration reference

Configuration is YAML in `config.yaml`; pass another file with `--config`. All relative paths resolve from the repository root.

| Key | Meaning |
|---|---|
| `raw_csv` | Local path populated by `scripts/download_data.py`. Raw data is not included in the final ZIP. |
| `work_dir` | Prepared accident-level records, resumable JSONL extraction, and retrieval index. |
| `labels_dir` | Blank human annotation templates and retrieval relevance sheet. Protect completed labels. |
| `results_dir` | Metrics, plots, logs, and audit tables. |
| `queries_file` | The fixed 20-query test set. |
| `seed` | Reproducible random sample seed when panel IDs are unavailable. |
| `test_size`, `second_size` | 150 primary labels and 50 independent second-annotator overlap. |
| `test_ids_file` | Optional newline-separated panel-assigned IDs; unknown IDs cause preparation to stop. |
| `columns.id`, `columns.narrative`, `columns.degree` | Explicit dataset column mapping. Avoid heuristic column detection for this dataset. |
| `columns.coded_extra` | OSHA code labels retained for inspection/context and defensible consistency checks. |
| `severe_values` | Exact coded values counted as severe. This dataset is configured to count `Fatal`; `Nonfatal` does not establish hospitalisation. |
| `llm.backend`, `llm.model`, `llm.host` | Local Ollama connection and model. The default model is `qwen2.5:7b-instruct`. The mock backend exists only for automated plumbing tests. |
| `llm.retries`, `llm.timeout_seconds`, `llm.num_ctx` | Retry, request timeout, and context settings. Failed records are checkpointed with explicit errors. |
| `retrieval.backend` | `hybrid`, `dense`, or `tfidf`. A requested dense failure stops index building; no silent TF-IDF substitution occurs. |
| `retrieval.model` | Sentence-transformers model ID; initial candidate is `BAAI/bge-small-en-v1.5`. |
| `retrieval.k` | Results returned to the warning demo; default 3. |
| `retrieval.min_score` | Threshold on raw similarity, calibrated separately for the active backend from human judgements. Leave null until calibration. |
| `retrieval.threshold_calibrated` | Must remain false until calibration output has been reviewed and the corresponding value entered. |
| `retrieval.near_duplicate_threshold` | Pairwise cosine threshold for suppressing near-duplicate narratives during ranking. |

## Local services and privacy

Ollama must be running at the configured local host with the model already pulled. Text is posted only to that Ollama endpoint. Embedding inference uses the sentence-transformers library locally after model files are downloaded to the local cache. The download step requires Kaggle credentials on the machine; credentials are read only by the Kaggle CLI and must never be copied into this repository or ZIP.

`config.sample.yaml` uses the synthetic fixture and mock extraction only. It is not a configuration for producing real results.
