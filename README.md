# Construction Site Safety NLP

### Turning Historical Accident Reports into Actionable Safety Insights

**Author:** Tanishq Sharma
**B.Tech:** Electronics and Communication Engineering, IIIT Kota
**Case 5:** “Can past accident reports warn a site team before work starts?”

## Overview

I chose this case to make lessons in historical accident reports easier to find before a crew starts work. The project structures report narratives into safety fields and retrieves similar incidents for a pre-task briefing.

A supervisor can describe planned work and review up to three historical OSHA reports, with record IDs, similarity scores and original excerpts. The system is a local-first decision-support prototype; it does not estimate task risk or replace a site-specific safety assessment.

## Key features

- **Accident information extraction:** Cause, activity, equipment involved and missing control, using a fixed taxonomy with an `unclear` option.
- **Evidence checks:** Extracted fields are checked against report text. Controls are marked explicit, inferred or unclear; a predicted cause alone does not establish a missing control.
- **Semantic and hybrid search:** BGE-small dense embeddings, TF-IDF, and Reciprocal Rank Fusion (RRF).
- **Traceable results:** Record IDs, raw similarity scores, verbatim report excerpts and record-linked evidence.
- **Local application:** FastAPI provides the local demonstration. Ollama is the configured local LLM runtime.
- **Baselines:** Keyword/rule extraction and TF-IDF with Logistic Regression are implemented for comparison.

## Technology

Python, Pandas, scikit-learn, Sentence Transformers, BGE-small, TF-IDF, Ollama, Qwen 2.5 and FastAPI.

BGE-small was run on the actual corpus. Qwen 2.5 is configured, but it was not run because Ollama was unavailable in the execution environment.

## Dataset

The project uses the [OSHA Accident and Injury Data (2015–2017)](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517). The raw file is not tracked in Git. Its source, retrieval date, schema and checksum are recorded in `data/metadata/dataset_manifest.json`.

| Metric | Value |
|---|---:|
| Original CSV rows | 4,847 |
| Unique accident IDs after aggregation | 4,844 |
| Repeated-ID groups assembled from narrative fragments | 2 groups / 5 rows |
| Fatal records | 2,961 |
| Nonfatal records | 1,883 |
| Unique narratives in retrieval index | 4,824 |

The retrieval index removed 20 exact duplicate narratives; it did not remove accident records. This source only distinguishes `Fatal` from `Nonfatal` and does not identify hospitalisation among nonfatal cases. It also lacks an exposure denominator such as worker-hours or task counts. The 61.1% fatal share describes this selected file, not the chance of a fatal accident during planned work.

## How it works

1. **Prepare records:** Use the source’s explicit ID, narrative, injury-degree and coded-context columns. Combine narrative fragments with the same accident ID.
2. **Extract fields:** Apply the fixed cause, activity, equipment and missing-control taxonomy. The configured local Qwen path uses constrained JSON, allowed-value validation, source-evidence checks, retries and resumable checkpoints.
3. **Compare methods:** Evaluate keyword, TF-IDF/Logistic Regression and available LLM predictions on the same human-labelled records, with field-wise metrics.
4. **Retrieve incidents:** Search using dense embeddings, TF-IDF or hybrid RRF. Suppress duplicate and near-duplicate matches and preserve record IDs and source quotations.
5. **Support a briefing:** Return up to three incidents and their evidence. The warning stays low confidence until people judge the results and calibrate a threshold.

## Example

**Planned activity:** “Shuttering for a bridge pier at 8 m height with a crane working nearby.”

These are the actual top-three results from the local hybrid index. The scores are raw dense cosine similarities; hybrid order is determined by RRF.

| OSHA record ID | Similarity |
|---:|---:|
| 220886956 | 0.694 |
| 220910152 | 0.676 |
| 220925655 | 0.643 |

Each result includes a verbatim source excerpt in the application. The third result is only weakly topical. The matches have not been human-rated, so no missing control is asserted from this example and the warning remains exploratory.

## Current evaluation status

The 150-record annotation sheet and an independent 50-record overlap sheet are prepared but blank. The panel’s assigned IDs were not available, so the sample uses a reproducible seed of 42; it is not represented as the panel-assigned sample. The 60 hybrid retrieval results also await human judgments. Relevance values should be entered as **0** (unrelated), **1** (partially relevant) or **2** (strongly relevant).

On the 20-query set, the mean dense/TF-IDF score correlation was 0.319, the mean top-three overlap was 0.45 records, and the mean Jaccard overlap was 0.10. These values compare ranking methods; they are not relevance or accuracy metrics.

Ollama and `qwen2.5:7b-instruct` were unavailable, so no Qwen extraction was run. Extraction accuracy, macro F1, Cohen’s kappa, human retrieval metrics and activity–cause fatality analysis therefore remain unreported. The automated tests use synthetic fixtures only; they do not substitute for real model results or human labels.

## Installation and run

Use Python 3.10–3.12. Configure Kaggle access outside this repository. Install Ollama separately and pull the configured model:

```bash
ollama pull qwen2.5:7b-instruct
ollama serve
```

From the repository root, install dependencies, download and prepare the data, run the pipeline, and start the local API:

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m src.cli prepare
python -m src.cli run-all
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Complete `labels/annotator1.csv` and have an independent person complete `labels/annotator2.csv` before expecting extraction metrics or Cohen’s kappa. After human reviewers rate the results in `labels/query_judgements.csv`, run:

```bash
python -m src.cli eval-queries
python -m src.cli calibrate-threshold
```

Open `http://127.0.0.1:8000/` to use the demo. The API provides `GET /health` and `POST /warn`. Intended LLM inference and retrieval stay local; accident narratives are not sent to an external LLM API.

## Tests and limitations

Run tests with `python -m pytest -q tests`. The current suite has 9 passing tests using synthetic fixtures. They check software plumbing, not model quality or human agreement.

Accident reports cannot establish which activity is inherently riskier without exposure data. Reporting practices, narrative detail, label uncertainty and rare categories also limit interpretation. Historical matches are evidence for review, not proof that a hazard or control applies at a new site.

## Authorship

I am submitting this project as **Tanishq Sharma** and take responsibility for reviewing and explaining its methods and results. Claude was used during the original project scaffolding; Codex later assisted with code review and refinement, documentation, and presentation preparation. Human annotations and retrieval judgments remain blank until people complete them.
