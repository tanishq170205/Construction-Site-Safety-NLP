# Construction Site Safety NLP

### Turning historical accident reports into actionable safety insights

**Author:** Tanishq Sharma
**Programme:** B.Tech, Electronics and Communication Engineering, IIIT Kota
**Case 5:** “Can past accident reports warn a site team before work starts?”

## Overview

I selected Case 5 to explore whether lessons in historical accident reports can be made easier to find before a crew starts a task. This project turns report narratives into structured safety information and retrieves similar incidents for a pre-task briefing.

A supervisor can describe planned work and review up to three historical OSHA reports, including each record ID, similarity score, original report excerpt, and any extracted control evidence. The prototype is local-first and is intended to support a supervisor’s review. It does not estimate the risk of a task or replace a site-specific safety assessment.

## Key features

- **Structured extraction:** Four fields are defined: cause, activity, equipment involved, and missing control. The taxonomy keeps an `unclear` value when a report does not support a confident label.
- **Evidence checks:** Extracted fields are checked against source text. Controls are distinguished as explicitly documented, inferred, or unclear; a cause prediction alone cannot establish a missing control.
- **Hybrid search:** BGE-small dense embeddings and TF-IDF rankings are combined using Reciprocal Rank Fusion (RRF).
- **Traceable results:** The warning response includes OSHA record IDs, raw similarity scores, verbatim report excerpts, and record-linked evidence.
- **Local application:** FastAPI serves the demonstration locally. The configured LLM path uses Ollama; no external LLM API is used.
- **Baselines and evaluation:** Keyword rules and TF-IDF with Logistic Regression are implemented alongside the LLM extraction pipeline.

## Technology

Python, Pandas, scikit-learn, Sentence Transformers, BGE-small, TF-IDF, Ollama, Qwen 2.5, FastAPI, and Pytest.

BGE-small was tested on the actual corpus. Qwen 2.5 is configured in the project but was not run in the available environment because Ollama was unavailable.

## Dataset

This project uses the specified [OSHA Accident and Injury Data (2015–2017)](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517) dataset. The raw CSV is not included in the repository; its source, schema, retrieval date, and checksum are recorded in [the dataset manifest](data/metadata/dataset_manifest.json).

| Dataset measure | Value |
|---|---:|
| Original CSV rows | 4,847 |
| Unique accident IDs after aggregation | 4,844 |
| Repeated-ID groups assembled from narrative fragments | 2 groups / 5 rows |
| Fatal records | 2,961 |
| Nonfatal records | 1,883 |
| Unique narratives in the retrieval index | 4,824 |

The retrieval index removed 20 exact duplicate narratives. It did not remove accident records from the prepared dataset. The source encodes only `Fatal` and `Nonfatal`; hospitalisation cannot be identified within the nonfatal records. Fatal share is 61.1% of this selected set of reports, not the probability of a fatal outcome during a task. The data also has no exposure denominator such as worker-hours or number of tasks.

## How it works

1. **Prepare the data:** Read the source’s explicit ID, narrative, injury-degree, and coded-context columns. Combine narrative fragments belonging to the same accident ID and retain the coded context.
2. **Extract fields:** Apply the fixed cause, activity, equipment, and missing-control taxonomy. The local Qwen extraction uses constrained JSON, allowed-value validation, evidence checks, retries, and resumable checkpoints.
3. **Compare methods:** Run the keyword and TF-IDF/Logistic Regression baselines against the same human-labelled records. Report field-wise metrics only when real human labels are complete.
4. **Retrieve incidents:** Search with dense embeddings, TF-IDF, or their hybrid RRF ranking. Suppress duplicate and near-duplicate results and preserve the source record IDs and quotations.
5. **Prepare a briefing:** Return up to three records with their evidence. Keep confidence low until people judge retrieval results and calibrate a threshold.

## Example

**Planned activity:** “Shuttering for a bridge pier at 8 m height with a crane working nearby.”

The following results came from the actual local hybrid index. The displayed score is raw dense cosine similarity; hybrid rank is determined by RRF.

| Rank | OSHA record ID | Similarity | Original report excerpt |
|---:|---:|---:|---|
| 1 | 220886956 | 0.694 | “The employee was working from a bridge/catwalk mounted on the crane and was using a personal fall arrest system (harness and lanyard) and a lifeline.” |
| 2 | 220910152 | 0.676 | “The employee was getting down from a catwalk and while climbing over the railing, he was crushed and killed by the crane bridge.” |
| 3 | 220925655 | 0.643 | “on January 23, 2017, an employee was picking up traffic control devices on a bridge.” |

These results have not been rated by a human. The third match is only weakly topical. The warning remains exploratory, and this example asserts no missing control unsupported by the reports.

## Current evaluation status

The real dataset and hybrid retrieval index were inspected and run. Across the 20-query set, the mean dense/TF-IDF score correlation was 0.319, mean top-three overlap was 0.45 records, and mean Jaccard overlap was 0.10. These figures describe agreement between ranking methods; they are not relevance or accuracy scores.

The 150-record annotation sheet and independent 50-record overlap sheet are prepared but blank. The panel’s assigned IDs were not supplied, so the sample uses a documented seed-42 assumption; it is not represented as a panel-assigned sample. The 60 hybrid retrieval results also await human judgments. Ollama and `qwen2.5:7b-instruct` were unavailable, so no Qwen extraction was run. Therefore, extraction accuracy, macro F1, Cohen’s kappa, human retrieval metrics, and activity–cause outcome analysis are pending. The automated tests use synthetic fixtures only and do not substitute for those results.

See [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) for execution details and [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) for remaining work.

## Installation and run

Use Python 3.10–3.12. Configure Kaggle access on your own machine; do not put credentials in this repository. Install Ollama separately and pull the configured local model:

```powershell
ollama pull qwen2.5:7b-instruct
ollama serve
```

From the repository root, install dependencies, download and prepare the dataset, then run the pipeline and local API:

```powershell
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m src.cli prepare
python -m src.cli run-all
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Complete `labels/annotator1.csv` and have an independent annotator complete `labels/annotator2.csv` before expecting extraction evaluation or Cohen’s kappa. After people rate the retrieval results in `labels/query_judgements.csv`, run:

```powershell
python -m src.cli eval-queries
python -m src.cli calibrate-threshold
```

Open `http://127.0.0.1:8000/` for the demo. The API provides `GET /health` and `POST /warn`; the latter accepts JSON such as `{"query":"Shuttering for a bridge pier at 8 m height with a crane working nearby."}`.

## Tests

Run the automated tests with:

```powershell
python -m pytest -q tests
```

The current suite has 9 passing tests. They use synthetic fixtures to check the software plumbing and do not establish model quality or human agreement. The code walkthrough is in [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md); the detailed labelling definitions are in [LABELLING_GUIDE.md](LABELLING_GUIDE.md); and the design for English, Hindi, and Marathi is in [docs/design_multilingual.md](docs/design_multilingual.md).

## Limitations

- Accident reports do not provide worker-hours or task counts, so they cannot establish which activity is inherently riskier.
- The dataset’s `Nonfatal` label does not say whether a worker was hospitalised.
- Narrative detail and reporting practices vary, and rare categories may have too little support for stable metrics.
- Retrieved incidents are evidence for review, not proof that their hazards or controls apply to a current site.
- Human annotation, Qwen extraction, and retrieval relevance evaluation remain to be completed.

## Authorship and acknowledgement

I am submitting this project as **Tanishq Sharma** and take responsibility for reviewing and explaining its methods and results. Claude was used during the original project scaffolding, and Codex later assisted with repository review, code refinement, documentation, and presentation preparation. Human annotation and relevance judgments remain blank until people complete them.
