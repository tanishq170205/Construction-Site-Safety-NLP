# Construction Site Safety NLP
### Turning Historical Accident Reports into Actionable Safety Insights

**Author:** Tanishq Sharma  

## Why I selected Case 5

Out of the five case studies, I selected **Case 5: Site Safety from Accident Reports — “Can past accident reports warn a site team before work starts?”** I chose it because construction accident reports contain practical lessons, but those lessons are often buried in unstructured narratives. This case offered an opportunity to apply NLP, information extraction and evidence-based retrieval to a real construction-safety problem: helping site teams review relevant past incidents before beginning a task.

The goal is to turn historical accident narratives into structured safety information and retrieve similar incidents for a planned activity, so supervisors can use evidence from previous events during pre-task planning.

## Overview

Construction Site Safety NLP is a local-first system for analysing historical construction accident reports and retrieving similar incidents to support safer pre-task planning. It extracts structured information about incident causes, activities, equipment and missing safety controls, then searches the historical reports for relevant examples.

The system is designed as a decision-support tool for site supervisors. It does not replace professional judgement or a site-specific risk assessment.

## Key Features

- **Accident information extraction:** Identifies incident causes, activities, equipment and missing safety controls from accident narratives.
- **Semantic search:** Finds related accident reports using dense embeddings.
- **Hybrid retrieval:** Combines BGE-small embeddings and TF-IDF rankings using Reciprocal Rank Fusion (RRF).
- **Evidence-based results:** Returns OSHA record IDs, similarity scores and original report excerpts.
- **Local processing:** Runs the language model and retrieval workflow locally through Ollama.
- **REST API:** Exposes incident retrieval through FastAPI.

## Tech Stack

Python · Qwen 2.5 · Ollama · BGE-small · TF-IDF · Scikit-learn · FastAPI · Pandas · Pytest

## Dataset

The project uses the [OSHA Accident and Injury Data (2015–2017)](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517).

| Metric | Value |
|---|---:|
| Original records | 4,847 |
| Unique accident IDs | 4,844 |
| Fatal records | 2,961 |
| Nonfatal records | 1,883 |
| Fatal share of selected reports | 61.1% |
| Unique indexed narratives | 4,824 |

The dataset contains reported incidents, not the total number of workers or hours exposed to each activity. Its fatal/nonfatal distribution should therefore not be interpreted as the real-world risk of an activity.

## How It Works

1. **Data preparation:** Cleans the accident records and combines narrative fragments that share an accident ID. Exact duplicate narratives are removed only from the retrieval index.
2. **Information extraction:** Uses a locally hosted Qwen 2.5 model to structure narratives into the predefined safety categories.
3. **Embedding generation:** Converts narratives into semantic vectors using BGE-small.
4. **Hybrid retrieval:** Combines semantic and keyword-based rankings using Reciprocal Rank Fusion.
5. **Safety insights:** Returns relevant historical incidents with their record IDs and original narrative excerpts for review.

## Example

**Planned activity:**

> Shuttering for a bridge pier at 8 m height with a crane working nearby.

The retrieval interface returns the three highest-ranked related OSHA incidents. An example output from the current index is:

| OSHA Record ID | Similarity |
|---|---:|
| 220886956 | 0.694 |
| 220910152 | 0.676 |
| 220925655 | 0.643 |

Each result includes its original report excerpt so that a supervisor can inspect the source evidence rather than relying only on a generated summary. Similarity scores indicate ranking strength; they are not probabilities of an accident occurring.

## Installation and Usage

### 1. Install dependencies

```bash
python -m venv .venv
```

Activate the environment, then install the requirements:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the local language model

Install Ollama, then run:

```bash
ollama pull qwen2.5:7b-instruct
ollama serve
```

Keep the Ollama service running in a separate terminal.

### 3. Download and prepare the dataset

```bash
python scripts/download_data.py
python -m src.cli prepare
```

### 4. Run the processing pipeline

```bash
python -m src.cli run-all
python scripts/export_severity_counts.py
```

### 5. Start the API

```bash
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) to access the application.

## Testing

Run the automated test suite:

```bash
python -m pytest -q tests
```

Currently, **9 automated tests pass** using synthetic fixtures. These tests verify application and pipeline components; they do not by themselves establish model performance on the full OSHA dataset.

## Evaluation Status and Limitations

- The primary 150-record annotation set and its 50-record overlap are used for the annotation and agreement workflow. Report raw agreement and Cohen’s kappa by field only after the second annotator has independently completed and locked their labels. See `results/agreement.md` and `results/annotation_disagreements.csv` for the current agreement outputs, where available.
- Keyword and TF-IDF + Logistic Regression comparisons are recorded in `results/comparison.md`. A 50-record Qwen preflight was run in Colab, but 42 rows contained invalid fields. The full Qwen extraction run and final Qwen comparison remain pending.
- The hybrid retrieval judging sheet contains 60 relevance ratings (20 queries × top 3). Its provisional Precision@3 is 0.917; these ratings are not independent human judgements. See `results/retrieval_eval.md` and `results/retrieval_judgement_provenance.md`. The TF-IDF judging sheet is not yet complete, so a human-evaluated comparison between the two retrieval methods is not available. The relevance scale is: 0 = unrelated, 1 = partially relevant, and 2 = strongly relevant.
- Dense/TF-IDF ranking diagnostics report a mean score correlation of 0.319, mean top-three overlap of 0.45, and mean Jaccard similarity of 0.10. These figures compare ranking consistency; they are not relevance or accuracy scores.
- The source data provides Fatal and Nonfatal values. Counts are available in `results/task3_severity_counts.csv`; hospitalization is not available as a separate outcome in this dataset.
- The activity–cause analysis remains pending until complete, validated cause and activity extractions are available.
- The assignment's panel-provided 150 record IDs were not supplied. Any locally selected 150-record sample must be described as a reproducible sample, not as the panel-assigned test set.

## Case Study Materials

- [Labelling guide](LABELLING_GUIDE.md)
- [Multilingual design](docs/design_multilingual.md)
- [Task 3 interpretation and caveats](docs/task3_caveats.md)
- [Presentation](output/pptx/Case5_Submission_Tanishq_Sharma.pptx)

The presentation should be read with the evaluation limitations above: the full Qwen comparison and independent human retrieval judgements are not yet complete.

## Future Improvements

- Complete and validate the full local-model extraction run.
- Finish independent human annotation and retrieval relevance evaluation.
- Compare hybrid and TF-IDF retrieval using the same human-judged query set.
- Calibrate retrieval confidence thresholds using an appropriate validation set.
- Improve processing of multilingual accident reports, including Hindi and Marathi.
- Expand the historical safety dataset and improve context-aware incident matching.

---

**Tanishq Sharma**  \
B.Tech, Electronics and Communication Engineering  \
IIIT Kota
