# Construction Site Safety NLP
### Turning Historical Accident Reports into Actionable Safety Insights

**Author:** Tanishq Sharma

## Overview

Construction Site Safety NLP is a local-first Natural Language Processing system that analyzes historical construction accident reports and retrieves similar incidents to support safer pre-task planning.

It transforms unstructured accident narratives into structured safety information, helping site supervisors identify potential hazards and review relevant historical incidents before starting work.

## Key Features

- **Accident Information Extraction:** Identifies incident causes, activities, equipment, and missing safety controls.
- **Semantic Search:** Finds similar accident reports using dense embeddings.
- **Hybrid Retrieval:** Combines BGE-small embeddings and TF-IDF using Reciprocal Rank Fusion.
- **Evidence-Based Results:** Displays OSHA record IDs, similarity scores, and original report excerpts.
- **Local Processing:** Keeps NLP inference and retrieval workflows local.
- **REST API:** Provides incident retrieval through FastAPI.

## Tech Stack

Python · BGE-small · TF-IDF · Qwen 2.5 · Scikit-learn · Ollama · FastAPI · Pandas · Pytest

## Dataset

Uses the [OSHA Accident and Injury Data (2015–2017)](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517).

| Metric | Value |
|---|---:|
| Original records | 4,847 |
| Unique accident IDs | 4,844 |
| Fatal records | 2,961 |
| Nonfatal records | 1,883 |
| Unique indexed narratives | 4,824 |

## How It Works

1. **Data Preparation:** Cleans accident records, aggregates fragmented narratives, and removes duplicates.
2. **Information Extraction:** Structures accident narratives into predefined safety categories.
3. **Embedding Generation:** Converts narratives into semantic vector representations using BGE-small.
4. **Hybrid Retrieval:** Combines semantic and keyword-based rankings using RRF.
5. **Safety Insights:** Returns relevant historical incidents with supporting evidence.

## Example

**Planned Activity:**

"Shuttering for a bridge pier at 8 m height with a crane working nearby."

The system retrieves the top three related OSHA incidents, including:

| OSHA Record ID | Similarity |
|---|---:|
| 220886956 | 0.694 |
| 220910152 | 0.676 |
| 220925655 | 0.643 |

Each result includes its original report excerpt to help supervisors review historical safety incidents.

## Installation

```bash
pip install -r requirements.txt

ollama pull qwen2.5:7b-instruct
ollama serve

python scripts/download_data.py
python -m src.cli prepare
python -m src.cli run-all

uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` to access the application.

## Testing

```bash
python -m pytest -q tests
```

Currently, 9 automated tests pass using synthetic fixtures.

## Future Improvements

- Complete human-based extraction and retrieval evaluation.
- Calibrate retrieval confidence thresholds.
- Improve multilingual accident report processing.
- Expand historical safety datasets.
- Improve context-aware incident matching.

**Note:** This is a decision-support prototype, not a replacement for professional site-specific safety assessments. Human evaluation and model-quality validation remain ongoing.

---

**Tanishq Sharma**  
B.Tech, Electronics and Communication Engineering  
IIIT Kota