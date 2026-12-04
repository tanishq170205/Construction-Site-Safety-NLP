# Construction Site Safety NLP

**Case 5 — “Can past accident reports warn a site team before work starts?”**  
**Author: Tanishq Sharma**

## About this project

I chose this case because accident reports contain lessons that crews can use, but those lessons are often buried in long narratives. I built a local-first prototype that turns report text into a small set of safety fields and retrieves similar incidents for a pre-task briefing.

For each report, the project is designed to identify its **cause**, **activity**, **equipment**, and **missing control**. A supervisor can describe planned work and review up to three related OSHA reports, their record IDs, similarity scores, source quotations, and any control evidence supported by those reports.

The tool helps prepare a briefing. It does not calculate the risk of a task, establish that an old hazard applies to a new site, or replace a site-specific assessment.

## Dataset and verified results

I downloaded the assignment’s specified [OSHA Accident and Injury Data — 2015–2017](https://www.kaggle.com/datasets/ruqaiyaship/osha-accident-and-injury-data-1517) dataset. The original CSV has 4,847 rows and 4,844 unique `summary_nr` accident IDs. Two repeated-ID groups contain narrative fragments; the pipeline joins each group into one accident record. The data manifest records the source, retrieval date, schema and checksum. The Kaggle listing does not specify a license, so the raw CSV is not included in the submission files.

| Check | Result |
|---|---:|
| Unique accident IDs after aggregation | 4,844 |
| Repeated-ID groups assembled | 2 groups / 5 source rows |
| Event-date range | 2015-07-01 to 2017-08-10 |
| Fatal records | 2,961 |
| Nonfatal records | 1,883 |
| Fatal share of this selected file | 61.1% |
| Blank or unknown Construction End Use | 3,817 IDs |

The file only records `Fatal` and `Nonfatal`. It does not identify hospitalisation among nonfatal cases, and it has no worker-hour or task-exposure denominator. The 61.1% figure describes this selected set of reports; it is not the probability that a planned task will result in a fatality.

BGE-small was loaded locally and used to encode the accident narratives. The hybrid index combines dense BGE and TF-IDF rankings using reciprocal rank fusion. It contains 4,824 unique narratives after 20 exact duplicate texts were removed. On the 20-query set, the mean dense/TF-IDF score correlation was 0.319, the average top-three overlap was 0.45 records, and mean Jaccard overlap was 0.10. These are comparisons between retrieval rankings; they do not measure whether a result is relevant.

The configured Qwen model was not run because Ollama was unavailable in the execution environment. Human annotation and retrieval judgments are also not complete. For that reason, extraction accuracy, macro F1, Cohen’s kappa, retrieval relevance metrics and the activity–cause fatality analysis are not reported as results. More detail is in [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md).

## How the project works

1. **Prepare the source data.** The loader uses the dataset’s explicit ID, narrative and injury-degree columns, preserves coded context, joins split narrative fragments by accident ID, and checks missing values and duplicates.
2. **Structure accident narratives.** A fixed taxonomy defines cause, activity, equipment and missing control. A control can be explicitly documented, reasonably inferred, or unclear. The system requires field-level evidence and does not assign a control just because a cause was predicted.
3. **Compare extraction methods.** The project includes local Ollama JSON extraction with the configured `qwen2.5:7b-instruct` model, a keyword/rule baseline, and TF-IDF with Logistic Regression. The LLM implementation validates JSON, allowed values and source evidence, retries failures, and resumes from checkpoints. Evaluation uses the same human-labelled records for each method and avoids scoring an out-of-fold prediction on a record used to train that fold.
4. **Describe recorded severity carefully.** The Task 3 analysis is designed to report fatal counts and fatal shares for activity–cause groups, with 95% Wilson intervals and a minimum sample-size filter. Only `Event type` is mapped to cause for a limited coded consistency check. Other coded fields are treated as context, not as matching activity or cause labels.
5. **Retrieve briefing evidence.** The local retrieval system supports dense, TF-IDF and hybrid search. It removes exact duplicate narratives, suppresses near duplicates, preserves record IDs and source quotations, attributes each displayed control to its supporting reports, and stays in low-confidence mode until a threshold is calibrated with human judgments.

The extraction taxonomy and boundaries are in [LABELLING_GUIDE.md](LABELLING_GUIDE.md). Configuration details are in [docs/configuration.md](docs/configuration.md), the multilingual design is in [docs/design_multilingual.md](docs/design_multilingual.md), and the implementation walkthrough is in [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md).

## Annotation status

The assignment’s panel-specific sample IDs were not available. I prepared the 150-record primary sheet using a reproducible seed of 42 and selected a 50-record overlap for a genuinely independent second annotator. This is a documented sampling assumption, not a claim that these are panel-assigned records. Both sheets are blank and ready for people to complete; no human labels or agreement scores have been invented. See [labels/SAMPLING_NOTE.md](labels/SAMPLING_NOTE.md) and the labelling guide.

The 20-query set has produced 60 top-three results in [labels/query_judgements.csv](labels/query_judgements.csv). The relevance field is blank for human review. A separate TF-IDF judging sheet is in `labels/query_judgements_tfidf.csv`. The [judging guide](docs/retrieval_judging_guide.md) defines 0 (unrelated), 1 (partially relevant) and 2 (strongly relevant).

## Example warning

Query: “Shuttering for a bridge pier at 8 m height with a crane working nearby.”

These are the actual top-three results from the local hybrid index. Scores are raw dense cosine similarities; hybrid rank is determined by reciprocal rank fusion.

| Rank | OSHA record | Score | Verbatim report excerpt |
|---:|---:|---:|---|
| 1 | 220886956 | 0.694 | “The employee was working from a bridge/catwalk mounted on the crane and was using a personal fall arrest system (harness and lanyard) and a lifeline.” |
| 2 | 220910152 | 0.676 | “The employee was getting down from a catwalk and while climbing over the railing, he was crushed and killed by the crane bridge.” |
| 3 | 220925655 | 0.643 | “on January 23, 2017, an employee was picking up traffic control devices on a bridge.” |

These matches have not yet been judged by a person. The third result is only weakly topical. No missing control is asserted from this example, and the app marks it as exploratory because the confidence threshold has not been calibrated.

## Install and run

Use Python 3.10–3.12. Configure Kaggle access on your own machine without copying credentials into this project. Install Ollama separately and pull the configured model before running extraction:

```powershell
ollama pull qwen2.5:7b-instruct
ollama serve
```

Then run the project workflow from the repository root:

```powershell
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m src.cli prepare
python -m src.cli run-all
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Before expecting evaluation metrics, complete `labels/annotator1.csv` and arrange for an independent annotator to complete `labels/annotator2.csv`. After reviewing the retrieved results, enter human judgments and run:

```powershell
python -m src.cli eval-queries
python -m src.cli calibrate-threshold
```

Open `http://127.0.0.1:8000/` for the demo. The API also exposes `GET /health` and `POST /warn`; the latter accepts JSON such as `{"query":"Shuttering for a bridge pier at 8 m height with a crane working nearby."}`. All intended LLM inference and retrieval are local; accident narratives are not sent to an external LLM API.

## Tests and limitations

Run the automated plumbing tests with `python -m pytest -q tests`. The current suite has 9 passing tests and uses synthetic fixtures only. It checks code paths; it does not validate model quality or create human ground truth. `python -m compileall -q src tests scripts` also passed during project verification.

The remaining research results depend on real human annotation and judgments, plus a local Qwen run. The dataset also cannot establish comparative activity risk without exposure data. See [docs/task3_caveats.md](docs/task3_caveats.md) for the interpretation limits and [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) for outstanding work.

## Authorship

I am submitting this project as **Tanishq Sharma** and take responsibility for reviewing and explaining its methods and results. Claude was used during the original project scaffolding; Codex later assisted with repository review, code refinement, documentation and presentation preparation. I have kept the reported results tied to the actual dataset and run outputs, and the human annotation and relevance fields blank until people complete them.
