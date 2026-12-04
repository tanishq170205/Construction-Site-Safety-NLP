# Submission checklist — Case 5

| Requirement | Status | Evidence / remaining action |
|---|---|---|
| Case 5 only; original assignment reviewed | Complete | PDF pages 5–6; see README |
| Correct Kaggle dataset acquired and schema inspected | Complete | `data/metadata/dataset_manifest.json`; raw data excluded from package |
| Duplicate IDs aggregated, no silent record loss | Complete | 4,847 rows → 4,844 unique IDs; repeated fragments combined |
| 150 + independent 50 annotation templates | Prepared, human work pending | `labels/annotator1.csv`, `labels/annotator2.csv`; panel IDs unavailable, seeded assumption documented |
| Taxonomy and detailed labelling guide | Complete | `src/schema.py`, `LABELLING_GUIDE.md` |
| Qwen local JSON extraction | Implemented, not run | Install/start Ollama and pull `qwen2.5:7b-instruct` |
| Keyword and TF-IDF Logistic Regression baselines | Implemented | Metrics require human labels |
| Field-level evidence checks, retries, resume | Implemented | `src/llm_extract.py`; no real LLM results available |
| Field-wise metrics and Cohen's kappa | Pending human labels | Label both templates and run `python -m src.cli run-all` |
| Task 3 severity, Wilson intervals, activity-cause | Partial | Fatal/Nonfatal verified; hospitalisation unavailable; activity-cause requires extraction |
| Dense BGE and hybrid retrieval tested on actual data | Complete | 4,824-doc index; `work/index/manifest.json` (not packaged) |
| 20-query top-three sheet | Complete, judgments pending | `labels/query_judgements.csv`, 60 blank relevance cells |
| Human P@3/MRR/nDCG and threshold calibration | Pending human judgments | Complete sheet then run `eval-queries` and `calibrate-threshold` |
| Local FastAPI /health and /warn checks | Complete | API TestClient: 200; short query: 422; low-confidence correctly set |
| Multilingual design | Complete | `docs/design_multilingual.md` |
| README, walkthrough, results, presentation notes | Complete | Root and `docs/` files |
| 14-slide editable PPTX | Complete | See `output/pptx/Case5_Presentation_Tanishq_Sharma.pptx` |
| Automated tests | Complete on synthetic fixtures | 9 passed; these do not validate model quality |
| Final ZIP and archive inspection | Complete | `rodic-site-safety-final.zip`; curated entries independently listed and checked |

## Required human actions before a results-complete academic submission

1. Tanishq: complete all 150 primary labels using the guide.
2. A genuinely independent second annotator: label the 50 overlap rows without seeing primary labels.
3. Install/start Ollama and pull `qwen2.5:7b-instruct`; run the extraction and evaluation pipeline.
4. Human-judge all 60 top-three rows for the selected active backend; then calibrate the warning threshold.
5. Regenerate model-dependent Task 3 outputs, final presentation metrics, and final ZIP after those results exist.
