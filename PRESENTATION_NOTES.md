# Presentation explanation guide

The 14-slide deck uses only verified source counts and the real local retrieval run. Speaker notes include per-slide cues and source provenance.

1. **Title:** State the decision question: can incident narratives inform a pre-task briefing?
2. **Problem:** Reports preserve lessons but free-text makes repeat hazards difficult to find.
3. **Design:** Show the local flow: OSHA report → validated structured extraction → searchable evidence → task-specific retrieval.
4. **Data:** Explain source row versus unique accident ID counts and why repeated narrative fragments were assembled. Fatal share describes this curated file only.
5. **Preparation:** Distinguish the four extracted fields and the explicit / inferred / unclear control status.
6. **Human labels:** The sheets are intentionally blank; do not call a template ground truth. Seed 42 is an assumption because panel IDs were not supplied.
7. **LLM:** Explain constrained JSON, allowed values, evidence spans, retry, and checkpointing. Qwen is implemented but was not run because Ollama was unavailable.
8. **Baselines:** Keyword rules are transparent; TF-IDF + Logistic Regression is a genuine learned baseline. Both require common held-out human labels.
9. **Evaluation:** Report field-wise metrics only after labels. Rare support is unstable; out-of-fold prediction prevents test-record label leakage.
10. **Severity:** Fatal/Nonfatal is the source coding. Hospitalization cannot be recovered from Nonfatal. No activity-cause chart is shown without extraction.
11. **Retrieval:** BGE dense and TF-IDF are fused with reciprocal rank fusion. The observed rank agreement numbers compare systems, not relevance.
12. **Demo:** Similarity is raw dense cosine; ranking uses hybrid rank fusion. Quotes are exact spans. Keyword labels are provisional and no controls are asserted. Confidence stays low until humans judge results.
13. **Multilingual:** Preserve original text; normalize/transliterate as parallel views; use multilingual retrieval and local models; measure performance separately by language.
14. **Conclusion:** The prototype supports evidence retrieval for briefings. It does not estimate task risk. List human labeling/judging and local Ollama as remaining steps.
