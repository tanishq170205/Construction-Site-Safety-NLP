# Case 5 written design: English, Hindi, Marathi near-miss records

## Design goal and operating boundary

The company has only a few hundred near-miss notes in English, Hindi, Marathi, and code-mixed forms. The goal is to make earlier local experience searchable before a task starts, while preserving what the worker actually wrote. This is a retrieval and decision-support system, not a learned estimate of injury probability. A near-miss has no injury outcome, so it should not be labelled as a fatality or hospitalisation.

Reuse the Case 5 cause, activity, equipment, and missing-control vocabulary as a starting point, but review it with supervisors and workers before deployment. Add an explicit event outcome (`near_miss`) and keep it separate from the four fields. Do not force a near-miss into an injury-only cause if its hazard mechanism does not fit; use `other_unclear` and a note until the taxonomy is revised with human agreement.

## Record flow and language preservation

1. **Capture the source unchanged.** Store the original UTF-8 note, author-approved timestamp, site/task metadata, and language/script declaration. Never replace the source with translated text. Store source hashes and immutable record IDs so every retrieval can be audited.
2. **Detect language as a hint, not a gate.** A language identifier proposes English, Hindi, Marathi, or `mixed/unknown`; a worker or reviewer can correct it. Short notes such as "crane se load swing hua" are hard to identify from language alone.
3. **Keep parallel text views.** Store `original_text`, `language`, `script`, `transliteration_text` (when useful), and `english_translation` as separate columns, each with model/version, timestamp, and human-correction state. Translation must never overwrite the original. Use a human-approved glossary for site vocabulary, equipment names, and safety acronyms.
4. **Represent code mixing explicitly.** Preserve Latin-script Hindi/Marathi and mixed-script text as entered. An optional normalized view can standardize spacing and spelling, but do not silently convert Hinglish to Devanagari or Marathi to Hindi. Save each transformation and its provenance.
5. **Redact carefully before indexing.** Remove worker names, phone numbers, and precise personal identifiers from derived views while keeping the restricted original in the employer's protected store. Keep only site and task metadata needed for safe filtering.

## Extraction with a few hundred examples

Use a local open-weight instruction model for structured extraction, initially the assignment's Qwen2.5 7B instruct model if it handles the local languages adequately. Qwen's model documentation describes multilingual pretraining, but Marathi and construction-specific code mixing still need local evaluation; language coverage is not a performance guarantee ([Qwen2.5 model overview](https://qwenlm.github.io/blog/qwen2.5/)).

For each note, the model receives the original text plus a short, reviewed glossary and a compact set of approved demonstrations. Ask for JSON-constrained values, one value per field, a verbatim evidence span for each field, and a control status of `explicit`, `inferred`, or `unclear`. Validate category membership and verify every evidence span against the original-language text. An explicit missing control is a statement found in the note. A reasonable inferred control remains marked as an inference and is shown as a review prompt, never as a fact reported by a worker. If parsing, evidence, or confidence checks fail, put the row in a supervisor review queue.

With a few hundred records, use retrieval-augmented few-shot examples rather than fine-tuning. Start with 10–20 adjudicated examples selected by language and semantic similarity; avoid a prompt containing only English examples. A curated example set should include ordinary phrasing, code mixing, spelling variation, negative statements ("guardrail fitted"), unclear controls, and disagreements. Add examples only after reviewers accept the label. This reduces prompt size and prevents an incorrect model output from becoming its own training target.

## Multilingual retrieval architecture

Test a multilingual dense encoder such as BGE-M3 against multilingual-e5 using the company's own held-out judgments. BGE-M3 is designed for multilingual and multi-granularity retrieval ([paper](https://arxiv.org/abs/2402.03216)); multilingual-e5 is trained using multilingual text pairs for cross-language retrieval ([technical report](https://arxiv.org/abs/2402.05672)). These properties make them candidates, not guaranteed winners for Hindi–Marathi safety language.

Create one vector per incident from a view that retains original-language terms. Optionally create a second vector from the human-corrected English translation. At query time, search both views; combine dense ranks with a character/word TF-IDF rank using reciprocal-rank fusion. Character n-grams help with spelling variation and code mixing; they are a complement, not a substitute for semantic retrieval. Suppress exact and near duplicates after ranking. Return original-language verbatim snippets, record IDs, language, and translation only as a clearly labelled helper. The interface should show which text view produced each match.

All parsing, translation, embedding, search, and audit logs run on the employer's local server. Disable telemetry and external inference endpoints, restrict access to the raw-note store, and retain the model version and index manifest. Do not send worker narratives to an external translation or chat API.

## Human review and feedback loop

Reviewers correct extracted labels in a small queue. The queue should prioritize invalid JSON, unsupported evidence, `unclear` labels, conflicting controls, unfamiliar code-mixed vocabulary, and low retrieval confidence. A corrected record becomes an approved label only after reviewer confirmation; it may become a few-shot example after a second quality check. Preserve both the initial model output and corrected value with timestamps rather than overwriting history.

## Evaluation with little data

Create a small but balanced human set. Aim for at least 30–50 double-reviewed notes per language if volume permits, while documenting that estimates from this sample will be imprecise. Include code-mixed notes as a separate stratum. Split by incident and, where possible, by site or time so near-duplicate notes do not leak across train and evaluation. Report per-language and per-field accuracy, macro-F1, class support, evidence validity, control-status accuracy, and confusion matrices. Show confidence intervals or at least raw numerators/denominators; do not collapse all languages into one score.

For retrieval, build a judged query set in each language and include cross-language query-to-record pairs. Have two people rate top results with a fixed 0/1/2 rubric, reconcile disagreements only after raw agreement is recorded, and report Precision@3, MRR@3, nDCG@3, and query-level failures. Recall@3 requires judgments of relevant records outside the returned top three; top-three-only sheets cannot estimate it. Calibrate a no-match threshold on a calibration set, then verify it on held-out queries. Monitor language and script separately after deployment.

## Limits and rollout decision

Few hundred notes cannot represent every site, trade, dialect, spelling style, or rare hazard. The model may normalize Hindi and Marathi into plausible but incorrect English, and translation may erase distinctions such as a control being absent versus simply unmentioned. The correct response to uncertainty is to preserve the original, expose the evidence, and ask a person. Start with a read-only pilot and supervisor review; do not use outputs for worker discipline, contractor ranking, or claims that one task has higher risk.
