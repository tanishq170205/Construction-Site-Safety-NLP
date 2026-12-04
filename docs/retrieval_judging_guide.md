# Retrieval relevance judging guide

The sheet contains the top three historical records for each of 20 planned-work queries. Judge the historical record against the query text, not whether its outcome was severe or whether you personally agree with its control labels.

| Score | Definition |
|---:|---|
| 0 | Unrelated task and hazard mechanism. |
| 1 | Partially relevant: shares the main activity or the main hazard/cause, but not both. |
| 2 | Strongly relevant: shares both the core activity/context and the hazard mechanism that should inform the briefing. |

Use `judgement_notes` to explain borderline calls. Judge all three results for a query before moving to the next query. If two people judge, keep both raw columns, calculate agreement, then adjudicate in a separate column. Do not let query expected causes, model predictions, or the control taxonomy determine a score by themselves.

The generated sheet is initially blank. Do not fill it automatically and describe those values as human judgements. A complete 20-query sheet requires 60 result judgements. Top-three-only judgements support P@3, MRR@3, and nDCG@3, but not corpus-level Recall@3 because the unreturned records are unjudged.
