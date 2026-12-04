# Task 3: what accident reports can and cannot say

## What the downloaded outcome field means

The Kaggle CSV has 4,847 source rows and 4,844 unique `summary_nr` IDs after the two repeated-ID groups are assembled as one accident each. `Degree of Injury` has exactly two observed values: `Fatal` and `Nonfatal`. At unique-accident level there are 2,961 Fatal and 1,883 Nonfatal records. The nonfatal category does **not** tell us whether the worker was hospitalised. Therefore this file cannot produce the assignment's combined "death or hospitalisation" proportion. The current Task 3 code reports a fatality proportion and labels it as fatality-only; it never treats all nonfatal injuries as hospitalisations.

The fatality share in this curated file is 2,961 / 4,844 = 61.1%. This is a property of this dataset's selected records, not the probability that an arbitrary construction accident is fatal. Interpret the activity–cause fatality table only after full-dataset extraction has run; its model-based activity and cause labels are not available until the configured local LLM is run.

## Aggregation and uncertainty

Join one extracted activity/cause row to one unique OSHA ID. For each pair, report `n`, fatal count, fatal share, and a 95% Wilson interval. Suppress pair rankings for `n < 10` in the chart; keep the full count table with `meets_minimum_n` so the filter is auditable. Small cells remain unstable even with an interval. Do not rank low-support pairs as established hazards.

Task 3 has two sources of uncertainty: outcome selection/coding and model label error. The activity/cause table should be accompanied by field-wise human evaluation and label-support counts. A narrative can omit details needed to identify the task; serious and fatal cases may also be described more completely than nonfatal ones.

## Coded-field checks

The downloaded `Event type` field directly describes incident mechanism. The code maps only defensible categories such as Fall (from elevation) to `fall_from_height`, Struck-by to `struck_by`, and Caught in or between to `caught_in_between`. Shock is compared with electrical contact only as a partial semantic mapping and should be interpreted cautiously. Unmapped event classes are excluded from the mapped-subset accuracy denominator; coverage is reported separately.

This is a consistency check against another OSHA coding process, not human truth, model accuracy, or annotator agreement. `Construction End Use` describes the project context, not what the injured person was doing. `Nature of Injury`, Environmental Factor, and Human Factor do not directly match the four extracted fields. They remain descriptive context and are not turned into cause/activity agreement scores. The dataset has 3,817 unique IDs with blank/unknown Construction End Use, so this field does not support a complete construction-type breakdown.

## Why the records do not measure activity risk

1. **No exposure denominator.** There are no worker-hours, task counts, crew sizes, or time-at-risk denominators. A common activity can have more recorded incidents simply because more people perform it.
2. **Selection and reporting bias.** The file consists of OSHA injury records curated for this dataset, not every accident, near-miss, or work shift. Reporting and investigation practices determine which records are present.
3. **Severity is not likelihood.** Fatal share among records says how severe selected recorded incidents were. It is not the chance that a planned task will have an accident.
4. **Outcome coding is coarse.** Fatal and Nonfatal are the only observed injury-degree values; hospitalisation cannot be distinguished. The requested fatal-or-hospitalised outcome is unavailable.
5. **Label uncertainty.** The model-generated cause/activity labels require evaluation against human labels. Until then, activity–cause results are pending, not measured results.
6. **Narrative quality and small cells.** Reporting detail varies; sparse pairs can have wide intervals, and a few cases can change the ranking substantially.

The practical use is to retrieve relevant incident narratives and prepare a site-specific hazard briefing for work already planned. This dataset cannot establish that one activity is inherently riskier than another without exposure data, a representative incident sample, and more informative outcomes.
