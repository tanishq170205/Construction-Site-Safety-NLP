# Case 5 labelling guide

## Purpose and blinding

Label only the narrative in each CSV row. Do not consult OSHA's coded columns while assigning the four target labels. The two templates are blank and contain only record ID and narrative plus annotation columns. The annotator 2 file is a seeded 50-record overlap; give that annotator only `labels/annotator2.csv` and this guide. Do not show them annotator 1's work or discuss individual records before both files are locked.

The panel did not provide its assigned 150 IDs. Therefore, `annotator1.csv` is a reproducible seeded sample (seed 42), not the panel-assigned set. `annotator2.csv` is an independent second pass over a random 50-record subset of those same IDs. These files are blank templates until people fill them. AI or rule outputs are not ground truth.

## Unit and annotation columns

One row is one OSHA `summary_nr` accident. Repeated source rows for the same summary ID have been assembled as narrative fragments; each ID appears once. Keep each row's ID unchanged.

Required fields are `cause`, `activity`, `equipment`, and `missing_control`. Use exactly one allowed category per field from `src/schema.py`. Do not leave any of the four labels blank. Use `missing_control_status` to record `explicit`, `inferred`, or `unclear`; this status preserves whether a control absence was actually reported. Use `notes` to explain a difficult decision. The status and notes are annotation metadata, not extra target classes.

## Field definitions and decision order

### 1. Cause

Choose the mechanism that directly produced injury, not the worker's task, injury type, or a contributing condition.

| Label | Use when | Boundary rule |
|---|---|---|
| `fall_from_height` | A person falls to a lower level, including through an opening or from a roof, ladder, scaffold, vehicle, or structure. | A slip/trip that ends on the same level is `fall_same_level`, even if severe. |
| `fall_same_level` | A person slips, trips, or falls without falling to a lower level. | Do not use for a fall from stairs, a platform, a ladder, or an elevation. |
| `struck_by` | A person is hit by a moving, falling, or flying object, or contacted by a vehicle without being trapped/crushed. | If the person is pinned, crushed, or trapped, use `caught_in_between`. |
| `caught_in_between` | A person is caught, pinned, crushed, entangled, or trapped between/inside objects or machinery. | Includes a run-over event when the person is crushed/pinned. A vehicle occupant in a crash is `vehicle_incident`. |
| `electrocution` | Electrical current, an energized conductor, or an electrical arc causes injury. | A non-electrical chemical or heat exposure is not electrocution. |
| `collapse` | An excavation, trench, wall, structure, formwork, or temporary work collapses onto/around a person. | Do not choose simply because the worker was buried after another mechanism. |
| `fire_explosion` | Fire, explosion, flash, or combustion causes the injury. | Electrical contact without fire/explosion is `electrocution`. |
| `harmful_substance` | Chemical, gas, fumes, smoke, dust, oxygen deficiency, or harmful environmental exposure causes injury. | A coded nature such as "chemical burn" is not evidence by itself; use the narrative. |
| `overexertion` | Lifting, pushing, repetitive movement, or awkward posture causes strain. | A fall while carrying an object is classified by the fall mechanism. |
| `vehicle_incident` | A driver/operator/passenger is injured in a vehicle or mobile-equipment collision, crash, or overturn. | A pedestrian hit by a vehicle is `struck_by`, or `caught_in_between` if pinned/crushed. |
| `other_unclear` | No listed cause fits, or the narrative does not establish a cause. | Do not infer from the coded event type or general construction knowledge. |

For ambiguous narratives, apply this priority: entrapment/crushing (`caught_in_between`), collapse, lower-level fall, electrical contact, then other direct impact. Use `other_unclear` if the narrative still cannot resolve the mechanism.

### 2. Activity

Label the task being performed at the moment of the incident, not the worker's occupation, employer, project type, or nearby work. For example, an electrician who falls while painting is `finishing_painting_drywall`; a crane operator struck while rigging a load is `crane_lifting_rigging` if rigging was the immediate task. If several tasks appear, choose the one directly underway when injury occurred. If the report does not establish a task, use `other_unclear`.

The existing labels cover roofing, scaffolding, excavation/trenching, electrical work, steel erection, concrete/formwork/masonry, crane lifting/rigging, demolition, welding/hot work, finishing/painting/drywall, carpentry/framing, pipework/plumbing, roadwork/paving/traffic, material handling/loading, equipment operation, and `other_unclear`. Follow the descriptions in `src/schema.py`; do not invent new values.

### 3. Equipment

Choose the main physical equipment directly involved in the injury mechanism. Prefer the equipment that contacted, supported, trapped, lifted, or energized the worker. A nearby crane is not equipment involved if the narrative says the worker fell from a ladder unrelated to it. If the narrative names no relevant equipment, use `none_unclear`.

### 4. Missing control

Choose at most one taxonomy control whose absence is best supported by the report. Record its basis separately:

- `explicit`: the report directly states the control was absent, not used, defective, or bypassed (for example, "not wearing a harness" or "no shoring was installed").
- `inferred`: the report describes the event but does not state the control was absent; the named control is a cautious prevention inference. Never present this as a fact established by the report. Explain the inference in `notes`.
- `unclear`: neither a specific absent control nor a defensible single inference can be named; use `none_unclear` for `missing_control`.

Do not assign a control solely from a cause. A fall does not prove a missing harness; a trench cave-in does not prove no shoring; an electrocution does not prove lockout was omitted. Multiple plausible controls should lead to `none_unclear` unless one is directly documented or a single best inference is defensible.

## Workflow

1. Read this guide and the complete narrative before entering labels.
2. Assign the four field labels, the control status, and a short note where needed.
3. Do not edit the label lists mid-way. If definitions must change, update the guide and revisit every affected label.
4. Annotator 2 works independently on the 50-row sheet. Lock both CSVs before running `python -m src.cli evaluate`.
5. Review `results/annotation_disagreements.csv` together only after agreement is calculated. Discuss every disagreement, but do not silently overwrite the original independent labels.
6. Preserve the original sheets. Any adjudicated dataset should be saved as a new file with a documented adjudication column and process.

## Agreement and interpretation

Report raw agreement and Cohen's kappa separately for each of the four target fields on the shared 50 IDs. Also report the overlap size and class distributions. Kappa can be low or undefined when a class is rare or one annotator uses only one class; do not interpret a single kappa value without the raw agreement and confusion counts. The disagreement CSV retains record IDs, both labels, and narrative text for review.
