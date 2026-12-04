"""Fixed Case 5 label vocabulary: source for annotation, extraction, baselines and evaluation."""

TAXONOMY_VERSION = "1.1"

CAUSES = {
    "fall_from_height": "Worker falls to a LOWER level (roof, scaffold, ladder, floor opening, structure, truck bed).",
    "fall_same_level": "Slip, trip or fall on the SAME level (wet floor, debris, stairs).",
    "struck_by": "Hit by a moving, falling or flying object, or contacted by a vehicle without being trapped or crushed.",
    "caught_in_between": "Caught, crushed, pinned, entangled or trapped in/between objects or machinery (incl. a run-over crush).",
    "electrocution": "Electrical current, energized conductor or electrical arc directly causes injury.",
    "collapse": "Trench/excavation cave-in, or collapse of wall, formwork, structure or temporary works.",
    "fire_explosion": "Fire, explosion, flash or burn from flammables, hot work or pressure.",
    "harmful_substance": "Exposure to chemicals, fumes, gas, oxygen-deficient or hot environment.",
    "overexertion": "Strain or injury from lifting, pushing, repetitive or awkward movement.",
    "vehicle_incident": "A driver, operator or passenger is injured in a vehicle/mobile-equipment crash or overturn.",
    "other_unclear": "No listed mechanism fits, or the narrative does not establish the mechanism.",
}
ACTIVITIES = {
    "roofing": "Roof work, sheeting, shingles, skylights",
    "scaffolding": "Erecting, dismantling or working on scaffolds",
    "excavation_trenching": "Digging, trenching, shoring, backfilling, manholes",
    "electrical_work": "Wiring, conduit, panels, working near power lines",
    "steel_erection": "Structural steel, beams, girders, ironwork, rebar",
    "concrete_formwork_masonry": "Concrete pours, formwork/shuttering, masonry, bricklaying",
    "crane_lifting_rigging": "Crane operations, hoisting, rigging, slinging loads",
    "demolition": "Demolition, dismantling, wrecking",
    "welding_hot_work": "Welding, torch cutting, grinding, hot work",
    "finishing_painting_drywall": "Painting, plaster, drywall, ceilings, tiling, insulation",
    "carpentry_framing": "Carpentry, wood framing, trusses",
    "pipework_plumbing": "Pipe laying, plumbing, sewer, water mains",
    "roadwork_paving_traffic": "Asphalt, paving, road/bridge deck work, traffic around work zone",
    "material_handling_loading": "Loading, unloading, carrying, stacking, delivery",
    "equipment_operation": "Operating a vehicle or earth-moving/plant equipment",
    "other_unclear": "Anything else or not stated",
}
EQUIPMENT = {
    "ladder": "Ladder or stepladder",
    "scaffold": "Scaffold or work platform",
    "crane_hoist": "Crane, hoist, boom, rigging gear",
    "aerial_lift_platform": "Aerial lift, boom lift, scissor lift, bucket truck",
    "excavator_loader": "Excavator, backhoe, loader, bulldozer, roller",
    "truck_vehicle": "Truck, dump truck, car, trailer",
    "forklift": "Forklift or telehandler",
    "power_tool": "Power/pneumatic tool, saw, drill, grinder, nail gun",
    "hand_tool": "Hand tool",
    "powerline_electrical": "Power line, transformer, panel, live wiring",
    "none_unclear": "No equipment involved or not stated",
}
CONTROLS = {
    "fall_protection": "Guardrails, nets, secured covers, or a harness tied to an adequate anchor at height/edges.",
    "access_equipment_inspection": "Suitable, stable, secured and inspected ladders, scaffolds and work platforms.",
    "electrical_isolation": "De-energize, lock out/tag out, test before work, and maintain safe distance from live lines.",
    "shoring_bracing": "Trench protective systems and engineered bracing/temporary works installed in a safe sequence.",
    "machine_guarding_lockout": "Machine guards and lockout before clearing, servicing or working near moving parts.",
    "exclusion_zone_spotter": "Controlled exclusion zones, spotters/signallers, and keeping people clear of suspended loads/blind spots.",
    "lifting_rigging_practice": "Rated rigging, secured loads, trained rigger/operator, tag lines, lift plan.",
    "traffic_vehicle_control": "Traffic management plan, seat belts, rollover protection, safe reversing procedures.",
    "hot_work_fire_controls": "Hot-work permit, fire watch, flammables removed, gas testing in confined spaces.",
    "ppe": "Correct PPE worn (helmet, eye/face, gloves, respirator, hi-vis) and fit for the task.",
    "housekeeping_walking_surfaces": "Clear, dry, lit walking surfaces and access routes.",
    "training_supervision": "Task-specific training, supervision and a pre-task hazard analysis / toolbox talk.",
    "none_unclear": "No specific missing control is supported by the narrative; absence is not inferred from cause alone.",
}
FIELDS = ["cause", "activity", "equipment", "missing_control"]
OPTIONS = {"cause": CAUSES, "activity": ACTIVITIES, "equipment": EQUIPMENT, "missing_control": CONTROLS}
UNKNOWN = {"cause": "other_unclear", "activity": "other_unclear", "equipment": "none_unclear", "missing_control": "none_unclear"}
