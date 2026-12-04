"""SYNTHETIC smoke-test data only. Usage:
  python scripts/make_sample_data.py data     # writes data/sample/sample_osha.csv (+ hidden gold file)
  python scripts/make_sample_data.py data     # writes explicitly synthetic smoke-test rows and fixture labels
"""
import random
import sys
import pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.schema import FIELDS, OPTIONS  # noqa: E402

T = [  # text, cause, activity, equipment, missing_control, P(fatal), P(hosp)
    ("Employee #1 was installing {roof} on a {bldg} roof when he lost his footing and fell approximately {h} feet to the ground. He was not wearing a harness.", "fall_from_height", "roofing", "none_unclear", "fall_protection", .4, .5),
    ("Employee #1 was climbing an extension ladder to paint the exterior of a {bldg} when the ladder slipped and he fell {h} feet to the ground.", "fall_from_height", "finishing_painting_drywall", "ladder", "access_equipment_inspection", .2, .6),
    ("Employee #1 was dismantling a scaffold at a {bldg} when a plank gave way and he fell {h} feet to the ground.", "fall_from_height", "scaffolding", "scaffold", "access_equipment_inspection", .3, .6),
    ("Employee #1 was operating a {mach} near an overhead power line when the boom contacted the energized line. He was electrocuted.", "electrocution", "equipment_operation", "excavator_loader", "electrical_isolation", .7, .3),
    ("Employee #1 was pulling wire through conduit in a panel that had not been de-energized and received an electric shock.", "electrocution", "electrical_work", "powerline_electrical", "electrical_isolation", .5, .4),
    ("Employee #1 was working in a {d} foot deep trench without a protective system when the wall caved in and buried him.", "collapse", "excavation_trenching", "none_unclear", "shoring_bracing", .8, .2),
    ("Employee #1 was removing formwork props when the freshly poured concrete slab collapsed on him.", "collapse", "concrete_formwork_masonry", "none_unclear", "shoring_bracing", .5, .5),
    ("Employee #1 was guiding a load lifted by a crane when the load swung and struck him in the head.", "struck_by", "crane_lifting_rigging", "crane_hoist", "exclusion_zone_spotter", .4, .5),
    ("Employee #1 was a flagger at a highway paving site when he was struck by a reversing dump truck.", "struck_by", "roadwork_paving_traffic", "truck_vehicle", "traffic_vehicle_control", .6, .4),
    ("Employee #1 was clearing a jam in a concrete mixer when the drum started and his arm was caught between the blades.", "caught_in_between", "concrete_formwork_masonry", "power_tool", "machine_guarding_lockout", .1, .8),
    ("Employee #1 was standing between a backhoe and a wall when the machine moved and crushed him.", "caught_in_between", "equipment_operation", "excavator_loader", "exclusion_zone_spotter", .6, .4),
    ("Employee #1 was cutting a steel pipe with a torch when sparks ignited flammable vapors and an explosion occurred.", "fire_explosion", "welding_hot_work", "none_unclear", "hot_work_fire_controls", .3, .6),
    ("Employee #1 entered a manhole to inspect a sewer line and was overcome by toxic fumes.", "harmful_substance", "pipework_plumbing", "none_unclear", "hot_work_fire_controls", .6, .4),
    ("Employee #1 slipped on wet mud while carrying lumber and fell, fracturing his wrist.", "fall_same_level", "material_handling_loading", "none_unclear", "housekeeping_walking_surfaces", 0, .5),
    ("Employee #1 was lifting a bag of cement when he felt a sharp pain in his lower back.", "overexertion", "material_handling_loading", "none_unclear", "training_supervision", 0, .3),
    ("Employee #1 was driving a dump truck on a haul road when it overturned and he was thrown from the cab.", "vehicle_incident", "equipment_operation", "truck_vehicle", "traffic_vehicle_control", .3, .6),
]
FILL = {"roof": ["metal sheeting", "shingles", "insulation boards"], "bldg": ["warehouse", "two-story house", "school", "office building"],
        "h": [8, 10, 12, 15, 20, 25, 30], "mach": ["crane", "backhoe", "dump truck with raised bed"], "d": [5, 6, 8, 10]}
TAIL = [" He was transported to a local hospital.", " Emergency services were called.", " The employer had not provided task training.", ""]
BODY = ["Head", "Back", "Arm", "Leg", "Multiple", "Hand"]


def make_data(n=400, seed=7):
    rnd = random.Random(seed)
    rows, gold = [], []
    for i in range(n):
        t = rnd.choice(T)
        text = t[0].format(**{k: rnd.choice(v) for k, v in FILL.items()}) + rnd.choice(TAIL)
        r = rnd.random()
        deg = "Fatality" if r < t[5] else ("Hospitalized injury" if r < t[5] + t[6] else "Non Hospitalized injury")
        rid = f"S{i:04d}"
        rows.append({"summary_nr": rid, "Abstract Text": text, "Degree of Injury": deg, "Part of Body": rnd.choice(BODY)})
        gold.append({"id": rid, **dict(zip(FIELDS, t[1:5]))})
    out = ROOT / "data" / "sample"
    pd.DataFrame(rows).to_csv(out / "sample_osha.csv", index=False)
    pd.DataFrame(gold).to_csv(out / "sample_gold_synthetic.csv", index=False)
    print("wrote", out / "sample_osha.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "data":
        raise SystemExit("Usage: python scripts/make_sample_data.py data (synthetic tests only; no human labels are created)")
    make_data()
