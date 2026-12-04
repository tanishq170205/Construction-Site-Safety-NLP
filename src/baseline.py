"""Two simple baselines: (1) keyword rules, (2) TF-IDF + logistic regression."""
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from .schema import FIELDS, UNKNOWN

# Ordered by priority: on a tie in hit count, the earlier key wins.
RULES = {
    "cause": {
        "electrocution": r"electrocut|electric(al)? shock|energi[sz]ed|power ?line|high[- ]voltage|live wire|shocked|arc flash|\d+ ?volts?",
        "fall_from_height": r"fell (from|off|through|to)\b|fall(s|ing)? (from|off|through|to)\b|fell \d+|fell approx|off (a|the) (ladder|roof|scaffold)",
        "collapse": r"cave[- ]?in|trench|collaps|buried|engulf|wall (fell|gave)",
        "caught_in_between": r"caught (in|between|by)|crushed|pinned|pinch|trapped|amputat|entangle",
        "struck_by": r"struck by|hit by|\bstruck\b|falling (object|material|debris|tree)|flying|knocked",
        "fire_explosion": r"explo|\bfire\b|burn(ed|s)?|flash|ignit|flammable",
        "harmful_substance": r"chemical|fumes?|\bgas\b|asphyxi|carbon monoxide|inhal|heat (stroke|exhaustion)|overcome by|toxic|\bacid",
        "fall_same_level": r"slipp|tripp|\bslip(ped)?\b|\btrip(ped)?\b|same level",
        "vehicle_incident": r"overturn|rolled over|rollover|collid|crash|vehicle",
        "overexertion": r"lifting|strain|overexert|hernia|pulled a muscle|back injur",
    },
    "activity": {
        "roofing": r"roof|shingle|skylight",
        "scaffolding": r"scaffold",
        "excavation_trenching": r"trench|excavat|backhoe|\bdig|manhole",
        "electrical_work": r"electric|wiring|conduit|power ?line|transformer|\bpanel",
        "steel_erection": r"steel|girder|iron ?work|\bbeam|rebar|erect",
        "concrete_formwork_masonry": r"concrete|masonry|brick|formwork|shuttering|\bpour",
        "crane_lifting_rigging": r"crane|rigging|hoist|sling|\bboom\b",
        "demolition": r"demoli|dismantl|tear(ing)? down",
        "welding_hot_work": r"weld|torch|cutting|grind|hot work",
        "finishing_painting_drywall": r"paint|plaster|drywall|ceiling|\btile|insulation",
        "carpentry_framing": r"carpent|fram(e|ing)|nail|lumber|truss",
        "pipework_plumbing": r"\bpipe|plumb|sewer|water ?main",
        "roadwork_paving_traffic": r"asphalt|paving|highway|bridge deck|traffic|flagger|\broad",
        "material_handling_loading": r"unload|loading|haul|carry|stack|deliver",
        "equipment_operation": r"operat(ing|or)|driv(ing|er)|dump truck|bulldozer|loader",
    },
    "equipment": {
        "ladder": r"ladder",
        "scaffold": r"scaffold",
        "crane_hoist": r"crane|hoist|rigging|\bboom\b",
        "aerial_lift_platform": r"aerial lift|boom lift|scissor|bucket truck|man ?lift",
        "excavator_loader": r"excavator|backhoe|loader|bulldozer|roller|skid steer",
        "forklift": r"forklift|telehandler",
        "truck_vehicle": r"truck|trailer|\bvan\b|\bcar\b|vehicle",
        "power_tool": r"saw|drill|grinder|nail gun|jackhammer|pneumatic",
        "hand_tool": r"hammer|wrench|shovel|chisel|hand tool",
        "powerline_electrical": r"power ?line|transformer|energi[sz]ed|live wire|conduit|panel",
    },
}
def _best(field, text):
    best, best_n = UNKNOWN[field], 0
    for label, pat in RULES[field].items():
        n = len(re.findall(pat, text, flags=re.I))
        if n > best_n:  # strict > keeps the earlier (higher-priority) label on ties
            best, best_n = label, n
    return best


def keyword_predict(text):
    out = {f: _best(f, text) for f in ("cause", "activity", "equipment")}
    # A cause does not prove which control was absent. Only direct text matches may support it.
    out["missing_control"] = UNKNOWN["missing_control"]
    for label, pat in {
        "fall_protection": r"no (harness|guardrail|fall protection)|not (wearing|using) (a )?harness",
        "access_equipment_inspection": r"unsecured ladder|ladder slipped|scaffold (plank|platform) (gave way|collapsed)",
        "electrical_isolation": r"not de[- ]energized|not locked out|without (lockout|isolation)|live (wire|power line)",
        "shoring_bracing": r"without (shoring|a protective system)|no shoring|unshored trench",
        "machine_guarding_lockout": r"without (a )?guard|not locked out|without lockout|not isolated",
        "exclusion_zone_spotter": r"no spotter|without a spotter|under the suspended load|in the blind spot",
        "traffic_vehicle_control": r"no flagger|without a flagger|no traffic control|backed over",
        "hot_work_fire_controls": r"no fire watch|without a fire watch|flammables were not removed|not gas tested",
        "housekeeping_walking_surfaces": r"debris|cluttered walkway|poor housekeeping|wet (floor|surface)",
    }.items():
        if re.search(pat, text, flags=re.I):
            out["missing_control"] = label
            break
    return out


def keyword_frame(df):
    rows = [{"id": r.id, **keyword_predict(r.text)} for r in df.itertuples()]
    return pd.DataFrame(rows).set_index("id")


def _pipe():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def tfidf_cv(gold, seed=42, folds=5):
    """Out-of-fold predictions. One-example fields have no estimable CV score and stay missing."""
    out = pd.DataFrame(index=gold.index, dtype=object)
    status = {}
    for f in FIELDS:
        y = gold[f]
        if len(y) < 2 or y.nunique() < 2:
            out[f] = pd.NA
            status[f] = "not scored: fewer than two records or one observed class"
            continue
        min_class = int(y.value_counts().min())
        n_splits = min(folds, len(y)) if min_class < 2 else min(folds, min_class)
        n_splits = max(2, n_splits)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        out[f] = cross_val_predict(_pipe(), gold["text"], y, cv=cv)
        status[f] = f"{n_splits}-fold stratified out-of-fold; smallest class support={min_class}"
    out.attrs["cv_status"] = status
    return out


def tfidf_fit_predict(gold, all_df):
    """Fit on all gold labels, predict every record (used for task 3 cross-checks)."""
    out = pd.DataFrame({"id": all_df.id}).set_index("id")
    for f in FIELDS:
        y = gold[f]
        out[f] = y.iloc[0] if y.nunique() < 2 else _pipe().fit(gold["text"], y).predict(all_df["text"])
    return out
