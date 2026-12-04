"""Evidence-grounded, threshold-aware pre-task warning assembly."""
from __future__ import annotations

import re

from . import baseline, llm_extract
from .data import read_records
from .retrieval import Retriever, index_dir
from .schema import CONTROLS, UNKNOWN

STOP = set("a an the and or of to in on at with for by is was were be near next while from into".split())


def _tokens(s):
    return {word for word in re.findall(r"[a-z0-9]+", s.lower()) if word not in STOP}


def best_sentences(text, query, max_chars=800):
    """Return an unmodified source sentence; quotes are never fabricated or edited."""
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
    if not sentences:
        return ""
    query_tokens = _tokens(query)
    best = max(enumerate(sentences), key=lambda pair: (
        len(query_tokens & _tokens(pair[1])),
        len(_tokens(pair[1])),
        -pair[0],
    ))[1]
    # Keep whole sentences so the displayed quotation remains an exact contiguous source span.
    return best


class Store:
    """Prepared records, extraction status, retrieval index and confidence calibration."""

    def __init__(self, cfg):
        self.records = read_records(cfg).assign(id=lambda x: x.id.astype(str)).set_index("id")
        ext = llm_extract.load(cfg)
        if ext is not None:
            ext.index = ext.index.astype(str)
        if ext is None:
            self.label_source = "keyword_rules; missing-control labels remain unclear"
            ext = baseline.keyword_frame(self.records.reset_index())
            for field in ("cause", "activity", "equipment", "missing_control"):
                if field not in ext:
                    ext[field] = UNKNOWN[field]
            ext["control_status"] = "unclear"
            ext["evidence"] = [{field: "" for field in ("cause", "activity", "equipment", "missing_control")} for _ in range(len(ext))]
        else:
            self.label_source = f"ollama:{cfg['llm'].get('model', cfg['llm']['backend'])}"
        self.ext = ext
        self.retriever = Retriever.load(index_dir(cfg))
        self.k = int(cfg["retrieval"].get("k", 3))
        self.min_score = cfg["retrieval"].get("min_score")
        self.threshold_calibrated = bool(cfg["retrieval"].get("threshold_calibrated", False))
        self.near_duplicate_threshold = float(cfg["retrieval"].get("near_duplicate_threshold", 0.94))
        self.threshold_metric = "raw dense cosine" if self.retriever.emb is not None else "raw TF-IDF cosine"


def build_warning(store, query, k=None):
    query = str(query).strip()
    if len(query) < 10:
        raise ValueError("Describe the planned work in at least 10 characters.")
    hits = store.retriever.search(query, k or store.k,
                                  near_duplicate_threshold=store.near_duplicate_threshold)
    accidents, control_sources = [], {}
    for idx, rank_score, similarity in hits:
        rid = str(store.retriever.ids[idx])
        if rid not in store.records.index:
            continue
        text = str(store.records.at[rid, "text"])
        row = store.ext.loc[rid] if rid in store.ext.index else None
        evidence = row.get("evidence", {}) if row is not None else {}
        if not isinstance(evidence, dict):
            evidence = {}
        vals = {}
        for field in ("cause", "activity", "equipment", "missing_control"):
            value = row.get(field, UNKNOWN[field]) if row is not None else UNKNOWN[field]
            vals[field] = value if isinstance(value, str) and value else UNKNOWN[field]
        ev = {field: str(evidence.get(field, "")) for field in evidence}
        evidence_valid = {field: bool(quote and quote.casefold() in text.casefold()) for field, quote in ev.items()}
        field_evidence = {field: quote if evidence_valid.get(field, False) else "" for field, quote in ev.items()}
        status = str(row.get("control_status", "unclear") if row is not None else "unclear")
        ctrl = vals["missing_control"]
        control_evidence = ev.get("missing_control", "")
        if ctrl == UNKNOWN["missing_control"] or status == "unclear":
            status = "unclear"
            ctrl = UNKNOWN["missing_control"]
        elif not evidence_valid.get("missing_control", False):
            status, ctrl = "unclear", UNKNOWN["missing_control"]
        elif status not in {"explicit", "inferred"}:
            status, ctrl = "unclear", UNKNOWN["missing_control"]

        quote = best_sentences(text, query)
        if quote and quote not in text:
            raise AssertionError("Quote generation returned text not present verbatim in source narrative")
        accident = {
            "record_id": rid,
            "ranking_score": round(float(rank_score), 6),
            "similarity": round(float(similarity), 6),
            "similarity_metric": store.threshold_metric,
            "quote": quote,
            **vals,
            "missing_control": ctrl,
            "control_status": status,
            "evidence": ev,
            "field_evidence": field_evidence,
            "evidence_valid": evidence_valid,
        }
        accidents.append(accident)
        if ctrl != UNKNOWN["missing_control"]:
            control_sources.setdefault((ctrl, status), []).append({"record_id": rid, "evidence_quote": control_evidence})

    threshold_known = store.threshold_calibrated and store.min_score is not None
    low = not threshold_known or not accidents or accidents[0]["similarity"] < float(store.min_score)
    controls = []
    for (control, status), sources in control_sources.items():
        controls.append({
            "control": control,
            "status": "explicitly documented absence" if status == "explicit" else "inference from narrative; not a documented fact",
            "standard_description": CONTROLS.get(control, ""),
            "supported_by_records": sources,
        })
    if not accidents:
        message = "No unique historical record cleared the retrieval process. No historical control recommendation is supported."
    elif not threshold_known:
        message = "Retrieval threshold has not been calibrated with human relevance judgements; treat these matches as exploratory."
    elif low:
        message = "Top match is below the human-calibrated threshold; treat results as weak evidence, not a confident warning."
    else:
        message = "Historical matches are above the calibrated threshold; use them as briefing evidence and verify applicability on site."
    return {
        "query": query,
        "label_source": store.label_source,
        "retrieval_backend": store.retriever.backend,
        "retrieval_model": store.retriever.model_name if store.retriever.emb is not None else None,
        "threshold_calibrated": threshold_known,
        "threshold": store.min_score if threshold_known else None,
        "threshold_metric": store.threshold_metric,
        "low_confidence": bool(low),
        "confidence_message": message,
        "similar_accidents": accidents,
        "controls": controls,
        "note": "Each quote is an unmodified contiguous source sentence. Explicit controls are directly supported by the cited report; inferred controls remain labelled as inference. Generic descriptions are taxonomy definitions, not report quotations.",
    }


def verify_citations(text, allowed_ids, narratives):
    """Check referenced IDs and that each quoted span appears verbatim in a retrieved narrative."""
    cited = set(re.findall(r"\[([^\[\]]+)\]", text))
    if not cited <= set(map(str, allowed_ids)):
        return False
    return all(q in "\n".join(narratives) for q in re.findall(r'"([^\"]{8,})"', text))


def render(warning):
    lines = [f"Planned work: {warning['query']}",
             f"Backend: {warning['retrieval_backend']} | labels: {warning['label_source']}",
             warning["confidence_message"], ""]
    if not warning["similar_accidents"]:
        lines.append("No matching accident records to display.")
    for rank, accident in enumerate(warning["similar_accidents"], 1):
        lines.extend([f"{rank}. Record {accident['record_id']} | {accident['cause']} | {accident['similarity_metric']}={accident['similarity']:.3f}",
                      f'   "{accident["quote"]}"'])
        cited_fields = [f"{field}: \"{quote}\"" for field, quote in accident["field_evidence"].items() if quote]
        if cited_fields:
            lines.append("   Extracted evidence: " + "; ".join(cited_fields))
    lines.append("")
    if warning["controls"]:
        lines.append("Controls for review (source support shown):")
        for item in warning["controls"]:
            lines.append(f"- {item['control']} [{item['status']}] — {item['standard_description']}")
            for source in item["supported_by_records"]:
                lines.append(f"  Record {source['record_id']}: \"{source['evidence_quote']}\"")
    else:
        lines.append("No specific missing control is supported by retrieved records.")
    return "\n".join(lines)
