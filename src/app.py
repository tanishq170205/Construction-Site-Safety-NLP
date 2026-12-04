"""Local FastAPI demo. All retrieval and model calls stay on the configured local host."""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import load
from .warn import Store, build_warning

app = FastAPI(title="Site Safety | Pre-task Warning", version="1.0.0")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Site Safety | Pre-task warning</title>
<style>
:root{color-scheme:light;--ink:#152b35;--muted:#536873;--line:#d8e2e4;--accent:#176c66;--bg:#f2f6f5;--warn:#9a5b13}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:36px 22px 60px}.eyebrow{letter-spacing:.12em;text-transform:uppercase;color:var(--accent);font-size:.76rem;font-weight:700}
h1{font-size:clamp(2rem,5vw,3.5rem);line-height:1.05;margin:.45rem 0 1rem}p{color:var(--muted)}
.panel{background:white;border:1px solid var(--line);border-radius:16px;padding:22px;margin:22px 0;box-shadow:0 12px 32px #15313a0a}
label{display:block;font-weight:700;margin-bottom:8px}textarea{width:100%;min-height:110px;padding:14px;border:1px solid #aebfc3;border-radius:10px;font:inherit;color:var(--ink);resize:vertical}
button{border:0;border-radius:8px;background:var(--accent);color:white;padding:12px 18px;font:inherit;font-weight:700;cursor:pointer}button:disabled{opacity:.6;cursor:wait}
.hint{font-size:.9rem}.notice{border-left:4px solid var(--warn);padding:12px 14px;background:#fff8eb;color:#57380f;border-radius:5px}
.card{border-top:1px solid var(--line);padding:18px 0}.meta{font-size:.9rem;color:var(--muted)}blockquote{margin:12px 0;padding:12px 16px;border-left:3px solid var(--accent);background:#f4f8f7}
.tag{display:inline-block;background:#e7f1ef;color:#155650;border-radius:99px;padding:3px 9px;margin:2px;font-size:.83rem}.small{font-size:.88rem;color:var(--muted)}
</style></head><body><main>
<div class="eyebrow">Local first · Case 5</div><h1>Brief the work.<br>Learn from what happened.</h1>
<p>Describe the planned task to find up to three similar OSHA accident reports. Read the source evidence and verify every control on site.</p>
<section class="panel"><label for="query">Planned work</label>
<textarea id="query" maxlength="1500" placeholder="Shuttering for a bridge pier at 8 m height with a crane working nearby"></textarea>
<p class="hint">Use one or two clear sentences. Avoid names or personal details.</p><button id="submit" type="button">Find past incidents</button><p id="error" role="alert" class="notice" hidden></p></section>
<section id="results" class="panel" hidden><h2>Historical evidence</h2><div id="confidence"></div><div id="matches"></div><h3>Controls to review</h3><div id="controls"></div><p class="small">Quotes come from the report text. Explicit control absences are separated from qualified inferences. Retrieval helps prepare a briefing; it does not assess site-specific risk.</p></section>
<p class="small">This demo makes requests only to its local FastAPI service. Do not use historical examples as a substitute for a site-specific risk assessment.</p>
</main><script>
const $=id=>document.getElementById(id), btn=$('submit');
function node(tag, cls, value){const e=document.createElement(tag);if(cls)e.className=cls;if(value!==undefined)e.textContent=value;return e}
btn.addEventListener('click',async()=>{const q=$('query').value.trim();$('error').hidden=true;$('results').hidden=true;if(q.length<10){$('error').textContent='Describe planned work in at least 10 characters.';$('error').hidden=false;return}
btn.disabled=true;btn.textContent='Searching local records…';try{const response=await fetch('/warn',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q})});const data=await response.json();if(!response.ok)throw new Error(data.detail||'The request could not be completed.');
$('matches').replaceChildren();$('controls').replaceChildren();$('confidence').replaceChildren(node('p',data.low_confidence?'notice':'',data.confidence_message));
if(!data.similar_accidents.length)$('matches').append(node('p','', 'No historical records matched this description.'));
data.similar_accidents.forEach((a,i)=>{const card=node('article','card');card.append(node('strong','',`${i+1}. Record ${a.record_id}`));card.append(node('div','meta',`${a.cause} · ${a.similarity_metric}: ${a.similarity.toFixed(3)} · ${a.activity} · ${a.equipment}`));card.append(node('blockquote','',`“${a.quote}”`));const proof=Object.entries(a.field_evidence||{}).filter(([,v])=>v).map(([k,v])=>`${k.replaceAll('_',' ')} evidence: “${v}”`).join(' · ');if(proof)card.append(node('p','small',proof));$('matches').append(card)});
if(!data.controls.length)$('controls').append(node('p','', 'No specific missing control is supported by these retrieved records.'));
data.controls.forEach(c=>{const block=node('article','card');block.append(node('strong','',c.control.replaceAll('_',' ')));block.append(node('p','small',c.status));block.append(node('p','',c.standard_description));c.supported_by_records.forEach(s=>block.append(node('p','small',`Record ${s.record_id} evidence: “${s.evidence_quote}”`)));$('controls').append(block)});
$('results').hidden=false;}catch(e){$('error').textContent=e.message;$('error').hidden=false;}finally{btn.disabled=false;btn.textContent='Find past incidents'}});
</script></body></html>"""


class Query(BaseModel):
    query: str = Field(min_length=10, max_length=1500)


@lru_cache(maxsize=1)
def store():
    try:
        return Store(load(os.environ.get("SAFETY_CONFIG")))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Safety index is not ready: {exc}") from exc


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/health")
def health():
    try:
        active = store()
        return {"status": "ready", "retrieval_backend": active.retriever.backend,
                "records": len(active.retriever.ids), "threshold_calibrated": active.threshold_calibrated}
    except HTTPException as exc:
        raise exc


@app.post("/warn")
def warn(q: Query):
    try:
        return build_warning(store(), q.query.strip())
    except (ValueError, RuntimeError, KeyError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
