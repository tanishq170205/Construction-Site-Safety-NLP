"""Export actual OSHA injury-degree counts and explicit Task 3 completion status."""
import json
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load, P
from src.data import read_records

cfg=load()
records=read_records(cfg)
degree=records.degree.astype(str).str.strip()
counts=degree.value_counts(dropna=False).rename_axis('degree').reset_index(name='records')
counts['share']=counts.records / len(records)
counts['known_severe_outcome']=counts.degree.eq('Fatal')
P(cfg,'results_dir').mkdir(parents=True,exist_ok=True)
counts.to_csv(P(cfg,'results_dir','task3_severity_counts.csv'),index=False)
fatal=int(degree.eq('Fatal').sum())
nonfatal=int(degree.eq('Nonfatal').sum())
status={
 'dataset_unique_accident_ids':int(records.id.nunique()),
 'fatal_records':fatal,
 'nonfatal_records':nonfatal,
 'fatal_share':fatal/len(records) if len(records) else None,
 'hospitalisation_separately_coded':False,
 'hospitalisation_or_fatality_rate_available':False,
 'activity_cause_analysis_status':'pending: requires complete structured cause and activity extraction; Ollama preflight was unavailable',
 'human_label_comparison_status':'pending: primary and second-annotator labels are blank',
 'interpretation':'Only Fatal is a known severe outcome in this source. Nonfatal does not establish hospitalisation, and these selected-report shares are not exposure-based task risk.'
}
P(cfg,'results_dir','task3_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
comparison=pd.DataFrame([
 {'method':'Ollama Qwen 2.5 7B','implemented':True,'comparison_status':'pending','reason':'Ollama endpoint unavailable; no real extraction output.'},
 {'method':'Keyword/rule baseline','implemented':True,'comparison_status':'pending','reason':'Human ground-truth labels are blank; accuracy and macro F1 cannot be calculated.'},
 {'method':'TF-IDF + Logistic Regression','implemented':True,'comparison_status':'pending','reason':'Human ground-truth labels are blank; supervised comparison cannot be evaluated.'},
])
comparison.to_csv(P(cfg,'results_dir','model_comparison_status.csv'),index=False)
print(counts.to_string(index=False))
print(json.dumps(status,indent=2))

