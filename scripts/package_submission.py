from __future__ import annotations
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'rodic-site-safety-final.zip'
TOP = ['README.md','requirements.txt','config.yaml','config.sample.yaml','config.tfidf.yaml','LABELLING_GUIDE.md','CODE_WALKTHROUGH.md','RESULTS_SUMMARY.md','SUBMISSION_CHECKLIST.md','PRESENTATION_NOTES.md']
FILES = set(TOP)
for folder, suffixes in [('src',{'.py'}),('tests',{'.py'}),('docs',{'.md','.json'}),('scripts',{'.py'}),('data/sample',{'.csv','.md'}),('data/metadata',{'.json'}),('labels',{'.csv','.md'}),('queries',{'.csv'}),('results',{'.csv','.json','.md'}),('output/pptx',{'.pptx'})]:
    for p in (ROOT/folder).rglob('*'):
        if p.is_file() and p.suffix.lower() in suffixes and '__pycache__' not in p.parts:
            FILES.add(p.relative_to(ROOT).as_posix())
# Retain empty raw placeholder, but never include the downloaded OSHA source or local indexes.
FILES.add('data/raw/.gitkeep')
missing = [name for name in FILES if not (ROOT/name).is_file()]
if missing: raise SystemExit(f'Missing required package files: {missing}')
for name in FILES:
    low=name.lower()
    if any(x in low for x in ['kaggle.json','.env','credential','secret']) or low.endswith(('.npy','.joblib','.safetensors','.bin')):
        raise SystemExit(f'Refusing sensitive/cache artifact: {name}')
if 'output/pptx/Case5_Presentation_Tanishq_Sharma.pptx' not in FILES:
    raise SystemExit('Final presentation missing from package.')
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for name in sorted(FILES): z.write(ROOT/name, f'rodic-site-safety-final/{name}')
with zipfile.ZipFile(OUT) as z:
    bad=z.testzip()
    if bad: raise SystemExit(f'ZIP integrity failure: {bad}')
    names=z.namelist()
    forbidden=[n for n in names if any(x in n.lower() for x in ['osha_2015_2017.csv','data/download/','work/index/','work_tfidf/','__pycache__','node_modules','kaggle.json','.env'])]
    if forbidden: raise SystemExit(f'Forbidden content in archive: {forbidden}')
    print(f'Created {OUT} ({OUT.stat().st_size:,} bytes, {len(names)} files)')
    print('Contains final PPTX:', any(n.endswith('Case5_Presentation_Tanishq_Sharma.pptx') for n in names))
    print('Contains dataset manifest:', 'rodic-site-safety-final/data/metadata/dataset_manifest.json' in names)
    print('Contains human templates:', all(f'rodic-site-safety-final/labels/{n}' in names for n in ['annotator1.csv','annotator2.csv']))
    print('Forbidden/raw/cache entries:', forbidden)
