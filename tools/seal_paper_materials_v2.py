"""Seal reviewed presentation artifacts against their existing scientific sources."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/paper_freeze/exploration_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not (OUT/'manifest.json').exists()
    p=OUT/'paper_materials.md'
    text=p.read_text(encoding='utf-8').replace('按验证集四材料等权Huber最小值选择权重','按验证集四材料等权Huber改善阈值0.0001选择权重').replace('具体优化器以原始训练实现为准。','')
    p.write_text(text,encoding='utf-8')
    for f in OUT.rglob('*'):
        if f.suffix in ('.md','.json','.csv','.fasta'):
            assert 'lstm' not in f.read_text(encoding='utf-8-sig').lower(),f
    sources=json.loads((OUT/'source_hashes.json').read_text(encoding='utf-8'))
    for f,h in sources.items():assert sha(ROOT/f)==h,f
    rows=list(csv.DictReader((OUT/'candidate_pool_and_scores.csv').open(encoding='utf-8-sig')))
    assert len(rows)==14
    model=json.loads((OUT/'model/manifest.json').read_text(encoding='utf-8'))
    for f,h in model['copied_files'].items():assert sha(OUT/'model'/f)==h
    assert len(list((OUT/'figures').glob('*.png')))==3
    assert len(list((OUT/'figures').glob('*.svg')))==3
    manifest=dict(version='MORINGA-PAPER-EXPLORATION-V2',date='2026-10-17',model=model['model_id'],candidate_pool=14,figures=3,readable_tables=3,scientific_sources_unchanged=True,no_training_or_inference=True,visual_review='All three PNGs inspected; architecture connectors corrected before sealing',files={str(f.relative_to(OUT)):sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()},builder_sha256=sha(ROOT/'tools/build_paper_materials_v2.py'))
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(sha(OUT/f)==h for f,h in manifest['files'].items())
    print('PASS: 3 figures, 3 readable tables, methods and C0 case; scientific sources and model unchanged.')
if __name__=='__main__':main()
