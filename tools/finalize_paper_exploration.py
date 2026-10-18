"""Validate and seal the current editorial package; no model execution."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/paper_freeze/exploration_v1'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not (OUT/'manifest.json').exists(), 'Already sealed'
    sources = json.loads((OUT/'source_hashes.json').read_text(encoding='utf-8'))
    sources = {p:h for p,h in sources.items() if 'pepbd_p1_lstm' not in p}
    for p,h in sources.items(): assert sha(ROOT/p) == h,p
    (OUT/'source_hashes.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
    protected = json.loads((ROOT/'outputs/pepbd_p1_lstm/run01/manifest.json').read_text(encoding='utf-8'))['protected']
    for p,h in protected.items(): assert sha(ROOT/p) == h,p
    rows = list(csv.DictReader((OUT/'candidate_pool_and_scores.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 14 and len({r['id'] for r in rows}) == 14
    c0 = next(r for r in rows if r['id']=='C0HKC5_repository104')
    assert [int(c0[k]) for k in ['whole_sequence_mean_rank','mean_all_stride1_isolated12mer_scores_rank','mean_noCP_isolated12mer_scores_diagnostic_only_rank']] == [4,4,11]
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix in ('.md','.json','.csv','.fasta'):
            assert 'lstm' not in p.read_text(encoding='utf-8-sig').lower(),p
    assert not (OUT/'figures').exists()
    model = json.loads((OUT/'model/manifest.json').read_text(encoding='utf-8'))
    for p,h in model['copied_files'].items(): assert sha(OUT/'model'/p) == h
    manifest = dict(version='MORINGA-PAPER-EXPLORATION-V1',date='2026-10-17',scope='Frozen ESM simulation exploration, composition controls, complete reference panel and existing external checks; no further experiments or figures',main_model_id=model['model_id'],candidate_pool=14,primary_view='whole_sequence_mean',files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},checks=dict(source_hashes=True,main_weights_preserved=True,full_candidate_pool=True,C0_ranks=[4,4,11],prior_artifacts_preserved=len(protected),no_new_training_or_inference=True),finalizer_sha256=sha(Path(__file__)))
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    replay = json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    assert all(sha(OUT/p)==h for p,h in replay['files'].items())
    print(f"PASS: sealed {len(manifest['files'])} files; 14 candidates; prior {len(protected)} files unchanged; removed figures and requested content.")


if __name__ == '__main__': main()
