"""Post-hoc description of saved scores; no inference or model selection."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/astral_dia_seed_tails/20261017_run01'
AA = 'ACDEFGHIKLMNPQRSTVWY'


def describe(rows):
    if not rows:
        return {'n': 0}
    lengths = np.array([len(r['sequence']) for r in rows])
    composition = np.array([[r['sequence'].count(a)/len(r['sequence']) for a in AA] for r in rows])
    groups = {'FWY': 'FWY', 'AVILMFWY': 'AVILMFWY', 'KR': 'KR', 'DE': 'DE', 'CP': 'CP', 'QN': 'QN', 'G': 'G'}
    return {
        'n': len(rows),
        'length_min_q25_median_q75_max': [float(x) for x in np.quantile(lengths, [0,.25,.5,.75,1])],
        'length_mean': float(lengths.mean()),
        'length_12_count': int((lengths == 12).sum()),
        'mean_per_sequence_fraction': {g: float(composition[:,[AA.index(a) for a in letters]].sum(axis=1).mean()) for g,letters in groups.items()},
        'mean_per_sequence_aa_fraction': dict(zip(AA, composition.mean(axis=0).tolist())),
        'contains_FWY': sum(any(a in r['sequence'] for a in 'FWY') for r in rows),
        'contains_CP': sum(any(a in r['sequence'] for a in 'CP') for r in rows),
    }


def analyse(label, rows):
    n = len(rows)
    k = int(n * .30)
    seed_ranks = [{} for _ in range(3)]
    boundary_ties = []
    for seed in range(3):
        ordered = sorted(rows, key=lambda r: (r['seed_scores'][seed], r['id']))
        for rank, row in enumerate(ordered, 1):
            seed_ranks[seed][row['id']] = rank
        boundary_ties.append({'top': ordered[k-1]['seed_scores'][seed] == ordered[k]['seed_scores'][seed], 'bottom': ordered[n-k-1]['seed_scores'][seed] == ordered[n-k]['seed_scores'][seed]})
    partitions = {'all': rows, 'stable_top30pct': [], 'stable_bottom30pct': [], 'other': []}
    for row in rows:
        row['per_seed_ranks'] = [d[row['id']] for d in seed_ranks]
        if max(row['per_seed_ranks']) <= k:
            partitions['stable_top30pct'].append(row)
        elif min(row['per_seed_ranks']) > n-k:
            partitions['stable_bottom30pct'].append(row)
        else:
            partitions['other'].append(row)
    result = {'pool_size': n, 'per_seed_tail_size': k, 'top_rank_max': k, 'bottom_rank_min': n-k+1, 'boundary_ties': boundary_ties,
              'summary': {key: describe(value) for key,value in partitions.items()},
              'C0_related': [r for r in rows if r['id']=='C0HKC5' or 'C0HKC5' in r.get('protein_id','')]}
    for key in ('stable_top30pct','stable_bottom30pct'):
        result[key] = partitions[key]
        with (OUT/f'{label}_{key}.tsv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f,delimiter='\t')
            writer.writerow(['ID','sequence','length','ensemble_rank','mean_score','seed0_rank','seed1_rank','seed2_rank','protein_ID','name'])
            for r in partitions[key]:
                writer.writerow([r['id'],r['sequence'],len(r['sequence']),r['rank'],r['score'],*r['per_seed_ranks'],r.get('protein_id',''),r.get('name','')])
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths = [ROOT/'outputs/astral_dia_ps_ranking/20261017_run01/rankings.json', ROOT/'outputs/astral_dia_protein_ps_ranking/20261017_run01/rankings.json']
    source = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    result = {'scope': 'Post-hoc descriptive analysis of saved PS seed scores. Lower is more favourable. Per-sequence composition fractions averaged equally; not residue-weighted. Each tail uses floor(0.3*N), score ties broken by ID, matching previous ranking convention. No inference or training.',
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    result['peptides'] = analyse('peptides',source[0]['all_rankings'])
    result['main_proteins'] = analyse('main_proteins',source[1]['groups']['main'])
    result['group_members'] = analyse('group_members',source[1]['groups']['group_member'])
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for label in ('peptides','main_proteins'):
        d=result[label]
        print(label, 'pool',d['pool_size'],'tail',d['per_seed_tail_size'],'ties',d['boundary_ties'])
        print(json.dumps(d['summary'],ensure_ascii=False,indent=2))
        for key in ('stable_top30pct','stable_bottom30pct'):
            subset=d[key]
            print(key,'examples',[(r['id'],r['sequence'] if label=='peptides' else r.get('name'),r['length'],r['per_seed_ranks']) for r in (subset[:12] if key=='stable_top30pct' else subset[-12:])])
        print('C0',[(r['id'],r['sequence'] if label=='peptides' else '',r['per_seed_ranks']) for r in d['C0_related']])


if __name__=='__main__':
    main()
