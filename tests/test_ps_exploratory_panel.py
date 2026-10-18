from pathlib import Path
from collections import Counter
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ps_exploratory_panel import select


def test_selector_preserves_random_slots_and_unknown_labels():
    cfg=dict(priority_slots=3,priority_pairwise_minimum_Hamming=6,matched_permutation_slots=2)
    rng=np.random.default_rng(17);queries=[]
    for family in range(16):
        seq=rng.choice(list('ADEFGHIKLMNQRSTVWY'),12)
        for variant in range(4):
            queries.append(dict(id=f'{family}_{variant}',family=str(family),sequence=''.join(rng.permutation(seq)),label='unmeasured_unknown'))
    cfg['proposed_construct']='unlabelled_free_termini'
    m=dict(protocol=cfg,queries=queries,eligible_ids=[q['id'] for q in queries],preinference_random_ids=['14_0','15_0'])
    scores=np.arange(64,dtype=float);seeds=np.stack([scores,scores,scores])
    ridge=-np.repeat(np.arange(16,dtype=float),4)
    chosen=select(m,scores,seeds,ridge)
    assert len(chosen)==8
    assert [r['id'] for r in chosen if r['role']=='preinference_random_exploration']==['14_0','15_0']
    assert all(r['label']=='unmeasured_unknown' and r['measured_binding'] is None for r in chosen)
    lookup={r['slot']:r for r in chosen}
    for row in chosen:
        if row['paired_to']:
            assert Counter(row['sequence'])==Counter(lookup[row['paired_to']]['sequence'])
    priorities=[r for r in chosen if r['role']=='priority_recommendation']
    assert len({r['family'] for r in priorities})==3
    assert all(max(r['seed_fraction_ranks'])<=.25 for r in priorities)


def test_no_priority_when_seeds_disagree_and_no_threshold_relaxation():
    import itertools
    queries=[dict(id=str(i),family=str(i),sequence='ADEFGHIKLMNQ',label='unmeasured_unknown') for i in range(12)]
    cfg=dict(priority_slots=3,priority_pairwise_minimum_Hamming=6,matched_permutation_slots=2,proposed_construct='unlabelled')
    m=dict(protocol=cfg,queries=queries,eligible_ids=[q['id'] for q in queries],preinference_random_ids=['10','11'])
    seeds=np.stack([np.arange(12),np.arange(12)[::-1],np.roll(np.arange(12),4)])
    chosen=select(m,seeds.mean(0),seeds,np.arange(12))
    assert not any(r['role']=='priority_recommendation' for r in chosen)
    assert len(chosen)==3
