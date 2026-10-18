"""Leakage and tied-budget edge cases for the new fixed learning curve."""
import itertools
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from pepbd_local_scale import group_sequences, hits_at_k


def test_group_signatures_match_bruteforce_components():
    # Includes a transitive family whose endpoints differ at four positions,
    # duplicated records, and an independent distant sequence.
    seqs=['AAAAAAAAAAAA','CCAAAAAAAAAA','CCCCAAAAAAAA','RRRRRRRRRRRR',
          'RRRRRRRRRRRH','RRRRRRRRRRRH','WYFWYFWYFWYF']
    groups,_=group_sequences(seqs)
    adjacency={s:{t for t in seqs if sum(a!=b for a,b in zip(s,t))<=2} for s in seqs}
    for s,t in itertools.product(set(seqs),repeat=2):
        reachable={s};todo=[s]
        while todo:
            for q in adjacency[todo.pop()]-reachable:
                reachable.add(q);todo.append(q)
        assert (groups[s]==groups[t]) == (t in reachable)


def test_constant_scores_have_random_expected_hits():
    y=np.arange(100,dtype=float)
    result=hits_at_k(np.zeros(100),y,10)
    assert result['hits']==2.5
    assert result['hits']==result['random_expected_hits']


def test_top_boundary_tie_receives_fractional_credit():
    y=np.arange(100,dtype=float)
    p=np.arange(100,dtype=float)+10
    p[0]=-2
    p[1]=p[50]=-1
    result=hits_at_k(p,y,2)
    assert result['hits']==1.5
