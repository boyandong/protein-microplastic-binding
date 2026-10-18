"""Prespecified descriptive split-impact audit after full-source connectivity finding."""
from pathlib import Path
from collections import deque
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze
RUN=ROOT/'outputs/pepbd_ps_connectivity/run01'

def main():
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.stats import spearmanr
    dest=RUN/'impact_started.json'
    if dest.exists():raise ValueError('Impact audit already started; no repeat selection')
    paths=[RUN/'certified_graphs.npz',ROOT/'outputs/pepbd_local_scale/run01/inputs.json',ROOT/'outputs/pepbd_local_scale/run01/test_predictions.npz',ROOT/'outputs/pepbd_composition_control/run01/inputs.json',ROOT/'outputs/pepbd_composition_control/run01/test_predictions.npz',Path(__file__)]
    frozen={str(p.relative_to(ROOT)):digest(p) for p in paths}
    freeze(dest,dict(protocol='PEPBD-PS-CONNECTIVITY-IMPACT-01',
        reason='Quantify full-source one-substitution component overlap and shortest mutation-path proximity to fixed PS training rows',
        strata='radius1 component contains any original PS training sequence versus none',
        metric='descriptive PS Spearman and MAE for already-frozen predictions, no refit, no hypothesis test or selection',
        no_rescue=True,frozen_files=frozen))
    data=np.load(RUN/'certified_graphs.npz');seqs=data['sequences'].tolist();edges=data['edges_radius1'];n=len(seqs);lookup={s:i for i,s in enumerate(seqs)}
    assert all(sum(a!=b for a,b in zip(seqs[x],seqs[y]))==1 for x,y in edges)
    graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(n,n)).tocsr();graph=graph+graph.T
    count,labels=connected_components(graph,directed=False)
    old=json.loads((ROOT/'outputs/pepbd_local_scale/run01/inputs.json').read_text())
    train=[lookup[old['records'][i]['sequence']] for i in old['train_indices']['100000'] if old['records'][i]['material']=='PS']
    training_components=set(labels[train].tolist());distance=np.full(n,-1,dtype=np.int32);nearest=np.full(n,-1,dtype=np.int32);parent=np.full(n,-1,dtype=np.int32);queue=deque(train)
    for i in train:distance[i]=0;nearest[i]=i
    while queue:
        i=queue.popleft()
        for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]:
            if distance[j]>=0:continue
            distance[j]=distance[i]+1;nearest[j]=nearest[i];parent[j]=i;queue.append(int(j))
    new=json.loads((ROOT/'outputs/pepbd_composition_control/run01/inputs.json').read_text());results={};witnesses=[]
    panels={
        'original_PS_test':[(old['records'][i],j) for j,i in enumerate(old['split_indices']['test']) if old['records'][i]['material']=='PS'],
        'fresh_PS_A':[(r,j) for j,r in enumerate(new['records']) if r['material']=='PS' and r['cohort']=='A'],
        'fresh_PS_B':[(r,j) for j,r in enumerate(new['records']) if r['material']=='PS' and r['cohort']=='B']}
    oldpred=np.load(ROOT/'outputs/pepbd_local_scale/run01/test_predictions.npz');newpred=np.load(ROOT/'outputs/pepbd_composition_control/run01/test_predictions.npz')
    for panel,rows in panels.items():
        saved=oldpred if panel=='original_PS_test' else newpred
        inds=np.array([lookup[r['sequence']] for r,j in rows]);positions=np.array([j for r,j in rows]);connected=np.array([int(labels[i]) in training_components for i in inds]);d=distance[inds]
        assert np.array_equal(connected,d>=0)
        r=dict(rows=len(rows),radius1_training_component_overlap_rows=int(connected.sum()),overlap_fraction=float(connected.mean()),
            radius1_components=int(len(set(labels[inds].tolist()))),
            shortest_single_substitution_paths_histogram={str(int(k)):int(v) for k,v in zip(*np.unique(d,return_counts=True))},stratum_metrics={})
        methods={'ESM':saved['n100000'].mean(0),'ridge':saved['ridge_100000']} if panel=='original_PS_test' else {name:saved[name].mean(0) for name in ['ESM','composition_same_body','composition_capacity_control','ridge']}
        for name,mask in [('connected_to_training',connected),('not_connected_at_radius1',~connected)]:
            ii=positions[mask];target=saved['target'][ii];r['stratum_metrics'][name]={'rows':len(ii)}
            if len(ii)>=10:
                for method,p in methods.items():r['stratum_metrics'][name][method]=dict(Spearman=float(spearmanr(p[ii],target).statistic),MAE=float(np.abs(p[ii]-target).mean()))
        results[panel]=r
        # Certify one shortest path per panel; never choose examples by target or score.
        eligible=[i for i in inds if distance[i]>0]
        if eligible:
            start=min(eligible,key=lambda i:seqs[i]);path=[int(start)]
            while parent[path[-1]]>=0:path.append(int(parent[path[-1]]))
            assert path[-1] in train and len(path)-1==distance[start]
            witnesses.append(dict(panel=panel,test_sequence=seqs[start],training_sequence=seqs[path[-1]],
                endpoint_Hamming=sum(a!=b for a,b in zip(seqs[start],seqs[path[-1]])),edges=len(path)-1,path=[seqs[i] for i in path]))
    assert all(digest(ROOT/p)==h for p,h in frozen.items())
    freeze(RUN/'impact_results.json',dict(panels=results,path_witnesses=witnesses,radius1_components=int(count),
        interpretation='Full-source transitive neighbours can bridge sampled partitions; descriptive score differences across strata are not causal effects or independent-study validation',
        no_training_or_old_artifact_changes=True))
    freeze(RUN/'impact_verification.json',dict(status='PASS',exact_single_substitution_edges=True,
        independent_component_solver=True,multisource_shortest_path_matches_component_membership=True,
        shortest_path_witnesses=True,all_source_hashes_preserved=True,results_sha256=digest(RUN/'impact_results.json')))
    print(json.dumps(results),flush=True)

if __name__=='__main__':main()
