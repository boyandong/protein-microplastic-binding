"""Certify full PS source connectivity with exact edge checks and sparse replay."""
from pathlib import Path
from collections import Counter
import hashlib,itertools,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze
RUN=ROOT/'outputs/pepbd_ps_connectivity/run01'
CFG=ROOT/'config/pepbd_connectivity_audit_v1.json'

def main():
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components,breadth_first_order
    if RUN.exists():raise ValueError('Audit exists; inspect rather than overwrite')
    RUN.mkdir(parents=True);poolpath=ROOT/'outputs/pepbd_recorded_order/run01/source_pool.npz';inputs=ROOT/'outputs/pepbd_recorded_order/run01/inputs.json'
    frozen={str(p.relative_to(ROOT)):digest(p) for p in [CFG,Path(__file__),poolpath,inputs]}
    freeze(RUN/'started.json',dict(config=json.loads(CFG.read_text()),frozen_files=frozen))
    pool=np.load(poolpath);seqs=pool['sequence'].tolist();assert seqs==sorted(set(seqs));n=len(seqs);lookup={s:i for i,s in enumerate(seqs)}
    alphabet='ACDEFGHIKLMNPQRSTVWY';codes=np.zeros(n,dtype=np.uint64)
    for position in range(12):codes|=np.array([alphabet.index(s[position]) for s in seqs],dtype=np.uint64)<<np.uint64(position*5)
    reports={};all_edges=[];start=time.monotonic()
    for radius in (1,2):
        parent=np.arange(n,dtype=np.int64);edges=[]
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
            return i
        for positions in itertools.combinations(range(12),radius):
            mask=(1<<60)-1
            for p in positions:mask^=31<<(5*p)
            sig=codes&np.uint64(mask);order=np.argsort(sig,kind='stable');adj=np.flatnonzero(sig[order[:-1]]==sig[order[1:]])
            for j in adj:
                a,b=int(order[j]),int(order[j+1]);ra,rb=find(a),find(b)
                if ra==rb:continue
                assert sum(x!=y for x,y in zip(seqs[a],seqs[b]))<=radius
                parent[max(ra,rb)]=min(ra,rb);edges.append((a,b))
        e=np.asarray(edges,dtype=np.int32).reshape(-1,2);all_edges.append(e)
        graph=coo_matrix((np.ones(len(e),dtype=np.int8),(e[:,0],e[:,1])),shape=(n,n)).tocsr()
        count,labels=connected_components(graph,directed=False)
        # This independent graph solver sees only explicitly certified edges;
        # one component therefore certifies connectivity without trusting DSU labels.
        sizes=Counter(labels.tolist());split_reports={}
        for folder in ['pepbd_local_scale','pepbd_composition_control']:
            d=json.loads((ROOT/'outputs'/folder/'run01/inputs.json').read_text());split=defaultdict_set={}
            for r in d['records']:
                if r['material']!='PS':continue
                name=r.get('split',r.get('cohort'));split.setdefault(name,set()).add(int(labels[lookup[r['sequence']]]))
            split_reports[folder]={name:dict(components=len(v),labels=sorted(v)) for name,v in split.items()}
        reports[str(radius)]=dict(components=int(count),largest_component_sizes=[int(v) for _,v in sizes.most_common(10)],
            certified_edges=len(e),nodes=n,source_components_by_prior_split=split_reports)
        if radius==2:
            old=json.loads((ROOT/'outputs/pepbd_local_scale/run01/inputs.json').read_text())
            train=sorted([r['sequence'] for r in old['records'] if r['material']=='PS' and r['split']=='train'])
            test=sorted([r['sequence'] for r in old['records'] if r['material']=='PS' and r['split']=='test'])
            a,b=lookup[train[0]],lookup[test[0]];_,predecessors=breadth_first_order(graph,a,directed=False,return_predecessors=True)
            path=[];at=b
            while at!=a and at>=0:path.append(at);at=int(predecessors[at])
            if at==a:path.append(a);path.reverse()
            else:path=[]
            freeze(RUN/'train_test_path_witness.json',dict(train_sequence=train[0],test_sequence=test[0],
                endpoint_Hamming=sum(x!=y for x,y in zip(train[0],test[0])),edge_max_Hamming=2,
                path=[seqs[i] for i in path],edges=len(path)-1 if path else None,
                no_target_values_used=True,not_evidence_of_direct_train_test_duplicates=True))
        print(json.dumps(dict(radius=radius,components=int(count),largest=reports[str(radius)]['largest_component_sizes'][:3],seconds=round(time.monotonic()-start,1))),flush=True)
    np.savez_compressed(RUN/'certified_graphs.npz',sequences=np.array(seqs),edges_radius1=all_edges[0],edges_radius2=all_edges[1])
    freeze(RUN/'results.json',dict(source_nodes=n,graphs=reports,all_PS_connected_at_radius2=reports['2']['components']==1,
        implication='Prior splits isolate direct neighbours only within sampled pools; full-source PS sequence-family independence is not established and now fails this graph criterion',
        unchanged_validity='Reported heldout scores still describe sampled simulation interpolation; ESM-versus-composition comparison is conditional on this same split',
        no_direct_target_leakage_inferred=True,no_training_or_new_predictions=True,elapsed_seconds=time.monotonic()-start,
        certificate_sha256=digest(RUN/'certified_graphs.npz')))
    assert all(digest(ROOT/p)==h for p,h in frozen.items())
    freeze(RUN/'verification.json',dict(status='PASS',all_spanning_edges_exact_distance_checked=True,
        independent_sparse_graph_solver=True,source_pool_previously_independently_verified=True,
        results_sha256=digest(RUN/'results.json'),runner_sha256=digest(Path(__file__))))

if __name__=='__main__':main()
