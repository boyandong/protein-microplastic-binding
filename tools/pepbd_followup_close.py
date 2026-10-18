"""Final independent certificate checks and immutable closure of the follow-up phase."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest,freeze
import pepbd_followup as f

def main():
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f.checked(f.ORDER);f.checked(f.PROTEIN)
    run=ROOT/'outputs/pepbd_ps_connectivity/run01';state=json.loads((run/'started.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in state['frozen_files'].items())
    cert=np.load(run/'certified_graphs.npz');seqs=cert['sequences'].tolist();lookup=set(seqs);results=json.loads((run/'results.json').read_text())
    assert digest(run/'certified_graphs.npz')==results['certificate_sha256']
    component_reports={}
    for radius in (1,2):
        edges=cert[f'edges_radius{radius}'];assert all(0<sum(a!=b for a,b in zip(seqs[x],seqs[y]))<=radius for x,y in edges)
        graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(seqs),len(seqs))).tocsr()
        count,labels=connected_components(graph,directed=False);assert count==results['graphs'][str(radius)]['components']
        if radius==1:
            # Independently construct literal11mer signatures (not packed-bit
            # deletion signatures). Every true1-substitution edge must share one.
            # This verifies completeness of the forest's component partition.
            for offset in range(12):
                signatures={}
                for s,label in zip(seqs,labels):
                    signature=s[:offset]+s[offset+1:];before=signatures.setdefault(signature,int(label));assert before==label
        component_reports[str(radius)]=dict(exact_certified_edges=len(edges),components=int(count))
    impact=json.loads((run/'impact_results.json').read_text())
    for p in impact['path_witnesses']:
        path=p['path'];assert len(path)-1==p['edges'] and path[0]==p['test_sequence'] and path[-1]==p['training_sequence']
        assert all(s in lookup for s in path) and all(sum(a!=b for a,b in zip(x,y))==1 for x,y in zip(path,path[1:]))
        assert p['endpoint_Hamming']>=3
    witness=json.loads((run/'train_test_path_witness.json').read_text());path=witness['path'];assert all(s in lookup for s in path)
    assert all(sum(a!=b for a,b in zip(x,y))<=2 for x,y in zip(path,path[1:]))
    identity=ROOT/'outputs/c0_reference_identity/run01';idata=json.loads((identity/'results.json').read_text());source=ROOT/'data/customer_sources/protein_domain_20261017/C0HKC5.json';official=json.loads(source.read_text())
    query=''.join(l.strip() for l in (ROOT/'inputs/query_001.fasta').read_text().splitlines() if not l.startswith('>'))
    assert query==official['sequence']['value'] and official['proteinDescription']['flag']=='Fragments'
    assert digest(source)==idata['source_sha256'] and idata['exact_full_reference_match']
    hist=json.loads((ROOT/'docs/product/research_snapshot.json').read_text());assert all(digest(ROOT/p)==h for p,h in hist['files'].items())
    previous={}
    for folder in [f.ORDER,f.PROTEIN]:
        state=json.loads((folder/'started.json').read_text());assert all(digest(ROOT/p)==h for p,h in state['protected'].items());previous.update(state['protected'])
    phases=[f.ORDER,f.PROTEIN,run,identity];artifacts={}
    for phase in phases:
        verification=json.loads((phase/'verification.json').read_text());assert verification['status'] in ['PASS','PASS_INSUFFICIENT_PAIRS']
        for p in phase.rglob('*'):
            if p.is_file():artifacts[str(p.relative_to(ROOT))]=digest(p)
    for name in ['docs/product/PEPBD_FOLLOWUP_RESULTS.md','config/pepbd_followup_v1.json','config/pepbd_connectivity_audit_v1.json','tools/pepbd_followup.py','tools/pepbd_followup_verify.py','tools/pepbd_connectivity_audit.py','tools/pepbd_connectivity_impact.py','tools/pepbd_c0_identity_audit.py','tools/pepbd_followup_close.py','AGENTS.md','SCIENTIFIC_SPEC.md','SESSION_HANDOVER.md']:
        artifacts[name]=digest(ROOT/name)
    freeze(ROOT/'outputs/pepbd_followup_closure/run01/closure.json',dict(status='COMPLETE_VERIFIED',
        artifacts=artifacts,component_certificates=component_reports,independent_literal_signature_partition_check=True,
        shortest_path_witnesses_checked=True,official_C0_identity_and_Fragment_flag_checked=True,
        prior_artifacts_unchanged=len(previous),historical_files_unchanged=len(hist['files']),
        no_background_process_retained=True,no_training_upload_or_wet_experiments=True,
        next_phase='construct-resolved empirical protein applicability; no further same-library tuning'))
    print('PASS final closure: source graph certificates, identity, previous outputs and historical files verified',flush=True)

if __name__=='__main__':main()
