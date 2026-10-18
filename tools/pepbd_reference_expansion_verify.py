"""Independent sequence, inference, direction and preservation replay; no refitting."""
from pathlib import Path
from collections import Counter
import itertools,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
import pepbd_reference_expansion as r
from pepbd_followup_verify import predictions

def main():
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    from scipy.stats import rankdata
    data=r.checked();run=r.RUN;refs={p['id']:p for p in data['references']};source=json.loads((run/'source_verification.json').read_text());assert source['status']=='PASS'
    assert source['inputs_sha256']==digest(run/'inputs.json')
    def chain(accession):
        d=json.loads((r.SOURCE/f'{accession}.json').read_text());a=[f for f in d['features'] if f['type']=='Chain'];assert len(a)==1
        start=a[0]['location']['start']['value'];end=a[0]['location']['end']['value']
        return d['sequence']['value'][start-1:end]
    for id,accession in [('HSA','P02768'),('OVA','P01012'),('HCAI','P00915'),('Calbindin_WT_reference','P02633'),('betaLG_B_reference','P02754'),('HCAII_WT_diagnostic','P00918')]:
        assert refs[id]['sequence']==chain(accession)
    beta=list(chain('P02754'));assert beta[63]=='G' and beta[117]=='A';beta[63]='D';beta[117]='V';assert refs['betaLG_A_reference']['sequence']==''.join(beta)
    wt=chain('P00918');assert wt.count('C')==1;pseudo=wt.replace('C','S');assert refs['HCAII_pseudoWT']['sequence']==pseudo
    assert refs['trHCAII_pseudoWT']['sequence']==pseudo[17:]
    assert refs['HCAII_pseudoWT']['mapping']['numbering_discrepancy'] and refs['Calbindin_WT_reference']['role']=='clone_unresolved_reference_only'
    queries=data['queries'];used=[]
    for p in data['references']:
        if p['reuse_old']:continue
        assert queries[p['whole_index']]['sequence']==p['sequence'];used.append(p['whole_index'])
        assert len(p['window_indices'])==len(p['sequence'])-11
        for offset,i in enumerate(p['window_indices']):assert queries[i]['sequence']==p['sequence'][offset:offset+12] and queries[i]['offset_1based']==offset+1;used.append(i)
        assert p['supported_window_indices']==[i for i in p['window_indices'] if not(set(queries[i]['sequence'])&set('CP'))]
    assert sorted(used)==list(range(len(queries)))
    encoding=json.loads((run/'encoding_manifest.json').read_text());assert digest(run/'features.npz')==encoding['features_sha256']
    raw=np.load(run/'features.npz')['raw_mean'];saved=np.load(run/'predictions.npz')['ESM'];scores=json.loads((run/'scores.json').read_text());result=json.loads((run/'results.json').read_text())
    assert digest(run/'predictions.npz')==scores['predictions_sha256'] and digest(run/'scores.json')==result['scores_sha256']
    torch.set_num_threads(4);tokenizer=AutoTokenizer.from_pretrained(r.f.ENC,local_files_only=True);encoder=AutoModel.from_pretrained(r.f.ENC,local_files_only=True,add_pooling_layer=False).eval().requires_grad_(False)
    encoder_error=0.
    for id in ['HSA','OVA','HCAI','HCAII_pseudoWT','trHCAII_pseudoWT','betaLG_A_reference']:
        p=refs[id];i=p['whole_index']
        with torch.inference_mode():v=encoder(**tokenizer(p['sequence'],return_tensors='pt')).last_hidden_state[0,1:-1].mean(0).numpy()
        encoder_error=max(encoder_error,float(np.max(np.abs(v-raw[i]))))
    assert encoder_error<1e-4;del encoder
    replay=predictions(raw,run,None,'ESM');prediction_error=float(np.max(np.abs(replay-saved)));assert prediction_error<1e-6
    old=json.loads((r.OLD/'results.json').read_text());ss=scores['references']
    for id,p in refs.items():
        s=ss[id]
        if p['reuse_old']:assert s['scores']==old['proteins'][id]['scores'] and s['old_scores_reused'];continue
        v={'whole_sequence_mean':saved[:,p['whole_index']],
            'mean_all_stride1_isolated12mer_scores':saved[:,p['window_indices']].mean(1),
            'mean_noCP_isolated12mer_scores_diagnostic_only':saved[:,p['supported_window_indices']].mean(1) if p['supported_window_indices'] else None}
        for view,x in v.items():
            if x is None:assert s['scores'][view] is None
            else:assert np.max(np.abs(x-s['scores'][view]['per_seed']))<1e-7 and abs(float(x.mean())-s['scores'][view]['mean'])<1e-7
    def ids(id):return ['betaLG_A_reference','betaLG_B_reference'] if id=='betaLG_mixture' else [id]
    for pair in result['pairs']:
        source_rows=[a for a in data['observations'] if a['study']==pair['study'] and a['context']==pair['context']]
        a=next(a for a in source_rows if a['protein']==pair['a']);b=next(a for a in source_rows if a['protein']==pair['b']);dy=a['value']-b['value'];assert dy==pair['observed_a_minus_b']
        for view,record in pair['views'].items():
            aa=[ss[i]['scores'][view]['mean'] for i in ids(pair['a'])];bb=[ss[i]['scores'][view]['mean'] for i in ids(pair['b'])]
            agrees=[(x<y)==(dy>0) if x!=y and dy else None for x in aa for y in bb]
            expected=True if all(x is True for x in agrees) else False if all(x is False for x in agrees) else None
            assert expected==record['mean_order_agreement']
        if a['error'] is not None and b['error'] is not None:assert pair['reported_error_ranges_nonoverlap']==(abs(dy)>a['error']+b['error'])
    assert len(result['pairs'])==29
    for key,summary in result['study_endpoint_summaries'].items():
        pp=[p for p in result['pairs'] if p['study']+'|'+p['endpoint']==key]
        assert len(pp)==summary['condition_comparisons']
        for view,counts in summary['views'].items():
            for value,name in [(True,'agreements'),(False,'disagreements'),(None,'ambiguous')]:assert counts[name]==sum(p['views'][view]['mean_order_agreement'] is value for p in pp)
    assert len(result['condition_direction_reversals'])==1
    assert result['condition_direction_reversals'][0]['contrast']==['P00698','P02769']
    for context,rows in result['qualitative_screening_rankings'].items():
        assert len(rows)==7
        for q in rows:
            o=next(a for a in data['observations'] if a['study']=='Nasir2015' and a['context']==context and a['protein']==q['protein']);assert o['status']==q['status']
    state=json.loads((run/'started.json').read_text());hist=json.loads((ROOT/'docs/product/research_snapshot.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in state['protected'].items()) and all(digest(ROOT/p)==h for p,h in hist['files'].items())
    # Descriptive raw-panel ranks; all14predeclared sequence entries include
    # related variants and diagnostics,so this is not a14independent-protein test.
    c0ranks={view:float(rankdata([s['scores'][view]['mean'] for s in ss.values()])[list(ss).index('C0HKC5_repository104')]) for view in next(iter(ss.values()))['scores']}
    freeze(run/'verification.json',dict(status='PASS',primary_source_tables_verified=True,official_chain_and_construct_mapping=True,
        betaLG_both_variants_checked=True,HCA_uniqueCys_mapping_flagged=True,all_windows_and_coverage=True,
        encoder_singleton_max_error=encoder_error,checkpoint_prediction_max_error=prediction_error,all_aggregations_and_directions=True,
        old_five_scores_exactly_reused=True,C0_raw14entry_descriptive_ranks=c0ranks,unknown_not_negative=True,
        protected_prior_artifacts=len(state['protected']),historical_files=len(hist['files']),changed=[],
        results_sha256=digest(run/'results.json'),source_verifier_sha256=digest(run/'source_verification.json'),verifier_sha256=digest(Path(__file__))))
    print('PASS reference expansion verification; numerical replay, source tables and preservation checks',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace');main()
