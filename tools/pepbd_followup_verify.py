"""Read-only independent replay and preservation checks for frozen follow-ups."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,inspect,itertools,json,math,statistics,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
import pepbd_followup as f

def predictions(raw,run,seqs,kind):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    from torch import nn
    if kind=='ESM':
        scale=np.load(f.LEARN/'normalisation.npz');x=((raw-scale['feature_mean'])/scale['feature_std'])[:,None,:]
    else:
        scale=np.load(f.cc.RUN/'composition_normalisation.npz')
        x=np.array([[s.count(a)/12 for a in 'ADEFGHIKLMNQRSTVWY'] for s in seqs],dtype=np.float32)
        x=((x-scale['mean'])/scale['std'])[:,None,:]
    torch.set_num_threads(1);out=[]
    for seed in (0,1,2):
        head=InteractionHead(input_dim=480 if kind=='ESM' else 18,material_dim=16)
        if kind=='composition_capacity_control':head.projection=nn.Sequential(nn.Linear(18,301),nn.ReLU(),nn.Linear(301,32))
        path=f.LEARN/f'n100000_seed{seed}.safetensors' if kind=='ESM' else f.cc.RUN/f'{kind}_seed{seed}.safetensors'
        head.load_state_dict(load_file(path));head.eval();values=[]
        with torch.inference_mode():
            for off in range(0,len(x),512):values.extend(head(torch.tensor(x[off:off+512]),torch.full((len(x[off:off+512]),),2,dtype=torch.long)).numpy())
        out.append(values)
    return np.array(out)

def verify_features(run,seqs):
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    raw=np.load(run/'features.npz')['raw_mean'];manifest=json.loads((run/'encoding_manifest.json').read_text())
    assert digest(run/'features.npz')==manifest['features_sha256'] and raw.shape==(len(seqs),480)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(f.ENC,local_files_only=True)
    encoder=AutoModel.from_pretrained(f.ENC,local_files_only=True,add_pooling_layer=False).eval().requires_grad_(False);error=0.
    for i in sorted(set([0,len(seqs)//3,len(seqs)//2,len(seqs)-1])):
        with torch.inference_mode():x=encoder(**tokenizer(seqs[i],return_tensors='pt')).last_hidden_state[0,1:-1].mean(0).numpy()
        error=max(error,float(np.max(np.abs(x-raw[i]))))
    assert error<1e-4
    return raw,error

def preservation(run):
    state=json.loads((run/'started.json').read_text());history=json.loads((ROOT/'docs/product/research_snapshot.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in state['protected'].items())
    assert all(digest(ROOT/p)==h for p,h in history['files'].items())
    return dict(protected_prior_artifacts=len(state['protected']),historical_files=len(history['files']),changed=[])

def order():
    import numpy as np
    from scipy.stats import rankdata
    from psbinder.datasets import stream_pepbd_rows
    run=f.ORDER;cfg=f.checked(run);data=json.loads((run/'inputs.json').read_text());pool=np.load(run/'source_pool.npz')
    prep=json.loads((run/'prepared.json').read_text());assert digest(run/'inputs.json')==prep['inputs_sha256'] and digest(run/'source_pool.npz')==prep['source_pool_sha256']
    assert digest(ROOT/data['source'])==data['source_sha256']
    assert all(digest(ROOT/p)==h for p,h in data['reference_sources'].items())
    source=defaultdict(list)
    for s,y in stream_pepbd_rows(ROOT/data['source']):
        if len(s)==12 and set(s)<=set('ACDEFGHIKLMNPQRSTVWY') and math.isfinite(y):source[s].append(y)
    assert set(source)==set(pool['sequence'].tolist())
    target={s:statistics.median(v) for s,v in source.items()};del source
    assert all(abs(target[s]-y)<1e-10 for s,y in zip(pool['sequence'],pool['target']))
    groups,_=f.group_sequences(pool['sequence'].tolist()+data['references']);assert all(groups[s]==g for s,g in zip(pool['sequence'],pool['group']))
    forbidden={groups[s] for s in data['references']};families=defaultdict(list)
    for s in pool['sequence']:
        if groups[s] not in forbidden:families[''.join(sorted(s))].append(s)
    eligible={k:v for k,v in families.items() if len(v)>=2};replayed=[];used=set()
    for family in sorted(eligible,key=lambda s:f.key('family|'+s,cfg['seed'])):
        a,b=sorted(eligible[family],key=lambda s:f.key('variant|'+s,cfg['seed']))[:2];gg={groups[a],groups[b]}
        if gg&used:continue
        used.update(gg);replayed.append((family,a,b))
        if len(replayed)==cfg['maximum_composition_families']:break
    assert replayed==[(p['composition'],p['a'],p['b']) for p in data['pairs']]
    roles={s:'reference' for s in data['references']};seqs=[]
    for p in data['pairs']:
        assert Counter(p['a'])==Counter(p['b']) and p['a']!=p['b']
        assert target[p['a']]==p['target_a'] and target[p['b']]==p['target_b']
        for name in ['a','b']:
            s=p[name];assert s not in roles;roles[s]=p['id'];seqs.append(s)
    comparisons=0
    for offset in (0,4,8):
        buckets=defaultdict(lambda:defaultdict(list))
        for s,role in roles.items():buckets[s[offset:offset+4]][role].append(s)
        for bucket in buckets.values():
            for a,b in itertools.combinations(bucket,2):
                if a=='reference' and b=='reference':continue
                for sa in bucket[a]:
                    for sb in bucket[b]:
                        comparisons+=1;distance=0
                        for x,y in zip(sa,sb):
                            distance+=x!=y
                            if distance>2:break
                        assert distance>2
    print('Order source, selection, exact composition and leakage verified',flush=True)
    if not seqs:
        freeze(run/'verification.json',dict(status='PASS_INSUFFICIENT_PAIRS',**preservation(run)));return
    raw,encoder_error=verify_features(run,seqs);saved=np.load(run/'predictions.npz');result=json.loads((run/'results.json').read_text())
    assert digest(run/'predictions.npz')==result['predictions_sha256']
    scale=np.load(f.LEARN/'normalisation.npz');dy=np.array([(target[p['a']]-target[p['b']])/scale['target_std'][2] for p in data['pairs']])
    assert np.array_equal(saved['target_delta'],dy);informative=np.abs(dy)>1e-12;replay_error=0.
    for kind in ['ESM','composition_same_body','composition_capacity_control']:
        pp=predictions(raw,run,seqs,kind);replay_error=max(replay_error,float(np.max(np.abs(pp-saved[kind]))));dp=pp.mean(0)[::2]-pp.mean(0)[1::2]
        values=np.array([.5 if abs(p)<=1e-6 else float(p*y>0) for p,y in zip(dp,dy)])[informative]
        assert abs(values.mean()-result['methods'][kind]['pair_direction_accuracy'])<1e-12
        assert abs(np.abs(dp-dy).mean()-result['methods'][kind]['difference_MAE'])<1e-6
        rng=np.random.default_rng(cfg['seed']+1);means=[rng.choice(values,len(values),replace=True).mean() for _ in range(cfg['bootstrap_replicates'])]
        assert np.max(np.abs(np.quantile(means,[.025,.975])-result['methods'][kind]['pair_direction_95CI']))<1e-12
        if kind!='ESM':assert np.max(np.abs(dp))<1e-6
    assert replay_error<1e-6
    freeze(run/'verification.json',dict(status='PASS',source_medians=True,target_independent_pair_selection=True,
        exact_composition=True,global_component_selection_replayed=True,independent_direct_Hamming_check=True,
        distance_comparisons=comparisons,encoder_singleton_max_error=encoder_error,prediction_max_error=replay_error,
        direction_and_bootstrap_replayed=True,results_sha256=digest(run/'results.json'),verifier_sha256=digest(Path(__file__)),**preservation(run)))
    print('PASS recorded-order verification',flush=True)

def protein():
    import numpy as np
    from scipy.stats import rankdata
    from psbinder.product.pepbd_delta_model import InteractionHead
    run=f.PROTEIN;cfg=f.checked(run);data=json.loads((run/'inputs.json').read_text());result=json.loads((run/'results.json').read_text())
    assert digest(run/'inputs.json')==json.loads((run/'prepared.json').read_text())['inputs_sha256']
    assert digest(run/'predictions.npz')==result['predictions_sha256']
    queries=data['queries'];rng=np.random.default_rng(cfg['seed']+2);used=[]
    for p in data['proteins']:
        assert digest(ROOT/p['source'])==p['source_sha256']
        if p['source_url']:
            source=json.loads((ROOT/p['source']).read_text());a=p['chain_start'];b=p['chain_end']
            chains=[c for c in source['features'] if c['type']=='Chain' and all(c['location'][t].get('modifier')=='EXACT' for t in ['start','end'])]
            assert len(chains)==1 and p['sequence']==source['sequence']['value'][a-1:b]
            assert a==chains[0]['location']['start']['value'] and b==chains[0]['location']['end']['value']
        else:
            source=''.join(l.strip() for l in (ROOT/p['source']).read_text().splitlines() if not l.startswith('>'));assert source==p['sequence']
        seq=p['sequence'];assert queries[p['whole_index']]['sequence']==seq;used.append(p['whole_index']);seen={seq}
        for i in p['shuffle_indices']:
            while True:
                perm=''.join(rng.permutation(list(seq)))
                if perm not in seen:break
            seen.add(perm);assert queries[i]['sequence']==perm and Counter(perm)==Counter(seq);used.append(i)
        assert len(p['window_indices'])==len(seq)-11
        for offset,i in enumerate(p['window_indices']):
            assert queries[i]['sequence']==seq[offset:offset+12] and queries[i]['offset_1based']==offset+1;used.append(i)
        assert p['supported_window_indices']==[i for i in p['window_indices'] if not(set(queries[i]['sequence'])&set('CP'))]
    assert sorted(used)==list(range(len(queries)))
    raw,encoder_error=verify_features(run,[q['sequence'] for q in queries]);pred=predictions(raw,run,None,'ESM');saved=np.load(run/'predictions.npz')['ESM']
    replay_error=float(np.max(np.abs(pred-saved)));assert replay_error<1e-6
    view_values=defaultdict(list);seed_ranks={}
    for p in data['proteins']:
        r=result['proteins'][p['id']];views={'whole_sequence_mean':saved[:,p['whole_index']],
            'mean_all_stride1_isolated12mer_scores':saved[:,p['window_indices']].mean(1),
            'mean_noCP_isolated12mer_scores_diagnostic_only':saved[:,p['supported_window_indices']].mean(1) if p['supported_window_indices'] else None}
        for name,v in views.items():
            view_values[name].append(float(v.mean()) if v is not None else None)
            if v is None:assert r['scores'][name] is None
            else:assert np.max(np.abs(v-r['scores'][name]['per_seed']))<1e-7 and abs(float(v.mean())-r['scores'][name]['mean'])<1e-7
        assert r['noCP_window_count']==len(p['supported_window_indices']) and r['all_window_count']==len(p['sequence'])-11
    ids=[p['id'] for p in data['proteins']]
    for name,values in view_values.items():
        good=[i for i,v in enumerate(values) if v is not None];ranks=rankdata([values[i] for i in good])
        assert {ids[i]:float(rank) for i,rank in zip(good,ranks)}==result['exploratory_pool_ranks'][name]
    for seed in range(3):seed_ranks[str(seed)]={p['id']:float(rank) for p,rank in zip(data['proteins'],rankdata([saved[seed,p['whole_index']] for p in data['proteins']]))}
    domain=np.load(run/'domain_reference.npz');assert digest(run/'domain_reference.npz')==result['domain_reference_sha256']
    old=json.loads((f.LEARN/'inputs.json').read_text());enc=json.loads((f.LEARN/'encoding_manifest.json').read_text());cache=np.load(f.LEARN/'mean_ESM.npy',mmap_mode='r');lookup={s:i for i,s in enumerate(enc['sequences'])}
    indices=[lookup[old['records'][i]['sequence']] for i in old['train_indices']['100000']]
    lo,hi=np.quantile(np.asarray(cache[indices]),[.005,.995],axis=0);assert np.array_equal(lo,domain['low']) and np.array_equal(hi,domain['high'])
    scale=np.load(f.LEARN/'normalisation.npz');outside=((raw<lo)|(raw>hi)).mean(1);norm=np.sqrt((((raw-scale['feature_mean'])/scale['feature_std'])**2).mean(1))
    assert np.array_equal(outside,domain['query_outside']) and np.array_equal(norm,domain['query_norm'])
    refdata=json.loads((f.cc.RUN/'inputs.json').read_text());ref=np.load(f.cc.RUN/'features.npz')['raw_mean'];ref=ref[np.array([r['material']=='PS' for r in refdata['records']])]
    refnorm=np.sqrt((((ref-scale['feature_mean'])/scale['feature_std'])**2).mean(1));refoutside=((ref<lo)|(ref>hi)).mean(1)
    assert np.array_equal(refnorm,domain['PS_holdout_norm']) and np.array_equal(refoutside,domain['PS_holdout_outside'])
    for p in data['proteins']:
        r=result['proteins'][p['id']];i=p['whole_index']
        assert r['whole_norm_reference_percentile']==float((refnorm<=norm[i]).mean())
        assert r['whole_outside_reference_percentile']==float((refoutside<=outside[i]).mean())
    assert list(inspect.signature(InteractionHead.forward).parameters)==['self','tokens','material']
    assert result['condition_inputs']==dict(material=True,particle_size=False,ph=False,salt=False,surface=False)
    freeze(run/'verification.json',dict(status='PASS',official_chain_provenance=True,all_windows_and_shuffle_compositions=True,
        deterministic_shuffle_replay=True,encoder_singleton_max_error=encoder_error,prediction_max_error=replay_error,
        all_view_aggregations_and_ranks=True,whole_view_per_seed_ranks=seed_ranks,train_only_geometry_bounds=True,
        geometry_and_reference_replayed=True,sequence_and_material_only_architecture=True,results_sha256=digest(run/'results.json'),
        verifier_sha256=digest(Path(__file__)),**preservation(run)))
    print('PASS protein-domain verification',flush=True)

if __name__=='__main__':
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    {'order':order,'protein':protein}[sys.argv[1]]()
