"""Two frozen inference-only follow-ups: recorded order and protein domain."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,math,statistics,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
from pepbd_local_scale import group_sequences,exposed_sequences
import pepbd_composition_control as cc
CFG=ROOT/'config/pepbd_followup_v1.json'
DOC=ROOT/'docs/product/PEPBD_FOLLOWUP_PROTOCOL.md'
ORDER=ROOT/'outputs/pepbd_recorded_order/run01'
PROTEIN=ROOT/'outputs/pepbd_protein_domain/run01'
LEARN=cc.OLD
ENC=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8'

def key(s,seed):return hashlib.sha256(f'{seed}|{s}'.encode()).hexdigest()

def start(run,protocol):
    if run.exists():raise ValueError('Frozen run exists; do not automatically restart')
    cfg=json.loads(CFG.read_text());run.mkdir(parents=True)
    code=[CFG,DOC,Path(__file__),ROOT/'tools/pepbd_composition_control.py',ROOT/'tools/pepbd_local_scale.py',ROOT/'src/psbinder/product/pepbd_delta_model.py']
    frozen={str(p.relative_to(ROOT)):digest(p) for p in code}
    for folder in [LEARN,cc.RUN]:
        for p in folder.glob('*.safetensors'):frozen[str(p.relative_to(ROOT))]=digest(p)
        for name in ['normalisation.npz','composition_normalisation.npz','inputs.json','features.npz','encoding_manifest.json']:
            if (folder/name).exists():frozen[str((folder/name).relative_to(ROOT))]=digest(folder/name)
    frozen[str((ENC/'model.safetensors').relative_to(ROOT))]=digest(ENC/'model.safetensors')
    for name in ['config.json','vocab.txt','tokenizer_config.json','special_tokens_map.json']:
        frozen[str((ENC/name).relative_to(ROOT))]=digest(ENC/name)
    protected={}
    for root in (ROOT/'outputs').iterdir():
        oldrun=root/'run01'
        if oldrun==run or root.name not in ['pepbd_local_scale','pepbd_delta_pilot','pepbd_material_capacity','pepbd_literature_challenge','pepbd_c0_inference','ps_experimental_validation','ps_exploratory_panel','pepbd_composition_control','pepbd_recorded_order']:continue
        for p in oldrun.rglob('*'):
            if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    freeze(run/'started.json',dict(protocol=protocol,config=cfg,frozen_files=frozen,protected=protected,python=sys.executable))
    for p,name in [(CFG,'config_snapshot.json'),(DOC,'protocol_snapshot.md'),(Path(__file__),'runner_snapshot.py')]:
        (run/name).write_bytes(p.read_bytes())
    return cfg

def checked(run):
    m=json.loads((run/'started.json').read_text())
    assert all(digest(ROOT/p)==h for p,h in m['frozen_files'].items())
    return m['config']

def encode_sequences(seqs,run,batch=128):
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel
    if (run/'encoding_started.json').exists():raise ValueError('Encoding already started; inspect before retry')
    freeze(run/'encoding_started.json',dict(sequences=len(seqs),encoder_sha256=digest(ENC/'model.safetensors')))
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(ENC,local_files_only=True)
    model=AutoModel.from_pretrained(ENC,local_files_only=True,add_pooling_layer=False).eval().requires_grad_(False)
    raw=np.empty((len(seqs),480),dtype=np.float32);starttime=time.monotonic();last=starttime
    # Group lengths to avoid padding long proteins to albumin length unnecessarily.
    order=sorted(range(len(seqs)),key=lambda i:len(seqs[i]))
    with torch.inference_mode():
        for off in range(0,len(order),batch):
            ii=order[off:off+batch]
            token=tokenizer([seqs[i] for i in ii],return_tensors='pt',padding=True,return_special_tokens_mask=True)
            special=token.pop('special_tokens_mask').bool();mask=token['attention_mask'].bool()&~special
            hidden=model(**token).last_hidden_state
            assert mask.sum(1).tolist()==[len(seqs[i]) for i in ii]
            value=(hidden*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
            raw[ii]=value.numpy()
            if time.monotonic()-last>40:print(f'Encoded {off+len(ii)}/{len(seqs)} sequences',flush=True);last=time.monotonic()
    np.savez_compressed(run/'features.npz',raw_mean=raw)
    freeze(run/'encoding_manifest.json',dict(features_sha256=digest(run/'features.npz'),rows=len(raw),elapsed_seconds=time.monotonic()-starttime))
    return raw

def predict(raw,kind='ESM',seqs=None):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    if kind=='ESM':
        scale=np.load(LEARN/'normalisation.npz');X=((raw-scale['feature_mean'])/scale['feature_std'])[:,None,:]
    else:
        scale=np.load(cc.RUN/'composition_normalisation.npz')
        X=np.array([cc.fractions(s,'ADEFGHIKLMNQRSTVWY') for s in seqs],dtype=np.float32)
        X=((X-scale['mean'])/scale['std'])[:,None,:]
    result=[]
    for seed in (0,1,2):
        head=cc.make_model(kind);path=LEARN/f'n100000_seed{seed}.safetensors' if kind=='ESM' else cc.RUN/f'{kind}_seed{seed}.safetensors'
        head.load_state_dict(load_file(path));head.task_trained=True
        result.append(np.concatenate([head.predict(torch.tensor(X[o:o+512]),torch.full((len(X[o:o+512]),),2,dtype=torch.long)).numpy() for o in range(0,len(X),512)]))
    return np.stack(result)

def order_prepare():
    import numpy as np
    from psbinder.datasets import stream_pepbd_rows
    cfg=start(ORDER,'PEPBD-RECORDED-ORDER-01');source=ROOT/'data/raw/pepbd/Data__PS.xlsx';sha=digest(source)
    old_sources=json.loads((LEARN/'inputs.json').read_text())['sources']
    assert sha==next(v['sha256'] for p,v in old_sources.items() if Path(p).name==source.name)
    paths=[LEARN/'inputs.json',cc.RUN/'inputs.json',ROOT/'outputs/pepbd_delta_pilot/run01/inputs.json',ROOT/'outputs/sequence_ps_v1/run01/inputs.json',ROOT/'outputs/pepbd_literature_challenge/run01/panel.json',ROOT/'outputs/ps_experimental_validation/run01/manifest.json',ROOT/'outputs/ps_exploratory_panel/run01/panel_manifest.json']
    refs=set()
    for p in paths:refs.update(exposed_sequences(json.loads(p.read_text())))
    values=defaultdict(list);starttime=time.monotonic()
    for s,y in stream_pepbd_rows(source):
        if len(s)==12 and set(s)<=set('ACDEFGHIKLMNPQRSTVWY') and math.isfinite(y):values[s].append(y)
    targets={s:statistics.median(v) for s,v in values.items()};del values
    print(f'PS source deduplicated: {len(targets)}; references: {len(refs)}',flush=True)
    groups,audit=group_sequences(list(targets)+list(refs));forbidden={groups[s] for s in refs}
    families=defaultdict(list)
    for s in targets:
        if groups[s] not in forbidden:families[''.join(sorted(s))].append(s)
    eligible={f:v for f,v in families.items() if len(v)>=2};pairs=[];used=set();skipped=0
    for f in sorted(eligible,key=lambda s:key('family|'+s,cfg['seed'])):
        a,b=sorted(eligible[f],key=lambda s:key('variant|'+s,cfg['seed']))[:2];gg={groups[a],groups[b]}
        if gg&used:skipped+=1;continue
        pairs.append(dict(id=f'P{len(pairs)+1:04d}',composition=f,a=a,b=b,target_a=targets[a],target_b=targets[b],component_a=groups[a],component_b=groups[b],available_variants=len(eligible[f])))
        used.update(gg)
        if len(pairs)==cfg['maximum_composition_families']:break
    assert digest(source)==sha
    freeze(ORDER/'inputs.json',dict(pairs=pairs,references=sorted(refs),reference_sources={str(p.relative_to(ROOT)):digest(p) for p in paths},
        source=str(source.relative_to(ROOT)),source_sha256=sha,unique_source=len(targets),eligible_composition_families=len(eligible),
        excluded_records=sum(groups[s] in forbidden for s in targets),skipped_reused_components=skipped,group_audit=audit,
        enough_families=len(pairs)>=cfg['minimum_families_for_inference'],elapsed_seconds=time.monotonic()-starttime))
    ss=sorted(targets);np.savez_compressed(ORDER/'source_pool.npz',sequence=np.array(ss),target=np.array([targets[s] for s in ss]),group=np.array([groups[s] for s in ss]))
    freeze(ORDER/'prepared.json',dict(inputs_sha256=digest(ORDER/'inputs.json'),source_pool_sha256=digest(ORDER/'source_pool.npz'),pairs=len(pairs)))
    print(f'Frozen recorded same-composition pairs: {len(pairs)}',flush=True)

def order_score():
    import numpy as np
    from scipy.stats import spearmanr
    cfg=checked(ORDER);data=json.loads((ORDER/'inputs.json').read_text());pairs=data['pairs']
    assert digest(ORDER/'inputs.json')==json.loads((ORDER/'prepared.json').read_text())['inputs_sha256']
    if (ORDER/'results.json').exists():raise ValueError('Already scored')
    seqs=[r[k] for r in pairs for k in ['a','b']]
    if not seqs:
        freeze(ORDER/'results.json',dict(status='INSUFFICIENT_PAIRS',pairs=0));return
    raw=encode_sequences(seqs,ORDER);saved={};report={};scale=np.load(LEARN/'normalisation.npz');dy=np.array([(p['target_a']-p['target_b'])/scale['target_std'][2] for p in pairs])
    informative=np.abs(dy)>1e-12;subset=np.abs(dy)>=cfg['nontrivial_target_difference_standardised']
    for kind in ['ESM','composition_same_body','composition_capacity_control']:
        pp=predict(raw,kind,seqs);saved[kind]=pp;dp=pp.mean(0)[::2]-pp.mean(0)[1::2]
        if kind!='ESM':assert np.max(np.abs(dp))<1e-6
        credit=np.where(np.abs(dp)<=1e-6,.5,(np.sign(dp)==np.sign(dy)).astype(float))
        rng=np.random.default_rng(cfg['seed']+1);values=credit[informative]
        boot=np.array([rng.choice(values,size=len(values),replace=True).mean() for _ in range(cfg['bootstrap_replicates'])]) if len(values) else np.array([.5])
        report[kind]=dict(pair_direction_accuracy=float(values.mean()) if len(values) else None,
            pair_direction_95CI=np.quantile(boot,[.025,.975]).tolist(),prediction_ties=int((np.abs(dp)<=1e-6).sum()),
            per_seed_direction_accuracy=[float(np.where(np.abs(p[::2]-p[1::2])<=1e-6,.5,np.sign(p[::2]-p[1::2])==np.sign(dy))[informative].mean()) for p in pp],
            difference_MAE=float(np.abs(dp-dy).mean()),zero_difference_MAE=float(np.abs(dy).mean()),
            difference_Spearman=float(spearmanr(dp,dy).statistic) if np.ptp(dp)>1e-8 else None,
            nontrivial_pairs=int(subset.sum()),nontrivial_direction_accuracy=float(credit[subset].mean()) if subset.any() else None)
    np.savez_compressed(ORDER/'predictions.npz',**saved,target_delta=dy)
    support=data['enough_families'] and int(informative.sum())>=50 and report['ESM']['pair_direction_95CI'][0]>.5
    freeze(ORDER/'results.json',dict(pairs=len(pairs),informative_pairs=int(informative.sum()),target_ties=int((~informative).sum()),
        methods=report,recorded_order_signal_supported=bool(support),source='simulation_not_physical_adsorption',
        inputs_sha256=digest(ORDER/'inputs.json'),predictions_sha256=digest(ORDER/'predictions.npz')))
    print(json.dumps(dict(order_result=report,supported=bool(support))),flush=True)

def protein_prepare():
    import numpy as np
    from urllib.request import urlopen,Request
    cfg=start(PROTEIN,'PEPBD-PROTEIN-DOMAIN-01')
    assert (ORDER/'results.json').exists(),'Analyze preceding experiment before advancing'
    frozen_order=json.loads((ORDER/'results.json').read_text())
    freeze(PROTEIN/'preceding_analysis.json',dict(order_results_sha256=digest(ORDER/'results.json'),
        order_signal_supported=frozen_order.get('recorded_order_signal_supported',False),
        next_step_reason='Whole-protein applicability remains unresolved regardless of order-test sign; follow predeclared audit, no refit'))
    source=ROOT/'inputs/query_001.fasta';seq=''.join(l.strip() for l in source.read_text().splitlines() if not l.startswith('>'))
    assert len(seq)==104
    proteins=[dict(id='C0HKC5_repository104',sequence=seq,source=str(source.relative_to(ROOT)),source_sha256=digest(source),
        source_url=None,construct_status='user_reported_positive_experimental_construct_unconfirmed',known_positive=True)]
    sources=ROOT/'data/customer_sources/protein_domain_20261017';sources.mkdir(parents=True,exist_ok=True);unavailable=[]
    for accession in cfg['protein_accessions']:
        url=f'https://rest.uniprot.org/uniprotkb/{accession}.json';path=sources/f'{accession}.json'
        if not path.exists():
            with urlopen(Request(url,headers={'User-Agent':'Moringa-research/1.0'}),timeout=60) as response:content=response.read()
            path.write_bytes(content)
        data=json.loads(path.read_text());assert data['primaryAccession']==accession
        chains=[f for f in data['features'] if f['type']=='Chain' and all(f['location'][p].get('modifier')=='EXACT' for p in ['start','end'])]
        if len(chains)!=1:unavailable.append(dict(id=accession,reason='no_unique_exact_Chain',count=len(chains)));continue
        chain=chains[0];a=chain['location']['start']['value'];b=chain['location']['end']['value'];seq=data['sequence']['value'][a-1:b]
        assert len(seq)==b-a+1 and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
        proteins.append(dict(id=accession,sequence=seq,source=str(path.relative_to(ROOT)),source_sha256=digest(path),source_url=url,
            chain_start=a,chain_end=b,name=chain['description'],construct_status='UniProt_mature_reference_not_assay_construct',known_positive=None,
            sequence_version=data['entryAudit']['sequenceVersion'],retrieved_date=cfg['date']))
    queries=[];rng=np.random.default_rng(cfg['seed']+2)
    for p in proteins:
        seq=p['sequence'];p['length']=len(seq);p['C_count']=seq.count('C');p['P_count']=seq.count('P')
        p['whole_index']=len(queries);queries.append(dict(protein=p['id'],kind='whole',sequence=seq))
        p['shuffle_indices']=[];seen={seq}
        for n in range(cfg['shuffle_replicates_per_protein']):
            while True:
                perm=''.join(rng.permutation(list(seq)))
                if perm not in seen:break
            seen.add(perm);p['shuffle_indices'].append(len(queries));queries.append(dict(protein=p['id'],kind='shuffle',replicate=n,sequence=perm))
        p['window_indices']=[];p['supported_window_indices']=[]
        for offset in range(len(seq)-11):
            s=seq[offset:offset+12];index=len(queries);p['window_indices'].append(index)
            if not(set(s)&set('CP')):p['supported_window_indices'].append(index)
            queries.append(dict(protein=p['id'],kind='window',offset_1based=offset+1,sequence=s))
    freeze(PROTEIN/'inputs.json',dict(proteins=proteins,queries=queries,unavailable=unavailable,labels_for_benchmark=False,
        pool_selection_before_inference=True,source_order_results_sha256=digest(ORDER/'results.json')))
    freeze(PROTEIN/'prepared.json',dict(inputs_sha256=digest(PROTEIN/'inputs.json'),proteins=len(proteins),sequences=len(queries)))
    print(json.dumps(dict(proteins=[(p['id'],p['length']) for p in proteins],queries=len(queries),unavailable=unavailable)),flush=True)

def protein_score():
    import numpy as np
    from scipy.stats import rankdata,spearmanr
    cfg=checked(PROTEIN);data=json.loads((PROTEIN/'inputs.json').read_text());assert digest(PROTEIN/'inputs.json')==json.loads((PROTEIN/'prepared.json').read_text())['inputs_sha256']
    assert all(digest(ROOT/p['source'])==p['source_sha256'] for p in data['proteins'])
    raw=encode_sequences([q['sequence'] for q in data['queries']],PROTEIN,batch=4);pred=predict(raw);np.savez_compressed(PROTEIN/'predictions.npz',ESM=pred)
    # Learn geometry bounds from original training only, compare descriptively
    # to frozen new PS holdouts. Geometry is not an adsorption probability.
    old=json.loads((LEARN/'inputs.json').read_text());enc=json.loads((LEARN/'encoding_manifest.json').read_text());features=np.load(LEARN/'mean_ESM.npy',mmap_mode='r')
    lookup={s:i for i,s in enumerate(enc['sequences'])};idx=[lookup[old['records'][i]['sequence']] for i in old['train_indices']['100000']]
    lo,hi=np.quantile(np.asarray(features[idx]),cfg['domain_feature_tail_quantiles'],axis=0)
    scale=np.load(LEARN/'normalisation.npz');z=(raw-scale['feature_mean'])/scale['feature_std'];norm=np.sqrt((z*z).mean(1));outside=((raw<lo)|(raw>hi)).mean(1)
    holdout=json.loads((cc.RUN/'inputs.json').read_text());refraw=np.load(cc.RUN/'features.npz')['raw_mean'];refmask=np.array([r['material']=='PS' for r in holdout['records']]);refraw=refraw[refmask]
    refnorm=np.sqrt((((refraw-scale['feature_mean'])/scale['feature_std'])**2).mean(1));refoutside=((refraw<lo)|(refraw>hi)).mean(1)
    np.savez_compressed(PROTEIN/'domain_reference.npz',low=lo,high=hi,PS_holdout_norm=refnorm,PS_holdout_outside=refoutside,query_norm=norm,query_outside=outside)
    summary={};view_values={name:[] for name in cfg['protein_views']}
    for p in data['proteins']:
        whole=pred[:,p['whole_index']];windows=pred[:,p['window_indices']];supported=p['supported_window_indices'];shuf=pred[:,p['shuffle_indices']]
        views=dict(whole_sequence_mean=whole,mean_all_stride1_isolated12mer_scores=windows.mean(1),
            mean_noCP_isolated12mer_scores_diagnostic_only=pred[:,supported].mean(1) if supported else None)
        for name,v in views.items():view_values[name].append(float(v.mean()) if v is not None else None)
        i=p['whole_index'];summary[p['id']]=dict(length=p['length'],C_count=p['C_count'],P_count=p['P_count'],
            noCP_window_count=len(supported),all_window_count=windows.shape[1],noCP_window_fraction=len(supported)/windows.shape[1],
            scores={name:dict(mean=float(v.mean()),per_seed=v.tolist()) if v is not None else None for name,v in views.items()},
            whole_feature_norm=float(norm[i]),whole_feature_outside_fraction=float(outside[i]),
            whole_norm_reference_percentile=float((refnorm<=norm[i]).mean()),whole_outside_reference_percentile=float((refoutside<=outside[i]).mean()),
            shuffle_mean_score=float(shuf.mean()),native_minus_shuffle_mean=float(whole.mean()-shuf.mean()),
            shuffles_better_than_native=int((shuf.mean(0)<whole.mean()).sum()),
            full_vs_all_windows_score_difference=float(whole.mean()-windows.mean()),
            physical_adsorption_probability=None,validated_recommendation=False)
    ids=[p['id'] for p in data['proteins']];ranks={}
    for name,values in view_values.items():
        good=[i for i,v in enumerate(values) if v is not None];rank=rankdata([values[i] for i in good],method='average')
        ranks[name]={ids[i]:float(r) for i,r in zip(good,rank)}
    freeze(PROTEIN/'results.json',dict(proteins=summary,exploratory_pool_ranks=ranks,lower_score_more_favourable_within_PS_only=True,
        primary_view=cfg['primary_protein_view'],no_view_selection=True,not_an_adsorption_benchmark=True,
        whole_vs_window_rank_Spearman=float(spearmanr(view_values['whole_sequence_mean'],view_values['mean_all_stride1_isolated12mer_scores']).statistic),
        geometry_reference_PS12mer_records=len(refraw),condition_inputs=dict(material=True,particle_size=False,ph=False,salt=False,surface=False),
        inputs_sha256=digest(PROTEIN/'inputs.json'),predictions_sha256=digest(PROTEIN/'predictions.npz'),
        domain_reference_sha256=digest(PROTEIN/'domain_reference.npz')))
    print(json.dumps(dict(protein_summary=summary,ranks=ranks)),flush=True)

if __name__=='__main__':
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    {'order_prepare':order_prepare,'order_score':order_score,'protein_prepare':protein_prepare,'protein_score':protein_score}[sys.argv[1]]()
