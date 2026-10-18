"""Prespecified nonlinear composition controls and two fresh test panels."""
from pathlib import Path
from collections import defaultdict
import sys,json,hashlib,heapq,statistics,math,itertools,time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from pepbd_delta_prepare import digest,freeze
from pepbd_local_scale import group_sequences,exposed_sequences,metrics

RUN=ROOT/'outputs/pepbd_composition_control/run01'
OLD=ROOT/'outputs/pepbd_local_scale/run01'
CFG=ROOT/'config/pepbd_composition_control_v1.json'
DOC=ROOT/'docs/product/PEPBD_COMPOSITION_CONTROL_PROTOCOL.md'

def key(value,seed):return hashlib.sha256(f'{seed}|{value}'.encode()).hexdigest()

def make_model(kind):
    from torch import nn
    from psbinder.product.pepbd_delta_model import InteractionHead
    if kind=='ESM':return InteractionHead(material_dim=16)
    model=InteractionHead(input_dim=18,material_dim=16)
    if kind=='composition_capacity_control':model.projection=nn.Sequential(nn.Linear(18,301),nn.ReLU(),nn.Linear(301,32))
    else:assert kind=='composition_same_body'
    return model

def fractions(seq,alphabet):return [seq.count(a)/len(seq) for a in alphabet]

def prepare():
    import numpy as np
    import torch
    from psbinder.datasets import stream_pepbd_rows
    if RUN.exists():raise ValueError('Run exists; do not rebuild holdouts')
    cfg=json.loads(CFG.read_text());old=json.loads((OLD/'inputs.json').read_text())
    prior=json.loads((OLD/'fits_complete.json').read_text());sources=old['sources']
    RUN.mkdir(parents=True);protected={}
    for folder in ['pepbd_local_scale','pepbd_delta_pilot','pepbd_material_capacity','pepbd_literature_challenge','pepbd_c0_inference','ps_experimental_validation','ps_exploratory_panel']:
        for p in (ROOT/'outputs'/folder/'run01').rglob('*'):
            if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    weights={f'n100000_seed{s}.safetensors':prior['checkpoints'][f'n100000_seed{s}.safetensors'] for s in cfg['seeds']}
    assert all(digest(OLD/n)==h for n,h in weights.items())
    freeze(RUN/'preparation_started.json',dict(config_sha256=digest(CFG),protocol_sha256=digest(DOC),runner_sha256=digest(Path(__file__)),
        model_source_sha256=digest(ROOT/'src/psbinder/product/pepbd_delta_model.py'),old_inputs_sha256=digest(OLD/'inputs.json'),
        old_scaler_sha256=digest(OLD/'normalisation.npz'),old_ridge_sha256=digest(OLD/'ridge_100000.json'),
        old_encoding_sha256=digest(OLD/'encoding_manifest.json'),ESM_checkpoints=weights,sources=sources,
        protected_artifacts=protected,python=sys.executable,torch=torch.__version__,device='cpu'))
    for path,name in [(CFG,'config_snapshot.json'),(DOC,'protocol_snapshot.md'),(Path(__file__),'runner_snapshot.py')]:
        (RUN/name).write_bytes(path.read_bytes())
    rows=[];audit={};start=time.monotonic();alphabet=set('ACDEFGHIKLMNPQRSTVWY')
    for material in cfg['materials']:
        path=ROOT/'data/raw/pepbd'/f'Data__{material}.xlsx'
        expected=next(v for p,v in sources.items() if Path(p).name==path.name)
        assert digest(path)==expected['sha256'];observed=defaultdict(list)
        for seq,y in stream_pepbd_rows(path):
            if len(seq)==12 and set(seq)<=alphabet and math.isfinite(y):observed[seq].append(y)
        chosen=heapq.nsmallest(cfg['fresh_pool_per_material'],observed,key=lambda s:key(material+'|'+s,cfg['sampling_seed']))
        for seq in chosen:rows.append(dict(id=material+':'+seq,sequence=seq,material=material,target=statistics.median(observed[seq]),n_source_rows=len(observed[seq])))
        audit[material]=dict(unique_source_sequences=len(observed),pool=len(chosen));del observed
        assert digest(path)==expected['sha256'];print('Fresh source sample frozen: '+material,flush=True)
    ref_paths=[OLD/'inputs.json',ROOT/'outputs/pepbd_delta_pilot/run01/inputs.json',ROOT/'outputs/sequence_ps_v1/run01/inputs.json',
        ROOT/'outputs/pepbd_literature_challenge/run01/panel.json',ROOT/'outputs/ps_experimental_validation/run01/manifest.json',
        ROOT/'outputs/ps_exploratory_panel/run01/panel_manifest.json']
    refs=set()
    for path in ref_paths:refs.update(exposed_sequences(json.loads(path.read_text())))
    groups,group_audit=group_sequences(list(refs)+[r['sequence'] for r in rows]);forbidden={groups[s] for s in refs}
    available=defaultdict(list);excluded=0
    for r in rows:
        group=groups[r['sequence']]
        if group in forbidden:excluded+=1;continue
        cohort='A' if int(key(group,cfg['sampling_seed']+1),16)<2**255 else 'B'
        r.update(group=group,cohort=cohort);available[r['material'],cohort].append(r)
    selected=[]
    for material in cfg['materials']:
        for cohort in cfg['cohorts']:
            pool=sorted(available[material,cohort],key=lambda r:key(r['id'],cfg['sampling_seed']+2))
            assert len(pool)>=cfg['test_records_per_material_per_cohort'],'Insufficient fresh pool; no threshold relaxation'
            selected+=pool[:cfg['test_records_per_material_per_cohort']]
    selected.sort(key=lambda r:(r['cohort'],r['material'],r['id']))
    freeze(RUN/'inputs.json',dict(protocol=cfg,records=selected,references=sorted(refs),reference_sources={str(p.relative_to(ROOT)):digest(p) for p in ref_paths},
        source_audit=audit,group_audit=group_audit,excluded_reference_component_records=excluded,
        available_counts={m+'_'+c:len(v) for (m,c),v in available.items()},
        train_indices=old['train_indices']['100000'],validation_indices=old['split_indices']['val'],
        sources=sources,component_isolation_scope='sampled_pool_and_all_prior_references_not_unsampled_intermediates'))
    np.savez_compressed(RUN/'sampled_pool.npz',sequence=np.array([r['sequence'] for r in rows]),material=np.array([r['material'] for r in rows]),
        target=np.array([r['target'] for r in rows]),group=np.array([groups[r['sequence']] for r in rows]))
    freeze(RUN/'prepared.json',dict(status='FROZEN_BEFORE_FITTING_OR_FRESH_TEST_PREDICTIONS',inputs_sha256=digest(RUN/'inputs.json'),
        pool_sha256=digest(RUN/'sampled_pool.npz'),elapsed_seconds=time.monotonic()-start,rows=len(selected),excluded=excluded))
    print(json.dumps(dict(prepared=True,new_test_records=len(selected),excluded=excluded)),flush=True)

def checked():
    cfg=json.loads(CFG.read_text());pre=json.loads((RUN/'preparation_started.json').read_text())
    assert digest(CFG)==pre['config_sha256'] and digest(DOC)==pre['protocol_sha256'] and digest(Path(__file__))==pre['runner_sha256']
    assert digest(OLD/'inputs.json')==pre['old_inputs_sha256'] and digest(OLD/'normalisation.npz')==pre['old_scaler_sha256']
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==pre['model_source_sha256']
    assert digest(OLD/'ridge_100000.json')==pre['old_ridge_sha256']
    assert digest(OLD/'encoding_manifest.json')==pre['old_encoding_sha256']
    assert all(digest(OLD/n)==h for n,h in pre['ESM_checkpoints'].items())
    assert all(digest(ROOT/p)==v['sha256'] for p,v in pre['sources'].items())
    data=json.loads((RUN/'inputs.json').read_text());assert digest(RUN/'inputs.json')==json.loads((RUN/'prepared.json').read_text())['inputs_sha256']
    assert all(digest(ROOT/p)==h for p,h in data['reference_sources'].items())
    return cfg,data

def training_arrays(cfg,data,old):
    import numpy as np
    # Only old train/validation records are materialized; neither oldtest nor fresh
    # holdout labels or features can enter fitting through this interface.
    indices=data['train_indices']+data['validation_indices']
    rr=[old['records'][i] for i in indices]
    raw=np.array([fractions(r['sequence'],cfg['composition_alphabet']) for r in rr],dtype=np.float32)
    n=len(data['train_indices']);mean=raw[:n].mean(0);std=raw[:n].std(0)
    assert np.all(std>1e-8)
    X=((raw-mean)/std)[:,None,:]
    M=np.array([cfg['materials'].index(r['material']) for r in rr],dtype=np.int64)
    scale=np.load(OLD/'normalisation.npz');y=np.array([r['target'] for r in rr],dtype=np.float32)
    Y=(y-scale['target_mean'][M])/scale['target_std'][M]
    assert all(r['split']=='train' for r in rr[:n]) and all(r['split']=='val' for r in rr[n:])
    return X,M,Y,np.arange(n),np.arange(n,len(rr)),mean,std

def train_one(X,M,Y,tr,va,cfg,kind,seed):
    import torch
    torch.manual_seed(seed);model=make_model(kind)
    assert sum(p.numel() for p in model.parameters())==cfg['expected_parameters'][kind]
    xx=torch.tensor(X);mm=torch.tensor(M);yy=torch.tensor(Y);train=torch.tensor(tr);val=torch.tensor(va)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);huber=torch.nn.HuberLoss(reduction='none')
    history=[];best=float('inf');state=None;stale=0;chosen=0;start=time.monotonic()
    for epoch in range(cfg['max_epochs']):
        model.train();order=train[torch.randperm(len(train))]
        for off in range(0,len(order),cfg['batch_size']):
            i=order[off:off+cfg['batch_size']];loss=huber(model(xx[i],mm[i]),yy[i]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss=huber(model(xx[val],mm[val]),yy[val]);score=float(torch.stack([loss[mm[val]==m].mean() for m in range(4)]).mean())
        history.append(score)
        if score<best-cfg['min_delta']:
            best=score;chosen=epoch+1;stale=0;state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if (epoch+1)%20==0:print(json.dumps(dict(model=kind,seed=seed,epoch=epoch+1,validation_Huber=score,seconds=round(time.monotonic()-start,1))),flush=True)
        if stale>=cfg['patience']:break
    assert state is not None;model.load_state_dict(state);model.task_trained=True
    return model,dict(selected_epoch=chosen,validation_Huber=best,history=history,elapsed_seconds=time.monotonic()-start)

def fit():
    import numpy as np
    import torch
    from safetensors.torch import save_file
    cfg,data=checked()
    if (RUN/'fit_started.json').exists():raise ValueError('Fit started; no automatic retries')
    old=json.loads((OLD/'inputs.json').read_text());X,M,Y,tr,va,mean,std=training_arrays(cfg,data,old)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    freeze(RUN/'fit_started.json',dict(inputs_sha256=digest(RUN/'inputs.json'),train_rows=len(tr),validation_rows=len(va),fresh_holdouts_not_in_fit=True))
    np.savez_compressed(RUN/'composition_normalisation.npz',mean=mean,std=std)
    start=time.monotonic();histories={}
    for kind in ['composition_same_body','composition_capacity_control']:
        for seed in cfg['seeds']:
            model,history=train_one(X,M,Y,tr,va,cfg,kind,seed);name=f'{kind}_seed{seed}'
            save_file({k:v.contiguous() for k,v in model.state_dict().items()},RUN/f'{name}.safetensors')
            freeze(RUN/f'{name}_history.json',history);histories[name]=history
            print(json.dumps(dict(completed=name,selected_epoch=history['selected_epoch'],seconds=round(history['elapsed_seconds'],1))),flush=True)
    freeze(RUN/'fits_complete.json',dict(histories=histories,elapsed_seconds=time.monotonic()-start,
        checkpoints={p.name:digest(p) for p in RUN.glob('*.safetensors')},composition_scaler_sha256=digest(RUN/'composition_normalisation.npz'),
        all6fits_before_any_fresh_test_metric=True))

def encode():
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel
    cfg,data=checked()
    if (RUN/'encoding_manifest.json').exists() or (RUN/'encoding_started.json').exists():raise ValueError('Encoding already started')
    source=json.loads((OLD/'encoding_manifest.json').read_text());path=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8'
    assert digest(path/'model.safetensors')==source['encoder_sha256']
    freeze(RUN/'encoding_started.json',dict(inputs_sha256=digest(RUN/'inputs.json'),encoder_sha256=source['encoder_sha256']))
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True);encoder=AutoModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False)
    encoder.eval().requires_grad_(False);torch.set_num_threads(4);raw=[];start=time.monotonic()
    with torch.inference_mode():
        for off in range(0,len(data['records']),128):
            token=tokenizer([r['sequence'] for r in data['records'][off:off+128]],return_tensors='pt')
            hidden=encoder(**token).last_hidden_state[:,1:-1];assert hidden.shape[1:]==(12,480)
            raw.extend(hidden.mean(1).numpy())
    np.savez_compressed(RUN/'features.npz',raw_mean=np.array(raw,dtype=np.float32))
    freeze(RUN/'encoding_manifest.json',dict(encoder_sha256=source['encoder_sha256'],features_sha256=digest(RUN/'features.npz'),
        inputs_sha256=digest(RUN/'inputs.json'),rows=len(raw),elapsed_seconds=time.monotonic()-start))
    print('Fresh holdout sequence encoding complete',flush=True)

def bootstrap_differences(pred,target,material,groups,cfg):
    import numpy as np
    from scipy.stats import spearmanr
    unique=sorted(set(groups));group_index={g:i for i,g in enumerate(unique)};rowgroup=np.array([group_index[g] for g in groups])
    rng=np.random.default_rng(cfg['bootstrap']['seed']);values={k:[] for k in pred if k!='ESM'}
    for _ in range(cfg['bootstrap']['replicates']):
        counts=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique));indices=np.repeat(np.arange(len(target)),counts[rowgroup])
        by_material=[indices[material[indices]==m] for m in range(4)]
        if any(len(ii)<10 for ii in by_material):continue
        scores={name:float(np.mean([spearmanr(p[ii],target[ii]).statistic for ii in by_material])) for name,p in pred.items()}
        for name in values:values[name].append(scores['ESM']-scores[name])
    return {name:dict(lower=float(np.quantile(v,.025)),upper=float(np.quantile(v,.975)),valid_replicates=len(v)) for name,v in values.items()}

def evaluate():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    cfg,data=checked();fit=json.loads((RUN/'fits_complete.json').read_text())
    assert all(digest(RUN/n)==h for n,h in fit['checkpoints'].items())
    assert digest(RUN/'composition_normalisation.npz')==fit['composition_scaler_sha256']
    encoding=json.loads((RUN/'encoding_manifest.json').read_text())
    assert digest(RUN/'features.npz')==encoding['features_sha256']
    assert digest(RUN/'inputs.json')==encoding['inputs_sha256']
    if (RUN/'evaluation_started.json').exists():raise ValueError('Already evaluated; no test-driven retry')
    freeze(RUN/'evaluation_started.json',dict(fits_complete_sha256=digest(RUN/'fits_complete.json'),all6fits_frozen=True))
    raw=np.load(RUN/'features.npz')['raw_mean'];scale=np.load(OLD/'normalisation.npz');cs=np.load(RUN/'composition_normalisation.npz')
    X=((raw-scale['feature_mean'])/scale['feature_std'])[:,None,:]
    C=np.array([fractions(r['sequence'],cfg['composition_alphabet']) for r in data['records']],dtype=np.float32)
    C=((C-cs['mean'])/cs['std'])[:,None,:];M=np.array([cfg['materials'].index(r['material']) for r in data['records']],dtype=np.int64)
    target=np.array([r['target'] for r in data['records']]);Y=(target-scale['target_mean'][M])/scale['target_std'][M]
    torch.set_num_threads(1);pred={};start=time.monotonic()
    for kind in ['ESM','composition_same_body','composition_capacity_control']:
        predictions=[]
        for seed in cfg['seeds']:
            head=make_model(kind);path=OLD/f'n100000_seed{seed}.safetensors' if kind=='ESM' else RUN/f'{kind}_seed{seed}.safetensors'
            head.load_state_dict(load_file(path));head.task_trained=True;xx=X if kind=='ESM' else C
            predictions.append(np.concatenate([head.predict(torch.tensor(xx[o:o+512]),torch.tensor(M[o:o+512])).numpy() for o in range(0,len(xx),512)]))
        pred[kind]=np.stack(predictions)
    baseline=json.loads((OLD/'ridge_100000.json').read_text());ridge=[]
    for r in data['records']:
        b=baseline[r['material']];vec=np.array(fractions(r['sequence'],'ACDEFGHIKLMNPQRSTVWY'))
        ridge.append(vec@np.array(b['coefficient'])+b['intercept'])
    pred['ridge']=np.array(ridge)[None,:]
    np.savez_compressed(RUN/'test_predictions.npz',**pred,target=Y,material=M)
    results={}
    for cohort in cfg['cohorts']:
        ii=np.array([i for i,r in enumerate(data['records']) if r['cohort']==cohort]);groups=[data['records'][i]['group'] for i in ii]
        averages={name:p.mean(0)[ii] for name,p in pred.items()}
        reports={name:metrics(p,Y[ii],M[ii]) for name,p in averages.items()}
        cis=bootstrap_differences(averages,Y[ii],M[ii],groups,cfg)
        delta={name:reports['ESM']['equal_material_Spearman']-r['equal_material_Spearman'] for name,r in reports.items() if name!='ESM'}
        results[cohort]=dict(metrics=reports,ESM_minus_baseline_Spearman=delta,paired_component_bootstrap_95CI=cis,records=len(ii),components=len(set(groups)))
        print(json.dumps(dict(cohort=cohort,Spearman={n:r['equal_material_Spearman'] for n,r in reports.items()},differences=delta,intervals=cis)),flush=True)
    strong=all(results[c]['paired_component_bootstrap_95CI'][name]['lower']>0 for c in cfg['cohorts'] for name in ['composition_same_body','composition_capacity_control'])
    freeze(RUN/'results.json',dict(protocol_id=cfg['protocol_id'],cohorts=results,strong_representation_benefit_support=strong,
        interpretation='conditional_simulation_holdout_replication_not_new_training_split_or_physical_adsorption',
        no_model_selection_or_C0_scoring=True,parameters=cfg['expected_parameters'],elapsed_evaluation_seconds=time.monotonic()-start,
        inputs_sha256=digest(RUN/'inputs.json'),predictions_sha256=digest(RUN/'test_predictions.npz'),fits_sha256=digest(RUN/'fits_complete.json')))

if __name__=='__main__':
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    {'prepare':prepare,'fit':fit,'encode':encode,'evaluate':evaluate}[sys.argv[1]]()
