"""Fixed local learning curve. Independent data, immutable old runs, CPU only."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import heapq
import itertools
import json
import math
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from pepbd_delta_prepare import digest,freeze

CONFIG=ROOT/'config/pepbd_learning_curve_v1.json'
DOC=ROOT/'docs/product/PEPBD_LOCAL_SCALE_PROTOCOL.md'
RUN=ROOT/'outputs/pepbd_local_scale/run01'
OLD=ROOT/'outputs/pepbd_delta_pilot/run01'
ALPHABET='ACDEFGHIKLMNPQRSTVWY'

def key(value,seed):
    return hashlib.sha256(f'{seed}|{value}'.encode()).hexdigest()

def exposed_sequences(value):
    if isinstance(value,dict):
        seq=value.get('sequence')
        if isinstance(seq,str) and len(seq)==12 and set(seq)<=set(ALPHABET): yield seq
        for v in value.values(): yield from exposed_sequences(v)
    elif isinstance(value,list):
        for v in value: yield from exposed_sequences(v)

def group_sequences(sequences):
    """Vectorized deletion signatures; equal10-residue signatures certify Hamming<=2."""
    import numpy as np
    names=sorted(set(sequences));n=len(names)
    codes=np.zeros(n,dtype=np.uint64)
    for position in range(12):
        codes|=np.asarray([ALPHABET.index(s[position]) for s in names],dtype=np.uint64)<<np.uint64(position*5)
    parent=np.arange(n,dtype=np.int64)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    links=0
    for a,b in itertools.combinations(range(12),2):
        mask=np.uint64(((1<<60)-1)^((31<<(5*a))|(31<<(5*b))))
        signature=codes&mask
        order=np.argsort(signature,kind='stable')
        duplicate=np.flatnonzero(signature[order[1:]]==signature[order[:-1]])
        for j in duplicate:
            x,y=find(int(order[j])),find(int(order[j+1]))
            if x!=y: parent[max(x,y)]=min(x,y);links+=1
    groups={s:names[find(i)] for i,s in enumerate(names)}
    return groups,dict(sequences=n,components=len(set(groups.values())),union_links=links)

def prepare():
    import numpy as np
    import torch
    from psbinder.datasets import stream_pepbd_rows
    if RUN.exists(): raise ValueError('Run exists; do not rebuild a frozen learning curve')
    cfg=json.loads(CONFIG.read_text());RUN.mkdir(parents=True)
    transfer=json.loads((OLD/'transfer_manifest.json').read_text())
    protected={}
    for folder in ['pepbd_delta_pilot','pepbd_material_capacity','pepbd_literature_challenge','pepbd_c0_inference']:
        for path in (ROOT/'outputs'/folder/'run01').rglob('*'):
            if path.is_file():protected[str(path.relative_to(ROOT))]=digest(path)
    protected['outputs/stage1f/b3/submissions/drive_status.json']=digest(ROOT/'outputs/stage1f/b3/submissions/drive_status.json')
    enc=json.loads((OLD/'encoding_manifest.json').read_text())
    encoder=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/cfg['revision']
    assert digest(encoder/'model.safetensors')==enc['weights_sha256']
    freeze(RUN/'preparation_started.json',dict(config_sha256=digest(CONFIG),protocol_sha256=digest(DOC),
        runner_sha256=digest(Path(__file__)),model_sha256=digest(ROOT/'src/psbinder/product/pepbd_delta_model.py'),
        scaler_sha256=digest(ROOT/cfg['fixed_scaler']),encoder_sha256=enc['weights_sha256'],
        python=sys.executable,torch=torch.__version__,CUDA=torch.cuda.is_available(),device='cpu',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),protected_artifacts=protected))
    for p,name in [(CONFIG,'config_snapshot.json'),(DOC,'protocol_snapshot.md'),(Path(__file__),'runner_snapshot.py'),
                   (ROOT/'src/psbinder/product/pepbd_delta_model.py','model_snapshot.py')]:
        (RUN/name).write_bytes(p.read_bytes())
    sources={};rows=[];audit={};start=time.monotonic()
    for material in cfg['materials']:
        path=ROOT/'data/raw/pepbd'/f'Data__{material}.xlsx'
        expected=next(v for p,v in transfer['files'].items() if Path(p).name==path.name)
        assert digest(path)==expected['sha256']
        observed=defaultdict(list);valid=0
        for seq,score in stream_pepbd_rows(path):
            if len(seq)==12 and set(seq)<=set(ALPHABET) and math.isfinite(score):
                observed[seq].append(score);valid+=1
        selected=heapq.nsmallest(cfg['pool_unique_records_per_material'],observed,
            key=lambda s:key(material+'|'+s,cfg['sampling_seed']))
        for seq in selected:
            values=observed[seq]
            rows.append(dict(id=material+':'+seq,sequence=seq,material=material,
                target=statistics.median(values),minimum=min(values),maximum=max(values),n_source_rows=len(values)))
        audit[material]=dict(valid_rows=valid,unique_sequences=len(observed),selected=len(selected))
        sources[str(path.relative_to(ROOT))]=dict(sha256=digest(path),bytes=path.stat().st_size)
        assert sources[str(path.relative_to(ROOT))]['sha256']==expected['sha256']
        print(json.dumps(dict(material=material,audit=audit[material],elapsed_s=round(time.monotonic()-start,1))),flush=True)
        del observed
    expose_paths=[OLD/'inputs.json',ROOT/'outputs/sequence_ps_v1/run01/inputs.json',
        ROOT/'outputs/pepbd_literature_challenge/run01/panel.json',ROOT/'outputs/ps_experimental_validation/run01/manifest.json']
    exposed=set()
    for path in expose_paths: exposed.update(exposed_sequences(json.loads(path.read_text())))
    groups,group_audit=group_sequences([r['sequence'] for r in rows]+list(exposed))
    excluded_groups={groups[s] for s in exposed}
    accepted=[];excluded=0
    for row in rows:
        group=groups[row['sequence']]
        if group in excluded_groups: excluded+=1;continue
        value=int(key(group,cfg['sampling_seed']),16)/(2**256)
        row.update(group=group,split='train' if value<.7 else ('val' if value<.85 else 'test'))
        accepted.append(row)
    available={}
    for material in cfg['materials']:
        available[material]={split:sorted([r for r in accepted if r['material']==material and r['split']==split],
             key=lambda r:key(r['id'],cfg['sampling_seed']+1)) for split in ('train','val','test')}
    assert all(len(v['val'])>=cfg['validation_per_material'] and len(v['test'])>=cfg['test_per_material'] for v in available.values()),'Insufficient independent holdout; do not relax grouping'
    rungs=[n for n in cfg['training_sizes'] if all(len(v['train'])>=n//4 for v in available.values())]
    assert rungs,'No supported training rung'
    selected=[]
    for material in cfg['materials']:
        v=available[material]
        selected+=v['train'][:max(rungs)//4]+v['val'][:cfg['validation_per_material']]+v['test'][:cfg['test_per_material']]
    selected.sort(key=lambda r:(r['material'],r['split'],key(r['id'],cfg['sampling_seed']+1)))
    index={r['id']:i for i,r in enumerate(selected)}
    train_indices={str(n):sorted(index[r['id']] for m in cfg['materials'] for r in available[m]['train'][:n//4]) for n in rungs}
    split_indices={s:[i for i,r in enumerate(selected) if r['split']==s] for s in ('train','val','test')}
    freeze(RUN/'inputs.json',dict(protocol=cfg,records=selected,train_indices=train_indices,split_indices=split_indices,
        runnable_rungs=rungs,skipped_rungs=[n for n in cfg['training_sizes'] if n not in rungs],sources=sources,
        exposed12mers=sorted(exposed),exposed_source_sha256={str(p.relative_to(ROOT)):digest(p) for p in expose_paths},
        pool_audit=audit,group_audit=group_audit,exposed_component_records_excluded=excluded,
        pool_split_counts={m:{s:len(v[s]) for s in v} for m,v in available.items()},
        no_target_dependent_sampling=True,trajectory_isolation='unknown',particle_validation=False))
    np.savez_compressed(RUN/'sampled_pool.npz',sequence=np.array([r['sequence'] for r in rows]),
        material=np.array([r['material'] for r in rows]),target=np.array([r['target'] for r in rows]),
        group=np.array([groups[r['sequence']] for r in rows]))
    freeze(RUN/'prepared.json',dict(status='FROZEN_BEFORE_ENCODING_AND_FITTING',inputs_sha256=digest(RUN/'inputs.json'),
        pool_sha256=digest(RUN/'sampled_pool.npz'),elapsed_seconds=time.monotonic()-start,
        counts={s:len(ii) for s,ii in split_indices.items()},runnable_rungs=rungs,group_audit=group_audit))
    print(json.dumps(dict(prepared=True,rungs=rungs,records=len(selected),groups=group_audit,excluded=excluded)),flush=True)

def checked():
    cfg=json.loads(CONFIG.read_text());pre=json.loads((RUN/'preparation_started.json').read_text())
    assert digest(CONFIG)==pre['config_sha256'] and digest(DOC)==pre['protocol_sha256']
    assert digest(Path(__file__))==pre['runner_sha256']
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==pre['model_sha256']
    assert digest(ROOT/cfg['fixed_scaler'])==pre['scaler_sha256']
    data=json.loads((RUN/'inputs.json').read_text())
    assert digest(RUN/'inputs.json')==json.loads((RUN/'prepared.json').read_text())['inputs_sha256']
    for p,v in data['sources'].items():assert digest(ROOT/p)==v['sha256']
    return cfg,data

def encode():
    import numpy as np
    import torch
    from transformers import AutoModel,AutoTokenizer
    cfg,data=checked();pre=json.loads((RUN/'preparation_started.json').read_text())
    if (RUN/'encoding_manifest.json').exists(): raise ValueError('Encoding already complete')
    unique=sorted({r['sequence'] for r in data['records']})
    encoder_path=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/cfg['revision']
    assert digest(encoder_path/'model.safetensors')==pre['encoder_sha256']
    torch.set_num_threads(cfg['encoding_threads']);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(encoder_path,local_files_only=True)
    model,info=AutoModel.from_pretrained(encoder_path,local_files_only=True,add_pooling_layer=False,output_loading_info=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys')
    model.eval().requires_grad_(False)
    freeze(RUN/'encoding_started.json',dict(inputs_sha256=digest(RUN/'inputs.json'),encoder_sha256=pre['encoder_sha256'],
        rows=len(unique),shape=[len(unique),480],batch=cfg['encoding_batch'],cached='raw_residue_mean_FP32',device='cpu'))
    values=np.lib.format.open_memmap(RUN/'mean_ESM.npy',mode='w+',dtype=np.float32,shape=(len(unique),480))
    start=time.monotonic();last=start
    with torch.inference_mode():
        for offset in range(0,len(unique),cfg['encoding_batch']):
            seqs=unique[offset:offset+cfg['encoding_batch']]
            token=tokenizer(seqs,padding=True,return_special_tokens_mask=True,return_tensors='pt')
            special=token.pop('special_tokens_mask').bool();hidden=model(**token).last_hidden_state
            mask=(~special & token['attention_mask'].bool()).unsqueeze(-1)
            pooled=(hidden*mask).sum(1)/mask.sum(1)
            values[offset:offset+len(seqs)]=pooled.numpy()
            now=time.monotonic()
            if now-last>=30 or offset==0 or offset+len(seqs)==len(unique):
                values.flush();done=offset+len(seqs);rate=done/max(now-start,.001)
                print(json.dumps(dict(encoded=done,total=len(unique),elapsed_s=round(now-start,1),sequences_per_s=round(rate,1),remaining_estimate_s=round((len(unique)-done)/rate,1))),flush=True);last=now
    values.flush();assert np.isfinite(values).all()
    freeze(RUN/'encoding_manifest.json',dict(sequences=unique,features_sha256=digest(RUN/'mean_ESM.npy'),
        inputs_sha256=digest(RUN/'inputs.json'),encoder_sha256=pre['encoder_sha256'],
        elapsed_seconds=time.monotonic()-start,rows=len(unique),raw_mean_not_standardised=True))
    print('Encoding complete',flush=True)

def training_arrays(cfg,data):
    import numpy as np
    enc=json.loads((RUN/'encoding_manifest.json').read_text())
    assert digest(RUN/'mean_ESM.npy')==enc['features_sha256']
    cached=np.load(RUN/'mean_ESM.npy',mmap_mode='r');lookup={s:i for i,s in enumerate(enc['sequences'])}
    scale=np.load(ROOT/cfg['fixed_scaler'])
    X=np.asarray([cached[lookup[r['sequence']]] for r in data['records']],dtype=np.float32)
    X=((X-scale['feature_mean'])/scale['feature_std'])[:,None,:]
    M=np.array([cfg['materials'].index(r['material']) for r in data['records']],dtype=np.int64)
    Y=np.full(len(M),np.nan,dtype=np.float32)
    for i,r in enumerate(data['records']):
        if r['split']!='test':Y[i]=(r['target']-scale['target_mean'][M[i]])/scale['target_std'][M[i]]
    assert np.isnan(Y[data['split_indices']['test']]).all()
    return X,M,Y

def train_one(X,M,Y,train,val,cfg,seed):
    import numpy as np
    import torch
    from psbinder.product.pepbd_delta_model import InteractionHead
    torch.manual_seed(seed);model=InteractionHead(material_dim=cfg['material_dim'])
    xx=torch.tensor(X);mm=torch.tensor(M);yy=torch.tensor(Y)
    tr=torch.tensor(train);va=torch.tensor(val)
    assert torch.isfinite(yy[tr]).all() and torch.isfinite(yy[va]).all()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    huber=torch.nn.HuberLoss(delta=1.,reduction='none')
    history=[];best=float('inf');stale=0;selected_epoch=0;state=None;start=time.monotonic()
    for epoch in range(cfg['max_epochs']):
        model.train();order=tr[torch.randperm(len(tr))]
        for offset in range(0,len(order),cfg['batch_size']):
            ii=order[offset:offset+cfg['batch_size']]
            loss=huber(model(xx[ii],mm[ii]),yy[ii]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        model.eval()
        with torch.inference_mode():
            score=model(xx[va],mm[va]);loss=huber(score,yy[va])
            value=float(torch.stack([loss[mm[va]==m].mean() for m in range(4)]).mean())
        history.append(value)
        if value<best-cfg['min_delta']:
            best=value;stale=0;selected_epoch=epoch+1;state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if (epoch+1)%20==0:print(json.dumps(dict(training_size=len(train),seed=seed,epoch=epoch+1,validation_Huber=value,elapsed_s=round(time.monotonic()-start,1))),flush=True)
        if stale>=cfg['patience']:break
    assert state is not None
    model.load_state_dict(state);model.task_trained=True
    return model,dict(selected_epoch=selected_epoch,validation_Huber=best,history=history,elapsed_seconds=time.monotonic()-start)

def fractions(seq):return [seq.count(a)/len(seq) for a in ALPHABET]

def ridge(data,indices,cfg):
    import numpy as np
    scale=np.load(ROOT/cfg['fixed_scaler']);out={}
    for m,material in enumerate(cfg['materials']):
        rr=[data['records'][i] for i in indices if data['records'][i]['material']==material]
        xx=np.asarray([fractions(r['sequence']) for r in rr],dtype=np.float64)
        yy=(np.asarray([r['target'] for r in rr])-scale['target_mean'][m])/scale['target_std'][m]
        xm=xx.mean(0);ym=yy.mean()
        coef=np.linalg.solve((xx-xm).T@(xx-xm)+np.eye(20),(xx-xm).T@(yy-ym))
        coef[[ALPHABET.index('C'),ALPHABET.index('P')]]=0
        out[material]=dict(coefficient=coef.tolist(),intercept=float(ym-xm@coef),training_target_mean=float(ym),n=len(rr))
    return out

def fit():
    import torch
    from safetensors.torch import save_file
    cfg,data=checked()
    if (RUN/'fit_started.json').exists():raise ValueError('Fit already started; inspect state, do not silently retry')
    X,M,Y=training_arrays(cfg,data)
    torch.set_num_threads(cfg['training_threads']);torch.use_deterministic_algorithms(True)
    freeze(RUN/'fit_started.json',dict(inputs_sha256=digest(RUN/'inputs.json'),encoding_sha256=digest(RUN/'encoding_manifest.json'),
        rungs=data['runnable_rungs'],test_targets_masked_NaN=True,selection='validation_only',device='cpu'))
    histories={};start=time.monotonic()
    for size in data['runnable_rungs']:
        tr=data['train_indices'][str(size)];val=data['split_indices']['val']
        freeze(RUN/f'ridge_{size}.json',ridge(data,tr,cfg))
        for seed in cfg['seeds']:
            model,history=train_one(X,M,Y,tr,val,cfg,seed)
            name=f'n{size}_seed{seed}'
            save_file({k:v.contiguous() for k,v in model.state_dict().items()},RUN/f'{name}.safetensors')
            histories[name]=history
            freeze(RUN/f'{name}_history.json',history)
            print(json.dumps(dict(completed=name,selected_epoch=history['selected_epoch'],elapsed_s=round(history['elapsed_seconds'],1))),flush=True)
    freeze(RUN/'fits_complete.json',dict(histories=histories,elapsed_seconds=time.monotonic()-start,
        checkpoints={p.name:digest(p) for p in RUN.glob('*.safetensors')},all_fits_before_test_metrics=True,
        baselines={f'ridge_{n}.json':digest(RUN/f'ridge_{n}.json') for n in data['runnable_rungs']}))

def hits_at_k(pred,target,k):
    import numpy as np
    strong=target<=np.quantile(target,.25)
    order=np.argsort(pred,kind='stable');cutoff=pred[order[k-1]]
    before=pred<cutoff-1e-6;tied=np.abs(pred-cutoff)<=1e-6
    remaining=k-int(before.sum())
    hits=float(strong[before].sum()+remaining*strong[tied].mean())
    return dict(hits=hits,precision=hits/k,random_expected_hits=float(k*strong.mean()),
        strong_count=int(strong.sum()),n=len(pred),cutoff=float(np.quantile(target,.25)))

def metrics(pred,target,material):
    import numpy as np
    from scipy.stats import spearmanr
    per={}
    for m,name in enumerate(['PE','PP','PS','PET']):
        ii=material==m;p=pred[ii];y=target[ii];err=np.abs(p-y)
        corr=float(spearmanr(p,y).statistic) if np.ptp(p)>1e-10 else None
        per[name]=dict(Spearman=corr if corr is not None and math.isfinite(corr) else None,
            MAE=float(err.mean()),Huber=float(np.where(err<=1,.5*err**2,err-.5).mean()),
            top10=hits_at_k(p,y,10),top50=hits_at_k(p,y,50))
    return dict(per_material=per,equal_material_Spearman=float(np.mean([r['Spearman'] for r in per.values()])) if all(r['Spearman'] is not None for r in per.values()) else None,
        equal_material_MAE=float(np.mean([r['MAE'] for r in per.values()])),equal_material_Huber=float(np.mean([r['Huber'] for r in per.values()])),
        equal_material_top10_hits=float(np.mean([r['top10']['hits'] for r in per.values()])),
        equal_material_top50_hits=float(np.mean([r['top50']['hits'] for r in per.values()])))

def evaluate():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    cfg,data=checked();done=json.loads((RUN/'fits_complete.json').read_text())
    assert all(digest(RUN/n)==h for n,h in done['checkpoints'].items())
    assert all(digest(RUN/n)==h for n,h in done['baselines'].items())
    if (RUN/'evaluation_started.json').exists():raise ValueError('Already evaluated; no test-driven retries')
    freeze(RUN/'evaluation_started.json',dict(fits_complete_sha256=digest(RUN/'fits_complete.json'),all_rungs_frozen=True))
    X,M,_=training_arrays(cfg,data);ii=data['split_indices']['test'];scale=np.load(ROOT/cfg['fixed_scaler'])
    raw=np.array([data['records'][i]['target'] for i in ii]);material=M[ii]
    Y=(raw-scale['target_mean'][material])/scale['target_std'][material]
    torch.set_num_threads(1);xx=torch.tensor(X[ii]);mm=torch.tensor(material)
    reports={};saved={}
    for size in data['runnable_rungs']:
        seeds=[]
        for seed in cfg['seeds']:
            model=InteractionHead(material_dim=16);model.load_state_dict(load_file(RUN/f'n{size}_seed{seed}.safetensors'));model.task_trained=True
            scores=np.concatenate([model.predict(xx[o:o+512],mm[o:o+512]).numpy() for o in range(0,len(ii),512)])
            seeds.append(scores)
        seed_matrix=np.stack(seeds);saved[f'n{size}']=seed_matrix
        baseline=json.loads((RUN/f'ridge_{size}.json').read_text());comp=[];constant=[]
        for i in ii:
            row=data['records'][i];b=baseline[row['material']]
            comp.append(np.array(fractions(row['sequence']))@np.array(b['coefficient'])+b['intercept']);constant.append(b['training_target_mean'])
        saved[f'ridge_{size}']=np.array(comp);saved[f'constant_{size}']=np.array(constant)
        reports[str(size)]=dict(ESM=metrics(seed_matrix.mean(0),Y,material),
            composition_ridge=metrics(np.array(comp),Y,material),material_only=metrics(np.array(constant),Y,material),
            per_seed=[metrics(p,Y,material) for p in seed_matrix])
    np.savez_compressed(RUN/'test_predictions.npz',**saved,target=Y,material=material)
    freeze(RUN/'results.json',dict(protocol_id=cfg['protocol_id'],rungs=reports,skipped_rungs=data['skipped_rungs'],
        test_rows=len(ii),val_rows=len(data['split_indices']['val']),inputs_sha256=digest(RUN/'inputs.json'),
        predictions_sha256=digest(RUN/'test_predictions.npz'),fits_complete_sha256=digest(RUN/'fits_complete.json'),
        calibrated_probability=False,independent_real_adsorption_validation=False,no_C0_or_literature_rescoring=True,
        no_test_selected_winner=True))
    print(json.dumps({n:{model:{k:v for k,v in r.items() if k!='per_material'} for model,r in report.items() if model!='per_seed'} for n,report in reports.items()},indent=2),flush=True)

if __name__=='__main__':
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','encode','fit','evaluate'])
    {'prepare':prepare,'encode':encode,'fit':fit,'evaluate':evaluate}[parser.parse_args().stage]()
