"""Independent source, leakage, numerical replay and preservation audit; no fits."""
from pathlib import Path
from collections import defaultdict
import copy,hashlib,heapq,itertools,json,math,statistics,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from pepbd_delta_prepare import digest,freeze
import pepbd_composition_control as c

def main():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from scipy.stats import rankdata
    from psbinder.datasets import stream_pepbd_rows
    from transformers import AutoTokenizer,AutoModel
    cfg,data=c.checked();run=c.RUN;old=json.loads((c.OLD/'inputs.json').read_text());rows=data['records']
    pool=np.load(run/'sampled_pool.npz');alphabet=set('ACDEFGHIKLMNPQRSTVWY')
    for material in cfg['materials']:
        mask=pool['material']==material;chosen=set(pool['sequence'][mask].tolist());observed=set();values=defaultdict(list)
        for seq,value in stream_pepbd_rows(ROOT/'data/raw/pepbd'/f'Data__{material}.xlsx'):
            if len(seq)==12 and set(seq)<=alphabet and math.isfinite(value):
                observed.add(seq)
                if seq in chosen:values[seq].append(value)
        key=lambda s:hashlib.sha256(f"{cfg['sampling_seed']}|{material}|{s}".encode()).hexdigest()
        assert chosen==set(heapq.nsmallest(cfg['fresh_pool_per_material'],observed,key=key))
        assert all(abs(statistics.median(values[s])-y)<1e-10 for s,y in zip(pool['sequence'][mask],pool['target'][mask]))
        print('Verified full-source sampler and medians: '+material,flush=True)
    # Independent three-block pigeonhole test across every reference and retained
    # cohort: <=2 substitutions must leave at least one of three 4mers identical.
    role={s:'reference' for s in data['references']}
    for r in rows:
        assert r['sequence'] not in role or role[r['sequence']]==r['cohort']
        role[r['sequence']]=r['cohort']
    pairs=0
    for offset in (0,4,8):
        buckets=defaultdict(lambda:defaultdict(list))
        for s,label in role.items():buckets[s[offset:offset+4]][label].append(s)
        for bucket in buckets.values():
            for a,b in itertools.combinations(bucket,2):
                for sa in bucket[a]:
                    for sb in bucket[b]:
                        pairs+=1;distance=0
                        for x,y in zip(sa,sb):
                            distance+=x!=y
                            if distance>2:break
                        assert distance>2,(a,b,sa,sb)
    group,group_audit=c.group_sequences(data['references']+pool['sequence'].tolist())
    forbidden={group[s] for s in data['references']};available=defaultdict(list);selected=set()
    for m,s,y,g in zip(pool['material'],pool['sequence'],pool['target'],pool['group']):
        assert group[s]==g
        if g in forbidden:continue
        cohort='A' if int(c.key(g,cfg['sampling_seed']+1),16)<2**255 else 'B'
        available[m,cohort].append((m+':'+s,s,float(y),g))
    lookup={r['id']:r for r in rows}
    for m in cfg['materials']:
        for cohort in cfg['cohorts']:
            ordered=sorted(available[m,cohort],key=lambda r:c.key(r[0],cfg['sampling_seed']+2))[:1000]
            assert len(ordered)==1000
            for id,s,y,g in ordered:
                r=lookup[id];assert r['cohort']==cohort and r['group']==g and r['target']==y
                selected.add(id)
    assert selected==set(lookup) and len(rows)==8000
    assert data['train_indices']==old['train_indices']['100000'] and data['validation_indices']==old['split_indices']['val']
    X,M,Y,tr,va,mean,std=c.training_arrays(cfg,data,old)
    poisoned=copy.deepcopy(old)
    for i in old['split_indices']['test']:poisoned['records'][i]['target']=float('nan');poisoned['records'][i]['sequence']='CCCCCCCCCCCC'
    newpoison=copy.deepcopy(data)
    for r in newpoison['records']:r['target']=float('nan');r['sequence']='PPPPPPPPPPPP'
    check=c.training_arrays(cfg,newpoison,poisoned)
    assert all(np.array_equal(a,b) for a,b in zip((X,M,Y,tr,va,mean,std),check))
    scaler=np.load(run/'composition_normalisation.npz');assert np.array_equal(mean,scaler['mean']) and np.array_equal(std,scaler['std'])
    enc=json.loads((run/'encoding_manifest.json').read_text());raw=np.load(run/'features.npz')['raw_mean']
    assert digest(run/'features.npz')==enc['features_sha256'] and raw.shape==(8000,480)
    path=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8'
    assert digest(path/'model.safetensors')==enc['encoder_sha256']
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    encoder=AutoModel.from_pretrained(path,local_files_only=True,add_pooling_layer=False).eval().requires_grad_(False)
    torch.set_num_threads(4);encoder_error=0.
    for i in (0,1999,4000,7999):
        with torch.inference_mode():value=encoder(**tokenizer(rows[i]['sequence'],return_tensors='pt')).last_hidden_state[0,1:-1].mean(0).numpy()
        encoder_error=max(encoder_error,float(np.max(np.abs(value-raw[i]))))
    assert encoder_error<1e-4;del encoder
    torch.set_num_threads(1)
    saved=np.load(run/'test_predictions.npz');result=json.loads((run/'results.json').read_text());fit=json.loads((run/'fits_complete.json').read_text())
    assert digest(run/'test_predictions.npz')==result['predictions_sha256'] and digest(run/'fits_complete.json')==result['fits_sha256']
    assert all(digest(run/n)==h for n,h in fit['checkpoints'].items()) and len(fit['checkpoints'])==6
    scale=np.load(c.OLD/'normalisation.npz');testM=np.array([cfg['materials'].index(r['material']) for r in rows])
    target=(np.array([r['target'] for r in rows])-scale['target_mean'][testM])/scale['target_std'][testM]
    assert np.array_equal(target,saved['target']) and np.array_equal(testM,saved['material'])
    esmX=((raw-scale['feature_mean'])/scale['feature_std'])[:,None,:]
    C=np.array([c.fractions(r['sequence'],cfg['composition_alphabet']) for r in rows],dtype=np.float32)
    C=((C-mean)/std)[:,None,:];replay_error=0.;val_error=0.
    for kind in ['ESM','composition_same_body','composition_capacity_control']:
        for j,seed in enumerate(cfg['seeds']):
            head=c.make_model(kind);p=c.OLD/f'n100000_seed{seed}.safetensors' if kind=='ESM' else run/f'{kind}_seed{seed}.safetensors'
            head.load_state_dict(load_file(p));head.task_trained=True
            assert sum(p.numel() for p in head.parameters())==cfg['expected_parameters'][kind]
            xx=esmX if kind=='ESM' else C
            p=np.concatenate([head.predict(torch.tensor(xx[o:o+512]),torch.tensor(testM[o:o+512])).numpy() for o in range(0,len(xx),512)])
            replay_error=max(replay_error,float(np.max(np.abs(p-saved[kind][j]))))
            if kind!='ESM':
                pv=head.predict(torch.tensor(X[va]),torch.tensor(M[va])).numpy();err=np.abs(pv-Y[va])
                huber=np.where(err<=1,.5*err**2,err-.5);score=float(np.mean([huber[M[va]==m].mean() for m in range(4)]))
                h=json.loads((run/f'{kind}_seed{seed}_history.json').read_text());best=float('inf');chosen=0
                for epoch,v in enumerate(h['history'],1):
                    if v<best-cfg['min_delta']:best=v;chosen=epoch
                assert chosen==h['selected_epoch'] and best==h['validation_Huber']
                val_error=max(val_error,abs(score-best))
    assert replay_error<1e-6 and val_error<1e-6
    ridge=json.loads((c.OLD/'ridge_100000.json').read_text());ridge_error=0.
    for i,r in enumerate(rows):
        b=ridge[r['material']];freq=np.array([r['sequence'].count(a)/12 for a in 'ACDEFGHIKLMNPQRSTVWY'])
        ridge_error=max(ridge_error,abs(float(freq@np.array(b['coefficient'])+b['intercept'])-saved['ridge'][0,i]))
    assert ridge_error<1e-10
    metric_error=0.;ci_error=0.
    for cohort in cfg['cohorts']:
        ii=np.array([i for i,r in enumerate(rows) if r['cohort']==cohort]);pp={name:saved[name].mean(0)[ii] for name in ['ESM','composition_same_body','composition_capacity_control','ridge']}
        for name,pred in pp.items():
            correlations=[]
            for m,material in enumerate(cfg['materials']):
                mask=testM[ii]==m;p=pred[mask];y=target[ii][mask];r=result['cohorts'][cohort]['metrics'][name]['per_material'][material]
                corr=float(np.corrcoef(rankdata(p),rankdata(y))[0,1]);correlations.append(corr)
                error=np.abs(p-y)
                for actual,expected in [(corr,r['Spearman']),(float(error.mean()),r['MAE']),(float(np.where(error<=1,.5*error**2,error-.5).mean()),r['Huber'])]:
                    metric_error=max(metric_error,abs(actual-expected))
                strong=y<=np.quantile(y,.25)
                for k in (10,50):
                    cut=np.sort(p)[k-1];before=p<cut-1e-6;tied=np.abs(p-cut)<=1e-6
                    hits=float(strong[before].sum()+(k-before.sum())*strong[tied].sum()/tied.sum())
                    assert abs(hits-r[f'top{k}']['hits'])<1e-8
                    assert abs(k*strong.mean()-r[f'top{k}']['random_expected_hits'])<1e-10
            assert abs(float(np.mean(correlations))-result['cohorts'][cohort]['metrics'][name]['equal_material_Spearman'])<1e-10
        replay=c.bootstrap_differences(pp,target[ii],testM[ii],[rows[i]['group'] for i in ii],cfg)
        assert replay==result['cohorts'][cohort]['paired_component_bootstrap_95CI']
        print('Verified checkpoint metrics and component bootstrap: '+cohort,flush=True)
    assert metric_error<1e-10
    pre=json.loads((run/'preparation_started.json').read_text());hist=json.loads((ROOT/'docs/product/research_snapshot.json').read_text())
    changed=[p for p,h in pre['protected_artifacts'].items() if digest(ROOT/p)!=h]
    changed_history=[p for p,h in hist['files'].items() if digest(ROOT/p)!=h]
    assert not changed and not changed_history
    from pepbd_composition_control_checks import main as architecture_checks
    architecture_checks()
    freeze(run/'verification.json',dict(status='PASS',full_source_sampler_and_medians=True,balanced_fresh_cohorts=True,
        independent_three_block_direct_Hamming_check=True,pairs_checked=pairs,component_hash_selection_replayed=True,
        exact_old_train_val_membership=True,test_label_and_feature_poisoning_has_no_effect=True,train_only_scaler=True,
        encoder_singleton_max_error=encoder_error,checkpoint_prediction_max_error=replay_error,validation_Huber_max_error=val_error,
        validation_only_epoch_selection=True,ridge_max_error=ridge_error,metric_max_error=metric_error,bootstrap_exact_replay=True,
        protected_existing_artifacts=len(pre['protected_artifacts']),historical_files=len(hist['files']),changed=changed,changed_history=changed_history,
        verifier_sha256=digest(Path(__file__)),results_sha256=digest(run/'results.json')))
    print('PASS independent verification; no earlier artifacts changed',flush=True)

if __name__=='__main__':main()
