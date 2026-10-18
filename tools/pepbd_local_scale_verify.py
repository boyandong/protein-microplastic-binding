"""Independent leakage, encoder, fit, baseline and metric audit; never refits heads."""
from pathlib import Path
from collections import defaultdict
import itertools
import heapq
import json
import math
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from pepbd_delta_prepare import digest,freeze

RUN=ROOT/'outputs/pepbd_local_scale/run01'

def main():
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer,AutoModel
    from scipy.stats import rankdata
    from psbinder.product.pepbd_delta_model import InteractionHead
    from pepbd_local_scale import checked,training_arrays,fractions,key,ALPHABET
    cfg,data=checked();rows=data['records'];seed=cfg['sampling_seed']
    # Re-stream the original workbooks and independently recover both the
    # target-independent lowest-hash sample and selected duplicate medians.
    from psbinder.datasets import stream_pepbd_rows
    pool=np.load(RUN/'sampled_pool.npz')
    for material in cfg['materials']:
        mask=pool['material']==material
        chosen=set(pool['sequence'][mask].tolist())
        observed=set();values=defaultdict(list)
        for seq,value in stream_pepbd_rows(ROOT/'data/raw/pepbd'/f'Data__{material}.xlsx'):
            if len(seq)==12 and set(seq)<=set(ALPHABET) and math.isfinite(value):
                observed.add(seq)
                if seq in chosen:values[seq].append(value)
        expected=set(heapq.nsmallest(cfg['pool_unique_records_per_material'],observed,key=lambda s:key(material+'|'+s,seed)))
        assert chosen==expected
        for seq,target in zip(pool['sequence'][mask],pool['target'][mask]):
            assert abs(statistics.median(values[seq])-target)<1e-10
        print('Source sampler and duplicate medians verified: '+material,flush=True)
        del observed,values
    assert all(len(r['sequence'])==12 and not(set(r['sequence'])&set('CP')) for r in rows)
    sets={s:{r['sequence'] for r in rows if r['split']==s} for s in ('train','val','test')}
    assert all(not(sets[a]&sets[b]) for a,b in itertools.combinations(sets,2))
    # Independent pigeonhole check: <=2 differences across three4mers implies
    # at least one identical4mer block. Exact distance is checked within buckets.
    seqs=sorted(set.union(*sets.values())|set(data['exposed12mers']))
    roles={s:('exposed' if s in data['exposed12mers'] else next(k for k,v in sets.items() if s in v)) for s in seqs}
    tested=0
    for offset in (0,4,8):
        buckets=defaultdict(list)
        for s in seqs:buckets[s[offset:offset+4]].append(s)
        for bucket in buckets.values():
            role_buckets=defaultdict(list)
            for s in bucket:role_buckets[roles[s]].append(s)
            for role_a,role_b in itertools.combinations(role_buckets,2):
                for a in role_buckets[role_a]:
                    for b in role_buckets[role_b]:
                        tested+=1
                        distance=0
                        for x,y in zip(a,b):
                            distance+=x!=y
                            if distance>2:break
                        assert distance>2,('cross-role neighbour',role_a,role_b,a,b)
    pool_lookup={(m,s):float(y) for m,s,y in zip(pool['material'],pool['sequence'],pool['target'])}
    assert all(abs(pool_lookup[r['material'],r['sequence']]-r['target'])<1e-10 for r in rows)
    for a,b in zip(data['runnable_rungs'],data['runnable_rungs'][1:]):
        assert set(data['train_indices'][str(a)])<=set(data['train_indices'][str(b)])
    for n in data['runnable_rungs']:
        ii=data['train_indices'][str(n)]
        assert len(ii)==n and all(rows[i]['split']=='train' for i in ii)
        for material in cfg['materials']:assert sum(rows[i]['material']==material for i in ii)==n//4
    if '--preflight' in sys.argv:
        freeze(RUN/'preparation_verification.json',dict(status='PASS',
            independent_full_source_hash_sampler_and_duplicate_medians=True,
            independent_three_block_Hamming_check=True,distance_pairs_checked=tested,
            no_exposed_or_cross_split_direct_neighbours=True,nested_balanced_training=True,
            inputs_sha256=digest(RUN/'inputs.json'),verifier_sha256=digest(Path(__file__))))
        print(json.dumps(dict(preparation_verified=True,neighbour_comparisons=tested)),flush=True)
        return
    X,M,Ymask=training_arrays(cfg,data)
    assert np.isnan(Ymask[data['split_indices']['test']]).all()
    # Alter every test target; fitting inputs, normalization and target vectors
    # must remain numerically unchanged, including NaN test positions.
    import copy
    poisoned=copy.deepcopy(data)
    for i in data['split_indices']['test']:poisoned['records'][i]['target']=float('nan')
    xx,mm,yy=training_arrays(cfg,poisoned)
    assert np.array_equal(xx,X) and np.array_equal(mm,M) and np.array_equal(yy,Ymask,equal_nan=True)
    del xx,mm,yy,poisoned
    enc=json.loads((RUN/'encoding_manifest.json').read_text())
    encoder_path=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/cfg['revision']
    tokenizer=AutoTokenizer.from_pretrained(encoder_path,local_files_only=True)
    model=AutoModel.from_pretrained(encoder_path,local_files_only=True,add_pooling_layer=False)
    model.eval().requires_grad_(False);torch.set_num_threads(4)
    cached=np.load(RUN/'mean_ESM.npy',mmap_mode='r');lookup={s:i for i,s in enumerate(enc['sequences'])}
    encoder_errors=[]
    for index in (0,len(rows)//3,len(rows)//2,len(rows)-1):
        seq=rows[index]['sequence'];token=tokenizer(seq,return_tensors='pt')
        with torch.inference_mode():value=model(**token).last_hidden_state[0,1:-1].numpy().mean(0)
        error=float(np.max(np.abs(value-cached[lookup[seq]])));assert error<1e-4;encoder_errors.append(error)
    del model
    saved=np.load(RUN/'test_predictions.npz');result=json.loads((RUN/'results.json').read_text())
    assert digest(RUN/'test_predictions.npz')==result['predictions_sha256']
    test=data['split_indices']['test'];val=data['split_indices']['val'];scale=np.load(ROOT/cfg['fixed_scaler'])
    torch.set_num_threads(1);maximum=0;metric_error=0;ridge_error=0
    for n in data['runnable_rungs']:
        for j,seed_value in enumerate(cfg['seeds']):
            head=InteractionHead(material_dim=16);head.load_state_dict(load_file(RUN/f'n{n}_seed{seed_value}.safetensors'));head.task_trained=True
            pred=np.concatenate([head.predict(torch.tensor(X[test[o:o+512]]),torch.tensor(M[test[o:o+512]])).numpy() for o in range(0,len(test),512)])
            error=float(np.max(np.abs(pred-saved[f'n{n}'][j])));assert error<1e-6;maximum=max(maximum,error)
            vp=head.predict(torch.tensor(X[val]),torch.tensor(M[val])).numpy();err=np.abs(vp-Ymask[val])
            huber=np.where(err<=1,.5*err**2,err-.5)
            score=float(np.mean([huber[M[val]==m].mean() for m in range(4)]))
            history=json.loads((RUN/f'n{n}_seed{seed_value}_history.json').read_text())
            assert abs(score-history['validation_Huber'])<1e-6
        baseline=json.loads((RUN/f'ridge_{n}.json').read_text())
        for m,material in enumerate(cfg['materials']):
            rr=[rows[i] for i in data['train_indices'][str(n)] if rows[i]['material']==material]
            A=np.array([fractions(r['sequence'])+[1.] for r in rr])
            y=(np.array([r['target'] for r in rr])-scale['target_mean'][m])/scale['target_std'][m]
            beta=np.linalg.solve(A.T@A+np.diag([1.]*20+[0.]),A.T@y)
            recorded=np.array(baseline[material]['coefficient']+[baseline[material]['intercept']])
            error=float(np.max(np.abs(beta-recorded)));assert error<1e-8;ridge_error=max(ridge_error,error)
        for model_name,pred in [('ESM',saved[f'n{n}'].mean(0)),('composition_ridge',saved[f'ridge_{n}']),('material_only',saved[f'constant_{n}'])]:
            for m,material in enumerate(cfg['materials']):
                mask=saved['material']==m;p=pred[mask];y=saved['target'][mask]
                report=result['rungs'][str(n)][model_name]['per_material'][material]
                error=abs(float(np.mean(np.abs(p-y)))-report['MAE']);assert error<1e-10;metric_error=max(metric_error,error)
                if report['Spearman'] is not None:
                    corr=float(np.corrcoef(rankdata(p),rankdata(y))[0,1]);assert abs(corr-report['Spearman'])<1e-10
                strong=y<=np.quantile(y,.25)
                for budget in (10,50):
                    order=np.argsort(p);cut=p[order[budget-1]]
                    positions=p<cut-1e-6;tied=np.abs(p-cut)<=1e-6
                    expected=float(strong[positions].sum()+(budget-positions.sum())*strong[tied].sum()/tied.sum())
                    assert abs(expected-report[f'top{budget}']['hits'])<1e-10
                    assert abs(budget*strong.mean()-report[f'top{budget}']['random_expected_hits'])<1e-10
    pre=json.loads((RUN/'preparation_started.json').read_text());hist=json.loads((ROOT/'docs/product/research_snapshot.json').read_text())
    changed=[p for p,h in pre['protected_artifacts'].items() if digest(ROOT/p)!=h]
    changed_history=[p for p,h in hist['files'].items() if digest(ROOT/p)!=h]
    assert not changed and not changed_history
    freeze(RUN/'verification.json',dict(status='PASS',independent_three_block_Hamming_check=True,distance_pairs_checked=tested,
        independent_full_source_hash_sampler_and_duplicate_medians=True,
        no_exposed_or_cross_split_direct_neighbours=True,nested_balanced_training=True,test_target_poisoning_has_no_effect=True,
        encoder_singleton_max_error=max(encoder_errors),checkpoint_test_max_error=maximum,
        independent_ridge_max_error=ridge_error,metric_max_error=metric_error,
        protected_existing_artifacts=len(pre['protected_artifacts']),historical_files=len(hist['files']),changed=changed,changed_history=changed_history,
        results_sha256=digest(RUN/'results.json'),predictions_sha256=digest(RUN/'test_predictions.npz'),
        verifier_sha256=digest(Path(__file__)),scientific_real_adsorption_validity=False))
    print(json.dumps(dict(status='PASS',encoder_error=max(encoder_errors),checkpoint_error=maximum,ridge_error=ridge_error,neighbour_comparisons=tested)),flush=True)

if __name__=='__main__':main()
