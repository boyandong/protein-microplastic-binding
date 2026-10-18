"""Read-only replay of split invariants, scaling, encoder samples and fitted predictions."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tools'))
from pepbd_delta_prepare import digest


def verify(directory):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel,AutoTokenizer
    from psbinder.product.pepbd_delta_model import InteractionHead
    data=json.loads((directory/'inputs.json').read_text(encoding='utf-8'))
    result=json.loads((directory/'results.json').read_text(encoding='utf-8'))
    enc=json.loads((directory/'encoding_manifest.json').read_text(encoding='utf-8'))
    started=json.loads((directory/'fit_started.json').read_text(encoding='utf-8'))
    prepared=json.loads((directory/'prepare_manifest.json').read_text(encoding='utf-8'))
    config=data['protocol']
    assert digest(ROOT/'config/pepbd_delta_pilot_v1.json')==data['protocol_sha256']==started['protocol_sha256']
    for path,source in data['sources'].items():
        assert digest(ROOT/path)==source['sha256']
    for snapshot,expected in [('prepare_snapshot.py',prepared['script_sha256']),('encode_runner_snapshot.py',enc['runner_sha256']),
        ('fit_runner_snapshot.py',started['runner_sha256']),('model_snapshot.py',started['model_sha256']),('protocol_snapshot.md',started['protocol_document_sha256'])]:
        assert digest(directory/snapshot)==expected,snapshot
    assert digest(ROOT/'src/psbinder/product/pepbd_delta_model.py')==started['model_sha256']
    assert digest(directory/'inputs.json')==prepared['inputs_sha256']==enc['inputs_sha256']==started['inputs_sha256']
    assert digest(directory/'fit_started.json')==result['fit_started_sha256']
    assert digest(directory/'encoding_manifest.json')==started['encoding_sha256']
    for filename,key,expected in [('features.npz','features_sha256',enc),('normalisation.npz','normalisation_sha256',result),('predictions.npz','predictions_sha256',result)]:
        assert digest(directory/filename)==expected[key]
    records=data['records']; index={r['id']:i for i,r in enumerate(records)}
    assert len(index)==len(records)
    seq_split={}
    for r in records:
        assert len(r['sequence'])==12
        assert r['minimum']<=r['target']<=r['maximum']
        if r['sequence'] in seq_split:assert seq_split[r['sequence']]==r['split']
        seq_split[r['sequence']]=r['split']
    unique=list(seq_split)
    for i,a in enumerate(unique):
        for b in unique[i+1:]:
            if seq_split[a]==seq_split[b]:continue
            different=0
            for x,y in zip(a,b):
                different+=x!=y
                if different>2:break
            assert different>2,'Cross-split near-neighbour leakage'
    for p in data['pairs']:
        a,b=records[index[p['a']]],records[index[p['b']]]
        assert a['material']==b['material']==p['material']
        assert a['split']==b['split']==p['split']
        assert a['group']==b['group']==p['group']
        assert sum(x!=y for x,y in zip(a['sequence'],b['sequence']))==1
        assert a['maximum']+.1<=b['minimum'] or b['maximum']+.1<=a['minimum']
    norm=np.load(directory/'normalisation.npz')
    raw=np.load(directory/'features.npz')['tokens']
    material=np.asarray([config['materials'].index(r['material']) for r in records])
    labels=np.asarray([r['target'] for r in records],dtype=np.float32)
    train=np.asarray([i for i,r in enumerate(records) if r['split']=='train'])
    test=np.asarray([i for i,r in enumerate(records) if r['split']=='test'])
    assert np.array_equal(norm['feature_mean'],raw[train].mean((0,1)))
    assert np.array_equal(norm['feature_std'],np.maximum(raw[train].std((0,1)),1e-6))
    for m in range(4):
        y=labels[train][material[train]==m]
        assert abs(norm['target_mean'][m]-y.mean())<1e-6
        assert abs(norm['target_std'][m]-max(y.std(),1e-6))<1e-6
    tokens=(raw-norm['feature_mean'])/norm['feature_std']
    alphabet='ACDEFGHIKLMNPQRSTVWY'
    aa=np.asarray([[r['sequence'].count(c)/12 for c in alphabet] for r in records],dtype=np.float32)[:,None,:]
    assert np.array_equal(norm['aa_mean'],aa[train].mean((0,1)))
    assert np.array_equal(norm['aa_std'],np.maximum(aa[train].std((0,1)),1e-6))
    aa=(aa-norm['aa_mean'])/norm['aa_std']
    standard_target=(labels-norm['target_mean'][material])/norm['target_std'][material]
    saved=np.load(directory/'predictions.npz')
    torch.set_num_threads(1)
    maximum_replay_error=0
    for name in config['models']:
        feature=aa if name=='composition_absolute' else tokens
        for seed_i,seed in enumerate(config['seeds']):
            path=directory/f'{name}_seed{seed}.safetensors'
            assert digest(path)==result['checkpoint_sha256'][path.name]
            model=InteractionHead(feature.shape[-1],state_dim=config['state_dim'],material_dim=config['material_dim'],
                global_encoder=name.startswith('ESM_global'),dropout=config['dropout'])
            model.load_state_dict(load_file(path));model.task_trained=True
            replay=model.predict(torch.tensor(feature[test],dtype=torch.float32),torch.tensor(material[test],dtype=torch.long)).numpy()
            error=float(np.abs(replay-saved[name][seed_i,test]).max())
            assert error<1e-5,(name,seed,error)
            maximum_replay_error=max(maximum_replay_error,error)
        ensemble=saved[name].mean(0)
        acc,mae=[],[]
        for m,material_name in enumerate(config['materials']):
            pp=[p for p in data['pairs'] if p['split']=='test' and p['material']==material_name]
            correct=[]
            for p in pp:
                a,b=index[p['a']],index[p['b']]
                predicted=ensemble[b]-ensemble[a]
                correct.append(.5 if abs(predicted)<=1e-8 else float(predicted*(labels[b]-labels[a])>0))
            acc.append(np.mean(correct))
            ii=[i for i in test if material[i]==m]
            mae.append(np.abs(ensemble[ii]-standard_target[ii]).mean())
        assert abs(np.mean(acc)-result['models'][name]['pair_direction_accuracy'])<1e-7
        assert abs(np.mean(mae)-result['models'][name]['standardised_MAE'])<1e-6
    checkpoint=ROOT/'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/config['revision']
    assert digest(checkpoint/'model.safetensors')==enc['weights_sha256']
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    model=AutoModel.from_pretrained(checkpoint,local_files_only=True,add_pooling_layer=False).eval()
    chosen=np.linspace(0,len(records)-1,8,dtype=int)
    batch=tokenizer([records[i]['sequence'] for i in chosen],return_tensors='pt',return_special_tokens_mask=True)
    special=batch.pop('special_tokens_mask').bool()
    with torch.inference_mode():hidden=model(**batch).last_hidden_state
    extracted=np.stack([hidden[j][~special[j]].numpy() for j in range(len(chosen))])
    encoder_error=float(np.abs(extracted-raw[chosen]).max())
    assert encoder_error<1e-5,encoder_error
    assert not result['real_adsorption_validated'] and not result['C0HKC5_scored']
    return {'verification':'PASS','raw_source_hashes_verified':4,'task_checkpoints_replayed':12,
        'encoder_sequences_replayed':8,'maximum_prediction_error':maximum_replay_error,'maximum_encoder_error':encoder_error,
        'no_cross_split_Hamming_le_2':True,'all_pairs_within_split_and_unambiguous':True,
        'training_only_normalisation':True,'metrics_recomputed':True,'training_repeated':False}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'outputs/pepbd_delta_pilot/run01')
    args=parser.parse_args()
    print(json.dumps(verify(args.run_dir),ensure_ascii=True))
