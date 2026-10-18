"""Read-only independent data/metric replay for the bounded P1 experiment."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.stats import rankdata
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import pepbd_p1_lstm as runner


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def load(p): return json.loads(p.read_text(encoding='utf-8'))


def rho(p, y):
    return float(np.corrcoef(rankdata(p), rankdata(y))[0, 1])


def main():
    run = runner.RUN
    manifest = load(run / 'manifest.json')
    cfg = manifest['protocol']
    parts = load(run / 'inputs.json')
    old = load(ROOT / cfg['source_split'])
    candidates = [old['records'][i] for i in old['train_indices']['100000'] if old['records'][i]['material'] == 'PS']
    candidates = sorted(candidates, key=lambda r: hashlib.sha256((str(cfg['subset_seed'])+'|'+r['id']).encode()).digest())[:10000]
    assert parts['train'] == candidates
    for s in ('val', 'test'):
        assert parts[s] == [old['records'][i] for i in old['split_indices'][s] if old['records'][i]['material'] == 'PS']
    for p, h in manifest['sources'].items(): assert sha(ROOT / p) == h, p
    for p, h in manifest['protected'].items(): assert sha(ROOT / p) == h, p
    assert sha(run / 'inputs.json') == manifest['inputs_sha256']
    assert sha(run / 'scalers.npz') == manifest['scaler_sha256']
    for p, h in load(run / 'fit_complete.json').items(): assert sha(run / p) == h
    encoder = ROOT / 'cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8/model.safetensors'
    assert sha(encoder) == manifest['encoder_sha256']
    # Exhaustive cross-split Hamming<=2 check using deletion signatures.
    deleted = list(itertools.combinations(range(12), 2))
    signatures = set()
    def keys(seq):
        for a, b in deleted:
            yield (a, b, seq[:a]+seq[a+1:b]+seq[b+1:])
    for r in parts['train']: signatures.update(keys(r['sequence']))
    for split in ('val', 'test'):
        for r in parts[split]: assert not any(k in signatures for k in keys(r['sequence']))
    del signatures
    enc = load(runner.OLD / 'encoding_manifest.json')
    cache = np.load(runner.OLD / 'mean_ESM.npy', mmap_mode='r')
    lookup = {s:i for i,s in enumerate(enc['sequences'])}
    xtr = np.array([cache[lookup[r['sequence']]] for r in parts['train']], dtype=np.float32)
    ytr = np.array([r['target'] for r in parts['train']], dtype=np.float64)
    scale = np.load(run / 'scalers.npz')
    assert np.array_equal(scale['feature_mean'], xtr.mean(0))
    assert np.array_equal(scale['feature_std'], np.maximum(xtr.std(0), 1e-6))
    assert scale['target_mean'] == ytr.mean() and scale['target_std'] == ytr.std()
    values, _ = runner.arrays(parts, cfg)
    assert torch.isnan(values['test'][2]).all()
    poison = json.loads(json.dumps(parts))
    for r in poison['test']: r['target'] = -1e30
    altered, scalep = runner.arrays(poison, cfg)
    for k in scale.files: assert np.array_equal(scale[k], scalep[k])
    for s in ('train','val'):
        for a,b in zip(values[s], altered[s]): assert torch.equal(a,b)
    result = load(run / 'results.json')
    saved = np.load(run / 'test_predictions.npz')
    y = np.array([r['target'] for r in parts['test']], dtype=np.float64)
    torch.set_num_threads(4)
    maxdiff = 0.
    for arm, expected_params in [('LSTM',46689), ('ESM',18145)]:
        for seed in cfg['seeds']:
            name = f'{arm}_seed{seed}'
            hist = load(run / f'{name}_history.json')
            vh = [r['val_MSE'] for r in hist['history']]
            assert hist['best_epoch'] == int(np.argmin(vh))+1
            assert hist['best_val_MSE'] == min(vh)
            assert hist['epochs'] <= cfg['max_epochs']
            gen, h = torch.Generator().manual_seed(seed), hashlib.sha256()
            for _ in range(hist['epochs']): h.update(torch.randperm(10000,generator=gen).numpy().tobytes())
            assert h.hexdigest() == hist['minibatch_order_sha256']
            model = runner.make(arm)
            assert sum(p.numel() for p in model.parameters()) == expected_params
            model.load_state_dict(load_file(str(run / f'{name}.safetensors')))
            vp = runner.predict(model, arm, values['val'])
            assert abs(float(np.mean((vp-values['val'][2].numpy())**2))-min(vh)) < 1e-7
            pred = runner.predict(model, arm, values['test']).astype(np.float64)*float(scale['target_std'])+float(scale['target_mean'])
            maxdiff = max(maxdiff,float(np.max(np.abs(pred-saved[name]))))
            assert np.allclose(pred,saved[name],atol=1e-8,rtol=0)
        assert np.array_equal(saved[f'{arm}_ensemble'],np.mean([saved[f'{arm}_seed{s}'] for s in cfg['seeds']],axis=0))
        for label in [str(s) for s in cfg['seeds']] + ['ensemble']:
            p = saved[f'{arm}_ensemble' if label == 'ensemble' else f'{arm}_seed{label}']
            ref = result[arm]['ensemble'] if label == 'ensemble' else result[arm]['seeds'][label]['metrics']
            assert abs(rho(p,y)-ref['Spearman']) < 1e-12
            assert abs(float(np.linalg.norm(p-y)/np.sqrt(len(y)))-ref['RMSE']) < 1e-12
            assert abs(float(1-np.var(p-y)/np.var(y)-(p-y).mean()**2/np.var(y))-ref['R2']) < 1e-12
            strong = y <= np.quantile(y,.25)
            for k in (10,50):
                threshold = np.partition(p,k-1)[k-1]
                lower = p < threshold-1e-6
                ties = np.abs(p-threshold) <= 1e-6
                hit = float(strong[lower].sum()+(k-lower.sum())*np.sum(strong & ties)/ties.sum())
                assert abs(hit-ref[f'top{k}']['hits']) < 1e-12
    # Independent rank-based paired component bootstrap, same registered draw order.
    groups = np.array([r['group'] for r in parts['test']])
    blocks = [np.where(groups==g)[0] for g in sorted(set(groups))]
    rng = np.random.default_rng(cfg['bootstrap']['seed'])
    ds = []
    for _ in range(cfg['bootstrap']['replicates']):
        ix = np.concatenate([blocks[j] for j in rng.integers(0,len(blocks),size=len(blocks))])
        ds.append(rho(saved['ESM_ensemble'][ix],y[ix])-rho(saved['LSTM_ensemble'][ix],y[ix]))
    assert np.allclose(np.quantile(ds,[.025,.975]),result['paired_bootstrap']['conditional_95_percentile_interval'],atol=1e-12,rtol=0)
    report = dict(status='PASS', checks=['source-based architecture and six checkpoints','target-independent identical sample IDs','original split and exhaustive direct Hamming2 exclusion','train-only scalers and test-target poisoning','identical per-seed batch permutation prefixes','validation minimum checkpoint replay','all test predictions','independent rank/RMSE/R2/topK and paired bootstrap','prior scientific artifacts and original model preserved'], protected_files=len(manifest['protected']), max_prediction_replay_difference=maxdiff, verifier_sha256=sha(Path(__file__)), results_sha256=sha(run / 'results.json'), prediction_sha256=sha(run / 'test_predictions.npz'))
    runner.freeze(run / 'verification.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__': main()
