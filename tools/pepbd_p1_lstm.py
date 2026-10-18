"""Bounded, equal-data PS LSTM/ESM experiment. No test targets enter fitting."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from scipy.stats import spearmanr
from psbinder.product.pepbd_delta_model import InteractionHead
from pepbd_delta_prepare import digest, freeze

RUN = ROOT / 'outputs/pepbd_p1_lstm/run01'
OLD = ROOT / 'outputs/pepbd_local_scale/run01'
CFG = ROOT / 'config/pepbd_p1_lstm_v1.json'
DOC = ROOT / 'docs/product/PEPBD_P1_LSTM_PROTOCOL.md'


class PeptideLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(18, 32)
        self.first = nn.LSTM(32, 64, batch_first=True)
        self.second = nn.LSTM(64, 32, batch_first=True)
        self.third = nn.LSTM(32, 32, batch_first=True)
        self.readout = nn.Linear(32, 1)

    def forward(self, x):
        x, _ = self.first(self.embedding(x))
        x, _ = self.second(x)
        x, _ = self.third(x)
        return self.readout(x[:, -1]).squeeze(-1)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source_records(cfg):
    data = read(ROOT / cfg['source_split'])
    tr = [data['records'][i] for i in data['train_indices']['100000'] if data['records'][i]['material'] == 'PS']
    tr.sort(key=lambda r: hashlib.sha256(f"{cfg['subset_seed']}|{r['id']}".encode()).hexdigest())
    parts = {'train': tr[:cfg['train_rows']]}
    for split in ('val', 'test'):
        parts[split] = [data['records'][i] for i in data['split_indices'][split] if data['records'][i]['material'] == 'PS']
    return parts


def arrays(parts, cfg):
    enc = read(OLD / 'encoding_manifest.json')
    cached = np.load(OLD / 'mean_ESM.npy', mmap_mode='r')
    lookup = {s: i for i, s in enumerate(enc['sequences'])}
    raw = {s: np.asarray([cached[lookup[r['sequence']]] for r in rows], dtype=np.float32) for s, rows in parts.items()}
    mean, std = raw['train'].mean(0), np.maximum(raw['train'].std(0), 1e-6)
    target = np.array([r['target'] for r in parts['train']], dtype=np.float64)
    ym, ys = float(target.mean()), float(target.std())
    values = {}
    for split, rows in parts.items():
        tok = np.array([[cfg['alphabet'].index(a) for a in r['sequence']] for r in rows], dtype=np.int64)
        y = np.full(len(rows), np.nan, dtype=np.float32) if split == 'test' else np.array([(r['target'] - ym) / ys for r in rows], dtype=np.float32)
        values[split] = (torch.from_numpy(tok), torch.from_numpy(((raw[split] - mean) / std)[:, None, :]), torch.from_numpy(y))
    return values, dict(feature_mean=mean, feature_std=std, target_mean=ym, target_std=ys)


def protected():
    folders = ['pepbd_delta_pilot', 'pepbd_material_capacity', 'pepbd_local_scale', 'pepbd_composition_control', 'pepbd_recorded_order', 'pepbd_ps_connectivity', 'ps_exploratory_panel', 'c0_reference_identity', 'pepbd_protein_domain', 'pepbd_protein_external_direction', 'pepbd_reference_expansion', 'esm_material_frozen', 'pepbd_matched_conditions']
    files = [p for name in folders for p in (ROOT / 'outputs' / name).rglob('*') if p.is_file()]
    files.append(ROOT / 'outputs/stage1f/b3/submissions/drive_status.json')
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def prepare():
    cfg = read(CFG)
    assert not (RUN / 'manifest.json').exists(), 'Already prepared'
    parts = source_records(cfg)
    assert [len(parts[s]) for s in ('train', 'val', 'test')] == [10000, 500, 1000]
    ids = [{r['id'] for r in parts[s]} for s in ('train', 'val', 'test')]
    groups = [{r['group'] for r in parts[s]} for s in ('train', 'val', 'test')]
    assert all(not ids[i] & ids[j] and not groups[i] & groups[j] for i in range(3) for j in range(i))
    enc = read(OLD / 'encoding_manifest.json')
    assert digest(OLD / 'mean_ESM.npy') == enc['features_sha256']
    values, scale = arrays(parts, cfg)
    assert torch.isnan(values['test'][2]).all()
    poisoned = copy.deepcopy(parts)
    for r in poisoned['test']: r['target'] = 1e30
    alt, alt_scale = arrays(poisoned, cfg)
    assert all(np.array_equal(scale[k], alt_scale[k]) for k in scale)
    assert all(torch.equal(values[s][2], alt[s][2]) for s in ('train', 'val'))
    torch.set_num_threads(4)
    model = PeptideLSTM()
    assert sum(p.numel() for p in model.parameters()) == 46689
    loss = model(values['train'][0][:8]).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    freeze(RUN / 'inputs.json', parts)
    np.savez_compressed(RUN / 'scalers.npz', **scale)
    sources = [CFG, DOC, Path(__file__), ROOT / 'src/psbinder/product/pepbd_delta_model.py', ROOT / cfg['source_split'], OLD / 'encoding_manifest.json', OLD / 'mean_ESM.npy', ROOT / 'data/customer_sources/lstm_baseline_20261017/DL-PBP-Design/score_predictors/ps/lstm/train_lstm_ps.py']
    freeze(RUN / 'manifest.json', dict(protocol=cfg, sources={str(p.relative_to(ROOT)): digest(p) for p in sources}, inputs_sha256=digest(RUN / 'inputs.json'), scaler_sha256=digest(RUN / 'scalers.npz'), protected=protected(), preflight=dict(split_ID_and_component_isolation=True, test_target_poisoning=True, finite_all_layer_gradients=True), encoder_sha256=enc['encoder_sha256'], environment=dict(python=sys.executable, torch=torch.__version__, threads=4, cuda=False)))
    print('P1 prepared: 10000 / 500 / 1000 PS; tests masked; preflight PASS', flush=True)


def checked():
    manifest = read(RUN / 'manifest.json')
    for p, h in manifest['sources'].items(): assert digest(ROOT / p) == h, p
    assert digest(RUN / 'inputs.json') == manifest['inputs_sha256']
    assert digest(RUN / 'scalers.npz') == manifest['scaler_sha256']
    return manifest, read(RUN / 'inputs.json')


def make(arm):
    return PeptideLSTM() if arm == 'LSTM' else InteractionHead(material_dim=16)


def forward(model, arm, batch):
    return model(batch[0]) if arm == 'LSTM' else model(batch[1], torch.full((len(batch[0]),), 2, dtype=torch.long))


def predict(model, arm, batch):
    model.eval()
    with torch.no_grad():
        return torch.cat([forward(model, arm, tuple(x[i:i+512] for x in batch)) for i in range(0, len(batch[0]), 512)]).numpy()


def fit():
    manifest, parts = checked()
    cfg = manifest['protocol']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    vals, _ = arrays(parts, cfg)
    assert torch.isnan(vals['test'][2]).all()
    freeze(RUN / 'fit_started.json', dict(manifest_sha256=digest(RUN / 'manifest.json'), test_targets_masked=True))
    for arm in ('LSTM', 'ESM'):
        for seed in cfg['seeds']:
            name = f'{arm}_seed{seed}'
            assert not (RUN / f'{name}.safetensors').exists()
            torch.manual_seed(seed)
            model = make(arm)
            opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=0)
            gen = torch.Generator().manual_seed(seed)
            best, significant, stale = float('inf'), float('inf'), 0
            hist, order_hash = [], hashlib.sha256()
            started = time.monotonic()
            for epoch in range(cfg['max_epochs']):
                model.train()
                order = torch.randperm(10000, generator=gen)
                order_hash.update(order.numpy().tobytes())
                for ix in order.split(cfg['batch_size']):
                    batch = tuple(x[ix] for x in vals['train'])
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.mse_loss(forward(model, arm, batch), batch[2])
                    assert torch.isfinite(loss)
                    loss.backward()
                    opt.step()
                vp = predict(model, arm, vals['val'])
                vmse = float(np.mean((vp - vals['val'][2].numpy())**2))
                hist.append(dict(epoch=epoch+1, val_MSE=vmse))
                if vmse < best:
                    best, best_epoch = vmse, epoch+1
                    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
                if vmse < significant - cfg['min_delta']:
                    significant, stale = vmse, 0
                else: stale += 1
                if (epoch+1) % 10 == 0: print(f'{name} epoch {epoch+1}: val MSE {vmse:.5f}', flush=True)
                if stale >= cfg['patience']: break
            save_file(state, str(RUN / f'{name}.safetensors'))
            freeze(RUN / f'{name}_history.json', dict(history=hist, best_epoch=best_epoch, best_val_MSE=best, epochs=len(hist), training_seconds=time.monotonic()-started, trainable_parameters=sum(p.numel() for p in model.parameters()), minibatch_order_sha256=order_hash.hexdigest(), seed=seed))
            print(f'{name} complete: best epoch {best_epoch}, MSE {best:.5f}', flush=True)
    freeze(RUN / 'fit_complete.json', {p.name: digest(p) for p in sorted(RUN.glob('*')) if p.suffix == '.safetensors' or p.name.endswith('_history.json')})


def metrics(p, y):
    err = p-y
    out = dict(Spearman=float(spearmanr(p, y).statistic), RMSE=float(np.sqrt(np.mean(err**2))), R2=float(1 - np.sum(err**2)/np.sum((y-y.mean())**2)))
    strong = y <= np.quantile(y, .25)
    for k in (10, 50):
        cutoff = np.sort(p)[k-1]
        before, tied = p < cutoff-1e-6, np.abs(p-cutoff) <= 1e-6
        hits = float(strong[before].sum() + (k-int(before.sum()))*strong[tied].mean())
        expected = float(k*strong.mean())
        out[f'top{k}'] = dict(hits=hits, random_expected_hits=expected, enrichment=hits/expected)
    return out


def bootstrap(preds, y, groups, cfg):
    unique = sorted(set(groups))
    blocks = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(cfg['bootstrap']['seed'])
    delta = []
    for _ in range(cfg['bootstrap']['replicates']):
        ix = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        delta.append(float(spearmanr(preds['ESM'][ix], y[ix]).statistic - spearmanr(preds['LSTM'][ix], y[ix]).statistic))
    return dict(delta_ESM_minus_LSTM=float(spearmanr(preds['ESM'], y).statistic-spearmanr(preds['LSTM'], y).statistic), conditional_95_percentile_interval=np.quantile(delta, [.025, .975]).tolist(), components=len(unique), replicates=len(delta))


def evaluate():
    manifest, parts = checked()
    cfg = manifest['protocol']
    for p, h in read(RUN / 'fit_complete.json').items(): assert digest(RUN / p) == h
    torch.set_num_threads(4)
    vals, scale = arrays(parts, cfg)
    y = np.array([r['target'] for r in parts['test']], dtype=np.float64)
    predictions, result, ensemble = {}, {}, {}
    for arm in ('LSTM', 'ESM'):
        result[arm] = dict(seeds={})
        for seed in cfg['seeds']:
            name = f'{arm}_seed{seed}'
            model = make(arm)
            model.load_state_dict(load_file(str(RUN / f'{name}.safetensors')))
            hist = read(RUN / f'{name}_history.json')
            v = predict(model, arm, vals['val'])
            assert abs(float(np.mean((v-vals['val'][2].numpy())**2))-hist['best_val_MSE']) < 1e-7
            p = predict(model, arm, vals['test']).astype(np.float64)*scale['target_std']+scale['target_mean']
            predictions[name] = p
            result[arm]['seeds'][str(seed)] = dict(metrics=metrics(p, y), **{k: hist[k] for k in ('best_epoch', 'epochs', 'training_seconds', 'trainable_parameters')})
        ensemble[arm] = np.mean([predictions[f'{arm}_seed{s}'] for s in cfg['seeds']], axis=0)
        predictions[f'{arm}_ensemble'] = ensemble[arm]
        result[arm]['ensemble'] = metrics(ensemble[arm], y)
    np.savez_compressed(RUN / 'test_predictions.npz', **predictions)
    result['paired_bootstrap'] = bootstrap(ensemble, y, np.array([r['group'] for r in parts['test']]), cfg)
    result['limits'] = cfg['test_exposure']
    freeze(RUN / 'results.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    {'prepare': prepare, 'fit': fit, 'evaluate': evaluate}[sys.argv[1]]()
