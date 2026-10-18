"""Validation-only capacity selection; excludes the previously inspected test set."""
from pathlib import Path
import json
import sys
import copy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from pepbd_delta_prepare import digest, freeze
from pepbd_delta_run import inputs, fit_one, direction

CONFIG = ROOT / 'config/pepbd_material_capacity_v1.json'
DOCUMENT = ROOT / 'docs/product/PEPBD_MATERIAL_CAPACITY_PROTOCOL.md'
RUN = ROOT / 'outputs/pepbd_material_capacity/run01'


def metrics(scores, target, material, pairs, val, val_pairs):
    import numpy as np
    from scipy.stats import spearmanr
    error = np.abs(scores[val] - target[val])
    huber = np.where(error <= 1, .5 * error ** 2, error - .5)
    pp = pairs[val_pairs]
    correct = direction(scores[pp[:, 1]] - scores[pp[:, 0]], target[pp[:, 1]] - target[pp[:, 0]])
    per = {}
    for m, name in enumerate(['PE', 'PP', 'PS', 'PET']):
        mask = material[val] == m
        corr = float(spearmanr(scores[val][mask], target[val][mask]).statistic)
        per[name] = dict(Huber=float(huber[mask].mean()), MAE=float(error[mask].mean()),
                         pair_direction_accuracy=float(correct[material[pp[:, 0]] == m].mean()),
                         Spearman=corr if np.isfinite(corr) else None)
    return {**{key: float(np.mean([r[key] for r in per.values()])) for key in
               ['Huber', 'MAE', 'pair_direction_accuracy']}, 'per_material': per}


def prepare(source, data):
    import numpy as np
    # Remove old test records before accessing labels or constructing predictions.
    keep = [i for i, r in enumerate(data['records']) if r['split'] in ('train', 'val')]
    records = [data['records'][i] for i in keep]
    assert len(records) == 913 and all(r['split'] != 'test' for r in records)
    index = {r['id']: i for i, r in enumerate(records)}
    pair_records = [p for p in data['pairs'] if p['split'] in ('train', 'val')]
    pairs = np.asarray([[index[p['a']], index[p['b']]] for p in pair_records], dtype=np.int64)
    split = {s: np.asarray([i for i, r in enumerate(records) if r['split'] == s], dtype=np.int64)
             for s in ('train', 'val')}
    pair_split = {s: np.asarray([i for i, p in enumerate(pair_records) if p['split'] == s], dtype=np.int64)
                  for s in ('train', 'val')}
    assert not ({records[i]['group'] for i in split['train']} & {records[i]['group'] for i in split['val']})
    raw = np.load(source / 'features.npz')['tokens'][keep]
    mean, std = raw[split['train']].mean((0, 1)), np.maximum(raw[split['train']].std((0, 1)), 1e-6)
    features = (raw - mean) / std
    material = np.asarray([data['protocol']['materials'].index(r['material']) for r in records], dtype=np.int64)
    y = np.asarray([r['target'] for r in records], dtype=np.float32)
    target_mean = np.asarray([y[split['train']][material[split['train']] == m].mean() for m in range(4)])
    target_std = np.asarray([max(float(y[split['train']][material[split['train']] == m].std()), 1e-6) for m in range(4)], dtype=np.float32)
    target = (y - target_mean[material]) / target_std[material]
    normal = dict(feature_mean=mean, feature_std=std, target_mean=target_mean, target_std=target_std)
    return records, pair_records, features, material, target, pairs, split, pair_split, normal


def main():
    import numpy as np
    import torch
    from safetensors.torch import save_file, load_file
    from psbinder.product.pepbd_delta_model import InteractionHead
    if RUN.exists():
        raise ValueError('Run directory already exists; no automatic retries')
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    source = ROOT / cfg['source_run']
    data = inputs(source)
    enc = json.loads((source / 'encoding_manifest.json').read_text(encoding='utf-8'))
    assert digest(source / 'features.npz') == enc['features_sha256']
    assert digest(source / 'inputs.json') == enc['inputs_sha256']
    records, pair_records, X, M, Y, pairs, split, pair_split, normal = prepare(source, data)
    RUN.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model_path = ROOT / 'src/psbinder/product/pepbd_delta_model.py'
    dependency = ROOT / 'tools/pepbd_delta_run.py'
    freeze(RUN / 'started.json', dict(protocol=cfg, config_sha256=digest(CONFIG),
        document_sha256=digest(DOCUMENT), runner_sha256=digest(Path(__file__)),
        dependency_sha256=digest(dependency), model_sha256=digest(model_path),
        inputs_sha256=digest(source / 'inputs.json'), features_sha256=enc['features_sha256'],
        torch=torch.__version__, device='cpu', old_test_excluded=True, independent_test=False))
    for path, name in [(CONFIG, 'config_snapshot.json'), (DOCUMENT, 'protocol_snapshot.md'),
                       (Path(__file__), 'runner_snapshot.py'), (dependency, 'training_snapshot.py'),
                       (model_path, 'model_snapshot.py')]:
        (RUN / name).write_bytes(path.read_bytes())
    freeze(RUN / 'indices.json', dict(records=[dict(id=r['id'], group=r['group'], split=r['split']) for r in records],
                                     train_pairs=len(pair_split['train']), val_pairs=len(pair_split['val'])))
    np.savez_compressed(RUN / 'normalisation.npz', **normal)
    predictions, reports, histories, counts = {}, {}, {}, {}
    for dim in cfg['material_dimensions']:
        config = copy.deepcopy(data['protocol'])
        config['material_dim'] = dim
        key = f'dim{dim}'
        predictions[key], histories[key] = [], []
        for seed in cfg['seeds']:
            model, scores, history = fit_one(X, M, Y, pairs, split, pair_split, config, seed, False, False)
            counts[key] = sum(p.numel() for p in model.parameters())
            save_file({k: v.contiguous() for k, v in model.state_dict().items()}, RUN / f'{key}_seed{seed}.safetensors')
            predictions[key].append(scores)
            histories[key].append(history)
            print(f'{key} seed={seed} epoch={history["selected_epoch"]}', flush=True)
        reports[key] = metrics(np.mean(predictions[key], axis=0), Y, M, pairs, split['val'], pair_split['val'])
    minimum = min(r['Huber'] for r in reports.values())
    selected = min(d for d in cfg['material_dimensions'] if reports[f'dim{d}']['Huber'] <= minimum + .0001)
    np.savez_compressed(RUN / 'predictions.npz', **{k: np.stack(v) for k, v in predictions.items()})
    # Independent checkpoint reconstruction and numerical metric replay, without fitting.
    maximum_error = 0.
    for dim in cfg['material_dimensions']:
        key = f'dim{dim}'
        replay = []
        for j, seed in enumerate(cfg['seeds']):
            model = InteractionHead(material_dim=dim)
            model.load_state_dict(load_file(RUN / f'{key}_seed{seed}.safetensors'))
            model.task_trained = True
            value = np.concatenate([model.predict(torch.tensor(X[i:i+128]), torch.tensor(M[i:i+128])).numpy()
                                    for i in range(0, len(X), 128)])
            error = float(np.max(np.abs(value - predictions[key][j])))
            maximum_error = max(maximum_error, error)
            assert error < 1e-5
            replay.append(value)
        recalculated = metrics(np.mean(replay, axis=0), Y, M, pairs, split['val'], pair_split['val'])
        for metric in ('Huber', 'MAE', 'pair_direction_accuracy'):
            assert abs(recalculated[metric] - reports[key][metric]) < 1e-6
    result = dict(protocol_id=cfg['protocol_id'], selected_dimension=selected, validation=reports,
                  parameter_counts=counts, histories=histories, train_records=len(split['train']),
                  val_records=len(split['val']), independent_test=False, old_test_scored=False,
                  C0HKC5_scored=False, real_adsorption_validated=False,
                  checkpoint_sha256={p.name: digest(p) for p in sorted(RUN.glob('*.safetensors'))})
    freeze(RUN / 'results.json', result)
    freeze(RUN / 'verification.json', dict(status='PASS', checkpoints_replayed=9,
        maximum_prediction_error=maximum_error, validation_metrics_replayed=True,
        results_sha256=digest(RUN / 'results.json'), predictions_sha256=digest(RUN / 'predictions.npz')))
    print(json.dumps({k: v for k, v in result.items() if k not in ('histories', 'checkpoint_sha256')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
