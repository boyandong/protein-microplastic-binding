import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from safetensors.torch import load_file
import torch
import train_f24 as f24
import train_f19 as f19

root, archive, data, encoder = map(Path, sys.argv[1:])
torch.set_num_threads(4)

def manifest(folder, trainer, models):
    r = json.loads((folder/'report.json').read_text(encoding='utf-8'))
    assert f24.digest(root/trainer) == r['trainer_sha256']
    for filename in ('scaler.npz','predictions.csv'):
        assert f24.digest(folder/filename) == r[filename.split('.')[0]+'_sha256']
    entries = models(r)
    assert len({e['file'] for e in entries}) == len(entries)
    assert all(f24.digest(folder/e['file']) == e['sha256'] for e in entries)
    with (folder/'predictions.csv').open(newline='', encoding='utf-8') as f:
        return r, list(csv.DictReader(f))

p = root/'runs/f24_10k_cpu'
r, rows = manifest(p, 'train_f24.py', lambda r:r['models'])
splits, hashes = f24.load_archive(archive, 10000)
assert hashes == r['archive_files_sha256']
raw, material, y, expected = splits['test']
assert [a['id'] for a in expected] == [a['record_id'] for a in rows]
assert np.array_equal(y, np.array([float(a['simulation_target']) for a in rows]))
assert len(rows) == 4000 and len(r['models']) == 9
with np.load(p/'scaler.npz', allow_pickle=False) as sc:
    x = torch.from_numpy((raw-sc['x_mean'])/sc['x_std'])
    by_head = {name:[] for name in f24.HEADS}
    for e in r['models']:
        model = f24.Head(e['head']).eval()
        model.load_state_dict(load_file(p/e['file']))
        with torch.inference_mode():
            pred = model(x, torch.from_numpy(material)).numpy()*float(sc['y_std'])+float(sc['y_mean'])
        by_head[e['head']].append(pred)
        expected = np.array([float(a[f"{e['head']}_seed{e['seed']}"]) for a in rows])
        np.testing.assert_array_equal(pred, expected)
for head, preds in by_head.items():
    pred = np.mean(preds, axis=0)
    np.testing.assert_array_equal(pred, [float(a[head]) for a in rows])
    rho = np.mean([spearmanr(y[material==m], pred[material==m]).statistic for m in range(4)])
    np.testing.assert_allclose(rho, r['ensemble'][head]['macro_spearman'], rtol=0, atol=1e-12)
print('PASS F24: 9 checkpoint replays and 4000 output rows')
p = root/'runs/f19_anoxpepred_p70_cpu'
r, rows = manifest(p, 'train_f19.py', lambda r:[m for e in r['endpoints'].values() for m in e['models']])
original = f19.read_rows(data)
assert f24.digest(data) == r['dataset_sha256']
test = [i for i, row in enumerate(original) if row['partition']=='4']
assert test == [int(a['upstream_row']) for a in rows]
x, _ = f19.encode(encoder, original)
with np.load(p/'scaler.npz', allow_pickle=False) as sc:
    x = (x[test] - torch.from_numpy(sc['mean'])) / torch.from_numpy(sc['std'])
from sklearn.metrics import roc_auc_score, average_precision_score
for column, endpoint in f19.ENDPOINTS.items():
    assert [int(original[i][column]) for i in test] == [int(float(a[column+'_label'])) for a in rows]
    entry = r['endpoints'][endpoint]
    scores = []
    for e in entry['models']:
        model = f19.classifier(480).eval()
        model.load_state_dict(load_file(p/e['file']))
        with torch.inference_mode():
            scores.append(model(x).sigmoid().numpy())
    scores = np.mean(scores, axis=0)
    NP_SCORE_ATOL = 2e-6
    np.testing.assert_allclose(scores, [float(a[column+'_score']) for a in rows], rtol=0, atol=NP_SCORE_ATOL)
    y = [int(original[i][column]) for i in test]
    np.testing.assert_allclose(roc_auc_score(y, scores), entry['all_test']['auroc'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(average_precision_score(y, scores), entry['all_test']['average_precision'], rtol=0, atol=1e-12)
print(f'PASS F19: 6 checkpoint replays and {len(rows)} output rows')
