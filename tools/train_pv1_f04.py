"""Train a frozen PV1 feature baseline on the recorded F04 benchmark."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy._core.multiarray import _reconstruct
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score, roc_auc_score
import torch


ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / 'deliverables' / 'peptide-platform-phase1'
REFERENCE = PLATFORM / 'runs' / 'f04_unidl_cpu'
PV1 = ROOT / 'amp_mvp' / 'p_pretrain'
WINDOW = 99
SEEDS = (0, 1, 2)
ENDPOINT = 'antiparasitic_activity'
sys.path[:0] = [str(PLATFORM), str(PV1)]

from model_residue_graph import PeptidePretrainModel, PeptideWorldEncoder
from schema_and_chem import encode_building_blocks
from train_f19 import classifier, fit, metrics


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_benchmark():
    reference = json.loads((REFERENCE / 'report.json').read_text(encoding='utf-8'))
    for name in ('bundle.json', 'splits.json', 'predictions.csv'):
        if digest(REFERENCE / name) != reference['files'][name]:
            raise ValueError(f'Unexpected F04 reference digest for {name}')
    bundle = json.loads((REFERENCE / 'bundle.json').read_text(encoding='utf-8'))
    splits = {k: np.array(v) for k, v in json.loads((REFERENCE / 'splits.json').read_text()).items()}
    sequences = [entry['sequence'] for entry in bundle['peptides']]
    labels_by_id = {obs['experiment_id']: int(obs['measurement']['normalized']['value'])
                    for obs in bundle['observations']}
    labels = np.array([labels_by_id[entry['peptide_id']] for entry in bundle['peptides']])
    with (REFERENCE / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
        reference_rows = list(csv.DictReader(stream))
    if [int(row['dataset_row']) for row in reference_rows] != splits['test'].tolist():
        raise ValueError('F04 test indices differ from saved predictions')
    if [int(row['benchmark_label']) for row in reference_rows] != labels[splits['test']].tolist():
        raise ValueError('F04 test labels differ from saved predictions')
    reference_scores = np.array([float(row['score']) for row in reference_rows])
    return sequences, labels, splits, reference_scores, reference


@torch.inference_mode()
def embed(sequences, checkpoint):
    # The original checkpoint stores NumPy normalization arrays alongside its tensors.
    with torch.serialization.safe_globals([_reconstruct, np.ndarray, np.dtype,
                                           type(np.dtype('float32')), type(np.dtype('float64'))]):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = PeptidePretrainModel(PeptideWorldEncoder(), vocab_size=28, d_chem=12, n_free_phys=16)
    model.load_state_dict(state['model_state'], strict=True)
    model.eval().requires_grad_(False)
    windows = [(i, seq[start:start + WINDOW]) for i, seq in enumerate(sequences)
               for start in range(0, len(seq), WINDOW)]
    windows.sort(key=lambda item: len(item[1]))
    features = np.zeros((len(sequences), model.encoder.z_dim), dtype=np.float32)
    for start in range(0, len(windows), 32):
        selected = windows[start:start + 32]
        width = max(len(seq) for _, seq in selected) + 1
        tensors = [encode_building_blocks([{'aa': aa} for aa in seq], [], max_len=width)
                   for _, seq in selected]
        batch = {key: torch.from_numpy(np.stack([item[key] for item in tensors])) for key in tensors[0]}
        for (i, seq), vector in zip(selected, model(batch)['z_p'].numpy(), strict=True):
            features[i] += vector * (len(seq) / len(sequences[i]))
        if start % 512 == 0:
            print(f'PV1 windows encoded {min(start + 32, len(windows))}/{len(windows)}', flush=True)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite PV1 embeddings')
    return torch.from_numpy(features), state.get('epoch')


def paired_intervals(y, pv1, esm):
    rng = np.random.default_rng(20261207)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    deltas = []
    for _ in range(2000):
        sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        deltas.append([metric(y[sample], pv1[sample]) - metric(y[sample], esm[sample])
                       for metric in (roc_auc_score, average_precision_score)])
    lo, hi = np.quantile(deltas, (0.025, 0.975), axis=0)
    return {name: [float(a), float(b)] for name, a, b in zip(('auroc', 'average_precision'), lo, hi, strict=True)}


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    sequences, labels, splits, reference_scores, reference = read_benchmark()
    checkpoint = PV1 / 'checkpoints' / 'p_encoder_best.pt'
    features, checkpoint_epoch = embed(sequences, checkpoint)
    train, val, test = (torch.as_tensor(splits[split]) for split in ('train', 'val', 'test'))
    mean = features[train].mean(0)
    std = features[train].std(0, unbiased=False).clamp_min(1e-6)
    features = (features - mean) / std
    target = torch.as_tensor(labels, dtype=torch.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.pv1-f04-', dir=out.parent) as staging:
        stage = Path(staging) / 'run'
        stage.mkdir()
        models = []
        seed_scores = []
        for seed in SEEDS:
            loss, epoch, state = fit(features, target, train, val, seed)
            file = stage / f'seed{seed}.safetensors'
            save_file(state, file)
            head = classifier(features.shape[1]).eval()
            head.load_state_dict(load_file(file), strict=True)
            with torch.inference_mode():
                seed_scores.append(head(features[test]).sigmoid().numpy())
            models.append({'seed': seed, 'epoch': epoch, 'val_bce': loss, 'file': file.name, 'sha256': digest(file)})
            print(f'Seed {seed}, selected epoch {epoch}, validation BCE {loss:.4f}', flush=True)
        score = np.mean(seed_scores, axis=0)
        np.savez(stage / 'scaler.npz', mean=mean.numpy(), std=std.numpy())
        y = labels[splits['test']]
        lengths = np.array(list(map(len, sequences)))
        short = lengths[splits['test']] <= WINDOW
        if not np.isfinite(score).all():
            raise ValueError('Nonfinite predictions')
        with (stage / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['dataset_row', 'benchmark_label', 'length', 'pv1_score', 'esm2_score'])
            writer.writerows(zip(splits['test'], y, lengths[splits['test']], score, reference_scores, strict=True))
        comparison = {name: {'pv1': metrics(y[selection], score[selection]), 'esm2': metrics(y[selection], reference_scores[selection])}
                      for name, selection in [('all_test', slice(None)), ('at_most_99_residues', short)]}
        registered = reference['endpoints'][ENDPOINT]['all_test']
        if any(not np.isclose(value, comparison['all_test']['esm2'][name]) for name, value in registered.items()):
            raise ValueError('Reference F04 metrics failed replay')
        report = {
            'endpoint': ENDPOINT, 'encoder': 'Frozen PV1 PeptideWorldEncoder',
            'encoder_checkpoint': str(checkpoint), 'encoder_sha256': digest(checkpoint),
            'encoder_epoch': checkpoint_epoch, 'readout': '256 -> 32 tanh -> 1 logit',
            'reference': str(REFERENCE), 'reference_files': reference['files'],
            'splits': {name: {'n': len(indices), 'positives': int(labels[indices].sum()),
                              'longer_than_99': int(np.sum(lengths[indices] > WINDOW))} for name, indices in splits.items()},
            'sequence_handling': 'Canonical linear sequence; contiguous windows of up to 99 aa, pooled by residue count.',
            'pretraining_overlap_with_f04_test': 'Unverified. PV1 pretraining was split-guarded for QMAP, not F04.',
            'calibrated': False, 'models': models, 'comparison': comparison,
            'paired_bootstrap_ci95_pv1_minus_esm2': paired_intervals(y, score, reference_scores),
            'scaler_sha256': digest(stage / 'scaler.npz'), 'predictions_sha256': digest(stage / 'predictions.csv'),
        }
        (stage / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        stage.rename(out)
    print(json.dumps(comparison), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
