"""Fit matched F24 simulation baselines from the archived ESM embedding cache."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
from safetensors.torch import save_file, load_file

MATERIALS = ("PE", "PP", "PS", "PET")
HEADS = ("mlp", "condition_embedding", "film")
SEEDS = (0, 1, 2)
ENCODER_SHA256 = "e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_archive(path, train_size):
    prepared = read_json(path / "prepared.json")
    encoding = read_json(path / "encoding_manifest.json")
    files = {name: digest(path / name) for name in
             ("inputs.json", "prepared.json", "encoding_manifest.json", "mean_ESM.npy")}
    if not (files["inputs.json"] == prepared["inputs_sha256"] == encoding["inputs_sha256"]
            and files["mean_ESM.npy"] == encoding["features_sha256"]
            and encoding["encoder_sha256"] == ENCODER_SHA256
            and encoding["raw_mean_not_standardised"]):
        raise ValueError("Archive integrity or encoder metadata mismatch")
    data = read_json(path / "inputs.json")
    records = data["records"]
    sequences = encoding["sequences"]
    cached = np.load(path / "mean_ESM.npy", allow_pickle=False, mmap_mode="r")
    if cached.shape != (len(sequences), 480) or len(set(sequences)) != len(sequences):
        raise ValueError("Invalid feature index")
    lookup = {seq: i for i, seq in enumerate(sequences)}
    indices = {"train": data["train_indices"][str(train_size)],
               "val": data["split_indices"]["val"], "test": data["split_indices"]["test"]}
    splits = {}
    seen_groups = set()
    seen_sequences = set()
    for split, indexes in indices.items():
        rows = [records[i] for i in indexes]
        groups = {r["group"] for r in rows}
        identities = {r["sequence"] for r in rows}
        if (len(indexes) != len(set(indexes)) or any(r["split"] != split for r in rows)
                or groups & seen_groups or identities & seen_sequences):
            raise ValueError(f"Leaking or invalid archived split: {split}")
        seen_groups.update(groups)
        seen_sequences.update(identities)
        x = cached[[lookup[r["sequence"]] for r in rows]]
        y = np.asarray([r["target"] for r in rows], dtype=np.float32)
        m = np.asarray([MATERIALS.index(r["material"]) for r in rows], dtype=np.int64)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or len(set(m)) != 4:
            raise ValueError(f"Invalid features, targets or material coverage: {split}")
        splits[split] = (x, m, y, rows)
    return splits, files


class Head(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.projection = nn.Sequential(nn.Linear(480, 32), nn.Tanh())
        if name in ("condition_embedding", "film"):
            self.material = nn.Embedding(len(MATERIALS), 16)
        if name == "film":
            self.modulate = nn.Linear(16, 64)
        width = 48 if name == "condition_embedding" else 32
        self.readout = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, features, material):
        state = self.projection(features)
        if self.name == "condition_embedding":
            state = torch.cat((state, self.material(material)), dim=1)
        elif self.name == "film":
            gamma, beta = self.modulate(self.material(material)).chunk(2, dim=1)
            state = state * (1 + gamma.tanh()) + beta
        return self.readout(state).squeeze(1)


def fit(name, seed, train, val, epochs):
    torch.manual_seed(seed)
    head = Head(name)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    best = None
    x, m, y = train
    for epoch in range(1, epochs + 1):
        head.train()
        for indices in torch.randperm(len(y)).split(128):
            error = nn.functional.mse_loss(head(x[indices], m[indices]), y[indices])
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            vx, vm, vy = val
            loss = nn.functional.mse_loss(head(vx, vm), vy).item()
        if not np.isfinite(loss):
            raise ValueError("Validation loss is non-finite")
        if best is None or loss < best[0]:
            best = (loss, epoch, {k: v.detach().clone() for k, v in head.state_dict().items()})
    return best


def metrics(y, pred, material):
    result = {}
    for index, name in enumerate(MATERIALS):
        mask = material == index
        a, b = y[mask], pred[mask]
        rho = spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else None
        result[name] = {"n": len(a), "mae": float(np.abs(a-b).mean()),
                        "rmse": float(np.sqrt(np.square(a-b).mean())),
                        "spearman": float(rho) if rho is not None else None}
    correlations = [r["spearman"] for r in result.values()]
    return {"per_material": result,
            "macro_spearman": float(np.mean(correlations)) if None not in correlations else None}


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    splits, source_files = load_archive(args.archive, args.train_size)
    x, _, y, _ = splits["train"]
    x_mean, x_std = x.mean(0), x.std(0)
    x_std[x_std < 1e-8] = 1
    y_mean, y_std = float(y.mean()), float(y.std())
    if y_std < 1e-8:
        raise ValueError("Constant training target")
    tensors = {}
    for key, (features, material, target, _) in splits.items():
        tensors[key] = (torch.from_numpy((features-x_mean)/x_std), torch.from_numpy(material),
                        torch.from_numpy((target-y_mean)/y_std))
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    np.savez(stage / "scaler.npz", x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std)
    models = []
    for name in HEADS:
        for seed in SEEDS:
            val_loss, epoch, state = fit(name, seed, tensors["train"], tensors["val"], args.epochs)
            file = stage / f"{name}_seed{seed}.safetensors"
            save_file(state, file)
            models.append({"head": name, "seed": seed, "epoch": epoch, "val_mse_scaled": val_loss,
                           "file": file.name, "sha256": digest(file),
                           "parameters": sum(v.numel() for v in state.values())})
            print(f"{name} seed {seed}: fitted through validation checkpoint {epoch}", flush=True)
    tx, tm, _ = tensors["test"]
    _, material, test_y, rows = splits["test"]
    predictions = {}
    for model in models:
        head = Head(model["head"]).eval()
        head.load_state_dict(load_file(stage / model["file"]))
        with torch.inference_mode():
            pred = head(tx, tm).numpy() * y_std + y_mean
        if not np.isfinite(pred).all():
            raise ValueError("Saved checkpoint produced invalid predictions")
        predictions[f"{model['head']}_seed{model['seed']}"] = pred
        model["test_metrics"] = metrics(test_y, pred, material)
    ensemble = {name: np.mean([predictions[f"{name}_seed{s}"] for s in SEEDS], axis=0) for name in HEADS}
    predictions.update(ensemble)
    with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "material", "simulation_target", *predictions])
        for i, row in enumerate(rows):
            writer.writerow([row["id"], row["material"], float(test_y[i]),
                             *(float(values[i]) for values in predictions.values())])
    report = {"module": "F24", "endpoint": "adsorption_simulation_score",
              "scope": "engineering benchmark on previously evaluated simulation partitions",
              "independent_scientific_validation": False, "experimental_adsorption_validated": False,
              "archive_files_sha256": source_files,
              "encoder": "ESM-2 35M", "encoder_revision": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
              "features": "cached raw residue mean; 480 dimensions",
              "split_sizes": {key: len(values[2]) for key, values in splits.items()},
              "training": {"epochs": args.epochs, "batch_size": 128, "learning_rate": 0.001,
                           "optimizer": "AdamW", "selection": "minimum validation MSE",
                           "torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu"},
              "models": models, "ensemble": {name: metrics(test_y, values, material)
                                             for name, values in ensemble.items()},
              "scaler_sha256": digest(stage / "scaler.npz"),
              "predictions_sha256": digest(stage / "predictions.csv"),
              "trainer_sha256": digest(Path(__file__))}
    (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    stage.rename(args.out)
    print(json.dumps({name: result["macro_spearman"] for name, result in report["ensemble"].items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-size", type=int, choices=(1000, 10000, 100000), default=10000)
    parser.add_argument("--epochs", type=int, default=30)
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error("--epochs must be positive")
    run(options)
