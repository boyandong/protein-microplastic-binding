"""Train two F19 endpoints on the author's AnOxPePred p70 benchmark folds."""
import argparse
import csv
from hashlib import sha1
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from train_f24 import digest, SEEDS

SOURCE = "https://github.com/TobiasHeOl/AnOxPePred/blob/master/Data/03_p70_AO_db.csv"
BLOB_SHA = "5c8902044531fcd27f2ced7837f93d57110c56fd"
ENDPOINTS = {"FRS": "free_radical_scavenging_class", "Chelator": "metal_chelation_class"}


def read_rows(path):
    raw = path.read_bytes()
    blob = f"blob {len(raw)}".encode() + bytes(1) + raw
    if sha1(blob).hexdigest() != BLOB_SHA:
        raise ValueError("Expected the exact upstream AnOxPePred p70 CSV blob")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1404 or len({r["Sequence"] for r in rows}) != len(rows):
        raise ValueError("Missing records or duplicate sequences")
    for row in rows:
        if (not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", row["Sequence"])
                or row["partition"] not in "01234" or len(row["partition"]) != 1
                or any(row[e] not in {"0", "1"} for e in ENDPOINTS)):
            raise ValueError("Unexpected benchmark record")
    return rows


def encode(encoder_dir, rows):
    from psbinder.ranking import Scorer

    scorer = Scorer(encoder_dir, "cpu")
    batches = []
    sequences = [r["Sequence"] for r in rows]
    with torch.inference_mode():
        for start in range(0, len(sequences), 64):
            selected = sequences[start:start + 64]
            tokens = scorer.tokenizer(selected, padding=True, return_tensors="pt",
                                      return_special_tokens_mask=True)
            special = tokens.pop("special_tokens_mask").bool()
            mask = tokens["attention_mask"].bool() & ~special
            lengths = mask.sum(1, keepdim=True)
            if lengths.flatten().tolist() != list(map(len, selected)):
                raise ValueError("Token count mismatch")
            hidden = scorer.encoder(**tokens).last_hidden_state
            batches.append(((hidden * mask.unsqueeze(-1)).sum(1) / lengths).numpy())
    x = np.concatenate(batches)
    if x.shape != (len(rows), 480) or not np.isfinite(x).all():
        raise ValueError("Invalid encoder features")
    return torch.from_numpy(x), scorer.metadata


def classifier(width):
    return nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1), nn.Flatten(0))


def fit(x, y, train, val, seed):
    torch.manual_seed(seed)
    model = classifier(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    objective = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    for epoch in range(1, 41):
        model.train()
        for batch in train[torch.randperm(len(train))].split(64):
            loss = objective(model(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss = objective(model(x[val]), y[val]).item()
        if loss < best_loss:
            best_loss, chosen_epoch = loss, epoch
            checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if not np.isfinite(best_loss):
        raise ValueError("No valid checkpoint")
    return best_loss, chosen_epoch, checkpoint


def metrics(y, score):
    both = len(np.unique(y)) == 2
    return {"n": len(y), "positives": int(y.sum()),
            "auroc": float(roc_auc_score(y, score)) if both else None,
            "average_precision": float(average_precision_score(y, score)) if both else None,
            "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, score >= 0.5)) if both else None}


def run(args):
    rows = read_rows(args.data)
    x, encoder = encode(args.encoder_dir, rows)
    torch.use_deterministic_algorithms(True)
    folds = np.asarray([int(r["partition"]) for r in rows])
    train, val, test = (np.flatnonzero(mask) for mask in (folds < 3, folds == 3, folds == 4))
    mean, std = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    np.savez(temp / "scaler.npz", mean=mean.numpy(), std=std.numpy())
    report = {"module": "F19", "dataset_id": "anoxpepred/p70", "source": SOURCE,
              "git_blob_sha1": BLOB_SHA, "dataset_sha256": digest(args.data),
              "scope": "research benchmark baseline; does not reproduce the PepBenchmark release",
              "negative_provenance": "500 generated random negative rows; other labels are source annotations",
              "split_sizes": dict(train=len(train), val=len(val), test=len(test)),
              "partition": {"train": [0,1,2], "val": [3], "test": [4]},
              "independent_source_holdout": False, "calibrated": False,
              "encoder": encoder, "endpoints": {}}
    sourced = np.asarray([rows[i]["Source"].strip() != "-" for i in test])
    shared_sources = ({rows[i]["Source"].strip().lower() for i in test if rows[i]["Source"].strip() != "-"}
                      & {rows[i]["Source"].strip().lower() for i in np.concatenate((train,val))
                         if rows[i]["Source"].strip() != "-"})
    report["shared_source_references_with_test"] = len(shared_sources)
    tests = {}
    for column, endpoint in ENDPOINTS.items():
        y = torch.tensor([float(r[column]) for r in rows])
        models, scores = [], []
        for seed in SEEDS:
            loss, epoch, state = fit(x, y, torch.as_tensor(train), torch.as_tensor(val), seed)
            filename = f"{column}_seed{seed}.safetensors"
            save_file(state, temp / filename)
            model = classifier(x.shape[1]).eval()
            model.load_state_dict(load_file(temp / filename))
            with torch.inference_mode():
                scores.append(model(x[test]).sigmoid().numpy())
            models.append({"seed": seed, "epoch": epoch, "val_bce": loss, "file": filename,
                           "sha256": digest(temp / filename)})
            print(f"{column} seed {seed} checkpoint {epoch}", flush=True)
        score = np.mean(scores, axis=0)
        target = y[test].numpy()
        tests[column] = (target, score)
        report["endpoints"][endpoint] = {"models": models, "all_test": metrics(target, score),
                                        "source_annotated_test": metrics(target[sourced], score[sourced])}
    with (temp / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["upstream_row", "label_provenance", "FRS_label", "FRS_score",
                         "Chelator_label", "Chelator_score"])
        for j, i in enumerate(test):
            writer.writerow([i, "source_annotation" if sourced[j] else "generated_negative",
                             *(float(values[j]) for pair in tests.values() for values in pair)])
    report["scaler_sha256"] = digest(temp / "scaler.npz")
    report["predictions_sha256"] = digest(temp / "predictions.csv")
    report["trainer_sha256"] = digest(Path(__file__))
    (temp / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.rename(args.out)
    print(json.dumps({key: entry["all_test"] for key, entry in report["endpoints"].items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "encoder-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
