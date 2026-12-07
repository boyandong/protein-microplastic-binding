"""Import and train the ACE high/low-activity classification benchmark."""
import argparse
from collections import Counter
import csv
from hashlib import sha1
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from openpyxl import load_workbook
from safetensors.torch import save_file, load_file
from sklearn.model_selection import StratifiedGroupKFold
import torch

from train_f19 import classifier, encode, fit, metrics
from train_f24 import digest, SEEDS

BLOB_SHA = "638a910f96044777d90e1a81c69aa6388d2daf40"
SOURCE = "https://github.com/dzjxzyd/pLM4ACE/blob/main/Orignal%20dataset%20and%20Cleaned%20dataset.xlsx"
DATASET = "plm4ace/cleaned"
ENDPOINT = "ace_inhibitory_activity"


def load(path):
    data = path.read_bytes()
    if sha1(f"blob {len(data)}".encode() + bytes(1) + data).hexdigest() != BLOB_SHA:
        raise ValueError("Expected byte-exact pLM4ACE workbook")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        cleaned = [r[:3] for r in book["After clean"].iter_rows(min_row=2, values_only=True) if r[0]]
        raw = [r[:4] for r in book["Before clean"].iter_rows(min_row=2, values_only=True) if r[0]]
    finally:
        book.close()
    if len(cleaned) != 1020 or len({r[0] for r in cleaned}) != 1020 or len(raw) != 1385:
        raise ValueError("Unexpected ACE record counts")
    rows = []
    for sequence, group, label in cleaned:
        if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence) or label not in (0, 1):
            raise ValueError("Unsupported cleaned ACE benchmark label or sequence")
        rows.append({"Sequence": sequence, "group": group, "raw_label": label, "label": 1 - label})
    if Counter(r["label"] for r in rows) != {1: 394, 0: 626}:
        raise ValueError("Unexpected ACE positive/negative counts")
    return rows, raw


def components(rows):
    parent = list(range(len(rows)))
    signatures = {}
    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for index, row in enumerate(rows):
        sequence = row["Sequence"]
        for position in range(len(sequence)) if len(sequence) >= 5 else ():
            signature = sequence[:position] + "." + sequence[position + 1:]
            if signature in signatures:
                parent[root(index)] = root(signatures[signature])
            else:
                signatures[signature] = index
    return [root(i) for i in range(len(rows))]


def build_bundle(rows, source_hash):
    bundle = {"schema_version": "1.0.0", "peptides": [], "experiments": [], "observations": [],
              "targets": [{"target_id": "ace", "type": "enzyme", "name": "Angiotensin-converting enzyme"}],
              "sources": [{"source_id": "plm4ace", "source_type": "benchmark_release",
                           "citation": "Du et al., pLM4ACE cleaned benchmark", "url": SOURCE,
                           "version": BLOB_SHA, "artifact_sha256": source_hash}],
              "datasets": [{"dataset_id": DATASET, "version": BLOB_SHA, "source_id": "plm4ace",
                            "data_kind": "processed_benchmark",
                            "label_definitions": [{"endpoint": ENDPOINT, "task_type": "binary_classification",
                                                   "definition": "High activity versus low/no activity; raw 0 means high"}]}]}
    for i, row in enumerate(rows):
        rid = f"ace_{i}"
        seq = row["Sequence"]
        bundle["peptides"].append({"peptide_id": rid, "representation": "canonical_linear",
                                   "sequence": seq, "length": len(seq), "topology": "linear",
                                   "identity_resolution": "partial"})
        bundle["experiments"].append({"experiment_id": rid, "origin": "benchmark_assay_unspecified",
                                      "source_id": "plm4ace", "source_record_id": f"After clean:{i+2}",
                                      "method_missing_reason": "not_reported", "conditions": [],
                                      "participants": [{"role": "index_peptide", "peptide_id": rid},
                                                       {"role": "target", "target_id": "ace"}]})
        bundle["observations"].append({"observation_id": rid, "experiment_id": rid, "dataset_id": DATASET,
                                       "dataset_version": BLOB_SHA, "module_id": "F09", "endpoint": ENDPOINT,
                                       "measurement": {"raw": {"text": str(row["raw_label"])},
                                                       "normalized": {"kind": "categorical", "value": str(row["label"])},
                                                       "specificity": "benchmark_aggregated"},
                                       "evidence": {"type": "benchmark_curated", "source_id": "plm4ace",
                                                    "source_record_id": f"After clean:{i+2}",
                                                    "label_status": "positive" if row["label"] else "negative"}})
    return bundle


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n",
                    encoding="utf-8")


def run(args):
    from jsonschema import Draft202012Validator
    rows, raw = load(args.data)
    y = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    groups = np.array(components(rows))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
    folds = [test for _, test in cv.split(np.zeros(len(rows)), y.numpy(), groups)]
    ids = {"train": np.concatenate(folds[2:]), "val": folds[1], "test": folds[0]}
    if len(set(np.concatenate(list(ids.values())))) != len(rows):
        raise ValueError("Incomplete fold assignment")
    if sum(len(set(groups[a])) for a in ids.values()) != len(set(groups)):
        raise ValueError("Near-sequence component leakage")
    bundle = build_bundle(rows, digest(args.data))
    schema = json.loads(Path(__file__).with_name("unified_schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(bundle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    write_json(stage/"bundle.json", bundle)
    write_json(stage/"splits.json", {key: [int(i) for i in value] for key, value in ids.items()})
    with (stage/"source_ic50.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sequence_as_reported", "upstream_group", "IC50_as_reported", "reference_as_reported"])
        writer.writerows(raw)
    x, encoder = encode(args.encoder_dir, rows)
    torch.use_deterministic_algorithms(True)
    train, val, test = (torch.as_tensor(ids[key]) for key in ("train", "val", "test"))
    mean = x[train].mean(0)
    std = x[train].std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std
    np.savez(stage/"scaler.npz", mean=mean.numpy(), std=std.numpy())
    seeds = []
    for seed in SEEDS:
        loss, epoch, state = fit(x, y, train, val, seed)
        filename = f"ace_seed{seed}.safetensors"
        save_file(state, stage/filename)
        seeds.append({"seed": seed, "epoch": epoch, "val_bce": loss, "file": filename,
                      "sha256": digest(stage/filename)})
        print(f"ACE seed {seed} checkpoint {epoch}", flush=True)
    scores = []
    for item in seeds:
        model = classifier(480).eval()
        model.load_state_dict(load_file(stage/item["file"]))
        with torch.inference_mode():
            scores.append(model(x[test]).sigmoid().numpy())
    score = np.mean(scores, axis=0)
    if not np.isfinite(score).all():
        raise ValueError("Invalid model output")
    with (stage/"predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_row", "high_activity_label", "score"])
        writer.writerows((int(i), int(y[i]), float(p)) for i,p in zip(test, score, strict=True))
    lengths = [len(rows[i]["Sequence"]) for i in ids["train"]]
    report = {"module": "F09", "dataset_id": DATASET, "source": SOURCE, "source_blob_sha1": BLOB_SHA,
              "dataset_sha256": digest(args.data), "raw_ic50_records": len(raw),
              "split_sizes": {k: len(v) for k,v in ids.items()},
              "split_rule": "StratifiedGroupKFold seeded 19; connected Hamming-one groups for equal lengths >= 5",
              "independent_source_holdout": False, "calibrated": False,
              "training_length": [min(lengths), max(lengths)], "encoder": encoder,
              "endpoints": {ENDPOINT: {"models": seeds, "all_test": metrics(y[test].numpy(), score)}},
              "files": {name: digest(stage/name) for name in
                        ("bundle.json", "splits.json", "source_ic50.csv", "scaler.npz", "predictions.csv")}}
    report["scaler_sha256"] = report["files"]["scaler.npz"]
    report["trainer_sha256"] = digest(Path(__file__))
    write_json(stage/"report.json", report)
    stage.rename(args.out)
    print(report["endpoints"][ENDPOINT]["all_test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "encoder-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
