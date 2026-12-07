"""Train a registered sequence-only benchmark on pinned source workbooks."""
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

from train_f09 import components, write_json
from train_f19 import classifier, encode, fit, metrics
from train_f24 import SEEDS, digest

ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT / "unidl_workbooks.json").read_text(encoding="utf-8"))
CANONICAL = re.compile("[ACDEFGHIKLMNPQRSTVWY]+")


def read_source(path, spec, split):
    raw = path.read_bytes()
    if sha1(f"blob {len(raw)}".encode() + bytes(1) + raw).hexdigest() != spec["sha"]:
        raise ValueError(f"Unexpected Git blob: {path.name}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book.active.values)
    finally:
        book.close()
    if tuple(str(x).strip().lower() for x in rows[0]) != ("sequence", "label"):
        raise ValueError(f"Unexpected source headers in {path.name}")
    retained = {}
    conflicting = set()
    count = Counter()
    for line, (sequence, label) in enumerate(rows[1:], 2):
        if sequence is None and label is None:
            continue
        count["source_rows"] += 1
        if not isinstance(sequence, str) or not CANONICAL.fullmatch(sequence) or len(sequence) > 150:
            count["unsupported_sequences"] += 1
            continue
        if label not in (0, 1):
            raise ValueError(f"Unexpected binary label at {path.name}:{line}")
        if sequence in retained:
            count["repeated_rows"] += 1
            if retained[sequence]["label"] != label:
                conflicting.add(sequence)
        else:
            retained[sequence] = {"Sequence": sequence, "label": int(label),
                                  "line": line, "source": split}
    count["conflicting_identities"] = len(conflicting)
    return [row for seq, row in retained.items() if seq not in conflicting], dict(count)


def prepare(data, module, task):
    decoded = {}
    audit = {}
    sources = []
    for split, spec in task["files"].items():
        path = data / f"{module}_{split}.xlsx"
        decoded[split], audit[split] = read_source(path, spec, split)
        sources.append({"source_id": split, "source_type": "benchmark_release",
                        "citation": f"UniDL4BioPep {task['slug']} {split} workbook",
                        "url": spec["url"], "version": spec["sha"], "artifact_sha256": digest(path)})
    test = decoded["test"]
    test_sequences = {r["Sequence"] for r in test}
    training = [r for r in decoded["train"] if r["Sequence"] not in test_sequences]
    audit["exact_test_overlap_removed"] = len(decoded["train"]) - len(training)
    joint = test + training
    groups = components(joint)
    test_groups = set(groups[:len(test)])
    keep = [i for i in range(len(test), len(joint)) if groups[i] not in test_groups]
    audit["near_test_component_rows_removed"] = len(training) - len(keep)
    pool = [joint[i] for i in keep]
    pool_groups = np.array([groups[i] for i in keep])
    labels = np.array([row["label"] for row in pool])
    train, val = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
                      .split(np.zeros(len(labels)), labels, pool_groups))
    splits = {"train": train + len(test), "val": val + len(test), "test": np.arange(len(test))}
    rows = test + pool
    if set(pool_groups[train]) & set(pool_groups[val]):
        raise ValueError("Near-sequence groups cross train and validation")
    if any(len({rows[i]["label"] for i in ids}) != 2 for ids in splits.values()):
        raise ValueError("A partition has only one class")
    return rows, splits, audit, sources


def normalize(rows, module, task, sources):
    from jsonschema import Draft202012Validator
    dataset = "unidl4biopep/" + task["slug"]
    version = "train-" + task["files"]["train"]["sha"][:12] + "-test-" + task["files"]["test"]["sha"][:12]
    endpoint = task["endpoint"]
    bundle = {"schema_version": "1.0.0", "peptides": [], "targets": [], "experiments": [],
              "observations": [], "sources": sources,
              "datasets": [{"dataset_id": dataset, "version": version, "source_id": "train",
                            "data_kind": "processed_benchmark",
                            "label_definitions": [{"endpoint": endpoint, "task_type": "binary_classification",
                                                   "definition": "Upstream benchmark label. Negatives are source labels with unverified assay-level provenance."}]}]}
    for i, row in enumerate(rows):
        rid = f"{module.lower()}_{i}"
        seq, split, label = row["Sequence"], row["source"], str(row["label"])
        line = str(row["line"])
        bundle["peptides"].append({"peptide_id": rid, "representation": "canonical_linear",
                                   "sequence": seq, "length": len(seq), "topology": "linear",
                                   "identity_resolution": "partial"})
        bundle["experiments"].append({"experiment_id": rid, "origin": "benchmark_assay_unspecified",
                                      "source_id": split, "source_record_id": line,
                                      "method_missing_reason": "not_reported", "conditions": [],
                                      "participants": [{"role": "index_peptide", "peptide_id": rid}]})
        bundle["observations"].append({"observation_id": rid, "experiment_id": rid, "dataset_id": dataset,
                                       "dataset_version": version, "module_id": module, "endpoint": endpoint,
                                       "measurement": {"raw": {"text": label},
                                                       "normalized": {"kind": "categorical", "value": label},
                                                       "specificity": "benchmark_aggregated"},
                                       "evidence": {"type": "benchmark_curated", "source_id": split,
                                                    "source_record_id": line,
                                                    "label_status": "positive" if row["label"] else "negative"}})
    schema = json.loads((ROOT/"unified_schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    # Preserve whole-array constraints and check each record exactly once.
    # IDs and sequence uniqueness are guaranteed by construction and source deduplication.
    names = ("peptides", "experiments", "observations")
    for start in range(0, len(rows), 128):
        validator.validate({**bundle, **{n: bundle[n][start:start+128] for n in names}})
    return bundle, dataset


def run(args):
    task = TASKS[args.module]
    rows, splits, audit, sources = prepare(args.data_dir, args.module, task)
    bundle, dataset = normalize(rows, args.module, task, sources)
    assert sum(len(x) for x in splits.values()) == len(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    write_json(stage/"bundle.json", bundle)
    write_json(stage/"splits.json", {k:v.tolist() for k,v in splits.items()})
    print(json.dumps({"module": args.module, "phase": "encoding", "split_sizes": {k:len(v) for k,v in splits.items()},
                      "audit": audit}), flush=True)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["Sequence"]))
    x, encoder = encode(args.encoder_dir, [rows[i] for i in order])
    x = x[np.argsort(order)]
    torch.use_deterministic_algorithms(True)
    train, val, test = (torch.as_tensor(splits[k]) for k in ("train","val","test"))
    y = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    mean, std = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-6)
    x = (x-mean)/std
    np.savez(stage/"scaler.npz", mean=mean.numpy(), std=std.numpy())
    models = []
    for seed in SEEDS:
        loss, epoch, state = fit(x, y, train, val, seed)
        filename = f"seed{seed}.safetensors"
        save_file(state, stage/filename)
        models.append({"seed": seed, "epoch": epoch, "val_bce": loss,
                       "file": filename, "sha256": digest(stage/filename)})
        print(f"{args.module} seed {seed} checkpoint {epoch}", flush=True)
    per_seed = []
    for model in models:
        head = classifier(480).eval()
        head.load_state_dict(load_file(stage/model["file"]))
        with torch.inference_mode():
            per_seed.append(head(x[test]).sigmoid().numpy())
    score = np.mean(per_seed, axis=0)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite held-out predictions")
    with (stage/"predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_row", "benchmark_label", "score"])
        writer.writerows((int(i), int(y[i]), float(p)) for i,p in zip(test,score,strict=True))
    files = {n:digest(stage/n) for n in ("bundle.json","splits.json","scaler.npz","predictions.csv")}
    train_lengths = [len(rows[i]["Sequence"]) for i in train]
    lengths = [min(train_lengths), max(train_lengths)]
    stats = metrics(y[test].numpy(), score)
    report = {"module": args.module, "dataset_id": dataset, "source": task["files"]["train"]["url"],
              "source_artifacts": sources, "training_length": lengths, "split_audit": audit,
              "split_sizes": {k:len(v) for k,v in splits.items()}, "encoder": encoder,
              "split_rule": "Keep unique canonical source test rows; isolate equal-length Hamming-one components at lengths >= 5",
              "independent_source_holdout": False, "calibrated": False, "files": files,
              "scaler_sha256": files["scaler.npz"], "trainer_sha256": digest(Path(__file__)),
              "endpoints": {task["endpoint"]: {"models": models, "all_test": stats}}}
    write_json(stage/"report.json", report)
    stage.rename(args.out)
    print(json.dumps({"module": args.module, "test": stats}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=TASKS, required=True)
    for name in ("data-dir", "encoder-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
