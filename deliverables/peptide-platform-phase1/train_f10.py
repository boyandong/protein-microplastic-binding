"""Train F10 using the UniDL4BioPep DPP-IV holdout after split leakage checks."""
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
from safetensors.torch import load_file, save_file
from sklearn.model_selection import StratifiedGroupKFold
import torch

from train_f09 import components, write_json
from train_f19 import classifier, encode, fit, metrics
from train_f24 import SEEDS, digest

DATASET = "unidl4biopep/dppiv"
ENDPOINT = "dppiv_inhibitory_activity"
SOURCE = "https://github.com/dzjxzyd/UniDL4BioPep/tree/main/2.%20DPPIV%20inhibitory%20activity"
BLOBS = {"train": "21a06768c6db4a355b2202be886c96144fb9a72f",
         "test": "a6f5dab679a6dacfa85bf1f177ccd05ca345beb5"}
VERSION = "2024-11"


def read(path, partition):
    raw = path.read_bytes()
    if sha1(f"blob {len(raw)}".encode() + bytes(1) + raw).hexdigest() != BLOBS[partition]:
        raise ValueError("Unexpected DPP-IV workbook blob")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        records = list(book.active.values)
    finally:
        book.close()
    minimum = 532 if partition == "train" else 133
    if records[0] != ("sequence", "label") or Counter(r[1] for r in records[1:]) != {0: minimum, 1: minimum}:
        raise ValueError("Unexpected DPP-IV labels")
    return [{"Sequence": seq, "label": int(label), "source": partition, "line": i}
            for i, (seq, label) in enumerate(records[1:], start=2)
            if re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", seq)]


def prepare(args):
    train_raw, test = read(args.train, "train"), read(args.test, "test")
    if len(train_raw) != 1064 or len(test) != 266 or len({r["Sequence"] for r in test}) != 266:
        raise ValueError("Unexpected sequence count")
    classes = {}
    for row in train_raw:
        classes.setdefault(row["Sequence"], set()).add(row["label"])
    conflicts = {seq for seq, values in classes.items() if len(values) > 1}
    train_unique = {r["Sequence"]: r for r in reversed(train_raw) if r["Sequence"] not in conflicts}
    test_sequences = {r["Sequence"] for r in test}
    exact_overlap = len(set(train_unique) & test_sequences)
    train_unique = [r for r in train_unique.values() if r["Sequence"] not in test_sequences]
    joint = test + train_unique
    groups = components(joint)
    test_groups = set(groups[:len(test)])
    keep = [i for i in range(len(test), len(joint)) if groups[i] not in test_groups]
    rows = test + [joint[i] for i in keep]
    pool_groups = np.array([groups[i] for i in keep])
    labels = np.array([joint[i]["label"] for i in keep])
    train, val = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
                      .split(np.zeros(len(labels)), labels, pool_groups))
    assert not set(pool_groups[train]) & set(pool_groups[val])
    splits = {"train": train + len(test), "val": val + len(test), "test": np.arange(len(test))}
    audit = {"exact_test_overlap_removed": exact_overlap,
             "near_test_component_rows_removed": len(train_unique)-len(keep),
             "training_sequences_with_conflicting_labels_removed": len(conflicts),
             "official_test_rows_retained": len(test)}
    return rows, splits, audit


def bundle_for(rows, sources):
    bundle = {"schema_version": "1.0.0", "peptides": [], "experiments": [], "observations": [],
              "targets": [{"target_id": "dppiv", "type": "enzyme", "name": "Dipeptidyl peptidase IV"}],
              "sources": [{"source_id": f"dppiv_{part}", "source_type": "benchmark_release",
                           "citation": f"UniDL4BioPep DPP-IV {part} workbook", "url": SOURCE,
                           "version": BLOBS[part], "artifact_sha256": value} for part, value in sources.items()],
              "datasets": [{"dataset_id": DATASET, "version": VERSION, "source_id": "dppiv_train",
                            "data_kind": "processed_benchmark",
                            "label_definitions": [{"endpoint": ENDPOINT, "task_type": "binary_classification",
                                                   "definition": "Source benchmark inhibitor label"}]}]}
    for i, row in enumerate(rows):
        rid = f"dppiv_{i}"
        source = "dppiv_" + row["source"]
        line = str(row["line"])
        seq = row["Sequence"]
        label = str(row["label"])
        bundle["peptides"].append({"peptide_id": rid, "representation": "canonical_linear",
                                   "sequence": seq, "length": len(seq), "topology": "linear",
                                   "identity_resolution": "partial"})
        bundle["experiments"].append({"experiment_id": rid, "origin": "benchmark_assay_unspecified",
                                      "source_id": source, "source_record_id": line,
                                      "method_missing_reason": "not_reported", "conditions": [],
                                      "participants": [{"role": "index_peptide", "peptide_id": rid},
                                                       {"role": "target", "target_id": "dppiv"}]})
        bundle["observations"].append({"observation_id": rid, "experiment_id": rid, "dataset_id": DATASET,
                                       "dataset_version": VERSION, "module_id": "F10", "endpoint": ENDPOINT,
                                       "measurement": {"raw": {"text": label},
                                                       "normalized": {"kind": "categorical", "value": label},
                                                       "specificity": "benchmark_aggregated"},
                                       "evidence": {"type": "benchmark_curated", "source_id": source,
                                                    "source_record_id": line,
                                                    "label_status": "positive" if row["label"] else "negative"}})
    return bundle


def run(args):
    from jsonschema import Draft202012Validator
    rows, splits, audit = prepare(args)
    hashes = {"train": digest(args.train), "test": digest(args.test)}
    bundle = bundle_for(rows, hashes)
    schema = json.loads(Path(__file__).with_name("unified_schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(bundle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    write_json(stage/"bundle.json", bundle)
    write_json(stage/"splits.json", {key: value.tolist() for key,value in splits.items()})
    x, encoder = encode(args.encoder_dir, rows)
    torch.use_deterministic_algorithms(True)
    train, val, test = (torch.from_numpy(splits[key]) for key in ("train","val","test"))
    y = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    mean, std = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-6)
    x = (x-mean)/std
    np.savez(stage/"scaler.npz", mean=mean.numpy(), std=std.numpy())
    models = []
    for seed in SEEDS:
        loss, epoch, state = fit(x,y,train,val,seed)
        filename = f"dppiv_seed{seed}.safetensors"
        save_file(state, stage/filename)
        models.append({"seed": seed, "epoch": epoch, "val_bce": loss,
                       "file": filename, "sha256": digest(stage/filename)})
        print(f"DPP-IV seed {seed} checkpoint {epoch}", flush=True)
    predictions = []
    for model in models:
        head = classifier(480).eval()
        head.load_state_dict(load_file(stage/model["file"]))
        with torch.inference_mode():
            predictions.append(head(x[test]).sigmoid().numpy())
    score = np.mean(predictions, axis=0)
    if not np.isfinite(score).all():
        raise ValueError("Invalid model output")
    with (stage/"predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_row","inhibitor_label","score"])
        writer.writerows((int(i),int(y[i]),float(p)) for i,p in zip(test,score,strict=True))
    files = {n:digest(stage/n) for n in ("bundle.json","splits.json","scaler.npz","predictions.csv")}
    lengths = [len(rows[i]["Sequence"]) for i in train]
    result = metrics(y[test].numpy(),score)
    report = {"module":"F10","dataset_id":DATASET,"source":SOURCE,"source_blob_sha1":BLOBS,
              "dataset_sha256":hashes,"split_sizes":{key:len(value) for key,value in splits.items()},
              "split_audit":audit,"split_rule":"Original test; exact and equal-length Hamming-one component isolation for length >= 5",
              "independent_source_holdout":False,"calibrated":False,
              "training_length":[min(lengths),max(lengths)],"encoder":encoder,
              "endpoints":{ENDPOINT:{"models":models,"all_test":result}},"files":files,
              "scaler_sha256":files["scaler.npz"],"trainer_sha256":digest(Path(__file__))}
    write_json(stage/"report.json",report)
    stage.rename(args.out)
    print(json.dumps({"audit":audit,"test":result}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train","test","encoder-dir","out"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(parser.parse_args())
