"""Train a research ACE IC50 regressor using the pLM4ACE source workbook."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import tempfile

from jsonschema import Draft202012Validator
import numpy as np
from safetensors.torch import load_file, save_file
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
import torch

from train_f09 import BLOB_SHA, build_bundle, components, load, write_json
from train_f19 import encode
from train_f24 import Head, SEEDS, digest, fit

DATASET = "plm4ace/ic50"
ENDPOINT = "IC50"


def records(path):
    _, source = load(path)
    rows = []
    for index, (sequence, _, value, reference) in enumerate(source, start=2):
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"Missing reference in workbook row {index}")
        if value == "No activity":
            numeric = None
        elif isinstance(value, (float, int)) and math.isfinite(value) and value > 0:
            numeric = float(value)
        else:
            raise ValueError(f"Unsupported IC50 in workbook row {index}")
        rows.append({"Sequence": sequence, "index": index, "reference": reference,
                     "raw_label": str(value), "label": None, "value": numeric})
    return rows


def split_rows(rows, y):
    groups = components(rows)
    parent = {group: group for group in groups}

    def root(group):
        while parent[group] != group:
            group = parent[group]
        return group

    references, sequences = {}, {}
    for group, row in zip(groups, rows, strict=True):
        reference = " ".join(row["reference"].split()).casefold()
        parent[root(group)] = root(references.setdefault(reference, group))
        parent[root(group)] = root(sequences.setdefault(row["Sequence"], group))
    groups = np.array([root(group) for group in groups])
    bins = np.digitize(y, [-1, 0, 1, 2, 3])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
    folds = [test for _, test in cv.split(np.zeros(len(rows)), bins, groups)]
    splits = {"train": np.concatenate(folds[2:]), "val": folds[1], "test": folds[0]}
    if any(len(indices) < 2 for indices in splits.values()):
        raise ValueError("Empty or unusable split")
    if len(set(np.concatenate(list(splits.values())))) != len(rows):
        raise ValueError("Incomplete fold assignment")
    if sum(len(set(groups[indices])) for indices in splits.values()) != len(set(groups)):
        raise ValueError("Sequence or reference leakage")
    return splits, groups


def build_ic50_bundle(rows, source_hash):
    canonical = [row for row in rows if re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", row["Sequence"])]
    bundle = build_bundle(canonical, source_hash)
    bundle["sources"][0]["citation"] = "Du et al., pLM4ACE workbook, Before clean"
    bundle["datasets"][0].update(dataset_id=DATASET, label_definitions=[{
        "endpoint": ENDPOINT, "task_type": "regression",
        "definition": "Literature-curated ACE IC50 in micromolar. No activity has no reported numeric bound.",
    }])
    for row, experiment, observation in zip(canonical, bundle["experiments"], bundle["observations"], strict=True):
        record = f"Before clean:{row['index']}"
        experiment["source_record_id"] = record
        measurement = observation["measurement"]
        if row["value"] is None:
            measurement["normalized"] = {"kind": "missing", "reason": "not_reported"}
        else:
            measurement["raw"].update(unit="umol/L")
            measurement["normalized"] = {"kind": "numeric", "relation": "=", "value": row["value"],
                                         "unit": "umol/L", "scale": "linear"}
        observation.update(dataset_id=DATASET, endpoint=ENDPOINT)
        observation["evidence"].update(source_record_id=record, label_status="not_applicable",
                                        assay_reference=row["reference"])
    return bundle


def metrics(y, pred):
    error = pred - y
    return {"n": len(y), "mae_log10_um": float(np.abs(error).mean()),
            "rmse_log10_um": float(np.sqrt(np.square(error).mean())),
            "spearman": float(spearmanr(y, pred).statistic) if np.ptp(pred) and np.ptp(y) else None}


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    source = records(args.data)
    source_hash = digest(args.data)
    bundle = build_ic50_bundle(source, source_hash)
    schema = json.loads(Path(__file__).with_name("unified_schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(bundle)
    eligible = [r for r in source if r["value"] is not None and
                re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{1,50}", r["Sequence"])]
    y = np.log10(np.array([r["value"] for r in eligible]))
    ids, groups = split_rows(eligible, y)
    print(f"ACE IC50 split sizes: {[(key, len(value)) for key, value in ids.items()]}", flush=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    x, encoder = encode(args.encoder_dir, eligible)
    mean = x[ids["train"]].mean(0)
    std = x[ids["train"]].std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std
    labels = torch.from_numpy(y.astype(np.float32))
    unused_condition = torch.zeros(len(y), dtype=torch.long)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    np.savez(stage / "scaler.npz", mean=mean.numpy(), std=std.numpy())
    write_json(stage / "bundle.json", bundle)
    write_json(stage / "splits.json", {k: [eligible[i]["index"] for i in v] for k, v in ids.items()})
    models, predictions = [], []
    train, val, test = (ids[key] for key in ("train", "val", "test"))
    for seed in SEEDS:
        loss, epoch, state = fit("mlp", seed, (x[train], unused_condition[train], labels[train]),
                                 (x[val], unused_condition[val], labels[val]), 40)
        filename = f"ic50_seed{seed}.safetensors"
        save_file(state, stage / filename)
        head = Head("mlp").eval()
        head.load_state_dict(load_file(stage / filename))
        with torch.inference_mode():
            predictions.append(head(x[test], unused_condition[test]).numpy())
        models.append({"seed": seed, "epoch": epoch, "val_mse": loss,
                       "file": filename, "sha256": digest(stage / filename)})
    pred = np.mean(predictions, axis=0)
    if not np.isfinite(pred).all():
        raise ValueError("Invalid test prediction")
    with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["workbook_row", "observed_ic50_um", "observed_log10_um", "predicted_log10_um"])
        for i, score in zip(test, pred, strict=True):
            writer.writerow([eligible[i]["index"], eligible[i]["value"], y[i], float(score)])
    with (stage / "source_observations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["workbook_row", "sequence_as_reported", "ic50_as_reported", "reference_as_reported"])
        writer.writerows((r["index"], r["Sequence"], r["raw_label"], r["reference"]) for r in source)
    report = {"module": "F09", "dataset_id": DATASET, "endpoint": ENDPOINT,
              "dataset_sha256": source_hash, "source_blob_sha1": BLOB_SHA, "encoder": encoder,
              "trainer_sha256": digest(Path(__file__)), "source_rows": len(source),
              "source_no_activity_rows": sum(r["value"] is None for r in source),
              "normalized_rows": len(bundle["observations"]), "eligible_rows": len(eligible),
              "target_scale": "log10(IC50 in micromolar)", "split_sizes": {k: len(v) for k, v in ids.items()},
              "eligible_sequence_count": len({r["Sequence"] for r in eligible}),
              "group_count": len(set(groups)), "largest_group": max(Counter(groups).values()),
              "split_rule": "Connected same reference text, exact sequence or Hamming-one peptide (equal length >=5)",
              "independent_source_holdout": False, "models": models, "test": metrics(y[test], pred),
              "test_train_median_baseline": metrics(y[test], np.full(len(test), np.median(y[train]))),
              "files": {name: digest(stage / name) for name in
                        ("bundle.json", "splits.json", "predictions.csv", "scaler.npz", "source_observations.csv")}}
    write_json(stage / "report.json", report)
    stage.rename(args.out)
    print(report["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "encoder-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
