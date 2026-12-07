"""Train local binary benchmarks from pinned CSV sources."""
import argparse
import csv
from hashlib import sha1
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
import torch

from train_f09 import components, write_json
from train_f19 import classifier, encode, fit, metrics
from train_f24 import SEEDS, digest
from train_workbook_benchmark import CANONICAL, normalize

TASKS = {
    "F20": ("antiaging_activity", "pepbenchmark/antiaging-local-split", {
        # Digest of the 548 indexed rows reconstructed from the release file viewer.
        "train": ("F20_pepbenchmark.csv", "93e721b3b03d0416e3844002f28c28fa1f68950c",
                  "https://huggingface.co/datasets/jiahuizhang/PepBenchData/blob/main/PepBenchData-50/antiaging/all.csv")}),
    "F23": ("nonfouling_activity", "pepadmet/nonfouling", {
        "train": ("F23_source.csv", "7644b286bffd8b56b0e4ee7114eec53594620176",
                  "https://github.com/Chemit797/PepADMET-Dataset/blob/main/peptide-dashboard/Non-fouling.csv")}),
    "S01": ("hemolytic_activity", "hemopi2/hemolysis_screening", {
        "train": ("S01_cross_val_dataset.csv", "f836c0eb1d91bd79826fcc420db79e490e043983",
                  "https://github.com/raghavagps/hemopi2/blob/main/Dataset/cross_val_dataset.csv"),
        "test": ("S01_independent_dataset.csv", "9a05793a1bdb59290098b4dca9040514369ee3c9",
                 "https://github.com/raghavagps/hemopi2/blob/main/Dataset/independent_dataset.csv")}),
}


def read_data(folder, files):
    by_split, audit, sources = {}, {}, []
    for split, (name, expected, url) in files.items():
        path = folder/name
        blob = path.read_bytes()
        if sha1(f"blob {len(blob)}".encode()+bytes(1)+blob).hexdigest() != expected:
            raise ValueError(f"Unexpected source blob: {name}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            readings = list(csv.DictReader(stream))
        rows, conflicts, invalid = {}, set(), 0
        for line, item in enumerate(readings, 2):
            sequence = item.get("sequence") or item["SEQUENCE"]
            label = int(item["label"])
            if label not in (0, 1):
                raise ValueError(f"Unexpected class: {name}:{line}")
            if not CANONICAL.fullmatch(sequence) or len(sequence) > 150:
                invalid += 1
                continue
            previous = rows.setdefault(sequence, {"Sequence": sequence, "label": label,
                                                   "line": line, "source": split})
            if previous["label"] != label:
                conflicts.add(sequence)
        by_split[split] = [row for seq,row in rows.items() if seq not in conflicts]
        audit[split] = {"source_rows": len(readings), "unsupported_sequences": invalid,
                        "repeated_rows": len(readings) - invalid - len(rows),
                        "conflicting_identities": len(conflicts)}
        sources.append({"source_id": split, "source_type": "benchmark_release",
                        "citation": name, "url": url, "version": expected,
                        "artifact_sha256": digest(path)})
    return by_split, audit, sources


def partition(by_split, audit):
    test = by_split.get("test", [])
    test_seq = {r["Sequence"] for r in test}
    train_pool = [r for r in by_split["train"] if r["Sequence"] not in test_seq]
    audit["exact_test_overlap_removed"] = len(by_split["train"])-len(train_pool)
    joint = test+train_pool
    groups = components(joint)
    test_groups = set(groups[:len(test)])
    keep = [i for i in range(len(test),len(joint)) if groups[i] not in test_groups]
    audit["near_test_component_rows_removed"] = len(train_pool)-len(keep)
    rows = test + [joint[i] for i in keep]
    pool_groups = np.asarray([groups[i] for i in keep])
    y = np.asarray([joint[i]["label"] for i in keep])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
    folds = [v+len(test) for _,v in cv.split(np.zeros(len(y)),y,pool_groups)]
    ids = ({"train":np.concatenate(folds[1:]),"val":folds[0],"test":np.arange(len(test))}
           if test else {"train":np.concatenate(folds[2:]),"val":folds[1],"test":folds[0]})
    if len(set(np.concatenate(list(ids.values())))) != len(rows):
        raise ValueError("Incomplete split assignment")
    if any(len({rows[i]["label"] for i in group}) != 2 for group in ids.values()):
        raise ValueError("A partition has only one class")
    return rows, ids


def run(args):
    from jsonschema import Draft202012Validator
    endpoint, dataset, sources = TASKS[args.module]
    by_split, audit, source_rows = read_data(args.data_dir,sources)
    rows, ids = partition(by_split,audit)
    test_hash = sources.get("test",sources["train"])[1]
    normalization = {"slug":"tabular","endpoint":endpoint,
                     "files":{"train":{"sha":sources["train"][1]},"test":{"sha":test_hash}}}
    bundle, _ = normalize(rows,args.module,normalization,source_rows)
    bundle["datasets"][0]["dataset_id"] = dataset
    for observation in bundle["observations"]:
        observation["dataset_id"] = dataset
    root = Path(__file__).resolve().parent
    schema = json.loads((root/"unified_schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for index in range(0,len(rows),128):
        validator.validate({**bundle, **{k:bundle[k][index:index+128]
                                        for k in ("peptides","observations","experiments")}})
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-",dir=args.out.parent))
    write_json(stage/"bundle.json",bundle)
    write_json(stage/"splits.json",{k:v.tolist() for k,v in ids.items()})
    print(json.dumps({"module":args.module,"phase":"encoding","split_sizes":{k:len(v) for k,v in ids.items()},
                      "audit":audit}),flush=True)
    order = sorted(range(len(rows)), key=lambda i:len(rows[i]["Sequence"]))
    x, encoder = encode(args.encoder_dir,[rows[i] for i in order])
    x = x[np.argsort(order)]
    torch.use_deterministic_algorithms(True)
    train,val,test = (torch.as_tensor(ids[k]) for k in ("train","val","test"))
    y = torch.tensor([r["label"] for r in rows],dtype=torch.float32)
    mean,std = x[train].mean(0),x[train].std(0,unbiased=False).clamp_min(1e-6)
    x = (x-mean)/std
    np.savez(stage/"scaler.npz",mean=mean.numpy(),std=std.numpy())
    models,predictions = [],[]
    for seed in SEEDS:
        loss,epoch,weights = fit(x,y,train,val,seed)
        filename = f"seed{seed}.safetensors"
        save_file(weights,stage/filename)
        models.append({"seed":seed,"epoch":epoch,"val_bce":loss,"file":filename,"sha256":digest(stage/filename)})
        model = classifier(480).eval()
        model.load_state_dict(load_file(stage/filename))
        with torch.inference_mode():
            predictions.append(model(x[test]).sigmoid().numpy())
        print(f"{args.module} seed {seed} checkpoint {epoch}",flush=True)
    score = np.mean(predictions,axis=0)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite held-out predictions")
    with (stage/"predictions.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_row","benchmark_label","score"])
        writer.writerows((int(i),int(y[i]),float(p)) for i,p in zip(test,score,strict=True))
    files = {name:digest(stage/name) for name in ("bundle.json","splits.json","scaler.npz","predictions.csv")}
    lengths = [len(rows[i]["Sequence"]) for i in train]
    stats = metrics(y[test].numpy(),score)
    all_lengths = np.asarray([len(row["Sequence"]) for row in rows]).reshape(-1, 1)
    length_only = LogisticRegression().fit(all_lengths[train], y[train].numpy())
    baseline = metrics(y[test].numpy(), length_only.predict_proba(all_lengths[test])[:, 1])
    report = {"module":args.module,"dataset_id":dataset,"source":sources["train"][2],
              "source_artifacts":source_rows,"split_audit":audit,
              "split_rule":"Official test when provided; otherwise seeded group split; equal length Hamming-one components",
              "split_sizes":{k:len(v) for k,v in ids.items()},"independent_source_holdout":False,"calibrated":False,
              "training_length":[min(lengths),max(lengths)],"encoder":encoder,
              "length_only_test":baseline,
              "endpoints":{endpoint:{"models":models,"all_test":stats}},"files":files,
              "scaler_sha256":files["scaler.npz"],"trainer_sha256":digest(Path(__file__))}
    write_json(stage/"report.json",report)
    stage.rename(args.out)
    print(json.dumps({"module":args.module,"test":stats}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module",choices=TASKS,required=True)
    for name in ("data-dir","encoder-dir","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
