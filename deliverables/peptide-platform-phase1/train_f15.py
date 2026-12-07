"""Train F15 against the AIP-MDL benchmark with the original test partition."""
import argparse
from collections import Counter
import csv
from hashlib import sha1
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from safetensors.torch import save_file, load_file
from sklearn.model_selection import StratifiedGroupKFold
import torch

from train_f09 import components, write_json
from train_f19 import classifier, encode, fit, metrics
from train_f24 import SEEDS, digest

FILES = {"test-neg": ("72432c8cc22ceb50a60b9d9120389da7c250171f", 629),
         "test-pos": ("0f68195981caf2a6ba22dabbe86a8988c376efc2", 420),
         "train-neg": ("d924674c6015ef7adbbebd17a197511c419a0532", 1887),
         "train-pos": ("61443b95bcc62d04bc353b44aeea621dd17b2c48", 1258)}
SOURCE = "https://github.com/GGCL7/AIP_MDL/tree/main/Dataset"
DATASET = "aip-mdl/original"
ENDPOINT = "antiinflammatory_activity"
VERSION = "aip-mdl-dataset-v1"


def records(folder):
    by_partition = {"train": [], "test": []}
    sources = []
    for name, (expected,count) in FILES.items():
        path = folder / f"aip_{name}.txt"
        blob = path.read_bytes()
        if sha1(f"blob {len(blob)}".encode()+bytes(1)+blob).hexdigest() != expected:
            raise ValueError(f"Wrong upstream file {name}")
        lines = blob.decode().splitlines()
        if name == "train-neg" and lines[0] == "887>Negative_1":
            lines[0] = ">Negative_1"
        if len(lines) != 2*count or any(not header.startswith(">") for header in lines[::2]):
            raise ValueError(f"Unexpected FASTA records in {name}")
        partition, label = name.split("-")
        source_id = name.replace("-","_")
        sources.append({"source_id":source_id,"source_type":"benchmark_release","citation":f"AIP-MDL {name}",
                        "url":SOURCE,"version":expected,"artifact_sha256":digest(path)})
        for i, sequence in enumerate(lines[1::2]):
            by_partition[partition].append({"Sequence":sequence.strip(), "label":int(label=="pos"),
                                            "source":source_id,"line":2*i+2})
    return by_partition, sources


def prepare(folder):
    by_partition, sources = records(folder)
    audit = {}
    cleaned = {}
    for split, rows in by_partition.items():
        unique = {}
        conflict = set()
        invalid = 0
        for row in rows:
            seq = row["Sequence"]
            if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", seq) or not 1 <= len(seq) <= 512:
                invalid += 1
                continue
            previous = unique.setdefault(seq, row)
            if previous["label"] != row["label"]:
                conflict.add(seq)
        clean = [r for s,r in unique.items() if s not in conflict]
        audit[split] = {"source_rows":len(rows),"noncanonical_or_unsupported_rows":invalid,
                        "repeated_rows":len(rows)-invalid-len(unique),"conflicting_identities":len(conflict)}
        cleaned[split] = clean
    test = cleaned["test"]
    test_ids = {r["Sequence"] for r in test}
    training = [r for r in cleaned["train"] if r["Sequence"] not in test_ids]
    audit["exact_test_overlap_removed"] = len(cleaned["train"])-len(training)
    both = test+training
    groups = components(both)
    test_groups = set(groups[:len(test)])
    keep = [i for i in range(len(test),len(both)) if groups[i] not in test_groups]
    audit["near_test_component_rows_removed"] = len(training)-len(keep)
    rows = test+[both[i] for i in keep]
    pool_groups = np.array([groups[i] for i in keep])
    labels = np.array([both[i]["label"] for i in keep])
    train, val = next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=19)
                      .split(np.zeros(len(labels)),labels,pool_groups))
    if set(pool_groups[train]) & set(pool_groups[val]):
        raise ValueError("Training/validation group overlap")
    return rows, {"train":train+len(test),"val":val+len(test),"test":np.arange(len(test))}, audit, sources


def bundle_for(rows, sources):
    bundle = {"schema_version":"1.0.0","peptides":[],"targets":[],"experiments":[],"observations":[],
              "sources":sources,"datasets":[{"dataset_id":DATASET,"version":VERSION,
              "source_id":"train_pos","data_kind":"processed_benchmark",
              "label_definitions":[{"endpoint":ENDPOINT,"task_type":"binary_classification",
                                    "definition":"Upstream anti-inflammatory peptide benchmark class"}]}]}
    for i,row in enumerate(rows):
        rid = f"aip_{i}"
        seq, source, label = row["Sequence"],row["source"],str(row["label"])
        line = str(row["line"])
        bundle["peptides"].append({"peptide_id":rid,"representation":"canonical_linear","sequence":seq,
                                   "length":len(seq),"topology":"linear","identity_resolution":"partial"})
        bundle["experiments"].append({"experiment_id":rid,"origin":"benchmark_assay_unspecified",
              "source_id":source,"source_record_id":line,"method_missing_reason":"not_reported",
              "participants":[{"role":"index_peptide","peptide_id":rid}],"conditions":[]})
        bundle["observations"].append({"observation_id":rid,"experiment_id":rid,"dataset_id":DATASET,
              "dataset_version":VERSION,"module_id":"F15","endpoint":ENDPOINT,
              "measurement":{"raw":{"text":label},"normalized":{"kind":"categorical","value":label},
                             "specificity":"benchmark_aggregated"},
              "evidence":{"type":"benchmark_curated","source_id":source,"source_record_id":line,
                          "label_status":"positive" if row["label"] else "negative"}})
    return bundle


def run(args):
    from jsonschema import Draft202012Validator
    rows,splits,audit,sources = prepare(args.data_dir)
    bundle = bundle_for(rows,sources)
    schema = json.loads(Path(__file__).with_name("unified_schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(bundle)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-",dir=args.out.parent))
    write_json(stage/"bundle.json",bundle)
    write_json(stage/"splits.json",{key:value.tolist() for key,value in splits.items()})
    x,encoder = encode(args.encoder_dir,rows)
    torch.use_deterministic_algorithms(True)
    train,val,test = (torch.from_numpy(splits[key]) for key in ("train","val","test"))
    y = torch.tensor([row["label"] for row in rows],dtype=torch.float32)
    mean,std = x[train].mean(0),x[train].std(0,unbiased=False).clamp_min(1e-6)
    x = (x-mean)/std
    np.savez(stage/"scaler.npz",mean=mean.numpy(),std=std.numpy())
    models,predictions = [],[]
    for seed in SEEDS:
        loss,epoch,state = fit(x,y,train,val,seed)
        filename = f"aip_seed{seed}.safetensors"
        save_file(state,stage/filename)
        models.append({"seed":seed,"epoch":epoch,"val_bce":loss,"file":filename,"sha256":digest(stage/filename)})
        print(f"AIP seed {seed} checkpoint {epoch}",flush=True)
    for model in models:
        head = classifier(480).eval()
        head.load_state_dict(load_file(stage/model["file"]))
        with torch.inference_mode():
            predictions.append(head(x[test]).sigmoid().numpy())
    score = np.mean(predictions,axis=0)
    if not np.isfinite(score).all():
        raise ValueError("Invalid model output")
    with (stage/"predictions.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_row","benchmark_label","score"])
        writer.writerows((int(i),int(y[i]),float(p)) for i,p in zip(test,score,strict=True))
    files = {n:digest(stage/n) for n in ("bundle.json","splits.json","scaler.npz","predictions.csv")}
    lengths = [len(rows[i]["Sequence"]) for i in train]
    result = metrics(y[test].numpy(),score)
    report = {"module":"F15","dataset_id":DATASET,"source":SOURCE,"split_audit":audit,
              "split_sizes":{key:len(value) for key,value in splits.items()},
              "split_rule":"Original test where canonical and unique; remove nearby training components",
              "independent_source_holdout":False,"calibrated":False,"training_length":[min(lengths),max(lengths)],
              "encoder":encoder,"endpoints":{ENDPOINT:{"models":models,"all_test":result}},
              "files":files,"scaler_sha256":files["scaler.npz"],"trainer_sha256":digest(Path(__file__))}
    write_json(stage/"report.json",report)
    stage.rename(args.out)
    print(json.dumps({"audit":audit,"test":result}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir","encoder-dir","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    run(parser.parse_args())
