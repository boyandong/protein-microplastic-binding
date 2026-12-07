"""Compare fixed-target IC50 heads on the PPIKB ACE and DPP-IV research subset."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np
from openpyxl import load_workbook
from safetensors.torch import load_file, save_file
import torch

from train_f09 import write_json
from train_f09_ic50 import metrics, split_rows
from train_f19 import encode
from train_f24 import HEADS, SEEDS, Head, digest, fit

DATASET = "ppikb/ace-dppiv-ic50"
SOURCE = "https://ppikb.duanlab.ac/downloads/"
SHA256 = "0f31b10949195bf25aa258e7b14706f69d82859d8136319118bd81ffcb6ee4e2"
TARGETS = {"P12821": "Homo sapiens", "P27487": "Homo sapiens", "P22411": "Sus scrofa"}
SEQUENCE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]+")
MEASUREMENT = re.compile(r"IC50\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*([munpµμ]?M)")
TO_MICROMOLAR = {"M": 1e6, "mM": 1e3, "uM": 1, "µM": 1, "μM": 1, "nM": 1e-3, "pM": 1e-6}


def read_rows(path):
    if digest(path) != SHA256:
        raise ValueError("Expected the pinned PPIKB main workbook")
    book = load_workbook(path, read_only=True, data_only=True)
    audit, rows, seen = Counter(), [], set()
    try:
        values = book["ppi_research"].values
        keys = next(values)
        for fields in values:
            item = dict(zip(keys, fields, strict=True))
            audit["workbook_rows"] += 1
            target = item["UniProt_ID"]
            if target not in TARGETS or item["Organism_Source_spc"] != TARGETS[target]:
                continue
            if item["Affinity_Parameters"] != "IC50" or item["Document_Type"] != "Research Articles":
                continue
            audit["selected_target_endpoint_rows"] += 1
            seq, protein = str(item["Peptide_Sequence"]), str(item["Protein_Sequence"])
            chemistry = tuple(str(item[k]).casefold() for k in (
                "Chemical_Modification", "Residue_Modification", "Cyclization_Method", "Cyclization_Way",
                "Linear/Cyclic", "Nterminal", "Cterminal"))
            if chemistry != ("none", "no", "none", "none", "linear", "free", "free") or not (
                    SEQUENCE.fullmatch(seq) and len(seq) <= 50 and SEQUENCE.fullmatch(protein)):
                audit["unsupported_chemistry_or_sequence"] += 1
                continue
            raw = str(item["Affinity"])
            match = MEASUREMENT.fullmatch(raw.strip())
            if not match:
                audit["raw_endpoint_unit_relation_unresolved"] += 1
                continue
            value = float(match[1]) * TO_MICROMOLAR[match[2]]
            normalized = item["uM"]
            if not isinstance(normalized, (float, int)) or not (value > 0 and math.isclose(value, normalized, rel_tol=1e-3)):
                audit["unit_conversion_conflict"] += 1
                continue
            doi, assay = str(item["DOI"]).strip().casefold(), str(item["Affinity_Assay"])
            if not doi.startswith("10."):
                audit["missing_doi"] += 1
                continue
            identity = (seq, target, protein, doi, assay.casefold(), value)
            if identity in seen:
                audit["repeat_measurement"] += 1
                continue
            seen.add(identity)
            rows.append({"source_id": item["ID"], "Sequence": seq, "target": target, "reference": doi,
                         "assay": assay, "raw_ic50": raw, "ic50_um": value})
    finally:
        book.close()
    return rows, audit


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows, audit = read_rows(args.data)
    y = np.log10([r["ic50_um"] for r in rows])
    ids, _ = split_rows(rows, y)
    train, val, test = (ids[key] for key in ("train", "val", "test"))
    counts = {key: Counter(rows[i]["target"] for i in indices) for key, indices in ids.items()}
    if any(set(v) != TARGETS.keys() for v in counts.values()):
        raise ValueError(f"Insufficient coverage for selected target conditions: {counts}")
    print(json.dumps({"data_audit": audit, "targets_per_split": counts}), flush=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    x, encoder = encode(args.encoder_dir, rows)
    mean, std = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std
    labels = torch.from_numpy(y.astype(np.float32))
    target_ids = list(TARGETS)
    target = torch.tensor([target_ids.index(r["target"]) for r in rows], dtype=torch.long)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    np.savez(stage / "scaler.npz", mean=mean.numpy(), std=std.numpy())
    results, scores = {}, {}
    for method in HEADS:
        models, estimates = [], []
        for seed in SEEDS:
            loss, epoch, state = fit(method, seed, (x[train], target[train], labels[train]),
                                     (x[val], target[val], labels[val]), 40)
            name = f"{method}_seed{seed}.safetensors"
            save_file(state, stage / name)
            model = Head(method).eval()
            model.load_state_dict(load_file(stage / name))
            with torch.inference_mode():
                estimates.append(model(x[test], target[test]).numpy())
            models.append({"seed": seed, "epoch": epoch, "val_mse": loss, "file": name,
                           "sha256": digest(stage / name)})
        scores[method] = np.mean(estimates, axis=0)
        results[method] = {"models": models, "validation_mse_mean": float(np.mean([m["val_mse"] for m in models])),
                           "test": metrics(y[test], scores[method]), "per_target_test": {
                               t: metrics(y[test][target[test].numpy() == k], scores[method][target[test].numpy() == k])
                               for k, t in enumerate(target_ids)}}
    if not all(np.isfinite(p).all() for p in scores.values()):
        raise ValueError("Nonfinite model prediction")
    target_medians = {k: float(np.median(y[train][target[train].numpy() == k])) for k in range(len(target_ids))}
    baseline = [target_medians[int(k)] for k in target[test]]
    with (stage / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_id", "target", "observed_log10_um", *HEADS, "target_median"])
        for n, i in enumerate(test):
            writer.writerow([rows[i]["source_id"], rows[i]["target"], y[i],
                             *(float(scores[h][n]) for h in HEADS), baseline[n]])
    with (stage / "observations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(stage / "splits.json", {k: [rows[i]["source_id"] for i in v] for k, v in ids.items()})
    report = {"module": "F08", "endpoint": "IC50", "dataset_id": DATASET, "source": SOURCE,
              "dataset_sha256": SHA256, "trainer_sha256": digest(Path(__file__)), "encoder": encoder,
              "data_audit": audit, "eligible_rows": len(rows), "split_sizes": {k: len(v) for k, v in ids.items()},
              "targets_per_split": counts, "condition_encoding": "Fixed target ID", "target_ids": target_ids,
              "target_scale": "log10(IC50 in micromolar)", "independent_source_holdout": False,
              "split_rule": "Group by DOI, exact sequence or equal-length Hamming-one sequence (length >=5)",
              "selected_on_validation": min(results, key=lambda h: results[h]["validation_mse_mean"]),
              "candidates": results, "target_train_median_baseline": metrics(y[test], np.asarray(baseline)),
              "files": {name: digest(stage / name) for name in ("scaler.npz", "observations.csv", "predictions.csv", "splits.json")}}
    write_json(stage / "report.json", report)
    stage.rename(args.out)
    print(json.dumps({h: v["test"] for h, v in results.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "encoder-dir", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
