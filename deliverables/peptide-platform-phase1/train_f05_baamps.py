"""Classify strong formation inhibition versus reported inactivity in BaAMPs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

from train_f09 import write_json
from train_f09_ic50 import split_rows
from train_f19 import encode, metrics
from train_f24 import digest

SHA256 = "e7944bd8d824edd58cbb93f3b8d77067185646d8ad705095836952bb1004a3a9"
DATASET = "baamps/formation-crystal-violet"
ENDPOINT = "biofilm_formation_inhibition"
SPECIES = ("Pseudomonas aeruginosa", "Staphylococcus aureus", "Staphylococcus epidermidis",
           "Streptococcus mutans", "Escherichia coli")
LABELS = {"51 - 90%": 1, "> 90%": 1, "Not Active": 0}


def read_rows(path):
    if digest(path) != SHA256:
        raise ValueError("Unexpected BaAMPs export hash")
    measurements = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    for i, entry in enumerate(source, 2):
        if (entry["administration"], entry["activity"], entry["method_method"], entry["method_unit"]) != (
                "In solution", "Formation (3-24h)", "Crystal violet assay", "uM"):
            continue
        raw_target = entry["organism_scientific_name"]
        species = next((s for s in SPECIES if raw_target == s or raw_target.startswith(s + " ")), None)
        raw_label = entry["method_activity"]
        dose = entry["method_concentration"]
        sequence = entry["peptide_sequence"]
        reference = entry["reference_id"].strip().casefold()
        if not species or raw_label not in LABELS or not reference.startswith("10.") or not (
                re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{1,50}", sequence)
                and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", dose) and float(dose) > 0):
            continue
        label = LABELS[raw_label]
        key = (sequence, raw_target, float(dose), reference)
        measurements[key].setdefault(label, {"row": i, "Sequence": sequence, "reference": reference,
            "source_accession": entry["accession"], "raw_species": raw_target, "species": species,
            "dose_um": float(dose), "label": label, "raw_label": raw_label})
    rows = [next(iter(values.values())) for values in measurements.values() if len(values) == 1]
    return rows, len(source), sum(len(values) > 1 for values in measurements.values())


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows, source_rows, conflicts = read_rows(args.data)
    y = np.asarray([r["label"] for r in rows])
    _, groups = split_rows(rows, y)
    conditions = np.column_stack((np.log10([r["dose_um"] for r in rows]),
                                  np.eye(len(SPECIES))[[SPECIES.index(r["species"]) for r in rows]]))
    torch.set_num_threads(4)
    x, encoder = encode(args.encoder_dir, rows)
    inputs = {"condition_only": conditions, "esm_and_condition": np.column_stack((conditions, x.numpy()))}
    predictions = {name: np.full(len(rows), np.nan) for name in inputs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    folds, fold_ids = [], np.zeros(len(rows), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
    for index, (train, test) in enumerate(splitter.split(conditions, y, groups), 1):
        if set(groups[train]) & set(groups[test]) or len(set(y[train])) != 2 or fold_ids[test].any():
            raise ValueError("Invalid grouped fold")
        fold_ids[test] = index
        models = {}
        for name, features in inputs.items():
            scaler = StandardScaler().fit(features[train])
            model = LogisticRegression(C=0.01, class_weight="balanced").fit(scaler.transform(features[train]), y[train])
            filename = f"{name}_fold{index}.npz"
            np.savez(stage / filename, mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_, intercept=model.intercept_)
            score = model.predict_proba(scaler.transform(features[test]))[:, 1]
            with np.load(stage / filename, allow_pickle=False) as saved:
                logits = ((features[test] - saved["mean"]) / saved["scale"]) @ saved["coef"].T + saved["intercept"]
            np.testing.assert_allclose(score, (1 / (1 + np.exp(-logits))).ravel(), atol=1e-12, rtol=0)
            predictions[name][test] = score
            models[name] = {"file": filename, "sha256": digest(stage / filename)}
        folds.append({"fold": index, "test_rows": [rows[i]["row"] for i in test], "models": models})
    if not all(np.isfinite(scores).all() for scores in predictions.values()):
        raise ValueError("Incomplete held-out scores")
    with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_row", "fold", "label", *inputs])
        for i, row in enumerate(rows):
            writer.writerow([row["row"], fold_ids[i], y[i], *(predictions[k][i] for k in inputs)])
    with (stage / "observations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"module": "F05", "endpoint": ENDPOINT, "dataset_id": DATASET, "dataset_sha256": SHA256,
              "source": "https://baamps.it/search/download", "source_rows": source_rows,
              "eligible_rows": len(rows), "label_counts": dict(Counter(r["raw_label"] for r in rows)),
              "peptides": len({r["Sequence"] for r in rows}), "references": len({r["reference"] for r in rows}),
              "conflicting_measurement_groups_excluded": conflicts, "encoder": encoder, "species_order": SPECIES,
              "trainer_sha256": digest(Path(__file__)), "independent_source_holdout": False, "calibrated": False,
              "split_rule": "Grouped by reference, exact peptide and equal-length Hamming-one peptide (length >=5)",
              "folds": folds, "out_of_fold": {name: metrics(y, score) for name, score in predictions.items()},
              "files": {name: digest(stage / name) for name in ("observations.csv", "predictions.csv")}}
    write_json(stage / "report.json", report)
    stage.rename(args.out)
    print(json.dumps(report["out_of_fold"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "encoder-dir", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
