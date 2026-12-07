"""Evaluate a sequence-only MBIC regression baseline on the curated Bose et al. CSV."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch

from train_f09 import components, write_json
from train_f09_ic50 import metrics
from train_f19 import encode
from train_f24 import digest

DATASET = "bose2022/mbic-common-biofilm-assays"
SOURCE = "https://github.com/davidanastasiu/antibiofilm/blob/main/data/mbic_training_data.csv"
SHA256 = "6e746b1c2c7a29febced84b1f4507e8c47a24fb0e7a21d245399aa34a0e4011d"
ALPHA = 100.0
# Match only unambiguous species strings. Strain and setup details are kept in the raw file.
SPECIES = {
    "pseudomonas aeruginosa": ("p. aeruginosa", "pseudonomas aeruginosa"),
    "staphylococcus aureus": ("s. aureus",),
    "streptococcus mutans": ("s. mutans", "s.mutan"),
    "escherichia coli": ("e.coli",),
    "staphylococcus epidermidis": ("s.epidermis",),
    "enterococcus faecalis": (),
    "streptococcus parasanguinis": ("s. parasanguinis",),
    "streptococcus sanguinis": ("s. sanguinis",),
}


def read_rows(path):
    if digest(path) != SHA256:
        raise ValueError("Expected the verified Bose et al. MBIC source CSV")
    aliases = {alias: species for species, names in SPECIES.items() for alias in (species, *names)}
    rows, excluded = [], Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for number, entry in enumerate(csv.DictReader(stream), start=2):
            sequence = entry["Seq"]
            name = " ".join(entry["Pathogen"].casefold().split()).rstrip(".")
            species = aliases.get(name)
            if species is None:
                excluded["missing_ambiguous_or_outside_species_scope"] += 1
                continue
            if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{1,50}", sequence):
                excluded["sequence_representation_unsupported"] += 1
                continue
            value = float(entry["MBIC"])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid numeric MBIC at row {number}")
            rows.append({"row": number, "Sequence": sequence, "raw_target": entry["Pathogen"],
                         "species": species, "raw_mbic": entry["MBIC"], "mbic_um": value})
    return rows, excluded


def groups_for(rows):
    first = {}
    return np.asarray([first.setdefault(row["Sequence"], group)
                       for row, group in zip(rows, components(rows), strict=True)])


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows, excluded = read_rows(args.data)
    groups = groups_for(rows)
    y = np.log10([row["mbic_um"] for row in rows])
    torch.set_num_threads(4)
    features, encoder = encode(args.encoder_dir, rows)
    x = features.numpy().astype(np.float64)
    splitter = GroupKFold(n_splits=5)
    score, median_score = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    fold_ids = np.zeros(len(rows), dtype=int)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    folds = []
    for fold, (train, test) in enumerate(splitter.split(x, y, groups), start=1):
        if set(groups[train]) & set(groups[test]) or np.isfinite(score[test]).any():
            raise ValueError("Sequence-group leakage or repeated test fold")
        scaler = StandardScaler().fit(x[train])
        model = Ridge(alpha=ALPHA).fit(scaler.transform(x[train]), y[train])
        prediction = model.predict(scaler.transform(x[test]))
        name = f"fold{fold}.npz"
        np.savez(stage / name, mean=scaler.mean_, scale=scaler.scale_,
                 coef=model.coef_, intercept=np.asarray(model.intercept_))
        with np.load(stage / name, allow_pickle=False) as saved:
            score[test] = ((x[test] - saved["mean"]) / saved["scale"]) @ saved["coef"] + saved["intercept"]
        np.testing.assert_allclose(score[test], prediction, atol=1e-12, rtol=0)
        median_score[test] = np.median(y[train])
        fold_ids[test] = fold
        folds.append({"fold": fold, "weights": name, "sha256": digest(stage / name),
                      "train_rows": [rows[i]["row"] for i in train],
                      "test_rows": [rows[i]["row"] for i in test],
                      "test": metrics(y[test], score[test])})
    if not np.isfinite(score).all():
        raise ValueError("Incomplete held-out predictions")
    fields = ["row", "Sequence", "raw_target", "species", "raw_mbic", "mbic_um"]
    with (stage / "observations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (stage / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_row", "fold", "observed_log10_um", "predicted_log10_um", "median_log10_um"])
        writer.writerows((row["row"], int(fold), target, pred, baseline)
                         for row, fold, target, pred, baseline in zip(rows, fold_ids, y, score, median_score, strict=True))
    report = {"module": "F05", "endpoint": "MBIC", "dataset_id": DATASET, "source": SOURCE,
              "dataset_sha256": SHA256, "trainer_sha256": digest(Path(__file__)), "encoder": encoder,
              "source_rows": len(rows) + sum(excluded.values()), "eligible_rows": len(rows),
              "eligible_unique_sequences": len({r["Sequence"] for r in rows}),
              "excluded": excluded, "observations_per_species": Counter(r["species"] for r in rows),
              "target_scale": "log10(MBIC in micromolar)", "condition_input": False,
              "split_rule": "Five-fold GroupKFold over exact and Hamming-one identities (length >=5 for Hamming-one)",
              "independent_source_holdout": False, "fit": "Ridge on standardized mean ESM embeddings", "alpha": ALPHA,
              "folds": folds, "out_of_fold": metrics(y, score), "fold_median_baseline": metrics(y, median_score),
              "files": {name: digest(stage / name) for name in ("observations.csv", "predictions.csv")}}
    write_json(stage / "report.json", report)
    stage.rename(args.out)
    print(json.dumps({"eligible": len(rows), "out_of_fold": report["out_of_fold"],
                      "median_baseline": report["fold_median_baseline"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "encoder-dir", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
