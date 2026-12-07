"""Fit a research baseline for measured mouse PDZ binding with known domain IDs."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import tempfile

import numpy as np
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import xlrd

from train_f09 import components, write_json
from train_f19 import encode, metrics
from train_f24 import digest

SOURCE = "https://doi.org/10.1186/1471-2105-11-357"
DATASET = "kalyoncu2010/mouse-pdz-fp"
HASHES = {"pairs": "87ad42d434045d19383ac701fc867ede0802ee8de3489f646dd1180ef44d7520",
          "supplement": "7c8224f441700232facdf2366f8fce275bf35e6d6ecafccadd810f86c0f636ba"}


def records(pairs, supplement):
    if {"pairs": digest(pairs), "supplement": digest(supplement)} != HASHES:
        raise ValueError("Unexpected source supplement hash")
    pdf = PdfReader(supplement)
    table = "\n".join(page.extract_text() for page in pdf.pages[4:7])
    table = table.split("Table S5.", 1)[1].split("Table S6.", 1)[0]
    sequences = {}
    for name, seq in re.findall(r"^(.+?)\s+([ACDEFGHIKLMNPQRSTVWY]{5,10})\s*$", table, re.M):
        if sequences.setdefault(name.casefold(), seq) != seq:
            raise ValueError(f"Conflicting peptide sequence for {name}")
    sheet = xlrd.open_workbook(pairs).sheet_by_index(0)
    pairs_by_key = defaultdict(dict)
    counts = Counter()
    for index in range(2, sheet.nrows):
        domain, peptide, label = sheet.row_values(index)
        if label not in {"binding", "non-binding"}:
            raise ValueError(f"Unexpected label at workbook row {index + 1}")
        seq = sequences.get(peptide.casefold())
        counts[label] += 1
        if seq is None:
            counts["missing_sequence_mapping"] += 1
            continue
        pairs_by_key[(domain, seq)].setdefault(label, {"row": index + 1, "domain": domain,
            "peptide": peptide, "Sequence": seq, "label": int(label == "binding")})
    rows = [next(iter(group.values())) for group in pairs_by_key.values() if len(group) == 1]
    counts["conflicting_pairs"] = sum(len(group) > 1 for group in pairs_by_key.values())
    if (counts["binding"], counts["non-binding"]) != (731, 1361):
        raise ValueError("Unexpected source class counts")
    return rows, counts


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows, audit = records(args.pairs, args.supplement)
    groups = np.asarray(components(rows))
    y = np.asarray([r["label"] for r in rows])
    domains = sorted({r["domain"] for r in rows})
    domain_ids = np.asarray([domains.index(r["domain"]) for r in rows])
    torch.set_num_threads(4)
    sequences = sorted({r["Sequence"] for r in rows})
    embeds, encoder = encode(args.encoder_dir, [{"Sequence": s} for s in sequences])
    lookup = dict(zip(sequences, embeds.numpy(), strict=True))
    features = np.asarray([lookup[r["Sequence"]] for r in rows], dtype=np.float64)
    conditions = np.eye(len(domains))[domain_ids]
    inputs = {"domain_only": conditions, "sequence_and_domain": np.column_stack((features, conditions))}
    scores = {key: np.full(len(rows), np.nan) for key in inputs}
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=19)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    folds, fold_ids = [], np.zeros(len(rows), dtype=int)
    for i, (train, test) in enumerate(splitter.split(features, y, groups), start=1):
        if set(groups[train]) & set(groups[test]) or fold_ids[test].any():
            raise ValueError("Sequence leakage or repeated test assignment")
        fold_ids[test] = i
        seen = set(domain_ids[train])
        usable = test[np.isin(domain_ids[test], list(seen))]
        models = {}
        for name, x in inputs.items():
            scale = StandardScaler().fit(x[train])
            model = LogisticRegression(C=0.01, max_iter=1000).fit(scale.transform(x[train]), y[train])
            path = stage / f"fold{i}_{name}.npz"
            np.savez(path, mean=scale.mean_, scale=scale.scale_, coef=model.coef_, intercept=model.intercept_)
            with np.load(path, allow_pickle=False) as saved:
                z = ((x[usable] - saved["mean"]) / saved["scale"]) @ saved["coef"].T + saved["intercept"]
            scores[name][usable] = (1 / (1 + np.exp(-z))).ravel()
            np.testing.assert_allclose(scores[name][usable], model.predict_proba(scale.transform(x[usable]))[:, 1],
                                       rtol=0, atol=1e-12)
            models[name] = {"file": path.name, "sha256": digest(path)}
        folds.append({"train": train.tolist(), "test": test.tolist(), "models": models})
    keep = np.isfinite(scores["domain_only"])
    with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["workbook_row", "fold", "domain", "peptide", "label", *inputs])
        for i, row in enumerate(rows):
            writer.writerow([row["row"], fold_ids[i], row["domain"], row["peptide"], y[i],
                             *(scores[k][i] if keep[i] else "" for k in inputs)])
    report = {"module": "F08", "endpoint": "binding_activity", "dataset_id": DATASET, "source": SOURCE,
              "source_sha256": HASHES, "trainer_sha256": digest(Path(__file__)), "audit": audit,
              "encoder": encoder, "known_domains": domains, "observations": len(rows),
              "split_rule": "Five-fold by peptide sequence and equal-length Hamming-one components",
              "unscored_rows_with_unseen_domain": int((~keep).sum()), "folds": folds,
              "out_of_fold": {key: metrics(y[keep], p[keep]) for key, p in scores.items()},
              "predictions_sha256": digest(stage / "predictions.csv")}
    write_json(stage / "report.json", report)
    stage.rename(args.out)
    print(report["out_of_fold"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pairs", "supplement", "encoder-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
