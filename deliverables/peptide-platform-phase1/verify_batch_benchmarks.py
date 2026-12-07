"""Verify all completed runs from the pinned workbook and CSV batches."""
import csv
import json
from pathlib import Path

import numpy as np

from train_f19 import metrics
from train_f24 import digest

ROOT = Path(__file__).resolve().parent


def verify(folder):
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    assert all(digest(folder/name) == expected for name, expected in report["files"].items())
    bundle = json.loads((folder/"bundle.json").read_text(encoding="utf-8"))
    splits = json.loads((folder/"splits.json").read_text(encoding="utf-8"))
    labels = [int(row["measurement"]["normalized"]["value"]) for row in bundle["observations"]]
    peptides = [row["sequence"] for row in bundle["peptides"]]
    ids = [i for group in splits.values() for i in group]
    assert set(ids) == set(range(len(labels))) and len(ids) == len(labels)
    assert len(peptides) == len(set(peptides)) == len(labels)
    assert {k:len(v) for k,v in splits.items()} == report["split_sizes"]
    with (folder/"predictions.csv").open(encoding="utf-8",newline="") as stream:
        predictions = list(csv.DictReader(stream))
    assert [int(row["dataset_row"]) for row in predictions] == splits["test"]
    y = np.asarray([int(row["benchmark_label"]) for row in predictions])
    assert np.array_equal(y,[labels[i] for i in splits["test"]])
    scores = np.asarray([float(row["score"]) for row in predictions])
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    assert len(report["endpoints"]) == 1
    endpoint, entry = next(iter(report["endpoints"].items()))
    assert len(entry["models"]) == 3
    assert all(digest(folder/model["file"]) == model["sha256"] for model in entry["models"])
    assert metrics(y,scores) == entry["all_test"]
    return {"module":report["module"],"run":folder.name,"endpoint":endpoint,"dataset_id":report["dataset_id"],
            "metrics":entry["all_test"],"split_sizes":report["split_sizes"]}


if __name__ == "__main__":
    runs = ROOT/"runs"
    folders = sorted([*runs.glob("*_unidl_cpu"),*runs.glob("*_tabular_cpu")])
    reports = [verify(folder) for folder in folders]
    print(json.dumps(reports,indent=2,allow_nan=False))
