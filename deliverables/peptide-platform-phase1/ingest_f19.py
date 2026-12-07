"""Convert the verified AnOxPePred release to the platform record bundle."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from train_f19 import BLOB_SHA, ENDPOINTS, SOURCE, read_rows

ROOT = Path(__file__).resolve().parent
DATASET = "anoxpepred/p70"
BENCHMARK = "anoxpepred_p70"


def convert(data):
    bundle = {
        "schema_version": "1.0.0", "peptides": [], "targets": [],
        "sources": [{"source_id": BENCHMARK, "source_type": "benchmark_release",
                     "citation": "Olsen et al., AnOxPePred p70",
                     "url": SOURCE, "version": BLOB_SHA,
                     "artifact_sha256": sha256(data.read_bytes()).hexdigest()}],
        "datasets": [{"dataset_id": DATASET, "version": BLOB_SHA,
                      "source_id": BENCHMARK, "data_kind": "processed_benchmark",
                      "label_definitions": [{"endpoint": endpoint, "task_type": "binary_classification",
                                             "definition": f"Upstream {column} binary annotation"}
                                            for column, endpoint in ENDPOINTS.items()]}],
        "experiments": [], "observations": [],
    }
    sources = {}
    split_rows = {"train": [], "validation": [], "test": []}
    for i, row in enumerate(read_rows(data)):
        rid = f"ao_p70_{i}"
        sequence = row["Sequence"]
        source = row["Source"].strip()
        generated = source == "-"
        if not generated:
            source_id = sources.get(source.lower())
            if source_id is None:
                source_id = f"ao_source_{len(sources)}"
                sources[source.lower()] = source_id
                item = {"source_id": source_id, "source_type": "primary_study", "citation": source}
                if source.startswith("10."):
                    item["doi"] = source
                bundle["sources"].append(item)
        split = {"3": "validation", "4": "test"}.get(row["partition"], "train")
        split_rows[split].append(rid)
        bundle["peptides"].append({"peptide_id": rid, "representation": "canonical_linear",
                                   "sequence": sequence, "length": len(sequence),
                                   "topology": "linear", "identity_resolution": "partial"})
        bundle["experiments"].append({
            "experiment_id": rid, "origin": "benchmark_assay_unspecified",
            "source_id": BENCHMARK, "source_record_id": str(i),
            "method_missing_reason": "not_reported",
            "participants": [{"role": "index_peptide", "peptide_id": rid}], "conditions": [],
        })
        for column, endpoint in ENDPOINTS.items():
            label = row[column]
            evidence = {"type": "synthetic_negative" if generated else "benchmark_curated",
                        "source_id": BENCHMARK, "source_record_id": str(i),
                        "label_status": "positive" if label == "1" else "negative"}
            if not generated:
                evidence["assay_reference"] = source_id
            bundle["observations"].append({
                "observation_id": f"{rid}_{column}", "experiment_id": rid, "dataset_id": DATASET,
                "dataset_version": BLOB_SHA, "module_id": "F19", "endpoint": endpoint,
                "measurement": {"raw": {"text": label}, "specificity": "benchmark_aggregated",
                                "normalized": {"kind": "categorical", "value": label}},
                "evidence": evidence,
            })
    return bundle, split_rows


def validate(bundle, splits):
    schema = json.loads((ROOT / "unified_schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(bundle)
    peptides = {r["peptide_id"] for r in bundle["peptides"]}
    experiments = {r["experiment_id"] for r in bundle["experiments"]}
    source_ids = {r["source_id"] for r in bundle["sources"]}
    assigned = [rid for subset in splits.values() for rid in subset]
    if (len(assigned) != len(set(assigned)) or set(assigned) != experiments
            or len(experiments) != len(bundle["experiments"])
            or len(peptides) != len(bundle["peptides"])):
        raise ValueError("Invalid split coverage or repeated identifiers")
    for record in bundle["experiments"]:
        if record["participants"][0]["peptide_id"] not in peptides or record["source_id"] not in source_ids:
            raise ValueError("Dangling experiment reference")
    pairs = Counter((r["experiment_id"], r["endpoint"]) for r in bundle["observations"])
    if len(pairs) != len(experiments) * len(ENDPOINTS) or set(pairs.values()) != {1}:
        raise ValueError("Missing or duplicate endpoint labels")
    for record in bundle["observations"]:
        evidence = record["evidence"]
        if (record["experiment_id"] not in experiments or record["dataset_id"] != DATASET
                or record["dataset_version"] != BLOB_SHA or record["endpoint"] not in ENDPOINTS.values()
                or evidence["source_id"] not in source_ids
                or ("assay_reference" in evidence and evidence["assay_reference"] not in source_ids)):
            raise ValueError("Dangling observation reference")


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle, splits = convert(args.data)
    validate(bundle, splits)
    args.out.mkdir(parents=True)
    write_json(args.out / "splits.json", splits)
    write_json(args.out / "bundle.json", bundle)
    train = set(splits["train"])
    lengths = [r["length"] for r in bundle["peptides"] if r["peptide_id"] in train]
    report = {"dataset_id": DATASET, "version": BLOB_SHA,
              "peptide_count": len(bundle["peptides"]), "observations": len(bundle["observations"]),
              "split_sizes": {k: len(v) for k, v in splits.items()},
              "evidence_counts": dict(Counter(r["evidence"]["type"] for r in bundle["observations"])),
              "training_length": [min(lengths), max(lengths)],
              "bundle_sha256": sha256((args.out / "bundle.json").read_bytes()).hexdigest(),
              "splits_sha256": sha256((args.out / "splits.json").read_bytes()).hexdigest()}
    write_json(args.out / "ingestion_report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
