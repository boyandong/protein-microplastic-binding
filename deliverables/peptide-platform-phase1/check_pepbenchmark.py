"""Inventory local PepBenchmark files against the pinned Phase 1 mapping."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def inventory(dataset_root):
    dataset_root = dataset_root.resolve()
    with (ROOT / "dataset_mapping.csv").open(encoding="utf-8", newline="") as stream:
        mapping = list(csv.DictReader(stream))
    output = []
    for row in mapping:
        entry = {key: row[key] for key in ("dataset_id", "module_id", "endpoint", "version", "import_status")}
        expected = row["data_files"].split("|") if row["data_files"] else []
        files = []
        for name in expected:
            local = (dataset_root / name).resolve()
            if not local.is_relative_to(dataset_root):
                raise ValueError(f"Dataset path leaves the supplied root: {name}")
            payload = {"path": name, "present": local.is_file()}
            if payload["present"]:
                with local.open("rb") as stream:
                    payload["sha256"] = file_digest(stream, "sha256").hexdigest()
                payload["size_bytes"] = local.stat().st_size
            files.append(payload)
        if expected:
            state = ("local_files_present_unverified" if all(x["present"] for x in files)
                     else "local_files_missing")
        else:
            state = row["import_status"]
        output.append({**entry, "state": state, "files": files})
    return {"dataset_count": len(output),
            "note": "File presence and hashes do not establish release identity, labels or split readiness.",
            "datasets": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    print(json.dumps(inventory(parser.parse_args().dataset_root), indent=2, allow_nan=False))
