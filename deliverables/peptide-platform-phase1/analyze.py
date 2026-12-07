"""Return versioned peptide-module results from the verified local models."""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def registry():
    modules = yaml.safe_load((ROOT / "module_registry.yaml").read_text(encoding="utf-8"))["modules"]
    rows = yaml.safe_load((ROOT / "model_registry.yaml").read_text(encoding="utf-8"))["models"]
    return modules, {item["module_id"]: item for item in rows if item.get("local_research_route")}


@lru_cache(maxsize=16)
def classifier_metadata(report_path):
    return load_json(report_path)


def model_catalog():
    modules, classifiers = registry()
    available = {}
    for key, model in classifiers.items():
        report_path = ROOT / model["report"]
        report = classifier_metadata(report_path)
        available[key] = {
            "model_id": model["model_id"], "training_length": classifier_lengths(key, report),
            "endpoints": {name: row["all_test"] for name, row in report["endpoints"].items()},
        }
    available["F24"] = {"training_length": [12, 12], "excluded_residues": ["C", "P"],
                        "supported_targets": ["PS"], "endpoints": {"adsorption_simulation_score": {}}}
    return {"modules": modules, "available_modules": available}


def classifier_lengths(key, report):
    if key == "F19":
        return classifier_metadata(ROOT / "datasets/anoxpepred_p70/ingestion_report.json")["training_length"]
    return report["training_length"]


def verified(path, expected):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Artifact hash mismatch: {path.name}")
    return path


def esm_features(scorer, sequence):
    torch = scorer.torch
    with torch.inference_mode():
        tokens = scorer.tokenizer([sequence], return_tensors="pt", return_special_tokens_mask=True)
        specials = tokens.pop("special_tokens_mask").bool()
        mask = tokens["attention_mask"].bool() & ~specials
        count = mask.sum(1, keepdim=True)
        if int(count.item()) != len(sequence):
            raise ValueError("Unexpected residue token count")
        states = scorer.encoder(**tokens).last_hidden_state
        features = (states * mask.unsqueeze(-1)).sum(1) / count
    if features.shape != (1, 480) or not torch.isfinite(features).all():
        raise ValueError("Encoder feature check failed")
    return features


@lru_cache(maxsize=16)
def load_classifier(report_path):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from train_f19 import classifier

    report = classifier_metadata(report_path)
    with np.load(verified(report_path.parent / "scaler.npz", report["scaler_sha256"]),
                 allow_pickle=False) as scaler:
        mean, std = torch.from_numpy(scaler["mean"]), torch.from_numpy(scaler["std"])
    endpoints = {}
    for endpoint, stats in report["endpoints"].items():
        heads = []
        for entry in stats["models"]:
            head = classifier(480).eval()
            head.load_state_dict(load_file(verified(report_path.parent / entry["file"], entry["sha256"])))
            heads.append(head)
        endpoints[endpoint] = heads
    return mean, std, endpoints


def classifier_result(features, module, model, report):
    import torch

    mean, std, endpoints = load_classifier(ROOT / model["report"])
    x = (features - mean) / std
    output = []
    with torch.inference_mode():
        for endpoint, heads in endpoints.items():
            scores = [head(x).sigmoid().item() for head in heads]
            stats = report["endpoints"][endpoint]["all_test"]
            output.append({"endpoint": endpoint, "value": sum(scores) / len(scores),
                           "value_type": "uncalibrated_classifier_score", "confidence": None,
                           "benchmark_test_auroc": stats["auroc"],
                           "benchmark_test_n": stats["n"], "benchmark_test_positives": stats["positives"]})
    return {**module, "status": "research_prediction", "model_id": model["model_id"],
            "data_source": report["source"], "benchmark": report["dataset_id"],
            "predictions": output}


def f24_result(features, module, scorer):
    torch = scorer.torch
    with torch.inference_mode():
        x = ((features - scorer.mean) / scorer.std).unsqueeze(1)
        target = torch.full((1,), scorer.material, dtype=torch.long)
        values = [head(x, target).item() for head in scorer.heads]
    return {**module, "status": "experimental_simulation_prediction",
            "model_id": scorer.metadata["model_id"], "target": "PS",
            "predictions": [{"endpoint": "adsorption_simulation_score", "value": sum(values) / len(values),
                             "value_type": "simulation_proxy", "confidence": None,
                             "direction": "lower score is more favorable within PS"}]}


@lru_cache(maxsize=16)
def evidence_index(bundle_path, expected):
    bundle = load_json(verified(bundle_path, expected))
    sequences = {row["peptide_id"]: row["sequence"] for row in bundle["peptides"]}
    refs = {item["source_id"]: item["citation"] for item in bundle["sources"]}
    by_sequence = defaultdict(list)
    for record in bundle["observations"]:
        if record["experiment_id"] in sequences:
            evidence = record["evidence"]
            by_sequence[sequences[record["experiment_id"]]].append({
                "endpoint": record["endpoint"], "label": evidence["label_status"],
                "evidence_type": evidence["type"], "source_record_id": evidence["source_record_id"],
                "reference": refs.get(evidence.get("assay_reference") or evidence["source_id"]),
            })
    return by_sequence


def benchmark_evidence(bundle_path, expected, sequence):
    matches = evidence_index(bundle_path, expected).get(sequence, [])
    return {"status": "benchmark_match" if matches else "no_exact_benchmark_match",
            "matches": matches}


@lru_cache(maxsize=1)
def load_scorer(directory):
    from psbinder.ranking import Scorer
    return Scorer(directory, "cpu")


def analyze(sequence, selected, target, encoder_dir):
    modules, classifiers = registry()
    ids = list(dict.fromkeys(selected)) if selected else list(modules)
    if any(key not in modules for key in ids):
        raise ValueError("Unknown module ID")
    sequence = sequence.strip().upper()
    if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence):
        raise ValueError("Input must be a non-empty canonical amino-acid sequence")
    index_path = ROOT / "datasets" / "anoxpepred_p70" / "ingestion_report.json"
    index = classifier_metadata(index_path) if "F19" in ids else None
    out = []
    scorer = features = None
    for key in ids:
        cfg = modules[key]
        result = {"module_id": key, "name": cfg["name"], "data_status": cfg["data_status"],
                  "model_status": cfg["model_status"], "endpoints": cfg["supported_endpoints"],
                  "predictions": [],
                  "evidence": {"status": "not_indexed", "matches": []}}
        if key == "F19":
            result["evidence"] = benchmark_evidence(index_path.parent / "bundle.json",
                                                    index["bundle_sha256"], sequence)
        if key in classifiers:
            model = classifiers[key]
            report_path = ROOT / model["report"]
            report = classifier_metadata(report_path)
            if key != "F19":
                result["evidence"] = benchmark_evidence(report_path.parent / "bundle.json",
                                                        report["files"]["bundle.json"], sequence)
                if "target" in model:
                    result["target"] = model["target"]
            low, high = result["training_length"] = classifier_lengths(key, report)
            status = "ready" if low <= len(sequence) <= high else "outside_training_length"
        elif key == "F24":
            result["training_length"] = [12, 12]
            result["excluded_residues"] = ["C", "P"]
            if target is None:
                status = "target_required"
                result["supported_targets"] = ["PS"]
            elif target != "PS":
                status = "unsupported_target"
                result["supported_targets"] = ["PS"]
            elif len(sequence) != 12 or set(sequence) & {"C", "P"}:
                status = "outside_training_domain"
            else:
                status = "ready"
        elif cfg["data_status"] == "restricted_inventory":
            status = "inventory_only"
        elif cfg["model_status"] == "research_trained":
            status = "research_trained_not_routed"
        else:
            status = "awaiting_training"
        if status == "ready":
            if encoder_dir is None:
                status = "encoder_required"
            else:
                if scorer is None:
                    scorer = load_scorer(encoder_dir)
                    features = esm_features(scorer, sequence)
                result = (classifier_result(features, result, model, report)
                          if key in classifiers else f24_result(features, result, scorer))
                scored = {p["endpoint"] for p in result["predictions"]}
                result["pending_endpoints"] = [endpoint for endpoint in result["endpoints"] if endpoint not in scored]
                out.append(result)
                continue
        out.append({**result, "status": status})
    return {"schema_version": "1.0.0", "sequence_length": len(sequence),
            "module_count": len(out), "modules": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence")
    parser.add_argument("--module", action="append", help="Repeat to select specific modules")
    parser.add_argument("--material", help="Material for F24")
    parser.add_argument("--encoder-dir", type=Path)
    args = parser.parse_args()
    try:
        result = analyze(args.sequence, args.module, args.material, args.encoder_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
