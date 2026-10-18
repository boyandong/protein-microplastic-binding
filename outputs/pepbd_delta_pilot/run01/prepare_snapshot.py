"""Audit local PepBD and prepare a small component-disjoint mutation pilot. No ML."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psbinder.datasets import stream_pepbd_rows


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, payload):
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Refusing replacement of frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def priority(text, seed):
    return hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()


def components(sequences, distance=2):
    sequences = sorted(set(sequences))
    if not sequences or len({len(s) for s in sequences}) != 1:
        raise ValueError("Components require nonempty equal-length sequences")
    parent = {s: s for s in sequences}
    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    masks = {}
    for sequence in sequences:
        for removed in combinations(range(len(sequence)), distance):
            key = (removed, "".join(aa for i, aa in enumerate(sequence) if i not in removed))
            other = masks.get(key)
            if other is None:
                masks[key] = sequence
            else:
                a, b = find(sequence), find(other)
                parent[max(a, b)] = min(a, b)
    return {s: find(s) for s in sequences}


def robust_pair(a, b, min_gap):
    return a["maximum"] + min_gap <= b["minimum"] or b["maximum"] + min_gap <= a["minimum"]


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/pepbd_delta_pilot/run01")
    args = parser.parse_args()
    config_path = ROOT / "config/pepbd_delta_pilot_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (args.out / "inputs.json").exists():
        raise ValueError("Preparation already frozen; inspect existing inputs, do not rebuild")
    audit, records, pairs, sources = {}, {}, {}, {}
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    for material in config["materials"]:
        path = ROOT / "data/raw/pepbd" / f"Data__{material}.xlsx"
        before = digest(path)
        scores = defaultdict(list)
        valid, rejected_length = 0, 0
        for sequence, score in stream_pepbd_rows(path):
            if len(sequence) != config["sequence_length"] or not math.isfinite(score):
                rejected_length += 1
                continue
            scores[sequence].append(score)
            valid += 1
            if valid % 200000 == 0:
                print(f"Audited {material}: {valid:,} valid source rows", flush=True)
        anchors = heapq.nsmallest(config["anchors_per_material"], scores,
            key=lambda s: priority(material + "|" + s, config["sampling_seed"]))
        selected, raw_pairs = set(anchors), set()
        neighbour_counts = []
        for anchor in anchors:
            neighbours = set()
            for i, original in enumerate(anchor):
                for aa in alphabet:
                    if aa != original:
                        mutant = anchor[:i] + aa + anchor[i+1:]
                        if mutant in scores:
                            neighbours.add(mutant)
            chosen = sorted(neighbours, key=lambda s: priority(material + "|" + s, config["sampling_seed"]))[:config["max_neighbours_per_anchor"]]
            neighbour_counts.append(len(neighbours))
            selected.update(chosen)
            raw_pairs.update(tuple(sorted((anchor, other))) for other in chosen)
        for sequence in sorted(selected):
            values = scores[sequence]
            records[material + ":" + sequence] = {"material": material, "sequence": sequence,
                "target": statistics.median(values), "minimum": min(values), "maximum": max(values),
                "n_source_rows": len(values), "n_distinct_scores": len(set(values)), "anchor": sequence in anchors}
        for a, b in sorted(raw_pairs):
            left, right = records[material + ":" + a], records[material + ":" + b]
            if robust_pair(left, right, config["pair_min_gap"]):
                pairs[material + ":" + a + ":" + b] = {"material": material, "a": material + ":" + a,
                    "b": material + ":" + b, "target_difference": right["target"] - left["target"]}
        audit[material] = {"valid_source_rows": valid, "unique_sequences": len(scores),
            "rows_rejected_after_loader": rejected_length, "multiple_score_sequences": sum(len(set(v)) > 1 for v in scores.values()),
            "score_span_of_repeated_sequences_median": statistics.median(max(v)-min(v) for v in scores.values()),
            "sequences_containing_C_or_P": sum('C' in s or 'P' in s for s in scores),
            "raw_score_range": [min(min(v) for v in scores.values()), max(max(v) for v in scores.values())],
            "anchors": len(anchors), "anchors_with_neighbours": sum(n > 0 for n in neighbour_counts),
            "candidate_pairs": len(raw_pairs), "robust_pairs": sum(p["material"] == material for p in pairs.values())}
        if digest(path) != before:
            raise ValueError("Raw file changed while reading")
        sources[str(path.relative_to(ROOT))] = {"sha256": before, "bytes": path.stat().st_size}
        print(json.dumps({material: audit[material]}, ensure_ascii=True), flush=True)
        del scores
    groups = components(r["sequence"] for r in records.values())
    split_group = {}
    for group in set(groups.values()):
        number = int(priority(group, config["sampling_seed"]), 16) / (2 ** 256)
        split_group[group] = "train" if number < 0.7 else "val" if number < 0.85 else "test"
    for key, record in records.items():
        record.update(id=key, group=groups[record["sequence"]], split=split_group[groups[record["sequence"]]])
    for key, pair in pairs.items():
        a, b = records[pair["a"]], records[pair["b"]]
        if a["group"] != b["group"]:
            raise ValueError("Mutation edge escaped component")
        pair.update(id=key, group=a["group"], split=a["split"])
    counts, failures = {}, []
    for material in config["materials"]:
        counts[material] = {}
        for split in ("train", "val", "test"):
            rr = [r for r in records.values() if r["material"] == material and r["split"] == split]
            pp = [p for p in pairs.values() if p["material"] == material and p["split"] == split]
            counts[material][split] = {"records": len(rr), "pairs": len(pp), "groups": len({r["group"] for r in rr})}
            if len(rr) < config["min_records_per_material_split"][split] or len(pp) < config["min_pairs_per_material_split"][split]:
                failures.append(material + ":" + split + ":insufficient_records_or_pairs")
    largest = max(Counter(groups.values()).values())
    freeze(args.out / "inputs.json", {"protocol": config, "protocol_sha256": digest(config_path), "sources": sources,
        "records": sorted(records.values(), key=lambda r: r["id"]), "pairs": sorted(pairs.values(), key=lambda p: p["id"]),
        "counts": counts, "gate": "GO_LOCAL_SIMULATION_PILOT" if not failures else "BLOCKED_DATA", "failures": failures,
        "n_unique_sequences": len(groups), "n_components": len(set(groups.values())), "largest_component_sequences": largest,
        "label_interpretation": "median_of_recorded_PepBD_scores_not_measured_adsorption",
        "trajectory_ids_available": False, "C0HKC5_scored": False})
    freeze(args.out / "audit.json", {"materials": audit, "split_counts": counts, "failures": failures,
        "source_format": "Sequence,Score; conformation and trajectory identifiers absent",
        "score_differences_are_causal_mutation_effects": False,
        "one_hamming_edge_family_is_one_sampling_neighbourhood_not_independent_experiment": True,
        "licence": "source_repository_Attribution_NonCommercial_4.0; no commercial authorisation inferred"})
    freeze(args.out / "transfer_manifest.json", {"status": "PLAN_ONLY_NO_TRANSFER_OR_DELETION", "files": sources,
        "required_before_local_removal": ["user_approved_exact_paths", "remote_checksum_verified", "remote_readback_verified", "restore_path_recorded"],
        "note": "Original study provenance and licences remain required; no server configured in this pilot"})
    freeze(args.out / "prepare_manifest.json", {"script_sha256": digest(Path(__file__)), "inputs_sha256": digest(args.out / "inputs.json")})
    (args.out / "prepare_snapshot.py").write_bytes(Path(__file__).read_bytes())
    print(json.dumps({"gate": "GO_LOCAL_SIMULATION_PILOT" if not failures else "BLOCKED_DATA", "counts": counts,
        "n_sequences": len(groups), "n_components": len(set(groups.values())), "largest_component": largest}), flush=True)
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
