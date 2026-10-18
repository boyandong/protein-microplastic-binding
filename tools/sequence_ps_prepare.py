"""Freeze PS sequence experiment inputs/splits, without fitting or reading outcomes."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psbinder.datasets import load_bad2, load_bad_identities, load_psbinder, read_fasta
from psbinder.homology_firewall import align_pair, build_graph


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Frozen artifact differs; refusing replacement: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/sequence_ps_v1/run01")
    args = parser.parse_args()
    config_path = ROOT / "config/sequence_ps_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    challenge = read_fasta(ROOT / config["challenge_fasta"])[0][1]
    rows, report = load_psbinder(ROOT / "data/raw")
    if len(rows) != 208 or len({s.sequence for s in rows}) != len(rows):
        raise ValueError("Unexpected PSBinder source cardinality or duplicate sequences")
    excluded, retained = [], []
    for row in rows:
        pair = align_pair(row.sample_id, row.sequence, "challenge", challenge)
        data = {"id": row.sample_id, "sequence": row.sequence, "label": int(row.label),
                "tier": row.tier, "challenge_s_short": pair.s_short}
        (excluded if pair.s_short >= config["challenge_exclusion_s_short"] else retained).append(data)
    graph = build_graph({r["id"]: r["sequence"] for r in retained}, config["split_group_s_short"])
    components = graph.components()
    groups = {}
    for row in retained:
        row["group"] = components[row["id"]]
        groups.setdefault(row["group"], []).append(row)
    mixed = [g for g, rs in groups.items() if len({r["label"] for r in rs}) != 1]
    if mixed:
        raise ValueError("Mixed-label near-duplicate groups require protocol revision before fitting")
    split_map = {}
    rng = random.Random(config["split_seed"])
    for label in (0, 1):
        selected = sorted(g for g, rs in groups.items() if rs[0]["label"] == label)
        rng.shuffle(selected)
        n_train = int(len(selected) * config["split_fractions"][0])
        n_val = int(len(selected) * config["split_fractions"][1])
        for i, group in enumerate(selected):
            split_map[group] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    for row in retained:
        row["split"] = split_map[row["group"]]
    cross = [p for p in graph.pairs if split_map[components[p.query]] != split_map[components[p.target]]]
    if any(p.s_short >= config["split_group_s_short"] for p in cross):
        raise ValueError("Cross-split firewall failure")
    if any(len({r["label"] for r in retained if r["split"] == split}) != 2 for split in ("train", "val", "test")):
        raise ValueError("A split lacks a class")
    source_paths = [ROOT / "data/raw/psbinder/positive.txt", ROOT / "data/raw/psbinder/negative.txt",
                    ROOT / config["challenge_fasta"], config_path]
    inputs = {"protocol": config, "protocol_sha256": sha(config_path),
              "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
              "records": sorted(retained, key=lambda r: r["id"]), "excluded": excluded,
              "challenge": {"id": "C0HKC5_candidate", "sequence": challenge,
                            "sequence_sha256": hashlib.sha256(challenge.encode()).hexdigest(),
                            "used_in_training": False, "known_positive_not_blind": True},
              "split_counts": {s: dict(Counter(r["label"] for r in retained if r["split"] == s)) for s in ("train", "val", "test")},
              "max_cross_split_s_short": max((p.s_short for p in cross), default=0),
              "n_groups": len(groups), "independent_study_validation": False,
              "warning": "single published compilation; library identities unavailable; weak controls; no particle labels"}
    freeze(args.out / "inputs.json", inputs)
    identities, _ = load_bad_identities(ROOT / "data/processed/bad_identity_sequences.json")
    bad, _ = load_bad2(ROOT / "data/raw", identities=identities)
    materials = ["PS", "PE", "PP", "PET", "PMMA", "PTFE"]
    audit = {"bad2_total_rows": len(bad), "bad2_reference_sequences": len({r.sequence for r in bad if r.sequence}),
             "bad2_studies": len({r.group_keys["study"] for r in bad}),
             "bad2_by_material": {m: {"rows": sum(r.polymer == m for r in bad),
                 "reference_sequences": len({r.sequence for r in bad if r.polymer == m}),
                 "studies": len({r.group_keys["study"] for r in bad if r.polymer == m})} for m in materials},
             "bad2_target_particle_eligible_rows": 0,
             "bad2_exclusion": "flat surfaces; reference/construct and multichain identity limits; not particle labels",
             "psbinder_rows": len(rows), "psbinder_retained": len(retained), "psbinder_excluded_near_challenge": len(excluded),
             "gate": "GO_PROXY_EXPERIMENT_ONLY", "common_microplastic_release": "NOT_VALIDATED"}
    freeze(args.out / "data_audit.json", audit)
    print(json.dumps({"gate": audit["gate"], "retained": len(retained), "excluded": len(excluded),
                      "split_counts": inputs["split_counts"], "out": str(args.out)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
