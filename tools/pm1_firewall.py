"""PM-1 amendment 1 — resolve the sequences and build the Stage-1-style homology firewall.

Why this tool exists
--------------------
The PM-0 audit used a **single-accession** identity rule for the material panel, because that
deposit ships accessions and no search FASTA, so two accessions in one group cannot be shown to
be one sequence. The PI has ruled that this is not good enough for the primary split, and the
ruling is right: a single accession is evidence about *identity*, not about *similarity*, and a
protein-held-out comparison is only a protein-generalisation test if the held-out proteins are
not near-duplicates of the training ones.

So this tool does what Stage 0.6 does, on this dataset's own proteins:

1. resolve every eligible accession to a sequence and freeze accession → sequence → sha256;
2. exclude the accessions that genuinely cannot be resolved, without substituting a homologue;
3. build the exact all-vs-all similarity graph
   ``S_short(a, b) = N_identical(a, b) / min(len(a), len(b))`` with the project's validated
   parasail exact Smith-Waterman configuration;
4. threshold at ``S_short >= 0.30`` into **connected components**, which are the split units,
   so a chain of near-duplicates cannot straddle a fold;
5. deal whole components to folds and verify the hard invariant
   ``max cross-fold S_short < 0.30`` with zero violations.

If too few proteins survive to support the experiment the tool says so and refuses to produce a
split, rather than quietly weakening the threshold.

Output: ``outputs/pm1/firewall.json`` — the frozen provenance and split artifact that the PM-1
runner consumes. The runner never recomputes any of this.

Usage
-----
    python tools/pm1_firewall.py                 # resolve (cached), build, verify, write
    python tools/pm1_firewall.py --offline       # refuse to fetch; use only the cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import homology_firewall as firewall  # noqa: E402
from psbinder import pmtask  # noqa: E402

OUTPUT = ROOT / "outputs/pm1/firewall.json"

#: Declared before the run. Five repeated 5-fold partitions, one per seed, so the primary
#: comparison is reported over 25 held-out folds while every repeat uses the same frozen graph.
OUTER_FOLDS = 5
OUTER_SEEDS = (20260921, 20260922, 20260923, 20260924, 20260925)

#: The smallest number of protein entities that could support a protein-held-out comparison at
#: all. Below this the tool refuses to emit a split: a "firewall" over a handful of proteins is
#: not a firewall, it is a coincidence, and the honest answer is to stop and report.
MINIMUM_PROTEINS_FOR_SPLIT = 60


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve(root: Path | None = None, offline: bool = False) -> dict:
    """Resolve the eligible accessions to sequences, with full provenance."""
    tensor = pmtask.load_material_panel_tensor(root=root, identity="single_accession")
    accessions = sorted(tensor.proteins)
    resolution = pmtask.resolve_sequences(accessions)
    sequences = resolution["sequences"]
    unresolved = sorted(set(accessions) - set(sequences))
    # A deliberate second pass over the unresolved accessions: the stream endpoint is queried in
    # batches, and an accession that a batch silently dropped would otherwise be recorded as
    # unresolvable when it is merely unreturned.
    if unresolved and not offline:
        confirmation = pmtask.resolve_sequences(unresolved)
        recovered = confirmation["sequences"]
        if recovered:
            sequences.update(recovered)
            unresolved = sorted(set(accessions) - set(sequences))
    provenance = {
        accession: {
            "sequence_sha256": sha256(sequences[accession]),
            "length": len(sequences[accession]),
        }
        for accession in sorted(sequences)
    }
    return {
        "n_eligible_single_accession": len(accessions),
        "n_resolved": len(sequences),
        "n_unresolved": len(unresolved),
        "unresolved_accessions": unresolved,
        "unresolved_rule": "excluded from every fold; never substituted by a homologue, never "
                           "imputed, never assigned a sequence",
        "resolution_rule": "UniProtKB stream by accession, reviewed and unreviewed, through the "
                           "project's content-addressed HTTP cache; the request is reproducible "
                           "from disk so a rerun is not a new network event",
        "sequence_sha256_by_accession": provenance,
        "sequences": sequences,
        "provenance_hash": sha256(json.dumps(provenance, sort_keys=True)),
    }


def build(sequences: dict[str, str], threshold: float = firewall.FIREWALL_THRESHOLD) -> dict:
    """Build the similarity graph, its components, the folds, and verify the hard invariant."""
    graph = firewall.build_graph(sequences, threshold=threshold, progress_every=0)
    components = graph.components()
    component_of = dict(components)
    # The verification needs a fold assignment; a single representative seed is enough to
    # establish the invariant, because the invariant holds only if the *partition* respects
    # components and any component-respecting partition will do. Every declared seed is verified
    # separately below.
    verification = {}
    for seed in OUTER_SEEDS:
        fold_of = firewall.assign_folds_by_component(component_of, OUTER_FOLDS, seed)
        check = firewall.verify_firewall(graph.pairs, fold_of, threshold=threshold)
        verification[str(seed)] = {
            "seed": seed,
            "fold_sizes": {str(fold): int(sum(1 for value in fold_of.values() if value == fold))
                           for fold in range(OUTER_FOLDS)},
            "max_cross_fold_s_short": check["max_cross_fold_s_short"],
            "n_violations": check["n_violations"],
            "n_cross_fold_pairs": check["n_cross_fold_pairs"],
            "passes": check["passes"],
            "fold_of": fold_of,
        }

    size_distribution = graph.size_distribution()
    largest = max(size_distribution) if size_distribution else 0
    return {
        "threshold": threshold,
        "threshold_name": firewall.FIREWALL_NAME,
        "similarity": "S_short = N_identical / min(len(a), len(b))",
        "aligner": "parasail exact Smith-Waterman, project-validated configuration "
                   "(see psbinder.homology_firewall)",
        "implementation": "psbinder.homology_firewall, the same module Stage 1 binds to",
        "n_proteins": len(sequences),
        "n_pairs_examined": len(graph.pairs),
        "n_edges_at_or_above_threshold": len(graph.edges),
        "n_components": len(set(component_of.values())),
        "component_size_distribution": size_distribution,
        "largest_component": largest,
        "component_of": component_of,
        "verification": verification,
        "max_cross_fold_s_short_over_seeds": max(
            entry["max_cross_fold_s_short"] for entry in verification.values()),
        "total_violations_over_seeds": sum(entry["n_violations"]
                                           for entry in verification.values()),
        "all_seeds_pass": all(entry["passes"] for entry in verification.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(OUTPUT))
    parser.add_argument("--offline", action="store_true",
                        help="do not fetch; use only what is already cached")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse the sequences already recorded in the output artifact")
    arguments = parser.parse_args(argv)

    out = Path(arguments.out)
    resolved = None
    if arguments.reuse and out.is_file():
        previous = json.loads(out.read_text(encoding="utf-8"))
        if previous.get("resolution", {}).get("sequences"):
            resolved = previous["resolution"]
            print(f"reusing {resolved['n_resolved']} sequences from {str(out)!a}")

    if resolved is None:
        print("resolving sequences", flush=True)
        resolved = resolve(offline=arguments.offline)
        print(f"  {resolved['n_resolved']} of {resolved['n_eligible_single_accession']} "
              f"resolved; {resolved['n_unresolved']} unresolved", flush=True)
        if resolved["n_unresolved"]:
            print(f"  unresolved: {resolved['unresolved_accessions']}", flush=True)

    sequences = resolved["sequences"]
    if len(sequences) < MINIMUM_PROTEINS_FOR_SPLIT:
        print(f"\nBLOCKER: only {len(sequences)} proteins resolved to a sequence, below the "
              f"declared minimum of {MINIMUM_PROTEINS_FOR_SPLIT}. Refusing to emit a split: a "
              "homology firewall over too few proteins is not a firewall. Report the blocker "
              "rather than weakening the threshold.", file=sys.stderr)
        return 2

    print("building the homology graph", flush=True)
    built = build(sequences)
    print(f"  {built['n_pairs_examined']} pairs, {built['n_edges_at_or_above_threshold']} "
          f"edges, {built['n_components']} components "
          f"(largest {built['largest_component']})", flush=True)
    print(f"  max cross-fold S_short {built['max_cross_fold_s_short_over_seeds']}, "
          f"violations {built['total_violations_over_seeds']}, "
          f"all seeds pass {built['all_seeds_pass']}", flush=True)

    payload = {
        "stage": "MORINGA-PM-1-AMENDMENT-1-HOMOLOGY-FIREWALL",
        "purpose": "the frozen split artifact PM-1 consumes; the runner recomputes none of it",
        "dataset": "pride_pxd061584_material_panel",
        "outer_folds": OUTER_FOLDS,
        "outer_seeds": list(OUTER_SEEDS),
        "minimum_proteins_for_split": MINIMUM_PROTEINS_FOR_SPLIT,
        "resolution": resolved,
        "firewall": built,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {str(out)!a}")
    return 0 if built["all_seeds_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
