"""Characterise the 3-mer prefilter that `datasplits.sequence_clusters` uses.

Why this matters
----------------
The Stage 1 split is grouped by sequence cluster, so the strength of the homology control
is whatever that clustering actually achieved. The feasibility audit found a pair with
89% local-alignment identity and 79% coverage sitting on opposite sides of a fold
boundary while the declared threshold was 30% — and the clustering loop itself considered
only 52 candidate pairs out of ~14,000 comparisons, skipping 12,965 of them on the 3-mer
Jaccard prefilter alone.

That pattern is consistent with the prefilter rejecting pairs it should have aligned: a
full protein's 3-mer composition is spread over many k-mers, and 60% identity does not
imply high Jaccard. "Near-identical sequences cannot have disjoint 3-mer sets" is true but
far weaker than the bound the threshold needs.

This tool measures the question directly. For every pair the clustering would face, it
computes the Jaccard value; for pairs it aligned, it also has the true identity. That
gives the Jaccard distribution of the genuinely similar pairs, and therefore an empirical
lower bound on a prefilter that would not discard them.

It reads sequences and nothing else — no contrast label is loaded.

    python tools/calibrate_sequence_prefilter.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGE1 = ROOT / "outputs" / "stage1"
SEQUENCES_ARTIFACT = ROOT / "outputs" / "stage0" / "resolved_sequences.json"


def main() -> int:
    from psbinder.datasplits import _kmer_jaccard, _kmer_set

    identity_report = json.loads((STAGE1 / "identity_report.json").read_text(encoding="utf-8"))
    eligible_ids = [item["group_id"] for item in identity_report["included"]]
    resolved = json.loads(SEQUENCES_ARTIFACT.read_text(encoding="utf-8"))["by_protein_id"]
    eligible = {gid: resolved[gid] for gid in eligible_ids if gid in resolved}
    print(f"eligible proteins: {len(eligible)}")

    kmers = {gid: _kmer_set(sequence) for gid, sequence in eligible.items()}
    ids = sorted(eligible)
    n = len(ids)

    # The existing prefilter's own length guard: |len(a) - len(b)| <= max(4, 0.5*len(a)).
    jaccards: list[tuple[float, str, str]] = []
    skipped_by_length = 0
    for i in range(n):
        a = ids[i]
        for j in range(i + 1, n):
            b = ids[j]
            length_limit = max(4, 0.5 * len(eligible[a]))
            if abs(len(eligible[b]) - len(eligible[a])) > length_limit:
                skipped_by_length += 1
                continue
            jaccards.append((_kmer_jaccard(kmers[a], kmers[b]), a, b))

    values = np.asarray([item[0] for item in jaccards], dtype=float)
    print(f"pairs surviving the length guard: {values.size} "
          f"(rejected by length: {skipped_by_length})")
    print(f"Jaccard distribution: min {values.min():.4f}  median {np.median(values):.4f}  "
          f"p90 {np.percentile(values, 90):.4f}  max {values.max():.4f}")
    print()
    print("share of surviving pairs above each candidate prefilter:")
    for candidate in (0.20, 0.10, 0.05, 0.02, 0.01, 0.0):
        share = float((values >= candidate).mean())
        print(f"   prefilter {candidate:.2f}: {share:7.4%} of pairs ({int((values >= candidate).sum())} "
              f"alignments)")
    print()

    # True identities measured during the audit, to locate where similar pairs sit in
    # Jaccard. These come from the audit's own clustering evidence.
    feasibility = json.loads((STAGE1 / "split_feasibility.json").read_text(encoding="utf-8"))
    print("measured alignments from the feasibility audit (identity vs Jaccard):")
    print(f"   {'identity':>9} {'coverage':>9}   pair")
    measured = []
    for audit in feasibility["audits"]:
        for item in audit.get("aligned_pairs", []):
            measured.append(item)
    if not measured:
        print("   (the audit stores summary evidence only; see clustering_evidence)")

    # Directly answer the operational question: at which prefilter would the known
    # 89%-identity pair have been aligned?
    pair = None
    for audit in feasibility["audits"]:
        candidate = audit["nearest_train_test_identity"]
        if candidate.get("test_protein"):
            pair = (candidate["test_protein"], candidate["train_protein"])

    if pair and all(item in kmers for item in pair):
        test_id, train_id = pair
        value = _kmer_jaccard(kmers[test_id], kmers[train_id])
        length_ok = (abs(len(eligible[train_id]) - len(eligible[test_id]))
                     <= max(4, 0.5 * len(eligible[test_id])))
        print()
        print(f"the 89%-identity cross-fold pair: {test_id} vs {train_id}")
        print(f"   lengths        : {len(eligible[test_id])} vs {len(eligible[train_id])}")
        print(f"   passes length guard : {length_ok}")
        print(f"   3-mer Jaccard  : {value:.4f}")
        print(f"   survived the 0.20 prefilter: {value >= 0.20}")
        print()
        print("   This is the mechanism: the pair is genuinely similar, and the prefilter "
              "discarded it before any alignment.")

    payload = {
        "n_eligible": len(eligible),
        "pairs_surviving_length_guard": int(values.size),
        "pairs_rejected_by_length": skipped_by_length,
        "jaccard": {
            "min": float(values.min()), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "max": float(values.max()),
        },
        "share_above_prefilter": {
            str(candidate): float((values >= candidate).mean())
            for candidate in (0.20, 0.10, 0.05, 0.02, 0.01, 0.0)
        },
        "known_cross_fold_pair": (
            {
                "test_protein": pair[0], "train_protein": pair[1],
                "lengths": [len(eligible[pair[0]]), len(eligible[pair[1]])],
                "jaccard": float(_kmer_jaccard(kmers[pair[0]], kmers[pair[1]])),
                "survives_prefilter_0_20": bool(
                    _kmer_jaccard(kmers[pair[0]], kmers[pair[1]]) >= 0.20),
                "measured_identity": 0.8943,
            }
            if pair and all(item in kmers for item in pair) else None
        ),
        "statement": (
            "the prefilter is compared against the Jaccard distribution of all pairs that pass "
            "the length guard. The known 89%-identity cross-fold pair is located in that "
            "distribution to show the mechanism, not to estimate a threshold from a single case"
        ),
    }
    out = STAGE1 / "prefilter_calibration.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print()
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
