#!/usr/bin/env python3
"""Repeated grouped evaluation on the peptide and whole-protein datasets.

Run with the isolated interpreter (it has numpy, sklearn, openpyxl and torch):

    D:\\moringa-venv\\Scripts\\python.exe tools\\grouped_evaluation.py

Reports mean +/- spread over repeated grouped splits, with shuffled controls and
condition ablations, and prints the split provenance next to every number.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

import numpy as np  # noqa: E402

from psbinder.datasets import load_psbinder  # noqa: E402
from psbinder.embeddings import EmbeddingCache  # noqa: E402
from psbinder.esm_worker import embed_sequences  # noqa: E402
from psbinder.evaluation import (  # noqa: E402
    Arm,
    evaluate_arms,
    leakage_for,
    prior_only_arm,
    write_report,
)
from psbinder.inputs import load_config  # noqa: E402
from psbinder.pipeline import constants_from_config  # noqa: E402
from psbinder.pla_corona import load_pla_corona  # noqa: E402

REPEATS = 3


def embed(sequences, backend="esm", cache_dir="cache/embeddings_esm"):
    unique = sorted({s for s in sequences if s})
    cache = EmbeddingCache(ROOT / cache_dir, enabled=True)
    started = time.time()
    result = embed_sequences(unique, backend, cache=cache)
    print(f"    embeddings: {len(result['embeddings'])} unique sequences, "
          f"{result.get('n_computed')} computed, {result.get('n_from_cache')} cached, "
          f"{time.time() - started:.1f}s")
    if not result["ok"]:
        print(f"    embedding FAILED: {result['error']}")
        return None
    return result["embeddings"]


def summarise(title, arm_results, provenance, leakage):
    print(f"\n{title}")
    print(f"  samples {provenance['n_samples']}  positives {provenance['label_balance']['positive']}"
          f"  negatives {provenance['label_balance']['negative']}")
    print(f"  split: {provenance['split_strategy']}, {provenance['repeats']} repeats, "
          f"{provenance['grouping_unit']}")
    hard = [item for item in leakage if item.startswith("GROUP LEAKAGE")]
    print(f"  leakage: {len(hard)} GROUP LEAKAGE, {len(leakage) - len(hard)} related-group findings")
    print(f"  {'arm':<34} {'AUROC mean':>10} {'spread':>8}  features")
    for result in arm_results:
        mean = "n/a" if result.auroc_mean is None else f"{result.auroc_mean:.3f}"
        spread = "n/a" if result.auroc_std is None else f"{result.auroc_std:.3f}"
        print(f"  {result.arm:<34} {mean:>10} {spread:>8}  {result.n_features}")


def main() -> int:
    config = load_config(ROOT / "config" / "ps_v2.json")
    constants = constants_from_config(config)
    payload = {"repeats": REPEATS, "datasets": {}}

    # ------------------------------------------------------------------
    # Peptide dataset: PSBinder, sequence-cluster held out
    # ------------------------------------------------------------------
    print("=" * 84)
    print("PSBinder peptides (positive vs weak-negative), sequence-cluster held out")
    peptides, _report = load_psbinder()
    peptide_embeddings = embed([s.sequence for s in peptides])
    if peptide_embeddings is not None:
        arms = [
            Arm("prior_only", use_prior=False, description="mechanism prior index, no training"),
            Arm("composition_only", use_embedding=False, description="amino-acid composition MLP"),
            Arm("esm_only", use_embedding=True, description="ESM-2 embedding MLP, no prior"),
            Arm("prior_plus_esm", use_prior=True, use_embedding=True,
                description="prior + bounded learned residual on ESM-2"),
            Arm("prior_plus_shuffled_esm", use_prior=True, use_embedding=True,
                description="control: prior + residual on shuffled ESM embeddings"),
        ]
        results, provenance = evaluate_arms(
            peptides, arms, peptide_embeddings, constants,
            strategy="sequence_cluster", repeats=REPEATS, shuffle_embedding=False,
        )
        # Replace the untrained prior arm with the direct computation.
        prior_arm = prior_only_arm(peptides, constants, "sequence_cluster", REPEATS)
        results = [prior_arm] + [r for r in results if r.arm != "prior_only"]
        shuffled_prior = prior_only_arm(peptides, constants, "sequence_cluster", REPEATS)
        shuffled_emb_results, _ = evaluate_arms(
            peptides, [Arm("prior_plus_shuffled_esm", use_prior=True, use_embedding=True,
                           description="control: shuffled ESM embeddings")],
            peptide_embeddings, constants, strategy="sequence_cluster",
            repeats=REPEATS, shuffle_embedding=True,
        )
        control = shuffled_emb_results[0]
        results = [r for r in results if r.arm != "prior_plus_shuffled_esm"]
        control.arm = "prior_plus_shuffled_esm"
        results.append(control)
        leakage = leakage_for(peptides, "sequence_cluster")
        summarise("PSBinder", results, provenance, leakage)
        payload["datasets"]["psbinder"] = {
            "provenance": provenance,
            "leakage": leakage,
            "arms": [r.as_dict() for r in results],
            "notes": [
                "labels are positive-versus-weak-negative, not binder-versus-non-binder",
                "the split is sequence-cluster held out, so this measures generalisation to unseen peptides",
            ],
        }
        del shuffled_prior

    # ------------------------------------------------------------------
    # Whole-protein microplastic dataset: PLA corona, family held out
    # ------------------------------------------------------------------
    print()
    print("=" * 84)
    print("PLA corona (whole proteins, real microplastic), protein held out")
    pla_samples, pla_report = load_pla_corona(cache_directory=ROOT / "cache/http")
    print(f"  loaded {len(pla_samples)} samples, "
          f"{pla_report.n_sequences_fetched} sequences")
    pla_embeddings = embed([s.sequence for s in pla_samples])  # deduplicated inside embed()
    if pla_embeddings is not None:
        pristine = [s for s in pla_samples if s.conditions.get("surface_state") == "pristine"]
        arms = [
            Arm("esm_only", use_embedding=True, description="ESM-2 embedding MLP"),
            Arm("prior_plus_esm", use_prior=True, use_embedding=True,
                description="prior + bounded learned residual on ESM-2"),
            Arm("esm_plus_polymer", use_embedding=True, use_polymer=True,
                description="ESM-2 + plastic descriptors"),
            Arm("esm_plus_environment", use_embedding=True, use_environment=True,
                description="ESM-2 + environment descriptors"),
            Arm("esm_plus_polymer_environment", use_embedding=True, use_polymer=True,
                use_environment=True,
                description="ESM-2 + plastic + environment (the full model)"),
            Arm("prior_plus_esm_full", use_prior=True, use_embedding=True, use_polymer=True,
                use_environment=True, description="prior + residual + plastic + environment"),
        ]
        results, provenance = evaluate_arms(
            pristine, arms, pla_embeddings, constants,
            strategy="family", repeats=REPEATS,
        )
        prior_arm = prior_only_arm(pristine, constants, "family", REPEATS)
        control_results, _ = evaluate_arms(
            pristine, [Arm("esm_only_shuffled", use_embedding=True,
                           description="control: shuffled ESM embeddings")],
            pla_embeddings, constants, strategy="family", repeats=REPEATS,
            shuffle_embedding=True,
        )
        control = control_results[0]
        control.arm = "esm_only_shuffled_control"
        results = [prior_arm] + results + [control]
        leakage = leakage_for(pristine, "family")
        summarise("PLA corona, pristine (corona-enriched vs not)", results, provenance, leakage)
        payload["datasets"]["pla_corona_pristine"] = {
            "provenance": provenance,
            "leakage": leakage,
            "arms": [r.as_dict() for r in results],
            "notes": [
                "endpoint is corona enrichment relative to pure plasma, not an adsorbed amount",
                "tier is EXPERIMENTAL_INDIRECT: this can never calibrate a probability",
                "the environment fields (pH, ionic strength, temperature) are not stated in the source, "
                "so the environment arm carries only missingness flags here; that is reported rather than "
                "silently treated as an effect",
            ],
        }

    out = ROOT / "outputs" / "grouped_evaluation"
    write_report(out / "evaluation.json", payload)
    print(f"\nWrote {out / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
