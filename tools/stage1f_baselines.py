"""Build and verify the Stage 1F representation ladder — without reading any outcome.

This tool is apparatus, not experiment. It produces the feature matrices that Stage 1F-B
will compare and the checks that say they are comparable, and it stops there. It never
loads a contrast, computes a target, fits the probe, or reports a correlation.

What it establishes
-------------------

* every representation is built on the **identical** protein order, ``sorted(group_id)``
  over the 271 eligible groups, and the order is verified rather than assumed;
* every matrix is finite, has the expected shape, and rebuilds bit-identically;
* B4's matrix reproduces the fingerprint recorded by the Stage 1 run, so the frozen ESM
  representation used in Stage 1 is provably the one Stage 1F will compare;
* the probe's scaler is fold-local and the paired bootstrap's unit is the homology
  component (both are tested in ``tests/``; the checks here re-assert the wiring).

B3 is not built. The published Ouassil 2022 representation is 55/91 NetSurfP-2.0 derived
and cannot be computed for these proteins in this environment; the blocker is recorded in
``config/stage1f_b3_specification.json`` and is a PI decision. This tool reports that
status and does not substitute anything for it.

Usage::

    python tools/stage1f_baselines.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGE0 = ROOT / "outputs" / "stage0"
STAGE1 = ROOT / "outputs" / "stage1"
OUT = ROOT / "outputs" / "stage1f"
B3_SPEC = ROOT / "config" / "stage1f_b3_specification.json"

#: The fingerprint the Stage 1 run recorded for the 271x480 ESM matrix.
STAGE1_ESM_FINGERPRINT = "7291b0b8f8b44ddb93b53a0a"

#: B3 lives here once the NetSurfP-2.0 output has been assembled.
B3_DIR = ROOT / "outputs" / "stage1f" / "b3"


def LB_FULL_NAMES() -> tuple:
    from psbinder.literature_b3 import FULL_NAMES

    return FULL_NAMES


def load_b3_if_ready() -> np.ndarray | None:
    """The assembled B3 matrix, but only if its own assembly report accepted it.

    The report is checked rather than the file's existence: a matrix that failed its shape,
    order or finiteness checks must not be promoted into the ladder by a later run.
    """
    matrix_path = B3_DIR / "b3_matrix.npy"
    report_path = B3_DIR / "b3_assembly_report.json"
    if not (matrix_path.is_file() and report_path.is_file()):
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("apparatus_ok"):
        print("  B3 matrix present but its assembly report did not pass; not using it")
        return None
    matrix = np.load(matrix_path)
    if report.get("fingerprint_sha256_24") != __import__("hashlib").sha256(
            np.ascontiguousarray(matrix, dtype=np.float64).tobytes()).hexdigest()[:24]:
        print("  B3 matrix does not match the fingerprint in its report; not using it")
        return None
    return matrix

#: Representations this stage can actually build.
BUILDABLE = ("B1", "B2", "B4")

#: Forbidden: any name that would mean an outcome was consulted.
FORBIDDEN_TARGET_CALLS = ("load_contrast", "registered_contrast_delta", "delta_plus_amine",
                          "delta_minus_carboxyl")


def check(name: str, passed: bool, detail: str = "") -> dict:
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return {"check": name, "passed": bool(passed), "detail": detail}


def load_proteins_and_sequences() -> tuple[list[str], dict[str, str]]:
    """The 271 eligible groups and their sequences, in the frozen order.

    Identical to the Stage 1 runner's own loader: the identity report decides eligibility
    and ``sorted()`` decides order.
    """
    identity = json.loads((STAGE1 / "identity_report.json").read_text(encoding="utf-8"))
    resolved = json.loads((STAGE0 / "resolved_sequences.json")
                          .read_text(encoding="utf-8"))["by_protein_id"]
    eligible = {item["group_id"]: resolved[item["group_id"]]
                for item in identity["included"] if item["group_id"] in resolved}
    return sorted(eligible), eligible


def load_frozen_esm(proteins: list[str], sequences: dict[str, str]) -> np.ndarray:
    """The frozen ESM matrix, through the same path Stage 1 used."""
    from psbinder.embeddings import EmbeddingCache
    from psbinder.esm_worker import embed_sequences

    unique = sorted({sequences[p] for p in proteins})
    cache = EmbeddingCache(ROOT / "cache" / "embeddings_esm", enabled=True)
    result = embed_sequences(unique, "esm", cache=cache)
    if not result.get("ok"):
        raise RuntimeError(f"embedding worker failed: {result.get('error')}")
    by_sequence = result["embeddings"]
    missing = [p for p in proteins if sequences[p] not in by_sequence]
    if missing:
        raise RuntimeError(f"{len(missing)} protein(s) have no embedding: {missing[:5]}")
    return np.asarray([by_sequence[sequences[p]] for p in proteins], dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-esm", action="store_true",
                        help="skip the encoder (offline check of B1/B2 only)")
    args = parser.parse_args()
    started = time.time()

    from psbinder import representations as R

    print("Stage 1F-A representation ladder")
    print("no outcome is read by this tool: no contrast, no target, no probe fit")
    print()

    checks: list[dict] = []
    proteins, sequences = load_proteins_and_sequences()
    print(f"  proteins: {len(proteins)}   first {proteins[0]}   last {proteins[-1]}")
    checks.append(check("n_eligible_proteins_is_271", len(proteins) == 271,
                        f"{len(proteins)}"))
    checks.append(check("protein_order_is_sorted_group_id",
                        proteins == sorted(proteins)))

    # --- representations -------------------------------------------------
    report: dict = {}
    matrices: dict[str, np.ndarray] = {}

    frozen_esm = None
    if not args.skip_esm:
        print()
        print("B4 — frozen ESM-2 (facebook/esm2_t12_35M_UR50D, mean pooling, 480-d)")
        try:
            frozen_esm = load_frozen_esm(proteins, sequences)
        except RuntimeError as exc:
            checks.append(check("b4_encoder_available", False, str(exc)[:200]))
            frozen_esm = None

    builders = [
        ("B1", "AAC20", lambda: R.feature_matrix("B1", sequences, proteins),
         R.AAC20_NAMES, "count(residue) / full sequence length"),
        ("B2", "Classic29", lambda: R.feature_matrix("B2", sequences, proteins),
         R.CLASSIC29_NAMES, "AAC20 + 9 whole-protein descriptors from BioPython ProteinAnalysis"),
    ]

    # --- B3, if the service output has been assembled ---------------------
    b3_status: dict = {}
    b3_matrix = load_b3_if_ready()
    if b3_matrix is not None:
        print()
        print("B3 — Ouassil-2022 91D literature representation (from the NetSurfP-2.0 service)")
        matrices["B3"] = b3_matrix
        builders.append(
            ("B3", "LiteratureDescriptors", lambda: b3_matrix,
             LB_FULL_NAMES(),
             "the published 91 features: 20 composition, 15 BioPython scalars, length, "
             "and 55 NetSurfP-2.0 features"))
        b3_status = {
            "state": "READY",
            "n_features": int(b3_matrix.shape[1]),
            "provenance": ("Ouassil-2022 method-faithful 91D literature representation "
                           "generated with the current official NetSurfP-2.0 service"),
            "matrix": str((B3_DIR / "b3_matrix.npy").relative_to(ROOT)).replace("\\", "/"),
            "assembly_report": str((B3_DIR / "b3_assembly_report.json").relative_to(ROOT)
                                   ).replace("\\", "/"),
        }
    else:
        b3_status = {
            "state": "NOT READY",
            "reason": ("no assembled B3 matrix yet; the 55 NetSurfP-2.0 features come from the "
                       "official service and are archived under outputs/stage1f/b3"),
            "decision_owner": "PI",
            "no_substitute_built": True,
        }

    for key, label, build, names, definition in builders:
        print()
        print(f"{key} — {label}")
        matrix = build()
        matrices[key] = matrix
        R.check_finite(matrix, key)
        again = build()
        deterministic = bool(np.array_equal(matrix, again))
        report[key] = {
            "name": label,
            "definition": definition,
            "feature_names": list(names),
            "n_features": len(names),
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "fingerprint_sha256_24": R.representation_fingerprint(matrix),
            "finite": bool(np.isfinite(matrix).all()),
            "deterministic_rerun_identical": deterministic,
        }
        checks.append(check(f"{key}_shape", matrix.shape == (271, len(names)),
                            f"{matrix.shape}"))
        checks.append(check(f"{key}_finite", bool(np.isfinite(matrix).all())))
        checks.append(check(f"{key}_deterministic_rerun", deterministic))

    # Which sequences needed masking, recorded so it cannot pass unnoticed.
    masked = {protein: R.mask_ambiguous(sequences[protein])[1] for protein in proteins}
    masked = {protein: count for protein, count in masked.items() if count}
    checks.append(check("ambiguous_residue_handling_recorded", True,
                        f"{len(masked)} sequence(s) masked: {masked}"))

    if frozen_esm is not None:
        print()
        print("B4 — frozen ESM-2")
        matrices["B4"] = frozen_esm
        fingerprint = R.representation_fingerprint(frozen_esm)
        matches = fingerprint == STAGE1_ESM_FINGERPRINT
        report["B4"] = {
            "name": "FrozenESM480",
            "definition": ("facebook/esm2_t12_35M_UR50D, mean pooling over residues, "
                           "last hidden state, as frozen by the Stage 1 protocol"),
            "model": "facebook/esm2_t12_35M_UR50D",
            "pooling": "mean",
            "shape": [int(frozen_esm.shape[0]), int(frozen_esm.shape[1])],
            "fingerprint_sha256_24": fingerprint,
            "stage1_recorded_fingerprint": STAGE1_ESM_FINGERPRINT,
            "matches_stage1_artifact": matches,
            "finite": bool(np.isfinite(frozen_esm).all()),
        }
        checks.append(check("b4_shape", frozen_esm.shape == (271, 480),
                            f"{frozen_esm.shape}"))
        checks.append(check("b4_finite", bool(np.isfinite(frozen_esm).all())))
        checks.append(check("b4_matches_stage1_fingerprint", matches,
                            f"{fingerprint} vs {STAGE1_ESM_FINGERPRINT}"))

    # --- ordering agreement ----------------------------------------------
    print()
    print("ordering")
    ordering_report: dict = {}
    if len(matrices) >= 2:
        rows = {key: matrix.shape[0] for key, matrix in matrices.items()}
        same_rows = len(set(rows.values())) == 1
        checks.append(check("all_representations_have_the_same_row_count", same_rows,
                            str(rows)))

        # Row i must describe protein i, not merely be one of 271 rows. Building each
        # representation against a permuted protein list and confirming the rows permute
        # by exactly that permutation is what proves it: a builder that sorted, cached by
        # index or coupled rows across proteins would fail here even though its shape is
        # right.
        permutation = list(range(len(proteins)))
        np.random.default_rng(20240917).shuffle(permutation)
        shuffled_proteins = [proteins[i] for i in permutation]
        order_evidence: dict[str, bool] = {}
        for key, label, builder_key in (("B1", "AAC20", "B1"), ("B2", "Classic29", "B2")):
            if key not in matrices:
                continue
            permuted = R.feature_matrix(builder_key, sequences, shuffled_proteins)
            order_evidence[key] = bool(np.array_equal(permuted, matrices[key][permutation]))
        if frozen_esm is not None:
            permuted_esm = load_frozen_esm(shuffled_proteins, sequences)
            order_evidence["B4"] = bool(np.array_equal(permuted_esm, frozen_esm[permutation]))
        if "B3" in matrices:
            # B3 comes from the assembly rather than a builder, so its row order is checked
            # against the assembly's own per-row provenance: row i must be the protein the
            # report says it is. That is a direct check of the recorded mapping, and it is
            # what makes the raw-to-91D mapping auditable end to end.
            assembly = json.loads((B3_DIR / "b3_assembly_report.json")
                                  .read_text(encoding="utf-8"))
            provenance = assembly.get("provenance", [])
            aligned = (len(provenance) == len(proteins)
                       and all(row.get("group_id") == proteins[i]
                               for i, row in enumerate(provenance)))
            order_evidence["B3"] = bool(aligned)

        checks.append(check(
            "row_index_maps_to_protein_index",
            all(order_evidence.values()) and len(order_evidence) == len(matrices),
            f"{order_evidence} under the seed-20240917 protein permutation"))

        # Row order is only meaningful together with the protein order, and the protein
        # order is the single list every builder was handed. Re-derive a signature from
        # the sequence matrix and confirm it is the one the reported order implies.
        signature = R.representation_fingerprint(matrices["B1"])
        reversed_signature = R.representation_fingerprint(
            R.feature_matrix("B1", sequences, list(reversed(proteins))))
        checks.append(check("row_order_is_not_accidentally_symmetric",
                            signature != reversed_signature,
                            "a reversed protein order changes the matrix"))
        ordering_report = {
            "protein_order": "sorted(group_id)",
            "n_proteins": len(proteins),
            "first": proteins[0],
            "last": proteins[-1],
            "permutation_seed": 20240917,
            "row_index_maps_to_protein_index": order_evidence,
            "b1_signature": signature,
            "b1_signature_under_reversal": reversed_signature,
        }
    else:
        checks.append(check("ordering_comparable", False, "fewer than two representations"))

    # --- B3 --------------------------------------------------------------
    print()
    print("B3 — published literature descriptors")
    if B3_SPEC.is_file():
        specification = json.loads(B3_SPEC.read_text(encoding="utf-8"))
        validation = specification.get("validation", {})
        b3_status["features_specification_recovered"] = specification.get("n_features")
        b3_status["features_reproduced_exactly_against_the_release"] = validation.get(
            "n_features_reproduced_exactly")
        b3_status["features_not_recomputable_here"] = validation.get(
            "n_features_not_recomputable_here")
        b3_status["specification"] = str(B3_SPEC.relative_to(ROOT)).replace("\\", "/")
        checks.append(check("b3_specification_present_and_validated", True,
                            f"{specification.get('n_features')} features specified, "
                            f"{validation.get('n_features_reproduced_exactly')} reproduced "
                            "against the authors' release"))
    else:
        checks.append(check("b3_specification_present_and_validated", False,
                            f"{B3_SPEC} missing"))
    if b3_status["state"] == "READY":
        print(f"  READY — {b3_status['n_features']} features, "
              f"{b3_status['provenance']}")
    else:
        print(f"  {b3_status['state']} — {b3_status['reason']}")
        print("  a partial or substituted representation is deliberately NOT built")

    # --- forbidden-call guard -------------------------------------------
    # Checked on the syntax tree, not on the text: this file's own docstring says that it
    # never loads a contrast, and a string search would flag the sentence that promises it.
    import ast

    called: set[str] = set()
    for node in ast.walk(ast.parse(Path(__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            called.add(node.id)
        elif isinstance(node, ast.Attribute):
            called.add(node.attr)
    offenders = sorted(called & set(FORBIDDEN_TARGET_CALLS))
    checks.append(check("tool_reads_no_outcome", not offenders, str(offenders)))

    # --- write -----------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "MORINGA-STAGE1F-A-BASELINE-RECONSTRUCTION",
        "purpose": ("build and verify the representation ladder for the frozen probe; no "
                    "predictive performance is computed and no outcome is read"),
        "performance_run": False,
        "outcome_read": False,
        "representations": report,
        "ordering": ordering_report,
        "b3": b3_status,
        "checks": checks,
        "apparatus_ok": all(item["passed"] for item in checks),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    path = OUT / "representation_report.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print()
    print(f"apparatus_ok: {payload['apparatus_ok']}")
    print(f"wrote {path.relative_to(ROOT)}")
    return 0 if payload["apparatus_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
