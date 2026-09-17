"""Stage 1F apparatus: the frozen config and the code must not drift apart.

These tests do not evaluate anything. They exist because Stage 1F-B's fairness rests on
properties that are easy to break silently: the feature order, the fingerprints the config
claims, the library version the descriptors came from, the probe's alpha, the bootstrap's
draw count, and the fact that B3 is blocked rather than quietly replaced by something
convenient.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import component_bootstrap as CB  # noqa: E402
from psbinder import fold_preprocessing as FP  # noqa: E402
from psbinder import representations as R  # noqa: E402

CONFIG = json.loads((ROOT / "config" / "stage1f_protocol.json").read_text(encoding="utf-8"))
B3_SPEC_PATH = ROOT / "config" / "stage1f_b3_specification.json"


def _proteins_and_sequences():
    identity = json.loads((ROOT / "outputs/stage1/identity_report.json")
                          .read_text(encoding="utf-8"))
    resolved = json.loads((ROOT / "outputs/stage0/resolved_sequences.json")
                          .read_text(encoding="utf-8"))["by_protein_id"]
    eligible = {item["group_id"]: resolved[item["group_id"]]
                for item in identity["included"] if item["group_id"] in resolved}
    return sorted(eligible), eligible


def test_the_population_is_the_frozen_one():
    proteins, _ = _proteins_and_sequences()
    assert len(proteins) == CONFIG["population"]["n_proteins"] == 271
    assert proteins == sorted(proteins)
    assert CONFIG["population"]["protein_order"] == "sorted(group_id)"


def test_b1_matches_the_config_record():
    proteins, sequences = _proteins_and_sequences()
    matrix = R.feature_matrix("B1", sequences, proteins)
    recorded = CONFIG["representations"]["B1"]
    assert matrix.shape == tuple(recorded["shape"])
    assert len(recorded["feature_order"]) == 20
    assert R.representation_fingerprint(matrix) == recorded["fingerprint_sha256_24"]
    assert R.AAC20_NAMES == tuple("aac_" + aa for aa in recorded["feature_order"])


def test_b2_matches_the_config_record_including_feature_order():
    proteins, sequences = _proteins_and_sequences()
    matrix = R.feature_matrix("B2", sequences, proteins)
    recorded = CONFIG["representations"]["B2"]
    assert matrix.shape == tuple(recorded["shape"])
    assert list(R.CLASSIC29_NAMES) == recorded["feature_names"]
    assert R.representation_fingerprint(matrix) == recorded["fingerprint_sha256_24"]


def test_the_recorded_biopython_version_is_the_installed_one():
    """A BioPython upgrade can move a descriptor, so the record must be re-made."""
    import Bio

    assert CONFIG["representations"]["B2"]["descriptor_source"]["version"] == Bio.__version__


def test_the_ambiguous_residue_rule_matches_the_record():
    proteins, sequences = _proteins_and_sequences()
    masked = {p: R.mask_ambiguous(sequences[p])[1] for p in proteins}
    masked = {p: n for p, n in masked.items() if n}
    recorded = CONFIG["representations"]["B2"]["ambiguous_residue_rule"]
    assert masked == recorded["affected"]
    assert len(masked) == recorded["n_affected_of_271"]


def test_the_probe_alpha_and_head_match_the_config():
    assert FP.PROBE_ALPHA == CONFIG["probe"]["alpha"] == 1.0
    assert CONFIG["probe"]["alpha_tuning"] == "none — alpha is fixed, not selected"


def test_the_bootstrap_unit_and_draw_count_match_the_config():
    bootstrap = CONFIG["primary_comparison"]["bootstrap"]
    assert bootstrap["n_draws"] == CB.N_BOOTSTRAP_DRAWS == 5000
    assert bootstrap["unit"] == "homology component, resampled within each held-out fold"
    assert bootstrap["module"] == "psbinder.component_bootstrap"


def test_the_split_is_inherited_and_not_redefined():
    split = CONFIG["split"]
    assert split["implementation"] == "psbinder.homology_firewall"
    assert split["threshold"] == 0.3
    assert split["primary_partition_seed"] == 20240917
    assert split["stability_partition_seeds"] == [20240918, 20240919]
    assert CONFIG["inherits"]["stage1_protocol_sha256"] == (
        "24761df2160ebdd1aa57ba12aa490365ca4c36278a5320c21e8b281aa3bacfc6")


def test_the_stage1_protocol_file_is_unchanged():
    import hashlib

    digest = hashlib.sha256((ROOT / "config" / "stage1_protocol.json").read_bytes()).hexdigest()
    assert digest == CONFIG["inherits"]["stage1_protocol_sha256"]


def test_b3_is_recorded_as_blocked_and_no_substitute_exists():
    recorded = CONFIG["representations"]["B3"]
    assert recorded["status"].startswith("BLOCKED")
    assert recorded["n_features"] == 91
    assert recorded["primary_representation"].startswith("the full 91")
    blockers = {item["id"] for item in recorded["blockers"]}
    assert blockers == {"B3-BLOCK-1", "B3-BLOCK-2"}

    # No builder for B3 may exist: a substitute wearing the published name is exactly
    # what the mandate forbids.
    assert not hasattr(R, "literature_descriptors")
    with pytest.raises(R.SequenceError):
        R.feature_matrix("B3", {"p": "ACDE"}, ["p"])


def test_the_b3_specification_records_the_full_feature_list_and_its_evidence():
    specification = json.loads(B3_SPEC_PATH.read_text(encoding="utf-8"))
    assert specification["n_features"] == 91
    names = specification["feature_names_in_release_column_order"]
    assert len(names) == 91
    assert names[0] == "frac_aa_A"
    assert names[20] == "molecular_weight"
    assert names[35] == "length"
    assert names[36] == "fraction_exposed"
    assert names[90] == "asa_sum_normalized"

    grouping = specification["grouping"]
    assert grouping["composition"]["count"] == 20
    assert grouping["biopython_scalars"]["count"] == 15
    assert grouping["metadata"]["count"] == 1
    assert grouping["netsurfp_2_0"]["count"] == 55
    assert (grouping["composition"]["count"] + grouping["biopython_scalars"]["count"]
            + grouping["metadata"]["count"] + grouping["netsurfp_2_0"]["count"]) == 91

    validation = specification["validation"]
    assert validation["n_features_reproduced_exactly"] == 36
    assert validation["n_features_not_recomputable_here"] == 55
    assert validation["n_rows_matched_by_composition"] == 172


def test_the_published_secondary_structure_sets_are_not_biopython_sets():
    """The paper's sets differ from BioPython's, and the validation is what showed it."""
    specification = json.loads(B3_SPEC_PATH.read_text(encoding="utf-8"))
    paper = specification["paper_secondary_structure_sets"]
    assert paper["secondary_structure_fraction_helix"] == "VIYFWL"
    assert paper["secondary_structure_fraction_turn"] == "NPGS"
    assert paper["secondary_structure_fraction_sheet"] == "EMAL"
    assert paper["secondary_structure_fraction_helix"] != R.SECONDARY_STRUCTURE_RESIDUES["helix"]
    assert specification["paper_secondary_structure_sets_are_not_current_biopython"] is True


def test_the_cohort_relative_features_are_flagged_as_such():
    specification = json.loads(B3_SPEC_PATH.read_text(encoding="utf-8"))
    assert specification["release_cohort_divisors"] == {"length": 4563.0,
                                                        "molecular_weight": 515598.2103}
    comparisons = specification["validation"]["comparisons"]
    for name in ("length", "molecular_weight"):
        assert comparisons[name]["normalisation_is_cohort_relative"] is True


def test_the_anova_subset_is_excluded_by_design():
    specification = json.loads(B3_SPEC_PATH.read_text(encoding="utf-8"))
    subset = specification["post_anova_subset"]
    assert subset["n_features"] == 38
    assert subset["names_published"] is False
    assert "label-selected" in subset["why_not_used"]


def test_no_stage1f_performance_result_has_been_produced():
    """The stage boundary, asserted: no output file may contain a per-fold rho."""
    out = ROOT / "outputs" / "stage1f"
    for path in out.glob("*.json"):
        text = path.read_text(encoding="utf-8").lower()
        assert "weighted_aggregate" not in text, path.name
        assert "per_fold_rho" not in text, path.name


def test_the_representation_report_declares_no_outcome_was_read():
    report = json.loads((ROOT / "outputs" / "stage1f" / "representation_report.json")
                        .read_text(encoding="utf-8"))
    assert report["performance_run"] is False
    assert report["outcome_read"] is False
    assert report["apparatus_ok"] is True
    for key in ("B1", "B2", "B4"):
        assert report["representations"][key]["finite"] is True
    assert report["representations"]["B4"]["matches_stage1_artifact"] is True


def test_row_index_maps_to_protein_index_for_every_buildable_representation():
    """Identical ordering across representations is checked, not asserted.

    The report records the outcome of rebuilding each representation against a permuted
    protein list: row ``i`` of each matrix must be a function of protein ``i`` alone, and
    the permuted build must equal the original rows under that same permutation. A builder
    that sorted internally, cached by position, or coupled rows across proteins would fail
    this while still producing a correctly shaped matrix.
    """
    report = json.loads((ROOT / "outputs" / "stage1f" / "representation_report.json")
                        .read_text(encoding="utf-8"))
    ordering = report["ordering"]
    assert ordering["protein_order"] == "sorted(group_id)"
    assert ordering["n_proteins"] == 271
    evidence = ordering["row_index_maps_to_protein_index"]
    assert set(evidence) == {"B1", "B2", "B4"}
    assert all(evidence.values()), evidence

    checks = {item["check"]: item["passed"] for item in report["checks"]}
    assert checks["row_index_maps_to_protein_index"] is True
    assert checks["all_representations_have_the_same_row_count"] is True


def test_ordering_check_can_actually_fail():
    """Guard against a check that is vacuously true.

    The same comparison, run on a representation built with a *different* protein order,
    must come out false — otherwise the check would pass no matter what the builder did.
    """
    proteins, sequences = _proteins_and_sequences()
    permutation = list(range(len(proteins)))
    np.random.default_rng(20240917).shuffle(permutation)
    shuffled = [proteins[i] for i in permutation]

    matrix = R.feature_matrix("B1", sequences, proteins)
    permuted = R.feature_matrix("B1", sequences, shuffled)
    assert np.array_equal(permuted, matrix[permutation])
    # A deliberately wrong pairing must not compare equal.
    assert not np.array_equal(permuted, matrix)


def test_the_b4_fingerprint_in_the_config_is_the_stage1_fingerprint():
    import hashlib

    stage1 = json.loads((ROOT / "outputs/stage1/stage1_results.json").read_text(encoding="utf-8"))
    recorded = stage1["representation"]["matrix_fingerprint"]
    assert CONFIG["representations"]["B4"]["stage1_recorded_fingerprint"] == recorded
    assert CONFIG["representations"]["B4"]["fingerprint_sha256_24"] == recorded


def test_the_decision_rules_are_frozen_with_their_wording():
    rules = CONFIG["decision_rules"]
    assert "transferable information beyond" in (
        rules["A_esm_specific_information_supported"]["statement"])
    assert rules["B_no_evidence_of_advantage"]["forbidden_wording"] == (
        "the ESM representation failed")
    assert "not rescued" in rules["C_literature_baseline_better"]["action"]


def test_the_interpretation_ladder_has_exactly_four_rungs_and_no_escape_hatch():
    ladder = CONFIG["primary_comparison"]["secondary_arms"]["ladder"]
    assert len(ladder) == 4
    assert CONFIG["primary_comparison"]["secondary_arms"]["no_fifth_explanation"]
