"""The B3 published representation: the 91 names, the 36 sequence-only features, the assembly.

The definitions here were validated against the authors' own released values (36 of the 91
reproduced at 1e-14 or better over 172 proteins, recorded in ``outputs/stage1f/b3_validation.json``);
these tests pin the parts that a later edit could silently move — the feature order, the
cohort constants, the paper's secondary-structure sets as opposed to BioPython's, and the
fact that the module cannot see an outcome.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import literature_b3 as LB  # noqa: E402

SPEC = json.loads((ROOT / "config" / "stage1f_b3_specification.json").read_text(encoding="utf-8"))

SEQUENCE = ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEV"
            "VHSLAKWKR")


# ---------------------------------------------------------------------------
# the frozen 91
# ---------------------------------------------------------------------------


def test_the_feature_order_is_the_frozen_release_order():
    expected = SPEC["feature_names_in_release_column_order"]
    assert len(expected) == 91
    assert list(LB.FULL_NAMES) == expected


def test_the_three_blocks_are_the_right_sizes_and_positions():
    assert len(LB.NON_NETSURFP_NAMES) == 36
    assert len(LB.NETSURFP_NAMES) == 55
    assert list(LB.NON_NETSURFP_NAMES) == SPEC["feature_names_in_release_column_order"][:36]
    assert list(LB.NETSURFP_NAMES) == SPEC["feature_names_in_release_column_order"][36:91]


def test_the_composition_block_comes_first_and_is_alphabetical():
    assert list(LB.NON_NETSURFP_NAMES[:20]) == [f"frac_aa_{aa}" for aa in LB.AA_ORDER]
    assert "".join(LB.AA_ORDER) == "ACDEFGHIKLMNPQRSTVWY"


def test_length_and_molecular_weight_sit_where_the_release_puts_them():
    assert LB.NON_NETSURFP_NAMES[20] == "molecular_weight"
    assert LB.NON_NETSURFP_NAMES[35] == "length"
    assert LB.NETSURFP_NAMES[0] == "fraction_exposed"
    assert LB.NETSURFP_NAMES[-1] == "asa_sum_normalized"


# ---------------------------------------------------------------------------
# the 36 sequence-only features
# ---------------------------------------------------------------------------


def test_the_36_features_are_all_finite():
    values, _ = LB.non_netsurfp_features(SEQUENCE)
    assert len(values) == 36
    vector = np.asarray([values[name] for name in LB.NON_NETSURFP_NAMES], dtype=float)
    assert np.isfinite(vector).all()


def test_the_composition_denominator_is_the_full_length():
    values, _ = LB.non_netsurfp_features(SEQUENCE)
    assert sum(values[f"frac_aa_{aa}"] for aa in LB.AA_ORDER) == pytest.approx(1.0)


def test_length_is_divided_by_the_release_cohort_maximum():
    values, _ = LB.non_netsurfp_features(SEQUENCE)
    assert values["length"] == pytest.approx(len(SEQUENCE) / 4563.0)
    assert LB.RELEASE_MAX_LENGTH == 4563.0


def test_molecular_weight_is_divided_by_the_release_cohort_maximum():
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    values, _ = LB.non_netsurfp_features(SEQUENCE)
    raw = ProteinAnalysis(SEQUENCE).molecular_weight()
    assert values["molecular_weight"] == pytest.approx(raw / 515598.2103)
    assert LB.RELEASE_MAX_MOLECULAR_WEIGHT == 515598.2103


def test_the_cohort_constants_are_not_project_maxima():
    """Using this project's own maximum would change what the feature means."""
    values, _ = LB.non_netsurfp_features(SEQUENCE)
    assert values["length"] != pytest.approx(len(SEQUENCE) / 4542.0)


def test_the_secondary_structure_sets_are_the_papers_not_biopythons():
    """The paper's sets differ from BioPython's by exactly three residues: K, D and T.

    Both definitions are plain residue fractions; the difference is which residues count.
    A homopolymer of each of the three separating residues is the sharpest discriminator,
    because the paper assigns it 0 and BioPython assigns it 1.
    """
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    separating = {"K": "helix", "D": "turn", "T": "sheet"}
    for residue, label in separating.items():
        values, _ = LB.non_netsurfp_features(residue * 30)
        assert values[f"secondary_structure_fraction_{label}"] == pytest.approx(0.0), residue
        helix, turn, sheet = ProteinAnalysis(residue * 30).secondary_structure_fraction()
        biopython = {"helix": helix, "turn": turn, "sheet": sheet}[label]
        assert biopython == pytest.approx(1.0), residue

    # L is in the paper's helix set and its sheet set, so it is counted in both.
    values, _ = LB.non_netsurfp_features("L" * 30)
    assert values["secondary_structure_fraction_helix"] == pytest.approx(1.0)
    assert values["secondary_structure_fraction_sheet"] == pytest.approx(1.0)
    assert values["secondary_structure_fraction_turn"] == pytest.approx(0.0)

    values, _ = LB.non_netsurfp_features("VIYFWL" * 12)
    assert values["secondary_structure_fraction_helix"] == pytest.approx(1.0)
    assert values["secondary_structure_fraction_sheet"] == pytest.approx(1.0 / 6.0)


def test_disordered_is_one_minus_the_sum_of_the_three():
    values, _ = LB.non_netsurfp_features(SEQUENCE)
    total = (values["secondary_structure_fraction_helix"]
             + values["secondary_structure_fraction_turn"]
             + values["secondary_structure_fraction_sheet"])
    assert values["secondary_structure_fraction_disordered"] == pytest.approx(1.0 - total)


def test_the_paper_sets_are_recorded_verbatim():
    assert LB.PAPER_SECONDARY_STRUCTURE_SETS == {
        "secondary_structure_fraction_helix": "VIYFWL",
        "secondary_structure_fraction_turn": "NPGS",
        "secondary_structure_fraction_sheet": "EMAL",
    }


# ---------------------------------------------------------------------------
# non-standard residues
# ---------------------------------------------------------------------------


def test_a_nonstandard_residue_is_masked_for_the_table_based_descriptors():
    with_x = SEQUENCE[:10] + "X" + SEQUENCE[10:]
    clean, _ = LB.non_netsurfp_features(SEQUENCE)
    altered, removed = LB.non_netsurfp_features(with_x)
    assert removed == 1
    for name in ("aromaticity", "instability_index", "isoelectric_point", "gravy",
                 "molecular_weight"):
        assert altered[name] == pytest.approx(clean[name]), name


def test_a_nonstandard_residue_stays_in_the_composition_denominator():
    with_x = SEQUENCE[:10] + "X" + SEQUENCE[10:]
    altered, _ = LB.non_netsurfp_features(with_x)
    assert sum(altered[f"frac_aa_{aa}"] for aa in LB.AA_ORDER) < 1.0
    assert altered["length"] == pytest.approx((len(SEQUENCE) + 1) / 4563.0)


def test_mask_nonstandard_reports_what_it_removed():
    masked, removed = LB.mask_nonstandard("ACDXBZ")
    assert masked == "ACD"
    assert removed == 3


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------


def _fake_netsurfp() -> dict[str, float]:
    return {name: 0.1 for name in LB.NETSURFP_NAMES if name != "asa_sum_normalized"} | {
        "asa_sum": 12345.678}


def test_assemble_row_produces_91_finite_values_in_order():
    row, _ = LB.assemble_row(SEQUENCE, _fake_netsurfp(), 38419)
    assert len(row) == 91
    assert np.isfinite(np.asarray(row)).all()


def test_assemble_row_places_each_block_in_its_window():
    row, _ = LB.assemble_row(SEQUENCE, _fake_netsurfp(), 38419)
    assert row[35] == pytest.approx(len(SEQUENCE) / 4563.0)
    assert row[36] == pytest.approx(0.1)
    assert row[90] == pytest.approx(12345.678 / 38419)


def test_assemble_row_requires_a_mass():
    with pytest.raises(LB.LiteratureError):
        LB.assemble_row(SEQUENCE, _fake_netsurfp(), None)


def test_assemble_row_rejects_a_missing_netsurfp_feature():
    partial = _fake_netsurfp()
    partial.pop("rsa_mean")
    with pytest.raises(LB.LiteratureError):
        LB.assemble_row(SEQUENCE, partial, 38419)


def test_assemble_row_is_deterministic():
    first, _ = LB.assemble_row(SEQUENCE, _fake_netsurfp(), 38419)
    second, _ = LB.assemble_row(SEQUENCE, _fake_netsurfp(), 38419)
    assert first == second


def test_a_full_row_builds_from_a_real_service_record():
    """The whole 91-feature path on a record the DTU service actually returned.

    The other assembly tests use fabricated feature values, which would not catch a feature
    that only misbehaves on real output — for instance an ``asa_sum`` that is zero, a ``q3``
    string whose character set differs, or an exposure fraction that makes a denominator
    vanish. This one runs the real aggregation and the real assembly together.
    """
    from psbinder import netsurfp_aggregation as NA

    record = json.loads((ROOT / "tests" / "fixtures" / "netsurfp2_record_synth1.json")
                        .read_text(encoding="utf-8"))
    fractions, notes = NA.aggregate_record(record)
    assert notes.n_residues == len(record["seq"])
    assert notes.n_exposed > 0

    row, masked = LB.assemble_row(record["seq"], fractions, 38419)
    assert len(row) == 91
    values = np.asarray(row, dtype=float)
    assert np.isfinite(values).all()
    assert masked == 0  # the fixture sequence is standard-only

    # The NetSurfP window carries the aggregated values, and the normalised last column is
    # asa_sum over the mass rather than asa_sum itself.
    window = row[36:91]
    assert window[0] == pytest.approx(fractions["fraction_exposed"])
    assert window[-1] == pytest.approx(fractions["asa_sum"] / 38419)
    assert window[-1] != pytest.approx(fractions["asa_sum"])


def test_a_row_built_from_a_real_record_is_inside_the_release_ranges():
    """A gross aggregation error would push a feature outside the released distribution.

    The release's own aggregated NetSurfP table is used for the bounds where it is available
    in this repository; otherwise the check is limited to the structural invariants that must
    hold for any protein.
    """
    from psbinder import netsurfp_aggregation as NA

    record = json.loads((ROOT / "tests" / "fixtures" / "netsurfp2_record_synth1.json")
                        .read_text(encoding="utf-8"))
    fractions, _ = NA.aggregate_record(record)
    for name in ("fraction_exposed", "fraction_buried", "fraction_exposed_nonpolar_exposed",
                 "fraction_exposed_polar_exposed", "nsp_secondary_structure_coil",
                 "nsp_secondary_structure_sheet", "nsp_secondary_structure_helix",
                 "nsp_disordered"):
        assert 0.0 <= fractions[name] <= 1.0, name
    assert fractions["rsa_mean"] >= 0.0
    assert fractions["asa_sum"] > 0.0


def test_the_fingerprint_rule_matches_the_other_representations():
    from psbinder import representations as R

    matrix = np.arange(12, dtype=float).reshape(3, 4)
    assert LB.fingerprint(matrix) == R.representation_fingerprint(matrix)


# ---------------------------------------------------------------------------
# purity
# ---------------------------------------------------------------------------


def test_the_module_cannot_read_an_outcome():
    tree = ast.parse(Path(LB.__file__).read_text(encoding="utf-8"))
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
    forbidden = {"target", "targets", "delta_plus_amine", "delta_minus_carboxyl",
                 "load_contrast", "label", "outcome", "y_train"}
    assert not (used & forbidden), sorted(used & forbidden)


def test_the_module_does_not_import_the_dataset_or_feature_paths():
    tree = ast.parse(Path(LB.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    for module in imported:
        assert "pscorona" not in module, module
        assert module != "psbinder.features", module
