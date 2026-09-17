"""The Stage 1F baseline representations: definitions, ordering, and purity.

These tests are the specification of B1 and B2. They pin the feature order, the
exact definition of every descriptor, the handling of an ambiguous residue, and —
most importantly — the property that makes the Stage 1F comparison meaningful:
these features are computed from the sequence alone and cannot see an outcome.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import representations as R  # noqa: E402


# ---------------------------------------------------------------------------
# the frozen feature order
# ---------------------------------------------------------------------------


def test_aa_order_is_the_twenty_standard_residues():
    assert len(R.AA_ORDER) == 20
    assert len(set(R.AA_ORDER)) == 20
    assert set(R.AA_ORDER) == set("ACDEFGHIKLMNPQRSTVWY")


def test_b1_feature_names_follow_the_frozen_order():
    assert R.AAC20_NAMES == tuple(f"aac_{aa}" for aa in R.AA_ORDER)
    assert R.AAC20_NAMES[0] == "aac_A"
    assert R.AAC20_NAMES[-1] == "aac_Y"


def test_b2_is_twenty_composition_features_plus_nine_descriptors():
    assert len(R.CLASSIC29_NAMES) == 29
    assert R.CLASSIC29_NAMES[:20] == R.AAC20_NAMES
    assert R.CLASSIC29_NAMES[20:] == R.CLASSIC29_EXTRA_NAMES
    assert len(R.CLASSIC29_EXTRA_NAMES) == 9


def test_the_nine_extra_descriptors_are_the_mandated_ones_in_order():
    assert R.CLASSIC29_EXTRA_NAMES == (
        "sequence_length",
        "molecular_weight",
        "aromaticity",
        "instability_index",
        "isoelectric_point",
        "gravy",
        "helix_fraction",
        "sheet_fraction",
        "turn_fraction",
    )


def test_no_hand_crafted_mechanistic_feature_sneaks_in():
    """The forbidden vocabulary, asserted against the feature list itself."""
    forbidden = ("charge", "patch", "hydrophob", "aggregation", "moment", "cysteine",
                 "adsorpt", "ph_", "wfy", "aromatic_score", "hbond")
    for name in R.CLASSIC29_NAMES:
        assert not any(word in name for word in forbidden), name


# ---------------------------------------------------------------------------
# B1: amino-acid composition
# ---------------------------------------------------------------------------


def test_aac20_counts_over_the_full_sequence_length():
    values = R.aac20("ACDE")
    assert values[R.AA_ORDER.index("A")] == pytest.approx(0.25)
    assert values[R.AA_ORDER.index("C")] == pytest.approx(0.25)
    assert values[R.AA_ORDER.index("D")] == pytest.approx(0.25)
    assert values[R.AA_ORDER.index("E")] == pytest.approx(0.25)
    assert sum(values) == pytest.approx(1.0)


def test_aac20_leaves_an_ambiguous_residue_in_the_denominator():
    """The mandate writes count(a) / sequence_length, and sequence_length includes X."""
    values = R.aac20("ACX")
    assert values[R.AA_ORDER.index("A")] == pytest.approx(1.0 / 3.0)
    assert values[R.AA_ORDER.index("C")] == pytest.approx(1.0 / 3.0)
    assert sum(values) == pytest.approx(2.0 / 3.0)


def test_aac20_is_position_independent():
    assert R.aac20("ACDEFG") == R.aac20("GFEDCA")


def test_aac20_rejects_an_empty_sequence():
    with pytest.raises(R.SequenceError):
        R.aac20("")


def test_masked_and_unmasked_composition_differ_exactly_by_the_ambiguous_fraction():
    sequence = "ACDXK"
    masked, removed = R.mask_ambiguous(sequence)
    assert removed == 1
    assert masked == "ACDK"
    assert sum(R.aac20(sequence)) == pytest.approx(4.0 / 5.0)


# ---------------------------------------------------------------------------
# ambiguous residues
# ---------------------------------------------------------------------------


def test_mask_ambiguous_is_a_no_op_on_a_standard_sequence():
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    masked, removed = R.mask_ambiguous(sequence)
    assert masked == sequence
    assert removed == 0


def test_mask_ambiguous_reports_what_it_removed():
    """U is selenocysteine, not one of the 20 standard residues, so it goes too."""
    masked, removed = R.mask_ambiguous("ACXBZU")
    assert masked == "AC"
    assert removed == 4
    assert R.ambiguous_residues("ACXBZU") == "BUXZ"


def test_classic29_keeps_the_unmasked_length_but_masks_for_the_descriptors():
    """Length is a property of the protein, not of what BioPython can scale."""
    clean = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    with_x = clean[:10] + "X" + clean[10:]
    values_clean = R.classic29(clean)
    values_with_x = R.classic29(with_x)

    length_column = R.CLASSIC29_NAMES.index("sequence_length")
    assert values_clean[length_column] == len(clean)
    assert values_with_x[length_column] == len(clean) + 1

    for index, name in enumerate(R.CLASSIC29_NAMES):
        if name in ("sequence_length",) or name.startswith("aac_"):
            continue
        assert values_with_x[index] == pytest.approx(values_clean[index]), name

    # The composition columns do see the extra residue, because the denominator is
    # the real length.
    aac_x_absent = [values_with_x[R.CLASSIC29_NAMES.index(f"aac_{aa}")] for aa in R.AA_ORDER]
    assert sum(aac_x_absent) == pytest.approx(len(clean) / (len(clean) + 1))


# ---------------------------------------------------------------------------
# B2: the nine descriptors are BioPython's, and the helix/sheet/turn order is pinned
# ---------------------------------------------------------------------------


def test_classic29_matches_biopython_feature_for_feature():
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"
    analysis = ProteinAnalysis(sequence)
    helix, turn, sheet = analysis.secondary_structure_fraction()
    expected = {
        "sequence_length": float(len(sequence)),
        "molecular_weight": analysis.molecular_weight(),
        "aromaticity": analysis.aromaticity(),
        "instability_index": analysis.instability_index(),
        "isoelectric_point": analysis.isoelectric_point(),
        "gravy": analysis.gravy(),
        "helix_fraction": helix,
        "sheet_fraction": sheet,
        "turn_fraction": turn,
    }
    values = R.classic29(sequence)
    for name, value in expected.items():
        index = R.CLASSIC29_NAMES.index(name)
        assert values[index] == pytest.approx(value), name


def test_helix_turn_sheet_are_not_transposed():
    """A helix-forming sequence must score high on helix, not on sheet.

    BioPython returns the tuple as (helix, turn, sheet) and, before version 1.82, did
    not. Unpacking by name is what keeps the three apart, so this checks the mapping
    end to end rather than trusting the unpacking.

    The three residue sets overlap: L is in the helix set *and* in the sheet set, so a
    pure-helix sequence is expected to show a sheet fraction equal to its leucine
    content rather than zero. That overlap is part of BioPython's definition and is
    asserted here so it cannot be mistaken for a transposition.
    """
    helix_rich = "EMALK" * 12
    sheet_rich = "VIYFW" * 12
    turn_rich = "NPGSD" * 12

    def fraction(label: str, sequence: str) -> float:
        return R.classic29(sequence)[R.CLASSIC29_NAMES.index(label)]

    assert fraction("helix_fraction", helix_rich) == pytest.approx(1.0)
    assert fraction("turn_fraction", helix_rich) == pytest.approx(0.0)
    assert fraction("sheet_fraction", helix_rich) == pytest.approx(0.2)  # the shared L

    assert fraction("sheet_fraction", sheet_rich) == pytest.approx(1.0)
    assert fraction("helix_fraction", sheet_rich) == pytest.approx(0.0)
    assert fraction("turn_fraction", sheet_rich) == pytest.approx(0.0)

    # L is the one residue the helix and sheet sets share, so a poly-L sequence is
    # counted in both. This is BioPython's definition, not a bug in the unpacking.
    assert fraction("helix_fraction", "L" * 30) == pytest.approx(1.0)
    assert fraction("sheet_fraction", "L" * 30) == pytest.approx(1.0)
    assert fraction("turn_fraction", "L" * 30) == pytest.approx(0.0)

    assert fraction("turn_fraction", turn_rich) == pytest.approx(1.0)
    assert fraction("helix_fraction", turn_rich) == pytest.approx(0.0)
    assert fraction("sheet_fraction", turn_rich) == pytest.approx(0.0)

    # The discriminations a transposition would invert.
    assert fraction("helix_fraction", helix_rich) > fraction("sheet_fraction", helix_rich)
    assert fraction("sheet_fraction", sheet_rich) > fraction("helix_fraction", sheet_rich)


def test_secondary_structure_residue_sets_are_pinned():
    """If a library update changed these sets, a feature would move silently."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    for label, residues in R.SECONDARY_STRUCTURE_RESIDUES.items():
        for residue in residues:
            sequence = residue * 30
            helix, turn, sheet = ProteinAnalysis(sequence).secondary_structure_fraction()
            measured = {"helix": helix, "turn": turn, "sheet": sheet}[label]
            assert measured == pytest.approx(1.0), (label, residue)


def test_classic29_is_finite_for_every_eligible_sequence_shape():
    for sequence in ("A" * 80, "ACDEFGHIKLMNPQRSTVWY" * 10, "XACDEFGHIKLMNPQRSTVWY"):
        values = np.asarray(R.classic29(sequence), dtype=float)
        assert np.isfinite(values).all()


# ---------------------------------------------------------------------------
# purity: no representation function can see an outcome
# ---------------------------------------------------------------------------


def test_the_builders_take_a_sequence_and_nothing_else():
    """A feature builder that took a target would be able to select on it."""
    for builder in (R.aac20, R.classic29, R.mask_ambiguous, R.ambiguous_residues):
        parameters = list(inspect.signature(builder).parameters.values())
        assert len(parameters) == 1, builder.__name__
        assert parameters[0].name == "sequence", builder.__name__
        assert parameters[0].default is inspect.Parameter.empty


def test_the_module_does_not_import_the_hand_crafted_feature_path():
    """psbinder.features holds charge scores, hydrophobic moments and adsorption
    priors. The mandate forbids them as a baseline, so they must not be reachable."""
    source = Path(R.__file__).read_text(encoding="utf-8")
    assert "from .features" not in source
    assert "import features" not in source
    assert "global_features" not in source
    assert "window_features" not in source


def test_no_function_in_the_module_reads_a_target_like_name():
    """Checked on the abstract syntax tree, so docstrings do not count as code.

    The module's prose necessarily discusses targets and outcomes; its *identifiers*
    must not. Parsing rather than string-matching is what makes that distinction.
    """
    import ast

    tree = ast.parse(Path(R.__file__).read_text(encoding="utf-8"))
    forbidden = {"target", "targets", "label", "labels", "outcome", "outcomes",
                 "y_train", "y_test", "delta_plus", "delta_minus", "fold_of",
                 "fold_index", "predictions"}
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
    assert not (used & forbidden), sorted(used & forbidden)


def test_the_module_imports_nothing_that_could_carry_an_outcome():
    import ast

    tree = ast.parse(Path(R.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    for module in imported:
        assert "pscorona" not in module, module
        assert "datasets" not in module, module
        assert "features" not in module, module


# ---------------------------------------------------------------------------
# matrices
# ---------------------------------------------------------------------------


def test_feature_matrix_shape_and_content():
    sequences = {"p1": "ACDE", "p2": "ACDEFG"}
    matrix = R.feature_matrix("B1", sequences, ["p1", "p2"])
    assert matrix.shape == (2, 20)
    assert matrix[1, R.AA_ORDER.index("G")] == pytest.approx(1.0 / 6.0)

    matrix29 = R.feature_matrix("B2", sequences, ["p1", "p2"])
    assert matrix29.shape == (2, 29)
    assert matrix29[:, :20].tolist() == matrix.tolist()


def test_feature_matrix_respects_the_caller_order_and_not_a_sort():
    sequences = {"b": "ACDE", "a": "ACDEFG"}
    forward = R.feature_matrix("B1", sequences, ["a", "b"])
    backward = R.feature_matrix("B1", sequences, ["b", "a"])
    assert not np.array_equal(forward, backward)
    assert np.array_equal(backward, forward[::-1])


def test_feature_matrix_is_deterministic():
    sequences = {"p1": "ACDEFGHIKLMNPQRSTVWY", "p2": "MKTAYIAKQR"}
    first = R.feature_matrix("B2", sequences, ["p1", "p2"])
    second = R.feature_matrix("B2", sequences, ["p1", "p2"])
    assert np.array_equal(first, second)


def test_feature_matrix_rejects_a_missing_sequence():
    with pytest.raises(R.SequenceError):
        R.feature_matrix("B1", {"p1": "ACDE"}, ["p1", "p2"])


def test_feature_matrix_rejects_an_unknown_representation():
    with pytest.raises(R.SequenceError):
        R.feature_matrix("B9", {"p1": "ACDE"}, ["p1"])


def test_check_finite_rejects_nan_and_inf():
    R.check_finite(np.zeros((2, 3)), "ok")
    with pytest.raises(R.SequenceError):
        R.check_finite(np.asarray([[1.0, np.nan]]), "nan")
    with pytest.raises(R.SequenceError):
        R.check_finite(np.asarray([[1.0, np.inf]]), "inf")
    with pytest.raises(R.SequenceError):
        R.check_finite(np.zeros((0, 3)), "empty")


def test_fingerprint_is_stable_and_discriminating():
    first = np.arange(12, dtype=float).reshape(3, 4)
    second = np.arange(12, dtype=float).reshape(3, 4)
    third = first.copy()
    third[0, 0] += 1.0

    assert R.representation_fingerprint(first) == R.representation_fingerprint(second)
    assert R.representation_fingerprint(first) != R.representation_fingerprint(third)
    assert len(R.representation_fingerprint(first)) == 24


def test_describe_matrix_reports_the_feature_names():
    matrix = np.zeros((2, 29))
    summary = R.describe_matrix(matrix, R.CLASSIC29_NAMES)
    assert summary["shape"] == [2, 29]
    assert summary["n_features"] == 29
    assert summary["feature_names"] == list(R.CLASSIC29_NAMES)
    assert summary["finite"] is True
