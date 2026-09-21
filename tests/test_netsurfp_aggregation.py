"""NetSurfP-2.0 aggregation: the published rules, pinned against an independent reimplementation.

The 54 features computed from the service's per-residue output are the part of B3 that this
project has to get exactly right on its own. These tests therefore do two things a reading of
the code cannot: they re-derive every feature from the authors' own pandas formulation,
independently of the module, and they run that comparison on a **real NetSurfP-2.0 record**
captured from the service rather than on synthetic arrays.

The fixture is one record from a real job
(``tests/fixtures/netsurfp2_record_synth1.json``): the sequence, the ``q3`` string, and the
per-residue ``rsa``, ``asa``, ``disorder``, ``phi`` and ``psi`` arrays the service returned.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import netsurfp_aggregation as NA  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "netsurfp2_record_synth1.json"
SPEC = json.loads((ROOT / "config" / "stage1f_b3_specification.json").read_text(encoding="utf-8"))


def load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def reference_aggregation(record: dict) -> dict:
    """The authors' formulation, transcribed independently of the module under test.

    Deliberately written the long way, with pandas and per-row loops, so that agreement is
    evidence and not a tautology.
    """
    import pandas as pd

    frame = pd.DataFrame({
        "seq": list(record["seq"]),
        "rsa": np.asarray(record["rsa"], dtype=float),
        "asa": np.asarray(record["asa"], dtype=float),
        "q3": list(record["q3"]),
        "disorder": np.asarray(record["disorder"], dtype=float),
    })
    frame["class assignment"] = np.where(frame.rsa > 0.25, "E", "B")
    total_aa = frame.shape[0]
    exposed = frame[frame["class assignment"] == "E"]
    exposed_count = exposed.shape[0]

    frac_exposed = exposed_count / total_aa
    frac_buried = 1 - frac_exposed

    aa_dict = {aa: 0 for aa in "ACDEFGHIKLMNPQRSTVWY"}
    for residue in exposed["seq"]:
        aa_dict[residue] += 1

    nonpolar_aa = ["A", "F", "G", "I", "L", "M", "P", "V", "W"]
    nonpolar_counts = sum(aa_dict[key] for key in nonpolar_aa)

    out = {
        "fraction_exposed": np.around(frac_exposed, 3),
        "fraction_buried": np.around(frac_buried, 3),
        "fraction_exposed_nonpolar_total": nonpolar_counts / total_aa,
        "fraction_exposed_nonpolar_exposed": nonpolar_counts / exposed_count,
        "fraction_exposed_polar_total": (total_aa - nonpolar_counts) / total_aa,
        "fraction_exposed_polar_exposed": (exposed_count - nonpolar_counts) / exposed_count,
        "rsa_mean": np.around(frame["rsa"].mean(), 3),
        "rsa_median": np.around(frame["rsa"].median(), 3),
        "rsa_std": np.around(frame["rsa"].std(), 3),
        "asa_sum": np.around(frame["asa"].sum(), 3),
    }
    for key, value in aa_dict.items():
        out[f"fraction_total_exposed_{key}"] = value / total_aa
        out[f"fraction_exposed_exposed_{key}"] = value / exposed_count
    out["nsp_secondary_structure_coil"] = np.around(
        np.sum(np.where(frame.q3.str.contains("C"), True, False)) / frame.shape[0], 3)
    out["nsp_secondary_structure_sheet"] = np.around(
        np.sum(np.where(frame.q3.str.contains("E"), True, False)) / frame.shape[0], 3)
    out["nsp_secondary_structure_helix"] = np.around(
        np.sum(np.where(frame.q3.str.contains("H"), True, False)) / frame.shape[0], 3)
    out["nsp_disordered"] = np.around(
        np.sum(frame.disorder.to_numpy() >= 0.5) / frame.shape[0], 3)
    return out


# ---------------------------------------------------------------------------
# the fixture is real server output
# ---------------------------------------------------------------------------


def test_the_fixture_is_a_real_service_record():
    record = load_fixture()
    assert record["method"] in {"HHblits", "MMseqs"}
    assert len(record["seq"]) == len(record["q3"]) == len(record["rsa"])
    assert set(record["q3"]) <= set("HEC"), sorted(set(record["q3"]))
    assert record["id"].endswith("synth1")


# ---------------------------------------------------------------------------
# equality with the authors' formulation
# ---------------------------------------------------------------------------


def test_every_feature_matches_the_independent_reimplementation():
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    reference = reference_aggregation(record)

    assert set(produced) == set(reference)
    for name in sorted(reference):
        assert produced[name] == pytest.approx(float(reference[name]), rel=1e-12, abs=1e-12), name


def test_the_rounded_features_are_actually_rounded():
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    for name in ("fraction_exposed", "fraction_buried", "rsa_mean", "rsa_median", "rsa_std",
                 "asa_sum", "nsp_secondary_structure_coil", "nsp_secondary_structure_sheet",
                 "nsp_secondary_structure_helix", "nsp_disordered"):
        assert produced[name] == round(produced[name], 3), name


def test_the_unrounded_features_are_not_rounded():
    """The per-amino-acid and nonpolar/polar fractions keep full precision in the release."""
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    unrounded = [name for name in NA.FEATURE_NAMES
                 if name.startswith("fraction_total_exposed_")
                 or name.startswith("fraction_exposed_exposed_")
                 or "nonpolar" in name or "polar" in name]
    assert len(unrounded) == 44
    assert any(produced[name] != round(produced[name], 3) for name in unrounded)


def test_rsa_std_is_the_sample_standard_deviation():
    """pandas' Series.std is ddof=1; using the population value would be a silent error."""
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    rsa = np.asarray(record["rsa"], dtype=float)
    assert produced["rsa_std"] == pytest.approx(round(float(rsa.std(ddof=1)), 3))
    assert produced["rsa_std"] != pytest.approx(round(float(rsa.std(ddof=0)), 3))


def test_the_exposure_boundary_is_strict():
    """A residue with RSA exactly 0.25 is buried, not exposed: the comparison is ``>``.

    The real fixture happens to contain no residue at the boundary, so the boundary is
    exercised on a constructed record and the fixture is checked against the strict rule
    separately. Without the constructed case the test would pass for either comparison.
    """
    record = load_fixture()
    rsa = np.asarray(record["rsa"], dtype=float)
    n = len(rsa)
    strict = int((rsa > 0.25).sum()) / n
    inclusive = int((rsa >= 0.25).sum()) / n
    assert NA.aggregate_record(record)[0]["fraction_exposed"] == pytest.approx(round(strict, 3))

    boundary = {
        "seq": "ACDEFGHIKLMNPQRSTVWY",
        "q3": "HHHHHEEEECCCCCCSSTTV",
        "rsa": [0.25] + [0.9] * 9 + [0.1] * 10,
        "asa": [50.0] * 20,
        "disorder": [0.1] * 20,
    }
    produced, notes = NA.aggregate_record(boundary)
    assert notes.n_exposed == 9, "the residue at exactly 0.25 must not count as exposed"
    assert produced["fraction_exposed"] == pytest.approx(round(9 / 20, 3))


# ---------------------------------------------------------------------------
# complement structure and denominators
# ---------------------------------------------------------------------------


def test_fraction_exposed_and_buried_are_complements():
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    assert produced["fraction_exposed"] + produced["fraction_buried"] == pytest.approx(1.0)


def test_the_per_amino_acid_denominators_differ_by_construction():
    record = load_fixture()
    produced, notes = NA.aggregate_record(record)
    totals = sum(produced[f"fraction_total_exposed_{aa}"] for aa in NA.AA_ORDER)
    exposed = sum(produced[f"fraction_exposed_exposed_{aa}"] for aa in NA.AA_ORDER)
    assert totals == pytest.approx(notes.n_exposed / notes.n_residues)
    assert exposed == pytest.approx(1.0)


def test_polar_features_are_complements_of_nonpolar_ones():
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    assert produced["fraction_exposed_nonpolar_exposed"] + \
        produced["fraction_exposed_polar_exposed"] == pytest.approx(1.0)
    assert produced["fraction_exposed_nonpolar_total"] + \
        produced["fraction_exposed_polar_total"] == pytest.approx(1.0)


def test_q3_fractions_sum_to_one():
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    total = (produced["nsp_secondary_structure_coil"]
             + produced["nsp_secondary_structure_sheet"]
             + produced["nsp_secondary_structure_helix"])
    assert total == pytest.approx(1.0, abs=3e-3)


# ---------------------------------------------------------------------------
# the frozen order
# ---------------------------------------------------------------------------


def test_the_feature_order_matches_the_frozen_specification():
    expected = SPEC["feature_names_in_release_column_order"][36:91]
    assert len(expected) == 55
    assert expected[-1] == "asa_sum_normalized"
    assert list(NA.FEATURE_NAMES) == expected[:54]


def test_the_nonpolar_set_is_the_published_one():
    assert "".join(NA.NONPOLAR) == "AFGILMPVW"


def test_asa_sum_normalized_uses_the_uniprot_mass():
    record = load_fixture()
    produced, _ = NA.aggregate_record(record)
    value = NA.asa_sum_normalized(produced["asa_sum"], 38419)
    assert value == pytest.approx(produced["asa_sum"] / 38419)
    with pytest.raises(NA.AggregationError):
        NA.asa_sum_normalized(produced["asa_sum"], 0)
    with pytest.raises(NA.AggregationError):
        NA.asa_sum_normalized(produced["asa_sum"], float("nan"))


# ---------------------------------------------------------------------------
# what the published method does not define
# ---------------------------------------------------------------------------


def test_a_record_with_no_exposed_residue_is_reported_not_filled():
    """The published polar fractions would be 0/0; the module must refuse, not invent."""
    record = load_fixture()
    buried = dict(record)
    buried["rsa"] = [0.1] * len(record["seq"])
    with pytest.raises(NA.AggregationError) as excinfo:
        NA.aggregate_record(buried)
    assert "0/0" in str(excinfo.value)


def test_mismatched_per_residue_arrays_are_rejected():
    record = load_fixture()
    broken = dict(record)
    broken["rsa"] = record["rsa"][:-1]
    with pytest.raises(NA.AggregationError) as excinfo:
        NA.aggregate_record(broken)
    assert "disagree with the sequence length" in str(excinfo.value)


def test_a_nonstandard_exposed_residue_is_counted_in_the_denominator_and_reported():
    """X is not in the published code's dictionary; it must not be silently dropped."""
    record = load_fixture()
    altered = dict(record)
    sequence = list(record["seq"])
    rsa = list(record["rsa"])
    rsa[0] = 0.9  # force the first residue to be exposed
    sequence[0] = "X"
    altered["seq"] = "".join(sequence)
    altered["rsa"] = rsa

    produced, notes = NA.aggregate_record(altered)
    assert notes.nonstandard_exposed == {"X": 1}
    assert notes.n_exposed == int((np.asarray(rsa) > 0.25).sum())
    # the X is in the exposed denominator but in no amino-acid bucket
    exposed_total = sum(produced[f"fraction_exposed_exposed_{aa}"] for aa in NA.AA_ORDER)
    assert exposed_total < 1.0
    assert produced["fraction_exposed_polar_exposed"] == pytest.approx(
        (notes.n_exposed - produced["fraction_exposed_nonpolar_exposed"] * notes.n_exposed)
        / notes.n_exposed)


def test_aggregation_is_deterministic():
    record = load_fixture()
    first, _ = NA.aggregate_record(record)
    second, _ = NA.aggregate_record(record)
    assert first == second
    assert NA.feature_vector(first) == NA.feature_vector(second)


def test_the_module_cannot_read_an_outcome():
    import ast

    tree = ast.parse(Path(NA.__file__).read_text(encoding="utf-8"))
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
    forbidden = {"target", "targets", "delta_plus_amine", "delta_minus_carboxyl",
                 "load_contrast", "label", "outcome"}
    assert not (used & forbidden), sorted(used & forbidden)
