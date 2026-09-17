"""The protein-group identity policy: one group, one sequence, or exclusion.

MaxQuant's unit of observation is a protein group. These tests pin the rule that a
group-level measurement is never attributed to an arbitrarily chosen accession, and that
eligibility is decided without reference to any outcome.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.pscorona_identity import (  # noqa: E402
    EXCLUDED_MULTI_ACCESSION,
    EXCLUDED_MULTI_ACCESSION_SAME_SEQUENCE,
    EXCLUDED_NO_SEQUENCE,
    INCLUDED,
    build_identity_report,
    resolve_group,
    species_from_header,
    split_accessions,
)

SEQUENCES = {
    "P12763": "MKSEQUENCEONE",
    "A0A5S6GPG9": "MKTWODIFFERENT",
    "O46375": "MKSEQUENCEONE",
    "Q2UVX4": "MKSOMETHINGELSE",
    "G3X7N4": "MKALPHA",
    "A0A5G2R4C4": "MKBETA",
}


class TestAccessionSplitting:
    def test_a_single_accession_is_returned_as_the_sample(self):
        sample, contaminants = split_accessions("P12763")
        assert sample == ["P12763"]
        assert contaminants == []

    def test_a_contaminant_is_separated_and_not_a_candidate(self):
        """The contaminant is a fasta artefact, not a second protein in the sample."""
        sample, contaminants = split_accessions("Q2UVX4;CON__sp|P12247|CO3_RABIT")
        assert sample == ["Q2UVX4"]
        assert contaminants == ["CON__sp|P12247|CO3_RABIT"]

    def test_several_contaminants_are_all_removed(self):
        sample, contaminants = split_accessions(
            "G5E513;CON__sp|P03988|IGHM_RABIT;CON__sp|P04221|MUCM_RABIT")
        assert sample == ["G5E513"]
        assert len(contaminants) == 2

    def test_all_contaminants_leaves_no_candidate(self):
        sample, contaminants = split_accessions("CON__sp|P1|X_BOVIN;CON__sp|P2|Y_BOVIN")
        assert sample == []
        assert len(contaminants) == 2


class TestResolution:
    def test_one_accession_resolving_is_included(self):
        group = resolve_group("P12763", "P12763", "sp|P12763|X_BOVIN", SEQUENCES)
        assert group.outcome == INCLUDED
        assert group.included
        assert group.sequence == "MKSEQUENCEONE"

    def test_two_accessions_with_distinct_sequences_are_excluded(self):
        """Not resolvable to one protein sequence, so it cannot carry a sequence label."""
        group = resolve_group("G3X7N4;A0A5G2R4C4", "G3X7N4;A0A5G2R4C4",
                              "tr|G3X7N4|A_BOVIN;tr|A0A5G2R4C4|B_PIG", SEQUENCES)
        assert group.outcome == EXCLUDED_MULTI_ACCESSION
        assert not group.included
        assert group.n_distinct_sequences == 2
        assert "distinct sequences" in group.reason

    def test_two_accessions_with_one_identical_sequence_are_excluded_but_unambiguous(self):
        group = resolve_group("O46375;A0A5S6GPG9", "O46375;A0A5S6GPG9",
                              "sp|O46375|A;tr|A0A5S6GPG9|B",
                              {"O46375": "MKSAME", "A0A5S6GPG9": "MKSAME"})
        assert group.outcome == EXCLUDED_MULTI_ACCESSION_SAME_SEQUENCE
        assert not group.included
        assert group.n_distinct_sequences == 1
        assert "unambiguous" in group.reason

    def test_an_unresolvable_accession_excludes_the_group(self):
        group = resolve_group("O46375;A0A5S6GPG9", "O46375;A0A5S6GPG9", "h",
                              {"O46375": "MKSAME"})
        assert group.outcome == EXCLUDED_NO_SEQUENCE
        assert "could not be resolved" in group.reason

    def test_a_group_of_only_contaminants_is_excluded(self):
        group = resolve_group("CON__sp|P1|X", "CON__sp|P1|X", "h", {})
        assert group.outcome == EXCLUDED_NO_SEQUENCE
        assert "contaminant" in group.reason

    def test_the_representative_is_never_chosen_by_position(self):
        """With two distinct sequences there is no representative at all."""
        group = resolve_group("G3X7N4;A0A5G2R4C4", "G3X7N4;A0A5G2R4C4", "h", SEQUENCES)
        assert group.sequence == ""
        assert group.accessions == ["G3X7N4", "A0A5G2R4C4"]

    def test_a_contaminant_does_not_make_a_group_multi_accession(self):
        group = resolve_group("Q2UVX4;CON__sp|P12247|CO3_RABIT",
                              "Q2UVX4;CON__sp|P12247|CO3_RABIT", "h", SEQUENCES)
        assert group.outcome == INCLUDED
        assert group.contaminant_accessions


class TestSpeciesTags:
    def test_species_are_read_from_the_header(self):
        assert species_from_header("sp|P12763|X_BOVIN Alpha-2-HS OS=Bos taurus") == ["Bos taurus"]

    def test_a_header_naming_two_species_reports_both(self):
        header = ("sp|Q3MHL4|A_BOVIN X OS=Bos taurus;tr|A0A5G2Q7X1|B_PIG Y OS=Sus scrofa")
        assert species_from_header(header) == ["Bos taurus", "Sus scrofa"]

    def test_an_untagged_header_reports_nothing_rather_than_guessing(self):
        assert species_from_header("sp|P12763|X Uncharacterised") == []


class TestReport:
    def test_the_report_counts_every_group(self):
        report = build_identity_report(
            protein_ids=["P12763", "G3X7N4;A0A5G2R4C4", "UNKNOWN1"],
            fasta_headers=["sp|P12763|A_BOVIN", "h", "h"],
            sequences_by_accession=SEQUENCES,
        )
        counts = report.counts()
        assert counts[INCLUDED] == 1
        assert counts[EXCLUDED_MULTI_ACCESSION] == 1
        assert counts[EXCLUDED_NO_SEQUENCE] == 1
        assert len(report.included()) == 1
        assert len(report.excluded()) == 2

    def test_excluded_groups_are_recorded_with_reasons(self):
        report = build_identity_report(
            protein_ids=["G3X7N4;A0A5G2R4C4"], fasta_headers=["h"],
            sequences_by_accession=SEQUENCES)
        payload = report.as_dict()
        assert payload["excluded"][0]["group_id"] == "G3X7N4;A0A5G2R4C4"
        assert payload["excluded"][0]["reason"]
        assert payload["excluded"][0]["accessions"]

    def test_the_rules_state_that_eligibility_ignores_outcomes(self):
        report = build_identity_report(["P12763"], ["sp|P12763|A_BOVIN"], SEQUENCES)
        assert any("never from an outcome" in rule for rule in report.rules)

    def test_sequences_are_omitted_unless_requested(self):
        report = build_identity_report(["P12763"], ["sp|P12763|A_BOVIN"], SEQUENCES)
        assert "sequence" not in report.as_dict()["included"][0]
        assert "sequence" in report.as_dict(include_sequences=True)["included"][0]
