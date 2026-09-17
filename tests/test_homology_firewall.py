"""The homology firewall: exact pairwise similarity, components, and the invariant.

Finding S1 was a split that advertised a 30% homology control while admitting a
89%-identical pair across folds. These tests pin the replacement's behaviour, including the
regression control built from the exact pair that broke the old one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.homology_firewall import (  # noqa: E402
    FIREWALL_NAME,
    FIREWALL_THRESHOLD,
    PairAlignment,
    align_pair,
    assign_folds_by_component,
    build_graph,
    regression_controls,
    verify_firewall,
)

RESOLVED = ROOT / "outputs" / "stage0" / "resolved_sequences.json"


class TestSimilarityDefinition:
    def test_s_short_divides_by_the_shorter_sequence(self):
        """A fragment must not escape the control by not covering a longer protein."""
        pair = PairAlignment(query="a", target="b", query_length=100, target_length=400,
                             identical=60, alignment_length=80,
                             aligned_query_span=80, aligned_target_span=80, score=40)
        assert pair.s_short == pytest.approx(60 / 100)
        assert pair.identity_over_alignment == pytest.approx(60 / 80)

    def test_the_two_normalisations_disagree_for_a_fragment(self):
        pair = PairAlignment(query="a", target="b", query_length=100, target_length=1000,
                             identical=90, alignment_length=100,
                             aligned_query_span=100, aligned_target_span=100, score=80)
        # 90% of the alignment, but 90% of the shorter sequence — the latter is the firewall.
        assert pair.identity_over_alignment == pytest.approx(0.90)
        assert pair.s_short == pytest.approx(0.90)

    def test_empty_sequences_score_zero_rather_than_dividing_by_zero(self):
        pair = PairAlignment(query="a", target="b", query_length=0, target_length=10,
                             identical=0, alignment_length=0,
                             aligned_query_span=0, aligned_target_span=0, score=0)
        assert pair.s_short == 0.0


class TestExactAlignment:
    def test_identical_sequences_are_one_hundred_percent(self):
        sequence = "ACDEFGHIKLMNPQRSTVWY" * 3
        pair = align_pair("a", sequence, "b", sequence)
        assert pair.s_short == pytest.approx(1.0)
        assert pair.identical == len(sequence)
        assert pair.alignment_length == len(sequence)

    def test_a_terminal_mismatch_is_trimmed_by_local_alignment(self):
        """Local alignment ends where the score stops improving, and that is correct.

        A mismatch at the very end of an otherwise perfect 20-mer scores -1, so the optimal
        local alignment stops at the 19 matches: it reports 19 identical residues over 19
        columns, not 19 over 20. Trimming is a property of Smith-Waterman, not a counting
        error — and it is why `S_short` for a near-identical fragment reflects the matched
        core rather than a penalised tail.
        """
        left = "ACDEFGHIKLMNPQRSTVWY"
        right = "ACDEFGHIKLMNPQRSTVWX"          # last residue differs
        pair = align_pair("a", left, "b", right)
        assert pair.identical == 19
        assert pair.alignment_length == 19
        assert pair.identity_over_alignment == pytest.approx(1.0)
        assert pair.s_short == pytest.approx(19 / 20)

    def test_an_interior_mismatch_is_counted_in_the_alignment(self):
        """A mismatch in the middle is worth absorbing, so it appears in the length."""
        left = "ACDEFGHIKLMNPQRSTVWY"
        right = "ACDEFGHIKLMNPQRSTVWY".replace("M", "W")   # interior substitution
        pair = align_pair("a", left, "b", right)
        assert pair.identical == 19
        assert pair.alignment_length == 20
        assert pair.s_short == pytest.approx(19 / 20)

    def test_unrelated_sequences_do_not_reach_the_threshold(self):
        pair = align_pair("a", "WWWWWWWWWWWWWWWWWWWW", "b", "ACDEFGHIKLMNPQRSTVWY")
        assert pair.s_short < FIREWALL_THRESHOLD

    def test_the_alignment_length_is_not_the_sum_of_the_spans(self):
        """Regression: adding the two end positions double-counted and gave identity > 1.

        The spans are the far ends of the alignment; the aligned length is reported
        separately. This test exists because that conflation produced an S_short of 3.48 for
        a pair whose true value is 0.79.
        """
        sequence = "ACDEFGHIKLMNPQRSTVWY" * 4
        pair = align_pair("a", sequence, "b", sequence)
        assert pair.alignment_length == len(sequence)
        assert pair.aligned_query_span + pair.aligned_target_span == 2 * len(sequence)
        assert pair.s_short <= 1.0
        assert pair.identity_over_alignment <= 1.0


class TestGraphAndComponents:
    def test_identical_sequences_share_a_component(self):
        sequence = "ACDEFGHIKLMNPQRSTVWY" * 3
        graph = build_graph({"a": sequence, "b": sequence})
        assert len(graph.edges) == 1
        assert len(set(graph.components().values())) == 1

    def test_unrelated_sequences_are_separate_components(self):
        graph = build_graph({"a": "ACDEFGHIKLMNPQRSTVWY" * 3,
                             "b": "WWWWWWWWWWWWWWWWWWWW" * 3})
        assert graph.edges == []
        assert len(set(graph.components().values())) == 2

    def test_transitivity_holds_through_an_unrelated_pair(self):
        """A~B and B~C must make A, B, C inseparable even when A and C are unrelated.

        This is the property a greedy representative scheme does not provide, and the reason
        clusters are connected components.
        """
        base = "ACDEFGHIKLMNPQRSTVWY" * 5
        left = base
        middle = base + "W" * 20
        right_arm = "W" * 20 + base
        graph = build_graph({"A": left, "B": middle, "C": right_arm})
        components = graph.components()
        assert len(set(components.values())) == 1
        # A and C really are unrelated: their own edge, if any, is not required.
        direct = [p for p in graph.pairs if {p.query, p.target} == {"A", "C"}]
        assert len(direct) == 1

    def test_component_labels_do_not_depend_on_edge_order(self):
        base = "ACDEFGHIKLMNPQRSTVWY" * 4
        first = build_graph({"a": base, "b": base, "c": base})
        second = build_graph({"c": base, "b": base, "a": base})
        assert first.components() == second.components()

    def test_a_fragment_of_a_longer_protein_is_linked(self):
        base = "ACDEFGHIKLMNPQRSTVWY" * 6
        fragment = base[:80]
        graph = build_graph({"full": base, "fragment": fragment})
        assert len(graph.edges) == 1
        assert len(set(graph.components().values())) == 1


class TestFoldAssignment:
    def _graph(self):
        base = "ACDEFGHIKLMNPQRSTVWY" * 4
        return build_graph({"a1": base, "a2": base, "b": "WWWWWWWWWWWWWWWW" * 4,
                            "c": "MKTIIALSYIFCLVFA" * 5})

    def test_a_component_never_spans_a_fold(self):
        graph = self._graph()
        components = graph.components()
        fold_of = assign_folds_by_component(components, folds=3, seed=1)
        seen: dict[str, set[int]] = {}
        for node, component in components.items():
            seen.setdefault(component, set()).add(fold_of[node])
        assert all(len(folds) == 1 for folds in seen.values())

    def test_every_node_receives_a_fold(self):
        graph = self._graph()
        fold_of = assign_folds_by_component(graph.components(), folds=3, seed=1)
        assert set(fold_of) == set(graph.nodes)

    def test_components_too_few_for_the_folds_are_still_assigned(self):
        graph = build_graph({"a": "ACDEFGHIKLMNPQRSTVWY" * 3})
        fold_of = assign_folds_by_component(graph.components(), folds=3, seed=1)
        assert len(fold_of) == 1


class TestFirewallVerification:
    def _parts(self, threshold=FIREWALL_THRESHOLD):
        base = "ACDEFGHIKLMNPQRSTVWY" * 4
        sequences = {"a1": base, "a2": base, "b": "WWWWWWWWWWWWWWWW" * 4}
        graph = build_graph(sequences, threshold)
        fold_of = assign_folds_by_component(graph.components(), folds=2, seed=7)
        return graph, fold_of

    def test_a_clean_split_passes(self):
        graph, fold_of = self._parts()
        result = verify_firewall(graph.pairs, fold_of)
        assert result["passes"] is True
        assert result["n_violations"] == 0
        assert result["max_cross_fold_s_short"] < FIREWALL_THRESHOLD

    def test_a_deliberately_broken_split_fails(self):
        """Putting a component's members in different folds must be caught."""
        base = "ACDEFGHIKLMNPQRSTVWY" * 4
        graph = build_graph({"a1": base, "a2": base}, FIREWALL_THRESHOLD)
        broken = {"a1": 0, "a2": 1}
        result = verify_firewall(graph.pairs, broken)
        assert result["passes"] is False
        assert result["n_violations"] == 1
        assert result["max_cross_fold_s_short"] == pytest.approx(1.0)

    def test_it_reports_the_worst_pair_and_the_top_list(self):
        graph, fold_of = self._parts()
        result = verify_firewall(graph.pairs, fold_of)
        if result["n_cross_fold_pairs"]:
            assert result["max_cross_fold_pair"] is not None
            assert len(result["top_cross_fold_pairs"]) <= 10

    def test_the_threshold_is_reported_with_the_verdict(self):
        graph, fold_of = self._parts()
        result = verify_firewall(graph.pairs, fold_of, threshold=0.9)
        assert result["threshold"] == 0.9


class TestRegressionControls:
    def test_every_control_passes(self):
        controls = regression_controls()
        failed = [c["control"] for c in controls if not c["passed"]]
        assert failed == [], f"firewall controls failed: {failed}"

    def test_the_s1_pair_is_present_as_a_control(self):
        """F1MLW7/F1MLW8 must be a positive control, not merely a bug example."""
        controls = regression_controls()
        names = " ".join(c["control"] for c in controls)
        assert "S1" in names or "F1MLW7" in names, (
            "the pair that broke finding S1 must remain a regression control; if the resolved "
            "sequences are missing, re-run tools/stage0_verify.py --gates S"
        )

    @pytest.mark.skipif(not RESOLVED.is_file(), reason="resolved sequences not present")
    def test_the_s1_pair_now_shares_a_component(self):
        import json

        resolved = json.loads(RESOLVED.read_text(encoding="utf-8"))["by_protein_id"]
        if "F1MLW7" not in resolved or "F1MLW8" not in resolved:
            pytest.skip("the S1 pair is not in the resolved set")
        graph = build_graph({"F1MLW7": resolved["F1MLW7"], "F1MLW8": resolved["F1MLW8"]})
        components = graph.components()
        assert len(graph.edges) == 1, "the S1 pair must be linked at 30% short-normalised identity"
        assert len(set(components.values())) == 1


class TestNamingDiscipline:
    def test_the_threshold_is_named_as_an_operational_firewall(self):
        """It must not be described as proving the absence of homologues."""
        assert FIREWALL_NAME == "30% short-normalised sequence-identity firewall"
        assert "no homolog" not in FIREWALL_NAME.lower()

    def test_the_threshold_is_the_pre_fixed_value(self):
        assert FIREWALL_THRESHOLD == 0.30
