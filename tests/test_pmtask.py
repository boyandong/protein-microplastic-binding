"""PM task: the P x M tensor schema, the identifiability decompositions, and the frozen head.

The tests are organised around the claims the PM-0 audit and the PM-1 protocol make, because a
claim that is not pinned by a test is a claim that can silently change:

* the tensor must refuse to put two endpoints in one object, because pooling direct adsorption
  with corona enrichment is the mistake the whole gate exists to prevent;
* the additive decomposition must be a correct fit of ``mu + g(P) + h(M)`` and must be invariant
  to the order the proteins and materials are written in, because a decomposition that depends
  on arrival order cannot be quoted as a property of the data;
* the coverage numbers the audit reports must count what they say they count;
* a loader must refuse a published contrast whose orientation is not what it claims — the PLA
  files are checked against their own published ``Difference`` column for exactly this reason;
* the frozen head must be nested, order independent, missingness-safe and per-protein, because
  every one of those is a claim the protocol makes in prose.

Where a test needs a real deposited file it skips when the file is absent, so the suite stays
runnable on a machine that has only the code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder import pmtask  # noqa: E402

PS_CORONA = ROOT / "data/raw/ps_corona_brouwer_2024/12989_2024_563_MOESM2_ESM.xlsx"
MATERIAL_PANEL = ROOT / "data/raw/pride/PXD061584/extracted/proteinGroups.txt"
PLA_CORONA = ROOT / "data/raw/pla_protein_corona_2025/ez5c00183_si_002.xlsx"
PLA_UV = ROOT / "data/raw/pride/PXD060795/Search_result.xlsx"


def tensor(name: str, rows: dict[str, dict[str, float | list[float]]],
           endpoint: str = "corona_enrichment", kind: str = "cell") -> pmtask.PMTensor:
    """Build a small tensor from ``{protein: {material: value or [replicates]}}``."""
    observations = []
    for protein, materials in rows.items():
        for material, value in materials.items():
            values = value if isinstance(value, list) else [value]
            for replicate, single in enumerate(values):
                observations.append(pmtask.Observation(
                    protein=protein, material=material, environment="one_fluid",
                    replicate=replicate, value=float(single)))
    return pmtask.PMTensor(
        name=name, endpoint=endpoint, evidence_level="EXPERIMENTAL_INDIRECT", kind=kind,
        unit="log2", observations=observations, identity_policy_applied=True)


class TestTensorSchema:
    def test_the_matrix_is_proteins_by_materials(self):
        built = tensor("t", {"a": {"m1": 1.0, "m2": 2.0}, "b": {"m1": 3.0}})
        matrix = built.matrix()
        assert matrix.shape == (2, 2)
        assert built.proteins == ["a", "b"]
        assert built.materials == ["m1", "m2"]
        assert matrix[0, 0] == 1.0
        assert np.isnan(matrix[1, 1])

    def test_replicates_are_aggregated_by_mean_and_the_spread_is_reported(self):
        built = tensor("t", {"a": {"m1": [1.0, 2.0, 3.0]}})
        assert built.matrix()[0, 0] == pytest.approx(2.0)
        assert built.replicate_matrix()[0, 0] == pytest.approx(1.0)

    def test_a_single_replicate_has_no_spread_rather_than_zero_spread(self):
        """Zero would claim certainty; NaN says the spread is not estimable."""
        built = tensor("t", {"a": {"m1": [1.0]}})
        assert np.isnan(built.replicate_matrix()[0, 0])

    def test_coverage_counts_what_it_says(self):
        built = tensor("t", {"a": {"m1": 1.0, "m2": 2.0}, "b": {"m1": 3.0}})
        coverage = built.coverage()
        assert coverage["n_proteins"] == 2
        assert coverage["n_materials"] == 2
        assert coverage["n_cells_observed"] == 3
        assert coverage["n_cells_possible"] == 4
        assert coverage["n_proteins_in_all_materials"] == 1
        assert coverage["n_proteins_in_at_least_two_materials"] == 1
        assert coverage["per_material_proteins_observed"] == {"m1": 2, "m2": 1}
        assert coverage["crossed"] is True

    def test_an_unregistered_endpoint_does_not_satisfy_the_single_endpoint_requirement(self):
        built = tensor("t", {"a": {"m1": 1.0, "m2": 2.0}}, endpoint="something_new")
        checks = {check["requirement"]: check["pass"]
                  for check in pmtask.identifiability_requirements(built)["checks"]}
        assert checks["single_endpoint"] is False

    def test_the_endpoint_separation_rule_is_symmetric_and_allows_the_same_endpoint(self):
        assert pmtask.endpoint_separation_problem("corona_enrichment", "corona_enrichment") is None
        forward = pmtask.endpoint_separation_problem("corona_enrichment", "direct_adsorption")
        backward = pmtask.endpoint_separation_problem("direct_adsorption", "corona_enrichment")
        assert forward is not None and forward == backward


class TestAdditiveFit:
    def test_it_recovers_a_known_decomposition(self):
        protein_effect = np.array([0.0, 5.0, -3.0, 2.0])[:, None]
        material_effect = np.array([1.0, -1.0, 0.5])[None, :]
        matrix = 10.0 + protein_effect + material_effect
        fit = pmtask.additive_fit(matrix)
        assert fit["residual_variance"] == pytest.approx(0.0, abs=1e-12)
        assert fit["additive_share_of_variance"] == pytest.approx(1.0, abs=1e-9)
        # The centring convention: the material effects average to zero and the offset
        # carries the level.
        assert fit["material_effect"].mean() == pytest.approx(0.0, abs=1e-9)

    def test_gaps_are_excluded_not_imputed(self):
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(6, 4))
        holed = matrix.copy()
        holed[0, 0] = np.nan
        fit = pmtask.additive_fit(holed)
        assert np.isfinite(fit["residual_variance"])
        # A gap must not be filled: the fitted value exists, but the residual there does not.
        assert np.isnan(fit["residual"][0, 0])
        assert np.isfinite(fit["fitted"][0, 0])

    def test_it_is_invariant_to_row_and_column_order(self):
        """A decomposition that depends on arrival order is not a property of the data."""
        rng = np.random.default_rng(1)
        matrix = rng.normal(size=(7, 5))
        matrix[0, 0] = np.nan
        straight = pmtask.additive_fit(matrix)
        rows = [3, 0, 6, 1, 5, 2, 4]
        columns = [4, 2, 0, 3, 1]
        shuffled = pmtask.additive_fit(matrix[np.ix_(rows, columns)])
        assert shuffled["residual_variance"] == pytest.approx(
            straight["residual_variance"], rel=1e-9)
        # Map the shuffled residual back to the original indexing before comparing: the row
        # and column orders are permutations, so the inverse permutation is what undoes them.
        rows_inverse = np.argsort(rows)
        columns_inverse = np.argsort(columns)
        back = shuffled["residual"][np.ix_(rows_inverse, columns_inverse)]
        assert np.array_equal(np.isnan(back), np.isnan(straight["residual"]))
        finite = ~np.isnan(straight["residual"])
        assert np.allclose(back[finite], straight["residual"][finite], atol=1e-9)
        assert shuffled["material_effect"][columns_inverse] == pytest.approx(
            straight["material_effect"], abs=1e-9)

    def test_an_all_missing_matrix_is_refused(self):
        with pytest.raises(ValueError):
            pmtask.additive_fit(np.full((3, 3), np.nan))


class TestInteractionStatistics:
    def test_a_shared_material_effect_and_a_protein_specific_one_are_reported_separately(self):
        """The audit's whole distinction: h is shared, the residue is not."""
        shared = 10.0 + np.arange(5)[:, None] + np.array([2.0, -2.0, 0.0])[None, :]
        statistics = pmtask.interaction_statistics(shared)
        assert statistics["material_main_effect_share_of_within_protein_variance"] == \
            pytest.approx(1.0, abs=1e-9)

    def test_no_permutation_null_is_reported(self):
        """Both permutation nulls were withdrawn; the report must not resurrect one."""
        statistics = pmtask.interaction_statistics(np.zeros((4, 3)))
        assert statistics["permutation_test"] is None
        assert "withdrawn" in statistics["permutation_test_note"]

    def test_a_two_column_tensor_reports_no_separable_structure(self):
        """Two material states saturate the additive fit, so the decomposition says nothing.

        This is the arithmetic reason a two-material tensor cannot support a P x M claim: with
        one contrast per protein there is no way to separate a shared difference from a
        protein-specific one, and the statistics must not pretend otherwise.
        """
        statistics = pmtask.interaction_statistics(np.array([[0.0, 1.0], [2.0, 3.0]]))
        assert statistics["residual_after_additive"] == pytest.approx(0.0, abs=1e-12)
        assert statistics["material_main_effect_variance"] == pytest.approx(0.25, abs=1e-12)
        assert "the additive fit is saturated" in statistics["material_main_effect_note"]
        assert "not evidence of an interaction in a two-state tensor" in \
            statistics["material_main_effect_note"]

    def test_the_replicate_comparison_is_absent_when_there_are_no_replicates(self):
        statistics = pmtask.interaction_statistics(np.zeros((4, 3)), replicate_sd=None)
        assert "replicate_noise" not in statistics


class TestPairContrastsAndConfounds:
    def test_every_pair_is_reported_with_its_own_sample_size(self):
        built = tensor("t", {
            "a": {"m1": 1.0, "m2": 2.0, "m3": 3.0},
            "b": {"m1": 1.0, "m2": 2.0},
        })
        pairs = pmtask.pair_contrasts(built.matrix(), built.materials)
        assert len(pairs) == 3
        by_key = {(pair["material_a"], pair["material_b"]): pair for pair in pairs}
        assert by_key[("m1", "m2")]["n_proteins"] == 2
        assert by_key[("m1", "m3")]["n_proteins"] == 1

    def test_material_recoverable_from_another_axis_is_flagged(self):
        confound = pmtask.material_confound({"PVC": ["run28", "run29"], "PP": ["run30", "run31"]})
        assert confound["perfectly_recoverable"] is True

    def test_a_shared_label_on_two_materials_is_not_recoverable(self):
        confound = pmtask.material_confound({"PVC": ["run28", "run30"], "PP": ["run30", "run31"]})
        assert confound["perfectly_recoverable"] is False
        assert confound["shared_labels"] == ["run30"]

    def test_too_few_material_states_blocks_the_general_claim_but_not_the_pairwise_one(self):
        built = tensor("t", {f"p{index}": {"m1": 1.0, "m2": 2.0} for index in range(60)})
        requirements = pmtask.identifiability_requirements(built)
        assert requirements["supports_general_pm"] is False
        assert requirements["supports_pairwise_contrast_only"] is True

    def test_enough_material_states_and_proteins_support_the_general_claim(self):
        rows = {f"p{index}": {f"m{material}": float(material)
                              for material in range(pmtask.MINIMUM_MATERIALS_FOR_GENERAL_PM)}
                for index in range(60)}
        requirements = pmtask.identifiability_requirements(tensor("t", rows))
        assert requirements["supports_general_pm"] is True


class TestFrozenHead:
    def _synthetic(self, interaction: bool, n_proteins: int = 40, n_features: int = 12,
                   n_materials: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        embeddings = rng.normal(size=(n_proteins, n_features))
        material_effect = rng.normal(size=n_materials)
        matrix = embeddings @ rng.normal(size=n_features) * 0.5
        matrix = matrix[:, None] + material_effect[None, :]
        if interaction:
            matrix = matrix + embeddings @ rng.normal(size=(n_features, n_materials)) * 0.8
        return embeddings, matrix + rng.normal(size=matrix.shape) * 0.05

    def test_centring_is_per_protein_and_removes_the_level(self):
        matrix = np.array([[10.0, 12.0, 14.0], [1.0, 2.0, 3.0]])
        centred = pmtask.protein_centred(matrix)
        assert centred.mean(axis=1) == pytest.approx([0.0, 0.0], abs=1e-12)

    def test_shifting_one_proteins_level_changes_nothing_for_it_or_for_others(self):
        _, matrix = self._synthetic(interaction=False)
        shifted = matrix.copy()
        shifted[0] += 7.5
        assert pmtask.protein_centred(shifted) == pytest.approx(
            pmtask.protein_centred(matrix), abs=1e-12)

    def test_the_additive_prediction_is_the_same_for_every_material(self):
        embeddings, matrix = self._synthetic(interaction=False)
        fit = pmtask.fit_scores(matrix, embeddings, interaction=False)
        prediction = pmtask.predict_scores(fit, embeddings)
        assert prediction.shape == matrix.shape
        for column in range(1, prediction.shape[1]):
            assert prediction[:, column] == pytest.approx(prediction[:, 0], abs=1e-12)

    def test_the_interaction_prediction_varies_by_material(self):
        embeddings, matrix = self._synthetic(interaction=True)
        fit = pmtask.fit_scores(matrix, embeddings, interaction=True)
        prediction = pmtask.predict_scores(fit, embeddings)
        spread = np.abs(prediction - prediction.mean(axis=1, keepdims=True)).max()
        assert spread > 1e-6

    def test_tied_material_blocks_reduce_to_the_additive_coefficient(self):
        embeddings, matrix = self._synthetic(interaction=False)
        result = pmtask.nested_check(matrix, embeddings, tolerance=1e-6)
        assert result["within_tolerance"] is True

    def test_permuting_material_columns_permutes_the_blocks_and_nothing_else(self):
        embeddings, matrix = self._synthetic(interaction=True)
        order = np.array([2, 0, 3, 1])
        straight = pmtask.fit_scores(matrix, embeddings, interaction=True)
        shuffled = pmtask.fit_scores(matrix[:, order], embeddings, interaction=True)
        assert shuffled["coefficient"][np.argsort(order)] == pytest.approx(
            straight["coefficient"], abs=1e-6)

    def test_missing_cells_are_excluded_from_the_fit_and_from_the_score(self):
        embeddings, matrix = self._synthetic(interaction=True)
        holed = matrix.copy()
        holed[0, 0] = np.nan
        holed[3, :] = np.nan
        holed[3, 2] = matrix[3, 2]          # one cell left, so the protein is still usable
        fit = pmtask.fit_scores(holed, embeddings, interaction=True)
        assert np.isfinite(fit["coefficient"]).all()
        error = pmtask.squared_error(pmtask.predict_scores(fit, embeddings),
                                     pmtask.protein_centred(holed))
        assert np.isnan(error[0, 0])
        assert np.isnan(error[3, 0])
        assert np.isfinite(error[3, 2])

    def test_the_embedding_row_count_must_match_the_protein_count(self):
        embeddings, matrix = self._synthetic(interaction=False)
        with pytest.raises(ValueError):
            pmtask.fit_scores(matrix, embeddings[:-1], interaction=False)

    def test_penalty_selection_returns_a_grid_value_and_only_uses_training_cells(self):
        embeddings, matrix = self._synthetic(interaction=False)
        selection = pmtask.select_penalty(matrix, embeddings, interaction=False, n_folds=3)
        assert selection["selected_alpha"] in pmtask.ALPHA_GRID
        assert selection["selection_used_only_training_cells"] is True
        assert len(selection["grid"]) == len(pmtask.ALPHA_GRID)
        assert all(row["n_scored_cells"] > 0 for row in selection["grid"])

    def test_penalty_selection_can_be_repeated_exactly(self):
        embeddings, matrix = self._synthetic(interaction=True)
        first = pmtask.select_penalty(matrix, embeddings, interaction=True, n_folds=3, seed=7)
        second = pmtask.select_penalty(matrix, embeddings, interaction=True, n_folds=3, seed=7)
        assert first == second

    def test_penalty_selection_honours_homology_groups(self):
        embeddings, matrix = self._synthetic(interaction=False, n_proteins=12)
        groups = np.array(["a"] * 6 + ["b"] * 6)
        selection = pmtask.select_penalty(matrix, embeddings, interaction=False, groups=groups,
                                          n_folds=2, seed=3)
        assert selection["selected_alpha"] in pmtask.ALPHA_GRID


class TestCombineContrastTensors:
    def _contrast(self, name: str, materials: list[str], environment: str = "one_fluid"):
        observations = []
        for protein in ("p1", "p2", "p3"):
            for material in materials:
                observations.append(pmtask.Observation(
                    protein=protein, material=material, environment=environment,
                    replicate=0, value=1.0))
        return pmtask.PMTensor(
            name=name, endpoint="corona_enrichment", evidence_level="EXPERIMENTAL_INDIRECT",
            kind="contrast", unit="log2 difference", observations=observations)

    def test_two_contrasts_against_one_reference_combine(self):
        combined = pmtask.combine_contrast_tensors(
            [self._contrast("a", ["hub", "rim1"]), self._contrast("b", ["hub", "rim2"])],
            name="combined")
        assert sorted(combined.materials) == ["hub", "rim1", "rim2"]
        assert combined.kind == "contrast"
        assert len(combined.proteins) == 3

    def test_contrasts_against_different_controls_are_refused(self):
        with pytest.raises(ValueError, match="different controls"):
            pmtask.combine_contrast_tensors(
                [self._contrast("a", ["hub", "rim1"], environment="fluid_a"),
                 self._contrast("b", ["hub", "rim2"], environment="fluid_b")],
                name="combined")

    def test_an_absolute_tensor_is_refused(self):
        absolute = pmtask.PMTensor(
            name="absolute", endpoint="corona_enrichment", evidence_level="EXPERIMENTAL_INDIRECT",
            kind="cell", unit="log2",
            observations=[pmtask.Observation(protein="p1", material="m", environment="e",
                                             replicate=0, value=1.0)])
        with pytest.raises(ValueError, match="only contrast tensors"):
            pmtask.combine_contrast_tensors([absolute], name="combined")


@pytest.mark.skipif(not PS_CORONA.is_file(), reason="PS corona deposit not present")
class TestPSCoronaTensor:
    def test_it_carries_four_states_three_replicates_and_one_environment(self):
        built = pmtask.load_ps_corona_tensor()
        assert built.materials == ["PS1000_neutral", "PS100_amine", "PS100_carboxyl",
                                   "PS100_neutral"]
        assert built.environments == ["serum"]
        assert len(built.proteins) == 280
        assert len(built.observations) == 280 * 4 * 3

    def test_a_material_state_is_not_reduced_to_a_charge(self):
        built = pmtask.load_ps_corona_tensor()
        assert "PS100_amine" in built.materials
        assert not any("positive" in material or "charge" in material
                       for material in built.materials)

    def test_the_imputation_status_is_recorded_as_unknown(self):
        built = pmtask.load_ps_corona_tensor()
        assert any("imputation state of every cell is 'unknown'" in note
                   for note in built.processing_notes)


@pytest.mark.skipif(not MATERIAL_PANEL.is_file(), reason="PXD061584 deposit not present")
class TestMaterialPanelTensor:
    def test_the_default_identity_rule_keeps_only_single_accession_groups(self):
        single = pmtask.load_material_panel_tensor(identity="single_accession")
        assert all(";" not in protein for protein in single.proteins)
        assert len(single.proteins) == 171

    def test_the_wider_rule_keeps_more_and_the_two_differ(self):
        single = pmtask.load_material_panel_tensor(identity="single_accession")
        every = pmtask.load_material_panel_tensor(identity="all")
        assert len(every.proteins) > len(single.proteins)
        assert set(single.proteins) <= set(every.proteins)

    def test_seven_material_states_and_no_control(self):
        built = pmtask.load_material_panel_tensor()
        assert built.materials == ["PA", "PET", "PLA", "PP", "PS100", "PS1000", "PVC"]
        assert "control_no_particle" in pmtask.load_material_panel_tensor(
            include_control=True).materials

    def test_a_zero_is_not_detected_rather_than_a_low_abundance(self):
        built = pmtask.load_material_panel_tensor()
        assert min(observation.value for observation in built.observations) > -np.inf
        assert any("never as a low abundance" in note for note in built.processing_notes)

    def test_the_material_batch_confound_is_declared(self):
        built = pmtask.load_material_panel_tensor()
        assert any("CONFOUNDED WITH RUN BATCH" in confound for confound in built.confounds)

    def test_an_unknown_identity_mode_is_refused(self):
        with pytest.raises(ValueError):
            pmtask.load_material_panel_tensor(identity="whatever")


@pytest.mark.skipif(not PLA_CORONA.is_file(), reason="PLA corona deposit not present")
class TestPLACoronaPairTensor:
    def test_the_published_difference_is_reproduced_from_the_group_means(self):
        """The loader raises if it is not, so reaching here is the check."""
        built = pmtask.load_pla_corona_pair_tensor()
        assert built.kind == "contrast"
        assert built.materials == ["PLA_photoaged_15d_UV254", "PLA_pristine"]

    def test_the_shared_control_is_declared(self):
        built = pmtask.load_pla_corona_pair_tensor()
        assert any("same three HP measurements" in note for note in built.environment_notes)

    def test_the_single_material_view_has_one_material_and_no_contrast(self):
        single = pmtask.load_pla_corona_2025_single_tensor()
        assert len(single.materials) == 1


@pytest.mark.skipif(not PLA_UV.is_file(), reason="PXD060795 deposit not present")
class TestPLAReplicationTensor:
    def test_the_two_material_states_are_pristine_and_aged(self):
        built = pmtask.load_pla_uv_replication_tensor()
        assert built.materials == ["PLA_photoaged_uv_aged", "PLA_pristine"]
        assert built.kind == "contrast"

    def test_the_sample_identity_comes_from_the_deposit_columns(self):
        built = pmtask.load_pla_uv_replication_tensor()
        assert any("F1-F3" in note for note in built.environment_notes)
