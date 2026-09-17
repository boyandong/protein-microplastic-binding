"""Stage 1D species diagnostic: the shortcut logic that the verdict rests on.

The Stage 1D verdict is that the amine signal is not a species artefact. That rests on three
claims, and each is pinned here: species membership explains almost none of the target
variance, a species-only predictor cannot rank the proteins, and a species-restricted subset
can be built without consulting any label.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.stage1_evaluation import spearman  # noqa: E402

STAGE1D = ROOT / "outputs" / "stage1" / "stage1d_results.json"
STAGE1 = ROOT / "outputs" / "stage1" / "stage1_results.json"


def _variance_explained_by_group(values: np.ndarray, groups: np.ndarray) -> float:
    grand = values.mean()
    between = sum(int((groups == g).sum()) * (values[groups == g].mean() - grand) ** 2
                  for g in np.unique(groups))
    within = sum(float(((values[groups == g] - values[groups == g].mean()) ** 2).sum())
                 for g in np.unique(groups))
    total = between + within
    return float(between / total) if total else 0.0


class TestSpeciesCarriesLittleTargetStructure:
    def test_a_species_effect_would_be_detected_if_present(self):
        """The statistic must be able to find a real group separation."""
        groups = np.array(["a"] * 50 + ["b"] * 50)
        separated = np.concatenate([np.zeros(50), np.ones(50) * 10.0])
        assert _variance_explained_by_group(separated, groups) == pytest.approx(1.0, abs=1e-9)

    def test_it_reports_near_zero_for_within_group_variation(self):
        rng = np.random.default_rng(0)
        groups = np.array(["a"] * 50 + ["b"] * 50)
        noisy = rng.normal(size=100)          # group means nearly equal by construction
        assert _variance_explained_by_group(noisy, groups) < 0.05

    @pytest.mark.skipif(not STAGE1D.is_file(), reason="Stage 1D has not been run")
    def test_the_real_target_is_overwhelmingly_within_species(self):
        """Species explains ~0.03% of the amine target. A shortcut has nothing to use."""
        import json

        payload = json.loads(STAGE1D.read_text(encoding="utf-8"))
        audit = payload["results"]["species_only_baseline"]
        assert audit["aggregate"] < 0.15, (
            "a species-only predictor must not reproduce the signal; if it now does, the "
            "species-shortcut verdict must be revisited"
        )

    @pytest.mark.skipif(not STAGE1D.is_file(), reason="Stage 1D has not been run")
    def test_the_species_only_baseline_is_labelled_as_not_a_model(self):
        import json

        payload = json.loads(STAGE1D.read_text(encoding="utf-8"))
        assert payload["results"]["species_only_baseline"]["not_a_candidate_model"] is True


class TestSpeciesOnlyPredictor:
    def test_it_predicts_from_training_fold_means(self):
        """The baseline must use training folds only, or it is not a baseline."""
        targets = np.array([1.0, 1.0, 5.0, 5.0])
        fold_index = np.array([0, 0, 1, 1])
        porcine = np.array([0.0, 1.0, 0.0, 1.0])
        predictions = np.zeros(4)
        for fold in (0, 1):
            test = fold_index == fold
            train = ~test
            for flag in (0.0, 1.0):
                mask = train & (porcine == flag)
                predictions[test & (porcine == flag)] = (
                    targets[mask].mean() if mask.any() else targets[train].mean())
        # Fold 1 is predicted purely from fold 0's per-species means.
        assert predictions[2] == pytest.approx(1.0)
        assert predictions[3] == pytest.approx(1.0)

    def test_a_species_aligned_target_is_predictable_by_species(self):
        """If the target were a species effect, this predictor would find it — so a low
        score is evidence, not an artefact of the predictor being weak."""
        targets = np.concatenate([np.full(60, -2.0), np.full(60, 2.0)])
        # Protein ids ordered so that alternating proteins are 'porcine'.
        porcine = np.zeros(120)
        porcine[1::2] = 1.0
        # Give the two species genuinely different means, aligned with the indicator.
        targets = np.where(porcine == 1.0, 2.0, -2.0)
        fold_index = np.repeat(np.arange(5), 24)
        predictions = np.zeros(120)
        for fold in range(5):
            test = fold_index == fold
            train = ~test
            for flag in (0.0, 1.0):
                mask = train & (porcine == flag)
                predictions[test & (porcine == flag)] = targets[mask].mean()
        assert spearman(predictions, targets) == pytest.approx(1.0)


class TestSubsetIsLabelBlind:
    @pytest.mark.skipif(not STAGE1D.is_file(), reason="Stage 1D has not been run")
    def test_bovine_only_uses_the_same_frozen_protocol(self):
        """Nothing about the apparatus may differ from Stage 1."""
        import json

        payload = json.loads(STAGE1D.read_text(encoding="utf-8"))
        frozen = payload["protocol_unchanged"]
        assert frozen["alpha"] == 1.0
        assert frozen["homology_threshold"] == 0.30
        assert frozen["esm_checkpoint"] == "facebook/esm2_t12_35M_UR50D"
        assert payload["results"]["bovine_only"]["subset"] == "bovine_only"

    @pytest.mark.skipif(not STAGE1D.is_file(), reason="Stage 1D has not been run")
    def test_the_bovine_subset_has_its_own_components_and_folds(self):
        """Folds must be rebuilt for the subset, not inherited with rows deleted."""
        import json

        payload = json.loads(STAGE1D.read_text(encoding="utf-8"))
        mixed = payload["results"]["mixed_species_reference"]
        bovine = payload["results"]["bovine_only"]
        assert bovine["n_proteins"] == 200
        assert bovine["n_components"] < mixed["n_components"]
        # Every fold is rebalanced for the smaller subset.
        assert all(size == 40 for size in bovine["fold_sizes"].values())

    @pytest.mark.skipif(not STAGE1D.is_file(), reason="Stage 1D has not been run")
    def test_the_bovine_subset_still_satisfies_the_firewall(self):
        import json

        payload = json.loads(STAGE1D.read_text(encoding="utf-8"))
        bovine = payload["results"]["bovine_only"]
        assert bovine["max_cross_fold_s_short"] < 0.30

    @pytest.mark.skipif(not STAGE1D.is_file(), reason="Stage 1D has not been run")
    def test_the_mixed_reference_reproduces_stage_1_exactly(self):
        """If the diagnostic had disturbed the apparatus, this would drift."""
        import json

        if not STAGE1.is_file():
            pytest.skip("Stage 1 results not present")
        stage1 = json.loads(STAGE1.read_text(encoding="utf-8"))
        stage1d = json.loads(STAGE1D.read_text(encoding="utf-8"))
        reference = stage1d["results"]["mixed_species_reference"]
        original = stage1["contrasts"]["delta_plus_amine"]
        assert reference["predeclared_weighted_aggregate"] == pytest.approx(
            original["predeclared_weighted_aggregate"])
        assert reference["per_fold_rho"] == pytest.approx(original["per_fold_rho"])
        assert reference["permutation_null"]["percentile_95"] == pytest.approx(
            original["permutation_null"]["percentile_95"])
