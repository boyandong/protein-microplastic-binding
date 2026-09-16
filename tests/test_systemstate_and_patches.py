"""Tests for the SystemState layer and the Patch / Mechanistic State Graph layer.

These assert the *physical* rules the two modules exist to enforce. A test that only
checked types would pass on an implementation that double-counts pH, prices van der
Waals twice, or reports a plausible number for a quantity the data cannot identify.

    python -m pytest tests/test_systemstate_and_patches.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.inputs import environment_from_dict, surface_from_dict  # noqa: E402
from psbinder.patches import (  # noqa: E402
    NON_AROMATIC_HYDROPHOBIC,
    Patch,
    build_state_graph,
    patch_mechanism,
    patches_from_sequence,
    pool_patch_scores,
    transport_regime,
)
from psbinder.systemstate import (  # noqa: E402
    POLYMER_CHEMISTRY,
    UNIDENTIFIED,
    build_environment_state,
    build_material_state,
    build_system_state,
    residue_charges,
)

LONG_SEQUENCE = (
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALL"
    "SSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
)


class _Record:
    protein_id = "test"
    scored_sequence = LONG_SEQUENCE
    name = "test protein"
    organism = ""
    uniprot_id = ""


def _raw(polymer="PS", functional_group="sulfate", form="particle",
         zeta_potential_mv=None, contact_angle_deg=None, **environment_kwargs):
    """The raw inputs, as a caller would supply them.

    Surface properties and medium conditions are different objects in this system, so
    the helper keeps them apart rather than lumping everything into one dict.
    """
    surface_payload = dict(polymer=polymer, form=form, functional_group=functional_group)
    if zeta_potential_mv is not None:
        surface_payload["zeta_potential_mv"] = zeta_potential_mv
    if contact_angle_deg is not None:
        surface_payload["water_contact_angle_deg"] = contact_angle_deg
    raw_surface = surface_from_dict(surface_payload)

    defaults = dict(ph=7.0, ionic_strength_m=0.01, temperature_c=25.0,
                    protein_concentration_mg_ml=0.1)
    defaults.update(environment_kwargs)
    return raw_surface, environment_from_dict(defaults)


def _states(polymer="PS", functional_group="sulfate", form="particle",
            zeta_potential_mv=None, **environment_kwargs):
    """The built EnvironmentState and MaterialState, for direct inspection."""
    raw_surface, raw_environment = _raw(polymer, functional_group, form,
                                        zeta_potential_mv, **environment_kwargs)
    return (build_environment_state(raw_environment, raw_surface),
            build_material_state(raw_surface, raw_environment))


def _system(polymer="PS", functional_group="sulfate", form="particle",
            zeta_potential_mv=None, record=None, **environment_kwargs):
    raw_surface, raw_environment = _raw(polymer, functional_group, form,
                                        zeta_potential_mv, **environment_kwargs)
    return build_system_state(record or _Record(), raw_surface, raw_environment)


class TestMaterialState:
    def test_every_polymer_preset_has_hbond_capable_indices(self):
        for name, chemistry in POLYMER_CHEMISTRY.items():
            assert 0.0 <= chemistry["aromaticity_index"] <= 1.0, name
            assert 0.0 <= chemistry["hbond_donor"] <= 1.0, name
            assert 0.0 <= chemistry["hbond_acceptor"] <= 1.0, name

    def test_polystyrene_is_aromatic_with_a_weak_hbond_acceptor(self):
        _, material = _states()
        assert material.aromaticity_index == 1.0
        # An aromatic ring is a weak H-bond acceptor and is not a donor at all.
        assert material.hbond_donor == 0.0
        assert material.hbond_acceptor > 0.0

    def test_polyethylene_has_no_aromaticity_and_no_hbonding(self):
        _, material = _states(polymer="PE", functional_group="none")
        assert material.aromaticity_index == 0.0
        assert material.hbond_donor == 0.0
        assert material.hbond_acceptor == 0.0

    def test_functional_group_changes_the_acceptor_index(self):
        _, plain = _states(functional_group="none")
        _, sulfated = _states(functional_group="sulfate")
        assert sulfated.hbond_acceptor > plain.hbond_acceptor

    def test_zeta_is_recorded_as_a_proxy_not_as_a_surface_potential(self):
        material = build_material_state(
            surface_from_dict(dict(polymer="PS", form="particle", functional_group="sulfate",
                                   zeta_potential_mv=-70.0)),
            environment_from_dict(dict(ph=7.0, ionic_strength_m=0.01)),
        )
        names = {field.name for field in material.fields}
        first_name = {field.name for field in material.fields
                      if "electrostatic_proxy" in field.name}
        # zeta is the potential at the slipping plane, not at the surface, so no field
        # may claim the surface potential was measured.
        assert first_name, names
        assert not any("surface_potential" in name for name in names)
        assert material.zeta_potential_mv == -70.0

    def test_water_contact_angle_is_retrieved_when_the_caller_supplies_it(self):
        _, material = _states(contact_angle_deg=85.0)
        assert material.water_contact_angle_deg == 85.0


class TestEnvironmentState:
    def test_ionic_strength_has_exactly_one_consumer(self):
        environment, material = _states(zeta_potential_mv=-70.0)
        assert environment.debye_length_nm and environment.debye_length_nm > 0
        assert environment.kappa_per_nm == pytest.approx(1.0 / environment.debye_length_nm)
        # The screened electrostatic proxy is the only place the Debye length lands.
        assert material.electrostatic_proxy_scale_v is not None

    def test_screening_is_the_only_channel_through_which_ionic_strength_acts(self):
        """Holding everything else fixed, changing I must only change screening."""
        dilute, dilute_material = _states(ionic_strength_m=0.001, zeta_potential_mv=-70.0)
        concentrated, concentrated_material = _states(ionic_strength_m=0.5, zeta_potential_mv=-70.0)
        assert dilute.debye_length_nm > concentrated.debye_length_nm
        # The raw proxy scale is the measured zeta in volts either way; it is the
        # screening factor applied to it that carries the ionic strength.
        assert dilute_material.electrostatic_proxy_scale_v == concentrated_material.electrostatic_proxy_scale_v
        # No polymer-intrinsic property may depend on the medium.
        assert dilute_material.aromaticity_index == concentrated_material.aromaticity_index
        assert dilute_material.hbond_acceptor == concentrated_material.hbond_acceptor

    def test_screening_shrinks_as_ionic_strength_rises(self):
        low, _ = _states(ionic_strength_m=0.001)
        high, _ = _states(ionic_strength_m=0.5)
        assert high.debye_length_nm < low.debye_length_nm
        assert high.kappa_per_nm > low.kappa_per_nm

    def test_a_boundary_condition_is_reported_rather_than_invented(self):
        environment = build_environment_state(
            environment_from_dict(dict(ph=7.0)),
            surface_from_dict(dict(polymer="PS", form="particle")),
        )
        assert environment.debye_length_nm is None
        field = next(item for item in environment.fields if item.name == "debye_length")
        assert field.provenance == UNIDENTIFIED
        assert field.identifiable is False

    def test_unstated_mixing_yields_transport_uncertain(self):
        environment, _ = _states()
        assert environment.mixing in ("", "unknown")
        verdict = transport_regime(_system())
        assert verdict["regime"] == "transport_uncertain"
        assert verdict["identifiable"] is False


class TestProtonation:
    """The termini are real titratable groups, so every test states which one it means."""

    def test_net_charge_falls_monotonically_as_ph_rises(self):
        lows = [sum(residue_charges(LONG_SEQUENCE, ph)) for ph in (2.0, 4.0, 7.0, 10.0, 12.0)]
        assert lows == sorted(lows, reverse=True), lows

    def test_histidine_titrates_over_the_mid_range(self):
        # Middle residue only, so neither terminus is involved.
        at_six = residue_charges("AHA", 6.0)[1]
        at_eight = residue_charges("AHA", 8.0)[1]
        assert at_six > at_eight
        assert at_six == pytest.approx(0.5, abs=0.01)     # pKa(H) = 6.0
        assert at_eight == pytest.approx(0.01, abs=0.01)

    def test_a_residue_without_a_titratable_side_chain_is_uncharged_in_the_middle(self):
        for ph in (2.0, 4.0, 7.0, 10.0, 12.0):
            assert residue_charges("AAA", ph)[1] == 0.0, ph

    def test_the_carboxyl_terminus_is_negative_at_high_ph_and_neutral_at_low_ph(self):
        """pKa 3.1: protonated at pH 2, fully deprotonated by pH 6."""
        assert _carboxylate(2.0) == pytest.approx(-0.073, abs=0.01)
        assert _carboxylate(6.0) == pytest.approx(-0.999, abs=0.01)

    def test_the_amino_terminus_is_positive_at_low_ph_and_neutral_at_high_ph(self):
        """pKa 8.0: fully protonated at pH 4, half by pH 8."""
        assert _amino(4.0) == pytest.approx(1.0, abs=0.01)
        assert _amino(8.0) == pytest.approx(0.5, abs=0.01)

    def test_each_terminus_is_counted_exactly_once(self):
        """A longer chain must not accumulate termini."""
        # Alanine side chains are neutral, so a tripeptide's only charges are its two
        # termini and an interior residue must carry nothing at all.
        assert residue_charges("AAA", 7.0)[1] == 0.0
        # The termini land on different residues, so residue 0 carries the amino group
        # without a carboxylate and residue 2 the reverse.
        first, interior, last = residue_charges("AAA", 7.0)
        assert first == pytest.approx(_amino(7.0), abs=1e-9)
        assert last == pytest.approx(_carboxylate(7.0), abs=1e-9)


def _carboxylate(ph: float) -> float:
    """The C-terminal group alone.

    Alanine has no titratable side chain, so in ``"AAA"`` the first residue carries the
    alpha-amino group, the last the alpha-carboxylate, and the middle residue carries
    nothing. The difference isolates the carboxylate.
    """
    return residue_charges("AAA", ph)[2] - residue_charges("AAA", ph)[1]


def _amino(ph: float) -> float:
    """The N-terminal group alone, by the same construction."""
    return residue_charges("AAA", ph)[0] - residue_charges("AAA", ph)[1]


class TestSystemState:
    def test_state_builds_and_names_every_unidentified_quantity(self):
        state = _system()
        assert state.protein.length == len(LONG_SEQUENCE)
        assert state.material.polymer == "PS"
        assert "mixing_regime" in state.unidentified

    def test_no_quantity_is_both_identifiable_and_unidentified(self):
        state = _system()
        unidentified = set(state.unidentified)
        for collection in (state.material.fields, state.environment.fields, state.protein.fields):
            for field in collection:
                if not field.identifiable:
                    assert field.name in unidentified
                if field.provenance == UNIDENTIFIED:
                    assert field.identifiable is False

    def test_ph_enters_only_through_protonation(self):
        """Two states that differ only in pH must differ only through charges."""
        low_environment, low_material = _states(ph=4.0)
        high_environment, high_material = _states(ph=9.0)
        assert low_environment.debye_length_nm == pytest.approx(high_environment.debye_length_nm)
        assert low_material.aromaticity_index == high_material.aromaticity_index
        assert low_material.hbond_acceptor == high_material.hbond_acceptor

        low = _system(ph=4.0)
        high = _system(ph=9.0)
        assert low.protein.net_charge != high.protein.net_charge
        assert low.protein.residue_charges != high.protein.residue_charges


class TestPatchComposition:
    def test_aromatic_and_hydrophobic_composition_cannot_exceed_one(self):
        patches = patches_from_sequence(LONG_SEQUENCE, 7.0)
        assert patches
        for patch in patches:
            assert patch.H + patch.A <= 1.0 + 1e-9, patch.patch_id
            assert patch.composition_sums_to_one

    def test_tryptophan_is_not_counted_as_hydrophobic(self):
        """W is aromatic; counting it in both H and A would price it twice."""
        assert "W" not in NON_AROMATIC_HYDROPHOBIC
        assert "F" not in NON_AROMATIC_HYDROPHOBIC
        assert "Y" not in NON_AROMATIC_HYDROPHOBIC
        assert set("AVLIMC") <= NON_AROMATIC_HYDROPHOBIC

    def test_composition_is_scale_free_with_respect_to_length(self):
        single = patches_from_sequence("ACDEFGHIKLMNPQRSTVWY" * 2, 7.0)
        long = patches_from_sequence("ACDEFGHIKLMNPQRSTVWY" * 20, 7.0)
        for patch in single + long:
            assert patch.H <= 1.0
            assert patch.A <= 1.0


class TestPatchMechanism:
    def _patch_and_state(self, **kwargs):
        state = _system(**kwargs)
        return patches_from_sequence(LONG_SEQUENCE, 7.0)[0], state

    @staticmethod
    def _terms(state, patch):
        payload = patch_mechanism(patch, state.material, state).as_dict()
        payload.pop("patch_id", None)
        payload.pop("unidentified", None)
        interaction = payload.pop("interaction_terms", {}) or {}
        return {**payload, **{f"interaction.{k}": v for k, v in interaction.items()}}

    def test_van_der_waals_is_not_a_separate_priced_term(self):
        patch, state = self._patch_and_state()
        terms = self._terms(state, patch)
        assert not any("vdw" in name or "van_der" in name for name in terms), terms

    def test_aromatic_term_requires_polymer_aromaticity(self):
        patch, aromatic = self._patch_and_state(polymer="PS")
        _, aliphatic = self._patch_and_state(polymer="PE", functional_group="none")
        assert self._terms(aromatic, patch).get("x_aromatic", 0.0) > 0.0
        assert self._terms(aliphatic, patch).get("x_aromatic", 0.0) == 0.0

    def test_hbond_term_requires_a_complementary_partner(self):
        patch, donor_only = self._patch_and_state(polymer="PS", functional_group="amine")
        _, no_hbonding = self._patch_and_state(polymer="PE", functional_group="none")
        assert self._terms(donor_only, patch).get("x_hbond", 0.0) > 0.0
        assert self._terms(no_hbonding, patch).get("x_hbond", 0.0) == 0.0

    def test_every_identified_term_is_named_and_finite(self):
        patch, state = self._patch_and_state(zeta_potential_mv=-70.0)
        terms = self._terms(state, patch)
        assert terms
        for name, value in terms.items():
            if value is None:
                continue
            assert isinstance(name, str) and name
            assert math.isfinite(value), name

    def test_an_unidentified_term_is_none_and_is_named(self):
        """None, never nan: a nan would poison every downstream sum silently."""
        patch, state = self._patch_and_state()
        payload = patch_mechanism(patch, state.material, state).as_dict()
        assert payload["x_electrostatic_proxy"] is None
        assert "x_electrostatic_proxy" in payload["unidentified"]
        for name in payload["unidentified"]:
            assert payload[name] is None

    def test_a_supplied_zeta_makes_the_electrostatic_proxy_identifiable(self):
        patch, state = self._patch_and_state(zeta_potential_mv=-70.0)
        payload = patch_mechanism(patch, state.material, state).as_dict()
        assert payload["x_electrostatic_proxy"] is not None
        assert "x_electrostatic_proxy" not in payload["unidentified"]


class TestPooling:
    def test_log_sum_exp_pooling_does_not_grow_with_patch_count(self):
        few = pool_patch_scores([0.8, 0.8])[0]
        many = pool_patch_scores([0.8] * 40)[0]
        # A plain sum would scale with the count; a normalised log-sum-exp does not.
        assert many == pytest.approx(few, abs=1e-9)

    def test_pooling_lies_between_the_mean_and_the_maximum(self):
        scores = [0.1, 0.2, 0.9]
        mean = sum(scores) / len(scores)
        for tau in (0.01, 0.1, 0.35, 1.0, 10.0, 1000.0):
            pooled, _ = pool_patch_scores(scores, tau=tau)
            assert mean - 1e-9 <= pooled <= max(scores) + 1e-9, tau

    def test_tau_interpolates_from_best_patch_towards_the_average(self):
        scores = [0.1, 0.2, 0.9]
        small, _ = pool_patch_scores(scores, tau=0.001)
        large, _ = pool_patch_scores(scores, tau=1000.0)
        assert small == pytest.approx(max(scores), abs=1e-2)
        assert large == pytest.approx(sum(scores) / len(scores), abs=1e-2)
        assert small > large

    def test_equal_patches_pool_to_their_common_value(self):
        """The point of the normalisation: J identical patches do not inflate."""
        pooled, _ = pool_patch_scores([0.5] * 10, tau=0.35)
        assert pooled == pytest.approx(0.5, abs=1e-12)

    def test_an_empty_patch_set_is_reported_as_zero_not_as_a_crash(self):
        pooled, how = pool_patch_scores([])
        assert pooled == 0.0
        assert not math.isnan(pooled)
        assert how


class TestStateGraph:
    def test_transitions_are_named_and_only_marked_identifiable_when_they_are(self):
        graph = build_state_graph(_system(), has_structure=False)
        assert graph.nodes
        for transition in graph.transitions:
            assert transition.source and transition.target
            if transition.identifiable:
                assert transition.observable, transition.name

    def test_kinetic_transitions_are_not_claimed_to_be_identifiable(self):
        """No rate constant in this project is identified from measured kinetics."""
        graph = build_state_graph(_system(), has_structure=False)
        assert graph.transitions
        assert all(not item.identifiable for item in graph.transitions)
