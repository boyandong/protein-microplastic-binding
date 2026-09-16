"""Run the Analog Expert against the real reference bank.

Query: hen egg-white lysozyme on polystyrene -- the protein and surface of the two
lysozyme reference observations. The query itself is withheld, so whatever comes
back is genuinely other experience.

    python tools/analog_check.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.analog import (  # noqa: E402
    AnalogConfig, AnalogExpert, ReferenceBank, make_identity_lookup,
)
from psbinder.datasets import build_registry  # noqa: E402
from psbinder.inputs import environment_from_dict, surface_from_dict  # noqa: E402
from psbinder.observations import load_observation_records  # noqa: E402
from psbinder.systemstate import build_environment_state, build_material_state  # noqa: E402

LYSOZYME = (
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALL"
    "SSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
)


def main() -> int:
    registry, reports = build_registry(pepbd_limit_per_polymer=None)
    print("loaded:", {name: value.get("n_samples", value.get("error")) for name, value in reports.items()})

    bad = [sample for sample in registry.samples if sample.dataset == "bad2"]
    print(f"\nBAD records: {len(bad)}")
    print("endpoints:", Counter(sample.endpoint for sample in bad))
    print("tiers:", Counter(sample.tier for sample in bad))
    print("polymers:", Counter(sample.polymer for sample in bad).most_common(8))
    with_sequence = [sample for sample in bad if sample.sequence]
    print(f"records carrying a sequence: {len(with_sequence)}")

    observations = load_observation_records(ROOT / "data" / "published_observations.jsonl")
    print(f"\npublished observations: {len(observations)}")
    for observation in observations:
        print(f"  {observation.observation_id}: {observation.protein_label} / "
              f"{observation.polymer}-{observation.functional_group} / "
              f"match={observation.protein_match} / "
              f"targets={[t.kind for t in observation.targets]}")

    bank = ReferenceBank(samples=bad, observations=observations)
    print(f"\nbank: {bank.describe()}")

    with_sequence = [sample for sample in bad if sample.sequence]
    print(f"bank entries carrying a sequence: {len(with_sequence)} / {len(bad)}")
    print(f"distinct accessions in the bank: "
          f"{len({sample.group_keys.get('accession') for sample in with_sequence})}")

    raw_surface = surface_from_dict(dict(polymer="PS", form="particle", functional_group="sulfate",
                                         particle_diameter_nm=100.0, water_contact_angle_deg=85.0,
                                         zeta_potential_mv=-70.0))
    raw_environment = environment_from_dict(dict(ph=7.0, ionic_strength_m=0.01, temperature_c=25.0,
                                                 protein_concentration_mg_ml=0.1))
    environment = build_environment_state(raw_environment, raw_surface)
    surface = build_material_state(raw_surface, raw_environment)
    print(f"\nsurface: polymer={surface.polymer} group={surface.functional_group} "
          f"A_M={surface.aromaticity_index} D_M={surface.hbond_donor} A_M_hb={surface.hbond_acceptor}")
    print(f"environment: pH={environment.ph} I={environment.ionic_strength_m} "
          f"debye_nm={environment.debye_length_nm}")

    # The query is lysozyme on sulfate polystyrene at pH 7, near-neutral ionic strength.
    # Its own reference observation is withheld, and so is every BAD record of lysozyme
    # itself, so nothing below can be the answer read back from the question.
    lysozyme_records = {sample.sample_id for sample in bad
                        if sample.group_keys.get("accession") == "P00698"}
    print(f"\nwithholding {len(lysozyme_records)} BAD lysozyme records and the lysozyme observation")
    bank.add_hidden(lysozyme_records)
    print(f"bank after withholding: {bank.describe()['size']} cases")

    lookup = make_identity_lookup()
    for config in (AnalogConfig(),
                   AnalogConfig(allow_unspecified_group=True)):
        expert = AnalogExpert(bank, config)
        print(f"\n### allow_unspecified_group={config.allow_unspecified_group} "
              f"| bank outcome scales: {expert.target_scales()}")
        for endpoint in ("direct_adsorption", "corona_enrichment"):
            assessment = expert.assess(
                LYSOZYME, surface, environment, endpoint,
                identity_lookup=lookup, query_id="obs_lysozyme_sulfatePS_particle_pH7",
            )
            print(f"\n=== endpoint={endpoint} ===")
            print(f"  available={assessment.available} n_cases={assessment.n_cases} "
                  f"N_eff={assessment.n_eff:.3f} (records {assessment.n_eff_records:.2f}, "
                  f"series {assessment.n_independent_series}) confidence={assessment.confidence} "
                  f"withheld={assessment.withheld_cases} incomparable={assessment.incomparable_cases} "
                  f"supporting={len(assessment.supporting_cases)}")
            print(f"  prediction={assessment.prediction} on scale={assessment.target_scale}")
            print(f"  reason={assessment.reason}")
            for label, group in (("STRICT", assessment.cases),
                                 ("TRANSFER", assessment.supporting_cases)):
                for case in group:
                    identity = case.detail.get("identity")
                    identity_text = (f"id={identity['identity']:.3f} cov={identity['coverage']:.3f} "
                                     f"eff={identity['effective']:.3f}") if identity else "no alignment"
                    tgt = case.target
                    print(f"    [{label}] [{case.sample_id}] w={case.weight:.4f} "
                          f"mat={case.material_similarity:.3f} S_p={case.s_protein:.3f} "
                          f"S_s={case.s_surface:.3f} S_e={case.s_environment:.3f}")
                    print(f"        target={tgt.value:.3f} on {tgt.scale}")
                    print(f"        {case.surface_description} | {case.citation[:52]} | {identity_text}")
    print(f"\nalignments computed: {len(lookup.cache)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
