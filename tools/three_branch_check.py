"""End-to-end check of the three-branch analysis on the real cases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psbinder.analysis import full_analysis, model_only_predict  # noqa: E402
from psbinder.inputs import environment_from_dict, load_config, read_proteins, surface_from_dict  # noqa: E402
from psbinder.observations import load_observation_records  # noqa: E402
from psbinder.protein_retrieval import retrieve  # noqa: E402

CASES = {
    "Case A: lysozyme + plain planar PS, pD 4.8, very low I": dict(
        surface=dict(polymer="PS", form="film", functional_group="none", water_contact_angle_deg=90.0),
        env=dict(ph=4.8, ionic_strength_m=0.001, temperature_c=25.0,
                 protein_concentration_mg_ml=5.0, incubation_time_h=18.0,
                 buffer="unbuffered D2O", solvent="D2O",
                 solution_volume_ml=0.5, available_surface_area_m2=3.6e-4),
    ),
    "Case B: lysozyme + sulfate PS particles, pH 7, 10 mM": dict(
        surface=dict(polymer="PS", form="particle", functional_group="sulfate", particle_diameter_nm=100.0),
        env=dict(ph=7.0, ionic_strength_m=0.01, temperature_c=25.0,
                 protein_concentration_mg_ml=0.1, plastic_concentration_mg_ml=0.1,
                 incubation_time_h=18.0, buffer="10 mM phosphate", solvent="water",
                 solution_volume_ml=1.0),
    ),
}


def main() -> int:
    config = load_config(ROOT / "config" / "ps_v2.json")
    record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
    observations = load_observation_records(ROOT / "data" / "published_observations.jsonl")
    print(f"loaded {len(observations)} curated observation(s)")

    for name, case in CASES.items():
        surface = surface_from_dict(case["surface"])
        environment = environment_from_dict(case["env"])
        bundle = retrieve(
            record.scored_sequence,
            cache_directory=ROOT / "cache" / "http",
            structure_directory=ROOT / "structures" / "fetched",
            protein_id=record.protein_id,
            polymer=surface.polymer,
            observations_path=None,
            surface=surface,
            environment=environment,
        )
        analysis = full_analysis(
            record, surface, environment, config,
            observations=observations, evidence_bundle=bundle,
            structure_dir=ROOT / "structures" / "fetched",
        )
        m = analysis.model_only
        print("=" * 88)
        print(name)
        print(f"  retrieved identity : {bundle.identity.get('accession') or 'not resolved'}"
              f" | structure {bundle.structure.identifier} ({bundle.structure.grade},"
              f" {bundle.structure.stars}/5)")
        print("  --- MODEL-ONLY (branch A) ---")
        for contribution in m.mechanism.contributions:
            print(f"      {contribution.name:<32} {contribution.value:+7.3f} kT  [{contribution.provenance}]")
        print(f"      total {m.mechanism.total_kt:+.3f} kT")
        print(f"      prior probability      : {m.mechanism.prior_probability:.3f}"
              if m.mechanism.prior_probability is not None else "      prior probability      : n/a")
        print(f"      learned residual logit : {m.learned.residual_logit:+.3f}  (state {m.learned.state})")
        print(f"      FINAL model-only       : {m.rating}  p={m.final_probability}  conf={m.confidence}")
        print(f"      weakest coefficient    : {m.provenance['weakest_coefficient_provenance']}")
        print("  --- EXPERIMENTAL EVIDENCE (branch B) ---")
        for item in analysis.evidence[:3]:
            targets = "; ".join(
                f"{t.kind}={t.qualitative_label}"
                + (f" ({t.value} {t.unit})" if t.value is not None else "")
                for t in item.targets
            )
            print(f"      {item.observation_id}: {targets}")
            print(f"        match protein={item.conditions.get('_protein_match')}"
                  f" surface={item.conditions.get('_surface_match')}"
                  f" condition={item.conditions.get('_condition_match')}"
                  f" quality={item.quality.score()}")
        print("  --- COMPARISON (branch C) ---")
        print(f"      agreement        : {analysis.conflict.agreement}")
        print(f"      detail           : {analysis.conflict.agreement_detail}")
        print(f"      evidence-informed: {analysis.conflict.evidence_informed_assessment}")
        for driver in analysis.conflict.drivers[:4]:
            print(f"        driver [{driver.axis}] {driver.possible_explanation[:110]}")
        print(f"      next experiment  : {analysis.conflict.next_experiment[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
