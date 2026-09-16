"""Developer smoke harness for the three-branch system.

Run with:      python tools/smoke_v2.py
Offline run:   python tools/smoke_v2.py --offline

Not a unit test. It runs the two diagnostic lysozyme cases through all three
branches and prints what each one said. Uses the network on a cold cache.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODULES = [
    "geometry", "models", "netio", "evidence", "inputs", "structio", "surface",
    "plastic", "environment", "interaction", "layers", "rigor", "observations",
    "published", "mechanism", "embeddings", "deepbranch", "uncertainty",
    "conflict", "protein_retrieval", "pipeline", "analysis", "ledger",
    "report_v3", "validation", "cli",
]

for name in MODULES:
    try:
        importlib.import_module(f"psbinder.{name}")
    except Exception as exc:  # noqa: BLE001 - the harness reports the failure
        print(f"IMPORT FAIL {name}: {type(exc).__name__}: {exc}")
        raise SystemExit(1)
print("all modules import")

from psbinder.analysis import full_analysis  # noqa: E402
from psbinder.inputs import environment_from_dict, load_config, read_proteins, surface_from_dict  # noqa: E402
from psbinder.observations import load_observation_records  # noqa: E402
from psbinder.protein_retrieval import retrieve  # noqa: E402

CASES = {
    "Case A: lysozyme + plain planar PS film, pD 4.8, very low I": dict(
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
    parser = argparse.ArgumentParser(description="three-branch smoke harness")
    parser.add_argument("--offline", action="store_true", help="use cached/local data only")
    args = parser.parse_args()

    config = load_config(ROOT / "config" / "ps_v2.json")
    record = read_proteins(ROOT / "inputs" / "query_002.fasta")[0]
    observations = load_observation_records(ROOT / "data" / "published_observations.jsonl")

    for name, case in CASES.items():
        surface = surface_from_dict(case["surface"])
        environment = environment_from_dict(case["env"])
        bundle = retrieve(
            record.scored_sequence,
            cache_directory=ROOT / "cache" / "http",
            structure_directory=ROOT / "structures" / "fetched",
            protein_id=record.protein_id,
            polymer=surface.polymer,
            offline=args.offline,
            observations_path=None,
            surface=surface,
            environment=environment,
        )
        analysis = full_analysis(
            record, surface, environment, config,
            observations=observations,
            structure_dir=ROOT / "structures" / "fetched",
            evidence_bundle=bundle,
        )
        model = analysis.model_only
        print("=" * 84)
        print(name)
        print(f"  retrieved : {bundle.identity.get('accession') or 'not resolved'}"
              f" | {bundle.structure.identifier} ({bundle.structure.grade}, {bundle.structure.stars}/5)")
        print("  BRANCH A  model-only")
        for contribution in model.mechanism.contributions:
            print(f"      {contribution.name:<32} {contribution.value:+7.3f} {contribution.unit:<3}"
                  f" [{contribution.provenance}]")
        print(f"      prior p = {model.mechanism.prior_probability:.3f}"
              if model.mechanism.prior_probability is not None else "      prior p = n/a")
        print(f"      learned residual = {model.learned.residual_logit:+.3f} ({model.learned.state})")
        print(f"      FINAL = {model.rating} (p={model.final_probability}, conf {model.confidence})")
        print("  BRANCH B  experimental evidence")
        for observation in analysis.evidence[:2]:
            targets = "; ".join(f"{t.kind}={t.qualitative_label}" for t in observation.targets)
            print(f"      {observation.observation_id}: {targets}"
                  f" [protein={observation.conditions.get('_protein_match')}"
                  f" surface={observation.conditions.get('_surface_match')}"
                  f" condition={observation.conditions.get('_condition_match')}]")
        print("  BRANCH C  comparison")
        print(f"      agreement = {analysis.conflict.agreement}"
              f" ({analysis.conflict.agreement_detail})")
        print(f"      evidence-informed = {analysis.conflict.evidence_informed_assessment}")
        for driver in analysis.conflict.drivers[:3]:
            print(f"        driver [{driver.axis}] {driver.possible_explanation[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
