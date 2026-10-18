"""Command line interface.

Commands
--------
``rank``      three-branch analysis: model-only prediction, evidence, comparison
``evidence``  run only the evidence branch for one system (no model opinion)
``ledger``    print the coefficient ledger: what every number is and how it was obtained
``validate``  diagnostic reference cases plus the surface-charge sensitivity sweep
``rank-v1``   the V1 sequence-only ranker, kept so earlier runs stay reproducible
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .analysis import full_analysis, insufficient_data_model
from .deepbranch import MODEL_STATE_INSUFFICIENT_DATA, MODEL_STATE_NOT_TRAINED, DeepModel
from .embeddings import EmbeddingCache
from .environment import describe_environment
from .inputs import (
    ENVIRONMENT_COLUMNS,
    SURFACE_COLUMNS,
    environment_from_dict,
    load_config,
    read_proteins,
    read_table_rows,
    surface_from_dict,
)
from .ledger import build_ledger, render_ledger_text, write_ledger
from .priors import declaration_for
from .models import Environment, PlasticSurface
from .observations import load_observation_records
from .plastic import describe_surface, load_presets
from .protein_retrieval import retrieve
from .report import write_cards as write_cards_v1
from .report import write_csv as write_csv_v1
from .report import write_hotspots as write_hotspots_v1
from .report_v3 import write_cards, write_details, write_html, write_manifest, write_summary_csv
from .rigor import probe_embedding_backends
from .scoring import rank_proteins, select_experimental_panel
from .validation import load_reference_cases, run_all_diagnostics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_V2 = PROJECT_ROOT / "config" / "ps_v2.json"
DEFAULT_CONFIG_V1 = PROJECT_ROOT / "config" / "ps_v1.json"
DEFAULT_CASES = PROJECT_ROOT / "examples" / "reference_cases.json"
DEFAULT_OBSERVATIONS = PROJECT_ROOT / "data" / "published_observations.jsonl"
DEFAULT_CACHE = PROJECT_ROOT / "cache" / "http"
DEFAULT_EMBEDDING_CACHE = PROJECT_ROOT / "cache" / "embeddings"
DEFAULT_STRUCTURES = PROJECT_ROOT / "structures" / "fetched"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psbinder",
        description=(
            "Evidence-aware protein x plastic surface x environment adsorption assessment. "
            "Retrieve -> evaluate -> predict independently -> compare -> explain -> synthesise."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    rank = subparsers.add_parser(
        "rank",
        help="three-branch analysis for a protein collection against one described plastic surface",
    )
    rank.add_argument("input", type=Path)
    rank.add_argument("--out-dir", type=Path, default=Path("outputs") / "v3")
    rank.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V2)
    rank.add_argument("--structures", type=Path, default=None)
    rank.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS,
                      help="curated observation file; a missing file means no evidence branch")
    rank.add_argument("--no-evidence", action="store_true",
                      help="model-only mode: do not load or match any published observation")
    rank.add_argument("--no-retrieval", action="store_true",
                      help="skip network retrieval; use local structures and configuration only")
    rank.add_argument("--offline", action="store_true", help="cached/local data only; no sockets")
    rank.add_argument("--refresh", action="store_true", help="re-fetch cached responses")
    rank.add_argument("--no-sequence-search", action="store_true")
    rank.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    rank.add_argument("--embedding-cache", type=Path, default=DEFAULT_EMBEDDING_CACHE)
    rank.add_argument("--no-embedding-cache", action="store_true")
    rank.add_argument("--embedding-backend", default=None,
                      help="structural (default, always available) or esm/prott5 when torch is installed")
    rank.add_argument("--deep-model", type=Path, default=None,
                      help="a trained residual head (JSON). Without it the learned branch is untrained.")
    rank.add_argument("--deep-state", default=None,
                      choices=[MODEL_STATE_NOT_TRAINED, MODEL_STATE_INSUFFICIENT_DATA],
                      help="declared state of the learned branch when no trained head is loaded")
    rank.add_argument("--chain", default=None)
    rank.add_argument(
        "--endpoint", default="direct_adsorption",
        choices=["direct_adsorption", "corona_enrichment", "aggregation", "removal", "peptide_binding"],
        help="which physical endpoint is being predicted; this selects the applicable prior",
    )
    rank.add_argument("--surface-json", type=Path, default=None)
    rank.add_argument("--environment-json", type=Path, default=None)
    rank.add_argument("--write-ledger", action="store_true", help="also write the coefficient ledger")
    surface_group = rank.add_argument_group("plastic surface shortcuts")
    surface_group.add_argument("--polymer", default=None)
    surface_group.add_argument("--form", default=None, choices=["film", "particle"])
    surface_group.add_argument("--functional-group", default=None)
    surface_group.add_argument("--particle-diameter-nm", type=float, default=None)
    surface_group.add_argument("--zeta-mv", type=float, default=None)
    surface_group.add_argument("--charge-density-c-m2", type=float, default=None)
    surface_group.add_argument("--titratable-group-density-nm2", type=float, default=None)
    surface_group.add_argument("--contact-angle-deg", type=float, default=None)
    surface_group.add_argument("--aged", action="store_true", default=None)
    env_group = rank.add_argument_group("environment shortcuts")
    env_group.add_argument("--ph", type=float, default=None)
    env_group.add_argument("--ionic-strength-m", type=float, default=None)
    env_group.add_argument("--temperature-c", type=float, default=None)
    env_group.add_argument("--protein-concentration-mg-ml", type=float, default=None)
    env_group.add_argument("--plastic-concentration-mg-ml", type=float, default=None)
    env_group.add_argument("--incubation-time-h", type=float, default=None)
    env_group.add_argument("--buffer", default=None)
    env_group.add_argument("--solvent", default=None)
    env_group.add_argument("--solution-volume-ml", type=float, default=None)
    env_group.add_argument("--available-surface-area-m2", type=float, default=None)

    evidence = subparsers.add_parser(
        "evidence", help="run only the evidence branch for one case file"
    )
    evidence.add_argument("case_file", type=Path)
    evidence.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    evidence.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V2)
    evidence.add_argument("--out-dir", type=Path, default=Path("outputs") / "evidence")

    ledger = subparsers.add_parser("ledger", help="print the coefficient ledger")
    ledger.add_argument("--out", type=Path, default=None)
    ledger.add_argument("--json", action="store_true")

    env = subparsers.add_parser(
        "env", help="report which representation backends and datasets are available"
    )
    env.add_argument("--json", action="store_true")

    validate = subparsers.add_parser(
        "validate", help="run the diagnostic reference cases and the surface-charge sensitivity sweep"
    )
    validate.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    validate.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V2)
    validate.add_argument("--out-dir", type=Path, default=Path("outputs") / "validation")
    validate.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    validate.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)

    legacy = subparsers.add_parser("rank-v1", help="V1 sequence-only ranker (legacy, reproducible)")
    legacy.add_argument("input", type=Path)
    legacy.add_argument("--out-dir", type=Path, default=Path("outputs") / "v1")
    legacy.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V1)
    legacy.add_argument("--panel-size", type=int, default=8)

    return parser


def _default_structure_dir(config: dict, override: Path | None) -> Path | None:
    if override is not None:
        return override
    for candidate in config.get("structure_search_paths", []):
        path = (PROJECT_ROOT / candidate).resolve()
        if path.is_dir():
            return path
    return None


def _surface_from_args(args: argparse.Namespace, config: dict) -> PlasticSurface:
    if args.surface_json:
        return surface_from_dict(json.loads(Path(args.surface_json).read_text(encoding="utf-8")))
    defaults = dict(config.get("default_surface", {}))
    overrides = {
        "polymer": args.polymer,
        "form": args.form,
        "functional_group": args.functional_group,
        "particle_diameter_nm": args.particle_diameter_nm,
        "zeta_potential_mv": args.zeta_mv,
        "surface_charge_density_c_m2": args.charge_density_c_m2,
        "titratable_group_density_nm2": args.titratable_group_density_nm2,
        "water_contact_angle_deg": args.contact_angle_deg,
        "aged": args.aged,
    }
    payload = {**defaults, **{key: value for key, value in overrides.items() if value is not None}}
    payload.setdefault("label", f"{payload.get('polymer', 'PS')}_{payload.get('functional_group', 'unspecified')}")
    return surface_from_dict(payload)


def _environment_from_args(args: argparse.Namespace, config: dict) -> Environment:
    if args.environment_json:
        return environment_from_dict(json.loads(Path(args.environment_json).read_text(encoding="utf-8")))
    defaults = dict(config.get("default_environment", {}))
    overrides = {
        "ph": args.ph,
        "ionic_strength_m": args.ionic_strength_m,
        "temperature_c": args.temperature_c,
        "protein_concentration_mg_ml": args.protein_concentration_mg_ml,
        "plastic_concentration_mg_ml": args.plastic_concentration_mg_ml,
        "incubation_time_h": args.incubation_time_h,
        "buffer": args.buffer,
        "solvent": args.solvent,
        "solution_volume_ml": args.solution_volume_ml,
        "available_surface_area_m2": args.available_surface_area_m2,
    }
    payload = {**defaults, **{key: value for key, value in overrides.items() if value is not None}}
    return environment_from_dict(payload)


def _load_deep_model(args: argparse.Namespace) -> DeepModel:
    if args.deep_model:
        model = DeepModel.load(args.deep_model)
        model.notes.append(f"loaded trained residual head from {args.deep_model}")
        return model
    model = insufficient_data_model()
    if args.deep_state:
        model.state = args.deep_state
    return model


class _RankItem:
    """Minimal container so the report writers do not need the full ranking type."""

    __slots__ = ("record", "surface", "environment", "analysis", "rank")

    def __init__(self, record, surface, environment, analysis) -> None:
        self.record = record
        self.surface = surface
        self.environment = environment
        self.analysis = analysis
        self.rank = 0


def run_rank(args: argparse.Namespace) -> int:
    config_path = args.config.resolve()
    config = load_config(config_path)
    input_path = args.input.resolve()
    records = read_proteins(input_path)
    surface = _surface_from_args(args, config)
    environment = _environment_from_args(args, config)

    rows = read_table_rows(input_path)
    if rows and len(rows) == len(records):
        first = rows[0]
        if not args.surface_json and any(column in first for column in SURFACE_COLUMNS):
            parsed = surface_from_dict(first)
            if parsed is not None:
                surface = parsed
                print("surface descriptor taken from the input table", file=sys.stderr)
        if not args.environment_json and any(column in first for column in ENVIRONMENT_COLUMNS):
            parsed_environment = environment_from_dict(first)
            if parsed_environment is not None:
                environment = parsed_environment
                print("environment taken from the input table", file=sys.stderr)

    observations = []
    if not args.no_evidence and Path(args.observations).is_file():
        observations = load_observation_records(args.observations)
    elif not args.no_evidence:
        print(f"no observation file at {args.observations}; evidence branch will be empty", file=sys.stderr)

    structure_dir = _default_structure_dir(config, args.structures)
    embedding_cache = EmbeddingCache(args.embedding_cache, enabled=not args.no_embedding_cache)
    model = _load_deep_model(args)

    items: list[_RankItem] = []
    for record in records:
        bundle = None
        if not args.no_retrieval:
            bundle = retrieve(
                record.scored_sequence,
                cache_directory=args.cache_dir,
                structure_directory=structure_dir or DEFAULT_STRUCTURES,
                protein_id=record.protein_id,
                polymer=surface.polymer,
                offline=args.offline,
                sequence_search=not args.no_sequence_search,
                refresh=args.refresh,
                observations_path=None,
                surface=surface,
                environment=environment,
            )
            if record.uniprot_id and not bundle.identity.get("accession"):
                bundle.identity["accession"] = record.uniprot_id
        analysis = full_analysis(
            record, surface, environment, config,
            observations=observations,
            structure_dir=structure_dir,
            evidence_bundle=bundle,
            model=model,
            embedding_backend=args.embedding_backend,
            embedding_cache=embedding_cache,
            endpoint=args.endpoint,
        )
        items.append(_RankItem(record, surface, environment, analysis))

    # Ranking is over the model-only probability, never over the evidence.
    ranked = sorted(
        items,
        key=lambda item: (
            item.analysis.model_only.model_score is None,
            -(item.analysis.model_only.model_score or 0.0),
            item.record.protein_id,
        ),
    )
    for index, item in enumerate(ranked, start=1):
        item.rank = index

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_environment = ranked[0].environment if ranked else environment
    context = {
        "surface": describe_surface(surface, resolved_environment),
        "environment": describe_environment(resolved_environment, surface),
        "embedding_backends": {name: capability.as_dict()
                               for name, capability in probe_embedding_backends().items()},
        "learned_branch": {
            "state": model.state,
            "backend": model.backend,
            "lambda_max": model.lambda_max,
            "training": model.training,
            "notes": model.notes,
        },
        "observation_splits": _observation_split_summary(observations),
    }
    ledger = build_ledger()
    write_summary_csv(out_dir / "assessment.csv", ranked)
    write_details(out_dir / "details.json", ranked, context)
    write_cards(out_dir / "assessment.txt", ranked)
    write_html(out_dir / "report.html", ranked, context, config, ledger=ledger)
    if args.write_ledger:
        write_ledger(out_dir / "coefficient_ledger.json")
    write_manifest(out_dir / "run_manifest.json", {
        "tool_version": __version__,
        "model_name": config.get("model_name"),
        "model_version": config.get("model_version"),
        "scope": (
            "Three-branch evidence-aware assessment. The model-only prediction is independent of the "
            "experimental evidence and is never modified by it. Binding is never interpreted as removal."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "input_sha256": _sha256(input_path) if input_path.is_file() else "",
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path) if config_path.is_file() else "",
        "protein_count": len(ranked),
        "retrieval_enabled": not args.no_retrieval,
        "evidence_enabled": not args.no_evidence,
        "endpoint": args.endpoint,
        "applicable_prior": declaration_for(args.endpoint).prior,
        "prior_applicable": declaration_for(args.endpoint).applicable,
        "observations_path": str(args.observations),
        "surface": context["surface"],
        "environment": context["environment"],
        "learned_branch": context["learned_branch"],
        "embedding_backends": context["embedding_backends"],
        "observation_splits": context["observation_splits"],
        "coefficient_ledger_summary": {
            "counts_by_provenance": ledger["counts_by_provenance"],
            "warning": ledger["warning"],
        },
        "limitations": config.get("notes", []),
    })

    disagreed = sum(1 for item in ranked if item.analysis.conflict.agreement == "disagree")
    unknown = sum(1 for item in ranked if item.analysis.model_only.rating == "Unknown")
    print(
        f"Assessed {len(ranked)} protein(s); {unknown} Unknown; {disagreed} with a model/evidence "
        f"disagreement. Report: {out_dir / 'report.html'}"
    )
    return 0


def _observation_split_summary(observations) -> dict:
    from .observations import assert_no_split_leakage, split_summary

    return {
        "counts": split_summary(observations),
        "leakage_warnings": assert_no_split_leakage(observations),
    }


def run_evidence(args: argparse.Namespace) -> int:
    config = load_config(args.config.resolve())
    payload = json.loads(args.case_file.resolve().read_text(encoding="utf-8"))
    records = {record.protein_id: record for record in read_proteins(Path(payload["proteins"]))}
    cases = payload["cases"] if isinstance(payload["cases"], list) else [payload["cases"]]
    observations = load_observation_records(args.observations)
    from .published import rank_observations, summarise_matches

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for case in cases:
        record = records[case["protein_id"]]
        surface = surface_from_dict(case["surface"])
        environment = environment_from_dict(case["environment"])
        identity = {"accession": record.uniprot_id}
        matched = rank_observations(list(observations), identity, record.scored_sequence, surface, environment)
        report.append({
            "case_id": case.get("case_id", record.protein_id),
            "protein_id": record.protein_id,
            "observations": summarise_matches(matched),
            "exact_identity": identity.get("accession", ""),
        })
        print(f"{case.get('case_id', record.protein_id)}: {len(matched)} observation(s) matched")
        for item in report[-1]["observations"][:3]:
            print(f"    {item['observation_id']}: {item['protein_match']}/{item['surface_match']}/"
                  f"{item['condition_match']} quality={item['quality']['score']}")
    (out_dir / "evidence.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"Wrote {out_dir / 'evidence.json'}")
    return 0


def run_env(args: argparse.Namespace) -> int:
    """Report what the system can actually run, without changing anything."""
    from .datasets import RAW_ROOT
    from .embeddings import build_embedder
    from .esm_worker import environment_report

    report = {
        "main_interpreter": sys.executable,
        "isolated_environment": environment_report(),
        "embedding_backends": {},
        "raw_data_present": {
            name: (RAW_ROOT / name).is_dir()
            for name in ("psbinder", "bad2_molecularsense", "pepbd", "pla_protein_corona_2025")
        },
    }
    for backend in ("esm", "prott5", "structural"):
        _embedder, capability = build_embedder(backend)
        report["embedding_backends"][backend] = capability.as_dict()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    isolated = report["isolated_environment"]
    print("ENVIRONMENT")
    print(f"  main interpreter     : {report['main_interpreter']}")
    print(f"  isolated interpreter : {isolated.get('isolated_python')}"
          f" ({'present' if isolated.get('isolated_python_exists') else 'MISSING'})")
    if isolated.get("error"):
        print(f"  isolated error       : {isolated['error']}")
    else:
        print(f"  torch / transformers : {isolated.get('torch')} / {isolated.get('transformers')}")
    print()
    print("EMBEDDING BACKENDS")
    for name, capability in report["embedding_backends"].items():
        detail = capability.get("detail") or {}
        print(f"  {name:<12} {capability['state']:<14} {detail.get('model_name', '')} "
              f"{capability.get('reason', '')[:60]}")
    print()
    print("RAW DATA PRESENT")
    for name, present in report["raw_data_present"].items():
        print(f"  {name:<26} {'yes' if present else 'no'}")
    return 0


def run_ledger(args: argparse.Namespace) -> int:
    ledger = build_ledger()
    if args.out:
        write_ledger(args.out)
        print(f"Wrote {args.out}")
    if args.json:
        print(json.dumps(ledger, ensure_ascii=False, indent=2))
    else:
        print(render_ledger_text(ledger))
    return 0


def run_validate(args: argparse.Namespace) -> int:
    config_path = args.config.resolve()
    config = load_config(config_path)
    cases = load_reference_cases(args.cases.resolve(), config_path.parent)
    lookup: dict = {}
    for case in cases:
        relative = case.get("proteins", "inputs/query_002.fasta")
        for record in read_proteins((PROJECT_ROOT / relative).resolve()):
            lookup[record.protein_id] = record
    for case in cases:
        if "structure_path" in case and not Path(case["structure_path"]).is_absolute():
            case["structure_path"] = str((PROJECT_ROOT / case["structure_path"]).resolve())
    observations = (
        load_observation_records(args.observations) if Path(args.observations).is_file() else []
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_all_diagnostics(
        cases, lookup, config, config_path.parent,
        observations=observations,
        structure_directory=DEFAULT_STRUCTURES,
        cache_directory=args.cache_dir,
    )
    result["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["calibration_status"] = (
        "UNCALIBRATED: no coefficient in this system was fitted to a measured adsorption isotherm. "
        "The diagnostic cases are used to expose missing mechanisms, not to fit parameters."
    )
    (out_dir / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    for item in result["diagnostics"]:
        print(f"{item['case_id']}")
        print(f"    observed (evidence)     : {item['observed_label']}")
        print(f"    model-only prediction   : {item['model_only_rating']} "
              f"(p={item['model_only_probability']}, confidence {item['model_only_confidence']})")
        print(f"    mechanism prior         : {item['mechanism_rating']} (total {item['mechanism_total_kt']:+.2f} kT)")
        print(f"    learned residual        : {item['learned_residual_logit']:+.3f} "
              f"(state {item['learned_state']})")
        print(f"    agreement               : {item['agreement']} "
              f"(magnitude {item['disagreement_magnitude']})")
        print(f"    evidence-informed       : {item['evidence_informed_assessment']}")
        for driver in item["driver_axes"]:
            print(f"      possible driver: {driver}")
    print()
    print(f"model-only direction agreement on diagnostic cases: {result['model_only_agreement']}")
    print(f"agreement breakdown: {result['agreement_breakdown']}")
    print("Note: these cases are diagnostics. Agreement is not accuracy, and disagreement is not failure.")
    print(f"Wrote {out_dir / 'validation.json'}")
    return 0


def run_rank_v1(args: argparse.Namespace) -> int:
    if args.panel_size < 1:
        raise ValueError("--panel-size must be positive")
    input_path = args.input.resolve()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    records = read_proteins(input_path)
    ranked = rank_proteins(records, config)
    panel = select_experimental_panel(ranked, args.panel_size)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_v1(out_dir / "ranking.csv", ranked)
    write_hotspots_v1(out_dir / "hotspots.csv", ranked)
    write_csv_v1(out_dir / "top20.csv", ranked[:20])
    write_csv_v1(out_dir / "bottom20.csv", list(reversed(ranked[-20:])))
    write_csv_v1(out_dir / "experimental_panel.csv", panel)
    write_cards_v1(out_dir / "candidate_cards.md", panel)
    from .report import write_html as write_html_v1

    write_html_v1(out_dir / "report.html", ranked, panel, config)
    write_manifest(out_dir / "run_manifest.json", {
        "tool_version": __version__,
        "model_name": config["model_name"],
        "model_version": config["model_version"],
        "scope": "V1 legacy sequence-only ranking; superseded",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "input_sha256": _sha256(input_path),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "protein_count": len(ranked),
        "panel_size": len(panel),
        "limitations": config.get("notes", []),
    })
    print(f"[V1 legacy] Ranked {len(ranked)} proteins. Report: {out_dir / 'report.html'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "rank": run_rank,
        "evidence": run_evidence,
        "ledger": run_ledger,
        "env": run_env,
        "validate": run_validate,
        "rank-v1": run_rank_v1,
    }
    try:
        return handlers[args.command](args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 1


if __name__ == "__main__":
    sys.exit(main())
