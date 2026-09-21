"""PM-0 — the data / identifiability audit that decides whether Gate PM can be attempted.

What this tool answers
----------------------
Not "how well can a model predict a corona endpoint". It answers one question, for every
candidate dataset the project already holds:

    does the structure of these data identify ``q(P, M)`` — the part of a protein's
    response that depends on which material it meets — separately from ``g(P)``, ``h(M)``
    and the study, environment, batch and missingness axes that travel with them?

A dataset can contain both a protein axis and a material axis and still not identify an
interaction: if each material was measured in its own laboratory, if each protein was seen
on one material only, or if the material is recoverable from the run order, then the
"interaction" a model would learn is the study, the batch or the missingness pattern.

What it reports per dataset
---------------------------
* the four axes, as they actually are: protein entities, material states, environment, and
  the single endpoint, with the endpoint's physical meaning spelled out;
* the repeat-measure structure: how many proteins were seen on more than one material, how
  many materials on more than one protein, and the full coverage distributions;
* whether the environment varies inside the tensor and whether any other axis is aliased
  with the material;
* the additive decomposition — how much of the variance a purely additive ``g(P) + h(M)``
  account already explains — against a permutation null on the material labels;
* the within-cell replicate noise, which is the only handle these files give on the floor a
  protein-specific material response has to beat;
* every material pair with the number of proteins that carry a finite contrast, because a
  family of contrasts is what a general P x M claim needs and one contrast is not;
* a verdict: KEEP_PRIMARY / KEEP_SECONDARY / TEST_BOUNDED / AUXILIARY / PARK / KILL.

What it must not be read as
---------------------------
Every number here describes the **published processed matrix**, not biology. A large
interaction variance can come from material-specific detection and normalisation exactly as
easily as from material-specific binding, and nothing inside these files separates the two.
This tool therefore makes no claim about proteins and materials; it reports what the data
can and cannot be asked.

Usage
-----
    python tools/pm0_audit.py                # full audit, writes outputs/pm0/ and docs/
    python tools/pm0_audit.py --fast         # fewer permutations, same structure
    python tools/pm0_audit.py --only ps_corona_brouwer_2024

The generated report is written to ``docs/PM0_AUDIT_REPORT.md`` (with a copy beside the JSON)
so that the findings live next to the analysis in ``docs/PM0_IDENTIFIABILITY_AUDIT.md`` rather
than in an output directory the next session has to know about.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from psbinder import pmtask  # noqa: E402

OUTPUT_DIRECTORY = ROOT / "outputs/pm0"
DOCUMENT_PATH = ROOT / "docs/PM0_AUDIT_REPORT.md"


# ------------------------------------------------------------------ light candidates
def audit_psbinder() -> dict:
    """Peptide-level PS-binding classification. No material axis at all."""
    peptides = pmtask.load_psbinder()
    counts = Counter(label for _, label in peptides)
    lengths = Counter(len(sequence) for sequence, _ in peptides)
    return {
        "name": "psbinder",
        "level": "screening",
        "endpoint": None,
        "why_not": "one material (a polystyrene plate) and a binary peptide label. There is "
                   "no material axis to cross with the peptide axis, so q(P, M) has nothing "
                   "to vary over: a P x M interaction is not defined in this dataset, "
                   "whatever its size.",
        "facts": {
            "n_peptides": dict(counts),
            "length_distribution": dict(sorted(lengths.items())),
            "materials": 1,
            "material_states": 1,
            "label_provenance": "positives from nine phage-display libraries; negatives are "
                                "peptides panned against other targets and are negatives by "
                                "construction, so they are weak negatives",
            "entity_type": "peptide",
        },
        "recommended_role": "AUXILIARY",
        "role_reason": "usable for peptide representation work and for negative controls of a "
                       "material-agnostic claim; structurally incapable of a P x M test",
    }


def audit_bad2() -> dict:
    """BAD 2.0: whole-protein adsorption on flat surfaces, 19 proteins x 112 surfaces."""
    source = ROOT / "data/raw/bad2_molecularsense/am4c06759_si_001.xlsx"
    frame = pd.read_excel(source, sheet_name="SI 2.2. BAD primary data")
    frame = frame.dropna(subset=["Protein"])
    protein = frame["Protein"].astype(str).str.strip().str.lower()
    surface = frame["Adsorbing surface "].astype(str).str.strip().str.lower()
    table = pd.crosstab(protein, surface)
    observed = (table > 0).values
    per_protein = observed.sum(axis=1)
    per_surface = observed.sum(axis=0)
    materials = sorted(set(surface))
    microplastic = [name for name in materials
                    if any(token in name for token in ("styrene", "lactic", "ethylene",
                                                       "propylene", "tetrafluor", "pet",
                                                       "poly(ethylene", "nylon"))]
    particles = [name for name in materials
                 if any(token in name for token in ("particle", "bead", "latex", "np "))]
    return {
        "name": "bad2_0",
        "level": "screening",
        "endpoint": "direct_adsorption",
        "endpoint_meaning": pmtask.ENDPOINTS["direct_adsorption"],
        "why_not": "the design is a 19 x 112 table that is 9.4% populated, so the protein "
                   "axis and the surface axis are almost disjoint. It also measures a "
                   "different physical endpoint from every corona dataset here and one "
                   "protein (human serum albumin) carries 45% of all cells.",
        "facts": {
            "n_records": int(len(frame)),
            "n_proteins": int(table.shape[0]),
            "n_surfaces": int(table.shape[1]),
            "n_cells_populated": int(observed.sum()),
            "n_cells_possible": int(observed.size),
            "cell_fraction": round(float(observed.mean()), 4),
            "proteins_on_at_least_two_surfaces": int((per_protein >= 2).sum()),
            "surfaces_with_at_least_two_proteins": int((per_surface >= 2).sum()),
            "largest_protein_share_of_cells": round(
                float(per_protein.max() / observed.sum()), 4),
            "largest_protein": str(table.index[int(per_protein.argmax())]),
            "n_microplastic_like_surfaces": len(microplastic),
            "n_particulate_surfaces": len(particles),
            "polystyrene_records": int(
                surface.str.contains("styrene").sum()),
            "missing_sequences": True,
            "study_groups": int(frame["Reference"].nunique()),
        },
        "recommended_role": "AUXILIARY",
        "role_reason": "the only large whole-protein *adsorption* table in the project, and a "
                       "different endpoint from corona. Its correct use is as a source-domain "
                       "check for an adsorption-side hypothesis, never pooled with corona "
                       "tensors and never as the main P x M branch: 12 proteins appear on two "
                       "or more surfaces and one of them is 89 of the 199 cells",
    }


def audit_pepbd() -> dict:
    """PepBD: an in-silico peptide panel per polymer. Four panels, not one crossed design."""
    root = ROOT / "data/raw/pepbd"
    sheets = {}
    for polymer in ("PE", "PP", "PS", "PET"):
        path = root / f"Data__{polymer}.xlsx"
        if not path.is_file():
            continue
        frame = pd.read_excel(path, sheet_name=0)
        frame.columns = [str(name) for name in frame.columns]
        sequence_column = "Sequence" if "Sequence" in frame.columns else frame.columns[0]
        score_column = "Score" if "Score" in frame.columns else frame.columns[1]
        token_mask = frame.apply(
            lambda column: column.astype(str).isin(["Sequence", "Short"])).any(axis=1)
        kept = frame.loc[~token_mask]
        score = pd.to_numeric(kept[score_column], errors="coerce")
        sheets[polymer] = {
            "n_rows": int(len(frame)),
            "n_rows_after_token_filter": int(len(kept)),
            "n_distinct_sequences": int(kept[sequence_column].astype(str).nunique()),
            "score_mean": round(float(score.mean()), 3),
            "score_sd": round(float(score.std()), 3),
        }
    edl = {}
    panels: dict[str, set[str]] = {}
    for path in sorted(root.glob("Results__EDL__*.csv")):
        frame = pd.read_csv(path)
        sequences = set(frame["Sequence"].astype(str))
        panels[path.stem.replace("Results__EDL__", "")] = sequences
        edl[path.stem.replace("Results__EDL__", "")] = {
            "n_rows": int(len(frame)),
            "n_distinct_sequences": len(sequences),
            "provenance_counts": {str(k): int(v) for k, v
                                  in frame["Type"].value_counts().items()},
            "columns": list(frame.columns),
        }
    shared = (len(set.intersection(*panels.values())) if len(panels) > 1 else None)
    union = (len(set.union(*panels.values())) if panels else None)
    return {
        "name": "pepbd",
        "level": "screening",
        "endpoint": "computational_binding_score",
        "endpoint_meaning": pmtask.ENDPOINTS["computational_binding_score"],
        "why_not": "there is no experiment anywhere in these files and there is no crossed "
                   "design either. Four panels of 1,100 12-mers share no sequence at all: "
                   "the peptide sets are per-polymer design outputs, not one library "
                   "evaluated against four polymers. So the deposit offers neither an "
                   "experimental label nor the factorial structure a P x M test needs, and "
                   "the per-polymer score panels cannot be read as one another's replicates.",
        "facts": {
            "entity_type": "12-mer peptide",
            "polymers": sorted(sheets),
            "n_polymers": len(sheets),
            "per_polymer": sheets,
            "edl_panels": edl,
            "n_panels": len(edl),
            "n_sequences_common_to_all_panels": shared,
            "n_sequences_in_the_union": union,
            "design_evidence": {
                "test": "the four MD score panels were each sampled at 60,000 sequences and "
                        "intersected",
                "result": "zero shared sequences in every one of the six pairs",
                "interpretation": "the panels are per-polymer design outputs generated "
                                  "independently, so the deposit cannot be rearranged into "
                                  "one peptide x polymer table; the per-polymer score "
                                  "distributions also differ substantially, which is "
                                  "consistent with separate optimisation runs",
                "cannot_conclude": "why the panels share nothing is not stated in the deposit",
            },
            "experimental_measurement_present": False,
            "score_definition": "Score = dG_MM/GBSA = dE_int + dE_ele + dE_vdW + dG_GB, with "
                                "the non-polar dG_SA term deliberately excluded",
        },
        "recommended_role": "AUXILIARY",
        "role_reason": "a computational branch of its own, not a material axis. Its scores "
                       "may never be pooled with corona endpoints, and a result on it may "
                       "never be reported as evidence about a real material",
    }


def audit_lesa() -> dict:
    """LESA/Meurs: the material axis that the project wanted and does not have."""
    archive = ROOT / "data/raw/lesa_meurs_2025/E8_quantification.zip"
    import zipfile

    contents = []
    if archive.is_file():
        with zipfile.ZipFile(archive) as handle:
            contents = [name for name in handle.namelist() if not name.endswith("/")]
    nothing_but_raw = all(name.lower().endswith(".raw") for name in contents)
    return {
        "name": "lesa_meurs_2025",
        "level": "screening",
        "endpoint": None,
        "why_not": "the per-polymer x per-protein quantitative table is not deposited. The "
                   "retrieved archive holds 24 Thermo .raw files from a concentration series "
                   "of E8 medium, and the array screen lives in archives that were not "
                   "retrieved. There is no protein axis, no material axis and no label in "
                   "what is on disk, so there is nothing to audit.",
        "facts": {
            "archive_present": archive.is_file(),
            "n_entries": len(contents),
            "all_entries_are_thermo_raw": nothing_but_raw,
            "n_polymers_in_the_published_screen": 208,
            "n_proteins_modelled_by_the_authors": 3,
            "quantitative_table_deposited": False,
            "pipeline_required": "MATLAB R2017a + Bioinformatics Toolbox + Java 8, or author "
                                 "contact",
        },
        "recommended_role": "PARK",
        "role_reason": "the only deposit that would give a wide material axis with real "
                       "proteins and a real experiment, and it cannot be used without a "
                       "reconstruction that would produce our numbers rather than the "
                       "authors'. Route B (ask the authors) is still the cheap option and is "
                       "unchanged by anything in this audit",
    }


def audit_pride_extras() -> list[dict]:
    """The PRIDE deposits that are present but cannot carry a material contrast."""
    out = []

    # PXD032162: PS + PVC, human plasma, TMT time course. Protein-level rollup absent.
    spectra = ROOT / "data/raw/pride/PXD032162/Proteinkorona_Nanoplastik_static_QuanSpectra.txt"
    mzid_sequences = ROOT / "data/raw/pride/PXD032162/PXD032162_mzid_DBSequences.tsv"
    n_sequences = 0
    if mzid_sequences.is_file():
        n_sequences = sum(1 for line in mzid_sequences.read_text(encoding="utf-8",
                                                                errors="replace").splitlines()
                          if line.strip()) - 1
    out.append({
        "name": "pride_pxd032162_ps_pvc_plasma",
        "level": "screening",
        "endpoint": "corona_enrichment",
        "why_not": "the material axis is real (PS and PVC, human plasma, four timepoints) and "
                   "the protein axis is real (300 sequences with accessions), but the "
                   "downloadable quantitation stops at the spectrum level. There is no "
                   "protein-level abundance table, and the protein rollup lives in a 12 GB "
                   "Proteome Discoverer .msf that would need the commercial tool to export. "
                   "Nothing here can be turned into a Y without first writing a PSM-to-protein "
                   "rollup, which is a new measurement decision, not a preprocessing step.",
        "facts": {
            "n_proteins_with_sequences": n_sequences,
            "materials": ["PS", "PVC"],
            "n_materials": 2,
            "fluid": "human plasma",
            "timepoints_stated": [5, 60, 360, 1440],
            "timepoint_mapping_stated": False,
            "quantitation": "TMT 10-plex, spectrum level only in the deposit",
            "protein_level_table_present": False,
            "quant_spectra_rows": (
                sum(1 for _ in spectra.open("r", encoding="utf-8", errors="replace"))
                if spectra.is_file() else None),
            "sdrf_annotation_conflict": "the community SDRF labels the experiment label-free "
                                        "while the design workbook and the API both say TMT; "
                                        "the SDRF also lists 16 of the 20 implied raw rows",
        },
        "recommended_role": "PARK",
        "role_reason": "the best remaining candidate for a *human-plasma* multi-material panel "
                       "if the effort of a protein rollup is ever authorised. Until then it "
                       "is sequences without labels",
    })

    # PXD018160: one material only.
    groups = ROOT / "data/raw/pride/PXD018160/extracted/2peptidesperprotein/proteinGroups.txt"
    n_groups = None
    if groups.is_file():
        frame = pd.read_csv(groups, sep="\t", low_memory=False)
        for column in ("Reverse", "Potential contaminant"):
            if column in frame.columns:
                frame = frame[frame[column] != "+"]
        n_groups = int(len(frame))
    out.append({
        "name": "pride_pxd018160_ps80_plasma",
        "level": "screening",
        "endpoint": "corona_enrichment",
        "why_not": "one material (80 nm polystyrene) and one fluid, with a well-populated "
                   "protein-level LFQ table. There is no second material state, so the "
                   "material axis is a constant: a tensor built from it has exactly one "
                   "column and no interaction to estimate.",
        "facts": {
            "n_clean_protein_groups": n_groups,
            "materials": ["PS80"],
            "n_materials": 1,
            "fluid": "human plasma",
            "conditions": "maternal / fetal / plasma, plus albumin-only and IgG-only coronas",
            "single_protein_conditions_are_a_different_endpoint": True,
            "sample_columns": 15,
            "raw_files": 12,
        },
        "recommended_role": "AUXILIARY",
        "role_reason": "a clean single-material human anchor. It can contribute proteins and "
                       "a plasma baseline but it cannot contribute material variance, so it "
                       "must not be pooled into a P x M tensor as if it were another column",
    })

    # PXD060795 is loaded as a tensor elsewhere; record the screening row for completeness.
    out.append({
        "name": "pride_pxd060795_pla_uv",
        "level": "tensor",
        "tensor_loader": "psbinder.pmtask.load_pla_uv_replication_tensor",
        "recommended_role": "KEEP_SECONDARY",
        "role_reason": "see the tensor row: two material states, and the only independent "
                       "replication in the project of a material contrast that another "
                       "deposit also measured",
    })
    return out


def audit_corpus() -> dict:
    """The registered observation corpus and what it can be asked."""
    source = ROOT / "data/published_observations.jsonl"
    rows = []
    if source.is_file():
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            # The file is JSONL with a commented header block; a '#' line is documentation.
            if not line or line.startswith("#"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    endpoints = Counter(str(row.get("endpoint")) for row in rows)
    tiers = Counter(str(row.get("evidence_level") or row.get("tier")) for row in rows)
    targets = Counter(
        str(target.get("kind"))
        for row in rows for target in row.get("targets", [])
    )
    return {
        "name": "published_observations_registry",
        "level": "screening",
        "why_not": "this is the project's registry of published observations, not a dataset: "
                   "it records what has been read and under which endpoint vocabulary. It "
                   "carries no per-protein per-material measurements of its own.",
        "facts": {
            "n_rows": len(rows),
            "endpoints": dict(endpoints),
            "evidence_levels": dict(tiers),
            "target_kinds": dict(targets),
            "review_status": dict(Counter(str(row.get("review_status")) for row in rows)),
        },
        "recommended_role": "AUXILIARY",
        "role_reason": "the vocabulary the audit is written against; it must not be mistaken "
                       "for data",
    }


# ------------------------------------------------------------------ cross-dataset checks
def pla_replication_check() -> dict:
    """Do the two independent PLA deposits agree on the protein-specific ageing response?

    This is the only *independent* material-contrast replication available anywhere in the
    project: pristine versus aged PLA, human plasma, two laboratories, two instruments. It is
    a check on whether a protein-specific material response is a property of the protein or
    of the study, which is the question PM-1's interaction term stands on.

    Agreement here is *not* Gate PM. Both deposits share the same control fluid and the same
    material family, so agreement bounds a nuisance explanation of one dataset; it does not
    establish that a model can predict an unseen protein's response to an unseen material.
    """
    from psbinder import pmtask as module

    local = module.load_pla_corona_pair_tensor()
    remote = module.load_pla_uv_replication_tensor()

    def response(tensor: pmtask.PMTensor) -> dict[str, float]:
        values: dict[str, list[float]] = {}
        for observation in tensor.observations:
            if observation.material.startswith("PLA_pristine"):
                values.setdefault(observation.protein, [0.0, 0.0])[0] = observation.value
            else:
                values.setdefault(observation.protein, [0.0, 0.0])[1] = observation.value
        return {protein: pair[1] - pair[0] for protein, pair in values.items()}

    local_response = response(local)
    remote_response = response(remote)
    shared = sorted(set(local_response) & set(remote_response))
    if len(shared) < 3:
        return {
            "n_shared_proteins": len(shared),
            "verdict": "NOT_EVALUABLE",
            "note": "too few accessions shared between the two deposits to correlate them",
        }
    left = pd.Series([local_response[protein] for protein in shared])
    right = pd.Series([remote_response[protein] for protein in shared])
    pearson = float(left.corr(right))
    spearman = float(left.corr(right, method="spearman"))
    # A sign test: for how many shared proteins do the two deposits agree on the direction?
    agree = int(((left > 0) == (right > 0)).sum())
    return {
        "n_shared_proteins": len(shared),
        "pearson_r": round(pearson, 4),
        "spearman_rho": round(spearman, 4),
        "direction_agreement": agree,
        "direction_agreement_fraction": round(agree / len(shared), 4),
        "local_sd": round(float(left.std()), 4),
        "remote_sd": round(float(right.std()), 4),
        "verdict": "DESCRIPTIVE ONLY",
        "note": "both deposits compare pristine with aged PLA in human plasma, so agreement "
                "measures the reproducibility of a material response across studies. It says "
                "nothing about an unseen protein's response to an unseen material, and the "
                "two deposits share neither an instrument nor a sample-preparation protocol",
    }


# ------------------------------------------------------------------------------- report
def build_report(fast: bool = False, only: list[str] | None = None,
                 resolve_sequences: bool = True) -> dict:
    permutations = 50 if fast else pmtask.N_PERMUTATIONS
    tensors = []
    if only is None or "ps_corona_brouwer_2024" in only:
        tensors.append(("ps_corona_brouwer_2024", pmtask.load_ps_corona_tensor))
    if only is None or "pride_pxd061584_material_panel" in only:
        tensors.append(("pride_pxd061584_material_panel",
                        pmtask.load_material_panel_tensor))
    if only is None or "pla_corona_2025_pair" in only:
        tensors.append(("pla_corona_2025_pair", pmtask.load_pla_corona_pair_tensor))
    if only is None or "pride_pxd060795_pla_uv" in only:
        tensors.append(("pride_pxd060795_pla_uv",
                        pmtask.load_pla_uv_replication_tensor))

    audited = []
    for name, loader in tensors:
        tensor = loader()
        payload = pmtask.audit_tensor(tensor, level="full", n_permutations=permutations)
        audited.append(payload)
        print(f"  audited {name}: {len(tensor.observations)} observations, "
              f"{len(tensor.proteins)} proteins x {len(tensor.materials)} materials",
              flush=True)

    # Structural checks that are not statistics about a matrix.
    panel_all = pmtask.load_material_panel_tensor(identity="all")
    panel_single = pmtask.load_material_panel_tensor(identity="single_accession")
    identity_comparison = {
        "single_accession": pmtask.audit_tensor(panel_single, level="light",
                                                n_permutations=permutations),
        "all_groups": pmtask.audit_tensor(panel_all, level="light",
                                          n_permutations=permutations),
        "note": "the two rows differ only in the identity rule. The primary tensor uses the "
                "single-accession rule because the deposit ships no search FASTA: two "
                "accessions in one group cannot be shown to be one sequence, so the group "
                "cannot be shown to be one protein entity. The cost of that rule is reported "
                "here rather than argued away.",
    }
    for key in ("single_accession", "all_groups"):
        entry = identity_comparison[key]
        entry.pop("structure", None)
    panel_batch_confound = pmtask.material_confound({
        material: sorted({str(observation.replicate)
                          for observation in panel_all.observations
                          if observation.material == material})
        for material in panel_all.materials})
    ps_tensor = pmtask.load_ps_corona_tensor()
    ps_state_confound = pmtask.material_confound({
        material: [material] for material in ps_tensor.materials})
    ps_state_confound["note"] = (
        "each surface state has three replicate columns and the state names are not a "
        "measurement sequence, so there is no ordering axis to confound the state with; the "
        "check is reported for symmetry with the material panel, not because a confound was "
        "suspected")

    sequence_availability = None
    if resolve_sequences:
        panel = pmtask.load_material_panel_tensor()
        resolution = pmtask.resolve_sequences(panel.proteins)
        sequence_availability = {
            "n_proteins_in_the_primary_tensor": len(panel.proteins),
            "n_requested": resolution["n_requested"],
            "n_resolved": resolution["n_resolved"],
            "n_missing": resolution["n_missing"],
            "missing_accessions": resolution["missing_first_20"],
            "cache_directory": resolution["cache_directory"],
            "note": "the material panel ships accessions and no search FASTA, so the protein "
                    "representation cannot be built until the sequences are in hand. The "
                    "unresolved accessions are the ones UniProt's reviewed-and-unreviewed "
                    "stream does not return for this accession, which is the demerged-entry "
                    "pattern the Stage 1 provenance record already documents for the PS "
                    "corona deposit. They are reported, never guessed and never substituted "
                    "by a homologue.",
        }
        panel_ps = pmtask.load_ps_corona_tensor()
        # The PS corona deposit resolved its own sequences in Stage 0; reuse the record
        # rather than refetching, and say so.
        stage0 = ROOT / "outputs/stage0/resolved_sequences.json"
        if stage0.is_file():
            import json as json_module
            record = json_module.loads(stage0.read_text(encoding="utf-8"))
            sequence_availability["ps_corona_stage0_record"] = {
                "n_protein_ids": record.get("n_protein_ids"),
                "n_resolved": record.get("n_resolved"),
                "n_unresolved": record.get("n_unresolved"),
                "source": str(stage0.relative_to(ROOT)),
                "note": "reused, not recomputed: Stage 0 resolved all 280 PS corona groups",
            }
        sequence_availability["n_proteins_in_ps_corona_tensor"] = len(panel_ps.proteins)

    verdicts = {
        "ps_corona_brouwer_2024": {
            "recommended_role": "KEEP_SECONDARY",
            "role_reason": "four material states inside one nominal environment with the "
                           "frozen label definition and the frozen identity policy already "
                           "applied. It is the project's most validated tensor and it can "
                           "carry a bounded P x M test, but three of its four states are one "
                           "polymer family at one size and the design is not factorial, so a "
                           "result here is about PS surface states and cannot be generalised "
                           "to microplastics",
        },
        "pride_pxd061584_material_panel": {
            "recommended_role": "KEEP_PRIMARY",
            "role_reason": "the only deposit in the project that crosses seven material states "
                           "with hundreds of proteins inside one nominal environment and with "
                           "replicate samples per cell. It is the only candidate whose "
                           "material axis is wide enough to support leaving a material out. "
                           "Its material-versus-batch confound is a limitation on what a PASS "
                           "may claim, not a reason to prefer a dataset that cannot support "
                           "the question at all",
        },
        "pla_corona_2025_pair": {
            "recommended_role": "TEST_BOUNDED",
            "role_reason": "two material states and one shared control: enough for a pairwise "
                           "material-perturbation response, not enough for material "
                           "generalisation, and the two states were acquired in separate runs",
        },
        "pride_pxd060795_pla_uv": {
            "recommended_role": "KEEP_SECONDARY",
            "role_reason": "the independent replication of the PLA ageing axis. Its value is "
                           "cross-study, not within-study: it is the only place a "
                           "protein-specific material response can be checked against a "
                           "second laboratory",
        },
    }
    for payload in audited:
        payload["verdict"] = verdicts.get(payload["name"], {})

    screening = [audit_psbinder(), audit_bad2(), audit_pepbd(), audit_lesa(), audit_corpus()]
    screening.extend(audit_pride_extras())

    report = {
        "stage": "MORINGA-PM-0",
        "question": "Is material dependence of a protein-level response identifiable in the "
                    "data the project already holds, separately from study, environment, "
                    "batch and missingness?",
        "conditional_assumption": "P is frozen: facebook/esm2_t12_35M_UR50D, mean pooling, 480 "
                                  "dimensions, treated as a fixed measuring instrument. This "
                                  "audit does not evaluate the protein encoder and no result "
                                  "here may be used to change it.",
        "not_a_performance_report": "No model was fitted and no prediction was scored. Every "
                                    "number below describes the structure of a published "
                                    "processed matrix, not biology and not performance.",
        "permutations": permutations,
        "permutation_seed": pmtask.PERMUTATION_SEED,
        "tensors": audited,
        "screening": screening,
        "structural_checks": {
            "material_panel_identity_rule": identity_comparison,
            "material_panel_material_versus_batch": panel_batch_confound,
            "ps_corona_state_versus_column_order": ps_state_confound,
            "sequence_availability": sequence_availability,
        },
        "cross_dataset": {"pla_replication": pla_replication_check()},
    }
    report["decision"] = decide(report)
    return report


def decide(report: dict) -> dict:
    """PM0-A / PM0-B / PM0-C, applied to what the audit found."""
    tensors = {payload["name"]: payload for payload in report["tensors"]}
    panel = tensors.get("pride_pxd061584_material_panel", {})
    panel_supports_general = bool(
        panel.get("requirements", {}).get("supports_general_pm"))
    ps = tensors.get("ps_corona_brouwer_2024", {})
    ps_pairwise = bool(
        ps.get("requirements", {}).get("supports_pairwise_contrast_only"))

    if panel_supports_general:
        verdict = "PM0-A"
        summary = (
            "SUFFICIENT FOR A BOUNDED P x M TEST. One deposit crosses seven material states "
            "with replicate samples and hundreds of proteins in one nominal environment, "
            "which is enough to compare an additive account against an interaction account "
            "on protein-held-out folds. It is sufficient *with a stated limitation*: material "
            "is perfectly recoverable from run order in that deposit, so a positive result "
            "licenses a claim about a protein-specific material-panel response, not about a "
            "material effect purified of batch."
        )
    elif ps_pairwise:
        verdict = "PM0-B"
        summary = (
            "ONLY PAIRWISE CONTRASTS IDENTIFIABLE. No dataset supports material "
            "generalisation; the widest material axis belongs to a deposit whose material and "
            "batch are the same axis."
        )
    else:
        verdict = "PM0-C"
        summary = "NOT IDENTIFIABLE: no candidate separates P x M from study or environment."

    return {
        "verdict": verdict,
        "summary": summary,
        "evidence_for": {
            "pride_pxd061584_material_panel": {
                "n_materials": panel.get("coverage", {}).get("n_materials"),
                "n_proteins": panel.get("coverage", {}).get("n_proteins"),
                "n_proteins_in_at_least_two_materials": panel.get("coverage", {}).get(
                    "n_proteins_in_at_least_two_materials"),
                "supports_general_pm": panel_supports_general,
            },
            "ps_corona_brouwer_2024": {
                "n_materials": ps.get("coverage", {}).get("n_materials"),
                "n_proteins": ps.get("coverage", {}).get("n_proteins"),
                "supports_pairwise_contrast_only": ps_pairwise,
            },
        },
        "does_not_permit": [
            "any statement that a material effect has been measured free of study, batch or "
            "environment",
            "any pooling of direct adsorption, corona enrichment and computational scores "
            "into one endpoint",
            "any claim about an unseen material from a dataset with fewer than four material "
            "states",
            "any use of the protein encoder as a variable: P is frozen for this session",
        ],
    }


def render_markdown(report: dict) -> str:
    tensors = {payload["name"]: payload for payload in report["tensors"]}
    lines = [
        "# PM-0 — data and identifiability audit",
        "",
        "Generated by `tools/pm0_audit.py`. Machine-readable payload: "
        "`outputs/pm0/pm0_report.json`.",
        "",
        "**No model was fitted and no prediction was scored in this audit.** Every number "
        "below describes the structure of a published processed matrix. The audit decides "
        "what the data can be asked; it does not answer it.",
        "",
        "## Verdict",
        "",
        f"**{report['decision']['verdict']}** — {report['decision']['summary']}",
        "",
        "## The tensor table",
        "",
        "| dataset | entity | proteins | material states | endpoint | evidence | P seen on "
        ">=2 M | M seen on >=2 P | general P x M? | role |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    roles = {
        "ps_corona_brouwer_2024": "KEEP_SECONDARY",
        "pride_pxd061584_material_panel": "KEEP_PRIMARY",
        "pla_corona_2025_pair": "TEST_BOUNDED",
        "pride_pxd060795_pla_uv": "KEEP_SECONDARY",
    }
    for name, payload in tensors.items():
        coverage = payload["coverage"]
        requirements = payload["requirements"]
        lines.append(
            f"| `{name}` | protein | {coverage['n_proteins']} | {coverage['n_materials']} | "
            f"{payload['endpoint']} | {payload['evidence_level']} | "
            f"{coverage['n_proteins_in_at_least_two_materials']} | "
            f"{min(coverage['per_material_proteins_observed'].values())} | "
            f"{'yes' if requirements['supports_general_pm'] else ('pairwise only' if requirements['supports_pairwise_contrast_only'] else 'no')} | "
            f"{roles.get(name, '')} |")

    lines += ["", "## Screening rows — why these are not in the tensor table", "",
              "| dataset | endpoint | what it is | why it cannot carry P x M | role |",
              "|---|---|---|---|---|"]
    for payload in report["screening"]:
        facts = payload.get("facts", {})
        name = payload["name"]
        if name == "psbinder":
            what = (f"{facts.get('n_peptides', {}).get('positive')} positive and "
                    f"{facts.get('n_peptides', {}).get('negative')} negative peptides, "
                    "one material")
        elif name == "bad2_0":
            what = (f"{facts.get('n_proteins')} proteins x {facts.get('n_surfaces')} surfaces, "
                    f"{facts.get('cell_fraction')} of cells populated")
        elif name == "pepbd":
            what = (f"{facts.get('n_polymers')} polymers x "
                    f"{facts.get('n_sequences_common_to_all_panels')} shared 12-mers "
                    f"(union {facts.get('n_sequences_in_the_union')})")
        elif name == "lesa_meurs_2025":
            what = (f"{facts.get('n_entries')} Thermo .raw files; the quantitative table is "
                    "not deposited")
        elif name.startswith("pride_pxd032162"):
            what = (f"{facts.get('n_proteins_with_sequences')} proteins with sequences, "
                    f"{facts.get('n_materials')} materials, spectrum-level quantitation only")
        elif name.startswith("pride_pxd018160"):
            what = (f"{facts.get('n_clean_protein_groups')} protein groups, "
                    f"{facts.get('n_materials')} material")
        elif name == "published_observations_registry":
            what = f"{facts.get('n_rows')} registered observations, no measurements of its own"
        elif payload.get("level") == "tensor":
            what = "see the tensor section above"
        else:
            what = "—"
        why = payload.get("why_not") or payload.get("role_reason", "")
        lines.append(f"| `{name}` | {payload.get('endpoint') or '—'} | {what} | {why} | "
                     f"{payload['recommended_role']} |")

    lines += ["", "## Per-tensor detail", ""]
    for name, payload in tensors.items():
        coverage = payload["coverage"]
        structure = payload.get("structure", {})
        lines += [
            f"### `{name}`",
            "",
            f"* endpoint **{payload['endpoint']}** ({payload['endpoint_meaning']}); evidence "
            f"level `{payload['evidence_level']}`; unit `{payload['unit']}`",
            f"* {payload['citation']}",
            f"* {coverage['n_proteins']} protein entities x {coverage['n_materials']} material "
            f"states; {coverage['n_cells_observed']} of {coverage['n_cells_possible']} cells "
            f"observed ({coverage['cell_fraction_observed']}); "
            f"{coverage['n_proteins_in_all_materials']} proteins measured on every material",
            f"* proteins per material: "
            + ", ".join(f"`{material}` {count}"
                        for material, count in coverage["per_material_proteins_observed"].items()),
            "",
            "**Additive versus interaction, descriptively.**",
            "",
        ]
        if structure:
            replicate = structure.get("replicate_noise", {})
            lines += [
                f"* additive share of total variance: "
                f"`{structure['additive_share_of_total_variance']}`",
                f"* within-protein variance `{structure['within_protein_variance']}`, of which "
                f"the shared material main effect is "
                f"`{structure['material_main_effect_variance']}` "
                f"(`{structure['material_main_effect_share_of_within_protein_variance']}` of "
                f"it) and the residue left to a protein-specific response is "
                f"`{structure['residual_after_additive']}`",
                "* no permutation p-value is quoted: both within-protein permutation nulls "
                "built for this decomposition were withdrawn because they cannot tell a "
                "shared material effect from a protein-specific one. "
                "`tools/pm1_head_selftest.py` re-measures that aliasing",
            ]
            if replicate and replicate.get("n_cells_with_replicates"):
                lines += [
                    f"* replicate noise: {replicate['n_cells_with_replicates']} cells with "
                    f"replicates, median within-cell SD "
                    f"`{replicate['median_cell_sd_log2']}` log2; signal-to-noise SD ratio "
                    f"`{replicate['signal_to_noise_sd_ratio']}` — an **upper** bound on the "
                    "share of that residue that is signal, because the within-cell spread is "
                    "a lower bound on the noise",
                ]
            else:
                lines.append("* this tensor carries no replicate structure of its own (it is a "
                             "published contrast), so the residue above cannot be compared "
                             "with a measurement noise floor. That is a limitation of the "
                             "tensor, not a statement that the structure is real")
            lines += ["", "**Every material pair, and how many proteins carry it.**", "",
                      "| material A | material B | proteins with a finite contrast | mean log2 "
                      "| sd |", "|---|---|---|---|---|"]
            for pair in payload.get("pair_contrasts", [])[:12]:
                lines.append(f"| `{pair['material_a']}` | `{pair['material_b']}` | "
                             f"{pair['n_proteins']} | {pair['mean_log2']} | {pair['sd_log2']} |")
            if len(payload.get("pair_contrasts", [])) > 12:
                lines.append(f"| … | {len(payload['pair_contrasts']) - 12} further pairs | | | |")
        else:
            lines.append("* not computed for this tensor (kind = `contrast` or screening row)")
        lines += ["", "**Confounds declared by the loader.**", ""]
        for confound in payload["confounds"]:
            lines.append(f"* {confound}")
        lines += ["", "**Processing the source applied before we saw the numbers.**", ""]
        for note in payload["processing_notes"]:
            lines.append(f"* {note}")
        lines += ["", "**Requirements.**", "",
                  "| requirement | pass | detail |", "|---|---|---|"]
        for check in payload["requirements"]["checks"]:
            lines.append(f"| {check['requirement']} | {'yes' if check['pass'] else 'no'} | "
                         f"{check['detail']} |")
        lines += ["", f"**Role: {roles.get(name, '')}**", ""]

    replication = report["cross_dataset"]["pla_replication"]
    structural = report.get("structural_checks", {})
    identity = structural.get("material_panel_identity_rule", {})
    batch = structural.get("material_panel_material_versus_batch", {})
    lines += [
        "## Structural checks",
        "",
        "### Material and batch are the same axis in the material panel",
        "",
        f"* material is recoverable from the run number: `{batch.get('perfectly_recoverable')}`",
        f"* chance accuracy of guessing the material from its run block: "
        f"`{batch.get('chance_accuracy')}`",
        f"* {batch.get('note', '')}",
        "",
        "### The identity rule costs the material panel some rows",
        "",
        "| identity rule | protein entities | observed cells | proteins in >= 2 materials |",
        "|---|---|---|---|",
    ]
    for key, label in (("single_accession", "single accession only (used)"),
                       ("all_groups", "every clean group")):
        entry = identity.get(key)
        if not entry:
            continue
        coverage = entry["coverage"]
        lines.append(f"| {label} | {coverage['n_proteins']} | {coverage['n_cells_observed']} | "
                     f"{coverage['n_proteins_in_at_least_two_materials']} |")
    lines += ["", identity.get("note", ""), ""]
    availability = structural.get("sequence_availability")
    if availability:
        lines += [
            "### Sequences are available for the material panel",
            "",
            f"* {availability['n_resolved']} of {availability['n_requested']} protein entities "
            f"resolved to a sequence from UniProt "
            f"({availability['n_missing']} unresolved: "
            f"`{availability['missing_accessions']}`)",
            f"* {availability.get('note', '')}",
            "",
        ]
    lines += [
        "## Cross-dataset check: is the PLA ageing response reproducible?",
              "",
              "The only independent replication of a material contrast in the project is "
              "pristine versus aged PLA in human plasma, measured by two laboratories in two "
              "deposits.",
              "",
              f"* {replication.get('n_shared_proteins')} accessions shared",
              f"* Pearson r `{replication.get('pearson_r')}`, Spearman rho "
              f"`{replication.get('spearman_rho')}`, direction agreement "
              f"`{replication.get('direction_agreement_fraction')}`",
              f"* {replication.get('note', '')}",
              "",
              "## What the audit does not settle",
              "",
              "* Whether a protein-specific material response is *binding* rather than "
              "material-specific detection. Nothing inside these files separates the two.",
              "* Whether the material-panel deposit's material effect survives the batch "
              "confound. No reanalysis can: the deposit has no design that separates them.",
              "* Whether the interaction structure the audit measures transfers to a protein "
              "the model has not seen. That is the PM-1 question, and the audit deliberately "
              "does not answer it.",
              "* Anything about the frozen protein encoder. That question belongs to the "
              "parallel Gate P session and is explicitly out of scope here.",
              ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true",
                        help="fewer permutations; the structure is unchanged")
    parser.add_argument("--only", action="append", default=None,
                        help="restrict to one tensor name; repeatable")
    parser.add_argument("--no-sequence-check", dest="sequence_check", action="store_false",
                        help="skip the UniProt sequence-availability prerequisite check")
    parser.add_argument("--out", default=str(OUTPUT_DIRECTORY))
    parser.add_argument("--document", default=str(DOCUMENT_PATH),
                        help="where to write the generated markdown report")
    arguments = parser.parse_args(argv)

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)

    print("PM-0 audit", flush=True)
    report = build_report(fast=arguments.fast, only=arguments.only,
                          resolve_sequences=arguments.sequence_check)
    json_path = out / "pm0_report.json"
    json_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    rendered = render_markdown(report)
    markdown_path = out / "pm0_report.md"
    markdown_path.write_text(rendered, encoding="utf-8")
    # The findings belong beside the analysis, not only in an output directory.
    document_path = Path(arguments.document)
    document_path.parent.mkdir(parents=True, exist_ok=True)
    document_path.write_text(rendered, encoding="utf-8")
    print(f"\nverdict: {report['decision']['verdict']}")
    # The workspace path is not ASCII, and the console code page may not encode it, so the
    # paths are printed with backslashreplace rather than allowed to raise after the files
    # have already been written.
    print(f"wrote {str(json_path)!a}")
    print(f"wrote {str(markdown_path)!a}")
    print(f"wrote {str(document_path)!a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
