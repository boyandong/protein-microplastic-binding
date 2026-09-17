"""Recover and validate the B3 published literature representation specification.

Stage 1F's third rung is the label-independent protein descriptor set published by
Ouassil et al. (Science Advances 2022), which predicts protein adsorption to
ssDNA-functionalised carbon nanotubes. This tool does three things and nothing else:

1. reads the authors' released feature table and reports the exact feature names, in
   the release's own column order;
2. recomputes every feature that is computable from a sequence alone and compares it,
   protein by protein, against the released values for the 172 released proteins whose
   sequences are shipped in the same repository;
3. reports which features cannot be reproduced here and why.

It does not build a representation for this project's proteins, it does not read an
outcome, and it does not decide what to do about anything it cannot reproduce. If the
released artifacts are not present it says so and stops.

Usage::

    python tools/stage1f_b3_spec.py --author-repo <path to the extracted repository>
    python tools/stage1f_b3_spec.py --author-repo <path> --write-spec

The author repository is third-party material with its own licence and is deliberately
not vendored into this repository. Download it from
https://github.com/NicholasOuassil/swnt-protein-corona-ML and extract it, or use the
codeload archive URL recorded in the specification output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "outputs" / "stage1f"
SPEC_PATH = ROOT / "config" / "stage1f_b3_specification.json"

#: Where the release puts things.
FEATURE_FILES = ("gt15_plasma_features_names_biopy_gravy.xlsx",
                 "gt15_csf_features_names_biopy_gravy.xlsx")
NETSURFP_FILE = "netsurfp_2_lcms_proteins_processed_updated.xlsx"
NON_FEATURE_COLUMNS = ("Corona", "Protein names", "mass")

#: The paper's own secondary-structure residue sets, as printed in its table S1.
#: These are NOT current BioPython's sets, which use E,M,A,L,K / N,P,G,S,D / V,I,Y,F,W,L,T.
#: The validation below is what established that: the released columns reproduce exactly
#: as plain residue fractions over the sets below and do not reproduce under BioPython's.
PAPER_SECONDARY_STRUCTURE_SETS = {
    "secondary_structure_fraction_helix": "VIYFWL",
    "secondary_structure_fraction_turn": "NPGS",
    "secondary_structure_fraction_sheet": "EMAL",
}

#: The two features the release divides by the maximum over *its own* 174 proteins. The
#: constants below are those maxima, recovered by validation, not assumed.
RELEASE_COHORT_DIVISORS = {
    "length": 4563.0,
    "molecular_weight": 515598.2103,
}

EXTERNAL_SOURCE = {
    "citation": ("Ouassil N, Pinals RL, Del Bonis-O'Donnell JT, Wang JW, Landry MP. "
                 "Supervised learning model predicts protein adsorption to carbon "
                 "nanotubes. Science Advances 8(1):eabm0898, 2022."),
    "doi": "10.1126/sciadv.abm0898",
    "pmid": "34995109",
    "pmcid": "PMC8741178",
    "code": "https://github.com/NicholasOuassil/swnt-protein-corona-ML",
    "code_archive": ("https://codeload.github.com/NicholasOuassil/swnt-protein-corona-ML/"
                     "zip/refs/heads/main"),
    "code_zenodo": "10.5281/zenodo.5640140",
    "data_zenodo": "10.5281/zenodo.5641450",
    "feature_table": "Table S1, 'Protein property list', 91 rows",
    "full_text_xml": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8741178/fullTextXML",
    "supplementary": ("https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8741178/"
                      "supplementaryFiles"),
    "preprint_note": ("the bioRxiv preprint (10.1101/2021.06.19.449132) claims 89 features; "
                      "the published version, Table S1 and the released data all say 91. "
                      "The published 91 is used."),
}


def read_fasta(directory: Path) -> dict[str, str]:
    """Accession -> sequence, from the repository's own fasta files."""
    sequences: dict[str, str] = {}
    for path in sorted(directory.glob("*.txt")):
        header: str | None = None
        chunks: list[str] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(">"):
                if header is not None:
                    sequences[header] = "".join(chunks)
                fields = line[1:].strip().split("|")
                header = fields[1] if len(fields) > 1 else line[1:].strip()
                chunks = []
            elif line.strip():
                chunks.append(line.strip())
        if header is not None:
            sequences[header] = "".join(chunks)
    return sequences


def load_released(author_repo: Path):
    import pandas as pd

    frames = [pd.read_excel(author_repo / "data" / name, index_col=0)
              for name in FEATURE_FILES]
    return pd.concat(frames, ignore_index=True)


def feature_columns(frame) -> list[str]:
    return [name for name in frame.columns if name not in NON_FEATURE_COLUMNS]


def compute_recomputable(sequence: str) -> dict[str, float]:
    """Every published feature that depends on nothing but the sequence and the paper's rules."""
    from collections import Counter

    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    counts = Counter(sequence)
    length = len(sequence)
    values: dict[str, float] = {
        f"frac_aa_{aa}": counts.get(aa, 0) / length for aa in "ACDEFGHIKLMNPQRSTVWY"}

    analysis = ProteinAnalysis(sequence)
    flexibility = analysis.flexibility()
    values.update({
        "aromaticity": float(analysis.aromaticity()),
        "instability_index": float(analysis.instability_index()),
        "isoelectric_point": float(analysis.isoelectric_point()),
        "gravy": float(analysis.gravy()),
        "flexibility_mean": float(np.mean(flexibility)),
        "flexibility_std": float(np.std(flexibility)),
        "flexibility_var": float(np.var(flexibility)),
        "flexibility_max": float(np.max(flexibility)),
        "flexibility_min": float(np.min(flexibility)),
        "flexibility_median": float(np.median(flexibility)),
    })
    for name, residues in PAPER_SECONDARY_STRUCTURE_SETS.items():
        values[name] = sum(counts.get(aa, 0) for aa in residues) / length
    values["secondary_structure_fraction_disordered"] = 1.0 - sum(
        values[name] for name in PAPER_SECONDARY_STRUCTURE_SETS)
    values["length_raw"] = float(length)
    values["molecular_weight_raw"] = float(analysis.molecular_weight())
    return values


def match_released_to_sequences(released, fasta: dict[str, str]) -> list[tuple[int, str]]:
    """Match rows to sequences by exact amino-acid composition.

    The release identifies its proteins by name, not accession, so composition is the
    join key. A match is accepted only at floating-point equality on all 20 fractions.
    """
    keys = list(fasta)
    matrix = np.asarray([[fasta[k].count(aa) / len(fasta[k]) for aa in "ACDEFGHIKLMNPQRSTVWY"]
                         for k in keys])
    released_matrix = released[[f"frac_aa_{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"]].to_numpy(
        dtype=float)
    matched: list[tuple[int, str]] = []
    for row_index, row in enumerate(released_matrix):
        best = int(np.argmin(np.abs(matrix - row).sum(axis=1)))
        if np.abs(matrix[best] - row).sum() < 1e-9:
            matched.append((row_index, keys[best]))
    return matched


def validate(author_repo: Path) -> dict:
    released = load_released(author_repo)
    fasta = read_fasta(author_repo / "fasta_data")
    columns = feature_columns(released)
    matched = match_released_to_sequences(released, fasta)

    comparisons: dict[str, dict] = {}
    for column in columns:
        if not matched:
            break
        ours, theirs = [], []
        for row_index, accession in matched:
            values = compute_recomputable(fasta[accession])
            if column in values:
                ours.append(values[column])
                theirs.append(float(released.iloc[row_index][column]))
        if not ours:
            comparisons[column] = {"recomputable": False}
            continue
        difference = np.abs(np.asarray(ours) - np.asarray(theirs))
        comparisons[column] = {
            "recomputable": True,
            "n_compared": len(ours),
            "max_abs_difference": float(difference.max()),
            "reproduced_exactly": bool(difference.max() < 1e-9),
        }

    # The two cohort-normalised features, checked against the recovered divisor.
    for column, divisor in RELEASE_COHORT_DIVISORS.items():
        raw_key = "length_raw" if column == "length" else "molecular_weight_raw"
        ours = np.asarray([compute_recomputable(fasta[a])[raw_key] / divisor
                           for _, a in matched])
        theirs = np.asarray([float(released.iloc[i][column]) for i, _ in matched])
        difference = np.abs(ours - theirs)
        comparisons[column] = {
            "recomputable": True,
            "n_compared": len(ours),
            "max_abs_difference": float(difference.max()),
            "reproduced_exactly": bool(difference.max() < 1e-9),
            "normalisation": f"raw / {divisor} (the maximum over the release's own cohort)",
            "normalisation_is_cohort_relative": True,
        }

    exact = sorted(k for k, v in comparisons.items() if v.get("reproduced_exactly"))
    not_recomputable = sorted(k for k, v in comparisons.items()
                              if not v.get("recomputable", False))
    netsurfp = [c for c in not_recomputable if c != "entry"]
    return {
        "n_released_rows": int(released.shape[0]),
        "n_released_feature_columns": len(columns),
        "n_fasta_sequences": len(fasta),
        "n_rows_matched_by_composition": len(matched),
        "n_features_reproduced_exactly": len(exact),
        "features_reproduced_exactly": exact,
        "n_features_not_recomputable_here": len(netsurfp),
        "features_not_recomputable_here": netsurfp,
        "comparisons": comparisons,
    }


def build_specification(author_repo: Path) -> dict:
    released = load_released(author_repo)
    columns = feature_columns(released)
    netsurfp = None
    for candidate in author_repo.rglob(NETSURFP_FILE):
        import pandas as pd
        netsurfp = pd.read_excel(candidate, index_col=0)
        break
    netsurfp_columns = [c for c in netsurfp.columns] if netsurfp is not None else []
    return {
        "stage": "STAGE-1F-B3-PUBLISHED-LITERATURE-REPRESENTATION",
        "status": "SPECIFICATION RECOVERED AND VALIDATED — REPRESENTATION NOT BUILDABLE HERE",
        "external_source": EXTERNAL_SOURCE,
        "n_features": len(columns),
        "feature_names_in_release_column_order": columns,
        "grouping": {
            "composition": {"count": 20, "names": columns[0:20],
                            "definition": "count(residue) / full sequence length"},
            "biopython_scalars": {"count": 15, "names": columns[20:35],
                                  "definition": "Bio.SeqUtils.ProtParam.ProteinAnalysis"},
            "metadata": {"count": 1, "names": columns[35:36],
                         "definition": "sequence length, divided by the release cohort maximum"},
            "netsurfp_2_0": {"count": 55, "names": columns[36:91],
                             "definition": ("NetSurfP-2.0 predictions; exposure is RSA > 0.25; "
                                            "see netsurfp_definitions")},
        },
        "paper_secondary_structure_sets": PAPER_SECONDARY_STRUCTURE_SETS,
        "paper_secondary_structure_sets_are_not_current_biopython": True,
        "release_cohort_divisors": RELEASE_COHORT_DIVISORS,
        "netsurfp_definitions": {
            "exposure_call": "a residue is exposed iff NetSurfP-2.0 RSA > 0.25",
            "nonpolar_set": "A,F,G,I,L,M,P,V,W",
            "fraction_exposed": "exposed residues / total residues",
            "fraction_buried": "1 - fraction_exposed",
            "fraction_exposed_nonpolar_total": "nonpolar exposed / total residues",
            "fraction_exposed_nonpolar_exposed": "nonpolar exposed / exposed residues",
            "fraction_exposed_polar_total": "(total - nonpolar exposed) / total residues",
            "fraction_exposed_polar_exposed": "(exposed - nonpolar exposed) / exposed residues",
            "rsa_mean_median_std": "statistics of the per-residue RSA, rounded to 3 dp",
            "asa_sum": "sum of per-residue ASA, rounded to 3 dp",
            "fraction_total_exposed_X": "exposed residues of type X / total residues",
            "fraction_exposed_exposed_X": "exposed residues of type X / exposed residues",
            "nsp_secondary_structure_coil_sheet_helix": ("fraction of residues whose NetSurfP "
                                                         "q3 state is C / E / H, rounded to 3 dp"),
            "nsp_disordered": "residues with disorder probability >= 0.5 / total residues",
            "asa_sum_normalized": "asa_sum / mass",
            "source": "author file uniprot_netsurfp_scraping.py::netsurfp_2_data_processing",
            "netsurfp_file_columns": netsurfp_columns,
        },
        "post_anova_subset": {
            "n_features": 38,
            "names_published": False,
            "why_not_used": ("the 38 were selected by ANOVA against the authors' own SWCNT "
                             "labels; a label-selected subset is not a label-independent "
                             "baseline and must not be this project's primary B3"),
            "note": ("the paper states 38; the selected names are not printed in the paper or "
                     "its supplements"),
        },
        "blockers": [
            {
                "id": "B3-BLOCK-1",
                "what": "55 of the 91 features require NetSurfP-2.0 predictions per residue",
                "why_it_blocks": (
                    "the release ships NetSurfP values only for its own 174 human plasma/CSF "
                    "proteins; this project's 271 proteins have zero identifier overlap with "
                    "them, so the values must be computed"),
                "why_it_cannot_be_done_here": (
                    "the standalone NetSurfP-2.0 download is Linux-only and is released only "
                    "through an academic licence form whose download link is emailed; "
                    "accepting that licence is not the agent's act"),
                "evidence": ("https://services.healthtech.dtu.dk/cgi-bin/sw_request?"
                             "software=netsurfp&version=2.0&packageversion=2.0&platform=Linux"),
                "forbidden_workaround": ("substituting NetSurfP-3.0 or another predictor, or "
                                         "dropping the NetSurfP block, would produce a "
                                         "different representation wearing the same name"),
            },
            {
                "id": "B3-BLOCK-2",
                "what": "2 of the 91 features are divided by the maximum over the release cohort",
                "why_it_blocks": ("length and molecular_weight are released as raw/max over the "
                                  "authors' 174 proteins; the divisor is a property of their "
                                  "cohort, not of the protein"),
                "options": [
                    "keep the release's divisor, so the feature means the same thing as in the paper",
                    "use this project's own maximum, which makes the feature depend on which "
                    "proteins are in the set",
                    "use the training-fold maximum, which is fold-dependent and keeps the "
                    "definition leak-free",
                ],
                "decision": "PI — the three options are not equivalent and none is implied by "
                            "the publication",
            },
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-repo", required=True, type=Path,
                        help="extracted swnt-protein-corona-ML repository")
    parser.add_argument("--write-spec", action="store_true",
                        help=f"write {SPEC_PATH.relative_to(ROOT)}")
    parser.add_argument("--write-validation", action="store_true",
                        help="write the validation record into outputs/stage1f/")
    args = parser.parse_args()

    if not (args.author_repo / "data").is_dir():
        print(f"not an extracted author repository: {args.author_repo}")
        return 1

    specification = build_specification(args.author_repo)
    validation = validate(args.author_repo)
    specification["validation"] = validation

    print("B3 published representation")
    print(f"  released rows            : {validation['n_released_rows']}")
    print(f"  released feature columns : {validation['n_released_feature_columns']}")
    print(f"  fasta sequences          : {validation['n_fasta_sequences']}")
    print(f"  matched by composition   : {validation['n_rows_matched_by_composition']}")
    print(f"  reproduced exactly       : {validation['n_features_reproduced_exactly']}")
    print(f"  not recomputable here    : {validation['n_features_not_recomputable_here']}")
    print()
    for name, row in sorted(validation["comparisons"].items()):
        if row.get("recomputable"):
            print("  %-46s max|diff| %.3e  %s"
                  % (name, row["max_abs_difference"],
                     "EXACT" if row["reproduced_exactly"] else "DIFFERENT"))
    print()
    print(f"  {validation['n_features_not_recomputable_here']} features not recomputable here "
          "(NetSurfP-2.0)")
    print("  BLOCKED: B3 cannot be built for these proteins; see blockers in the specification")

    if args.write_spec:
        SPEC_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPEC_PATH.write_text(json.dumps(specification, indent=1, ensure_ascii=False),
                             encoding="utf-8")
        print(f"wrote {SPEC_PATH.relative_to(ROOT)}")
    if args.write_validation:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "b3_validation.json"
        path.write_text(json.dumps(validation, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
