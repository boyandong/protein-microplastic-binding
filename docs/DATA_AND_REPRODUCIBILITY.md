# Data and reproducibility

This repository retains research code, small trained task heads, configurations,
score arrays, validation histories and candidate exports, including unfavourable
results. Archived hypotheses and software checks are not experimental conclusions.

## External resources

- PepBD: use source URLs and checksums in `data/raw/PROVENANCE_*.md` and preparation
  manifests. Existing provenance records identify PepBD as CC BY-NC 4.0. The project
  does not relicense it or redistribute the complete raw dataset.
- ESM-2: `facebook/esm2_t12_35M_UR50D`, revision
  `6fbf070e65b0b7291e7bbcd451118c216cff79d8`. Download from upstream with its terms.
  ESM weights are excluded; task heads/scaler are in `outputs/esm_material_frozen/main_v1/`.
- Downloaded publications, supplementary archives and source mirrors under
  `data/customer_sources/` are excluded. Identifiers and acquisition records remain
  in the research documentation; original local files are preserved.
- AstralDIA inputs/exports are project-specific candidate results, not a validated
  adsorption benchmark. Saved PS scores are not measured adsorption labels.

## Reproduction boundaries

The customer CLI and software tests do not require raw PepBD data. Saved-score
audits use retained test predictions, ranking JSON files and validation histories.
Frozen manifests record the architecture, weights, scaler and encoder revision.

Embedding arrays (`*.npy`, `features*.npz`) and machine-local runtime dependencies
are excluded. Some manifests reference these omitted files by original path and
SHA256. Reacquire/regenerate them before historical verification. Do not remove
freeze guards or overwrite an old run: use a new run directory and document path
changes. The main-model runner saved validation histories but not training losses.

Replaying a checkpoint, agreement across seeds and real adsorption validation are
different questions. Saved test partitions do not prove complete-source independent
protein-family generalisation.

## Licensing and access

No blanket software/data licence is added without a provenance decision. Existing
third-party notices and resource-specific conditions apply. Initial GitHub upload
is private because this working repository includes unpublished project-specific
candidate results. Public release requires a separate decision about those results
and repository licensing.
