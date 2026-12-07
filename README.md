# PepBD and PeptiX

This repository contains the PepBD peptide–microplastic ranking model, the PV1/PV2
peptide representation experiments, and the PeptiX screening website.

| Component | What is included | Start here |
|---|---|---|
| **PepBD microplastic FiLM** | Frozen ESM-2 with a material-conditioned FiLM head, published head weights and scaler, model manifest, and a standalone PS ranking CLI. | [Inference package](deliverables/Moringa-PepBD-20261126/README.md) · [Frozen assets](outputs/esm_material_frozen/main_v1/) |
| **PV1/PV2 research backend** | Peptide encoders, pretraining and evaluation code, QMAP antibacterial MIC and hemolysis experiments, and the PV1 antiparasitic F04 comparison. | [Research code](amp_mvp/README.md) · [F04 comparison](deliverables/peptide-platform-phase1/runs/f04_pv1_20261207/report.json) |
| **PeptiX website** | React frontend and Python backend for batch screening, single-peptide evaluation, variant comparison, and spreadsheet export. The website uses its registered ESM-2 classifier heads and the PepBD PS route. | [Local setup](peptix/README.md) · [Backend source](peptix/backend/) |

The ESM-2 encoder is obtained from upstream. The PV1/PV2 checkpoints and additional
website classifier weights are local assets and are required for the respective
inference or training workflows. See the [release index](docs/PEPTIX_RELEASE.md)
for asset locations, model boundaries, and reproducibility details.

## PepBD microplastic binding research

PepBD ranks peptide–polymer interactions using a frozen ESM-2 protein language
model and a learned material-conditioned prediction head. The project also
contains a separate, evidence-tracing local recommendation prototype.

**Current scope:** learn PepBD simulation-score rankings, examine information beyond
amino-acid composition, and shortlist candidates for experimental testing. A score
is not an adsorption probability, adsorption capacity, or removal rate. General
real-protein adsorption prediction has not been validated.

## Model

```text
Amino-acid sequence                         PE / PP / PS / PET
        │                                         │
Frozen ESM-2 (35M)                       Learned material embedding (16)
        │                                         │
Mean of contextual residue vectors                │
480-dimensional representation                    │
        │                                         │
Learned projection: 480 → 32                       │
        └──── material-conditioned interaction ────┘
                              │
                        Readout network
                              │
                   Simulation-score prediction
```

ESM and its cached features are fixed. The projection, material embedding,
interaction parameters and readout are trained jointly. The main model averages
three separately trained heads (seeds 0, 1 and 2), each with 18,145 task-head
parameters. Training uses 100,000 peptide–material records. Training peptides
are 12 residues long and exclude C/P; real detected peptides and proteins can be
outside this task domain. Particle size, surface modification, pH, ionic strength
and temperature are not model inputs.

- [Frozen model, weights and normalisation](outputs/esm_material_frozen/main_v1/)
- [Current architecture, methods and research figures](outputs/paper_freeze/exploration_v2/paper_materials.md)

## Evidence and current results

| Evaluation | Observed result | Interpretation |
|---|---|---|
| Composition controls, two test batches | Equal-material Spearman 0.7648 / 0.7584 for ESM; 0.7339 / 0.7253 for the same-body composition network | Additional signal relative to these controls; not proof of an adsorption mechanism or general superiority |
| PepBD PS test set, 1,000 records | Individual-head Spearman against reference targets: 0.7228 / 0.7247 / 0.7222; between-head correlations: 0.9473–0.9554 | Heads agree well on this saved simulation test distribution |
| AstralDIA detected peptides, 3,416 sequences | 601 sequences fall in every seed's best 30%; 89/3,416 have cross-seed top/bottom-30% conflicts | Exploratory shortlist, without experimental binding labels |
| AstralDIA main protein table, 1,130 entries | Between-head correlations: 0.3777–0.4176; 229/1,130 have extreme conflicts | Protein-level extrapolation is substantially less stable |

Lower scores are more favourable **within one material**; scores are not calibrated
for cross-material comparison. Test splits do not establish complete-source
independent-family generalisation. External protein checks include unfavourable
results, and sequence-only scores cannot represent condition-dependent order reversals.

C0HKC5 is a known-positive experimental candidate supplied by the user, not an
independent AI discovery. Its verified database reference is 104 aa and is marked
as a fragment by UniProt; correspondence to the precise experimental construct
remains unconfirmed. Candidate ranks depend on the stated candidate pool.

## Results to inspect

- [Latest paper materials, tables and figures](outputs/paper_freeze/exploration_v2/)
- [Composition-control results](docs/product/PEPBD_COMPOSITION_CONTROL_RESULTS.md)
- [External protein check](docs/product/PEPBD_EXTERNAL_PROTEIN_RESULTS.md)
- [Seed consistency audit](outputs/seed_consistency_audit/20261017_run01/report.md)
- [Shared top/bottom-30% sequence characteristics](outputs/astral_dia_seed_tails/20261017_run01/report.md)
- [601 shared top-30% peptides, ranked Excel](outputs/astral_dia_common_top30pct/20261018_run01/AstralDIA_PS_common_top30pct.xlsx)
- [All protein rankings, Excel](outputs/astral_dia_protein_ps_ranking/20261017_run01/AstralDIA_PS_protein_rankings.xlsx)

Historical lanes and their negative results remain in `outputs/` and `docs/product/`.
The current paper package is `exploration_v2`; earlier packages are historical
records, not additional independent studies.

## Installation and use

Python 3.10 or later. Install the dependency-free customer prototype and test tools:

```bash
python -m pip install -e ".[test]"
python -m psbinder --help
python -m psbinder serve --port 8765
python -m psbinder recommend examples/customer_request.json --out-dir outputs/customer_demo
```

The local UI listens on `127.0.0.1:8765`. **Its recommendations currently use
evidence matching and rules; the neural heads are separate offline research tools.**
The UI is not an online deployment of the trained model.

Neural tools additionally use PyTorch, Transformers, NumPy, SciPy and safetensors.
The frozen encoder identifier and revision are in the model manifest; download
its weights separately. Research runners retain original local paths and freeze
guards and are not a portable one-command training interface.

Saved-score analyses need NumPy and SciPy but no ESM inference:

```bash
python tools/audit_saved_seed_consistency.py
python tools/analyse_astral_seed_tails.py
```

These scripts recreate derived reports at their documented dated output paths;
they do not train or change the frozen models. See
[data and reproducibility](docs/DATA_AND_REPRODUCIBILITY.md) before replaying research.

## Repository layout

| Path | Contents |
|---|---|
| `src/psbinder/product/` | Customer prototype and experimental model definitions |
| `tools/` | Audits, experiment runners, verification and ranking analyses |
| `config/` | Recorded experiment configurations |
| `outputs/esm_material_frozen/` | Main task heads, scaler and model manifest |
| `outputs/paper_freeze/exploration_v2/` | Current methods, tables and figures |
| `outputs/astral_dia_*/` | Saved candidate scores, rankings and exports |
| `docs/product/` | Scientific protocols, results and limitations |
| `data/raw/*.md` | Data provenance; raw datasets downloaded separately |
| `tests/` | Software and protocol checks |
| `docs/history/` | Earlier project descriptions |

## Verification and availability

```bash
python -m pytest tests -q -p no:cacheprovider
```

Software checks establish implementation behaviour, not experimental adsorption
validity. Some historical verification scripts require excluded upstream data or
machine-local caches; their saved PASS records are not claims that every historical
experiment can run from a clean clone alone.

The upload preflight on 2026-10-18 returned 742 passed / 41 failed (plus 13 passed
subtests): the historical alignment/descriptor tests could not import `parasail`
or `Bio`. Full legacy reproduction additionally requires the `homology` extra and
the BioPython version recorded in the relevant frozen configuration. See the
[delivery record](docs/GITHUB_DELIVERY_20261018.md); this is not an all-tests-pass release.

Included: code, configurations, lightweight evidence, trained task heads and ranking
exports. Excluded: raw third-party datasets, downloaded papers/source mirrors, ESM
weights, embedding caches, credentials and runtime dependencies. Local originals
remain intact. No new repository-wide licence is asserted; upstream materials
retain their own terms. For attribution, refer to the repository and relevant
commit or frozen manifest.
