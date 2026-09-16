# BAD 2.0: first whole-protein protein × surface × environment experiment

Produced by `tools/bad2_experiment.py`; raw payloads in `outputs/bad2_evaluation/`.

**Read the diversity constraint first. It governs every number below.**

## 0. The binding constraint

| quantity | count |
|---|---|
| adsorption records in BAD 2.0 | 860 |
| records that could be given a sequence | **806** |
| distinct PDB entries in the table | 18 |
| PDB entries successfully resolved | **13** |
| distinct UniProt accessions | **13** |
| **distinct protein sequences** | **13** |
| distinct studies | 65 |

**860 records are 13 proteins measured many times.** Nineteen proteins carry the
whole dataset: lysozyme, lactoferrin, HSA, β-lactoglobulin, myoglobin, haemoglobin,
fibrinogen, IgG, IgM, insulin, lactalbumin, glucose oxidase, α-amylase,
α-2-macroglobulin, cytochrome c, α-lactalbumin, ovomucoid, trypsin inhibitor and
one 1474-residue α-2-macroglobulin construct.

This is the opposite situation from PLA corona (244 proteins, 464 records). Here the
**condition** dimension is rich and the **protein** dimension is nearly empty. Any
claim about the protein-sequence representation on this dataset rests on 13 points.

## 1. Sequence resolution

Resolution order, per the requirement not to read a chain out of a coordinate file
naively:

**PDB → SIFTS UniProt mapping → RCSB polymer-entity construct → UniProt canonical**

For each entry the following are recorded separately (`sequence_resolution.json`):
PDB chain, experimental construct sequence, UniProt canonical sequence, the SIFTS
residue span, identity and coverage over that span, mutation count, chain count in
the entry, and whether the entry carries ligands.

| outcome | count |
|---|---|
| entries resolved | 13 |
| entries where the construct **differs** from the canonical | **12 of 13** |
| entries that are multi-chain complexes | 5 |
| entries **refused** | 5 |

Refusals were deliberate, not failures. `1CHO` maps to a **13-residue entity at 5%
coverage** of its UniProt entry; embedding that and calling it "the protein" would
misrepresent the record. A record is refused when its sequence is under 40 residues
or covers under 50% of the reference protein.

**Which sequence is fed to the model: the experimental construct.** That is what an
adsorption measurement would have used. It differs from the canonical sequence in
12 of 13 entries, and the difference is recorded on every row rather than silently
substituted — the same rule already applied to the C0HKC5 fragment.

54 records were dropped because their PDB entry could not be resolved at all;
806 of 860 records were retained.

## 2. Labels

| statistic | value |
|---|---|
| min / median / max (mg/m²) | 0.000 / 2.175 / 80.000 |
| zero values | 2 of 806 |
| range among positive values | **22,857×** |

The raw label spans more than four orders of magnitude, so regression is trained on
**log1p(surface concentration)**, with the original value preserved alongside.

Two targets are trained and reported separately, as required:

* **absolute regression** — Spearman correlation of the predicted log1p value;
* **within-study ranking** — pairwise concordance pooled over pairs that come from
  the *same study*, because 2.4 mg/m² from one paper and 2.7 mg/m² from another are
  not the same measurement.

## 3. Arms

Repeated **study-grouped, sequence-disjoint** splits, 5 repeats, 65 study units,
GROUP LEAKAGE = 0.

| arm | Spearman | within-study concordance | width |
|---|---|---|---|
| protein_only_composition | 0.073 ± 0.440 | 0.663 ± 0.060 | 21 |
| surface_environment_only | 0.070 ± 0.209 | 0.571 ± 0.091 | 62 |
| protein_composition_plus_surface_env | 0.256 ± 0.296 | 0.624 ± 0.139 | 52 |
| **prior_only** | **0.282 ± 0.199** | 0.663 ± 0.062 | 1 |
| esm_only | −0.061 ± 0.231 | 0.691 ± 0.084 | 480 |
| esm_plus_prior | 0.249 ± 0.196 | 0.618 ± 0.079 | 481 |
| esm_plus_surface_environment | 0.245 ± 0.126 | 0.612 ± 0.113 | 511 |
| esm_plus_zero_block_control | 0.197 ± 0.184 | 0.620 ± 0.081 | 511 |
| esm_plus_prior_surface_environment | 0.271 ± 0.259 | 0.540 ± 0.112 | 512 |

## 4. What the controls say

**The surface/environment block genuinely varies here** — 25 varying columns against
6 constant ones (the constant ones are the missingness flags, because BAD 2.0 states
pH, ionic strength, temperature and concentration for every record). This is the
first dataset in the project where that ablation is testable at all.

| control | result | reading |
|---|---|---|
| surface/environment vs same-width **zero block** | 0.245 vs 0.197 = **+0.048** | small positive, but both spreads are ~0.13–0.18, so this is **not established** |
| prior as a single constant feature | **0.282** | the best absolute-regression arm, and it is one column of hand-written physics |
| ESM alone | **−0.061** | worse than the composition baseline, worse than chance |
| composition only | 0.073 | the null baseline ESM fails to beat |

## 5. The honest conclusion

**ESM does not transfer to whole-protein adsorption here, and the prior does.**
`esm_only` at −0.061 is worse than a 21-column amino-acid composition baseline at
0.073, and adding ESM to the prior *lowers* it (0.282 → 0.249).

That result should **not** be read as "pretrained representations are useless for
adsorption". It should be read as:

> **with 13 distinct proteins, a 480-dimensional embedding has nothing to learn from
> and everything to overfit.**

Thirteen points cannot support a 480-dimensional input plus a hidden layer. The
comparison is not ESM versus the prior; it is *a high-capacity representation with
13 training proteins* versus *a one-dimensional physical prior*. The prior wins
because it is the only thing here that does not need data.

The peptide result (208 sequences) and the corona result (244 proteins) both showed
ESM working. This dataset is simply too narrow in the protein dimension for that
question, and saying so is more useful than reporting 0.282 as a success.

Within-study ranking is the more trustworthy target on heterogeneous literature
data, and there the picture is flatter: 0.691 (ESM) vs 0.663 (prior) vs 0.663
(composition), all inside one standard deviation. **No arm is distinguished.**

## 6. What this dataset *can* and *cannot* support

**Can support**

* condition-driven modelling: 25 varying surface/environment columns across 22
  surface classes, pH and ionic strength present for every record;
* within-study ranking as a target form for heterogeneous literature data;
* a demonstration that the construct-versus-canonical distinction matters
  (12 of 13 entries);
* testing whether a *condition-only* model beats a *protein-only* model, which is a
  real question with this much condition data.

**Cannot support**

* validating a protein-sequence representation — 13 proteins is not enough, and no
  amount of additional records for the same 13 proteins fixes that;
* any microplastic claim: BAD 2.0 surfaces are flat films and wafers, 310 of 860 on
  polymers but also silica, glass, mica and metals, and there are **no particles and
  no PLA**;
* calibration: the endpoint is an adsorbed amount on solid surfaces, not the
  microplastic system the project is about.

## 7. The uncomfortable arithmetic

The project needs whole proteins measured on microplastic surfaces under varied
conditions. What exists:

| source | proteins | records | surface | conditions vary |
|---|---|---|---|---|
| PSBinder | — (peptides) | 208 | PS plate | no |
| PepBD | — (peptides, simulated) | 2.3M | PE/PP/PS/PET | no |
| BAD 2.0 | **13** | 860 | flat solids incl. polymers | **yes** |
| PLA corona | **244** | 464 | PLA particles | **no** |
| own experiments | **0** | 0 | — | — |

**No single source has both a wide protein dimension and a varying environment on a
microplastic surface.** That combination is exactly what the project's central
question needs, and it does not exist in the retrieved data. It can come from two
places: joining BAD's condition modelling to a protein-wide dataset, or the
project's own prospective experiments.

This is the concrete, quantified form of the `OWN_EXPERIMENT = 0` blocker.
