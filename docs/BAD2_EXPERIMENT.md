# BAD 2.0: protein identity, and what this dataset can actually teach

Produced by `tools/bad2_experiment.py`; raw payloads in `outputs/bad2_evaluation/`.

---

## 0. Correction: the PDB chain is not the experimental construct

An earlier version of this analysis claimed:

> "the model is fed the experimental construct sequence, which is what an adsorption
> measurement would have used"

**That inference was not supported and has been removed.** BAD 2.0 associates a PDB
entry with each protein so that structure-derived descriptors can be computed. It
does not claim that a 1985 adsorption experiment used a crystallographic construct
deposited decades later. A commercial lysozyme sample in 1985 and PDB 2LYZ are
different objects.

The corrected model separates five things that were previously conflated:

| concept | meaning |
|---|---|
| `adsorbate_identity` | the protein the paper says it measured |
| `canonical_sequence` | the reference sequence for that protein (UniProt) |
| `reference_structure` | the PDB entry BAD supplies, for structure evidence only |
| `structure_coverage` | how much of the canonical sequence that structure covers |
| `actual_construct` | the construct the experiment used, **only** if the source states one |

Consequences:

* the **sequence branch is fed the canonical sequence** and is **not gated by
  structure coverage**. A protein whose reference structure covers 28% of it still
  has a complete sequence, and a sequence representation can use it;
* only the **structure branch** is limited by coverage;
* refusing a record because its PDB entity was fragmentary was a **category error** —
  it is a statement about structure evidence, not about which protein was measured.
  Records are no longer dropped for that reason.

## 1. Recovery of all 18 proteins

The earlier run reported 13 proteins, then 8, and dropped up to 634 of 860 records.
Both were bugs, not data limitations:

1. the BAD loader **was not carrying the PDB column at all** (fixed earlier);
2. `resolve_many` **keyed some results by protein name and others by PDB id**, so a
   lookup by PDB id missed entries that had in fact resolved. It now registers every
   result under both keys.

Result after the fix:

| quantity | count |
|---|---|
| records in BAD 2.0 | 860 |
| records given a canonical sequence | **860 of 860** |
| distinct protein identities | **18** |
| distinct UniProt accessions | **18** |
| distinct sequences | **18** |
| records whose reference structure supports the structure branch | 806 |
| reference structures covering < 100% of the canonical sequence | 35 of 37 keys |

18 identities matches the paper's own list. Two reported names (`Immunoglobulin G`
and `anti-hPSA`) map to the same PDB entry `1IGT` and the same UniProt accession, so
19 (structure, name) pairs correspond to 18 proteins.

## 2. The binding constraint, stated once

| quantity | value |
|---|---|
| adsorption records | **860** |
| distinct protein sequences | **18** |
| distinct studies | 67 |
| varying surface/environment columns | **26** |
| constant columns | 6 (missingness flags only) |

**860 records are 18 proteins measured many times.** The condition dimension is
rich; the protein dimension is nearly empty.

This is the opposite of PLA corona (244 proteins, 464 records). Neither dataset has
both dimensions wide, and no retrieved source does.

## 3. Targets

Labels span **22,857×** (0 to 80 mg/m², median 2.20, 3 zeros), so regression is
trained on `log1p(surface concentration)`, with raw values preserved.

Two targets, trained and reported separately:

* **absolute regression** — Spearman on log1p;
* **within-study ranking** — pairwise concordance over pairs from the *same* study,
  because 2.4 mg/m² from one paper and 2.7 mg/m² from another are not the same
  measurement.

## 4. Results

Repeated study-grouped, sequence-disjoint splits, 5 repeats, 67 study units,
GROUP LEAKAGE = 0.

| arm | Spearman | within-study | width |
|---|---|---|---|
| protein_only_composition | 0.047 ± 0.187 | 0.652 ± 0.103 | 21 |
| surface_environment_only | −0.074 ± 0.303 | 0.560 ± 0.103 | 64 |
| protein_composition_plus_surface_env | 0.034 ± 0.298 | 0.564 ± 0.084 | 53 |
| prior_only | −0.107 ± 0.223 | 0.655 ± 0.104 | 1 |
| esm_only | 0.021 ± 0.273 | 0.653 ± 0.103 | 480 |
| esm_plus_prior | 0.082 ± 0.228 | 0.662 ± 0.105 | 481 |
| esm_plus_surface_environment | −0.047 ± 0.201 | 0.653 ± 0.114 | 512 |
| esm_plus_zero_block_control | 0.071 ± 0.215 | 0.663 ± 0.105 | 512 |
| esm_plus_prior_surface_environment | 0.221 ± 0.277 | 0.646 ± 0.075 | 513 |

**Every arm has a standard deviation larger than its mean.** The best absolute arm
(0.221) has a spread of 0.277. The within-study column is flat at 0.56–0.66 across
all nine arms, including the 64-column condition-only model and the shuffled-width
control.

**No arm is distinguished from any other, and the null baseline is not beaten.**
This is the honest result.

## 5. Why the earlier 13-protein run looked different, and why neither number means much

The previous run scored `prior_only` at 0.282 and `esm_only` at −0.061 on 13
proteins. With 18 proteins and 860 records, `prior_only` is −0.107 and `esm_only` is
0.021. The two runs disagree in sign for the same arms.

That is the point: **an 18-point sample cannot distinguish a 1-dimensional prior from
a 480-dimensional embedding from a 64-column condition model.** The earlier
"ESM fails, prior wins" reading was an n=13 artifact and is withdrawn, as is any
reading of the current numbers as a ranking of the arms.

What survives both runs:

* the **conditions genuinely vary** here (26 varying columns) — this is the only
  dataset in the project where the surface/environment ablation is even testable;
* **no arm, including the condition-only model, shows a stable held-out signal**;
* the shuffled-width control behaves like the real arms, which is what a null result
  looks like.

## 6. What BAD 2.0 should be used for

Not this:

> "860 whole-protein training examples for sequence → adsorption"

This:

> **a context-response dataset: 18 proteins measured across many surfaces and
> conditions.**

Its natural question is *"for a given protein, how does adsorption change when the
surface, concentration, pH or salt change?"* — a within-protein, between-condition
question, where the 18-protein limit does not bind, rather than a
sequence-to-adsorption question, where it binds absolutely.

The appropriate model class for that is a **hierarchical / mixed-effects** form with
protein and study as grouping factors and surface/environment as the varying
predictors, compared against plain gradient boosting. That is not implemented yet and
is the next thing to build for this dataset.

## 7. Still cannot support

* any microplastic claim: BAD 2.0 surfaces are flat films and wafers — 310 of 860 on
  polymers including PS, PE, PP, PET, but also silica, glass, mica and metals. There
  are **no particles and no PLA**;
* calibration: the endpoint is an adsorbed amount on flat solid surfaces;
* validating a protein-sequence representation, at 18 proteins.

## 8. A surface-chemistry warning that applies to the whole evidence layer

BAD records lysozyme adsorption on a surface it labels simply `Poly(styrene)`. The
underlying work (Haynes & Norde) describes **negatively charged polystyrene latex
microspheres** — a different object from a plain PS film.

So even a curated database compresses away exactly the surface-chemistry detail this
project depends on. The rule that follows:

> database row → **not** truth. database row → original paper → recover surface
> charge, particle morphology, functionalisation.

This is the same conclusion the retrieval layer was built on, now with a concrete
example of where it matters.
