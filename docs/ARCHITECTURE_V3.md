# Three-branch architecture

This document describes what the system is now, and why it is built this way.

    retrieve -> evaluate -> independently predict -> compare -> explain -> synthesise

## The branches

```
                     protein sequence + plastic surface + environment
                                        |
              +-------------------------+-------------------------+
              |                         |                         |
      EVIDENCE RETRIEVAL        KNOWN-MECHANISM BRANCH       (plastic + environment
      protein identity          interpretable concept terms    context vector)
      experimental structure                                     |
      predicted structure              |                         |
      published experiments            |                         v
              |                        |                 LEARNED BRANCH
              |                        |                 pretrained representation
              v                        |                 + small residual head
      EVIDENCE ASSESSMENT              |                         |
      reported result                  |                         |
      match per axis                   |                         |
      evidence quality                 |                         |
              |                        v                         v
              |                  prior_logit  +  lambda_max * tanh(head(...))
              |                        |
              |                        v
              |             MODEL-ONLY PREDICTION  (branch A)
              |                        |
              +-----------> COMPARISON (branch C) <----------+
                                    |
                          EVIDENCE-INFORMED ASSESSMENT
                          + possible disagreement drivers
                          + next most informative experiment
```

**Branch A — model-only prediction.** Uses protein sequence, structural evidence,
plastic properties and environment. It does **not** read any published outcome
label. This is enforced structurally: `analysis.model_only_predict()` has no
parameter through which an observation could arrive, and `tests/test_semantics.py`
asserts that, including a test that feeds a deliberately poisoned bundle and
requires the prediction not to move.

**Branch B — experimental evidence assessment.** Retrieves and evaluates published
measurements. Reports the reported result, the protein/surface/condition match
per axis, the assay method, an evidence-quality assessment, and the source.

**Branch C — comparison and synthesis.** Compares A and B, reports agreement,
magnitude and candidate drivers, and produces a separate evidence-informed
assessment. **It never modifies the model-only prediction.** Both are printed.

## Why experimental evidence does not override the model

The previous version let a closely matched experiment replace the prediction. That
was wrong, and it was removed:

* experimental conditions always differ in some respect;
* different studies use systems that are not directly comparable;
* a single study carries error, method bias, sample differences, and can be wrong;
* the most valuable signal this project can produce is a *disagreement* between an
  independent model and a measurement, and overriding destroys it;
* if the measurement enters the prediction, it can no longer serve as independent
  validation of that prediction.

The consequence is visible in the diagnostic cases: on lysozyme + plain PS film at
pD 4.8 the model-only prediction stays **Very High** while the study reports no
detectable adsorption, and the output says so, lists candidate drivers and refuses
to resolve it.

## The mechanism branch is a prior, not the answer

It reports named, signed, unit-bearing terms rather than one score:

`aliphatic_contact`, `aromatic_contact`, `aromatic_anchoring`,
`hydrogen_bond_potential`, `electrostatic_interaction`, `charge_complementarity`,
`interfacial_dielectric`, `reduced_screening_self_energy`.

Convention: negative favours adsorption, positive opposes it. Terms are disjoint by
construction — `HYDROPHOBIC` is the aliphatic set and `AROMATIC` is F/W/Y, so no
residue is priced twice, and `aromatic_anchoring` is reported at zero value because
its energy is already inside `aromatic_contact`.

Every coefficient declares its provenance: `measured`, `definition`, `fitted`,
`literature`, `assumed` or `unknown`. `psbinder ledger` prints the whole table, and
the run manifest records the counts. There are currently **no fitted coefficients**.

## Fusion: prior + bounded residual

```
residual_logit = lambda_max * tanh( head([protein_embedding, plastic_context]) )
final_logit    = prior_logit + residual_logit
final_prob     = sigmoid(final_logit)
```

Why an additive residual rather than one MLP over concatenated features:

* the prior stays independently readable, so "known mechanism" and "learned
  correction" can be reported separately;
* `lambda_max` bounds how far a small dataset can move the answer;
* an untrained or uninformative head contributes **exactly zero**, so the system
  degrades to the prior rather than to noise;
* the residual *is* the quantity of interest: what our current mechanism cannot
  explain.

The objective is not accuracy on the diagnostic cases. It is to give a learned
branch a place to put a regularity nobody has written down yet.

## The learned branch state

`insufficient_data`. The head is implemented, trainable, cacheable and tested, but
no calibrated protein-on-plastic adsorption dataset exists in this repository, so it
contributes exactly zero and says so in every report.

Backends are probed, never assumed:

| backend | requirement | status here |
|---|---|---|
| `structural` | numpy | available — deterministic composition/exposure encoder, **not pretrained** |
| `esm` | torch + transformers + checkpoint | unavailable (torch not installed) |
| `prott5` | torch + transformers + checkpoint | unavailable (torch not installed) |

The `structural` backend exists so the interface, caching and fusion can be built
and exercised. It is labelled as a stand-in everywhere it appears; it is not a
protein language model and its inputs are not independent of the mechanism branch.

## Hotspot attribution

Attention is never sufficient on its own. A residue-importance claim requires at
least one sensitivity measurement — in-silico mutagenesis or segment masking,
re-running the model and reporting the change. The convolution-free design here
makes masking straightforward: replace residues with alanine (or delete a segment),
re-encode, re-predict.

The residual head is small enough that masking a 129-residue protein is cheap
(seconds), which is the practical reason to prefer it over a large backbone for
attribution. When a language-model backend is added, the same masking harness applies
to it, and attention may be reported only as supporting information alongside it.

## Plastic and environment

Split into two classes, never conflated:

* **polymer-intrinsic** (retrieved/cached): repeat unit, aromaticity, polarity,
  glass transition, density;
* **sample-specific** (must be measured or given): zeta potential, functionalisation,
  particle size, surface area, shape, oxidation, aging, roughness, contact angle.

Missing sample-specific data is reported as `unknown`. A literature preset is
labelled `estimated_from_reference_material` (`is a preset: yes` in the report) and
lowers the evidence component of the confidence.

Environment keeps the real conditions, and converts concentrations into the
physically meaningful ratio: protein mass offered per unit plastic surface area,
exposed to the learned branch as a log-ratio with an explicit missing flag.

## Uncertainty

Four components, and the reported confidence is capped by the weakest:

| component | what it measures | current value |
|---|---|---|
| `model` | ensemble spread, or the uncalibrated status of the prior | limited by weakest coefficient provenance |
| `evidence` | structure grade, coverage, whether surface charge is measured | capped by presets |
| `domain` | distance from the training population | **0** — there is no training population |
| `completeness` | required inputs actually supplied | lowers with missing fields |

`Unknown` is a first-class answer. A prediction is refused when the structure covers
less than half the query sequence, regardless of how favourable the partial numbers
look.
