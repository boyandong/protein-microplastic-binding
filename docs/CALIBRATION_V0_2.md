# Calibration status and known limitations (V3)

**No coefficient in this system has been fitted to a measured adsorption isotherm.**
`psbinder ledger` prints that fact and the provenance of every number.

## What is verified, and how

| Item | Status | Evidence |
|---|---|---|
| SASA (Shrake-Rupley) on 2LYZ | **verified** | 6733 Ų total, inside the published range for hen egg-white lysozyme |
| Aromatic burial in lysozyme | **verified** qualitatively | 2 of 12 aromatics exposed |
| Grahame charge ↔ potential | **unit tested** | round trip to 1e-12 |
| Debye length at 1 mM / 100 mM | **unit tested** | 9.61 nm / 0.96 nm |
| Preset charge density vs quoted zeta | **unit tested** | agreement within 25 mV at 1 mM |
| Smith-Waterman local alignment | **unit tested** | includes a repeat-rich sequence that defeats a global aligner |
| Specific surface area of spheres | **unit tested** | 100 nm PS → 57.1 m²/g |
| Salt-before-name buffer parsing | **unit tested** | `"NaCl 150 mM"` |
| Offline and no-retrieval structure paths | **unit tested** | local alignment fallback |
| Evidence does not override the model | **unit tested** | poisoned-bundle test; signature test |
| Low-coverage structure cannot issue a call | **unit tested** | 28% coverage → Unknown |
| Endpoint separation | **unit tested** | binding does not imply removal |
| Split leakage detection | **unit tested** | family/study key collision reported |
| Mechanism prediction on diagnostic Case A | **DISAGREES** with the observation | reported, not tuned away |
| Mechanism prediction on diagnostic Case B | agrees | — |
| Independent retrospective validation | **NOT RUN** | no external dataset used |
| Prospective blind validation | **NOT RUN** | — |

94 offline tests, all passing.

## The diagnostic cases

These are diagnostics, not fitting targets. The model is allowed to disagree with
them, and a disagreement is a finding.

| Case | Observed | Model-only | Agreement | Evidence-informed |
|---|---|---|---|---|
| lysozyme + plain PS film, pD 4.8, very low I | no detectable adsorption | Very High (p=0.85) | **disagree** (5.5 ordinal) | Unresolved |
| lysozyme + sulfate PS particles, pH 7, 10 mM | strong binding | Very High (p=0.91) | agree (1.0 ordinal) | Very High |

Case A is the long-term diagnostic. The model prefers the sulfate surface over the
plain film by about 1.6 kT, which is the right direction, but it does not place the
plain film below the decision boundary. **This is the missing-mechanism signal the
next stage is for.**

### What Case A suggests is missing

The prior already assigns a difference to the two systems; it lacks a variable that
decides whether adsorption happens at all. Candidates, in order of testability:

1. **The apolar contact scale is too large.** For lysozyme the contact term dominates
   the electrostatic term. If the true driving force for a rigid, highly charged,
   low-aromatic protein against a bare hydrophobic surface at 1 mM is smaller than
   0.02 kT/Ų, Case A flips. Directly testable with a homologous series matched in
   size and charge but differing in exposed apolar area.
2. **A kinetic rather than equilibrium barrier at low ionic strength.** This predicts
   a specific signature: an ionic-strength titration at *fixed* surface chemistry.
   Case A and Case B differ in surface chemistry **and** in ionic strength (Debye
   lengths 9.6 nm vs 3.0 nm), so they cannot separate the two effects as they stand.
   This is the cheapest discriminating experiment and it is the one the conflict
   analyser recommends.
3. **Rigidity / conformational penalty.** Lysozyme is unusually rigid. This term would
   lower both cases rather than separating them, but it is untested.
4. **Detection limit, not absence.** A planar film offers little surface area in
   0.5 mL. The access layer computes the maximum protein a monolayer could remove and
   the resulting depletion, so this is checkable per run before treating Case A as
   "zero adsorption".

Until at least one is tested, the model-only call on plain PS at low ionic strength
is **unvalidated**, and the report says so.

### The salt-titration hypothesis is recorded, not implemented

An "extra electrostatic barrier at very low ionic strength" would flip Case A. It is
**not** implemented as a penalty term: that would be fitting a mechanism to a single
observation and would destroy the diagnostic value of the case. It is recorded as a
testable hypothesis in the conflict analysis output and in this document.

## Coefficient ledger summary

| provenance | examples | count |
|---|---|---|
| `definition` | Debye length, Bjerrum length, Grahame relation, SASA convention | several |
| `literature` | `hydrophobic_kt_per_a2` = 0.02, `aromatic_kt_per_a2` = 0.03, plastic surface charge presets, MAX_ASA, van der Waals radii | several |
| `assumed` | `prior_midpoint_kt` = −8, `prior_slope_kt` = 3.5, `interface_screening_ratio` = 2.25, `interfacial_penalty_damping` = 0.35, `hbond_kt_per_a2` = 0.004, all matching tolerances, coverage policy | several |
| `fitted` | — | **0** |
| `unknown` | the learned residual head (untrained) | 1 |

An assumed constant may never silently decide a result: the mechanism branch reports
its weakest energy-coefficient provenance (`assumed` today), the ledger lists every
entry with its source, and `--write-ledger` saves the whole table with the run.

## Known implementation limits

* **Charge model.** Henderson-Hasselbalch with free-amino-acid pKa values. No charge
  regulation, no counterion condensation, no explicit low-permittivity interior. For a
  protein at +10 net charge in 1 mM salt, this is where the model is weakest.
* **Mean-field electrostatics.** Linearised Poisson-Boltzmann with a smeared body plus
  an inhomogeneity residual. The intermediate-coupling regime between oppositely
  charged bodies at low ionic strength is genuinely disputed, and this model picks a
  side. That is a documented choice, not a result.
* **Contact area cap.** 420 Ų is a geometric assumption about a rigid globular
  footprint. A flatter or more flexible protein would exceed it.
* **Alignment.** Smith-Waterman with linear gap penalties. Adequate for coverage and
  identity decisions; not a substitute for a real aligner. Repeat-rich sequences can
  still align ambiguously, which is why partial matches are graded partial.
* **Ionic strength estimation.** Free-text buffers are parsed heuristically and the
  estimate is labelled. An unparseable buffer leaves ionic strength unknown, and the
  prediction is then refused rather than guessed.
* **D₂O.** Treated as water for electrostatics (permittivity differs by well under 1%).
  Isotope effects on pKa, stability and hydrophobic hydration are **not** modelled.
  Case A is a D₂O experiment, so this is a live limitation there.
* **The `structural` embedding backend is not pretrained.** It is a stand-in so the
  learned branch interface can be built and tested. It must never be described as a
  protein language model.
* **Retrieval is best-effort.** UniProt's public sequence-similarity endpoint returns
  404, so identity is resolved through the RCSB sequence search instead; this is
  recorded in the output as the method used. A retrieval failure is reported as
  missing information, never substituted.
* **Curation is unreviewed.** Both recorded observations are `unreviewed` and were
  transcribed from the project brief. They must be checked against the primary
  sources before being cited, and the loader records `review_status` on every record
  so an unreviewed row cannot be mistaken for a verified one.
