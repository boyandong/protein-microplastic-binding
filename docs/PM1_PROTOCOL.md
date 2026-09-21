# PM-1 — the frozen P×M interaction test

Session: `CONDITIONAL-PROTEIN-MATERIAL-GATE-PM-20260921`
Machine-readable specification: `config/pm1_protocol.json`.
Status: **FROZEN — NOT EXECUTED.** No PM-1 performance number exists, and none may be produced
before the PI has reviewed `docs/PM0_IDENTIFIABILITY_AUDIT.md` and this design.

---

## 1. The hypothesis

> A protein's response to a change of material state is, in part, specific to that protein, and
> the protein-specific part is predictable for a protein whose sequence the model has never
> seen.

Stated against the decomposition the whole session is built on:

    Y(P, M | E fixed) = g(P) + h(M) + q(P, M)

The claim under test is that **`q` carries transferable predictive information beyond
`g(P) + h(M)`**. The comparison of record is interaction versus additive. Interaction versus a
null model would only show that coronas are structured, which nobody doubts.

The endpoint, once more, because it constrains every sentence that may follow:
**corona enrichment** — relative protein abundance in a particle corona formed in one fluid.
Not direct adsorption, not binding affinity, not a probability, not removal.

## 2. The data

`pride_pxd061584` — seven microplastic material states (PVC, PP, PA, PET, PLA, PS 100 nm,
PS 1000 nm) incubated in cell-culture medium containing fetal bovine serum, 2 h at 37 °C, with
three replicate samples per material, measured label-free on an Orbitrap Exploris 480
(MaxQuant 2.0.3.0, LFQ + iBAQ). Human-plasma datasets are not involved: this corona formed from
**bovine** serum, and the proteins are bovine.

* 171 protein entities under the single-accession identity rule, of which 165 resolve to a
  sequence from UniProt; the 6 that do not are excluded from every fold.
* 705 of 1197 cells observed. Zeros are MaxQuant's not-detected and are never read as a low
  abundance.
* The no-particle control arm is excluded: it is the medium, not a material state, and its
  detection depth (60–119 proteins against 208–477 for the particle samples) would turn every
  contrast into a contrast of detection depth.

## 3. The head, in closed form

Let `Y[p, m]` be the mean over replicates of `log2 LFQ` for protein `p` on material `m`, and
`x_p ∈ R^480` the frozen ESM embedding of `p`. Define the **protein-centred score**

    s[p, m] = Y[p, m] − mean over p's observed materials of Y[p, ·].

This is per protein and uses no information from any other protein, so it cannot move material
information between folds. It removes the protein main effect exactly, and it is the same
quantity on both sides of the comparison.

**Additive model (the baseline).**

    s[p, m] ≈ x_p · w

One coefficient vector `w`. Every protein responds to every material by its own scalar amount;
the material identity does not enter. This is the only additive account available for a
held-out protein, because a test protein's own material effects are by definition not observed.

**Interaction model.**

    s[p, m] ≈ x_p · β_m

Seven coefficient vectors. The same protein now scores differently on different materials, in a
way determined by its sequence. The material states enter as categorical one-hot blocks, and no
material descriptor is invented.

**Nesting.** If the true `β_m` were equal for all `m`, the two models coincide. The difference
between them therefore isolates `q` and nothing else. This is checked on synthetic input rather
than asserted: `tools/pm1_head_selftest.py`, check `nesting`.

**The penalty.** Each model selects its own ridge penalty by 5-fold cross-validation over the
**training proteins only**, on the grid `[1, 10, 100, 1000, 10000]`, with whole homology
components dealt to the inner folds. The grid is declared before any real outcome is read and no
test protein influences any penalty.

Why a fixed penalty is not used, stated as a measurement rather than a preference: at this
tensor's dimensions (171 proteins × 480 features × 7 materials, 59% of cells observed), with a
**purely additive** synthetic truth, a fixed `α = 1` makes the interaction model lose by ≈0.12
MSE on an additive-model error of ≈0.29 — because its parameter count is seven times the
additive model's. A protocol that fixed the penalty could not tell "no interaction exists" from
"the interaction model overfits", which is precisely the failure Gate PM must not have. The
measurement is `fixed_penalty_would_be_unfair` in
`outputs/pm1_head_selftest/pm1_head_selftest.json`.

## 4. The split

* **Unit:** connected component of the 30% short-normalised sequence-identity graph
  (`S_short = N_identical / min(len(a), len(b))`), built by `psbinder.homology_firewall`
  v`stage0.6` over the resolved sequences. Hard invariant: `max cross-fold S_short < 0.30`,
  verified after the split is built, with the firewall's five regression controls passing.
* **Folds:** 5 outer folds, 5 repeats, seeds `[20260921 … 20260925]` declared in the config.
* **All material observations of a protein share a fold.** A protein's neutral and amine
  observations can never be on opposite sides of a split; otherwise the model would only have
  to memorise protein identity.
* **Evaluation:** only observed cells of held-out proteins. Absent cells are never imputed,
  never predicted-and-scored, never filled with a floor value.
* A sensitivity analysis re-runs everything on the subset of proteins detected on all seven
  material states, reporting that subset's own size and target dispersion — because selecting
  on measurement completeness selects on target spread, and the Stage 1E lesson is that this
  must be reported rather than exploited.

## 5. The primary quantity

    d = MSE_additive − MSE_interaction

on the **same held-out cells**, paired by `(protein, material)`. Positive means the interaction
model adds information.

* **Summary:** the mean of `d` across the five repeats.
* **Uncertainty:** paired bootstrap over homology components, 2000 resamples, seed `20260921`,
  reporting the 2.5th and 97.5th percentiles.
* **Permutation null:** 200 draws, seed `20260921`, permuting material labels across the
  training cells and recomputing `d` with identical folds. The p-value floor is
  `(b+1)/(m+1) = 0.00498` and can never reach zero; `p < 0.05` is not a success criterion.
* **Secondary:** per-fold Spearman ρ, the per-protein paired-error distribution (inspected for
  single-protein dominance), and a leave-one-material-out repeat of the whole comparison.

## 6. Controls

| control | construction | what it rules out |
|---|---|---|
| positive, injected interaction | add a pre-declared material-specific offset (0.5 log2 SD) to held-out proteins' centred scores | an implementation or split failure: if the model cannot recover an injected interaction, no scientific conclusion may be drawn |
| negative, no interaction | run the identical comparison on a tensor whose centred scores are permuted across materials within each protein | a comparison that always favours the more flexible model |
| leakage positive | give the additive model the test proteins' own material means | a metric that cannot detect a real effect |
| material-only baseline | model 1 of the ladder | a result the material main effect already achieves |
| identity sensitivity | repeat with `identity='all'` groups | quantifies what the single-accession rule cost, as a bound |

## 7. Decision rule

**PASS requires all of:** `d > 0` with the bootstrap lower bound above 0; the same sign in at
least 4 of 5 repeats; the observed `d` above the 95th percentile of the permutation null; no
single protein and no single fold carrying the result; the positive control recovered; the
negative control not showing a win.

**FAIL if:** `d ≤ 0`, or the bootstrap interval contains 0, or fewer than 4 of 5 repeats agree
in direction.

**INCONCLUSIVE if:** the direction is consistent but the interval contains 0, or the positive
control fails — the latter an implementation finding, not a scientific one.

## 8. If the interaction does not win

Check in this order, and only then conclude:

* **A. Implementation.** Was the positive control recovered? Are the folds clean? Is the
  comparison nested? Was a metric miscomputed?
* **B. Design / identifiability.** Detection depth, the material–batch confound, too few
  proteins complete across materials.
* **C. Hypothesis failure.** A and B ruled out by evidence.

If C, the conclusion is *the current P×M interaction hypothesis is unsupported under this task*,
and it stops there. The following are **not** repairs of this experiment and are forbidden as
responses to its failure: changing the protein encoder; adding attention or a larger interaction
network; adding a GNN; adding a mechanistic prior, an analog expert or a material expert;
substituting material descriptors until the interaction wins; replacing the held-out comparison
with an easier one; reporting an in-sample or pooled statistic instead. Each is a new branch
with its own hypothesis and needs its own freeze.

## 9. What a PASS permits, and what it does not

**Permits.** A protein-specific material response exists in this deposit and is predictable for
proteins the model has never seen, across seven material states; `q` carries information beyond
`g + h` at the level of the frozen representation and this protocol; the result concerns the
published processed matrix, under the conditional assumption that the frozen encoder is adequate.

**Given Gate P is INCONCLUSIVE, the first of those clauses is capped:** a PASS is evidence that
the interaction term adds information *for this frozen representation*. The standing assumption
that the representation is an adequate protein encoder has not been confirmed, so a PASS is
exploratory, and saying more requires Gate P's question to be settled on its own terms — a
different session's decision, not a licence to re-encode here.

**Does not permit.**

* Any claim about an **unseen material**. Every material state is in training and there are only
  seven; there is no material-held-out protocol here, and none may be added post hoc.
* Any claim that the effect is a **material effect purified of batch**. In this deposit material
  is perfectly recoverable from run order. A PASS licenses "a protein-specific material-panel
  response", not "a material effect".
* Any claim of direct adsorption, binding affinity, a probability, or removal.
* Any claim about **human plasma** — this corona formed from bovine serum.
* Any claim that the representation is what makes it work, or that another encoder would not.
* Anything beyond the frozen representation. **Gate P is INCONCLUSIVE, so the encoder's adequacy
  is unresolved**: a PASS is evidence about the interaction term *for this encoder*, not evidence
  that the encoder is a good protein model. Confirming or refuting the encoder is Gate P's
  question, on Gate P's terms.

A FAIL permits the statement that, under this task, this representation and this design, the
interaction added no transferable information — plus a pointer to which of A/B/C the evidence
supports.

## 10. Relationship to Gate P

Every sentence above is conditional on the frozen ESM representation being adequate, which the
parallel Gate P session tests. Both gates must pass before a P×M×E programme is justified.

**Gate P is INCONCLUSIVE, and the adequacy of the frozen ESM-480 encoder is therefore
unresolved rather than refuted.** The fixed-alpha Gate P run was reclassified by the PI as
INCONCLUSIVE — PROBE CONFOUNDED (classification B, not C), and the probe-fair rerun (Gate P2)
also returned INCONCLUSIVE: on the primary partition ESM trails Classic29 by 0.12, and on both
stability partitions it does not. `docs/STAGE1F_B_GATE_P.md` and PART A of the session handover
are authoritative for those numbers; this protocol does not restate them.

The consequences for this protocol are fixed in advance by the table below and are not a
judgement call to be made after seeing a PM result.

* Gate P **not confirmed** + Gate PM PASS → the PM evidence is retained as **exploratory** and
  may not be promoted to a reliable P×M conclusion. **This is the standing case.**
* Gate P PASS + Gate PM FAIL → the suspicion falls on the material representation, the data
  design, the quantity of data or the hypothesis — **not** first on the protein encoder.

This session may not change the protein representation under any outcome. Note also that the
Gate P2 experience is a caution for PM-1: a penalty pinned rather than selected produced a whole
different verdict there, which is why §3 of this protocol selects each model's penalty inside
the training set instead of fixing one.

## 11. What was already known before this design was written

The PM-0 audit measured descriptive structure in the published matrices: detection counts,
coverage, replicate spreads, the additive decomposition, and the withdrawal of two permutation
nulls. Those numbers are fixed in `outputs/pm0/pm0_report.json` and predate this protocol. They
include the fact that the protein-specific residue in the material panel is far above the
within-cell replicate spread (signal-to-noise SD ratio ≈5.4). That is a **prior** that the
interaction term may have something to fit. It is not evidence, and it must be stated whenever a
PM-1 result is reported.

No PM-1 performance number, fold assignment on real data, embedding, or fitted coefficient on
real data exists at the time of writing.

## 12. Execution constraints

* The frozen protocol is five closed-form ridge fits per fold and needs no accelerator. Any
  future variant that requires training must run on a remote server; **no deep-learning training
  runs on the local machine**, ever.
* Expected artifacts: `outputs/pm1/pm1_results.json`, `outputs/pm1/pm1_console.txt`,
  `outputs/pm1/fold_assignments.json`, `outputs/pm1/permutation_null.json`.
* Provenance to record: the config hash, the embedding fingerprint, the resolved-sequence hash
  and the git commit of the code that produced the run.
