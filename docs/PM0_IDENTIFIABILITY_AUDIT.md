# PM-0 — data and identifiability audit

Session: `CONDITIONAL-PROTEIN-MATERIAL-GATE-PM-20260921`
Written analysis: this file. **Generated** report (every number, from the tool):
`docs/PM0_AUDIT_REPORT.md`, produced by `tools/pm0_audit.py`. Machine-readable payload:
`outputs/pm0/pm0_report.json`.

This document is the human report. It records what the audit found, one withdrawal that
matters, the decision, and what the decision does **not** license. Where a number appears in
both this file and the generated report, the generated report is authoritative; if they ever
disagree, re-run the tool and correct this file.

---

## 1. Verdict

**PM0-A — SUFFICIENT FOR A BOUNDED P×M TEST.**

One deposit in the project crosses seven material states with replicate samples and hundreds
of proteins inside one nominal environment. That is enough structure to compare a purely
additive account of a protein's response against an account in which the response depends on
which material the protein meets, on folds where the test proteins were never seen. It is
sufficient **with a stated limitation**, not unconditionally: in that deposit the material is
perfectly recoverable from the acquisition order, so a positive result licenses a claim about
a *protein-specific material-panel response* and not about a material effect purified of batch.

The frozen design that follows from this decision is `config/pm1_protocol.json`, documented in
`docs/PM1_PROTOCOL.md`. **No PM-1 performance number has been produced.** This session stops
at the design for PI review, as instructed.

---

## 2. The scientific question, stated once

    Y(P, M | E fixed) = g(P) + h(M) + q(P, M)

`g(P)` is what a protein does regardless of material. `h(M)` is what a material does
regardless of protein. `q(P, M)` is the part of the response that exists only because *this*
protein met *that* material. Gate PM asks one thing:

> does `q` carry transferable predictive information beyond `g + h`?

The comparison of record is therefore **interaction versus additive**, never interaction versus
null. A model that beats a global mean has demonstrated that coronas are structured; it has not
demonstrated that protein identity modulates a material effect.

---

## 3. Standing assumption

`P` is frozen: `facebook/esm2_t12_35M_UR50D`, mean pooling, 480 dimensions, treated as a fixed
measuring instrument. This session does not evaluate the encoder, does not compare it with
anything, and may not respond to a PM result by changing it. The parallel Gate P session owns
that question. If Gate P fails and Gate PM passes, the PM evidence is retained as exploratory
and cannot be promoted.

---

## 4. The dataset table

Four candidates have a genuine tensor structure. Full detail is in the generated report; this
is the summary the decision rests on.

| dataset | entity | proteins | M states | endpoint | P on ≥2 M | M on ≥2 P | cells | general P×M? | role |
|---|---|---|---|---|---|---|---|---|---|
| `pride_pxd061584_material_panel` | protein (bovine) | 171 | **7** | corona enrichment | 151 | 26 | 705 | **yes** | **KEEP_PRIMARY** |
| `ps_corona_brouwer_2024` | protein (bovine/porcine) | 280 | 4 | corona enrichment | 280 | 280 | 1120 | pairwise + PS only | KEEP_SECONDARY |
| `pla_corona_2025_pair` | protein (human) | 244 | 2 | corona enrichment | 220 | 224 | 464 | no | TEST_BOUNDED |
| `pride_pxd060795_pla_uv` | protein (human) | 313 | 2 | corona enrichment | 279 | 294 | 592 | no | KEEP_SECONDARY |

Screened and **not** usable as a tensor: `psbinder` (one material), `bad2_0` (a different
endpoint: direct adsorption), `pepbd` (simulated scores and, as this audit discovered, four
disjoint per-polymer panels rather than one crossed design), `lesa_meurs_2025` (the quantitative
table is not deposited), `pride_pxd032162` (spectrum-level quantitation only),
`pride_pxd018160` (one material), `published_observations_registry` (vocabulary, not data).

### 4.1 Why the material panel is the primary candidate

`pride_pxd061584` (Brouwer et al., *J Hazard Mater* 2025;495:138908; PRIDE PXD061584) incubated
seven microplastic material states — PVC, PP, PA, PET, PLA, PS 100 nm, PS 1000 nm — in
cell-culture medium containing fetal bovine serum for 2 h at 37 °C and measured the corona
label-free with three replicate samples per material. It is the only deposit in the project
that crosses several material states with a large protein set inside one nominal environment,
and it is the only one whose material axis is wide enough to support leaving a material out.

What the audit measured about it, and what it means:

* **171 protein entities** after the identity rule (see §6), **705 of 1197 cells observed**,
  151 proteins on two or more materials, 22 on all seven.
* **Its material main effect is small and its protein-specific residue is large.** The shared
  material effect accounts for about 9% of the within-protein variation (variance 0.1007 of
  1.083); the rest is protein-specific. The within-cell replicate spread is a median 0.18 log2,
  giving a signal-to-noise SD ratio around 5.4 — an upper bound, because a within-cell spread is
  a lower bound on the noise.
* **Material is confounded with batch.** Each material owns three consecutive runs and the
  material blocks are contiguous, so material is perfectly recoverable from run order. The
  global run-order drift is small (Pearson r ≈ −0.11 between run order and the centred
  response), but "small" is not "absent", and a batch effect with protein-specific structure
  would be indistinguishable from the interaction this dataset is being used to test.

That last point is the limitation the PM-0 decision carries. It is a limit on what a PASS may
claim, not a reason to prefer a dataset that cannot support the question at all.

### 4.2 Why the PS corona tensor is secondary despite being the best-validated one

`ps_corona_brouwer_2024` already has the frozen label definition, the frozen identity policy,
the homology firewall and the split machinery applied to it, and all 1120 serum cells are
populated. Three things keep it out of the primary slot:

* **Three of its four material states are one polymer at one size.** The four states are
  `PS100_neutral`, `PS100_amine`, `PS100_carboxyl`, `PS1000_neutral`; `1000_+` and `1000_-` were
  never measured, so the design has no size × surface-state interaction and no second size
  level for either modified surface.
* **Every cell is populated because the source imputed before publishing.** The pre-imputation
  mask does not exist, so no cell can be shown to be measured rather than imputed. A result
  here is a result about the published processed matrix.
* **Four states, one of them a size change, is a narrow material axis.** It supports a bounded
  within-PS test and cannot carry a general microplastic claim.

Its protein-specific structure is nonetheless real and large: the shared material effect
accounts for about 1.6% of the within-protein variation (variance 0.0002 of 0.0136), and the
within-cell replicate spread is a median 0.0165 log2 — the three "replicates" of this deposit
are far closer to each other than the three sample-level replicates of the material panel,
which is worth knowing on its own.

### 4.3 What the PLA deposits are, and what they gave us

`pla_corona_2025_pair` has two material states (pristine and photoaged PLA, human plasma)
sharing **one** plasma control arm; the audit verified cell by cell that the 220 accessions
present in both files carry identical HP replicate values. The two material responses are
therefore *not independent observations of each other*, and a difference between them is less
precise than a difference of independent quantities. It is kept as a bounded test and not as a
primary tensor.

`pride_pxd060795_pla_uv` turns out to be the **independent replication** of the same material
axis: pristine versus UV-aged PLA, human plasma, a different laboratory, a different instrument.
The audit's cross-dataset check on the 244 shared accessions found Pearson r = 0.94,
Spearman ρ = 0.94 and 96.7% agreement in the sign of the ageing response. This is the strongest
single piece of evidence in the audit that a protein-specific material response is a property of
the protein rather than of one study — and it is explicitly **not** Gate PM, because both
deposits share the material family, the fluid and the general experimental motif, and neither
supports a test on an unseen material.

---

## 5. A withdrawal, recorded rather than quietly fixed

The first version of this audit reported a permutation null for the additive decomposition and
found the observed residual below the entire permutation distribution for **every** dataset —
which reads as "the material labels explain a great deal". That reading was wrong, and the
statistic was wrong in two independent ways.

1. **The null permuted material labels globally across all cells.** That destroys the protein
   main effect as well as the material assignment, so the permuted residual variance came out
   orders of magnitude too large (measured at roughly 200× the observed value on a synthetic
   additive truth, and 7.2 against an observed 0.033 in one direct comparison). Every dataset
   looked significant.
2. **The corrected within-protein null cannot attribute its result.** Measured on synthetic
   matrices with a known decomposition, it fires at the 0th percentile when there is a shared
   material effect `h(M)` and **no interaction at all**, which is the same extreme a real
   interaction reaches in a different configuration (90th percentile). The additive residual
   variance is a function of the whole row-and-column fit; a relabelling that preserves each
   row's multiset answers "is there some material structure" and cannot say which term
   produced it. This is the error that matters, because it would have reported `h` as `q`.

Both permutation functions were removed from `psbinder.pmtask` rather than tuned, the
percentiles in any earlier draft of the PM-0 report are **withdrawn**, and the aliasing is
re-measured by `tools/pm1_head_selftest.py` so that the withdrawal is an artifact rather than a
claim in prose. In their place the audit reports the comparison that does discriminate:
protein-centred variance against the within-cell replicate spread, which separates the four
synthetic cases cleanly (signal-to-noise 0.0 for no structure, 0.0 for a shared effect alone,
≈27 for an interaction alone).

The lesson is not that permutation testing is unavailable here. It is that an in-sample
decomposition of a two-way matrix cannot separate `h` from `q`, and the honest test of `q` is
the out-of-sample one the PM-1 protocol defines. The audit is not permitted to produce that
number before the PI has reviewed this design.

### 5.2 One real defect, and one correction to this document's own account of it

Preparing the authorised PM-1 run surfaced a defect in this module's arithmetic, and then
surfaced that this document's first account of it was itself wrong. Both are recorded, because
the second is the more instructive failure.

**The real defect: within-protein variance was the pooled variance of the centred matrix, not
the mean of each protein's own variance.** Where the rows have different numbers of observed
materials the two differ, and the pooled form is not the quantity the decomposition needs: it
mixes the spread within a protein with the spread between proteins' means. It is replaced by
`within_protein_variance`, computed row by row. This also fixed an internal contradiction the
report had been carrying: the material panel reported a *zero* shared material component while
the same report listed non-zero material contrasts two lines later. The material main effect is
now computed against a per-protein residual, so the components are complementary.

**The account this document first gave, which was wrong.** It claimed `protein_centred` had a
broadcasting defect — that `values - np.nanmean(values, axis=1, keepdims=True)` broadcast the
`(n, 1)` means along axis 1 and produced row-constant output. That is false.
`np.nanmean(..., axis=1, keepdims=True)` returns shape `(n, 1)`, NumPy broadcasts it against
`(n, m)` **along the columns**, and the result is a correctly centred matrix with zero row sums.
Measured directly: the original expression and an explicit `reshape(-1, 1)` produce arrays that
are `array_equal` on matrices without gaps, and the pooled variance of the centred matrix is
identical under both (0.625 on `[[0, 1], [2, 4]]`). The earlier claim, and a "regression test"
written to pin it, were both wrong; the test was corrected, not the code.

**How the wrong account survived as long as it did** — the failure mode worth keeping:

* the function was *replaced* on the strength of a real regression-test failure, without checking
  whether the failing assertion was about the function or about the test. It was about the test.
* the replacement was harmless (the two forms are equal), so nothing broke, which hid the fact
  that the diagnosis behind it was unsupported.
* the claim was then written into a report as a measured defect, with a mechanism
  ("row-constant output") that no probe had ever produced. Two probes *had* printed the correct
  values and were read past.

**What this changes in the findings.** The verdict, the structural counts, the material-versus-
batch confound, the PLA replication, the identity rule and the fact that `q` is not separable
from `h` in sample are all unaffected. The decomposition magnitudes are corrected and the
regenerated `docs/PM0_AUDIT_REPORT.md` carries them: the material panel's within-protein variance
is `0.8307`, its shared material component `0.0625` (7.5% of it) and its protein-specific residue
`0.7682`; the PS corona tensor is near-saturated and barely moved. The signal-to-noise ratio for
the material panel is `4.75`, not the `5.4` first quoted.

---

## 6. Identity, missingness and what the audit had to decide

**Identity.** The material panel ships accessions and **no search FASTA**, so the frozen Stage 1
rule — a group is one protein when all its accessions resolve to one sequence — cannot be
applied: distinct accessions cannot be shown to be distinct sequences. The checkable,
conservative proxy is a single accession. It costs a lot: **231 of 665 clean groups are
single-accession, and 171 of those appear in a non-control sample.** The audit reports what the
excluded groups carry (`all_groups`: 530 entities, 2384 cells) instead of hiding it, and the
PM-1 protocol keeps the rule as a declared sensitivity analysis. This is a decision the audit
made and is answerable for, not a silent filter.

**Sequences.** 165 of the 171 entities resolve from UniProt; 6 do not and are excluded from
every fold, never substituted by a homologue and never imputed.

**Missingness.** The material panel's zeros are MaxQuant's literal "not detected", read as
not-detected and never as a low abundance. Absent cells are excluded from fitting and from
scoring; they are never imputed. Detection depth differs sharply by material (PLA: 26 proteins
across the panel; PA: 153), which is itself a material-dependent property and is declared as a
confound.

**Material is a state, not a scalar.** `PS100_amine` is not `PS100_neutral`, and amine
modification changes surface chemistry as well as electrostatics. Nothing in this audit reduces
a material to a charge or a number, and PM-1's material representation is the seven categorical
states.

**Endpoints stay separate.** Corona enrichment, direct adsorption and computational binding
scores never share a tensor; the module raises rather than pooling them.

---

## 7. What PM0-A does not permit

* Any claim that a material effect has been measured free of study, batch or environment.
* Any pooling of direct adsorption, corona enrichment and computational scores into one
  endpoint, at any stage.
* Any claim about an unseen material from a dataset with fewer than four material states.
* Any use of the protein encoder as a variable in this session.
* Any statement about biological binding from a result on a published processed matrix that
  contains unrecoverable imputation; such a result is about the processed signal.

## 8. What PM-0 does not settle

* Whether a protein-specific material response is *binding* rather than material-specific
  detection, competition or normalisation. Nothing inside these files separates the two, and
  no reanalysis will.
* Whether the material panel's material effect survives the batch confound. The deposit has no
  design that separates them; the honest response is to state the limit, which PM-1 does.
* Whether the interaction structure transfers to a protein the model has never seen. That is
  PM-1's question and this audit deliberately does not answer it.

---

## 9. Artifacts

| path | what it is |
|---|---|
| `tools/pm0_audit.py` | the audit; re-runnable, `--fast` trades permutations for time |
| `outputs/pm0/pm0_report.json` | machine-readable payload, every number in this document |
| `docs/PM0_AUDIT_REPORT.md` | the generated human-readable form (copy also in `outputs/pm0/`) |
| `src/psbinder/pmtask.py` | the P×M tensor schema, loaders, decompositions and the frozen head |
| `config/pm1_protocol.json` | the frozen PM-1 design |
| `docs/PM1_PROTOCOL.md` | the same design in prose |
| `tools/pm1_head_selftest.py` | synthetic checks on the head; reads no real outcome |
| `outputs/pm1_head_selftest/pm1_head_selftest.json` | their output, including the withdrawal measurement |

## 10. A note the next session needs: how Gate P stands

This audit was written under the session's standing conditional assumption — that the frozen
ESM-480 representation is an adequate protein encoder. **Gate P has not confirmed it.** The
fixed-alpha Gate P run was reclassified by the PI as **INCONCLUSIVE — PROBE CONFOUNDED
(classification B, not C)**, and the probe-fair rerun (Gate P2) also returned **INCONCLUSIVE**,
with the primary partition disagreeing with both stability partitions. The correct statement is
that **the encoder's adequacy is unresolved, not refuted**.

Nothing in this audit depends on the encoder: coverage, replicate spreads, the additive
decomposition and the dataset verdicts are properties of the deposited measurements. What
changes is the standing of a future PM-1 PASS, which is **exploratory only** while the
conditional assumption is unconfirmed. A PM-1 FAIL is unaffected and is not attributable to the
encoder, which is why the protocol forbids changing it in response.

For every Gate P number, `docs/research_reviews/SESSION_HANDOVER.md` **PART A** and
`docs/STAGE1F_B_GATE_P.md` are authoritative — not this file.
