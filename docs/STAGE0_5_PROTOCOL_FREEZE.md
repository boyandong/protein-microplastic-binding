# Stage 0.5 — protocol freeze

```
session   MORINGA-STAGE0.5-20260917-PROTOCOL-FREEZE
scope     fix scientific-protocol defects and freeze Stage 1. No Stage 1 result was run.
status    protocol frozen in code; ONE BLOCKING HOMOLOGY DEFECT prevents freezing the split
```

Stage 0.5 changed **WHAT is studied and what counts as success**. It ran no model, read no
contrast label for any choice, and produced no performance figure. The eight directives are
implemented; one of them exposed a defect that blocks the Stage 1 split, and Stage 1 is
therefore **not frozen**.

## Confirmation: no Stage 1 performance experiment was run

Stated plainly, because it is the point of the exercise:

* no model was trained, no prediction was produced, no contrast label was read by any audit;
* `tools/stage1_protocol.py` reads only sequences, accession lists and fasta headers, and
  records `"label_blind": true` in its own output;
* `config/stage1_protocol.json` was written once and then **deleted**, because it was written
  before the homology guard existed. It is not present and must not be re-created until the
  blocking defect is fixed.

The only performance figures anywhere in this work are the Stage 0 apparatus numbers, which
are recorded as EXPLORATORY below and are barred from every protocol choice.

## D gate status

**PASS** — 8 verifications, 0 findings. `E,T,S,P,B,L` also PASS, unchanged.

Gate D previously failed on the endpoint-vocabulary defect. It now passes, and the gate
asserts more than it did: that a `DatasetSample` is constructible from the card's
`(endpoint, estimand)` pair, and that the strict analog criterion admits a contrast only
against another contrast while still matching legacy absolute-level records to each other.

## The eight directives

### 1. Endpoint ontology — DONE

`endpoint = corona_enrichment`, `estimand = surface_response_contrast`. Neither collapse was
taken: a separate endpoint would claim a different physical phenomenon, an alias would let
absolute-level corona records be retrieved as analogs of a contrast.

| file | change |
|---|---|
| `src/psbinder/registry.py` | added `ESTIMANDS`, an `estimand` field on `DatasetSample` validated in `__post_init__`; added `corona_enrichment` to `ENDPOINTS` as the canonical spelling, with `corona_abundance` retained as the legacy one |
| `src/psbinder/analog.py` | added `CANONICAL_ESTIMAND`, `canonical_estimand`, `same_estimand`, and `same_target` (endpoint **and** estimand); `AnalogCase` gained `target_match`, which is what now admits a case — `endpoint_match` alone is no longer sufficient. `assess()` takes `query_estimand` |
| `src/psbinder/pscorona.py` | card now declares the pair; `validate_card` rejects a demoted endpoint, a missing estimand and a stray `is_imputed` field |

No new Analog model was written. `same_endpoint` is unchanged for callers that legitimately
compare phenomena; it is simply no longer the gate.

### 2. Contrast sign — DONE

Frozen in `pscorona.registered_contrast_delta`:

```
Delta = mean(log2 LFQ | modified) - mean(log2 LFQ | neutral)
```

Positive means relatively more abundant in the modified corona. `CoronaContrast` now carries
`registered_delta` alongside the loader's own `delta = mean(a) - mean(b)`, and gate D asserts
the relation `registered_delta == -delta` on **all 840 contrast rows**.

Toy-value regression tests (neutral=10, modified=12 → **+2**; 12 → 10 → **−2**; equal → 0)
plus the geometric-mean identity. A test also asserts the anticorrelation is invisible to
ρ, which is why arithmetic is the only defence.

### 3. Imputation semantics — DONE, withdrawn

The 45.8% "definitely imputed" claim is **withdrawn**. `_imputation_probability` became
`_low_mode_probability`, documented as *not* an imputation probability. Cell-level state is
`unknown` everywhere; no `is_imputed` field exists, and `validate_card` fails if one appears.

* `reliability` → `low_mode_weight`; `high_confidence` → `all_replicates_above_low_mode`.
  The arithmetic is unchanged, so the provenance record's published numbers still reproduce.
* The card records the published matrix as containing **unrecoverable Perseus downshift-normal
  imputation**, with the consequence stated: a positive Stage 1 result concerns *this
  processed signal*, not precise biological abundance change.
* Primary Stage 1 uses the published matrix in full. The low-mode indicator is a sensitivity
  diagnostic and must never filter the primary analysis — asserted by test.

### 4. Protein-group identity — DONE

New module `src/psbinder/pscorona_identity.py`. A contaminant accession is never a
representative; a group is included only if it resolves to exactly one sequence identity;
multi-accession groups are never resolved by position; eligibility never consults an outcome.

Applied to the source: **271 of 280 groups eligible**, 9 excluded —

| outcome | count |
|---|---|
| included (single sequence) | 271 |
| multi-accession, distinct sequences | 6 |
| no resolvable sequence | 3 |

Excluded groups are written with accessions, contaminants, species tags and reasons to
`outputs/stage1/identity_report.json`.

### 5. Split feasibility audit — DONE, and it found the blocker

Label-blind. 271 eligible proteins; species 201 Bovine / 70 Porcine.

| threshold | clusters | fold sizes | measured cross-fold identity |
|---|---|---|---|
| 70% | 245 | 55/54/54/54/54 | **0.8943** |
| 50% | 242 | 54/55/54/54/54 | **0.8943** |
| 30% | 242 | 54/55/54/54/54 | **0.8943** |

50% and 30% produce identical partitions, so lowering the threshold below 50% does nothing on
this set — it is a sparse-homology set, not a graded one.

### 6. Evaluation semantics — DONE

New module `src/psbinder/stage1_evaluation.py`:

* primary = `rho_k = spearman(y_test_k, yhat_test_k)`, one per fold;
* summary = pre-declared test-size-weighted mean, with **every** `rho_k` reported, plus spread;
* **no** pooled concatenation endpoint exists in the module, and a test asserts no helper
  containing "pooled" or "concatenat" can be added back;
* a constant arm's ρ is `None`, never `0.0`;
* the training mean is the baseline for **RMSE**, with skill reported per fold;
* the rank null is a label permutation aggregated the same way, compared at its 95th
  percentile;
* `stability()` reports positive-fold count, spread and whether one fold carries the result.

21 tests, including agreement with `scipy.stats.spearmanr` on random and tied input.

### 7. Result-peeking record — DONE

Recorded in the frozen protocol under `result_peeking_record`, status **EXPLORATORY /
DEVELOPMENT OBSERVATION — NOT Stage 1 evidence**:

```
Delta+ (amine)     fold-standardised rank correlation  ~ +0.356
Delta- (carboxyl)  fold-standardised rank correlation  ~ +0.032
seed 20240917 fold partition
```

Prohibited uses are listed explicitly: choosing a success threshold, choosing the split
identity threshold, choosing alpha, choosing repeats or seeds, dropping or keeping a contrast,
or describing either number as Stage 1 evidence. The permitted use is a hypothesis to test.
Stage 1 is repositioned as an **internal replication / robustness test**, not a blind
confirmatory experiment, and must use seeds that did not produce those numbers.

### 8. Stage 1 config — WRITTEN, THEN WITHDRAWN

The protocol definition is complete in `tools/stage1_protocol.py` (dataset, label definition,
protein-group policy, representation, head, evaluation, permutation procedure, success
criteria, out-of-scope list). `config/stage1_protocol.json` was generated and has been
**deleted**, because it was written before the homology guard existed and would have frozen a
split that does not hold. The tool now refuses to write it while the defect stands.

## BLOCKING DEFECT — finding S1: the homology control does not hold

**The split does not deliver the separation it declares.** The declared threshold is 30%;
a cross-fold pair was measured at **89% identity over 79% coverage**.

```
F1MLW7 (139 aa)  vs  F1MLW8 (233 aa)   local alignment identity 0.8943, coverage 0.7914
```

Two causes, both in `datasplits.sequence_clusters`, both calibrated on peptides and both too
aggressive at whole-protein scale:

1. **The 3-mer Jaccard prefilter (0.20).** Over the 271 proteins it admits **63 of ~15,000**
   length-eligible pairs — 0.42%. `tools/calibrate_sequence_prefilter.py` measures the
   distribution: median Jaccard 0.041, and a pair measured at 49% local identity has Jaccard
   0.33. The bound behind the constant is real but far too weak to justify 0.20, so the
   threshold mostly measures how much 3-mer vocabulary two proteins share by chance.
2. **The length guard.** `|len(a) - len(b)| <= max(4, 0.5 * len(a))` rejects a 139-residue
   protein against a 233-residue one *before any alignment*. A fragment covering half of a
   longer protein at high identity is exactly the partial-homology case a homology control
   exists to catch.

### Why the obvious fix is not shipped

Lowering the prefilter to the calibrated 0.02 retains 90% of pairs — about **13,000
alignments**. `protein_retrieval.local_align` is a pure-Python Smith–Waterman with
list-of-lists costing ~65 ms on a median protein pair and **~17 s** on the longest, so the
splitter does not finish. Measured directly: with 0.02 the clustering did not complete in
over nine minutes for a single threshold.

I reverted both constants and **did not ship the fix**. Shipping a validated-in-principle but
unvalidated-on-the-real-set change would trade a measured defect for an unmeasured one, and
the Stage 0.5 mandate is to remove uncertainty, not relocate it. The memoisation added to
`sequence_clusters` (`_cached_local_align`) is kept: it is a strict improvement and a
prerequisite for ever lowering the constant.

Both defects are pinned by tests that assert the **current, defective** behaviour, so they
cannot be forgotten or silently changed.

### What this means for the branch

A Stage 1 run on the current split would be reported as transfer to unseen proteins while some
held-out proteins have 89%-identical homologues in training. That is precisely the claim the
branch exists to test, so **the result would be uninterpretable in the direction that
matters**. This is the `homology transfer` explanation the PI listed as not yet excluded — and
Stage 0.5 shows it is live.

The prerequisite is a faster alignment: vectorised or banded Smith–Waterman, or an external
implementation, target well under 1 ms per median pair. Then lower the constant, apply the
coverage criterion to the aligned window, re-run the audit, and confirm the measured
cross-fold identity falls below the declared threshold before freezing.

## Files

| path | what |
|---|---|
| `src/psbinder/pscorona_identity.py` | new — protein-group identity policy |
| `src/psbinder/stage1_evaluation.py` | new — frozen evaluation semantics |
| `tools/stage1_protocol.py` | new — identity policy, feasibility audit, protocol freeze, homology guard |
| `tools/calibrate_sequence_prefilter.py` | new — prefilter and length-guard characterization |
| `docs/PROCESS_HYGIENE.md` | new — permanent process-termination rule |
| `outputs/stage1/identity_report.json` | 271 included, 9 excluded with reasons |
| `outputs/stage1/split_feasibility.json` | the label-blind audit |
| `outputs/stage1/prefilter_calibration.json` | the Jaccard distribution and the 89% pair |
| `config/stage1_protocol.json` | **deleted** — must not exist while S1 stands |

## Remaining unknowns

| # | unknown | why it matters |
|---|---|---|
| U1 | the true cross-fold nearest-neighbour identity | the sweep is bounded by a k-mer candidate search, so 0.8943 is an upper bound from a stated search width, not an exhaustive maximum. The true value could be higher. |
| U2 | how many pairs the guard and prefilter wrongly rejected | 63 alignments were performed out of ~15,000 eligible pairs. The defect is proven; its magnitude is not measured. |
| U3 | whether 30% is meaningfully stricter than 50% here | the partitions are identical, so the "strictest viable threshold" language is misleading on this set. |
| U4 | whether fragment-to-full homolog pairs matter for Stage 1 | F1MLW7/F1MLW8 is one instance. Its consequence for a held-out metric is unmeasured because measuring it needs the fixed split. |
| U5 | whether the imputation artifact can be bounded | no pre-imputation mask exists; the positive-control dataset that would quantify it has not been obtained. |
| U6 | the meaningful-effect threshold | deliberately not set. The PI's three pre-declared conditions (exceeds permutation null, fold direction stable, survives the pre-declared split) are implemented, but no numeric ρ threshold is invented. |

## What Stage 0.5 does not establish

* **Nothing about protein representation.** No effect is claimed in either direction.
* **No Stage 1 result exists.** The config does not exist either.
* **The split is not fixed.** S1 blocks freezing; the current `sequence_clusters` settings are
  documented as defective rather than corrected.
* **The 30% choice is not validated.** It was selected by a procedure that assumed the
  measured cross-fold identity would respect the threshold. It does not.
