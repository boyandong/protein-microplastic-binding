# Stage 1F-B2 — Gate P2: probe-fair adequacy rerun

> ## PI FINAL REVIEW — GATE P IS CLOSED
>
> ```
> FINAL SCIENTIFIC VERDICT:  GATE P = INCONCLUSIVE       CLOSED
> RESEARCH TREE STATUS:      Protein representation adequacy = UNRESOLVED / PARK
> ```
>
> **Do not run Gate P3. Do not try another probe. Do not change the alpha grid, the scaler,
> the ESM layer, the pooling or the representation in order to obtain PASS. No further
> Protein-representation experiments are authorised at this stage.**
>
> **The allowed conclusion, in full:**
>
> > **"Frozen ESM480 contains real transferable Protein information, but its adequacy
> > relative to simple classical Protein representations remains unresolved."**
>
> **Do NOT write** that ESM is inadequate, that ESM is superior, or that ESM is validated as
> the optimal P encoder. None of the three is supported.
>
> **B3** remains `BLOCKED_EXTERNAL` and is not pursued further on the main line.
>
> **The Gate P apparatus and results are archived unchanged.** This document, the fixed-alpha
> report and both result artifacts stay exactly as they are.
>
> **For the parallel P×M branch:** ESM may continue only under its already predeclared
> conditional assumption — *"Conditional on frozen ESM being an adequate Protein
> representation…"* — and that **does not retroactively make Gate P PASS**.

```
session   PROTEIN-REPRESENTATION-GATE-P-20260921
scope     whether frozen ESM480 is an adequate Protein encoder when every representation
          receives the same bounded, leakage-safe linear-probe selection procedure
verdict   Gate P2 = INCONCLUSIVE        <- FINAL, and CLOSED by PI review
rule      PASS clauses A, B, C, E hold; D fails   |   neither FAIL-R nor FAIL-S triggers
status    Protein representation adequacy = UNRESOLVED / PARK
```

## 0. The verdict, and exactly why it is not PASS

```
PASS A. primary ESM aggregate > nested-permutation null 95th     0.2744 > 0.1418    ✅
PASS B. at least 4/5 primary outer folds with rho > 0            4/5                ✅
PASS C. both stability aggregates > 0                            0.3960, 0.3681     ✅
PASS D. primary paired-bootstrap 95% CI lower bound > -0.05      -0.2605            ❌
PASS E. both stability partitions have D > -0.05                 +0.0183, -0.0073  ✅
                                                                  ALL_HOLD = False
FAIL-R. primary CI upper < -0.05 and >=1 stability D < -0.05     +0.0120 / 0        ✗
FAIL-S. primary aggregate <= null 95th and >=2 partitions <= 0   no / 0 non-positive ✗
```

**One clause fails, and it is the only one: the bootstrap lower bound.** `D = ESM − B2 =
−0.1208` with a 95% percentile interval of **[−0.2605, +0.0120]**. The interval contains
zero, so the frozen non-inferiority rule cannot clear the margin on the lower side.

Two facts point in opposite directions, and the rules are built so that neither decides:

* **Primary partition: ESM is 0.12 behind Classic29**, and the interval leans that way
  (99.2% of the 5000 draws are negative — but the rule reads the interval, not the lean).
* **Both stability partitions do not reproduce it**: D = **+0.0183** (ESM ahead) on
  20240918 and **−0.0073** (dead level) on 20240919. ESM has the *highest* aggregate of the
  three arms on 20240918 (0.3960 vs 0.3777 and 0.3696).

So the primary partition shows ESM behind and the stability partitions do not. That is
exactly the situation the frozen rules leave as INCONCLUSIVE, and no wording is permitted
here to convert it into FAIL. **Gate P2 is not a FAIL.**

## 1. What changed from the fixed-alpha run

Exactly one thing: **alpha is selected by a nested inner CV instead of being pinned at 1.0**,
identically for B1, B2 and B4. Nothing else moved — the outer experiment is inherited byte
for byte and both protocol hashes were verified before the run.

| | fixed-alpha Gate P | Gate P2 |
|---|---|---|
| B1 primary | +0.3746 | +0.3773 |
| B2 primary | +0.3884 | +0.3952 |
| **B4 (ESM) primary** | **+0.1859** | **+0.2744** |
| B4 fold 1 rho | **−0.1886** | **−0.0764** |
| B4 folds beating the mean baseline | 0/5 | 3/5 |
| B4 RMSE primary | 6.7554 | 4.8670 |

The single catastrophically negative fold that dominated the fixed-alpha run is largely
repaired, and ESM's primary aggregate moves from far behind to ~0.12 behind. B1 and B2 barely
move — which is consistent with the PI's diagnosis: the fixed-alpha probe was punishing the
480-dimensional arm specifically, and the arms that never needed the rescaling were barely
touched by either probe.

## 2. Inner split provenance

```
inner folds            4, grouped by homology component, never by protein
units                  the 229 Stage 1 firewall components; a component is never split
population             the OUTER TRAIN only - outer-test proteins are excluded from the
                       inner split entirely, so they cannot reach scaler fitting, alpha
                       selection or tie breaking
balancing              components dealt round-robin by descending member count, so the
                       inner folds are balanced in proteins
seed                   outer_partition_seed * 1000 + outer_fold
identical across arms    yes - the split depends only on the components and the outer fold,
                       so B1, B2 and B4 see the same inner assignment in the same outer fold
tie break              exact-score tie -> the LARGER alpha, compared on the exact float score
eligibility            an inner fold with constant validation predictions is INVALID for that
                       alpha and is recorded; an alpha with fewer than 3 valid inner folds is
                       ineligible and cannot be selected
```

Inner fold sizes per outer fold are recorded per arm in the artifact and are identical across
the three arms, which is the check that the shared-split requirement actually holds.

## 3. Selected alpha — every representation × outer fold × partition

| partition | fold | B1 AAC20 | B2 Classic29 | B4 ESM480 |
|---|---|---|---|---|
| **20240917** (primary) | 0 | 3162.28 | 1000 | 3162.28 |
| | 1 | 316.228 | 100 | 1000 |
| | 2 | 100 | 31.6228 | 3162.28 |
| | 3 | 100 | 100 | 10000 |
| | 4 | 100 | 100 | **0.01** |
| 20240918 | 0 | 10000 | 10000 | 10000 |
| | 1 | 100 | 316.228 | 3162.28 |
| | 2 | 100 | 316.228 | 3162.28 |
| | 3 | 316.228 | 316.228 | 3162.28 |
| | 4 | 10000 | 10000 | 3162.28 |
| 20240919 | 0 | 316.228 | **0.00316228** | 1000 |
| | 1 | 316.228 | 100 | 10000 |
| | 2 | 316.228 | 316.228 | 3162.28 |
| | 3 | 316.228 | 3162.28 | 10000 |
| | 4 | 100 | 316.228 | 3162.28 |

**The selection is heaviest at the top of the grid, and unstable at the edges.** Most folds
choose alpha between 100 and 10,000, which is the expected behaviour for correlated features;
but three folds land at the extremes — B4's fold 4 chose 0.01 (the grid floor) and B2's
20240919 fold 0 chose 0.0032. Extreme selections in both directions from the same recipe
indicate the inner criterion is flat or noisy at this sample size, not that one arm needs a
different penalty.

This is reported as an **observation, not a rule**: the frozen inner CV chose these alphas,
and no clause of the verdict references alpha stability. It is recorded because a future
reader should know the selected penalisation is not sharply identified.

## 4–6. Per-fold rho by arm and partition, aggregates, RMSE

**Primary partition 20240917**

| arm | rho_k by fold | weighted | folds > 0 | RMSE | mean baseline | folds beating it |
|---|---|---|---|---|---|---|
| B1 AAC20 | 0.5804 / −0.0059 / 0.4513 / 0.3670 / 0.4916 | **+0.3773** | 4/5 | 3.8306 | 4.0806 | 4/5 |
| B2 Classic29 | 0.6108 / −0.0135 / 0.4805 / 0.3493 / 0.5459 | **+0.3952** | 4/5 | 3.7873 | 4.0806 | 4/5 |
| B4 ESM480 | 0.4882 / −0.0764 / 0.4398 / 0.4529 / 0.0711 | **+0.2744** | 4/5 | 4.8670 | 4.0806 | **3/5** |

**Stability partition 20240918**

| arm | rho_k by fold | weighted | folds > 0 | RMSE | mean baseline | folds beating it |
|---|---|---|---|---|---|---|
| B1 AAC20 | 0.3616 / 0.3077 / 0.5055 / 0.1667 / 0.5068 | **+0.3696** | 5/5 | 3.8855 | 4.0954 | 5/5 |
| B2 Classic29 | 0.3516 / 0.3616 / 0.5445 / 0.1950 / 0.4364 | **+0.3777** | 5/5 | 3.8878 | 4.0954 | 4/5 |
| B4 ESM480 | 0.4874 / 0.2301 / 0.5439 / 0.1572 / 0.5600 | **+0.3960** | 5/5 | **3.7403** | 4.0954 | **5/5** |

**Stability partition 20240919**

| arm | rho_k by fold | weighted | folds > 0 | RMSE | mean baseline | folds beating it |
|---|---|---|---|---|---|---|
| B1 AAC20 | 0.3143 / 0.4340 / 0.1839 / 0.5771 / 0.4832 | **+0.3982** | 5/5 | 3.7662 | 4.1133 | 5/5 |
| B2 Classic29 | 0.2716 / 0.4912 / 0.1899 / 0.4815 / 0.4449 | **+0.3754** | 5/5 | 3.8300 | 4.1133 | 5/5 |
| B4 ESM480 | 0.3027 / 0.3294 / 0.2290 / 0.5482 / 0.4323 | **+0.3681** | 5/5 | **3.8103** | 4.1133 | **5/5** |

**ESM now beats the training-mean baseline on 13 of its 15 folds**, against 0 of 15 under the
fixed-alpha probe. It still fails on 2 of 5 primary folds, which is where the primary RMSE of
4.867 against a 4.081 baseline comes from.

## 7. The nested permutation null (primary partition, B4, 200 permutations)

The null reruns **the entire nested procedure** — inner alpha selection included — on
training targets permuted within each outer fold's training block. The outer held-out targets
used for scoring are never permuted. The old fixed-alpha null was not reused.

```
observed ESM aggregate        0.2744
null 95th percentile          0.1418
null mean / max               0.0047 / 0.2050
null draws >= observed        0 of 200
empirical p                   (0+1)/(200+1) = 0.00498   <- resolution floor
frozen criterion              observed > 95th percentile   ->  MET
```

The null is centred essentially at zero, as it must be, and no permutation reached the
observed value. **This is the first time the ESM arm has been tested against a null that
carries its own selection procedure**, and it passes it.

The empirical p is the floor of the resolution and is reported for resolution only; the
verdict uses the 95th-percentile criterion, as frozen.

## 8. B4 − B2 paired component bootstrap (B = 5000, component unit, paired within fold)

| partition | D | 95% percentile CI | reads against margin −0.05 |
|---|---|---|---|
| **20240917** (primary) | **−0.1208** | **[−0.2605, +0.0120]** | lower bound fails D; upper bound far from FAIL-R |
| 20240918 | **+0.0183** | [−0.0641, +0.0994] | passes E |
| 20240919 | −0.0073 | [−0.1017, +0.0861] | passes E |

No skipped draws. B4 − B1 for reference: −0.1029 [−0.2418, +0.0298] primary, +0.0264 and
−0.0301 on the stability partitions. B2 − B1: +0.0179 [−0.0159, +0.0522] primary — B1 and B2
remain indistinguishable, on every partition.

## 9. Executable verdict-rule evaluation

See §0. Reproduced from the artifact without interpretation:

```
A = True    B = True    C = True    D = False    E = True    ALL_HOLD = False
FAIL-R: primary_CI_upper_below_margin = False ; stability_below_margin = 0  -> not triggered
FAIL-S: primary_at_or_below_null = False      ; partitions_non_positive = 0 -> not triggered
```

`INCONCLUSIVE` is the only rule-consistent outcome. **No post-hoc definition of "weak",
"stable", "clearly worse" or "approximately equal" was used anywhere in Gate P2** — every
clause is an inequality on a measured quantity against a constant fixed before the run. That
is the specific defect the PI identified in the fixed-alpha verdict, and it is structurally
absent here.

## 10. Ladder interpretation

Primary partition aggregates: **B1 +0.3773, B2 +0.3952, B4 +0.2744**, tolerance 0.05.

```
reading: B1 ~ B2 > ESM        (B1 and B2 comparable; ESM more than the margin below both)
```

Per the frozen ladder that reading is **not** a FAIL trigger — FAIL is decided only by FAIL-R
and FAIL-S, and neither fires. The ladder also states plainly what must be reported alongside:

* B1 ≈ B2 on all three partitions (all B2 − B1 intervals contain zero), so
  **simple amino-acid composition may already contain most usable Protein information**;
* B2, not B1, is the adequacy comparator, so this is not by itself evidence about ESM;
* B3 Ouassil-91 remains **BLOCKED_EXTERNAL**, so nothing here says whether ESM matches or
  beats a mature surface-aware literature representation.

## 11. Can the current ESM be frozen for P×M work?

**Closed by PI review: Gate P is CLOSED at INCONCLUSIVE, and Protein representation adequacy
is UNRESOLVED / PARK.** No further Protein-representation experiments are authorised. The
paragraphs below are the measurement record that led there; they are not a queue.

**Allowed conclusion.** "Frozen ESM480 contains real transferable Protein information, but its
adequacy relative to simple classical Protein representations remains unresolved."

**Established.** The frozen ESM480 carries real, transferable, protein-dependent information
about the published processed amine-response ranking: primary aggregate +0.2744, above a
nested-pipeline permutation null whose 95th percentile is 0.1418, with no permutation out of
200 reaching it; positive on all five folds of both stability partitions; and on 20240918 it
is the best of the three arms (0.3960).

**Not established.** That it is adequately *non-inferior* to Classic29. The primary interval
[−0.2605, +0.0120] reaches below the −0.05 margin, so it crosses both the margin and zero.

**How the parallel P×M branch may proceed.** Only under its already predeclared conditional
assumption — *"Conditional on frozen ESM being an adequate Protein representation…"*. **This
does not retroactively make Gate P PASS**, and a P×M result obtained under it inherits that
conditionality.

**Routes that are now closed.** Resolving the ambiguity by another probe variant, by widening
or shifting the alpha grid, by a different scaler, or by any change to the ESM layer, pooling
or representation in order to obtain PASS. That is the selection the discipline forbids, and
it is explicitly withdrawn from scope.

## 12. Remaining unknowns

Recorded as unknowns, **not** as a work queue: nothing here is authorised for execution.

1. **Why the primary partition and the stability partitions disagree.** ESM is 0.12 behind on
   20240917 and level-to-ahead on the other two. The frozen rules record this and do not
   explain it; no explanation is invented here.
2. **Whether the primary deficit is a fold effect.** ESM's primary folds 1 and 4 are its two
   weak folds (−0.0764, 0.0711); B2's fold 1 is weak too (−0.0135) but its fold 4 is strong
   (0.5459), so the pattern is not symmetric. Not investigated further — any follow-up on fold
   membership is a new design and needs its own freeze.
3. **The selected penalisation is not sharply identified** (§3).
4. **B3 is still unrun**, so the mature surface-aware rung of the ladder is still missing. It
   remains `BLOCKED_EXTERNAL` and is not pursued on the main line.
5. **Alpha selection required a selection step that the fixed-alpha protocol did not have.**
   The nested null now covers it, but the two Gate P runs are not directly comparable — they
   answer different questions and neither supersedes the other's numbers.
6. **Stage 1E is untouched.** The amine result remains entangled with the published matrix's
   low-mode / missing-value structure. Nothing here is a claim about biological mechanism.

## 13. Confirmation: nothing about the representation or architecture changed

| prohibition | held |
|---|---|
| changing the ESM layer | ✅ none |
| changing the pooling | ✅ none — mean pooling as frozen |
| fine-tuning | ✅ none |
| ProtT5 / ESM3 | ✅ none |
| nonlinear probe / MLP / RF / XGBoost / SVM | ✅ none — closed-form ridge only |
| feature selection | ✅ none |
| changing the alpha grid after seeing results | ✅ none — the 17-point grid was frozen in the mandate |
| changing the margin after seeing results | ✅ none — 0.05 frozen in the mandate |
| changing the inner folds | ✅ none — 4 folds, component-grouped, seeded from the outer partition |
| a representation-specific alpha grid | ✅ none — one grid, applied to all three arms |
| any additional hyper-parameter | ✅ none — alpha is the only selected quantity anywhere |
| carboxyl rescue | ✅ none |
| B3 substitution | ✅ none |
| **deep-learning training** | ✅ **none** — B4 is a frozen forward pass over a cached checkpoint; the only parameter fitted anywhere is the ridge alpha, by inner CV, identically for every arm. Nothing ran on a GPU. |

The three representation fingerprints were re-checked against the Stage 1F-A freeze before
the run: `0000961d9d142f982f2412e7`, `dc8646e0df3d610786fa1ef0`, `7291b0b8f8b44ddb93b53a0a` —
all MATCH. Both protocol hashes matched the freeze.

**The fixed-alpha Gate P run is archived unchanged** under `outputs/stage1f/gate_p/` and
`docs/STAGE1F_B_GATE_P.md`. It is not an arm in Gate P2, it did not determine this verdict, and
it was neither deleted nor rewritten. Its historical unscaled alpha = 1 diagnostic remains on
record as the evidence that produced the `PROBE CONFOUNDED` classification.

## 14. Where the numbers live

| artifact | content |
|---|---|
| `outputs/stage1f/gate_p2/gate_p2_results.json` | every figure here: apparatus checks, inner split provenance, the full 17-alpha inner score table per arm per fold, per-fold rho and RMSE, nine bootstrap comparisons, the 200 permutation aggregates with the alphas each draw selected, the rule evaluation |
| `outputs/stage1f/gate_p2_console.txt` | the raw console of the run |
| `tools/stage1f_gate_p2.py` | the harness; `--preflight` verifies and runs nothing |
| `outputs/stage1f/gate_p/gate_p_results.json` | the archived fixed-alpha run, untouched |

```powershell
python tools/stage1f_gate_p2.py --preflight   # apparatus only, no experiment
python tools/stage1f_gate_p2.py               # the frozen run, ~32 min (the nested null dominates)
```

Deterministic: the bootstrap and permutation seeds are both 20240917, the outer partitions are
functions of the frozen seeds, the inner splits are functions of the outer fold, and the arms
are rebuilt from their frozen definitions and fingerprinted before use.
