# Stage 1 — PS100 serum corona surface-response: results

```
session   MORINGA-STAGE1-PS-SURFACE-RESPONSE
config    config/stage1_protocol.json
sha256    24761df2160ebdd1aa57ba12aa490365ca4c36278a5320c21e8b281aa3bacfc6
commit    a0e9edbe6662c1d0ad69bcc11a169b69860935b4   (tree clean at run time)
run       outputs/stage1/stage1_results.json
sha256    176f606e52da755e1b451818a2b634ff931646452a0a2a75e745eda4f1c57d2a
```

**Apparatus: 10/10 preregistered checks PASS.** The result is therefore VALID and is reported
as-is. No seed, split, alpha, contrast, metric, permutation procedure, eligibility rule or
homology threshold was changed before, during or after the run, and no additional module was
introduced in response to the outcome.

The two contrasts were evaluated **separately**, each with its own ridge head fitted per fold
and its own permutation null. They are not pooled, and pooling them would have been invalid
rather than merely conservative: the same 271 proteins carry both targets, so a model trained
on concatenated rows would see each protein twice with two different labels.

---

## 1. Amine vs neutral (`delta_plus_amine`) — signal

| quantity | value |
|---|---|
| proteins / predictions | 271 |
| per-fold ρ_k | **+0.4923, −0.0683, +0.3113, +0.4712, +0.3449** |
| **pre-declared weighted aggregate** | **+0.3104** |
| unweighted mean ρ | +0.3103 |
| per-fold spread (sd) | 0.2256 |
| permutation null | mean −0.0012, sd 0.0544, 95th percentile **0.0840**, max 0.1373 (200 draws) |
| null values ≥ observed | **0 / 200** |
| empirical p | **0.00498** = (0+1)/(200+1), the standard finite-permutation correction. **Never report this as p = 0** |
| Bonferroni across the 2-hypothesis family | **p_adj ≈ 0.00995** — does not change the verdict |
| exceeds null 95th percentile | **YES** |
| RMSE vs mean baseline | 3.9844 vs 4.0290 — **1.1% aggregate improvement, but only 3 of 5 folds beat the baseline** |
| positive folds | 4 / 5 |
| carried by one fold | **NO** (largest fold share 0.32 of the total) |

**Across independent fold partitions**, holding the components and the head fixed and changing
only the component-to-fold assignment:

| partition seed | aggregate | per-fold ρ | positive folds |
|---|---|---|---|
| 20240917 (primary) | **+0.3104** | +0.492, −0.068, +0.311, +0.471, +0.345 | 4 / 5 |
| 20240918 | **+0.2983** | +0.349, +0.217, +0.329, +0.119, +0.475 | **5 / 5** |
| 20240919 | **+0.3363** | +0.314, +0.336, +0.280, +0.482, +0.269 | **5 / 5** |

Range +0.2983 … +0.3363, **all the same sign**. Two of the three partitions are positive in
every fold. The one negative fold (−0.068) appears only in the primary partition; under the
other two the same proteins split favourably.

### Against the pre-registered success criteria

| criterion | verdict |
|---|---|
| aggregated fold statistic exceeds the 95th percentile of the pre-fixed permutation null | **met** — 0.3104 vs 0.0840 |
| ρ_k direction stable, not carried by a single fold | **met** — 4/5 positive, and 5/5 under two other partitions; no single fold dominates |
| survives the pre-declared homology split | **met** — this *is* the pre-declared split, max cross-fold S_short 0.253 < 0.30 |

One caveat that is part of the criterion set rather than an objection to it: with 0 of 200
permutations at or above the observed statistic, the correct finite-permutation estimate is
**p = (0+1)/(200+1) ≈ 0.00498**, not p = 0. Bonferroni across the two contrasts gives
**p_adj ≈ 0.00995**, which does not change the verdict. The full 200-draw null is reported so
the bound is auditable.

**This is internal replication evidence, not prospective preregistration.** The permutation
count and the partition seed list were declared *after* the frozen config was found to omit
them and *before* any evaluation — the handling is documented and hashed, but a paper must not
present it as a clean externally pre-registered confirmation.

## 2. Carboxyl vs neutral (`delta_minus_carboxyl`) — null

| quantity | value |
|---|---|
| proteins / predictions | 271 |
| per-fold ρ_k | **+0.1033, +0.1036, −0.2603, +0.0425, +0.0291** |
| **pre-declared weighted aggregate** | **+0.0037** |
| unweighted mean ρ | +0.0036 |
| per-fold spread (sd) | 0.1515 |
| permutation null | mean −0.0017, sd 0.0638, 95th percentile **0.1038**, max 0.1684 (200 draws) |
| null values ≥ observed | **96 / 200** |
| empirical p | **0.483** = (96+1)/(200+1) |
| exceeds null 95th percentile | **NO** |
| RMSE vs mean baseline | 1.7674 vs 1.6077 — **0 of 5 folds beat the baseline** |
| positive folds | 4 / 5 |
| carried by one fold | **YES** |

**Across independent fold partitions:**

| partition seed | aggregate | per-fold ρ | positive folds |
|---|---|---|---|
| 20240917 (primary) | **+0.0037** | +0.103, +0.104, −0.260, +0.043, +0.029 | 4 / 5 |
| 20240918 | **−0.0481** | +0.033, +0.207, +0.043, −0.342, −0.183 | 3 / 5 |
| 20240919 | **−0.0605** | −0.054, −0.083, −0.026, +0.001, −0.140 | 1 / 5 |

Range −0.0605 … +0.0037, **sign not stable**. The aggregate crosses zero between partitions,
which is what a null looks like when the partition changes.

### Against the pre-registered success criteria

| criterion | verdict |
|---|---|
| exceeds the 95th percentile of the permutation null | **not met** — 0.0037 vs 0.1038; the observed value sits at the 48th percentile of the null |
| direction stable, not carried by a single fold | **not met** — the largest fold contributes 260% of the total; positive-fold count swings 4 → 3 → 1 across partitions |
| survives the pre-declared homology split | not reached; the first two conditions already fail |

The "4/5 positive folds" is worth reading carefully: it is a sign count over folds whose
magnitudes are near zero, and it does not survive a change of partition. It is not evidence.

---

## 3. Apparatus, as executed

| item | value |
|---|---|
| config sha256 | `24761df2…bacfc6` — matches the frozen value |
| commit | `a0e9edb`, tree clean at run time |
| firewall | `psbinder.homology_firewall` stage0.6 |
| aligner | parasail 1.3.4 `sw_stats_striped_16`, exact |
| matrix / gap | `matrix_create('ARNDCQEGHILKMFPSTWYV', match=+1, mismatch=−1)`; gap_open = 1, gap_extend = 1, **linear** gap model |
| max cross-fold S_short | 0.253 < 0.30 |
| similarity edges | 51 of 36,585 pairs |
| components | 229 |
| fold sizes | 54 / 54 / 54 / 54 / 55 |
| components spanning a fold | 0 |
| representation | `facebook/esm2_t12_35M_UR50D`, frozen, 480-d, 271 proteins |
| embedding matrix fingerprint | `7291b0b8f8b44ddb93b53a0a` |
| fold-assignment fingerprint | `e37c7219644c0f722e09fe85` |
| component-assignment fingerprint | `c94b87cf16af10a6eb91994e` |
| head | closed-form ridge, alpha = 1.0, unpenalised intercept |
| excluded protein groups | 3 unresolvable, 6 multi-accession (of 280) |
| deep-learning training | none — ESM was used through the inference-only worker (`model.eval()`, `torch.no_grad()`), with no optimizer, no backward pass and no checkpoint change |

Legacy `datasplits.sequence_clusters` was not called: the folds are re-derived from the
recorded exact alignments plus `psbinder.homology_firewall`, and the `S_short >= 0.30` rule.
A reconstruction check confirmed no fold spans a component.

## 4. Leakage and sanity controls

| control | verdict |
|---|---|
| no component spans a fold (firewall invariant) | **held** |
| no fold spans a component (reconstructed) | **held** |
| max cross-fold S_short < 0.30 | **held** — 0.253 |
| firewall regression controls | **5/5 passed** |
| permutation null centred at zero | mean −0.0012 and −0.0017 |
| permutation null spread matches theory | **verified independently** — simulating the null under the actual fold sizes (54/54/54/54/55) gives mean −0.0001, sd **0.0656**; the theoretical 1/√(n−1) for n = 271 is 0.0609. Both contrasts' reported sds (0.0544, 0.0638) are consistent with that within 200-draw Monte Carlo error. Because ρ is rank-based, the null distribution depends only on the fold sizes, not on the predictions, so a simulation with random predictions is the right check |
| train-mean baseline computed from training folds only | yes — each fold's baseline is its own training mean |
| the mean baseline ranks nothing, so its ρ is undefined | yes — it is scored on RMSE only, per the frozen protocol |

## 5. Stage 0 development observations are not Stage 1 evidence

The values **+0.356** (`Δ+`) and **+0.032** (`Δ−`) recorded during Stage 0 apparatus
verification are **EXPLORATORY / DEVELOPMENT OBSERVATION** and are **not Stage 1 evidence**.

They must not be pooled with, compared against, or used to interpret the numbers above,
for two independent reasons:

1. They were measured on a **different and defective split** — `datasplits.sequence_clusters`
   with the 3-mer prefilter and length guard that admitted an 89%-identical pair across folds
   (finding S1), at a declared 70% threshold that was not delivered.
2. They used a **different statistic** — a fold-standardised pooled ρ — where Stage 1's
   pre-registered primary endpoint is the within-fold ρ_k with a test-size-weighted
   aggregate.

Any resemblance between the two sets of numbers is coincidental and carries no evidential
weight. No code path in `tools/stage1_run.py` reads them.

## 6. What this does and does not establish

**Establishes.** On the frozen split, with the frozen representation and head, the frozen
protein representation ranks held-out proteins by their **amine-vs-neutral** surface response
better than a label permutation, and better than chance by the pre-registered criterion. The
aggregate is stable in sign across three independent fold partitions and is not carried by a
single fold.

**Does not establish.**

* **The carboxyl contrast is a null.** Its aggregate is +0.0037 against a null 95th percentile
  of 0.1038, 96 of 200 permutations match or exceed it, and its sign flips between partitions.
  Nothing here supports a carboxyl effect.
* **No mechanism.** `Δ` is not a charge effect: amine and carboxyl modification change surface
  chemistry as well as electrostatics, so the contrast must not be reported as one.
* **No biological abundance claim.** The published matrix contains unrecoverable Perseus
  downshift-normal imputation, so this concerns **that processed signal**, not precise
  biological abundance change.
* **No claim beyond the firewall.** The correct claim is "generalisation beyond 30%
  short-normalised sequence identity", not "no homologues".
* **No RMSE skill on either contrast.** The amine arm improves aggregate RMSE by **1.1%**
  with only **3 of 5** folds beating the baseline — a very weak and unstable absolute-error
  improvement. Carboxyl is 0 of 5. The primary endpoint is a ranking statistic, and the error
  metric does not support an accuracy claim on either contrast.
* **Ranking information, not calibrated amplitude.** The correct summary is: the amine
  contrast carries clear **ranking** signal and no convincing **absolute-amplitude** predictive
  accuracy. These are different claims and must not be conflated.
* **No comparison between the two contrasts as a contrast.** They were evaluated separately
  by design; the difference between +0.3104 and +0.0037 was not tested and no test of it is
  pre-registered.

## 7. Per instruction: no next step is chosen here

The raw results above are returned without deciding any subsequent architecture. No
mechanistic expert, material descriptor, analog layer or alternative backbone was introduced,
and the outcome was not used to revise the protocol.
