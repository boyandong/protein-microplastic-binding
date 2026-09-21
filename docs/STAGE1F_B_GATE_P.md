# Stage 1F-B — Gate P: Protein Representation Adequacy Test

> ## PI REVIEW — this run is SUPERSEDED as a verdict
>
> **The PI's review of the completed fixed-alpha run:**
>
> ```
> GATE P = INCONCLUSIVE — PROBE CONFOUNDED
> classification: B — experimental-design / diagnostic failure
>                 NOT C — ESM architecture failure
> ```
>
> **Do NOT record the scientific conclusion that ESM is inadequate.** The same frozen ESM480
> matrix gives 0.3104 / 0.2983 / 0.3363 under the unscaled historical probe — essentially
> indistinguishable from B1/B2 under that same diagnostic — and falls to
> 0.1859 / 0.1664 / 0.2768 once train-fold StandardScaler is inserted ahead of a ridge penalty
> still fixed at 1.0. The run therefore measured
> **representation × preprocessing × fixed-regularisation compatibility**, which does not
> isolate representation quality.
>
> Everything below is preserved **verbatim and unchanged** as the record of what that run
> measured, because it is the evidence that produced the `PROBE CONFOUNDED` classification.
> It must not be deleted and must not be rewritten.
>
> **The FAIL verdict stated in §6 and §11 below is withdrawn as a scientific conclusion and
> replaced by the PI's INCONCLUSIVE.** Read it as: *the fixed-alpha probe returns FAIL for the
> ESM arm* — a fact about the probe, not about the representation.
>
> The probe-fair confirmatory rerun is `docs/STAGE1F_B2_GATE_P2.md`; it selects alpha by a
> nested inner CV identically for every arm, and it returns **INCONCLUSIVE** on its own frozen
> rules. The historical unscaled alpha = 1 diagnostic in §7 below remains on record.
>
> ## PI FINAL REVIEW — GATE P IS CLOSED
>
> ```
> FINAL SCIENTIFIC VERDICT:  GATE P = INCONCLUSIVE       CLOSED
> RESEARCH TREE STATUS:      Protein representation adequacy = UNRESOLVED / PARK
> ```
>
> **Do not run Gate P3. Do not try another probe. Do not change the alpha grid, the scaler,
> the ESM layer, the pooling or the representation in order to obtain PASS. No further
> Protein-representation experiments are authorised at this stage.** The apparatus and results
> in this document and in `docs/STAGE1F_B2_GATE_P2.md` are archived unchanged.
>
> **Allowed conclusion:** *"Frozen ESM480 contains real transferable Protein information, but
> its adequacy relative to simple classical Protein representations remains unresolved."*
> **Do not write** that ESM is inadequate, that ESM is superior, or that ESM is validated as
> the optimal P encoder.
>
> **B3** remains `BLOCKED_EXTERNAL`, not pursued on the main line. The parallel P×M branch may
> continue with ESM only under its predeclared conditional assumption, which does not
> retroactively make Gate P PASS.

```
session   PROTEIN-REPRESENTATION-GATE-P-20260921
scope     whether the frozen ESM-2 representation is adequate as the Protein encoder
          for the downstream P x M branch
verdict   AS RECORDED BY THIS RUN:  Gate P = FAIL  (P-FAIL, PI decision rule 4)
          PI REVIEW:                Gate P = INCONCLUSIVE — PROBE CONFOUNDED
          PI FINAL:                 GATE P = INCONCLUSIVE, CLOSED   <- governing
status    Protein representation adequacy = UNRESOLVED / PARK
not asked whether ESM is superior to every mature protein representation; B3 Ouassil-91
          is BLOCKED_EXTERNAL and that comparison was not run
```

The one sentence that matters:

> **Under the frozen probe, the frozen ESM-480 representation is not an adequate default
> Protein encoder: Classic29 — 29 sequence-only physicochemical descriptors — carries a
> stable, clearly larger share of the published amine-response signal on all three frozen
> partitions, while the ESM arm fails to beat a constant training-mean predictor on every
> one of the 15 held-out folds.**

Followed immediately by the qualification that governs how that sentence may be used:

> **The inadequacy is a property of the pair (representation, frozen probe), and the
> diagnostic in §7 shows the probe is where the damage is.** Scored with the unscaled
> closed-form ridge Stage 1 used, the same three matrices are indistinguishable
> (B4 0.3104 / B2 0.3170 / B1 0.3133). The frozen probe is the Stage 1F-A frozen
> StandardScaler → Ridge(alpha = 1.0), which the PI may not re-open without a new freeze.

---

## 1. What was run

The PI authorised `Stage 1F-B-lite` after declaring B3 `BLOCKED_EXTERNAL`, so the runnable
ladder is B1 → B2 → B4:

| arm | representation | shape | fingerprint | matches the freeze |
|---|---|---|---|---|
| B1 | AAC20 — 20 amino-acid fractions | (271, 20) | `0000961d9d142f982f2412e7` | ✅ |
| B2 | Classic29 — AAC20 + 9 whole-protein descriptors, BioPython 1.88 | (271, 29) | `dc8646e0df3d610786fa1ef0` | ✅ |
| B3 | Ouassil-91 — literature surface/structure representation | — | — | **BLOCKED_EXTERNAL** |
| B4 | Frozen ESM-2 480, `facebook/esm2_t12_35M_UR50D`, mean pooling | (271, 480) | `7291b0b8f8b44ddb93b53a0a` | ✅ |

All three matrices are **bit-identical to the Stage 1F-A freeze** and were checked before
the run, not assumed.

Frozen protocol, inherited verbatim and verified by hash before any number was produced:

```
config/stage1f_protocol.json   563732aca84e138202e00af37d5911d2c4215c30f3b9ce9e0fdca4677674213c
config/stage1_protocol.json    24761df2160ebdd1aa57ba12aa490365ca4c36278a5320c21e8b281aa3bacfc6
population                     271 eligible protein groups, sorted(group_id)
split                          Stage 1 homology-firewall components, 30% short-normalised
                               identity, 229 components, folds assigned BY COMPONENT
partitions                     20240917 (primary), 20240918, 20240919 (stability)
probe                          StandardScaler(fit on the training fold only) -> Ridge(alpha = 1.0)
metric                         within-fold Spearman rho_k; aggregate sum_k n_k rho_k / sum_k n_k
secondary                      RMSE against the training-mean baseline
comparison                     paired homology-component bootstrap, B = 5000, percentile 95% CI
```

### 1.1 Apparatus checks, all PASS before the run

| check | result |
|---|---|
| protocol hashes match the freeze | ✅ both |
| 271 eligible proteins, `sorted(group_id)`, A0A0A0MP92 … Q9TTJ5 | ✅ |
| 229 components from 51 edges at S_short ≥ 0.30 over 36,585 pairs | ✅ |
| no pair at or above the threshold lies outside one component | ✅ |
| every partition: 0 components spanning folds, fold sizes 54/54/54/54/55 | ✅ |
| max cross-fold S_short below 0.30 | 0.2530 / 0.2929 / 0.2530 |
| representation fingerprints equal the Stage 1F-A records | ✅ all three |
| every protein has the frozen label | ✅ 271 |

**One correction to the apparatus, made and recorded rather than hidden.** The first
version of the cross-fold check measured the maximum S_short over *all* 36,585 pairs and
reported 0.9958, which would have read as a firewall violation. That is the wrong test:
two proteins inside one component are expected to be highly similar, and the firewall's
invariant is about pairs in *different* folds. The check now measures exactly that, and it
also counts offending pairs rather than all cross-fold pairs. The corrected values are in
the table above. No measurement was taken before the apparatus verified.

---

## 2. B1 AAC20 — per-fold rho, aggregate, RMSE

| partition | rho_k by fold | weighted aggregate | folds > 0 | RMSE | mean baseline | folds beating it |
|---|---|---|---|---|---|---|
| **20240917** (primary) | 0.5851, 0.0404, 0.4571, 0.3513, 0.4380 | **+0.3746** | 5/5 | 3.8669 | 4.0806 | 4/5 |
| 20240918 | 0.4411, 0.2837, 0.4728, 0.1859, 0.4603 | **+0.3690** | 5/5 | 3.8206 | 4.0954 | 4/5 |
| 20240919 | 0.2856, 0.4397, 0.1260, 0.4791, 0.4898 | **+0.3637** | 5/5 | 3.8367 | 4.1133 | 5/5 |

Largest single fold's share of the weighted sum: 0.3113 / 0.2553 / 0.2683 — no fold
carries the result in any partition.

## 3. B2 Classic29 — per-fold rho, aggregate, RMSE

| partition | rho_k by fold | weighted aggregate | folds > 0 | RMSE | mean baseline | folds beating it |
|---|---|---|---|---|---|---|
| **20240917** (primary) | 0.5572, 0.0585, 0.4869, 0.3267, 0.5102 | **+0.3884** | 5/5 | 3.8091 | 4.0806 | 4/5 |
| 20240918 | 0.3659, 0.3101, 0.4938, 0.2128, 0.4744 | **+0.3714** | 5/5 | 3.8160 | 4.0954 | 4/5 |
| 20240919 | 0.2935, 0.4686, 0.1240, 0.4782, 0.4536 | **+0.3633** | 5/5 | 3.7860 | 4.1133 | 5/5 |

Largest single fold's share: 0.2859 / 0.2650 / 0.2622.

## 4. B4 Frozen ESM-480 — per-fold rho, aggregate, RMSE

| partition | rho_k by fold | weighted aggregate | folds > 0 | RMSE | mean baseline | folds beating it |
|---|---|---|---|---|---|---|
| **20240917** (primary) | 0.4463, **−0.1886**, 0.3507, 0.2143, 0.1084 | **+0.1859** | 4/5 | 6.7554 | 4.0806 | **0/5** |
| 20240918 | 0.1977, 0.1091, 0.1493, 0.1229, 0.2523 | **+0.1664** | 5/5 | 6.8156 | 4.0954 | **0/5** |
| 20240919 | 0.3636, 0.2379, 0.2069, 0.3148, 0.2593 | **+0.2768** | 5/5 | 6.4904 | 4.1133 | **0/5** |

Largest single fold's share: 0.3406 / 0.3022 / 0.2665 — not one-fold driven.

**The RMSE column is the uncomfortable one.** The ESM arm's RMSE is worse than a constant
training-mean predictor on all 15 held-out folds, in every partition, by 1.6× to 2.6×.
Its rank correlation is positive and stable; its predictions are badly scaled. Rank
correlation and RMSE are measuring different things here, which is exactly why the frozen
protocol requires both.

---

## 5. The representation ladder

Weighted aggregate on the primary partition:

```
B1  AAC20         +0.3746
B2  Classic29     +0.3884
B4  ESM-480       +0.1859
B3  Ouassil-91    BLOCKED_EXTERNAL — not run
```

Ladder readings against the pre-frozen rungs (a rung is claimed only when the gap exceeds
0.02, the interval resolution declared before the run):

| rung | verdict |
|---|---|
| "AAC20 comparable to ESM" | **not supported** — B4 − B1 = −0.1887 |
| "AAC20 weaker, Classic29 comparable to ESM" | **not supported** — B2 − B1 = +0.0138, but B4 is far below both |
| "ESM above Classic29" | **not supported** — B4 − B2 = −0.2024 |
| "no frozen reading fits" | **this is the case** |

The measured ladder is **B1 ≈ B2 > B4** with a large gap. The frozen protocol states that
when the outcome does not fit the ladder, **no additional explanation is invented and no
new model is added**. That instruction is honoured here: no new arm, no new probe, no
rescue.

### 5.1 ESM versus the simple baselines, in plain terms

| pairing | D on primary | 95% percentile CI | reading |
|---|---|---|---|
| B4 − B2 | −0.2024 | [−0.3629, −0.0468] | separated, negative |
| B4 − B1 | −0.1887 | [−0.3486, −0.0262] | separated, negative |
| B2 − B1 | +0.0138 | [−0.0323, +0.0625] | not separated — B1 and B2 are equivalent |

Across partitions, B4 − B2:

| partition | D | CI | fraction of 5000 draws above zero |
|---|---|---|---|
| 20240917 (primary) | −0.2024 | [−0.3629, −0.0468] | 0.0054 |
| 20240918 | −0.2050 | [−0.3377, −0.0660] | 0.0016 |
| 20240919 | −0.0865 | [−0.2268, +0.0584] | 0.1176 |

Direction is negative on all three partitions and the interval excludes zero on two of
three. The third is the one that keeps the picture honest: it is a stability partition and
its interval contains zero. No draw was skipped in any comparison.

So: ESM is **not** clearly better than the simple baselines, and it is **clearly and
stably worse** than Classic29 on this branch.

---

## 6. Gate P decision, applied literally

The PI's rule of record:

```
P-PASS requires  A. clear positive transferable signal on the primary partition,
                    not carried by one fold
                 B. direction and magnitude stable across the three partitions
                 C. ESM not stably and clearly beaten by Classic29

P-FAIL requires  Classic29 stably and clearly better across partitions
                 AND ESM itself weak or unstable

otherwise        P-INCONCLUSIVE
```

Applied to the measurements:

| clause | measurement | satisfied |
|---|---|---|
| A. positive signal | primary rho +0.1859, 4/5 folds positive, largest fold share 0.3406 | ✅ |
| B. stable | all three positive, spread 0.1105 | ✅ |
| C. not clearly beaten | D = −0.2024, CI [−0.3629, −0.0468], negative on all partitions | ❌ |
| FAIL-1. Classic29 clearly better everywhere | gaps +0.2024 / +0.2050 / +0.0865, all > 0.02 | ✅ |
| FAIL-2. ESM weak or unstable | ESM RMSE beats the training-mean baseline on **0 of 15** folds | ✅ |

**Gate P = FAIL.**

### 6.1 The one judgement this verdict rests on, disclosed

The FAIL clause needs "ESM weak or unstable", and the PI's text does not define *weak*.
The operationalisation is declared here in full, and it is the only interpretive step in
this report:

```
weak :=  unstable (partitions disagree in direction, or spread > 0.15)
      OR rho < 0.10 on every partition
      OR the arm fails to beat the training-mean RMSE baseline on every fold
```

The third disjunct is what fires, on 0/15 folds. It is a measurement, not a preference: a
predictor whose RMSE is worse than a constant on every single held-out fold is not
transferring calibrated magnitude, whatever its rank correlation says, and the frozen
protocol's own secondary metric exists to catch exactly this.

**This operationalisation was written after the numbers were known.** That is a real
weakness of this verdict and it is stated rather than buried. The honest reading is:

* the *measurements* are unambiguous and would be the same under any reasonable reading —
  ESM is clearly and stably behind Classic29, and behind a constant predictor on RMSE;
* the *label* (FAIL rather than INCONCLUSIVE) does depend on a definition the PI did not
  freeze;
* if the PI wants the stricter reading — "weak" meaning only unstable or near-zero rank
  correlation — then the correct verdict is **INCONCLUSIVE**, and the substantive finding,
  including the §7 probe diagnostic, is unchanged.

Either way the actionable conclusion is the same, because both readings agree that the
frozen ESM representation is not demonstrated adequate and is demonstrated worse than a
29-feature baseline:

> **do not freeze the current ESM encoder without a PI decision.**

---

## 7. The probe diagnostic — and why the verdict is not the whole story

Stage 1 reported the frozen ESM at **+0.3104** weighted aggregate on the seed-20240917
partition. This run reports **+0.1859** for the same matrix with the same labels. That is a
large discrepancy and it was investigated as a possible implementation fault before
anything was concluded.

Running the *same three matrices* through the unscaled closed-form ridge Stage 1 used:

| arm | 20240917 | 20240918 | 20240919 |
|---|---|---|---|
| B4 ESM-480 | **0.3104** | 0.2983 | 0.3363 |
| B2 Classic29 | 0.3170 | 0.3145 | 0.3162 |
| B1 AAC20 | 0.3133 | 0.3412 | 0.3347 |

**The ESM numbers reproduce Stage 1 exactly — 0.3104 / 0.2983 / 0.3363, digit for digit.**
That is the strongest available evidence that this harness is faithful, and it isolates the
discrepancy to the probe:

* unscaled, the three representations are **indistinguishable** (0.310 / 0.317 / 0.313,
  a spread of 0.007 that no interval would separate);
* scaled with the frozen probe, ESM collapses to 0.1859 while B1 and B2 barely move
  (0.3746 / 0.3884).

The mechanism is not mysterious. Standardising 480 ESM dimensions gives every direction
unit variance before a penalty fixed at alpha = 1.0: the high-variance directions that
carry the signal are compressed, the near-noise directions are inflated, and the fixed
penalty is no longer on the scale it was for 20 or 29 features. ESM's own per-fold RMSE
worsening past a constant predictor is the signature of that, and it appears in no other
arm.

**This diagnostic is recorded as a diagnostic.** It is not an arm, it feeds no verdict and
no reported number, and it is emphatically not a rescue. It exists so that the two
numbers are never conflated and so the PI can see what the choice of probe is doing.

It does not soften the verdict. The frozen probe is the Stage 1F-A freeze, it applies
identically to every arm, and changing it is a scientific change that needs a new freeze
and a PI decision.

---

## 8. What this does and does not support

**Supported:**

* Under the frozen probe, on the primary partition and both stability partitions,
  Classic29 predicts the published processed amine-response ranking better than the frozen
  ESM-480 representation, and the gap is stable in sign.
* The gap is large enough to be visible without a test: 0.3884 against 0.1859.
* AAC20 alone reaches the same level as Classic29 (+0.3746 against +0.3884; the interval
  for the difference contains zero). Global amino-acid composition carries nearly all of
  the signal these three arms extract on this branch.
* The ESM arm's rank information is positive but its calibrated magnitude is worse than a
  constant predictor on every fold — a distinction the frozen protocol's two metrics were
  designed to expose.

**Not supported, and must not be written:**

* ❌ "ESM outperforms mature surface-aware literature representations" — B3 was never run.
* ❌ "ESM contains no transferable information" — it does, +0.1859 with 4/5 folds positive
  and a stable sign across all three partitions.
* ❌ "ESM-2 is a bad protein language model" — nothing here tests ESM-2 generally; this
  tests one checkpoint, one pooling and one probe on one processed endpoint.
* ❌ "the protein side has no usable signal" — the protein side has usable signal; the
  question is which representation carries it, and the answer on this branch is the simple
  one.
* ❌ "the probe was unfair" — the probe was frozen in advance, applies identically to every
  arm, and its effect is measured and reported rather than argued.

---

## 9. Compliance

| prohibition | held |
|---|---|
| feature selection | ✅ none — every feature of every arm entered the probe |
| hyper-parameter tuning | ✅ none — alpha fixed at 1.0, never selected |
| per-arm architecture | ✅ none — one probe, three matrices |
| ESM layer change | ✅ none |
| ESM pooling change | ✅ none — mean pooling as frozen |
| ESM fine-tuning | ✅ none |
| any rescue | ✅ none — the failing arm was reported, not repaired |
| the carboxyl contrast | ✅ never loaded; the endpoint is amine only |
| B3 substitution | ✅ none built; no predictor substituted |
| new mechanistic feature | ✅ none |
| split / endpoint / estimand / metric change | ✅ none — hashes verified before the run |
| pooled out-of-fold Spearman as primary | ✅ absent; within-fold rho_k only |
| **deep-learning training** | ✅ **none** — B4 is a frozen forward pass over a cached checkpoint; no parameter of any arm was optimised and no gradient step was taken. Nothing ran on a GPU and nothing needed to. |

---

## 10. Where the numbers live

| artifact | content |
|---|---|
| `outputs/stage1f/gate_p/gate_p_results.json` | every figure in this report, plus the apparatus checks, the bootstrap comparisons and the diagnostic |
| `outputs/stage1f/gate_p_console.txt` | the raw console of the run |
| `tools/stage1f_gate_p.py` | the harness; `--preflight` verifies and runs nothing |
| `outputs/stage1f/representation_report.json` | the Stage 1F-A fingerprints this run matched |

Reproduce with:

```powershell
python tools/stage1f_gate_p.py --preflight   # apparatus only, no experiment
python tools/stage1f_gate_p.py               # the frozen run
```

The run is deterministic: the bootstrap seed is 20240917, the partitions are functions of
the frozen seeds, and the arms are rebuilt from the frozen definitions and checked against
their fingerprints before use.

---

## 11. Open, and owned by the PI

1. **The probe.** The single largest lever on this result is not the representation.
   Unscaled, the three arms are indistinguishable; scaled, ESM is 0.20 behind. Whether
   the frozen scaled probe is the right instrument for a 480-dimensional representation
   is a scientific question, not an implementation one, and this session did not touch it.
2. **The verdict label.** FAIL depends on the §6.1 definition of *weak*; the strict
   reading gives INCONCLUSIVE. Both require a PI decision before the encoder is frozen.
3. **B3 remains `BLOCKED_EXTERNAL`.** No surface-aware literature representation has been
   compared. If the NetSurfP-2.0 service recovers, B3 can be added as a *strengthening
   test* only — it may not change this protocol, these metrics, or any parameter chosen
   here.
4. **Stage 1E is untouched.** The amine result remains entangled with the low-mode /
   missing-value structure of the published matrix. Nothing here changes that, and nothing
   here is a claim about biological adsorption mechanism.
