# Grouped evaluation results

Produced by `tools/grouped_evaluation.py`; raw payload in
`outputs/grouped_evaluation/evaluation.json`.

Method for every number below: **repeated grouped held-out splits**, group unit
never split, mean ± spread over repeats, with shuffled controls. Nothing here is a
random-split number.

| dataset | samples | split unit | repeats | GROUP LEAKAGE |
|---|---|---|---|---|
| PSBinder (peptides) | 208 | sequence cluster | 3 | 0 |
| PLA corona, pristine (whole proteins) | 240 | protein (accession) | 3 | 0 |

---

## 1. PSBinder peptides — positive vs **weak** negative

Held-out: unseen sequence clusters. Labels are phage-display positives against
weak negatives, so the task is positive-vs-weak-negative, **not**
binder-vs-non-binder.

| arm | AUROC mean | spread | features |
|---|---|---|---|
| prior_only | 0.772 | 0.102 | 1 |
| composition_only | 0.500 | 0.000 | 1 |
| esm_only | 0.749 | 0.041 | 480 |
| **prior_plus_esm** | **0.796** | 0.054 | 480 |
| prior_plus_shuffled_esm | 0.456 | 0.080 | 480 |

Reading:

* The shuffled control sits at **0.456**, near chance, so the ESM arm's 0.749 is a
  real signal and not an artifact of the evaluation code.
* The prior alone reaches 0.772. On peptides, the hand-written composition rules
  are genuinely competitive with a pretrained representation.
* `prior_plus_esm` is the best arm at 0.796, and the ordering
  prior ≈ ESM < prior+ESM held across the repeats. But the spread is 0.054 over 3
  repeats with roughly 30 test peptides each, so this is a **trend, not a
  demonstrated gain**. Calling it an improvement would be over-reading.
* `composition_only` at exactly 0.500 is the useful null: raw amino-acid
  composition carries no ranking information at all, so whatever ESM contributes
  is not just "the network saw the composition".

Earlier, on a single split with 31 test peptides, the same comparison gave
prior 0.724 / ESM 0.724 / combined 0.754 with heavily overlapping bootstrap
confidence intervals. The repeated splits move the estimate upward for all arms
and preserve the ordering, which is the reason to prefer repeated grouped
evaluation over one lucky partition.

## 2. PLA corona, whole proteins, real microplastic

Held-out: unseen proteins. Endpoint is **corona enrichment relative to pure
plasma**, tiered `EXPERIMENTAL_INDIRECT`. This is not an adsorbed amount and it
cannot calibrate a probability.

| arm | AUROC mean | spread | features |
|---|---|---|---|
| prior_only | 0.322 | 0.045 | 1 |
| esm_only | 0.785 | 0.041 | 480 |
| **esm_plus_polymer** | **0.809** | 0.044 | 491 |
| esm_plus_environment | 0.809 | 0.044 | 491 |
| esm_plus_polymer_environment | 0.809 | 0.044 | 491 |
| prior_plus_esm_full | 0.748 | 0.031 | 491 |
| esm_only_shuffled_control | 0.496 | 0.077 | 480 |

> **THIS TABLE HAS BEEN SUPERSEDED. See section 2a below.** The 0.809 figure was
> an artifact and must not be quoted.

Reading:

* **The learned branch works on folded whole proteins.** 0.785 from ESM alone on
  unseen proteins, against a 0.496 shuffled control. This is the first evidence in
  the project that a representation learned on sequences transfers to a
  whole-protein adsorption-adjacent endpoint.
* **The prior is not applicable to this endpoint.** 0.322, i.e. anti-correlated.

## 2a. Audit of the polymer/environment arms (supersedes the table above)

The claim "adding plastic and environment descriptors raised 0.785 to 0.809" was
tested directly by `tools/audit_polymer_arm.py`, because those descriptors are
constant across the pristine subset and a constant block cannot carry information.

What the audit found:

* **All 11 condition columns are constant** across the 240 pristine samples:
  `polymer_PLA`, `ph`, `ionic_strength_m`, `temperature_c`,
  `protein_concentration_mg_ml`, `incubation_time_h` and their missingness flags.
  There is **no varying column at all**, so the block carries exactly zero
  information.
* **The surface state (pristine vs photoaged) was not encoded anywhere** in that
  evaluation. `condition_features` did not include it. So the earlier table cannot
  have been using pristine/photoaged information either.
* **A same-width zero-block control reproduces the effect size.** Five repeats,
  identical splits, identical seeds:

| arm | AUROC | spread | width |
|---|---|---|---|
| A `esm_only` | 0.831 | 0.061 | 480 |
| B `esm_plus_zero_block` (all zeros, no information) | 0.857 | 0.050 | 491 |
| C `esm_plus_polymer` (real constant block) | 0.831 | 0.046 | 491 |

  The **all-zero** block moves the result by more than the real block does
  (|B − C| = 0.026). The apparent gain is the widened input changing the
  optimisation trajectory, not material information.

**Conclusion: there is no evidence that polymer or environment descriptors improve
prediction on this dataset.** The 0.785 → 0.809 step is within run-to-run
variation and is attributed to parameterisation, not to information. The earlier
statement in this document that "the polymer flag and environment columns are
constant, so those arms were adding nothing" was the right instinct, but the
conclusion drawn from it was wrong: the numbers should have been reported as
uninterpretable, not as a gain.

Subsequent runs also show the baseline drifting from 0.785 to 0.831 with different
seeds, confirming that differences below roughly 0.06 here are noise.

## 2b. Does the surface state carry signal?

Because pristine and photoaged PLA are a genuine material difference, the surface
state was added to the feature encoder and tested directly: train on both states
with the state flag present, evaluate on held-out proteins.

| arm | AUROC | spread |
|---|---|---|
| esm only | 0.839 | 0.061 |
| esm + surface state flag | 0.844 | 0.065 |

The flag moves the result by 0.005 against a spread of 0.065. **The surface state
is not demonstrated to help.** Whether UV-aged versus pristine PLA changes corona
composition is a real scientific question; this dataset, at this size and with this
evaluation, does not answer it.

## 3. What this means for the project

| question | answer | evidence |
|---|---|---|
| Can the system learn from folded whole proteins? | **yes, first evidence** | 0.785–0.831 vs ~0.50 control on unseen proteins |
| Does the hand-written prior help? | **endpoint-specific** | helps slightly on peptides, anti-correlated on corona |
| Do plastic/environment descriptors help? | **not demonstrated** | the only whole-protein microplastic dataset has them constant |
| Is the prior robust across tasks? | **no** | 0.322 on corona, below chance |

```

The honest summary is that the deep branch is carrying the whole-protein task
alone, and the prior should not be fused into it blindly. `prior_plus_esm` should
therefore be reported as one arm among several rather than as "our method", at
least until a dataset exists where the prior has something true to say.

## 4. What must not be claimed

* These are not calibration results. No `EXPERIMENTAL_DIRECT` microplastic data
  exists in the registry, so `calibrated_probability` remains `None` everywhere.
* The PLA endpoint is corona enrichment. It is **not** adsorbed amount, **not**
  binding affinity and **not** removal.
* The PSBinder labels are weak negatives. A 0.796 here does not mean the model
  distinguishes binders from non-binders.
* Three repeats is few. Spreads of 0.04–0.10 mean every difference below roughly
  0.06 in this document is inside the noise.
