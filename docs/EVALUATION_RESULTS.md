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

Reading:

* **The learned branch works on folded whole proteins.** 0.785 from ESM alone on
  unseen proteins, against a 0.496 shuffled control. This is the first evidence in
  the project that a representation learned on sequences transfers to a
  whole-protein adsorption-adjacent endpoint.
* **The prior is worse than useless here**: 0.322, i.e. anti-correlated. That is
  not a bug. The prior was built for hydrophobic and aromatic contact on a
  polystyrene surface; corona enrichment from human plasma is dominated by
  abundance, size and plasma-protein competition, none of which the prior models.
  Passing the prior into the fusion drags the result down (0.809 → 0.748).
* **The condition ablation is uninformative on this dataset, and I verified why.**
  Every one of the 11 condition columns is **constant** across the 240 pristine
  samples: polymer is always PLA, and pH, ionic strength, temperature, protein
  concentration and incubation time are not stated anywhere in the source. Three
  arms therefore produce bit-identical results (0.809), because they add columns
  that are the same for every row. **The identical numbers are the correct
  outcome, not a code path that silently ignored the input.**
* Consequence: this dataset **cannot test** whether plastic and environment
  descriptors help. That question needs a dataset where those variables actually
  vary — BAD 2.0 (860 records, 22 surface classes, pH and ionic strength present
  for every record) is the candidate.

## 3. What this means for the project

| question | answer | evidence |
|---|---|---|
| Can the system learn from folded whole proteins? | **yes, first evidence** | 0.785 vs 0.496 control on unseen proteins |
| Does the hand-written prior help? | **task-dependent** | helps slightly on peptides (0.772→0.796), actively harms on corona (0.809→0.748) |
| Do plastic/environment descriptors help? | **not testable yet** | the only whole-protein microplastic dataset has them constant |
| Is the prior robust across tasks? | **no** | 0.322 on corona, below chance |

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
