# Stage 1E — within-bovine low-mode / imputation-sensitivity diagnostic

```
session   MORINGA-STAGE1E-WITHIN-BOVINE-LOW-MODE-SENSITIVITY
question  does the bovine-only amine signal depend on low-mode observations to exist?
verdict   D — CLEAN SUBSET UNUSUALLY LOW. No mandate category (A/B/C) fits.
revised   2026-09-17 — the "C0 is exactly the balanced group" claim was wrong and is
          corrected in §6; every measured number is unchanged by the correction.
```

No model was trained, no protocol parameter changed, and no module was added. The contrast,
the frozen ESM, the ridge head, alpha, the firewall and the metric are the ones Stage 1 and
Stage 1D used, imported from the Stage 1 runner rather than re-typed.

**The classifier is called `low_mode` throughout, never `imputed`.** It reports a cell's
position in the pooled log2 distribution. Because the pre-imputation mask was never published,
the imputation state of no cell is known: **this diagnostic can weaken or strengthen an
imputation-artifact explanation, and cannot establish that no imputation occurred.**

---

## 1. Measurement-quality audit

The six relevant cells are `Ser_100` (neutral) and `Ser_100_pos` (amine), three replicates
each — the only cells the amine contrast is computed from.

| quantity | value |
|---|---|
| complete cell sets | 200 / 200 |
| m_neutral | mean 0.2467, median 0.0000 — 144 at 0, 43 at 3/3 |
| m_amine | mean 0.1633, median 0.0000 — 162 at 0, 26 at 3/3 |
| d = m_amine − m_neutral | mean −0.0833, median 0.0000, range [−1, +1] |
| d sign | 21 positive, 40 negative, **139 zero** |
| **all six cells above the low mode** | **124** |

The low-mode patterns are not scattered noise. The four largest are:

| pattern (neutral / amine cells in low mode) | n |
|---|---|
| N0/3 A0/3 | 124 |
| N3/3 A0/3 | 27 |
| N3/3 A3/3 | 14 |
| N0/3 A3/3 | 11 |

Whole-sided patterns dominate: a protein is generally low-mode in a state or not, rather than
having one stray replicate. That is the signature of state-dependent detectability, not of
random measurement noise.

## 2. Clean-slice diagnostic

The **all-relevant-cells-above-low-mode sensitivity subset**, selected by the
measurement-quality rule only — no prediction and no contrast magnitude was read.

| | C0 | mixed-species reference (Stage 1) |
|---|---|---|
| n | **124** | 271 |
| components | 116 | 229 |
| folds | 25/25/25/25/24 | 54/54/54/54/55 |
| max cross-fold S_short | **0.2929** (< 0.30, 0 violations) | 0.253 |
| per-fold ρ | +0.3308, +0.4446, +0.4415, +0.1685, +0.0704 | +0.4923, −0.0683, +0.3113, +0.4712, +0.3449 |
| aggregate (primary partition) | **+0.2929** | +0.3104 |
| three-partition mean | **+0.2795** | +0.2790 |
| null 95th percentile | 0.1345 | 0.0840 |
| exceeds own null | **yes** | yes |

C0 was rebuilt with its own homology components and its own component-level folds. Reusing the
full set's folds with rows deleted would have left folds violating the firewall — the defect
Stage 0.6 removed — so that shortcut was deliberately not taken.

## 3. Same-size random-subset control

200 label-blind subsets of size 124, each rebuilt and evaluated with all three partitions.

| | three-partition mean |
|---|---|
| random subsets, mean ± sd | **0.4315 ± 0.0661** |
| 5th / 50th / 95th percentile | 0.3332 / **0.4233** / 0.5463 |
| **C0** | **0.2795 — the 0.0th percentile** |
| random subsets, target sd (mean) | 4.4239 (5th 4.1003, min 3.9640) |
| **C0, target sd** | **2.788 — the 0.0th percentile** |

**C0 is at the very bottom of the distribution.** Every one of 200 same-size random draws beats
it — on ranking performance *and* on target spread. Note the mandate's caveat: this percentile
is a position in a null-by-construction distribution, **not a hypothesis-test p-value**, and is
not reported as one. The 200 subsets were drawn from the 200 bovine proteins without
replacement at size 124 with seed 20240917, and each was rebuilt (own components, own folds)
and evaluated on all three partitions.

## 4. Missingness-shortcut diagnostic

| | value |
|---|---|
| ρ(target Δ, d) | **−0.7542** (per fold −0.71 … −0.78, consistent) |
| ρ(out-of-fold prediction, d) | **−0.3942** (per fold −0.26 … −0.57) |

The mechanism is mechanical, not subtle. A protein whose amine replicates fall into the low
mode has a lowered amine mean, hence a negative Δ:

| group | n | mean Δ | mean \|Δ\| | sd Δ |
|---|---|---|---|---|
| balanced (d = 0) | 139 | −0.234 | 1.927 | 2.638 |
| imbalanced (d ≠ 0) | 61 | +1.297 | **6.356** | **6.883** |

The imbalanced proteins carry a target **3.3× larger and 2.6× more dispersed**. The model
tracks this imbalance with ρ = −0.39 — half the target's own alignment, and in the same
direction.

## 5. Why no mandate category fits

The three predefined outcomes were A (weakened), B (collapsed, so dependence plausible) and C
(cannot tell because of power). None describes what was found:

* **Not A.** C0 does exceed its own permutation null with a stable direction, which is A's
  condition — but A also asserts no anomalous behaviour against same-size random subsets, and
  C0 is at the **0.0th percentile**. Reporting A would assert something the control contradicts.
* **Not B.** C0 does not collapse: its aggregate is +0.2929. The tool operationalises "collapse"
  as an aggregate at or below 0.10 — a device for making the category decidable, not a number
  the mandate supplied — and C0 is far above it.
* **Not C.** Random subsets *retain* signal strongly (median 0.4233), so the loss cannot be
  attributed to reduced power — which is exactly the condition C describes.

An automated classifier in the tool initially printed A on the literal conditions. That was
**wrong and is corrected**: a fourth outcome is named rather than forcing the result into a
category that misdescribes it.

## 6. The mechanism, and the decisive follow-up

**C0 is a strict subset of the balanced group, not the same group.** All six cells above the low
mode implies `d = 0`, but not the converse: a protein whose three neutral *and* three amine
cells are all low-mode also has `d = 0`. Of the 139 balanced proteins, 124 are C0; the other 15
are 14 at N3/3 A3/3 and 1 at N2/3 A2/3. So C0 is not a random clean subsample — but it is not
the balanced group either, and it must not be described as such. The audit tests set
membership, not counts, and records `equals_the_balanced_group = false`,
`is_subset_of_the_balanced_group = true` and a per-pattern `group_composition` table.

**An earlier version of this report claimed the two were identical.** The tool's audit had
already computed `equals_the_balanced_group = false`; the prose asserted equivalence anyway.
The contradiction was found on review, the tool's narrative is now generated from the computed
composition rather than hand-written, and the correction is recorded here rather than silently
applied.

The relation that matters is not C0 vs balanced but *low-mode-balanced* vs *low-mode-imbalanced*:

| group | n | mean Δ | mean \|Δ\| | sd Δ |
|---|---|---|---|---|
| C0 — all six cells above the low mode | 124 | −0.2562 | 2.1097 | **2.788** |
| N3/3 A3/3 — all six cells low-mode | 14 | −0.0545 | 0.4418 | 0.5275 |
| N2/3 A2/3 | 1 | — | — | — |
| balanced (d = 0) = the three above | 139 | −0.2337 | 1.9269 | **2.638** |
| imbalanced (d ≠ 0) | 61 | +1.2974 | 6.3562 | **6.883** |
| all bovine | 200 | +0.2333 | 3.2779 | **4.428** |

C0's spread (2.788) is **not** the narrowest of the three — the 14 proteins that are fully
low-mode on both sides pull in near-zero Δ values (sd 0.53) and drag the balanced group's spread
down to 2.638. The informative contrast is 2.6–2.8 (both low-mode-balanced groups) against 6.9
(imbalanced) and 4.4 (the whole set).

**This is now measured, not inferred.** The 200 same-size random subsets have a mean target sd
of **4.4239** (5th percentile 4.1003, min 3.9640) against C0's **2.788** — C0 sits at the
**0.0th percentile on target spread** as well as on ρ. Not one random draw of 124 proteins is
as narrow as the set that "cleaning the low-mode cells" produces. A random draw keeps the full
set's dispersion; C0 does not.

`d` was computed from the low-mode classification without ever reading Δ, so the split is
label-blind — but it is a function of the same six measurements Δ is built from, and therefore
cannot be treated as an independent sample.

The complement check points the same way. Keeping *only* the imbalanced proteins (d ≠ 0, n = 61)
and giving them their own rebuilt folds leaves the statistic essentially where it was:
**aggregate +0.4896, three-partition mean +0.5241**, against the full bovine-only set's +0.5116.
Dropping 139 of the 200 proteins costs almost nothing; the balanced arm on fixed folds is
+0.1832. The headline is carried by the imbalanced proteins.

To separate protein selection from fold assignment, a follow-up held the folds **fixed** to the
full bovine-only partition (`tools/stage1e_balanced_only.py`):

| subset | n | mean \|Δ\| | sd Δ | per-fold ρ | **aggregate** | null 95th |
|---|---|---|---|---|---|---|
| balanced (d = 0) | 139 | 1.927 | 2.638 | +0.093, +0.466, +0.062, +0.312, −0.012 | **+0.1832** | 0.1463 |
| imbalanced (d ≠ 0) | 61 | 6.356 | 6.883 | +0.896, +0.288, +0.173, +0.576, +0.390 | **+0.4656** | 0.2128 |
| all bovine | 200 | 3.278 | 4.428 | +0.527, +0.586, +0.408, +0.646, +0.392 | **+0.5116** | 0.1253 |

**The decomposition is now clean, and it matters.**

* Ranking performance tracks the target's spread across the two arms of the fixed-fold
  decomposition: balanced (sd 2.64) → +0.1832, imbalanced (sd 6.88) → +0.4656. The all-200
  figure +0.5116 (sd 4.43) is their mixture and is not itself on that line.
* Stage 1D's headline **+0.5116 is carried substantially by proteins whose low-mode pattern is
  imbalanced** — that is, by proteins that are detectable in one surface state and largely
  low-mode in the other. Their Δ is large *because* of the low-mode shift, so the ordering the
  model learns is partly an ordering of which proteins come and go, not of a graded response
  among reliably measured proteins.
* **The balanced subset still shows genuine signal**: +0.1832 against its own null 95th
  percentile of 0.1463, with 4 of 5 folds positive. So this is not wholly an artifact — it is
  substantially smaller than the headline.

## 7. Verdict

**D — clean subset unusually low; no mandate category fits.** The scientific content:

1. **The low-mode structure is not random noise, and it is not merely a quality nuisance.**
   It encodes state-dependent detectability, and the target's largest values live in it.
2. **"Removing low-mode observations" is not a well-defined cleaning operation on this
   dataset.** C0 is a strict subset of the balanced group, not the balanced group, and both have
   a target spread far below the whole set's (2.788 and 2.638 against 4.428), with the 200
   same-size random subsets all sitting at 3.96 or above. Filtering cells by the low-mode
   classifier therefore selects on the target's dispersion as much as on measurement quality,
   and that is now measured rather than asserted.
3. **Stage 1D's +0.5116 should not be read as the performance of the frozen representation on
   reliably measured proteins.** The honest decomposition is +0.1832 for balanced proteins and
   +0.4656 for imbalanced ones.
4. **A smaller, non-imputation-linked signal survives**: the balanced subset exceeding its own
   null is evidence that is not attributable to the low-mode structure. It is weaker than the
   headline and is the part that resists this explanation.

## 8. Discipline

| constraint | held |
|---|---|
| ESM checkpoint / embedding | unchanged |
| ridge architecture / alpha | unchanged (α = 1.0) |
| contrast definition / endpoint / estimand | unchanged |
| homology firewall threshold | unchanged (0.30), re-verified per subset |
| evaluation metric / permutation procedure | unchanged |
| carboxyl branch | **not touched** |
| low-mode threshold | **not adjusted** |
| threshold scanning | **none** |
| mechanistic / material / analog module | **none** |
| deep-learning training | **none** — frozen embeddings and a closed-form linear head only |

## 9. What this does not establish

* **Not proof that imputation drove the result.** The mask does not exist. This weakens the
  case for the headline number and identifies the mechanism, but it cannot measure how much of
  the imbalanced proteins' Δ is imputed.
* **Not proof that the balanced signal is imputation-free.** Balanced proteins are still 21.2%
  low-mode somewhere in serum; balance only means the two states are low-mode equally often.
* **The selection variable is not independent of the target's source data.** `d` is computed
  from the same six log2 LFQ values that the target Δ is computed from, so the split is
  *label-blind in the sense that Δ was never read*, but it is not measurement-independent.
  That is precisely why the balanced/imbalanced contrast is informative — and also why
  "+0.1832 on the balanced subset" must not be read as an out-of-sample performance estimate.
  It is a descriptive decomposition of the existing out-of-fold predictions.
* **Not a new endpoint.** These are diagnostic subsets, not a revised primary analysis, and
  nothing here revises the frozen protocol.
* **Not a magnitude result.** Everything above is ranking information.

## 10. Tooling and correction record

The file `tools/stage1e_low_mode_sensitivity.py` was reduced to 0 bytes by a self-referential
PowerShell rewrite (a variable was read from and written to the same path in one statement).
It was reconstructed as `tools/stage1e_low_mode.py`. No artifact was lost. The rule is now
recorded in `docs/PROCESS_HYGIENE.md`: use the `edit` tool for targeted changes, and if a
shell round-trip is unavoidable, never write back to the path being read.

**A false claim was found on review, after the first commit.** The audit computed
`equals_the_balanced_group = false` correctly, but the report and the tool's stored narrative
asserted the opposite — that C0 *is* the balanced group — and the classifier's `reason` string
was hand-written rather than derived, so nothing forced the two to agree. Both tools were
corrected and **re-run from scratch**:

* `tools/stage1e_low_mode.py` (48.4 s) — the narrative is now generated from the computed
  composition, `equals_the_balanced_group` is a real set comparison rather than a count
  comparison, and the random-subset control records each subset's target sd so the dispersion
  mechanism is measured rather than asserted.
* `tools/stage1e_balanced_only.py` (1.1 s) — docstring corrected; results byte-comparable.

Every previously reported number was compared field by field against the pre-correction
artifacts: **no numerical field changed.** Only prose, and the newly recorded fields
(`group_composition`, `target_by_balance.all_proteins`, the control's
`target_spread_distribution` / `target_spread_values`, and the set-membership flags), differ.
The correction is recorded rather than quietly applied because a report that contradicted its
own artifact was committed and read.

**Provenance.** All Stage 1E numbers come from `outputs/stage1/stage1e_*.json`, produced by
those two commands from the frozen protocol; `outputs/stage1/stage1e_console.txt` is the raw
console of the final `stage1e_low_mode.py` run.
