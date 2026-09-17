# Stage 1E — within-bovine low-mode / imputation-sensitivity diagnostic

```
session   MORINGA-STAGE1E-WITHIN-BOVINE-LOW-MODE-SENSITIVITY
question  does the bovine-only amine signal depend on low-mode observations to exist?
verdict   D — CLEAN SUBSET UNUSUALLY LOW. No mandate category (A/B/C) fits.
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

**C0 is at the very bottom of the distribution.** Every one of 200 same-size random draws beats
it. Note the mandate's caveat: this percentile is a position in a null-by-construction
distribution, **not a hypothesis-test p-value**, and is not reported as one.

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
* **Not B.** C0 does not collapse: its aggregate is +0.2929, far above the ≤ 0.10 that a
  collapse would mean.
* **Not C.** Random subsets *retain* signal strongly (median 0.4233), so the loss cannot be
  attributed to reduced power — which is exactly the condition C describes.

An automated classifier in the tool initially printed A on the literal conditions. That was
**wrong and is corrected**: a fourth outcome is named rather than forcing the result into a
category that misdescribes it.

## 6. The mechanism, and the decisive follow-up

C0 is **exactly the balanced group**: requiring all six relevant cells above the low mode is
equivalent to requiring `m_amine == m_neutral`, and the audit confirms 124 = 139 − 15. So C0 is
not a random clean subsample; it is *defined* by a property correlated with the target's
dynamic range. `d` was computed from the low-mode classification without ever reading Δ, so the
split is label-blind — but it is a function of the same six measurements Δ is built from, and
therefore cannot be treated as an independent sample. That is why it scores low.

The complement check confirms it. Evaluating the imbalanced subset (d ≠ 0, n = 61) with its own
rebuilt folds gives **aggregate +0.4896, three-partition mean +0.5241** — *higher* than the full
bovine-only set's +0.5116.

To separate protein selection from fold assignment, a follow-up held the folds **fixed** to the
full bovine-only partition (`tools/stage1e_balanced_only.py`):

| subset | n | mean \|Δ\| | sd Δ | per-fold ρ | **aggregate** | null 95th |
|---|---|---|---|---|---|---|
| balanced (d = 0) | 139 | 1.927 | 2.638 | +0.093, +0.466, +0.062, +0.312, −0.012 | **+0.1832** | 0.1463 |
| imbalanced (d ≠ 0) | 61 | 6.356 | 6.883 | +0.896, +0.288, +0.173, +0.576, +0.390 | **+0.4656** | 0.2128 |
| all bovine | 200 | 3.278 | 4.428 | +0.527, +0.586, +0.408, +0.646, +0.392 | **+0.5116** | 0.1253 |

**The decomposition is now clean, and it matters.**

* Ranking performance scales with the target's spread: 0.1832 (sd 2.64) → 0.4656 (sd 6.88) →
  0.5116 (sd 4.43).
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
   dataset.** Because all-six-above ≡ balanced, the operation silently selects on the target's
   dispersion rather than on measurement quality.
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

## 10. Tooling note

The file `tools/stage1e_low_mode_sensitivity.py` was reduced to 0 bytes by a self-referential
PowerShell rewrite (a variable was read from and written to the same path in one statement).
It was reconstructed as `tools/stage1e_low_mode.py`. No artifact was lost. The rule is now
recorded in `docs/PROCESS_HYGIENE.md`: use the `edit` tool for targeted changes, and if a
shell round-trip is unavoidable, never write back to the path being read.
