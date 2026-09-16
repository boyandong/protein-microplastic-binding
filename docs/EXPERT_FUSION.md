# Expert Fusion on BAD 2.0 — corrected

Status: **IMPLEMENTED · EXECUTED · supersedes the first version of this document**

`src/psbinder/expertfusion.py`, `src/psbinder/proteineffects.py`; run by
`tools/fusion_check.py`, `tools/fusion_real_experts.py`,
`tools/protein_effect_prediction.py`; tested by `tests/test_expertfusion.py`.

> **Correction.** The first version of this document concluded "no expert tracks the
> target, so there is no signal in BAD." That conclusion was wrong, and the error was mine,
> in the choice of target rather than in the data or the experts. What follows replaces it.

---

## 1. The error: the target was a concentration proxy

The first target was the **within-series percentile** of adsorbed amount — the position of
a record inside its own concentration series. It looked like a clean way to make BAD's
heterogeneous absolute amounts comparable, and it is not.

Within a series the adsorbed amount rises with protein concentration, so the percentile is
largely a restatement of the concentration sweep. Measured over the 68 BAD series that have
four or more records and a reported concentration:

| statistic | value |
|---|---|
| mean Spearman(percentile, protein concentration) | **+0.733** |
| median | **+0.951** |
| share of series with \|rho\| > 0.9 | **54%** |

No sequence feature could ever predict that target, because the quantity being predicted is
not a property of the protein. Every "no expert tracks the target" conclusion drawn from it
— including the one in the previous version of this document — was a statement about my
target, not about the experts.

---

## 2. What BAD actually supports

Decomposing `log10(adsorbed amount)` over the 857 records with a positive amount:

| model | R² |
|---|---|
| concentration only | 0.038 |
| protein identity only | **0.319** |
| protein + study | **0.767** |

Protein identity is the dominant term, and it is **reproducible**: refitting with one study
of a protein removed shifts that protein's level by a standard deviation of 0.038, against
a spread of 0.225 across proteins — a ratio of **0.17** over 94 refits. The effect is
several times larger than its study-to-study instability. BAD does carry real, stable
protein-level adsorption information.

So the previous document's central claim ("the shallow features carry no information about
BAD") was wrong in its framing. The correct statement is narrower: *the shallow features
carry no information about a target that is mostly the concentration sweep.*

---

## 3. The binding constraint: only 7 of 18 proteins are identifiable

A protein's level can only be separated from a study's offset if the protein appears in
more than one study. In BAD:

* **45 of 67 studies contain exactly one protein.** A study that measures one protein
  cannot distinguish "this protein adsorbs a lot" from "this study's calibration reads
  high" — they are the same number.
* **11 of 18 proteins are measured in a single study**, so their levels are **not
  identified**.

`proteineffects.fit_protein_effects` therefore returns `effect = None` for those 11 and
says why, rather than reporting a study's calibration as a property of the protein. This is
the same rule that keeps `latent/unidentified` from acquiring a plausible-looking number
anywhere else in the project.

The 7 proteins that survive:

| accession | effect (log10 mg/m²) | records | studies |
|---|---|---|---|
| O93568 (fibrinogen) | +0.515 | 111 | 16 |
| P01863 (IgG) | +0.346 | 92 | 13 |
| P02751 (fibronectin) | +0.204 | 19 | 3 |
| P00698 (lysozyme) | +0.102 | 80 | 10 |
| P02144 (myoglobin) | −0.019 | 30 | 3 |
| P02768 (serum albumin) | −0.025 | 430 | 47 |
| P00709 (α-lactalbumin) | −0.198 | 25 | 2 |

**n = 7 is the ceiling on any sequence-based generalisation test on BAD.**

---

## 4. On n = 7, every expert is worse than a constant

Leave-one-protein-out over those 7, each predicted from a model fitted on the other 6.
Every expert is scored against a constant predictor, because on a target this narrow a
constant is a real competitor:

| expert | rho | MAE | constant MAE | skill |
|---|---|---|---|---|
| mechanistic prior (1 feature) | −0.250 | 0.351 | 0.191 | **−0.841** |
| shallow composition | −0.429 | 0.794 | 0.191 | **−3.161** |
| ESM-2 480d ridge, a=1 | −0.214 | 0.273 | 0.191 | **−0.429** |
| ESM-2 480d ridge, a=10 | −0.750 | 0.222 | 0.191 | **−0.162** |
| ESM-2 480d ridge, a=100 | −0.929 | 0.222 | 0.191 | **−0.162** |

All five are worse than predicting the mean. Skill is negative for every expert.

**The negative rho that grows more negative with regularisation is a warning sign, not a
discovery.** It is the signature of a model latching onto the largest between-protein
contrast available in the training folds — here, similarity to serum albumin, which holds
430 of the 857 records — and that contrast happening to run opposite to the true ordering.
A genuine signal does not invert when the model is made more conservative.

**This is a failure, not a null result, and the distinction matters.** "No signal detected"
and "systematically anti-predictive" call for different responses.

---

## 5. What is and is not established

**Established.**
* Within-series percentile is a concentration proxy and must not be used as a target
  (mean rho +0.73, median +0.95).
* Protein identity explains 31.9% of `log10(amount)` alone and 76.7% with study absorbed.
* Those protein levels are reproducible across studies (shift/effect ratio 0.17, 94 refits).
* Only 7 of 18 proteins have an identifiable level; 45 of 67 studies hold one protein.

**Not established.**
* That BAD has no protein-level signal — it has one, and it is reproducible. What BAD
  cannot do is support a *test* of sequence-based prediction across it, because n = 7.
* That ESM or the mechanistic prior cannot predict protein adsorption. Neither has been
  given a fair test here: 7 points cannot fit 480 dimensions, and the mechanistic branch
  was represented by a single scalar index rather than the SystemState + Patch model.
* That the fusion machinery is wrong. Its positive control recovers
  `{a: 0.3000, b: 0.7000, noise: 0.0}` exactly from a target built as `0.3a + 0.7b`, so the
  refusals are about the data.

---

## 6. The consequence for the project

**BAD 2.0 cannot serve as the cross-protein generalisation testbed.** It has 18 proteins, 11
of which have no identifiable level, and after absorbing study offsets only 7 usable
targets remain. No weighting scheme, embedding, or fusion rule fixes that; it is a property
of the dataset.

This is the same conclusion the PLA-corona audit reached from the other direction — that
dataset has 244 proteins but no varying environment — and it sharpens the
`OWN_EXPERIMENT = 0` blocker rather than replacing it. The two requirements are:

1. a **wide protein dimension** to test cross-protein generalisation;
2. **varying environment on a microplastic surface** to test the mechanism.

No retrieved source has both. A dataset with many proteins and a single surface is enough
for (1); what cannot be borrowed is (2).

Practical reading of the evidence available today:

* the **analog expert** is the only component with a demonstrated mechanism for using
  external experience, and its honest current output is `None` with `N_eff = 1.0`;
* the **protein-effect target** is the correct target for BAD, with n = 7;
* **fusion should stay switched off** until an expert shows out-of-fold agreement above
  0.10 on a target with enough independent units to make that number mean something.

---

## 7. Design decisions carried forward

**Targets come from beside the sample.** `fuse_experts(..., targets={sample_id: value})`.
A `DatasetSample.label` is the number the source measured; a derived target is a separate
fact. The first implementation overwrote `label` with a percentile, which would have
silently corrupted the mg/m² values for everything downstream.

**Unidentifiable quantities return `None`, never a fitted number.** `effect = None` for the
11 single-study proteins, with `reason_unidentified` explaining why. This is the
`latent/unidentified` rule applied to a mean instead of to a field.

**`beta >= 0`, and the intercept is fitted under the same rule.** An expert fed an inverted
signal may receive zero weight but never a negative one
(`test_reversing_an_experts_signal_does_not_earn_it_negative_weight`).

**Effects are mean-centred, not referenced to one protein.** Referencing them to
`proteins[0]` made values incomparable between two fits and silently corrupted the
reproducibility check.

**Every expert is scored against a constant baseline.** MAE alone hides the fact that on a
narrow target the mean is a strong predictor; `skill = 1 - MAE/constant_MAE` makes a
negative result visible as a failure rather than as a small number.

**The signal gate measures agreement before fitting.** Non-negative least squares over
experts unrelated to the target converges to a near-constant fit and reports a finite RMSE,
which reads like a working model. Without the gate this run reported
`beta = {mechanistic: 0.0471, ...}, RMSE 0.3485` — the mean, dressed as a model.
