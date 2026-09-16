# Expert Fusion on BAD 2.0 — the experts are reported separately

Status: **IMPLEMENTED · EXECUTED · result is a REFUSAL, and the refusal is the finding**

`src/psbinder/expertfusion.py`, run by `tools/fusion_check.py`, tested by
`tests/test_expertfusion.py` (27 tests).

---

## 1. What was asked and what happened

The formulation ends `{mechanistic, deep, analog} -> fusion -> endpoint`. This is that
fusion arrow, fitted as non-negative out-of-fold stacking on BAD 2.0.

It **declines to fuse**, under both evaluation protocols, because no expert tracks the
target out of fold. Under the project rule that a component which cannot be validated must
not silently produce a number, the three experts are reported side by side instead.

| protocol | grouping | units | largest unit | out-of-fold fusion |
|---|---|---|---|---|
| unseen protein | family | 19 (17 usable) | **49.9%** | refused |
| unseen study | study | 52 | 9.9% | refused |

---

## 2. Why a refusal is the correct output here

Non-negative least squares over experts that are all unrelated to the target **does not
fail loudly**. It converges to a near-constant fit and reports a finite RMSE, which reads
exactly like a working model. Before the signal gate was added, this is what happened:

```
beta = {mechanistic: 0.0471, composition_ridge: 0.0, length: 0.0}
intercept = 0.4957
in-fold RMSE 0.3485 on the ordinal_within_series scale
```

Read on its own, that is a plausible-looking fitted model. It is the mean. The measured
rank agreement of every expert with the target was `|rho| <= 0.035`.

The gate therefore measures out-of-fold Spearman agreement **before** fitting, and refuses
if no expert clears `MIN_EXPERT_AGREEMENT = 0.10`.

---

## 3. The control that makes the refusal meaningful

A gate that only ever refuses proves nothing, so `positive_control()` builds a target that
is *exactly* `0.3*a + 0.7*b` from two signal-carrying experts plus one noise expert, and
checks the fit recovers what was put in:

```
fused = True
beta = {true_a: 0.3000, true_b: 0.7000, pure_noise: 0.0}
intercept = 0.0000
```

Exact recovery, including zero weight on the noise expert. The machinery works. The
refusals on BAD are therefore about BAD, not about a broken fitter.

---

## 4. No signal, not overfitting

The obvious alternative explanation is that the experts overfit and the out-of-fold
estimate is just pessimistic. It is not, and this is measured:

| expert | in-fold Spearman | out-of-fold Spearman |
|---|---|---|
| mechanistic (aromatic content) | −0.030 | −0.030 |
| composition ridge (20 aa) | −0.004 | −0.035 |
| length | −0.023 | −0.023 |

In-fold and out-of-fold agree. A ridge regression on 20 composition features over 845
samples cannot even fit the training data, let alone generalise. There is no
signal being destroyed by the split — **the shallow features carry no information about
BAD's within-series percentile.**

---

## 5. What this does and does not say

**What it says.** For BAD 2.0, the within-series percentile of adsorbed amount cannot be
predicted from amino-acid composition, aromatic content, or sequence length, for either an
unseen protein or an unseen study, by the three experts tested.

**What it does not say.**
* It does not say the mechanistic model is useless. The "mechanistic" expert here is a
  *single feature* (aromatic fraction) used as a stand-in, not the SystemState + Patch
  model. The real mechanistic branch scores patch-surface complementarity, which none of
  these three features computes.
* It does not say the deep expert is useless. No pretrained-embedding expert was in this
  run; `composition ridge` is not a protein language model.
* It does not say BAD is uninformative. BAD's variation is largely *context* — pH, ionic
  strength, concentration, surface — and the earlier context-response finding stands.
  What is unpredicted here is the **protein-rank** axis, and BAD's protein axis is 18
  proteins wide.
* It does not say fusion is impossible. It says fusion over *these* experts on *this*
  target is unsupported.

**The real limitation is now measurable.** One protein (P02768, human serum albumin) holds
422 of the 845 usable records — **49.9%**. The unit-concentration check
(`unit_concentration`, normalised Herfindahl) exists because counting 19 units is
misleading when one of them is half the data.

---

## 6. Design decisions worth keeping

**Targets come from beside the sample, never written into it.**
`fuse_experts(..., targets={sample_id: value})`. A `DatasetSample.label` is the number the
source measured; a fusion target derived from it is a separate fact. Mutating `label` to
carry a percentile was the first implementation and it was wrong — it would have silently
corrupted the mg/m² values for anything downstream.

**`beta >= 0` is enforced, and the intercept is fitted under the same rule.** A negative
weight means "this expert's evidence is reversed", which is a claim about the physics
rather than a fitting convenience, and it destroys interpretability because raising an
expert's score would then lower the prediction. `test_reversing_an_experts_signal_does_not_
earn_it_negative_weight` locks this in: an expert fed an inverted signal may contribute
zero, never a negative coefficient.

**Three independent feasibility gates.** Enough units (`MIN_UNITS_FOR_FUSION = 8`), enough
samples per expert (`4 * n_experts`), and no excessive concentration
(`MAX_UNIT_CONCENTRATION = 0.25`). The dominance check refuses at 50%, and the measured
49.9% passes it — which is why the concentration measure was added rather than relying on
the crude share alone.

**Units come from `datasplits.build_groups`.** The same grouping the evaluation uses, so
there is one definition of "independent" in the project rather than two.

**No fallback average.** `fuse_one` returns `None` when there is no fitted fusion. There is
no such thing as falling back to an unweighted mean, because that would be a fusion nobody
validated.

---

## 7. Next, in order of information gained

1. **Feed the real mechanistic expert** (SystemState + patches) into this harness instead
   of aromatic fraction. This is the highest-value run: it is the only expert not yet
   actually tested, and its features are the ones the physics says should matter.
2. **Add a pretrained-embedding expert** on the same 845 records with the same folds. ESM
   already scores 0.785 protein-held-out on PLA's 244 proteins, so the question is whether
   it survives on BAD's 18.
3. **Report the four generalisations separately**, as previously planned: unseen protein,
   unseen material, unseen study, unseen protein+material.
4. Only then revisit fusion. If no expert carries signal, no weighting scheme will help,
   and the honest deliverable is three experts side by side.
