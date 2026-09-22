# PM-1 — the frozen P×M interaction test, executed once

Session: `CONDITIONAL-PROTEIN-MATERIAL-GATE-PM-20260921`
Protocol: `config/pm1_protocol.json` (amended per the PI review of 2026-09-21), documented in
`docs/PM1_PROTOCOL.md`. Result artifact: `outputs/pm1/pm1_results.json`. Console:
`outputs/pm1/pm1_console.txt`.

Every number below is from that artifact. Where a number changed during execution — and several
did — the change and its cause are recorded rather than overwritten.

---

## 1. Verdict

**FAIL under the frozen rule.**

    mean d = MSE_additive - MSE_interaction        +0.08836
    paired bootstrap over 137 homology components  observed +0.03512, 95% CI [-0.03985, +0.11829]

The failing clause is the bootstrap lower bound: the interval contains zero. Every other frozen
PASS clause holds.

| clause | value | holds |
|---|---|---|
| `d > 0` | +0.08836 | yes |
| bootstrap lower bound above 0 | −0.03985 | **no** |
| ≥ 4 of 5 repeats positive | 5 of 5 | yes |
| observed above the permutation null's 95th | +0.08836 > +0.00342 | yes |
| no single protein carries it | mean without the largest contributor +0.02056 | yes |
| no single fold carries it | mean without the best fold +0.07924 | yes |
| positive control recovered | d = +0.23238, 5/5 folds | yes |
| negative control does not win | d = −0.00749 | yes |

## 2. What the verdict does and does not say

**It says:** at this sample size, under this protocol, with this frozen representation, the
additive account `g(P) + h(M)` and the interaction account `g(P) + h(M) + q(P,M)` are **not
distinguishable** on a paired comparison over the same held-out cells.

**It does not say that the interaction is absent.** Three facts push against that reading:

* the point estimate is positive in **5 of 5 repeats** and in **21 of 25 folds**;
* the observed statistic is far above a 200-draw permutation null (+0.08836 against a 95th
  percentile of +0.00342);
* the positive control, which injects a material-specific interaction of 0.5 SD, is recovered at
  `d = +0.23238` in every fold — so the protocol detects an injected interaction about 2.6x the
  size of the observed one.

**It does not say anything about the protein encoder.** Gate P is INCONCLUSIVE; the adequacy of
the frozen ESM-480 representation is unresolved. This run may not be used as evidence against it,
and it may not be answered by changing it.

**Which category, per the protocol's A/B/C discipline.** Not A. The positive control was
recovered, the negative control did not win, the leakage oracle confirms the metric sees a real
effect, the firewall verified with zero violations, and no cell was imputed. The evidence leans
**B — experimental-design limitation**, in a form the run now measures: about 80% of the cells come
from the 21 proteins detected on all seven material states, and the high-completeness sensitivity
subset (21 proteins, target sd 3.13 against the primary set's 2.45) gives `d = +0.124` with 18 of
25 folds. The per-cell signal is consistent; the per-protein spread is too wide to resolve it.

## 3. The tensor, as run

```
proteins            146   (after identity, the 6 unresolved accessions, and >= 2 observed states)
material states       7   PVC, PP, PA, PET, PLA, PS100, PS1000
observed cells      661 of 1022
target              mean 21.5717  sd 2.4540  range [16.688, 34.333]
centred target      sd 1.0346
dropped by the minimum-observation rule   19
```

Material-wise coverage, which is also the detection-depth confound:

| material | PS1000 | PVC | PS100 | PP | PET | PA | PLA |
|---|---|---|---|---|---|---|---|
| proteins observed | 87 | 66 | 109 | 117 | 121 | 137 | **24** |

Per-protein number of observed material states: 26 proteins on 2, 23 on 3, 19 on 4, 25 on 5,
32 on 6, 21 on all 7.

## 4. The split, as verified

| item | value |
|---|---|
| sequences resolved | 165 of 171 single-accession entities; sha256 provenance recorded |
| excluded | 6 unresolvable accessions; never substituted, never imputed |
| pairs examined | 13,530 |
| edges at or above `S_short = 0.30` | 12 |
| connected components | 153 (141 singletons, 12 pairs) |
| **max cross-fold `S_short`** | **0.2639** |
| **violations across all five seeds** | **0** |
| outer folds / repeats | 5 × 5, seeds 20260921 … 20260925 |

## 5. Penalties selected, per the amended grid

Both models were offered exactly `α = 10^−4 … 10^6`, 21 half-decade values, with the same grouped
inner splits.

```
additive     0.01 ×1, 0.316 ×1, 10 ×1, 31.6 ×1, 100 ×1, 316 ×1, 1000 ×1, 10000 ×2, 1e6 ×16
             → 16 of 25 folds selected the grid's upper edge  (boundary observation)
interaction  3.16 ×2, 10 ×19, 31.6 ×4
             → no boundary selection
```

The additive model's preference for very heavy shrinkage (or the grid's edge) is a **boundary
observation**, reported because the amendment requires it and **not** a licence to extend the
grid. It is consistent with the additive model having almost no protein-specific signal to fit:
its per-repeat MSE is identical to the last decimal across all five seeds (1.068686), which is
what a model that has shrunk to a constant per-material offset would produce. The interaction
model, by contrast, uses a mid-grid penalty and varies across seeds.

## 6. The primary comparison

| seed | MSE additive | MSE interaction | d |
|---|---|---|---|
| 20260921 | 1.068686 | 0.976975 | **+0.091710** |
| 20260922 | 1.068686 | 0.990900 | **+0.077785** |
| 20260923 | 1.068686 | 0.974903 | **+0.093782** |
| 20260924 | 1.068686 | 0.950276 | **+0.118409** |
| 20260925 | 1.068686 | 1.008586 | **+0.060099** |

Secondary: mean within-protein Spearman ρ, additive `−0.0336`, interaction `+0.0289`, with the
interaction ranking better in 17 of 25 folds.

## 7. Uncertainty and the null

```
paired bootstrap over 137 homology components, 2000 resamples, seed 20260921
  observed +0.03512   CI [-0.03985, +0.11829]

permutation null, 200 draws, seed 20260921, first declared outer seed
  median -0.00148   95th +0.00342   min -0.04083   max +0.01237
```

The per-cell statistic (+0.08836) and the per-protein statistic (+0.03512) differ. They are not
the same quantity: the first averages over all 661 held-out cells, the second averages over
proteins and therefore weights each protein equally regardless of how many material states it
was observed on. The bootstrap uses the per-protein form, which is why it is the wider and less
favourable of the two. Both are reported; the frozen success clause references the bootstrap.

## 8. Controls

| control | result |
|---|---|
| positive: injected 0.5-SD interaction | `d = +0.23238`, recovered in 5/5 folds |
| negative: material labels permuted within protein | `d = −0.00749`, 1/5 folds, no win |
| leakage oracle (fitted with the held-out truth in hand) | MSE 3.0e−29 against additive 1.0706 |

## 9. Material influence

Leaving one material state out at a time, single repeat:

| removed | d | folds favouring interaction |
|---|---|---|
| PA | +0.0544 | 5/5 |
| PET | +0.0970 | 5/5 |
| PLA | +0.0125 | 4/5 |
| PP | +0.0827 | 4/5 |
| PS100 | +0.1143 | 5/5 |
| PS1000 | +0.1116 | 5/5 |
| PVC | +0.0815 | 4/5 |

The estimate survives removing any single material state, but `PLA` — the state with only 24
observed proteins — reduces it almost to zero. That is the detection-depth confound acting
directly, and it is the clearest single piece of category-B evidence in the run.

## 10. Dominance

```
proteins with a paired difference      146   (137 homology components)
mean +0.03512   median +0.00433   sd +0.47037
largest single protein's share of the total   0.419
mean without the largest contributor   +0.02056
mean without the best fold             +0.07924
```

No single protein and no single fold carries the result: the largest single contributor accounts
for 42% of the summed differences yet removing it leaves the mean at +0.02056, and removing the
best fold leaves +0.07924. But the per-protein spread (sd 0.470) is more than thirteen times the
per-protein mean — the dispersion problem stated numerically.

## 11. Claims

**Allowed by this result.**

* Under the frozen protocol, on this deposit, the interaction model does not add measurably
  transferable information for unseen proteins across known material states beyond the additive
  account.
* The protocol demonstrably detects an interaction of about 2.6x the observed size, so this is a
  statement about resolution, not about a pipeline that cannot see anything.
* The apparatus claims: the homology firewall verified, the grid was common to both models, no
  cell was imputed, models were scored on identical cells.

**Not allowed.**

* "P×M interaction does not exist" — not established, and contradicted in direction by 5/5
  repeats and a null that the observation clears.
* Any claim about a **causal material-chemistry effect**, a universal P×M law,
  **unseen-material generalisation**, direct adsorption affinity, or **batch-independent material
  effects**. Material is perfectly confounded with run order in this deposit.
* Any claim about the protein encoder, in either direction. Gate P is INCONCLUSIVE.
* Any claim about human plasma, adsorption, binding probability or removal.

**Not permitted as a response.** Changing the encoder, the material encoding or the architecture;
adding attention, a GNN, a mechanistic prior, an analog expert or a material expert; substituting
material descriptors until the interaction wins; replacing the held-out comparison with an easier
one; or reporting an in-sample statistic instead. Each is a new branch and needs its own freeze
and a PI decision.

## 12. Execution history — what was wrong, and what it cost

Recorded because a result whose run history is hidden cannot be audited. The frozen quantities —
folds, inner splits, grid, eligibility, statistic, decision rule — never changed. The code that
computes them did, four times.

| attempt | outcome |
|---|---|
| 1 | crashed after the primary statistic: a permutation-null function was referenced but never written |
| 2 | primary reproduced; aborted in the null because the interaction fit solved a 3360-column Gram matrix that is ~98% structural zeros — ~50x slower than the mathematics requires |
| 3 | a dry-run harness was added and found a second defect (an `lstsq` receiving NaNs). The run had been dying in *controls*, after hours of null, twice |
| 4 | **a reporting defect**: `within_protein_variance` was the pooled variance of the centred matrix rather than the mean of per-protein variances. It had produced a report showing a *zero* shared material component beside a table of non-zero material contrasts. Corrected, and the report regenerated |
| 5 | **a stale-cache defect**: the primary stage was loaded from a cache written by an earlier code path whose fold payload carried only part of the held-out rows. The primary statistic was unaffected, but the bootstrap resampled 31 proteins instead of 137 components, and the dominance check saw 31 |
| 6 | **an indexing defect**, found while repairing it: `per_protein_difference` indexed fold-local positions as if they were dataset rows, so 146 proteins collapsed to 31 even from a complete payload |
| formal | all seven stages, one code version, no cache reuse |

**What the primary statistic's stability shows, and does not.** It printed `+0.08836` on five
separate invocations spanning every code change above. That is determinism, not correctness — a
wrong statistic would also be stable. The correctness argument is separate: the statistic is a
difference of squared errors between two models that each predict a matrix constant along the
all-ones direction, scored against the same truth, so any shift of the truth by a
constant-per-row multiple of the all-ones vector cancels exactly
(`tools/_pm1_invariance_probe.py` measures this).

**One claim made during this work was false and is corrected rather than deleted.** A report draft
asserted that `np.nanmean(values, axis=1, keepdims=True)` broadcast along the wrong axis and
produced row-constant output. It does not: NumPy broadcasts the `(n, 1)` offset along the columns
and the result is correctly centred. `docs/PM0_IDENTIFIABILITY_AUDIT.md` §5.2 keeps the wrong
account on the record, with the reason it survived.

## 13. Method gap in this run, stated rather than hidden

The protocol's secondary-metric list asks for "per-fold Spearman ρ between predicted and observed
held-out values, reported per fold and as a test-size-weighted mean". What §6 reports is the
**within-protein** ρ, and the between-protein form is not reported. The reason is that the target
is protein-centred, so a pooled correlation across proteins would measure the between-protein
level differences that centring removed; the between-protein form would need predictions in the
original abundance scale, which this protocol does not carry. This is a gap in the delivered
report against the protocol's own list, not a change to the protocol, and no frozen clause refers
to it.

## 14. Reproducing

```powershell
python tools/pm1_firewall.py          # sequences, graph, components, fold verification
python tools/pm1_run.py --preflight   # apparatus and provenance; evaluates no outcome
python tools/pm1_run.py --dry-run     # every stage on synthetic input, no real number
python tools/pm1_run.py               # the frozen run (~90 min; the 200-draw null dominates)
python tools/pm1_head_selftest.py     # the head's algebra, synthetic only
```

Delete `outputs/pm1/pm1_stage_*.json` before any re-run. The caches now carry a fingerprint of the
estimator that produced them and a mismatch is refused, but a cache written before that guard
existed is not self-describing.
