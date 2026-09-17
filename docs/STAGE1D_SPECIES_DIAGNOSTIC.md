# Stage 1D — species / processed-data shortcut diagnostic

```
session   MORINGA-STAGE1D-SPECIES-SHORTCUT-DIAGNOSTIC
question  is the amine signal a protein-specific surface response, or a species shortcut?
verdict   A — the species shortcut is WEAKENED, and the signal is not explained by it
```

No model was trained, no protocol parameter changed, and no module was added. The contrast
definition, the frozen ESM representation, the ridge head, alpha, the homology firewall and
the metric are the ones Stage 1 used; the diagnostic imports them from the Stage 1 runner
rather than re-typing them. Artifacts: `outputs/stage1/stage1d_results.json`,
`outputs/stage1/stage1d_species_audit.json`.

---

## 1. The confound is real, and the audit confirms it

The concern was concrete. The corona forms in **fetal bovine serum**, while the identification
database is **bovine + porcine** because porcine pepsin and pancreatin belong to the
gastrointestinal digestion protocol. The source keeps a protein if it has ≥2 valid values in
**any** condition, then imputes the whole processed matrix. So a porcine protein biologically
absent from a serum-only sample can still appear there carrying imputed values — and a protein
language model encodes taxonomic information, so an embedding could reach Δ through species
identity rather than surface chemistry.

The eligible set is **200 Bos taurus and 71 Sus scrofa** (26% porcine). The low-mode audit:

| species | serum-only low-mode | digested low-mode | serum-only mean log2 |
|---|---|---|---|
| Bos taurus | 21.2% | 59.3% | 25.94 |
| **Sus scrofa** | **80.2%** | 42.2% | **20.36** |

Per protein, in serum-only conditions:

| | bovine | porcine |
|---|---|---|
| median low-mode fraction | **0.0%** | **100.0%** |
| proteins fully in the low mode | 10 / 200 | **38 / 71** |
| proteins clear of the low mode | 116 / 200 | **3 / 71** |

The pattern is exactly what the provenance predicts and it **inverts between conditions**: the
porcine proteins are low-mode where porcine digestion reagents are absent (serum) and
prominent where they are present (digested). That is not a biological serum corona behaving
oddly; it is the digestion reagents showing up in the digested samples and their near-absence
from serum being filled in.

> The correct reading is **not** "porcine proteins are in the serum corona". A Sus scrofa
> accession in a serum-only condition does not mean a porcine protein was present.

## 2. But species membership carries almost none of the target

The strongest test of the shortcut hypothesis is not whether the confound exists — it does —
but whether a taxonomic label alone reproduces the target structure.

| quantity | amine | carboxyl |
|---|---|---|
| variance of Δ explained by species (η²) | **0.0003** | 0.0015 |
| bovine mean Δ / sd | +0.2333 / 4.4280 | −0.1717 |
| porcine mean Δ / sd | +0.3949 / 2.9853 | −0.0268 |

**Species explains 0.03% of the amine target's variance.** The within-species spread (sd 4.43
bovine, 2.99 porcine) dwarfs the between-species mean difference (−0.16). Whatever Δ measures,
it is overwhelmingly a within-species quantity.

**Species-only diagnostic baseline**, a one-bit taxonomic label predicting each test protein
from its species' training-fold mean, evaluated with the identical folds and metric:

| | value |
|---|---|
| aggregate ρ̄ | **−0.0717** |
| per-fold ρ | +0.1376, +0.1353, −0.0676, −0.3791, −0.1826 |

Not a candidate model — a bound. And it scores slightly negative, with the sign flipping
across folds. A taxonomic label does not rank these proteins.

## 3. The frozen diagnostic: bovine-only

**Subset construction was label-blind.** Eligibility used species identity and the existing
single-sequence rule only; no Δ label was consulted. The subset has **its own homology
components and its own component-level folds**, rebuilt from the recorded exact alignments
within the subset — the full set's folds with rows deleted would no longer satisfy the
firewall, so that shortcut was deliberately not taken.

| | mixed-species (Stage 1 reference) | **bovine-only** |
|---|---|---|
| proteins | 271 | **200** |
| components | 229 | **176** |
| fold sizes | 54/54/54/54/55 | **40 × 5** |
| components spanning a fold | 0 | **0** |
| max cross-fold S_short | 0.253 | **0.2929** (still < 0.30) |
| per-fold ρ_k | +0.4923, −0.0683, +0.3113, +0.4712, +0.3449 | **+0.5266, +0.5856, +0.4077, +0.6462, +0.3917** |
| **pre-declared weighted aggregate** | +0.3104 | **+0.5116** |
| null 95th percentile | 0.0840 | **0.1253** |
| null draws ≥ observed | 0/200 | **0/200** |
| positive folds | 4/5 | **5/5** |
| single-fold driven | no | no |
| across 3 partitions | +0.3104, +0.2983, +0.3363 | **+0.5116, +0.4852, +0.4441** |
| RMSE vs mean baseline | 3.9844 vs 4.0290 (3/5 folds); **1.1%** | 3.8251 vs 4.3654 (4/5 folds); **12.4%** |

The Stage 1 numbers are reproduced exactly, which is the reference check that the diagnostic
did not disturb the apparatus (+0.3104, null 95th 0.0840, per-fold values identical).

## 4. Verdict: **A — species shortcut weakened**

Three lines of evidence, pointing the same way:

1. **Species explains η² = 0.0003 of the target.** A shortcut has almost nothing to exploit.
2. **A species-only predictor scores ρ̄ = −0.0717**, i.e. it does not rank these proteins.
   Removing the porcine proteins is therefore not removing the source of the signal.
3. **Removing them makes the signal stronger, not weaker** — ρ̄ +0.3104 → **+0.5116**, every
   fold positive, three partitions in +0.44…+0.51, and the RMSE gap against the mean baseline
   widens from 1.1% to 12.4%.

If the amine result were a species shortcut, bovine-only should have collapsed. It did not.

### One portion of the concern survives, and must be carried forward

The bovine proteins are **not** unimputed. They are 21.2% low-mode in serum-only, with 10 of
200 fully in the low mode. So this diagnostic excludes the **species-linked** portion of the
processed-data concern; it does **not** exclude a **within-bovine imputation** confound.
That remains a live uncertainty and is the next thing worth testing, as the PI proposed.

Two further points of discipline:

* The **increase** from 0.3104 to 0.5116 was not predicted in advance and is reported as an
  observation, not as a pre-registered confirmation. The pre-registered quantity was the
  frozen amine endpoint, and this diagnostic was designed to test whether the *original*
  result survives, not to establish a larger one.
* The bovine-only split sits closer to the firewall: max cross-fold S_short **0.2929** vs
  0.253, against a threshold of 0.30. Still compliant, and tighter than the reference — worth
  stating because a subset that removed the porcine proteins also removed some of the
  sequence diversity that kept cross-fold similarity low.

## 5. Protocol discipline

| constraint | held |
|---|---|
| ESM checkpoint unchanged | yes — `facebook/esm2_t12_35M_UR50D`, 480-d, frozen |
| ridge head / alpha unchanged | yes — closed form, α = 1.0 |
| endpoint / contrast definition unchanged | yes — `registered_delta` = mean(modified) − mean(neutral) |
| homology threshold unchanged | yes — 0.30 short-normalised, re-verified per subset |
| evaluation metric unchanged | yes — within-fold ρ_k, test-size-weighted aggregate |
| partition seeds | same rule and same values as Stage 1 (20240917/18/19) |
| parameter search | **none** — no seed search, no alpha search |
| carboxyl rescue | **not attempted** |
| new backbone / mechanistic / material / analog module | **none** |
| deep-learning training | **none** — frozen embeddings and a closed-form linear head only |

## 6. What Stage 1D does not establish

* **Not a mechanism.** It shows the ranking signal is not a species artefact. It says nothing
  about what physical property of a protein drives Δ.
* **Not a magnitude result.** Ranking information, not calibrated amplitude — the same
  distinction as Stage 1, and the RMSE gap is still unstable per fold (4/5).
* **Not a within-species imputation clearance.** See §4.
* **Not a re-registered endpoint.** The bovine-only number is a diagnostic, not a new primary
  endpoint and not a basis for revising the frozen protocol.
