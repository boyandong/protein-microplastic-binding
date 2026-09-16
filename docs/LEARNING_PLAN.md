# Learning plan: what data the deep branch needs, and the rules it must obey

Current state: **`insufficient_data`**. The learned branch is implemented, trainable,
cached and tested, but it contributes exactly zero because no calibrated
protein-on-plastic adsorption dataset exists in this repository. This document
specifies what would have to exist before that changes.

Producing a good-looking number from a hand-made toy set would be worse than
reporting nothing, so nothing is reported.

## 1. Dataset schema

One row per measurement, matching `psbinder.observations.Observation`:

| field | notes |
|---|---|
| `observation_id` | stable, unique |
| `protein.accession` / `protein.sequence` | at least one; sequence is needed for the representation |
| `polymer`, `functional_group`, `surface_form`, `particle_diameter_nm` | the plastic actually used |
| `conditions.ph`, `ionic_strength_m`, `temperature_c` | required for a comparable row |
| `conditions.protein_concentration_mg_ml` | required |
| `conditions.plastic_concentration_mg_ml` or `surface_area_m2_per_l` | required to normalise |
| `conditions.incubation_time_h`, `buffer`, `solvent` | strongly preferred |
| `targets[]` | one entry per endpoint: `binding`, `aggregation`, `removal` |
| `quality` | see section 4 |
| `split` | `train` / `validation` / `test` / `external` |
| `provenance.citation` | mandatory; the loader rejects a record without it |

## 2. Endpoints stay separate

Binding, aggregation and removal are separate targets and are never merged. A study
that measured binding says nothing about removal, and `removal` stays `Unknown`.
Any row with conflicting endpoints is stored as separate targets, not as one label.

## 3. Cross-study measurements are not concatenated into one number

One study reports an adsorbed amount, another a fluorescence quenching percentage,
another corona abundance. These are not the same quantity and must not be linearly
mapped onto a shared 0-100 scale. Three modelling targets are supported instead:

1. **within-study ranking** — the primary target. Within one study the measurement is
   internally consistent, so `A > B > C` is meaningful even when absolute units are not.
   This is a pairwise/listwise ranking objective.
2. **classification** — adsorbing / non-adsorbing, only when the study defines a
   threshold and reports enough detail to place a row on one side of it.
3. **quantitative regression** — only within a group of rows sharing units, assay and
   normalisation. Never across groups.

## 4. Evidence quality

Each row records: direct measurement, quantitative, controls, replicates, assay
described, conditions complete, raw data available, independently replicated. The
score is a weighted mean over answered items and is reported alongside the
prediction. This is a reproducibility and completeness assessment, **not** a
judgement about whether a paper is correct.

## 5. Splits: no leakage

Split by **protein family** and by **study**, not randomly:

* random splits put homologous proteins in train and test, which inflates apparent
  performance and is the single most common way this kind of project produces a
  misleading result;
* a study contributing rows to training cannot later be presented as independent
  validation evidence.

`assert_no_split_leakage()` reports any system appearing in more than one split, and
the run manifest records the split counts and warnings. Grouping keys to use, in
order of preference: UniProt family, then sequence identity clustering (for example
30% identity clusters), then organism.

Held-out shift tests worth running once data exists: unseen polymer, unseen surface
functionalisation, unseen pH/ionic-strength regime, unseen protein family.

## 6. The diagnostic cases stay out of training

The lysozyme cases are kept as `external`. They are the clearest available examples
of a mechanism the current model does not capture, and they can only serve that
purpose while they remain unseen by any fitted model.

## 7. What to train first

Smallest useful thing, in order:

1. **Residual head on frozen representations.** The head here is a two-layer MLP with
   a bounded output. Freeze the representation, train only the head. If the residual
   stays near zero on held-out protein families, that is a real and useful negative
   result: the prior already explains the data.
2. **Only then** consider unfreezing any part of the backbone.
3. **Ensemble for uncertainty.** 5 members, different seeds, spread reported as the
   model-uncertainty component. This is the cheapest honest uncertainty estimate.

Do not train a large transformer from scratch. The value is in the fusion, the
provenance and the conflict analysis, not in re-deriving protein representations.

## 8. Acceptance criteria before the branch may contribute

A trained head may only be loaded and allowed to affect the prediction when all of
the following hold:

* at least several hundred independent measurements spanning multiple polymers and
  multiple protein families;
* family- and study-held-out evaluation reported, not random-split;
* the residual's contribution is reported per prediction, never hidden inside a
  single number;
* the prior remains reported unchanged next to the fused result;
* calibration is measured (reliability curve or Brier score), not asserted;
* rows used for training are excluded from the evidence digest used to validate the
  same predictions.

Until then the load path exists (`--deep-model`) but the default state is
`insufficient_data` and the residual is exactly zero.

## 9. What a disagreement would mean once training exists

If a class of proteins consistently shows

```
prior = Low      deep = High      experiment = High
```

that is **not** a model failure. It is a candidate new mechanism, and the system
should surface it as such: the residual is large and systematic, the prior does not
explain it, and the mechanism branch can be extended or replaced for that class.
That signal is the reason the residual pathway exists at all.
