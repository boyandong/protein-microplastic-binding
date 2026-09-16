# Analog Expert

Status: **IMPLEMENTED · EXECUTED on the real reference bank · accuracy NOT EVALUATED**

`src/psbinder/analog.py`, exercised by `tools/analog_check.py`, tested by
`tests/test_analog.py`.

This is the third expert. The other two infer — one from mechanism, one from a learned
representation. This one does neither: it looks for a protein that has already been
measured on a comparable surface under comparable conditions and reuses that result.

It is the expert working scientists actually use, and the one most able to fool its own
evaluation, because it retrieves from the same pool it is scored against. Most of the
design below exists to close a specific way it could report a confident answer it did
not earn.

---

## 1. It is not sequence similarity

"Similar sequence implies similar adsorption" is false, and it is false in the cases this
project cares about. Lysozyme at pH 7 adsorbs to negatively charged sulfate polystyrene
microspheres and does not adsorb to bare polystyrene films; the *same protein* on the
*same polymer* gives opposite answers because the surface chemistry and the pH changed.

The kernel therefore multiplies independent axes:

```
K_i = Q_i · S_protein · S_surface · S_environment · [endpoint_i = endpoint_q]
```

| axis | form | what it enforces |
|---|---|---|
| `S_protein` | `exp(-((1-identity_eff)/0.35)²/2)` | sequence closeness |
| `S_surface` | hard gate, then penalty | a different polymer never matches |
| `S_environment` | mean of Gaussians on pH, log I, log c, T | conditions must be comparable |
| endpoint | hard indicator | a binding result is not evidence about corona |
| `Q_i` | mean of answered quality items | an unreplicated measurement counts less |

The endpoint gate is not a soft weight. Pooling a direct-adsorption measurement into a
corona query would be a category error, so it is a hard zero.

### Sequence coverage is part of similarity

`SequenceIdentity` carries identity **and** the coverage it was measured over, because a
perfect local match to a small part of the query is not a close relative:

```python
identity  = 1.00      # the aligned window is flawless
coverage  = 0.23      # but it is a fifth of the query
effective = 0.23      # what the kernel actually uses
```

Coverage is measured against the **query**, which is the right convention here: it is the
query whose behaviour is being predicted.

### "Not stated" is not "stated different"

The surface gate distinguishes three cases, and collapsing them was a real bug caught by
a test:

| case | meaning | result |
|---|---|---|
| `sulfate` vs `sulfate` | same stated chemistry | 1.0 |
| `sulfate` vs `none` | both stated, and different | **0.0** |
| `sulfate` vs `unspecified` | one source never said | 0.0 by default, 0.5 if `allow_unspecified_group` |

`none` is a *stated absence* of functionalisation — bare polystyrene. `unspecified` means
the source never recorded it. Treating them alike erases exactly the distinction the
lysozyme reference cases turn on. `allow_unspecified_group` exists so that the resulting
loss of recall is a visible, chosen trade rather than a silent one.

---

## 2. Outcomes are put on a named scale before they are averaged

An analog estimate averages the outcomes of its reference cases, so those outcomes must
be on one scale. In this bank they are not:

* a BAD record's label is an absolute surface concentration in mg/m², spanning more than
  four orders of magnitude across the bank and weighted by molecular mass, so it cannot be
  compared across proteins;
* a published observation's label is a word.

Averaging `0.0` with `1.25 mg/m²` produces a number whose unit is nothing at all. This was
observed in practice before the fix: the first working assessment returned `0.374` from a
qualitative `0.0` pooled with four concentration values around `1.3`.

### The conversion

BAD's headline number is "adsorbed amount of protein A on surface B at concentration C".
Within one experimental series the concentration sweep makes those records comparable, and
a record's **position within its own series** is a real dimensionless quantity:

```
percentile of this record's amount within its series
```

The series is progressively widened when a narrow one cannot support a rank —
`study × accession × surface`, then `study × accession`, then `study` — and the level
actually used is recorded on every converted case, because widening merges different
surfaces into one ranking scale and that is a weaker statement.

The transformation is defined **within** a series, so it moves no information across
series. It is an analysis choice, not a property of the data, and it is reversible: the raw
value and unit travel with every case.

| scale | meaning |
|---|---|
| `ordinal_within_series` | position in its own concentration series, 0–1 |
| `binary` | a genuine binary label |
| `qualitative` | `non_adsorbing` 0.0 · `weak` 0.33 · `adsorbing` 0.67 · `strong` 1.0 |

### One estimate, one scale

Cases on different scales are never pooled. The scale carrying the most weight wins and
the excluded scales are named in `reason`. A single number is only meaningful on one
scale, so `target_scale == "mixed"` is a bug, not a possible output.

Measured on the real bank: **765 of 860 BAD records** convert to `ordinal_within_series`;
15 cannot be placed on any scale (a lone point in its series) and are dropped **and
counted** (`incomparable_cases`) rather than coerced.

---

## 3. `N_eff` counts experiments, not records

The standard Kish effective sample size `(Σw)² / Σw²` answers "how many equally weighted
independent cases does this resemble" — and it is only valid if the cases are independent.
In this bank they usually are not.

The first working assessment reported `N_eff = 5.000` with `confidence = Medium` from five
cases. All five were **concentrations from one isotherm of one protein**. They are one
experiment, and the overselling ran in exactly the direction that makes an unsupported
prediction look well supported.

`effective_sample_size(weights, clusters)` treats every cluster as one unit at full weight.
With `cluster = the series the outcome came from`, those five records give:

```
n_cases = 5     n_eff = 1.000     n_independent_series = 1     confidence = Low
```

`n_eff_records` is still reported alongside, so the difference is visible rather than
hidden. Confidence cannot reach `Medium` on a single series.

---

## 4. The leakage firewall

A protein that appears in the reference bank would otherwise retrieve **itself**: kernel
≈ 1.0, prediction = its own label, presented as an independent analog. That is the most
direct form of leakage this component can commit.

Two mechanisms close it, at different levels:

1. **`ReferenceBank`** is the only thing an expert may read. Held-out identifiers are
   removed at construction (`hidden_ids`), so a hidden observation *cannot be retrieved
   because it is not there*. Attempts are recorded in `bank.blocked`. This is a property of
   the container, not a convention a caller must remember.
2. **`query_id`** withholds the query's own record for that call, and the count is reported
   as `withheld_cases`. When withholding leaves nothing, the reason says so explicitly:
   *"the only case close enough was the query's own reference record"* — rather than
   returning an empty result that looks like "no evidence exists".

Verified on real data: querying lysozyme on sulfate PS with its own observation and all 80
BAD lysozyme records withheld returns `prediction = None`, `withheld_cases = 1`.
Removing the withholding returns `n_cases = 1` with `weight = 0.50` — its own label.

---

## 5. What the real bank actually contains

Executed against BAD 2.0 plus the two curated lysozyme observations
(`python tools/analog_check.py`):

| quantity | value |
|---|---|
| bank size | 862 (860 BAD samples + 2 observations) |
| BAD records with a sequence | **860 / 860** |
| distinct proteins | 18 accessions |
| proteins with structure coverage ≥ 0.50 | 13 |
| outcome scales | 765 ordinal · 2 qualitative · 15 not comparable |

### BAD carries no sequence — it had to be resolved

BAD 2.0 reports a reference-structure PDB id and a protein name, **never a sequence**. With
an empty `sequence` field on all 860 records, every sequence-based component was silently
inert for BAD — there are only 19 distinct protein identities across the whole table, so
this was invisible in record counts.

`data/processed/bad_identity_sequences.json` resolves them via
PDB → SIFTS → RCSB polymer entity → UniProt canonical, and `load_bad2(identities=...)`
attaches the result. What it establishes is **sequence identity only**. The gap between a
canonical sequence and whatever the study actually put in the cuvette is carried in
`actual_construct` and in `reference_structure.coverage_of_canonical`, never smoothed away.
Known instance: `anti-hPSA` and `Immunoglobulin G` both resolve through PDB 1IGT to P01863,
which is correct at the structure level and does **not** establish that the two records
measured the same construct.

Structure coverage gates structure-derived features only — never identity. Six proteins
fall below the 0.50 threshold and keep their sequences: `1CHO` 0.05, `3M7P` 0.12, `1HLS`
0.19, `2RCJ` 0.25, `4ARX` 0.49, `P00709` 0.87 (fine). Insulin's 110-residue canonical
sequence is covered 0.19 because 1HLS contains only the B chain.

---

## 6. Measured result for the lysozyme query

Query: hen egg-white lysozyme, sulfate polystyrene particle, pH 7, I = 0.01 M.
Lysozyme's own observation and all 80 BAD lysozyme records withheld.

| | strict (`allow_unspecified_group=False`) | lenient (`=True`) |
|---|---|---|
| cases | 0 | 5 |
| prediction | `None` | **0.4166** on `ordinal_within_series` |
| `n_eff` | 0 | **1.000** |
| independent series | 0 | **1** |
| confidence | Low | **Low** |

Read it as: *one* reference isotherm (α-lactalbumin on poly(styrene), a 47.5%-identity
protein covering 21.7% of the query) places lysozyme slightly below the middle of that
series. That is what the evidence supports — **one experiment, and a weak match at that**.

### This is not a probability and not a validated predictor

`0.4166` is a weighted mean position within one study's concentration series. It is not a
probability, not a free energy, and not comparable to the mechanistic or deep scores. No
accuracy has been measured for this component: with one usable analog in the bank there is
nothing to evaluate it against. Reported honestly, the component's value today is that it
returns `None` and `n_eff = 1.0` when it has nothing, rather than a number.

---

## 7. Known limitations

* **Recall is the binding constraint.** One usable analog exists for a lysozyme-on-PS
  query. Nothing here changes that; it is a statement about the literature.
* **The strict surface gate discards most of the bank.** BAD often does not record a
  functional group, and the default refuses those cases. That is deliberate, and it is what
  makes the lysozyme distinction visible — but it costs recall, and the trade is only
  visible because the flag and its two measurements are reported side by side.
* **Protein similarity is a local alignment, not a phylogeny.** Two proteins at 47%
  identity may differ in exactly the loop that contacts the surface.
* **The cluster key is the series, which assumes total within-series dependence.** That is
  the conservative choice when the correlation is unknown, and it can understate support
  for genuinely independent records that happen to share a study.
* **No accuracy figure exists.** Not evaluated, not "good".

## 8. Not yet done

* Fuse the three experts, out-of-fold, with `β ≥ 0` — or report them side by side if the
  data cannot support a fit (`expertfusion.py`, not written).
* The five-dimensional uncertainty `U = (U_model, U_analog, U_domain, U_input, U_disagreement)`
  replacing the single confidence string.
* An automated test that a model-only prediction is **unchanged** when a test outcome enters
  the outcome store, as the end-to-end form of the firewall.
