# Provenance — Brouwer et al. 2024 PS protein-corona dataset

Retrieved: 2026-09-16. Status: **AUDITED, sub-analysable, not yet ingested.**

## 1. Source

| field | value |
|---|---|
| citation | Brouwer H, Porbahaie M, Boeren S, Busch M, Bouwmeester H. *The in vitro gastrointestinal digestion-associated protein corona of polystyrene nano- and microplastics increases their uptake by human THP-1-derived macrophages.* Particle and Fibre Toxicology 21:4 (2024) |
| DOI | [10.1186/s12989-024-00563-z](https://doi.org/10.1186/s12989-024-00563-z) |
| PMID / PMCID | 38311718 / PMC10838446 |
| license | CC BY (article); figshare items are CC BY + CC0 |
| institution | Wageningen University & Research; EU project PLASTICHEAL |
| dataset DOI | [10.6084/m9.figshare.c.7059092](https://doi.org/10.6084/m9.figshare.c.7059092) |
| dataset record | https://research.wur.nl/en/datasets/the-in-vitro-gastrointestinal-digestion-associated-protein-corona/ |

## 2. Files retrieved

Both retrieved from figshare with MD5 verified against the API-reported checksum.

| file | bytes | MD5 | figshare item | verified |
|---|---|---|---|---|
| `12989_2024_563_MOESM2_ESM.xlsx` | 291,708 | `dc0b430083de1cad2223a685a9d6161e` | [10.6084/m9.figshare.26676755.v1](https://doi.org/10.6084/m9.figshare.26676755.v1) | ✅ match |
| `12989_2024_563_MOESM1_ESM.docx` | 2,626,900 | `6d2fe1d2573ddab029a12ff53e171c46` | [10.6084/m9.figshare.26676752.v1](https://doi.org/10.6084/m9.figshare.26676752.v1) | ✅ match |

Download URLs:
`https://ndownloader.figshare.com/files/48518213` (MOESM2),
`https://ndownloader.figshare.com/files/48518207` (MOESM1).

Additional file 2 is described by figshare as *"Raw proteomics data and differential
expression analysis"*. Additional file 1 is supplementary figures.

**No ProteomeXchange/PRIDE deposition exists for this study.** Repeated searches found no
`PXD` accession; the figshare collection is the only data. This matters because the
supplementary workbook is **already imputed** (see §5) and there is no deposited
`proteinGroups.txt` to recover the pre-imputation matrix from.

## 3. What was NOT retrieved, and why

* **The published PDF** was not fetched. The publisher redirects through an authentication
  host and the Research Square preprint is served as `application/pdf`, which the fetch
  tool cannot decode. All statements about the study below come from the **open-access full
  text at [PMC10838446](https://pmc.ncbi.nlm.nih.gov/articles/PMC10838446/)**, which was
  read directly and is the version of record.
* **No full text was obtained for the 7-particle characterisation tables beyond Table 1,
  2, 3 and 4**, which were read from the PMC full text.

## 4. Design as recorded in the source

Seven particles are described (Table 1): PS50, PS100, PS100(+), PS100(−), PS200, PS500,
PS1000. Four treatment states are defined (Table 3): pristine, digested, serum-coated,
digested+serum-coated. Corona proteomics used the serum-coated and digested+serum-coated
states. Samples were measured in triplicate; protein identification and LFQ used
MaxQuant + Perseus, with non-bovine/non-porcine proteins removed, requiring ≥2 valid values
per condition.

## 5. Audit findings

Full output: `outputs/ps_corona_audit.txt`; machine-readable:
`outputs/ps_corona_audit.json`. Reproduce with `python tools/audit_ps_corona.py`.

### 5.1 Quantification level — **protein level** ✅

The `Raw data` sheet is a MaxQuant `proteinGroups`-style table: one row per protein group,
280 rows, with 24 LFQ intensity columns and 45 annotation columns. It also carries the four
per-particle t-test result blocks (p-value, q-value, Difference, Test statistic).

This is protein-level quantification, **not** PSM-level. That is precisely the property
PXD032162 lacked, and it is why this dataset was worth retrieving.

### 5.2 Value scale — **log2, not linear** ⚠

Values span **15.98 to 37.95**. The maximum is 2^37.95, the expected ceiling for a MaxQuant
log2 LFQ value; a linear intensity column would reach 1e10 or more. The values are
log2-transformed.

Documenting this because it is an easy and severe mistake: treating these as linear
intensities would misstate every ratio by orders of magnitude.

### 5.3 Protein dimension and species — **bovine and porcine, no human** ❌

| species tag | rows |
|---|---|
| `BOVIN` (Bos taurus) | 210 |
| `PIG` (Sus scrofa) | 74 |

The corona forms in **fetal bovine serum** plus **porcine digestive fluid**, and the
paper's pipeline explicitly removed non-bovine/non-porcine proteins. There are **zero human
proteins**.

**Consequence.** This dataset predicts the adsorption of **cow and pig** proteins to
polystyrene. The repository's existing corona datasets (PXD018160, PXD032162, PXD060795,
PXD061584) are human plasma and bovine serum respectively, and PXD061584 was already
flagged as bovine and not poolable with human plasma. **This dataset is in the same
category: it must never be silently pooled with the human corona data**, and any model
trained on it carries a species-specific label.

### 5.4 Fitted design

| axis | width | levels |
|---|---|---|
| protein | 280 | bovine/porcine |
| nominal size | **2** | 100, 1000 nm |
| surface charge | 3 | neutral, positive (amine-modified), negative (carboxyl-modified) |
| treatment | 2 | serum, digested+serum |
| replicate | 3 | per condition |
| **total conditions** | **8** | 24 LFQ columns |

**Only PS100 and PS1000 appear in the quantitative matrix.** PS50, PS200 and PS500 are
described in the paper but absent from this supplement, so the "many sizes" axis is
**two points wide, not seven**.

Zeta potentials are **not** reported. Charge identity rests on the manufacturer's
modification chemistry (amine for positive, carboxyl for negative), not on a measured
ζ. Hydrodynamic sizes are given in Table 4 (e.g. PS100 pristine z-avg 109 ± 1 nm;
PS100(+) pristine 1494 ± 214 nm, i.e. the nominally 100 nm animated particles are far
larger than nominal and heavily aggregated).

### 5.5 Imputation — **the matrix is pre-imputed, and differentially so** ❌

Zero missing cells out of 6720. The pooled log2 histogram is bimodal:

```
   17.98- 18.98    968  ########################
   18.98- 19.98   1340  #################################   <- imputation mode
   19.98- 20.98    567  ##############
   20.98- 21.97     86  ##                                  <- valley
   21.97- 22.97     78  #
   22.97- 23.97    160  ####
   ...                                  <- broad abundance mode rises from here
```

A narrow tall peak at the bottom separated from the abundance mode by a sparse valley is
the signature of Perseus *"imputation from a normal distribution with downshift"*, which the
paper describes. **1,340 of 6,720 cells (19.9%) sit in the imputation mode and are not
measurements.**

The imputation is **not uniform across conditions**:

| condition | imputed |
|---|---|
| `Ser_100_pos` | 15.7% |
| `Ser_100` | 16.1% |
| `Ser_1000` | 16.1% |
| `Ser_100_neg` | 18.2% |
| `DIG_SER_100_pos` | 20.4% |
| `DIG_SER_100_neg` | 22.1% |
| `DIG_SER_1000` | 24.6% |
| `DIG_SER_100` | 31.4% |

* within serum: 15.7–18.2% (spread **2.5** points)
* within digested+serum: 20.4–31.4% (spread **11.1** points)
* between treatments: 16.5% vs 24.6% (**1.49×**)

Digestion increases missingness, **every** digested condition exceeds **every** serum
condition, and imputed values sit near the detection limit. A
serum-versus-digested comparison is therefore confounded with the imputation: part of any
apparent digestion effect *is* the imputation.

The within-digested spread is also wide, so contrasts inside the digested group carry the
same risk in weaker form.

### 5.6 Contrasts that survive the audit

| contrast | verdict |
|---|---|
| charge at 100 nm **within serum** (neutral / pos / neg) | **usable** — imputation even to 2.5 points |
| size 100 vs 1000 nm within serum | usable, but only 2 levels |
| charge or size within digested+serum | **risky** — imputation spread 11 points |
| serum vs digested+serum as a quantitative effect | **unusable** without the pre-imputation matrix |

Charge ordering is robust to the imputation decision. Spearman correlation of protein
abundance between charge variants, computed on measured cells only versus including
imputed cells:

| comparison | measured only | including imputed |
|---|---|---|
| serum, neutral ~ positive | +0.497 (n=220) | +0.565 (n=280) |
| serum, neutral ~ negative | +0.912 (n=212) | +0.883 (n=280) |
| digested+serum, neutral ~ positive | +0.585 (n=185) | +0.562 (n=280) |
| digested+serum, neutral ~ negative | +0.733 (n=179) | +0.621 (n=280) |

The sign and rough magnitude of each comparison survive dropping the imputed cells, so the
*ordering* conclusion does not depend on the imputation.

## 6. Verdict and registered use

**Retained as training data, reduced to a strictly limited auxiliary surface-response task.
Not downgraded to evidence-only.**

Being non-human is not by itself disqualifying. What limits the use is the combination of a
species/biofluid domain shift, the pre-imputation, and an incomplete factorial design — not
the species alone.

### 6.1 Design, as actually measured

The proteomics design has **four particle states**, not a full size × charge grid:

```
S = {100_N, 100_+, 100_-, 1000_N}     T = {serum, digested+serum}
```

Identifiable:

* **charge response at 100 nm** — `100_N → 100_+`, `100_N → 100_-`
* **size response for neutral PS** — `100_N → 1000_N`

**Not identifiable: the size × charge interaction.** `1000_+` and `1000_-` were never
measured, so there is no second size level for either charged state. This is an empty cell
of the design, not a data shortage, and comparing the two marginal effects and calling the
difference an interaction would manufacture a result from it.

An earlier summary in this project described the design as `{100,1000} × {neutral,pos,neg}`,
which implies a full 2 × 3 grid and therefore implies the interaction is available. That was
wrong. The error is corrected here and the limit is now enforced in code rather than
documented for people to remember.

### 6.2 Registered schema

Encoded in `src/psbinder/pscorona.py` (`dataset_card()`), tested in
`tests/test_pscorona.py`.

```yaml
endpoint:            corona_surface_response      # not corona_enrichment abundance
supersedes:          corona_enrichment
evidence_level:      EXPERIMENTAL_INDIRECT
material:            polystyrene
species:             [Bos taurus, Sus scrofa]
biofluid:            fetal bovine serum + porcine digestive components
particle_states:     [100_N, 100_+, 100_-, 1000_N]
treatments:          [serum, digested+serum]
valid_training_slice: serum
primary_task:        surface_state_response_at_100nm
secondary_task:      neutral_size_response_100_to_1000nm
value_scale:         log2 LFQ intensity
replicates:          3
forbidden_uses:
  - direct_adsorption calibration
  - human corona calibration
  - serum_vs_digested quantitative effect
  - size_x_charge interaction
  - continuous size-response law
  - absolute binding affinity
  - pooling with human plasma corona data without an explicit domain term
```

`assert_identifiable()` refuses a confounded or nonexistent contrast at construction time,
and `build_contrasts()` refuses any treatment other than `serum`. The prohibition is in the
code path, not in a README.

### 6.3 What is learned is a response, not an abundance

The label is a **within-protein contrast**:

```
Δ_i = mean_r log2(LFQ)_i,state_a − mean_r log2(LFQ)_i,state_b
```

A protein's own bulk abundance, its species-domain baseline and the assay baseline are all
constant across the two conditions, so they cancel to first order. What survives is the
surface response plus any domain-specific interaction. That residual interaction is real,
which is why transfer to human plasma must be **validated separately** and never assumed.

The endpoint is deliberately **not** called a charge effect: amine and carboxyl modification
changes surface chemistry as well as electrostatics, so attributing the whole difference to
charge would be an unsupported mechanism claim.

Measured contrast table (serum, all 280 proteins):

| contrast | median Δ (log2) | range | median reliability | high-confidence |
|---|---|---|---|---|
| `100_N → 100_+` | −0.092 | −13.98 … +10.67 | 0.725 | 123 / 280 |
| `100_N → 100_-` | +0.234 | −7.79 … +6.76 | 0.975 | 138 / 280 |
| `100_N → 1000_N` | −0.114 | −8.96 … +7.00 | 0.975 | 139 / 280 |

**The median shift is near zero while the spread is ±10 log2.** A surface-state change does
not push the corona up or down as a whole; it **redistributes** it. That is a direct
argument for a pairwise or contrast objective rather than absolute-LFQ regression, because a
regression on absolute abundance would be dominated by which proteins are simply abundant.

Note the asymmetry: the positive surface has the lowest reliability (0.725), because the
aminated particles also have the highest imputed share and the largest measured
hydrodynamic size (1494 ± 214 nm pristine, from the paper's Table 4). The two are
consistent — aggregated particles pellet less cleanly — but the charge contrast at `100_+`
is therefore the least trustworthy of the three.

### 6.4 Imputation is `suspected`, never asserted

The source states missing values were imputed from a normal distribution with downshift 3.0
after log2 transformation, and the pooled histogram shows a separate low mode. That is
**evidence, not proof**: without the pre-imputation mask,

```
low-mode value  ≢  provably imputed cell
```

So no field says `is_imputed`. `_imputation_probability()` returns a degree of belief — 1
below the valley, 0 above it, linear in between — and each contrast carries
`reliability = sqrt(mean(w_a) · mean(w_b))` in `[0, 1]`. Contrasts are additionally flagged
`high_confidence` when all six contributing replicates lie outside the valley.

The first benchmark uses two settings before any weighted objective is attempted:
**high-confidence-only** versus **full-data sensitivity**. If the two disagree, the signal is
not established. A clever uncertainty weighting introduced first would itself become another
unvalidated model.

### 6.5 Split discipline

Rows are not independent samples: the same protein appears in every condition. A row split
would let a model memorise `protein → baseline` and score well while learning nothing.
Evaluation must therefore be **protein-sequence-cluster grouped CV**, inherited from the
existing PSBinder discipline (`datasplits.build_groups`), with homologous bovine/porcine
sequences kept in the same fold.

## 7. Follow-up

1. **Run the two benchmarks** (high-confidence-only vs full-data) on the three contrasts
   before designing any weighted objective.
2. Confirm UniProt accessions in `T: Protein IDs` resolve to sequences for the embedding and
   sequence-cluster steps — the column holds IDs such as `P12763`.
3. Retrieve the 208-polymer LESA FigShare data
   ([doi:10.6084/m9.figshare.28608410](https://doi.org/10.6084/m9.figshare.28608410)) as
   authorised, second in order, and audit it before training anything.
4. Locate the silica bound/unbound dataset for the Adaptation Expert — still not obtained.
5. Do **not** train the PS corona task yet. Designing the Material Expert's interaction
   structure before the LESA material axis is audited would fix it prematurely.

## 8. Stage 0 verification (added 2026-09-17)

Every claim above was re-derived from the workbook by an independent code path during
`MORINGA-STAGE0-20260917-TRUNK-VERIFICATION`. Nothing in this record has been rewritten;
this section states what reproduces and what does not. Full detail, evidence and the
decisions it raises are in [`docs/STAGE0_VERIFICATION.md`](../../docs/STAGE0_VERIFICATION.md).
Reproduce the whole check with `python tools/stage0_verify.py --gates D`.

**Reproduces exactly:**

* every contrast value — 840 rows across the three contrasts agreed with an independent
  recomputation to within 1e-9, with 0 mismatches;
* the table in §6.3: medians −0.092 / +0.234 / −0.114, reliabilities 0.725 / 0.975 / 0.975,
  high-confidence counts 123 / 138 / 139 of 280;
* the pooled imputation figure in §5.5: 1,340 of 6,720 cells (19.9%) in the log2 bin
  [18.98, 19.98);
* the §6.1 design limits and every refusal in §6.2 — the three marginal contrasts are
  allowed, the size × charge interaction, the nonexistent `1000_+`/`1000_-` states and the
  `digested+serum` slice are all refused.

**Does not reproduce:**

* the **per-condition imputation shares** in §5.5. Recomputing from the same workbook, none
  of the eight values (15.7% … 31.4%) matches a condition-level mean under either the
  dominant-mode or the valley-floor definition. The mode-bin means are 13.81–26.07%; the
  valley-floor means are 31.55–61.55%. The derived "within serum spread 2.5 points" and
  "within digested+serum spread 11.1 points" are therefore **not supported as stated**.
  See §6.4 for the decision this leaves open, and
  `python tools/reconcile_imputation_stats.py` to reproduce the discrepancy.

  What survives: the pooled headline, and the qualitative separation — every digested
  condition is more imputed than every serum condition, under **both** definitions. The
  conclusion in §6.2 that only the `serum` slice is a valid training slice is unaffected.

**Needs reading with §6.4:** `reliability` and `high_confidence` come from the valley floor,
which treats 3,076 of 6,720 cells (45.8%) as certainly imputed — 2.3× the 19.9% headline.
So `high_confidence` is an **abundance** threshold, not a measurement-quality threshold, and
the §7.1 benchmark would compare a high-abundance subset against all proteins. `delta` is
unaffected, because it is an unweighted mean.

**Follow-up status:**

| item | status |
|---|---|
| §7.1 the two benchmarks | not run — blocked on the §6.4 definition, and Stage 0 forbids tuning |
| §7.2 accessions resolve to sequences | **done, with a correction**: 244 of 280 resolve from UniProtKB; the other 36 are now **inactive** entries and are recovered from UniParc. Coverage is 280/280 |
| §7.3 LESA FigShare data | out of Stage 0 scope; the material axis remains unavailable as labels |
| §7.4 silica bound/unbound | still not obtained |
| §7.5 do not train yet | **upheld** — Stage 0 verified the apparatus only |

