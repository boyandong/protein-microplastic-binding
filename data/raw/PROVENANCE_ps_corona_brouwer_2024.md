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

## 6. Verdict

**Usable for the specific question, and for nothing else.**

* ✅ **Usable:** `protein × surface charge` at fixed 100 nm within serum — the contrast the
  project actually needs, three charge levels, 280 proteins, protein-level LFQ,
  triplicates.
* ⚠ **Usable with care:** 100 vs 1000 nm within serum, two levels only.
* ❌ **Not usable:** serum vs digested+serum as a quantitative digestion effect; the
  imputation is differential across precisely that split.
* ❌ **Not human.** Cow and pig proteins. Never pooled with the human plasma corona data.
* ❌ **Not seven sizes.** Two, and no measured zeta potentials.

Distance from the ideal is recorded rather than smoothed over: this is not "a PS corona
dataset with size and charge variation". It is a bovine/porcine serum corona at two sizes
and three charge states, one fifth of it imputed, with the treatment contrast unusable.

## 7. Follow-up

1. Confirm the conclusion of §5.6 by fitting the charge effect on measured cells only and
   reporting the imputation-sensitivity as a range.
2. Check whether the 280 proteins carry UniProt accessions usable for sequence retrieval
   (the `T: Protein IDs` column holds UniProt IDs such as `P12763`).
3. Locate the silica bound/unbound dataset for the Adaptation Expert — still not obtained.
4. Retrieve the 208-polymer LESA FigShare data
   ([doi:10.6084/m9.figshare.28608410](https://doi.org/10.6084/m9.figshare.28608410)) as
   authorised, second in order.
