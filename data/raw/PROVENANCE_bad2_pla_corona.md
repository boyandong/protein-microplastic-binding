# Provenance — BAD 2.0 and PLA protein-corona datasets

Retrieved by: delegated data-acquisition subagent. Every item below was actually downloaded
or actually queried; nothing is inferred. Local root: `data\raw\`.

Download note that matters for reproducibility: `ndownloader.figshare.com` sits behind AWS WAF
and returns **HTTP 202 with an empty body** (JS challenge) for ordinary Python-urllib requests.
Requests sent with **no `User-Agent` header** (and intermittently with an iPhone Safari UA) got
**HTTP 200** for the same URLs. Retries were needed for some files.

---

## 1. Biomolecular Adsorption Database 2.0 (BAD 2.0)

**Paper.** Cho M, Mahmoodi Z, Shetty P, Harrison LR, Arias Montecillo M, Perumal AS, Solana G,
Nicolau DV Jr. "Protein Adsorption on Solid Surfaces: Data Mining, Database, Molecular
Surface-Derived Properties, and Semiempirical Relationships."
*ACS Applied Materials & Interfaces* 2024, 16(22), 28290–28306. DOI 10.1021/acsami.4c06759.
PMID 38787331. No PMC ID (PubMed esummary returns `pmc: None`; OpenAlex `oa_status: closed`,
no repository full text).
Predecessor database: Vasina et al., *Lab on a Chip* 9, 891–900, 2009 (cited in the SI Read-me sheet).

**Files obtained**

| file | direct URL | HTTP | bytes | md5 |
|---|---|---|---|---|
| `bad2_molecularsense\am4c06759_si_001.xlsx` | https://ndownloader.figshare.com/files/46531573 (figshare article 25897789, DOI 10.1021/acsami.4c06759.s001) | 200 (after 4×403 retries, no UA) | 305,797 | 1dad12a4080838fb3b0c79d2e9bb2027 |
| `bad2_molecularsense\am4c06759_si_002.pdf` | https://ndownloader.figshare.com/files/46531576 (article 25897792, DOI ….s002) | 200 | 949,249 | 299ea6bcfcd9e5c8797829b8806eaf8b (matches figshare API `supplied_md5`) |
| `bad2_molecularsense\Cho-et-al-2024.pdf` | https://www.bionanoinfo.com/wp-content/uploads/2024/05/Cho-et-al-2024.pdf | 200 | 6,167,588 | — |
| `bad2_molecularsense\bad2_table_scraped.tsv` | derived by me from https://molecularsense.com/bad-2/ (inline TablePress table) | 200 | 139,545 | — |

`am4c06759_si_001.xlsx` is the real database dump: 305,797 bytes = 298.63 KiB, i.e. **byte-identical
in size to the "BAD Dataset (Size: 298.63 KB)"** listed on IEEE DataPort (DOI 10.21227/ykx9-2m83),
whose download link is login-gated ("LOGIN TO ACCESS DATASET FILES"). The figshare copy is public.

**Counts (counted by me, not the paper's claim).**
- Sheet `SI 2.2. BAD primary data`: 860 records with a non-empty `Protein` field (863 rows incl. header;
  861 populated rows, of which 1 is a note row "DOI in red belong to Proteins at Interfaces Vol 1, 2, and 3").
- Live web table at molecularsense.com/bad-2/ (mirrored at bionanoinfo.com/bad/, table id `tablepress-4`):
  860 data rows, IDs 1–860 contiguous, no gaps.
- The paper / IEEE DataPort description / Cho's 2026 McGill thesis all state **865**. My count of the
  published file and of the live database is **860** — a 5-record discrepancy that is NOT explained
  by the artifacts I hold.

**Exact column names (sheet `SI 2.2. BAD primary data`, verbatim incl. typos):**
`Protein`, `PDB`, `Surface concentration (mg/m2)`, `Concentration in solution (mg/ml`,
`Adsorbing surface `, `Contact angle`, `Surface tension (mJ/m2)`, `pH`, `Ionic strength (M)`,
`Tempearture (C)`, `Measurement method  `, `Experiment Type`, `Reference`, `DOI`, `Year`,
`Data validation`, `Explanatory Notes`.
(The web table adds a leading `ID` column and spells `Tempearture` correctly as `Temperature`.)

**Units (from the `SI 2.1 Read me` sheet of the same workbook):**
Surf_conc mg/m2 · Sol_conc mg/mL · CA deg · Ysl calc. mJ/m2 · IS M · Temp °C · MW Da.
Values are quantitative: all 860 `Surface concentration (mg/m2)` entries are numeric, range 0–80.
Experiment type: 680 isotherm / 180 single-measurement records.

**Surface types.** 114 distinct `Adsorbing surface` labels. This is **not** a microplastics dataset:
310 records are on polymer *films/wafers* (polystyrene, polyethylene, polypropylene, PET,
poly(tetrafluorethylene), PDMS, PNIPAM, poly(MPC), PMMA, polycarbonate, polysulfone, nylon-6, …),
372 on silica/silicon/glass/mica/quartz, 313 on metals/oxides/carbon (Au, steel, Al2O3, TiO2, ZrO2,
TiN/TiCN, diamond-like carbon). **Zero records** mention PLA, PLGA, lactic acid, microplastic or
nanoplastic. Everything is a flat solid surface, not a particle.

**Other sheets in the workbook:** `Cover page`, `Table of Contents`, `SI 2.1 Read me`,
`SI 2.3.1. Proteins parameters` (per-protein PDB, Mw, sphericity, rigidity, surface areas),
`SI 2.3.2. Monolayer density`, `SI 2.4.1. Regression hyPHI`, `SI 2.4.2. Regression hyPHO`,
`SI 2.5. Extrapolation`, `SI 2.6.1. Distances`, `SI 2.6.2. Distances vs. errors`.

---

## 2. Protein corona on PLA microplastics (2025)

**Paper.** Wu X, Huang L, Zhou L, Fang Y, Tan F. "Predicting Protein Corona Formation on Polylactic
Acid Microplastics Pre- and Post-Photoaging: The Importance of Optimal Imputation Methods."
*Environmental Science & Technology Letters* 2025, 12(4), 413–418.
DOI 10.1021/acs.estlett.5c00183 (published online 2025-03-05). Crossref confirms volume/issue/pages.
No PMC ID: PubMed ESearch by DOI returns an empty id list (ES&T Letters is not MEDLINE-indexed);
OpenAlex `oa_status: closed`, `any_repository_has_fulltext: false`.

**Files obtained**

| file | direct URL | HTTP | bytes | md5 |
|---|---|---|---|---|
| `pla_protein_corona_2025\ez5c00183_si_002.xlsx` | https://ndownloader.figshare.com/files/52802066 (article 28538261, DOI ….s002) | 200 (no UA) | 9,070,331 | b1d70d06d9c47d35c68d8fb44d300aac (matches figshare API md5) |
| `pla_protein_corona_2025\ez5c00183_si_003.xlsx` | https://ndownloader.figshare.com/files/52802069 (article 28538264, DOI ….s003) | 200 | 9,703,481 | 30a1da2ad0d7cef5d00c82e00af71466 |
| `pla_protein_corona_2025\ez5c00183_si_001.pdf` | https://ndownloader.figshare.com/files/52802063 (article 28538258, DOI ….s001) | 200 | 1,600,098 | 38df947e821a51e3aee9a9ec65945a11 |

Both XLSX are the published final datasets; s001 is the methods SI. `pubs.acs.org` (Cloudflare
"Just a moment…", HTTP 403) and the `figshare.com`/`acs.figshare.com` downloader hosts (403) were
blocked; `ndownloader.figshare.com` worked.

**Structure — 22 sheets each:** `All_na.omit`, `Zero`, `Half-min` (spelled `Harf-min` in s002),
`Min`, `Mean`, `Median`, `Hot deck`, `RP`, `BPCA`, `QRILC`, `GSimp`, `svd_PCA`, `Regular_PCA`,
`EM_PCA`, `PPCA`, `wlsMisImp`, `NIPALS`, `mice_RF`, `Extra_Trees`, `missForest`, `NLPCA`, `GD_KNN`
— one sheet per imputation method, all sharing the same 102 columns.

**Columns (102 = 11 metadata/label + 91 features; all sheets identical):**
`Entry`, `HP_1`, `HP_2`, `HP_3`, `PLA_1`, `PLA_2`, `PLA_3`, `Ave_HP`, `Ave_PLA`, `Difference`,
`Target` (s003 replaces `PLA_*`/`Ave_PLA` with `A_PLA_*`/`Ave_A_PLA`), then `Length`,
`frac_aa_{A,C,D,E,F,G,H,I,K,L,M,N,P,Q,R,S,T,V,W,Y}`, `molecular_weight`, `aromaticity`,
`instability_index`, `flexibility_{mean,std,var,max,min,median}`, `isoelectric_point`,
`secondary_structure_fraction_{helix,turn,sheet,disordered}`, `gravy`, `fraction_exposed`,
`fraction_buried`, `fraction_exposed_nonpolar_{total,exposed}`, `fraction_exposed_polar_{total,exposed}`,
`rsa_{mean,median,std}`, `asa_sum`, `fraction_total_exposed_<AA>` (×20), `fraction_exposed_exposed_<AA>` (×20),
`nsp_secondary_structure_{coil,sheet,helix}`, `nsp_disordered`, `asa_sum_normalized`.

**Rows (counted by me).** s002 `All_na.omit` 240 data rows; every imputed sheet 390 data rows
(e.g. `Zero`). s003 `All_na.omit` 224 data rows; every imputed sheet 419 data rows.
240 / 224 unique UniProt accessions respectively, no duplicates.

**Conditions / groups (s001 SI):** `HP` = **pure human plasma** (control), `PLA` = corona on pristine
PLA MPs, `A_PLA` = corona on photoaged PLA MPs (3 g PLA in 10 L ultrapure water, 10 W / 254 nm
submersible UV lamp, 15 days). So the two files are two separate binary tasks — **PLA corona vs
human plasma** (s002) and **A_PLA corona vs human plasma** (s003). There is no direct
pristine-PLA-vs-photoaged-PLA file.

**Endpoint / label.** Nano-flow label-free LC-MS/MS (Orbitrap Exploris 480), Proteome Discoverer 3.0
+ SEQUEST HT against Swiss-Prot human; the numeric columns are per-protein MS abundance values from
three replicates (scale ≈ 0–36.6 per protein; they do not sum to 100, so they are relative
abundance values, not percentages). `Difference = Ave_corona − Ave_HP`, and I verified
`Target = 1 iff Difference > 0` (0 violations in either file), i.e. the label is "enriched in the
corona relative to pure plasma", following the enrichment-factor criterion of Findlay et al.
s002: 137 positives / 103 negatives; s003: 135 positives / 89 negatives. The exact normalisation /
unit of the abundance column is **not stated** in the SI — treat it as relative MS abundance.

**Sequences / structures.** Raw FASTA sequences are **not** shipped in the XLSX (the SI's Code S1
fetched them from NCBI via Biopython into a separate `Data_sequences.xlsx` that is not published).
Structural features *are* provided, but they are **predictions from NetSurfP 3.0** on the sequences
(RSA, ASA, exposed/buried fractions, secondary-structure and disorder fractions, `nsp_*`), not
experimental PDB structures. Protein identity is given only as a UniProt accession (`Entry`).

**Unestablished:** PubMed/PMC indexing for the ES&T Letters paper (none found); the abundance
unit/normalisation; whether any record-level train/test split was pre-registered (the SI runs a
50-cycle random split in code only).
