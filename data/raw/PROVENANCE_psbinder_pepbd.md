# Dataset retrieval provenance — PSBinder and PepBD

All facts below were verified by actually fetching/downloading the artifacts on the date of this run.
Nothing here is inferred from a search snippet alone. Where a number was computed by me rather than
quoted from a paper, it is marked "counted".

Local root: `C:\Users\董伯言\Desktop\AI moringa\data\raw\`

---

## 1. PSBinder (polystyrene-binding peptides)

### Paper
- Title: **PSBinder: A Web Service for Predicting Polystyrene Surface-Binding Peptides**
- Authors: Ning Li, Juanjuan Kang, Lixu Jiang, Bifang He, Hao Lin, Jian Huang
- Journal: *BioMed Research International*, 2017, vol. 2017, article 5761517 (published 2017-12-27)
- DOI: 10.1155/2017/5761517
- PMID: 29445741
- PMCID: PMC5763211

### Files

| Name | Direct URL | HTTP observed | Local path | Bytes |
|---|---|---|---|---|
| PMC5763211_supplementaryFiles.zip (Europe PMC container) | https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5763211/supplementaryFiles | 200 (application/zip) | `data\raw\psbinder\PMC5763211_supplementaryFiles.zip` | 25,979 |
| 5761517.f1.zip (the actual supplementary) | contained inside the above | n/a (extracted) | `data\raw\psbinder\5761517.f1.zip` | 2,765 |
| positive.txt | contained inside 5761517.f1.zip | n/a (extracted) | `data\raw\psbinder\positive.txt` | 2,253 |
| negative.txt | contained inside 5761517.f1.zip | n/a (extracted) | `data\raw\psbinder\negative.txt` | 2,253 |
| BMRI2017-5761517.001.jpg / .gif | figure, inside Europe PMC container | n/a (extracted) | `data\raw\psbinder\` | 25,856 / 1,969 |

The PMC-native URL `https://pmc.ncbi.nlm.nih.gov/articles/instance/5763211/bin/5761517.f1.zip`
returned **HTTP 200 but 1,817 bytes of an anti-bot proof-of-work HTML page**, not the archive.
The Europe PMC REST endpoint served the real archive. The article page lists the file as
"5761517.f1.zip (2.7KB, zip)" — consistent with the 2,765-byte inner zip.

sha256 (first 16 hex): positive.txt `f9af20389991f67d`, negative.txt `67aa7b0e0947c8c1`,
5761517.f1.zip `14a16b93ce3e4f7c`.

### Column names
**None.** Both files are plain FASTA: a header line `>1` … `>104` followed by one sequence line.
There is no header row, no delimiter, and **no label column** — the class label exists only in the
file name (`positive.txt` = positive, `negative.txt` = negative).

### Row counts (counted by me)
- positive.txt: **104** sequences (208 non-empty lines)
- negative.txt: **104** sequences (208 non-empty lines)
- unique sequences: 104 / 104; overlap between positive and negative: **0**
- all residues within the 20 canonical amino acids
- sequence-length distribution is **identical** for positives and negatives:
  `{7:10, 10:26, 11:1, 12:31, 13:18, 21:1, 23:5, 30:1, 38:11}`
  (so negatives are exactly length-matched to positives)

### Label provenance, as stated by the authors (Section 2.1, verbatim)
- Positives: "As positive data, the PSBPs were collected from nine different phage display libraries."
- Negatives: "In order to ensure the comparability between the positive and the negative data, we
  randomly chose peptides obtained by panning against the same library with targets other than PS.
  For some libraries that do not have enough number of negative peptides, we collected the peptides
  in the same length from other libraries as an alternative."
- Cleaning: "The cysteine amino acids at both ends of the circular peptides were deleted. All peptides
  harboring ambiguous residues ("B", "J", "O", "U", "X," and "Z") or nonalphabetic characters were excluded."
- De-duplication / similarity guard: "We compared each sequence in the negative dataset with the one in
  the positive dataset and deleted the identical sequences in negative dataset and replenished the
  peptides. To exclude possible PSBP crept in the negative data, we used the Generalized Jaccard
  similarity to keep the peptide sequence similarity of positive and negative data below 90%."
- "Eventually we constructed the negative and positive datasets and each had 104 peptides."
- Source database: BDB (Biopanning Data Bank), release of Jan 2017.

**Scientific note (mine, not the authors'):** the negatives are **not experimentally verified
non-binders**. They are peptides recovered by panning the *same* libraries against *other* targets.
Because the paper's own premise is that polystyrene-plate binding is a frequent target-unrelated
outcome of panning, an unknown fraction of these "negatives" may in fact be PS binders. The only
reported mitigation is a 90% Generalized-Jaccard similarity cutoff versus the positives.

---

## 2. PepBD (computationally scored plastic-binding peptides)

### Papers
**(a) Origin/method paper**
- Title: **In Silico Design and Analysis of Plastic-Binding Peptides**
- Authors: Michael Bergman, Xingqing Xiao, Carol K. Hall
- Journal: *J. Phys. Chem. B*, 2023, 127(39), 8370–8381
- DOI: 10.1021/acs.jpcb.3c04319 — PMID: 37735840 — PMCID: PMC10591858 (NIH author manuscript)
- This paper defines the PepBD score and describes PE/PP/PS/PET design. Its Supplementary Information is a
  DOCX of methods/parameters, **not** a peptide dataset. Europe PMC refused it:
  `Article with id PMC10591858 is not open access one`. Not downloaded.

**(b) Paper that hosts the data**
- Title: **Biophysics-guided uncertainty-aware deep learning uncovers high-affinity plastic-binding peptides**
- Authors: Abdulelah S. Alshehri, Michael T. Bergman, Fengqi You, Carol K. Hall
- Journal: *Digital Discovery*, 2025, 4(2), 561–571
- DOI: 10.1039/d4dd00219a — PMID: 39882101 — PMCID: PMC11771220

Data availability statement (verbatim, from the Europe PMC full-text XML):
> "All data, results, models, and evidential deep learning and biased random key genetic algorithm
> methods are publicly available for research use and can be accessed at:
> https://github.com/AbdulelahAlshehri/Biophysics-Guided-Uncertainty-Aware-Deep-Learning-Uncovers-High-Affinity-Plastic-Binding-Peptides .
> The PepBD code used to generate the data in this work can be accessed at
> https://github.com/CarolHall-NCSU-CBE/PepBD_Plastics ."

Repo: default branch `main`, last push 2025-03-09, 43 MB. README states
"LICENSE: Attribution-NonCommercial 4.0 International" (GitHub API reports `NOASSERTION`).

**No Zenodo / Figshare / Supplementary deposit of a "PepBD" dataset was found.** The data exists only
on the GitHub repository above.

### Files downloaded

| Name (repo path) | Direct URL | HTTP | Local path | Bytes |
|---|---|---|---|---|
| Data/PE.xlsx | https://raw.githubusercontent.com/AbdulelahAlshehri/Biophysics-Guided-Uncertainty-Aware-Deep-Learning-Uncovers-High-Affinity-Plastic-Binding-Peptides/main/Data/PE.xlsx | 200 | `data\raw\pepbd\Data__PE.xlsx` | 18,073,355 |
| Data/PP.xlsx | …/main/Data/PP.xlsx | 200 | `data\raw\pepbd\Data__PP.xlsx` | 8,977,168 |
| Data/PS.xlsx | …/main/Data/PS.xlsx | 200 | `data\raw\pepbd\Data__PS.xlsx` | 8,506,488 |
| Data/PET.xlsx | …/main/Data/PET.xlsx | 200 | `data\raw\pepbd\Data__PET.xlsx` | 8,123,477 |
| Data/MD_Data_EDL_Paper_v1.xlsx | …/main/Data/MD_Data_EDL_Paper_v1.xlsx | 200 | `data\raw\pepbd\Data__MD_Data_EDL_Paper_v1.xlsx` | 18,968 |
| Results/EDL/PE.csv | …/main/Results/EDL/PE.csv | 200 | `data\raw\pepbd\Results__EDL__PE.csv` | 31,455 |
| Results/EDL/PP.csv | …/main/Results/EDL/PP.csv | 200 | `data\raw\pepbd\Results__EDL__PP.csv` | 31,044 |
| Results/EDL/PS.csv | …/main/Results/EDL/PS.csv | 200 | `data\raw\pepbd\Results__EDL__PS.csv` | 31,496 |
| Results/EDL/PET.csv | …/main/Results/EDL/PET.csv | 200 | `data\raw\pepbd\Results__EDL__PET.csv` | 31,385 |
| Results/AminoAcidFrequencies.xlsx | …/main/Results/AminoAcidFrequencies.xlsx | 200 | `data\raw\pepbd\Results__AminoAcidFrequencies.xlsx` | 12,243 |
| Results/MD_Data_ PepBD_EDL.xlsx | …/main/Results/MD_Data_%20PepBD_EDL.xlsx | 200 | `data\raw\pepbd\Results__MD_Data_ PepBD_EDL.xlsx` | 15,274 |
| README.md | …/main/README.md | 200 | `data\raw\pepbd\README.md` | 3,698 |
| LICENSE | …/main/LICENSE | 200 | `data\raw\pepbd\LICENSE` | 17,689 |

sha256 (first 16 hex): PE `e6b885369b65b595`, PP `98fa4fa3234e4aa3`, PS `756f51301c3fcbd0`,
PET `3f20b88aefc33077`, MD_Data_EDL_Paper_v1 `32c8be507766ba2a`.

### What the labels actually are — computationally derived, not experimental
- **PepBD score (the `Score` column)** = ΔG_MM/GBSA = ΔEint + ΔEele + ΔEvdW + ΔGGB, computed by the
  PepBD Metropolis Monte Carlo design algorithm; the non-polar solvation term ΔGSA is deliberately
  **excluded**. More negative = stronger predicted binding. (JPCB 2023, Eq. 1.)
- The EDL paper uses Score = ΔG + α·U_pep with α = 0.01.
- **MD files** (`dH`, `dG` columns) are MM-GBSA adsorption free energies and interaction enthalpies from
  explicit-solvent Gromacs MD + Amber MMGBSA.
- There are **no experimental binding measurements** in any of these files.

### Column names (exact)
- `Data/{PE,PP,PS,PET}.xlsx` — single sheet `Sheet1`. Header row: `Sequence`, `Score`
  (columns C and D carry no header name). Score range observed: PE −61.87…14.82, PP −52.33…9.60,
  PS −44.53…11.52, PET −63.79…11.16.
- `Results/EDL/*.csv` — `Sequence,Score,Type,Uncer` (1,100 data rows each).
- `Results/AminoAcidFrequencies.xlsx` — sheets `EDL`, `PepBD`; columns
  `Amino_Acid`, `Polyethylene`, `Polypropylene`, `Polystyrene ` (trailing space), `PET`.
- `Data/MD_Data_EDL_Paper_v1.xlsx` — sheets `Random`, `EDL`, `PepBD`; columns
  `Seq PE`,`dH PE`,`dG PE`,`Seq PP`,`dH PP`,`dG PP`,`Ses PS` (typo for "Seq PS", sheet `Random` only),
  `dH PS`,`dG PS`,`Seq PET`,`dH PET`,`dG PET`; the `EDL` sheet additionally has
  `Score PE`,`Uncertainty PE`,`Score PP`,`Uncertainty PP`,… for each polymer.
- `Results/MD_Data_ PepBD_EDL.xlsx` — sheets `Random`, `EDL`, `PepBD`; columns
  `dH PE`,`dG PE`,`dH PP`,`dG PP`,`dH PS`,`dG PS`,`dH PET`,`dG PET` (no sequence columns).

### Row counts

**As reported in the paper** (Digital Discovery 2025, Methods → "PepBD method"):
> "This gave a total of 939k, 484k, 457k, and 442k unique sequence : score data points for the
> PE, PP, PS, and PET datasets, respectively."

**As counted by me** (openpyxl read-only iteration over every row):

| Polymer | total data rows | rows with a 12-aa sequence | unique 12-aa sequences | distinct (Sequence, Score-as-printed) |
|---|---|---|---|---|
| PE  | 939,363 | 939,184 | 901,063 | 918,955 |
| PP  | 484,308 | 484,255 | 424,200 | 465,989 |
| PS  | 457,616 | 457,568 | 405,828 | 441,910 |
| PET | 442,032 | 441,978 | 381,065 | 418,842 |

### Two data-hygiene findings the pipeline must handle
1. **Stray non-peptide rows inside the sheets.** Each `Data/*.xlsx` contains rows where columns A/B hold
   the literal tokens `Sequence`,`Short` (and some rows put `Sequence`,`NET_E` in C/D). Counts: PE 179,
   PP 53, PS 48, PET 54. These sit mostly at the end of the sheet. A naive `read_excel` will ingest them
   as data rows and as bogus "sequences".
2. **The paper's word "unique" is not literally reproducible from the distributed files.** Distinct
   `(Sequence, Score)` pairs as printed are fewer than the row count (PE 918,955 vs 939,184). Most likely
   `Score` was rounded to 2 decimals when exported, collapsing values that were distinct at full
   precision — **this is an inference, not verified**.

### Corrections to the brief's premises
- **PET is not the largest dataset.** PE is (939,184 rows of 12-mers); PET is the smallest of the four
  (441,978). All four polymers are present, **including PS**.
- "12-aa" is confirmed: every real peptide row is a 12-mer.
- A separate "PepBD" dataset on Zenodo/Figshare: **not established / not found**.

### Could not establish
- Any official "PepBD" dataset deposit outside the two GitHub repos.
- The original JPCB 2023 Supplementary Information DOCX (not open access; ACS paywall not attempted).
- The PMC-native binary download for the PSBinder zip (blocked by proof-of-work interstitial).

### Failed / dead-end routes (for the record)
- `web_fetch` on `pubs.rsc.org` article HTML → HTTP 403 (Cloudflare "Just a moment...").
- `web_fetch` on `github.com/CarolHall-NCSU-CBE/PepBD_Plastics` → TypeError: fetch failed (twice).
- GitHub REST API → HTTP 403 rate limit exceeded on some calls (retried later successfully for the main repo).
