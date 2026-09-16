# PRIDE / ProteomeXchange verification — protein corona on plastic particles

All statements below come from files actually retrieved in this session (PRIDE API v2 responses, PRIDE FTP-over-HTTPS
directory listings, and downloaded result tables). Numbers are marked **[stated]** (from author/PRIDE metadata) or
**[counted]** (my own count from a downloaded file). Nothing here is estimated or inferred from the literature.

Retrieval date: see file mtimes in this directory. Network: live, working.

---

## 1. Summary table

| accession | exists? | landing page | polymer / material | fluid | timepoints | quantitation | n proteins (stated vs counted) | files downloadable? | sequences present? | quantitative value present? |
|---|---|---|---|---|---|---|---|---|---|---|
| **PXD032162** | YES (HTTP 200) | https://www.ebi.ac.uk/pride/archive/projects/PXD032162 | PS + PVC nanoplastics | **human plasma** | 5 min, 1 h, 6 h, 24 h **[stated]** | TMT 10-plex, Proteome Discoverer 2.5 | **300 [counted]** in mzIdentML DBSequence; paper/PRIDE prose says corona proteins but **no count is stated in retrieved metadata** | YES (metadata + 12 MB + 231 MB files fetched; raw/mzML/msf only listed) | **YES — 300 full sequences + UniProt accessions** (saved) | **Partial** — TMT reporter abundances at PSM/spectrum level only (704,168 rows); **no protein-level abundance table** |
| **PXD061584** | YES (HTTP 200) | https://www.ebi.ac.uk/pride/archive/projects/PXD061584 | PVC, PP, PA, PET, PLA, PS 100 nm, PS 1000 nm (true-to-life) | **bovine serum in cell-culture medium (FBS)** — *not* human plasma | 2 h at 37 °C **[stated]** (single end-point) | Label-free (MaxQuant 2.0.3.0, LFQ + iBAQ) | **665 [counted]** clean protein groups (581 with ≥2 razor+unique peptides) | YES (23 MB MaxQuant zip fetched) | **YES — UniProt accessions + peptide sequences** (full FASTA not shipped) | **YES — LFQ intensity and iBAQ per sample** |
| **PXD018160** | YES (HTTP 200) | https://www.ebi.ac.uk/pride/archive/projects/PXD018160 | **80 nm polystyrene** nanoparticles | human plasma | 360 min placental perfusion, plus non-perfused plasma control **[stated]**; per-sample labels `0mat-*` / `360mat-*` / `360fet-*` | Label-free (MaxQuant 1.5.8.3, LFQ) | **1,295 [counted]** clean protein groups (1,323 total rows − 27 contaminants − 1 reverse) | YES (591 MB search zip fetched) | **YES — SwissProt human accessions + peptide sequences** (peptides.txt 10,123 peptides) | **YES — LFQ intensity per sample (15 sample columns)** |
| **PXD060795** *(additional find)* | YES (HTTP 200) | https://www.ebi.ac.uk/pride/archive/projects/PXD060795 | **PLA micro/nanoplastics, pristine + UV-aged** | **human plasma** | none stated (acute incubation) | Label-free (Proteome Discoverer, relative) | **547 [counted]** protein rows (476 High FDR confidence) | YES (173 KB search workbook fetched) | **YES — UniProt accessions** (sequences retrievable via accession; peptides not shipped) | **YES — normalised abundances per sample (9 samples) + grouped means** |

Supporting datasets found but **not** protein corona on plastic — see §6.

---

## 2. PXD032162 — PS + PVC nanoplastics, human plasma, TMT

**Identity.** Title: *"Protein corona formation on nanoplastics: polystyrene and PVC"*. Submitter / lab PI:
Dr Kristin Schubert (Helmholtz-Centre for Environmental Research – UFZ, Germany). Submission 2022-03-09,
publication 2024-10-25, dataset DOI 10.6019/PXD032162. Publication referenced by the record:
doi 10.1016/J.NANTOD.2024.102466. License CC0. `submissionType: COMPLETE`.

**Biological system.** PS and PVC nanoplastics exposed to human plasma at 5 min, 1 h, 6 h, 24 h **[stated]**.
Proteins eluted with 2 % SDS at 95 °C; 10 µg protein per sample; TMT labelling on paramagnetic beads (single-pot),
two fractions per mixture. Instrument: Q Exactive HF with chip-based ESI (Nanomate, Advion). Search: Proteome
Discoverer 2.5 against UniProtKB Homo sapiens (reviewed + unreviewed, 6 Dec 2021).
**Particle size and morphology are NOT stated** anywhere in the retrieved metadata.

**Replicates / design [counted from `ExperimentalDesign.xlsx`].** TMT 10-plex, 8 TMT mixtures (#1–#8), each
containing one `pure plasma` control channel plus PS and PVC corona channels. `Timepoint` is encoded numerically
as 1/2/3/4; the mapping of 1/2/3/4 to 5 min / 1 h / 6 h / 24 h is **not stated** and is an inference only.
Channel allocation is not perfectly balanced (PVC appears 6× in mixtures #2, #4, #6, #8; several timepoints appear
twice in one mixture). 16 raw files (8 mixtures × 2 fractions). Raw file names carry no polymer or timepoint label,
so the only sample-to-condition map is this workbook.

**Files present [counted from FTP listing, HTTP 200].**
`20211206_Uniprot_HomoSapiens_Refset_IK.fasta` (35 MB, the exact search database),
`CorrectionFactorsTMT.xlsx` (10 KB), `ExperimentalDesign.xlsx` (12 KB),
`PXD032162_community_annotated.sdrf.tsv` (7.3 KB),
16 × `Proteinkorona_Nanoplastik_0N_f{1,2}.raw` (2.4–3.2 GB each),
`Proteinkorona_Nanoplastik_static.msf` (**12 GB**), `..._static.mzML` (**7.4 GB**),
`..._static.mzid.gz` (12 MB), `..._static_QuanSpectra.txt` (231 MB), `checksum.txt`.

**Proteins and sequences.** `Proteinkorona_Nanoplastik_static.mzid.gz` contains exactly **300** `<DBSequence>`
entries, each with a UniProt accession, `length`, a **full `<Seq>` amino-acid sequence**, and a protein
description. Example: `P63104` / 245 aa / "14-3-3 protein zeta/delta … GN=YWHAZ". Sequence length range
83–5405 aa. I extracted all 300 to `PXD032162_mzid_DBSequences.tsv` (181,125 bytes) — **300/300 rows have a
non-empty sequence**. This is **[counted by me]**, not stated by the authors; no protein count appears in the
retrieved PRIDE metadata, so the "≈268 corona proteins" figure in the task brief is **not confirmed or refuted**
by anything I retrieved. The task's requested number cannot be verified from these files.

**Quantitative values.** `QuanSpectra.txt` is **spectrum-level, not protein-level**: 723,192 data rows across
16 raw files, 124,105 rows with `Number of PSMs > 0`, with columns
`Abundances Normalized 126 | 127N | 127C | 128N | 128C | 129N | 129C | 130N | 130C` — i.e. TMT reporter
intensities per PSM. `CorrectionFactorsTMT.xlsx` holds the TMT correction-factor matrix only. **There is no
protein-level rollup**, and `ProteinDetectionList` / `ProteinAmbiguityGroup` elements are **absent (count 0)**
from the mzIdentML, so no per-protein abundance is derivable from the downloaded files. The `.msf` (12 GB) is
the file that would carry protein-level TMT ratios; I did not download it.

**Metadata conflict — must be flagged.** `PXD032162_community_annotated.sdrf.tsv` annotates `comment[label]` as
`NT=label free sample;AC=MS:1002038` and `comment[proteomics data acquisition method]` as DDA, with
`comment[technical replicate]=1` for every row. The API records `quantificationMethods = TMT` and the experimental
design workbook describes TMT 10-plex. The SDRF label annotation is therefore **inconsistent with the actual
experiment** and should not be trusted for this accession. The SDRF also lists only **16** of the 20 raw-file rows
implied by 10 channels × 2 fractions; 4 rows are missing.

**Download evidence.** Directory listing `https://ftp.pride.ebi.ac.uk/pride/data/archive/2024/10/PXD032162/`
→ HTTP 200. Note the archive path is **2024/10** (publication date), not the 2022/03 submission date; the
submission-dated path returns 404. Successfully downloaded (HTTP 200): `Proteinkorona_Nanoplastik_static.mzid.gz`
(12,700,721 bytes), `Proteinkorona_Nanoplastik_static_QuanSpectra.txt` (242,655,101 bytes),
`ExperimentalDesign.xlsx` (11,901 B), `CorrectionFactorsTMT.xlsx` (10,301 B),
`PXD032162_community_annotated.sdrf.tsv` (7,475 B), `checksum.txt` (1,998 B).

---

## 3. PXD061584 — "true-to-life microplastics", iPSC intestinal epithelia

**Identity.** Title: *"Toxicity of true-to-life microplastics to human induced pluripotent stem cell-derived
intestinal epithelia correlates to their protein corona composition"*. Submitter / lab PI: Sjef Boeren
(Wageningen University, Biochemistry, Netherlands). Submission 2025-03-07, publication 2026-01-05,
`submissionType: PARTIAL`. No dataset DOI. License CC0. Publication: Brouwer H, Busch M, Yang S, Venus T,
Aalderink G, Crespo JFF, Villacorta A, Hernández A, Estrela-Lopis I, Boeren S, Bouwmeester H,
*J Hazard Mater* 2025;495:138908; doi 10.1016/j.jhazmat.2025.138908; PMID 40561950.

**Biological system.** Microplastics suspended in **cell culture medium for iPSC-derived intestinal epithelia**,
shaken head-over-heels **2 h at 37 °C**, pelleted, washed twice with 1 M and once with 50 mM ammonium bicarbonate,
on-bead tryptic digest. Instrument: Orbitrap Exploris 480, DDA, HCD 28 % NCE, 50 min gradient. Search:
MaxQuant 2.0.3.0 / Andromeda, database `Bovine_UP000009136_2021.fasta`, 1 % PSM and protein FDR, iBAQ on,
LFQ with match-between-runs.

**CRITICAL — the corona fluid is NOT human plasma.** The FASTA is bovine, the PRIDE organism field is
*Bos taurus*, and the protein rows are bovine accessions (e.g. `A2I7N3` Serpin A3-7, `A0A0A0MP92`). The corona
formed from **fetal bovine serum proteins in the culture medium**, not from human plasma. Any cross-dataset
comparison with PXD032162/PXD018160/PXD060795 (all human plasma) is a **cross-species comparison** and must be
treated as such.

**CRITICAL — the material panel differs from the brief.** Filenames show 8 groups × 3 replicates = 24 samples:
`PVC1-3`, `PP1-3`, `PA1-3`, `PET1-3`, `PLA1-3`, `PS100_1-3`, `PS1000_1-3`, and `C1-3` (control).
That is PVC, polypropylene, polyamide, PET, **PLA** (present in the data, not in the brief), PS 100 nm, PS 1000 nm,
plus an unlabelled control. **No PET–TiO2 and no PP–Talc material identity appears in any filename or in the
`experimentalDesignTemplate.txt`** — those are given only as one-word group names (`Shuo31_PP1` etc.). The
"true-to-life" composite/additive composition is therefore **not verifiable from the deposited files**.
Only a single incubation time (2 h) exists — there is **no time course**.

**Files present [counted].** `MQresult_Shuo28-51.zip` (23 MB) plus 24 `.raw` files (393–861 MB each).
The zip contains `proteinGroups.txt`, `2024-04-22_proteinGroups_filtered.txt`, `peptides.txt`,
`modificationSpecificPeptides.txt`, `msms.txt`, `mqpar.xml`, `parameters.txt`, `summary.txt`,
`experimentalDesignTemplate.txt`.

**Proteins [counted by me].** `proteinGroups.txt` = 757 rows; 7 Reverse, 17 Potential contaminant, 69
Only-identified-by-site → **665 clean protein groups**, of which **581** have ≥2 razor+unique peptides.
Per-sample non-zero `Intensity` counts range from 81 (PLA2) to 602 (PA3); control samples C1–C3 give only
112–188, and PLA gives 81–181, i.e. **PLA and control are near the detection floor** and their protein counts
should not be compared naively with PVC/PP/PA/PET/PS (430–602).

**Sequences.** UniProt accessions present (`Protein IDs`), peptide sequences present
(`Peptide sequences` column, semicolon-separated), Fasta headers with full descriptions. **Full protein
sequences are not shipped** — they must be fetched from UniProt by accession. The search FASTA is not deposited.

**Quantitative values.** `LFQ intensity ShuoNN_*` and `iBAQ ShuoNN_*` for all 24 samples, plus `Intensity`.
These are raw MaxQuant label-free intensities (not normalised, no enrichment ratio).

**Download evidence.** Listing
`https://ftp.pride.ebi.ac.uk/pride/data/archive/2026/01/PXD061584/` → HTTP 200 (note: archive year **2026/01**,
the publication date). `MQresult_Shuo28-51.zip` → HTTP 200, 24,025,599 bytes, downloaded in 13 s and extracted.

---

## 4. PXD018160 — 80 nm polystyrene, human plasma, placental perfusion

**Identity.** Title: *"Plasma Protein Corona on Polystyrene Nanoparticles Facilitates their Transfer across the
Human Placenta"*. Submitter: Barbara Darnhofer (Omics Center Graz, Austria). Lab PI: Dr Ruth Birner-Gruenberger
(TU Wien / Medical University of Graz). Submission 2020-03-25, publication 2020-08-19, `submissionType: PARTIAL`.
No dataset DOI. License CC0. Publication: Gruber MM et al., *J Nanobiotechnology* 2020;18(1):128;
doi 10.1186/s12951-020-00676-5; PMID 32907583. (NOTE: the PRIDE title and the PRIDE `referenceLine` use different
wording for the same paper.)

**Biological system.** **80 nm polystyrene (PS) nanoparticles** **[stated]**. Human plasma corona, plus albumin-only
and IgG-only coronas as controls. Human ex-vivo dual placental perfusion; maternal and fetal medium collected
after **360 min** perfusion, and non-perfused PS–plasma pre-incubation as the plasma reference. Incubation
temperature **not stated**. Instrument: Bruker maXis II ETD coupled to Dionex Ultimate 3000 nano-HPLC.
Search: MaxQuant 1.5.8.3, SwissProt human (downloaded 2017-03-02) + contaminants (20,233 sequences),
1 % PSM and protein FDR, LFQ with match-between-runs, minimum 2 quantified razor+unique peptides.

**Files present [counted].** 12 × `GRM_20170316_*.baf` (Bruker raw format; 897 MB–2.2 GB),
`README.txt`, `SPhumanCr_20170302.fasta` (13 MB, the exact search database), and
`2peptidesperprotein.zip` (591 MB) containing the MaxQuant `txt` output set
(`proteinGroups.txt`, `peptides.txt`, `evidence.txt`, `msms.txt`, `allPeptides.txt`, `msScans.txt`, …)
plus `README_sample-rename.txt` and `tables.pdf`.

**Proteins [counted by me].** `proteinGroups.txt` = 1,323 rows; 1 Reverse, 27 Potential contaminant,
0 Only-by-identified-by-site → **1,295 clean protein groups**. Per-sample non-zero `Intensity` counts:
`0mat-135` 443, `0mat-136` 898, `0mat-147` 513, `0mat-149` 624, `0mat-153` 263, `360fet-135` 506,
`360fet-136` 497, `360fet-147` 635, `360fet-149` 211, `360fet-153` 375, `360mat-135` 835, `360mat-136` 339,
`360mat-147` 1,139, `360mat-149` 899, `360mat-153` 1,203. **The authors state no protein count in the retrieved
metadata** — 1,295 is my count. The deposited zip title "2peptidesperprotein" implies a ≥2-peptide filter was
applied by the submitters.

**Sequences.** Human SwissProt accessions present and clean (`A0AVT1`, `A0FGR8`, `A1L0T0`, …), with
`Fasta headers` giving full `sp|ACC|NAME_HUMAN Description …` strings. The `Peptide sequences` column is
**empty in proteinGroups.txt**, but `peptides.txt` has **10,123 rows all with a `Sequence`** and
`evidence.txt` has **43,533 rows** with `Sequence`, `Proteins`, `Leading razor protein`. The exact search FASTA
`SPhumanCr_20170302.fasta` is deposited, so full sequences are obtainable either from UniProt by accession or
directly from the deposited FASTA.

**Quantitative values.** `LFQ intensity <sample>` for 15 sample columns, plus `Intensity` and `MS/MS count`.
Raw MaxQuant LFQ intensities — no enrichment ratio and no normalisation beyond MaxQuant's own LFQ.

**Sample-identity caveat.** `README_sample-rename.txt` maps 12 PRIDE raw names to internal names
(`360fet-*`, `360mat-*`, `0mat-*`) but the proteinGroups table has **15** sample columns. Three samples
(`360fet-136`, `360mat-136`, `0mat-136`) have intensity data and design rows but **no corresponding raw file**
in the FTP directory. The rename table also contains blank PRIDE-name rows for exactly those three internal names.
Also, the naming implies a `0` vs `360` (min) contrast, but the project description mentions only a 360 min
perfusion end-point — **the temporal semantics of the `0mat` group are not fully established by the retrieved files**.

**Download evidence.** Listing `https://ftp.pride.ebi.ac.uk/pride/data/archive/2020/08/PXD018160/` → HTTP 200.
`2peptidesperprotein.zip` → HTTP 200, 620,094,058 bytes (195 s). `README.txt` → HTTP 200, 2,242 bytes.
The `2020/03` and `2022/03` submission-dated paths return **404**; the correct path is **2020/08**.

---

## 5. Additional find: PXD060795 — PLA micro/nanoplastics, human plasma, pristine vs UV-aged

Found by keyword search, not in the brief. This is the closest **additional** human-plasma + plastic-corona
dataset with protein-level quantitation.

**Identity.** Title: *"Human plasma protein corona LC-MS/MS"*. Description: *"LC-MS/MS Characterization of Human
Plasma Protein Corona on Polylactic Acid (PLA) Micro/Nanoplastics Before and After UV Aging."* Submitter: Xuri Wu
(Dalian University of Technology, China). Submission 2025-02-14, publication 2025-03-09, `submissionType` not
retrieved as COMPLETE/PARTIAL. No reference/DOI in the record. Organism: *Homo sapiens*. Quantification method
registered as "Relative quantification". Instrument: Orbitrap Exploris 480, label-free nano-flow LC-MS/MS.

**System.** PLA (polylactic acid) micro/nanoplastics, **pristine (`PLA`) and UV-aged (`A_PLA`)**, versus a human
plasma reference (`HP`). Three biological replicates each → 9 samples / 9 raw files (433–689 MB).
Particle size, morphology, incubation time and temperature are **NOT stated** in the retrieved metadata.

**Proteins [counted by me].** `Search_result.xlsx`, sheet `Proteins`, 548 rows → **547 protein rows** with a
UniProt `Accession`; FDR confidence distribution: 476 High, 60 Medium, 11 Low. Columns include
`# Peptides`, `# PSMs`, `# Unique Peptides`, `# AAs`, `MW [kDa]`, `calc. pI`, `Coverage [%]`, `Modifications`.

**Sequences.** UniProt accessions present (e.g. `Q9Y6Z7`, `Q9Y6R7`, `Q9Y5C1`). **No peptide sequences shipped** —
sequences must be fetched from UniProt by accession.

**Quantitative values.** `Abundances (Grouped): A_PLA / HP / PLA` (grouped means) and
`Abundances (Normalized): F1–F9` (per-sample), plus `CV [%]` per group and
`Found in Sample: F1–F9`. Non-empty grouped values: A_PLA 400, HP 330, PLA 376; per-sample F1–F9 363–382.
Units are Proteome Discoverer normalised MS1 abundances (arbitrary units), **not** an enrichment ratio.
**Sample-label ambiguity:** the raw-file names suggest `HP` = human plasma and `PLA`/`A_PLA` = the particle
groups, but the SDRF labels all 9 samples `characteristics[organism part] = Blood plasma`. Which column is the
particle-corona group and which is the plasma reference is **not resolvable from the retrieved files**.

**Download evidence.** Listing `https://ftp.pride.ebi.ac.uk/pride/data/archive/2025/03/PXD060795/` → HTTP 200.
`Search_result.xlsx` → HTTP 200, 177,288 bytes. `PXD060795_community_annotated.sdrf.tsv` → HTTP 200, 3,809 bytes.
A `checksum.txt` (831 B) is also present.

---

## 6. Other PRIDE datasets screened — and why they are NOT plastic protein-corona datasets

I ran keyword searches against the PRIDE API v2 search endpoint
(`/pride/ws/archive/v2/search/projects?keyword=…`, HTTP 200) and collected **359 unique accessions** across the
terms `protein corona`, `corona polystyrene`, `nanoplastic(s)`, `microplastic(s)`, `polystyrene`,
`protein corona nanoparticle`, `nanoparticle corona`, `plastic`. Of these, **79** mention "corona" in
title/description/keywords.

Checked individually and **excluded**:

| accession | title (abbreviated) | why excluded |
|---|---|---|
| PXD041715 | Small polystyrene microplastics interfere with breakdown of milk proteins in simulated gastric digestion | Polystyrene is present, but the measured proteome is **milk/pepsin digestion**, not the PS corona. Instrument Orbitrap Exploris 240, bovine. No corona quantitation. |
| PXD050078 | Cellular internalization pathways of environmentally exposed microplastic particles | **Eco-corona** from freshwater/saltwater on environmentally exposed MP. Organism field: *Biofilm metagenome*. Not a human-plasma/defined-fluid corona; not a defined polymer panel. |
| PXD031609 | Does size matter? Polystyrene beads of different sizes on macrophages | PS beads present, but the proteome is the **macrophage cell proteome** after exposure (PAI quantitation, *Mus musculus*), not the corona on the particle. |
| PXD049997 | Effects of different nanoplastics on macrophages, repeated/single exposure | Same as above — cell proteome, mouse, PAI. |
| PXD048664 | Polylactic acid nanoparticles on macrophages | Same — cell proteome, mouse, PAI. |
| PXD025108 | Long-term exposure of *Daphnia magna* to PS microplastics | Organism proteome (*D. magna*), not the particle corona. |
| PXD030056 | Polymer type specific microplastic effects on *Dreissena bugensis* proteome | Polymer panel (PA, PET, PS, PLA) but measures **mussel digestive-gland proteome**, not corona. |
| PXD011567 | Microplastics reduce attachment strength / alter haemolymph proteome of blue mussels | Organism proteome, PE/PLA, not corona. |
| PXD035811 | Protein corona as a function of incubation time and serum concentration | Real corona dataset with **time course**, but the particles are **200 nm carboxylate-modified magnetic NPs**, not plastic. Bovine FBS. Useful as a *methodological* analogue only. |
| PXD053700 | Predicting the protein corona on nanoparticles using Random Forest models | Highly relevant **methodologically** (RF classifiers/regressors on NP + protein + experimental features, 11 NPs, bovine FBS) but the particles are **not plastic** — varied core material and surface functionalisation. |
| PXD019118 | Characterize proteins binding to nanoparticle surfaces | Payne lab, bovine; particle identity not specified as plastic. |
| PXD080079 | AFA digestion of the protein corona around nanoparticles | Method paper; particle identity not stated as plastic in the retrieved metadata. |
| PXD030327 | Protein corona dynamics / Vroman effect, deep proteome coverage | Human plasma corona, but nanoparticles are engineered (not plastic). Methodologically relevant. |
| PXD063915 | Protein corona on nanoparticles in mouse plasma | Lipid nanoparticles, mouse plasma — not plastic. |
| PXD014797 | Human pathodegradome of *S. aureus* V8 protease | **False positive** — matched the "plastic" keyword only incidentally. Not relevant. |
| PXD017052 / PXD022285 / PXD066700 / PXD066813 / PXD066817 / PXD066851 | Seer Proteograph multi-nanoparticle plasma proteomics | Real corona-based plasma proteomics, human plasma, label-free/DIA — but particles are **engineered NPs** (not plastic) used as a depletion/enrichment panel. |
| PXD052701, PXD017776, PXD016229, PXD019524, PXD060784, PXD060393, PXD063043, PXD063218, PXD057863, PXD028310, PXD009645, PXD007648, PXD004441, PXD000766, PXD004636, PXD026615, PXD027909, PXD033783, PXD033976, PXD041036, PXD050779, PXD052226, PXD052764, PXD053359, PXD054751, PXD057367, PXD057444, PXD057892, PXD058949, PXD061055, PXD061236, PXD065732, PXD068107, PXD068289, PXD070622, PXD071116, PXD071199, PXD071878, PXD072052, PXD072131, PXD077329, PXD077545, PXD077631, PXD020584, PXD023001, PXD009521, PXD010910, PXD011354, PXD015651, PXD017429, PXD039049, PXD044151, PXD048186, PXD051722, PXD022788, PXD031034 | corona on liposomes / lipid NPs / silver / gold / iron oxide / graphene oxide / MWCNT / black phosphorus / MSN / zeolite / extracellular vesicles | Real protein-corona datasets, but **no plastic polymer**. Relevant only as negative/contrast material or methodological reference. |

**Bottom line of the screen: I found no additional PRIDE/ProteomeXchange dataset besides the four listed in §1–§5
that contains a protein corona formed on a polystyrene or other plastic particle with protein-level quantitation.**

---

## 7. What each dataset can and cannot support

**Goal assumed:** predict protein-corona composition from *protein sequence + plastic material + environment*.

### PXD032162 (PS + PVC, human plasma, 4 timepoints, TMT)
**Can:** supply **300 ready-to-embed full protein sequences with UniProt accessions** straight out of the mzIdentML
file I saved — the single most directly usable sequence asset of the four. It is the **only** dataset here with a
real **time course** (4 timepoints) crossed with **two polymers** and a matched `pure plasma` control in every
TMT mixture, which is exactly the structure needed to model *material × time* effects with the plasma background
controlled within-run. TMT multiplexing means all channels of a mixture share a run, removing run-to-run variance
for the within-mixture contrasts.
**Cannot:** supply **protein-level quantitative labels** from the downloaded files. `QuanSpectra.txt` is
PSM-level and the mzIdentML has no protein rollup; the protein-level ratios live in the 12 GB `.msf`, which would
need Proteome Discoverer (a commercial, licensed tool) to export. So the sequence half of the training pair is
obtainable but the abundance half is **not**, from what is publicly downloadable in a usable form. Particle size
and morphology are unstated, so **particle size cannot be a model feature**. The timepoint↔numeric-code mapping is
unstated. The community SDRF mislabels the experiment as label-free and lists only 16 of 20 raw rows.

### PXD061584 (8 microplastic groups, FBS in medium, label-free, 3 replicates)
**Can:** provide the **widest polymer panel** of any dataset here (PVC, PP, PA, PET, PLA, PS 100 nm, PS 1000 nm)
with **fully processed MaxQuant proteinGroups including per-sample LFQ and iBAQ**. It is the only dataset here
where the **particle material is an explicit, per-sample experimental factor in the quantitation table itself**,
which is exactly the predictor variable the model needs. PS at two sizes (100 vs 1000 nm) gives a within-polymer
size contrast. LFQ + iBAQ are richer than reporter-ion-only data.
**Cannot:** supply **human** corona — this is **bovine serum**. It cannot be pooled with the human-plasma
datasets as if the protein universe were the same; it is a separate domain and would need its own
organism-specific sequence space (bovine UniProt). It has **no time dimension** (single 2 h end-point). The
"true-to-life" additive identity (PET–TiO2, PP–Talc) is **not present in the files**, so any additive/weathering
feature is unverifiable. PLA and control are at the detection floor (81–188 proteins), so their labels are noisy
and should probably be dropped or heavily down-weighted.

### PXD018160 (80 nm PS, human plasma, label-free, perfusion)
**Can:** provide a **large, clean human protein set (1,295 protein groups)** with per-sample LFQ intensities,
for a **single well-defined polymer at a stated size (80 nm PS)** — a good clean anchor for "PS in human plasma".
Critically it comes with the **exact search FASTA deposited**, so sequences are unambiguous, and it includes
albumin-only and IgG-only single-protein corona conditions, which give a *mechanistic* contrast (which proteins
bind when the fluid is one purified protein vs whole plasma). Maternal vs fetal vs plasma coronas give a
biological-context contrast.
**Cannot:** supply **material diversity** — there is only one plastic. It also cannot supply a clean
environmental/time axis: there are 15 sample columns for 12 raw files, and the `0mat` group's temporal meaning is
not pinned down. The single-protein (albumin/IgG) conditions are **not** a whole-plasma corona and must not be
mixed into the same label space as the plasma coronas.

### PXD060795 (PLA, pristine vs UV-aged, human plasma, label-free, 3 replicates)
**Can:** supply a **human-plasma corona on a plastic polymer with protein-level quantitation and 3 biological
replicates**, plus a **pristine-vs-UV-aged contrast** — the only weathering/treatment axis I found on a plastic
particle in human plasma. 547 proteins with UniProt accessions and high-confidence flags; per-sample normalised
abundances.
**Cannot:** supply material diversity (PLA only) and it **cannot resolve which abundance column is the particle
corona versus the plasma reference**, so the labels may be inverted or misassigned until the underlying paper is
read. No DOI in the record, particle size/time/temperature unstated. Without resolving the sample identity, this
dataset should be treated as **unusable for supervised labels** until that is clarified.

### Cross-dataset summary for the ML project
- **Total distinct plastic materials across all four usable datasets:** PS (3 sizes: 80 nm, 100 nm, 1000 nm),
  PVC, PP, PA, PET, PLA. No PE, no PU, no PMMA, no nylon-6,6 distinct from PA.
- **Only two fluid domains exist: human plasma (PXD032162, PXD018160, PXD060795) and bovine serum
  (PXD061584).** They must not be pooled into one label space.
- **Material is a usable predictor variable only in PXD061584** (per-sample factor in the quant table) and
  partially in PXD032162 (via the experimental-design workbook). In PXD018160 and PXD060795 the material is a
  dataset-level constant, so those two contribute to training only as additional proteins/conditions within one
  material, contributing no material-variance information.
- **Environment is represented as time in PXD032162 only.** Serum concentration, temperature, pH, particle
  surface charge and zeta potential are **absent from all four**.
- **Sequences are fully present (accession + residue string) only for PXD032162.** For the other three,
  accessions are present and sequences must be joined in from UniProt (PXD018160 additionally ships its FASTA).
- **Total naive protein-count budget:** ~300 (PXD032162) + 665 (PXD061584) + 1,295 (PXD018160) + 547
  (PXD060795) ≈ 2,800 protein rows, but these overlap heavily and only PXD061584/PXD018160/PXD060795 carry
  protein-level abundance. The effective number of **supervised (sequence → abundance) training examples** is far
  smaller and is bounded by the number of distinct (material, fluid, time) conditions, which is on the order of
  a few dozen — not thousands.

---

## 8. Things I could NOT establish

1. **The "≈268 corona proteins" figure for PXD032162.** Not stated in any retrieved metadata. The mzIdentML
   contains 300 proteins; whether 268 is a filtered subset of those 300, a protein-level count from the `.msf`,
   or a number from the paper text is **UNKNOWN**. I did not download the 12 GB `.msf` or the publication.
2. **Protein-level quantitative values for PXD032162.** Only PSM/spectrum-level TMT reporter abundances were
   downloadable. The protein rollup requires the `.msf` (12 GB) and Proteome Discoverer.
3. **Particle size, size distribution, morphology, surface charge / zeta potential** for PXD032162, PXD061584
   and PXD060795. Not present in retrieved metadata. Only PXD018160 states a size (80 nm).
4. **The timepoint ↔ numeric-code mapping (1/2/3/4 → 5 min / 1 h / 6 h / 24 h) inside PXD032162.**
   Consistent with the description but not explicitly encoded anywhere I retrieved.
5. **PET–TiO2 and PP–Talc as material identities in PXD061584.** The group names are only `PET1-3` and `PP1-3`;
   the composite/additive composition is not in any deposited file I read.
6. **The full polymer/substance identity behind several PXD061584 groups** beyond the filename token.
7. **Which PXD060795 abundance column is the particle corona vs the plasma reference.** Unresolved.
8. **PXD060795's incubation time, temperature, particle size, and the pristine-vs-aged material's exact nature.**
9. **The temporal semantics of the `0mat` group in PXD018160** and why three sample columns have no raw file.
10. **The publication text for PXD032162 (doi 10.1016/J.NANTOD.2024.102466) and PXD060795 (no DOI in record).**
    Not retrieved; authors' stated protein counts and sample-identity details would need the PDFs.
11. **Whether any ProteomeXchange partner repository other than PRIDE (MassIVE, jPOST, iProX) holds additional
    plastic-corona datasets.** My search covered the PRIDE API only; I did not query MassIVE/jPOST/iProX.
12. **The content of `CorrectionFactorsTMT.xlsx` beyond its shared-string labels.** I confirmed it holds TMT
    reporter-ion correction factors; I did not parse the numeric matrix cell-by-cell.
13. **The `.raw`, `.baf`, `.msf` and `.mzML` binaries.** Only listed with sizes and HTTP-reachable, never
    downloaded or parsed.

---

## 9. Local artifacts (all under `data/raw/pride/`)

| path | bytes | what it is |
|---|---|---|
| `PXD032162\PXD032162_mzid_DBSequences.tsv` | 181,125 | **300 proteins: accession, length, description, full sequence** — extracted by me |
| `PXD032162\Proteinkorona_Nanoplastik_static.mzid.gz` | 12,700,721 | mzIdentML (HTTP 200) |
| `PXD032162\Proteinkorona_Nanoplastik_static_QuanSpectra.txt` | 242,655,101 | PSM-level TMT reporter abundances (HTTP 200) |
| `PXD032162\ExperimentalDesign.xlsx` | 11,901 | TMT 10-plex sample design (HTTP 200) |
| `PXD032162\CorrectionFactorsTMT.xlsx` | 10,301 | TMT correction factors (HTTP 200) |
| `PXD032162\PXD032162_community_annotated.sdrf.tsv` | 7,475 | SDRF — **label annotation conflicts with TMT** |
| `PXD032162\checksum.txt` | 1,998 | MD5 list for all deposited files |
| `PXD032162\ftp_dirlisting.html` | 7,000 | FTP listing, HTTP 200 |
| `PXD061584\MQresult_Shuo28-51.zip` | 24,025,599 | MaxQuant result set (HTTP 200) |
| `PXD061584\extracted\proteinGroups.txt` | 1,747,116 | 665 clean protein groups, LFQ + iBAQ |
| `PXD061584\extracted\2024-04-22_proteinGroups_filtered.txt` | 1,745,095 | author-filtered variant (has a Perseus `#!{Type}` row) |
| `PXD061584\extracted\parameters.txt` | 3,650 | MaxQuant 2.0.3.0 params, bovine FASTA |
| `PXD061584\extracted\experimentalDesignTemplate.txt` | 694 | 24 sample names |
| `PXD061584\extracted\summary.txt` | 8,695 | MaxQuant run summary |
| `PXD018160\2peptidesperprotein.zip` | 620,094,058 | MaxQuant result set (HTTP 200) |
| `PXD018160\extracted\2peptidesperprotein\proteinGroups.txt` | 1,607,850 | 1,295 clean protein groups, LFQ |
| `PXD018160\extracted\2peptidesperprotein\peptides.txt` | 4,502,132 | 10,123 peptides with sequences |
| `PXD018160\extracted\2peptidesperprotein\evidence.txt` | 18,983,661 | 43,533 evidence rows |
| `PXD018160\extracted\2peptidesperprotein\README_sample-rename.txt` | 1,489 | raw↔internal sample name map |
| `PXD018160\README.txt` | 2,242 | PRIDE file manifest (HTTP 200) |
| `PXD060795\Search_result.xlsx` | 177,288 | 547 proteins, normalised abundances (HTTP 200) |
| `PXD060795\PXD060795_community_annotated.sdrf.tsv` | 3,809 | SDRF (HTTP 200) |
| `*\pride_api_files_*.json` | 16,874–27,526 | PRIDE API v2 file manifests with sizes + FTP URLs |
| `*\ftp_dirlisting.html` | 4,648–7,000 | raw FTP directory indexes |

Not downloaded (existence and size confirmed via listing/API only): PXD032162 `.msf` 12 GB, `.mzML` 7.4 GB,
16 `.raw` ≈ 44 GB total; PXD061584 24 `.raw` ≈ 13 GB; PXD018160 12 `.baf` ≈ 16 GB; PXD060795 9 `.raw` ≈ 4.9 GB.
