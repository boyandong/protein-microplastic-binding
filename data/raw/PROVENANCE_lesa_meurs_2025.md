# Provenance — Meurs et al. 2025 LESA-MS/MS polymer-array dataset

Retrieved: 2026-09-16. Status: **PARTIALLY AUDITED. The quantitative table is NOT
deposited; reaching it requires rebuilding the authors' pipeline.**

## 1. Source

| field | value |
|---|---|
| citation | Meurs J, Nasir A, Figueredo GP, Burroughs L, Abdelrazig SA, Denning C, Winkler DA, Barrett DA, Kim D-H, Alexander MR. *High-Throughput Analysis of Protein Adsorption to a Large Library of Polymers Using Liquid Extraction Surface Analysis–Tandem Mass Spectrometry (LESA-MS/MS).* Anal. Chem. 2025, 97(24), 12776–12785 |
| DOI | [10.1021/acs.analchem.5c01636](https://doi.org/10.1021/acs.analchem.5c01636) |
| PMID / PMCID | 40492276 / PMC12199226 (open access) |
| dataset DOI | [10.6084/m9.figshare.28608410](https://doi.org/10.6084/m9.figshare.28608410) (v3) |
| license | **CC BY 4.0** (figshare item); analysis code MIT |
| analysis code | https://github.com/jorismeurs/LESA_Proteomics (MIT, Meurs, Univ. of Nottingham) |

## 2. What the figshare item contains

12 entries, 27 GB total. The publication states *"All data are available on FigShare"*, which
is true of the **raw** data and not of the processed quantitative table.

| file | bytes |
|---|---|
| `E8_quantification.zip` | 931,326,733 |
| `Sample_1A_arrays.zip` / `Sample_2A_arrays.zip` / `Sample_3A_arrays.zip` | 1.95 / 1.15 / 1.52 GB |
| `Trypsin_high_low.zip` | 1.16 GB |
| `ToFSIMS_PolymerArray.zip` | 15.1 GB |
| `ArrayImages_BrightField.zip` | 3.21 GB |
| `Digestion_efficiency.zip` | 523 MB |
| `DMSO additive.zip` | 116 MB (listed twice, identical MD5) |
| `Solvent_volume.zip` | 96 MB |
| `Extraction_Solvent.zip` | 47 MB |

### Retrieved

| file | bytes | MD5 | verified |
|---|---|---|---|
| `E8_quantification.zip` | 931,326,733 | `2c312b829e9f18e9fa67b02ddaa1a9a5` | ✅ matches figshare |

Download URL `https://ndownloader.figshare.com/files/53072390`. The first attempt via
`Invoke-WebRequest` failed at 665 MB with a transport EOF; `curl -C - --retry-all-errors`
completed it. Recorded because a truncated archive would have looked plausible.

### Not retrieved

`ToFSIMS_PolymerArray.zip` (15.1 GB) and `ArrayImages_BrightField.zip` (3.21 GB) are
printing/polymerisation quality-control imaging. They are not needed unless polymer
identity per spot has to be verified independently, which the audit below flags as an open
question.

## 3. **The quantitative table is not deposited**

`E8_quantification.zip` unpacks to **24 Thermo `.raw` files**, not to a processed table:

```
E8_10x_rep1.raw … E8_10x_rep8.raw      (30–50 MB each)
E8_25x_rep1.raw … E8_25x_rep8.raw
E8_50x_rep1.raw … E8_50x_rep8.raw
```

Verified binary Thermo format, not text or mzML: the header carries UTF-16LE `Finnigan`,
`Thermo` and `Calibrat_System` signatures.

The directory name says quantification, but the contents are a **dilution series of E8
medium at 10x, 25x and 50x, eight replicates each**. Two consequences:

1. This is a *medium-concentration* experiment, not the polymer-array screen. The polymer
   screen data lives in `Sample_1A/2A/3A_arrays.zip`.
2. **The published per-protein × per-polymer quantitative matrix is nowhere in the
   deposit.** The authors' models were trained on an intermediate produced by their own
   MATLAB pipeline, and that intermediate was not published.

The pipeline is available (MIT) but requires **MATLAB R2017a with the Bioinformatics
Toolbox, plus Java 8**, and consumes Thermo `.RAW` or uncompressed 32-bit `.mzXML`.

## 4. Facts verified from the open-access full text

These are read from the paper, not inferred from the data.

### 4.1 Mixture competition — confirmed, and it matters

All four proteins come from **one E8 medium**: "The polymer array was placed in a 50 mL
Falcon tube filled with Essential 8 1× and incubated for 1 h at 37 °C." The four proteins
(insulin, transferrin, FGF2, TGFβ1) are therefore co-present and **compete for the same
polymer spot**, and the measurement is the outcome of that competition.

This is exactly the situation the project already froze as a rule: corona is not
single-protein affinity. Quantities here are **relative** (log-transformed summed peptide
intensities), not absolute amounts.

### 4.2 Abundance is confounded with adsorption

"The protein most strongly adsorbed was insulin. Insulin is also the most abundant protein
in the E8 medium." The authors state the confound themselves. Any model that predicts
per-protein intensity across proteins will partly be predicting medium composition.

### 4.3 Only three proteins were modelled, and the reason is not stated

Models exist for insulin (R² = 0.63), transferrin (R² = 0.55) and FGF-2 (R² = 0.62).
**TGFβ1 appears nowhere in the modelling results and the paper does not say why.** The most
likely explanation is that its peptides were never reliably detected — it is present at very
low concentration in E8 — but that is an inference, not a stated fact, and it is not
resolved by the deposit.

### 4.4 SNR filtering happens after replicate aggregation

"Missing peptide intensities were replaced with the threshold value for peak intensity, which
was set to 1000. To deal with large differences between replicates, geometric means were
used and only adsorption values with a signal-to-noise ratio (SNR) of >1.5 were included for
modeling."

So: imputation to a floor of 1000 **first**, geometric mean across replicates **second**,
SNR > 1.5 filter **third**. Only then 70 / 45 / 60 of the 208 polymers remain for insulin,
transferrin and FGF-2.

The authors are explicit that the filtering distorts interpretation: the top-10
transferrin-adsorbing polymers contained amine groups but the model did not find amines
significant, and perfluoropolymers appeared in the top-10 FGF-2 adsorbing polymers yet
fluorine did not reach significance as a promoting descriptor — both attributed to SNR
filtering removing those polymers. They also state plainly that "the covered chemical space
is small".

### 4.5 Material descriptors are computed, not measured

The models use "Dragon descriptors and fragment descriptors encoding relevant molecular
properties of the polymers". Dragon is a commercial descriptor package; fragment descriptors
are substructure counts. **No polymer property in this work is experimentally measured** —
no contact angles, no surface energy, no zeta potential, no roughness per spot.

Per the project rule, these are:

```
computed_descriptor   ≠   experimentally measured material property
```

They may be used as **input features** with provenance `computed`. They must never be
recorded as material facts, and the authors' regression coefficients (which fragments
promote or suppress adsorption) are model outputs about *their* descriptor set, not
independent measurements of the materials.

Polymer identity: 208 monomers, in-situ UV photopolymerisation, backbone described as
methacrylate/acrylate. Monomer structures are in the paper's SI Section S1 (PDF), not in the
figshare deposit.

## 5. What remains undetermined

Recorded as open, not assumed:

1. **Replicate-level quantitative values per polymer.** Whether true replicate-level
   measurements exist in a recoverable form cannot be confirmed from `E8_quantification.zip`,
   which holds a different experiment. The array replicates are in
   `Sample_1A/2A/3A_arrays.zip`, which was not retrieved.
2. **Why TGFβ1 was dropped.** Not stated in the paper and not answerable from the deposit.
3. **Absolute vs relative.** The paper says relative comparison across homopolymers. Whether
   any absolute surface concentration is recoverable is unknown and probably not.
4. **Whether monomer structures are recoverable in machine-readable form.** Currently only
   as PDF figures in SI Section S1.
5. **Per-spot polymerisation conversion.** ToF-SIMS was used for quality assessment, but
   residual monomer fraction per spot is not reported.

## 6. Verdict and recommended next step

**This deposit alone cannot become a training set.** The material axis (208 polymers) is the
whole reason to want it, and the per-polymer × per-protein quantitative table that encodes
that axis is not published. What is published is raw mass spectra plus a MATLAB pipeline.

Three routes, with an honest cost estimate each:

| route | what it gives | cost / risk |
|---|---|---|
| **A. Rebuild the pipeline** | the quantitative table, fully traceable | ProteoWizard install + MATLAB R2017a + Bioinformatics Toolbox + Java 8; the pipeline is research code with no test suite in this repository to validate against; results would be *our* reconstruction, not the authors' numbers |
| **B. Request the processed table from the authors** | the actual values used in the paper | free if granted; no control over timeline; must be recorded as a personal communication with its own provenance tier |
| **C. Treat as material-axis context only** | monomer library structure, published descriptor signs | no per-polymer labels, so it cannot train or validate the Material Expert; it would be documentation, not data |

**Recommendation: B first, and only fall back to A if B fails and the material axis is still
judged worth the cost.** Route C is not worth doing on its own — the published descriptor
signs are the authors' model outputs, and adopting them as if they were findings would be
exactly the evidence upgrade this project forbids.

Route A deserves one caution before it is chosen. Rebuilding the pipeline means our
quantitative table would differ from the authors' by an unknown amount, and the resulting
numbers would carry the label *"reconstructed by us"* with no ground truth to check against.
That is an acceptable provenance tier if it is recorded as such, but it is not the same
artifact as the paper's data.

## 7. Impact on the Mechanism Coverage Matrix

The LESA row must change from *"verified, not yet obtained"* to:

> **Material axis NOT available as labels.** The deposit contains raw mass spectra and the
> monomer library, not the per-polymer × per-protein quantitative table. Its status as the
> Material Expert's dataset is **blocked pending author contact or pipeline reconstruction**.

This does not invalidate the earlier finding that only three of four proteins were modelled,
that SNR filtering left 45–70 of 208 polymers, or that the four proteins compete in one
droplet — those are read from the paper and stand.
