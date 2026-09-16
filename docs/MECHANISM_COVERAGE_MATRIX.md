# Mechanism Coverage Matrix

Status: **the organising document for dataset selection. Not a results document.**

The project's data space is a sparse tensor:

$$Y_{p,m,e} \quad P=\text{protein},\; M=\text{material},\; E=\text{environment}$$

No retrieved source fills all three axes. That is not a temporary gap to be searched away —
it is the structure of the problem, and the honest formulation is:

> **The task is to learn transferable regularities from several complementary, individually
> incomplete slices of one tensor.**

So the question when considering a dataset is never "how many rows does it have". It is:

> **Which mechanism can this dataset identify, and which can it not identify?**

That distinction is what this matrix records. It is the same discipline the rest of the
project applies to single quantities: a dataset that cannot identify a mechanism must not
be used to claim anything about it, and must not have a number invented for it.

---

## 1. The matrix

`n` = independent units, not rows. A study with 430 rows and one protein has `n = 1` for
protein-level questions.

| dataset | protein axis | material axis | environment axis | identifies | cannot identify | status |
|---|---|---|---|---|---|---|
| **PSBinder** | medium (104 peptides) | PS only | fixed | local contact motif | protein identity, material, environment | loaded, audited |
| **PepBD** | large (12-mers) | PE / PP / PS / PET | fixed, simulated | contact compatibility, material ranking at fixed chemistry | real adsorption; labels are SIMULATION | loaded, audited |
| **BAD 2.0** | **7 identifiable** of 18 | 112 surfaces | 26 columns, 67 studies | **context response** ΔY(E₁→E₂) at fixed protein | cross-protein generalisation (`n=7`) | loaded, audited |
| **PLA corona 2025** | large (244) | PLA pristine/aged | small | corona protein signal | material variation; `Target` is `Difference > 0`, not absolute | loaded, audited |
| **PS size/charge corona** | ~280 (unverified) | **PS size × charge** | treatment (serum / digested) | **does surface state change the protein ranking?** | absolute amounts; it is a corona, not isolated adsorption | **not yet obtained** |
| **PXD032162** | sequences usable | PS, PVC | — | sequence presence | **protein-level abundance** (PSM-level only; rollup is in a 12 GB `.msf`) | verified unusable at protein level |
| **208-polymer LESA** | **3 modelled** of 4 | 208 homopolymers | fixed (E8, 1 h, 37 °C) | nothing yet — **the per-polymer quantitative table is not deposited** | cross-protein generalisation; and currently the material axis itself | **deposit audited: raw MS only, labels missing** |
| **PS size/charge corona** | 280 (bovine/porcine) | **PS surface state** | treatment fixed to serum | **surface-state response** at 100 nm | size×charge interaction; serum-vs-digested effect; human corona | **audited, registered** |
| **Silica bound/unbound** | large | silica only | fixed | protein **adaptability** to an interface | anything about plastics | **not obtained** |

---

## 2. What each axis needs, and what exists

| axis | what would identify it | what is actually available |
|---|---|---|
| **P** (protein) | many proteins × same material × same environment | PLA corona 244; PS corona ~280; silica hundreds — all corona, no absolute amount |
| **M** (material) | many materials × same protein × same environment | **208-polymer LESA: 208 × 3 modelled proteins** |
| **E** (environment) | varying conditions × known protein × known material | **BAD: 67 studies, 26 condition columns, 7 identifiable proteins** |

Each axis has a real source. None has a source that also varies a second axis usefully.

---

## 3. The 208-polymer LESA dataset — verified from the full text

Meurs, Nasir, Figueredo, Burroughs, Abdelrazig, Denning, Winkler, Barrett, Kim, Alexander,
*High-Throughput Analysis of Protein Adsorption to a Large Library of Polymers Using Liquid
Extraction Surface Analysis–Tandem Mass Spectrometry (LESA-MS/MS)*, Anal. Chem. 2025,
97(24), 12776–12785, [doi:10.1021/acs.analchem.5c01636](https://doi.org/10.1021/acs.analchem.5c01636),
open access [PMC12199226](https://pmc.ncbi.nlm.nih.gov/articles/PMC12199226/).

Verified from the text rather than from an abstract:

* **208 unique homopolymer chemistries**, printed in triplicate on a droplet microarray;
* incubation in **Essential 8** medium, 1 h at 37 °C, washed 3× in water;
* on-surface tryptic digestion, then LESA-MS/MS label-free quantification
  (`log10` summed peptide intensities);
* the medium contains **four** proteins — TGFβ1, FGF2, insulin, transferrin — but
  **models were trained for three**: insulin (R² = 0.63), transferrin (R² = 0.55),
  FGF-2 (R² = 0.62). TGFβ1 is not in the modelling results;
* **SNR > 1.5 filtering removed most polymers before modelling**: only **70, 45 and 60**
  of the 208 polymers remained for insulin, transferrin and FGF-2 respectively;
* raw data on FigShare, [doi:10.6084/m9.figshare.28608410](https://doi.org/10.6084/m9.figshare.28608410).

### What this does and does not give us

**Gives.** A genuine material axis: 208 chemically diverse homopolymers against a fixed
medium composition and fixed incubation. The published models already report which fragment
descriptors move adsorption, with interpretable signs — fluorinated and *tert*-butyl
fragments increase insulin adsorption, ethylene glycol and ether fragments decrease it,
and a `logP` descriptor contributes positively to FGF-2. That is exactly the
`f_material(protein, M) → adsorption` relationship the Material Expert needs.

**Does not give.**
* **Not a microplastics dataset.** These are biomaterials homopolymers, mostly methacrylate
  and acrylate backbones. PS, PE, PET and PLA are not the object of study, and a descriptor
  learned here does not automatically transfer to a commodity plastic.
* **Protein axis n = 3.** Not 4 — TGFβ1 was not modelled. Three proteins cannot fit a
  480-dimensional embedding, and cannot support cross-protein generalisation.
* **Effective material n is 45–70, not 208**, once SNR filtering is applied. Any claim of
  "208 materials" describes the library, not the analysable data.
* **One protein per polymer is not independent of the others** — the four proteins compete
  for the same surface from the same droplet. These are mixture-adsorption outcomes, not
  single-protein isotherms.

---

## 4. The PS size/charge corona dataset — partially verified

*Bouwmeester et al.*, *The in vitro gastrointestinal digestion-associated protein corona of
polystyrene nano- and microplastics increases their uptake by human THP-1-derived
macrophages*, Part. Fibre Toxicol. 2024,
[doi:10.1186/s12989-024-00563-z](https://doi.org/10.1186/s12989-024-00563-z).

Verified: the study compares polystyrene particles across **size** (nominally 100 nm and
1000 nm) and **surface charge** (plain, positively charged, negatively charged), under
**serum** and **digested-serum** conditions, with proteomic corona analysis.

**Not verified:** the reported corona protein count. A figure of roughly 280 proteins has
been quoted but could not be confirmed — the publisher page is behind an authentication
redirect and the full text was not retrievable. **Do not cite a protein count for this
dataset until the full text or the deposited data has been read.**

**Why it still matters.** If the size × charge × treatment structure holds, this is the
first source that lets us ask a question the project currently cannot answer:

> **Does changing the surface state change which proteins rank highest, or only the overall
> amount?**

That is a question about the *material* axis affecting the *protein* axis — an interaction
term, not a main effect — and it is exactly what the Mechanism Coverage Matrix says is
missing. The different charge and size variants are also what the Analog Expert's new
transfer layer was built to handle: same polymer backbone, different surface state, real
but not identical experience.

---

## 5. Silica datasets — for the Adaptation Expert, never as plastic labels

Complex-mixture silica studies separate **adsorbed from non-adsorbed** proteins and report
that adsorbed proteins are enriched in charged residues (especially Arg), while
non-adsorbed proteins have more internal π–π character, are more rigid, and that adsorption
correlates with flexibility and spreading ability.

These must never be used to train a PS adsorption label. What they can train is a
**protein-intrinsic** quantity:

$$f_{\text{adapt}}(P) \rightarrow \text{surface-induced adaptability}$$

which is a property of the protein, not of the plastic. Non-plastic data teaches how a
protein responds to an interface; plastic data teaches which interface matches which
protein. Keeping those two lessons in separate modules is what keeps the labels clean.

---

## 6. Consequences for the module structure

One model over all data is not the goal, and would not be honest given the matrix. Each
module learns the mechanism its own data can identify:

| module | learns | data | must not be claimed to give |
|---|---|---|---|
| **Contact** | `f_C(patch, material)` | PSBinder + PepBD + plastic-specific | protein identity |
| **Adaptation** | `f_A(P) → adaptability` | silica bound/unbound + structural literature | PS adsorption |
| **Material** | `f_M(protein, M) → adsorption` | 208-polymer LESA | microplastic behaviour |
| **Context** | `f_E(protein, M, E) → Δadsorption` | BAD | cross-protein generalisation |
| **Corona** | `f_corona(P, M, C_i, t, competition)` | PLA / PS corona / PRIDE | absolute single-protein adsorption |

Every module's output is therefore **a mechanism contribution on a named scale**, never
"the adsorption". Fusion across them remains switched off until an expert clears the
out-of-fold agreement floor on a target with enough independent units — see
`docs/EXPERT_FUSION.md`.

---

## 7. How this changes the own-experiment design

The first own experiments are no longer "3–5 predicted-high plus 3–5 predicted-low". They
should be chosen to **connect the modules**, because that is where the public data is
structurally thin:

| group | selection rule | what it discriminates |
|---|---|---|
| **concordant** (≈4) | mechanistic ↑ and deep ↑ | a baseline both experts agree on — if this fails, a module is broken, not the fusion |
| **conflict** (≈4) | mechanistic ↑, deep ↓ (or the reverse) | **which expert is right** — a single experiment settles a disagreement no amount of public data resolves |
| **diverse** (≈4) | maximise `min_{i<j} d(P_i, P_j)` in embedding and structure space | whether the representation extrapolates at all, rather than interpolating |

Twelve experiments chosen this way do not produce twelve labels; they produce twelve
**discriminations**. That is the difference between adding data and reducing uncertainty.

A query like C0HKC5 becomes a mechanism probe rather than a score: contact Medium,
adaptation High, analog Low confidence, deep High, structure partial, direct adsorption
unresolved. Whatever the experiment returns then tells us *which module was wrong*, which
is worth more than a single accuracy number.

---

## 8. Open verification tasks

Recorded so nothing is silently assumed:

1. **PS corona protein count and per-condition protein tables** — obtain the full text or
   the deposited data. Do not cite a count until then.
2. **PS corona raw data availability** — confirm whether protein-level quantities are
   deposited or only PSM-level, which would repeat the PXD032162 problem.
3. **208-polymer LESA FigShare contents** — ❌ **RESOLVED, negatively.** See §9.
4. **Silica bound/unbound dataset** — identify the specific study and confirm the
   bound/unbound labels are per-protein with sequences.
5. **PXD061584 and PXD060795** — read-only re-check: these were previously found to be
   bovine serum (must not be pooled with human plasma) and to have an undetermined
   corona-vs-reference column identity respectively.

## 9. LESA deposit: the material axis is not available as labels

Retrieved and audited (`data/raw/PROVENANCE_lesa_meurs_2025.md`). The headline result is
negative and it changes this matrix.

`E8_quantification.zip` (931 MB, MD5 verified) unpacks to **24 Thermo `.raw` files** — a
dilution series of E8 medium at 10x/25x/50x, eight replicates each — and **not** to the
per-protein × per-polymer quantitative table that the paper's models were trained on. That
intermediate was not published. The polymer-screen spectra are in a separate 4.6 GB set of
array archives.

What *is* verified from the open-access full text is enough to constrain how the data may
ever be used:

* the four E8 proteins are co-incubated in **one droplet per polymer spot**, so the
  measurement is the outcome of **competition**, not single-protein adsorption — the project
  already treats corona as such;
* insulin is both the strongest adsorbing and the most abundant protein in the medium, a
  confound the authors state themselves;
* **only three of the four proteins were modelled** (insulin, transferrin, FGF-2); TGFβ1 is
  absent from the modelling with no stated reason;
* the pipeline imputes missing peptides to a floor of 1000, takes **geometric means across
  replicates**, and only then applies **SNR > 1.5**, which removes most of the library:
  70 / 45 / 60 of 208 polymers survive for the three proteins;
* every material descriptor is **computed** (Dragon / fragment), none measured. Per the
  project rule they are `computed`, never material facts;
* the authors state that SNR filtering distorted their own interpretation, and that "the
  covered chemical space is small".

**Consequence: the Material Expert's dataset is blocked.** Three routes exist — request the
processed table from the authors (recommended first), rebuild their MATLAB pipeline
(ProteoWizard + MATLAB R2017a + Bioinformatics Toolbox + Java 8, and the result would be our
reconstruction rather than their numbers), or treat the deposit as documentation only, which
is not worth doing because the published descriptor signs are model outputs, not findings.
