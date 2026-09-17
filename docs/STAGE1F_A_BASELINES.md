# Stage 1F-A — mature baseline reconstruction and protocol freeze

```
session   MORINGA-STAGE1F-A-BASELINE-RECONSTRUCTION
scope     build and verify the representation ladder; freeze the comparison protocol
not done  no predictive performance was computed, and no outcome was read
verdict   apparatus VERIFIED for B1, B2, B4;  B3 BLOCKED at 55 of its 91 features
```

The question Stage 1F-B will ask is whether the frozen ESM-2 representation carries
information that established protein descriptors do not. That question is only meaningful
if every representation is built on the same proteins in the same order, through the same
probe, with the same folds and the same held-out targets. Building that apparatus is all
this stage did.

---

## 1. Where the numbers live

| artifact | what it is |
|---|---|
| `outputs/stage1f/representation_report.json` | the ladder: shapes, feature names, fingerprints, and 16 checks |
| `outputs/stage1f/b3_validation.json` | feature-by-feature reproduction of the published representation |
| `config/stage1f_protocol.json` | the frozen Stage 1F protocol, sha256 `563732aca84e138202e00af37d5911d2c4215c30f3b9ce9e0fdca4677674213c` |
| `config/stage1f_b3_specification.json` | the recovered 91-feature specification, sha256 `d3e83f3cd9766ca0dd01c95c0648b7292e14c8493462164205458280cc9fe707` |
| `src/psbinder/representations.py` | B1 and B2 |
| `src/psbinder/fold_preprocessing.py` | the frozen probe: train-fold scaling, then ridge |
| `src/psbinder/component_bootstrap.py` | the paired component bootstrap |
| `tools/stage1f_baselines.py` | builds and verifies the ladder; reads no outcome |
| `tools/stage1f_b3_spec.py` | recovers and validates the B3 specification against the authors' release |

---

## 2. The population

271 eligible protein groups, `sorted(group_id)`, the same list and the same order the
Stage 1 run used. Every representation is built on that list, and the ordering is
**checked rather than asserted**: each representation is rebuilt against a permuted protein
list (seed 20240917) and the permuted matrix must equal the original rows under that same
permutation. That is what proves row `i` describes protein `i` — a builder that sorted
internally, cached by position, or coupled rows across proteins would produce a correctly
shaped matrix and still fail it. A second check confirms the comparison is not vacuous by
showing that a reversed protein order changes the signature.

```
row_index_maps_to_protein_index   B1 true   B2 true   B4 true
protein_order                     sorted(group_id), 271 proteins (A0A0A0MP92 … Q9TTJ5)
```

B3 has no matrix, so it has no ordering to check; that is the blocker in §6 and not an
alignment failure.

`max cross-fold S_short < 0.30` and the 229 components are inherited unchanged from the
Stage 1 homology firewall. Nothing about the split was redefined.

---

## 3. B1 — AAC20

20 features, order fixed to `ACDEFGHIKLMNPQRSTVWY`, definition `count(a) / sequence_length`
taken literally: the denominator is the whole sequence, so for the three sequences carrying
an ambiguous residue the fractions sum to slightly less than 1.

```
shape          (271, 20)
fingerprint    0000961d9d142f982f2412e7
finite         yes
determinism    bit-identical rebuild
```

---

## 4. B2 — Classic29

20 composition features plus 9 whole-protein descriptors, all from BioPython 1.88's
`ProteinAnalysis`:

| # | feature | definition |
|---|---|---|
| 1–20 | `aac_<AA>` | `count(residue) / full sequence length` |
| 21 | `sequence_length` | `len(sequence)` — the unmasked length |
| 22 | `molecular_weight` | `ProteinAnalysis.molecular_weight()` |
| 23 | `aromaticity` | `ProteinAnalysis.aromaticity()` |
| 24 | `instability_index` | `ProteinAnalysis.instability_index()` (Guruprasad et al. 1990) |
| 25 | `isoelectric_point` | `ProteinAnalysis.isoelectric_point()` |
| 26 | `gravy` | `ProteinAnalysis.gravy()` (Kyte–Doolittle) |
| 27 | `helix_fraction` | `secondary_structure_fraction()[0]` |
| 28 | `sheet_fraction` | `secondary_structure_fraction()[2]` |
| 29 | `turn_fraction` | `secondary_structure_fraction()[1]` |

```
shape          (271, 29)
fingerprint    dc8646e0df3d610786fa1ef0
finite         yes
determinism    bit-identical rebuild
```

**The tuple-order trap.** BioPython returns `(helix, turn, sheet)`, and before version 1.82
it returned the values in a different order than it documented. The three are unpacked by
name, and a test pins the mapping with pure-helix, pure-sheet and pure-turn sequences. It
also records that `L` is in both the helix and the sheet residue set, so a pure-helix
sequence legitimately shows a non-zero sheet fraction — that overlap is BioPython's
definition, not a transposition.

**Ambiguous residues.** Three of the 271 sequences (P00745, P33072, Q29375) each carry
exactly one `X`. BioPython's mass, DIWV and pKa tables have no entry for it and raise, so
non-standard residues are removed before the descriptors are computed while
`sequence_length` keeps the real length. Removing one residue from 456, 418 and 132
changes nothing measurable, and the rule is label-blind and recorded in the frozen config.
This is the one data-handling decision in this stage; it is a convention forced by the
library, not a modelling choice, and the affected proteins are named.

**What is deliberately absent.** No charge score, W/F/Y score, hydrophobic patch, cysteine
score, mechanistic prior, pH-specific charge or adsorption feature. The repository already
has such things in `psbinder.features` for its earlier peptide path; that module is not
imported here, and tests assert the absence both from the feature list and from the import
graph. The point of B2 is to be a baseline we did not design.

---

## 5. B4 — frozen ESM480

Reused through the Stage 1 pipeline, with no re-selection of layer, pooling, projector or
head:

```
model          facebook/esm2_t12_35M_UR50D, mean pooling
shape          (271, 480)
fingerprint    7291b0b8f8b44ddb93b53a0a
stage 1 says   7291b0b8f8b44ddb93b53a0a   MATCH
```

The matrix is bit-reproducible from the cache, and it is the same matrix Stage 1 scored, so
Stage 1F-B compares the representation that actually produced the Stage 1 result.

---

## 6. B3 — the published literature representation: **BLOCKED**

Source: Ouassil, Pinals, Del Bonis-O'Donnell, Wang & Landry, *Science Advances* **8**(1)
eabm0898 (2022), doi `10.1126/sciadv.abm0898`, code at
`github.com/NicholasOuassil/swnt-protein-corona-ML`, data `10.5281/zenodo.5641450`.

### 6.1 The specification is recovered exactly

91 features, in the release's own column order:

| group | n | source |
|---|---|---|
| `frac_aa_<AA>` | 20 | composition over the full sequence length |
| BioPython scalars | 15 | molecular weight, aromaticity, instability index, flexibility mean/std/var/max/min/median, isoelectric point, secondary structure helix/turn/sheet/disordered, GRAVY |
| `length` | 1 | sequence length |
| NetSurfP-2.0 | 55 | exposure, RSA/ASA statistics, per-residue exposure fractions, q3 fractions, disorder |

The post-ANOVA subset of 38 is **not** used as the primary representation. Those 38 were
selected by ANOVA against the authors' own SWCNT labels; a label-selected subset is not a
label-independent baseline, and its member names are not printed anywhere in the paper or
its supplements in any case.

### 6.2 36 of the 91 are reproduced against the authors' own release

The repository ships the sequences it used, so the published values can be checked protein
by protein. Rows were joined to sequences by exact amino-acid composition; 172 of the 174
released rows matched.

| block | result |
|---|---|
| 20 × `frac_aa_<AA>` | exact, max \|diff\| ≤ 5.6e-17 |
| aromaticity, instability index, isoelectric point, GRAVY | exact, max \|diff\| ≤ 7.1e-15 |
| 6 × flexibility statistics | exact, max \|diff\| ≤ 4.4e-16 |
| helix / turn / sheet / disordered | exact, max \|diff\| ≤ 2.5e-16 |
| `length`, `molecular_weight` | exact **after** dividing by the release cohort maximum |
| 55 NetSurfP-2.0 features | not computable here |

**The validation corrected the published definition.** The paper's secondary-structure
columns do **not** reproduce under current BioPython, whose residue sets are
`E,M,A,L,K` / `N,P,G,S,D` / `V,I,Y,F,W,L,T`. They reproduce exactly as plain residue
fractions over the sets the paper's own table prints — `V,I,Y,F,W,L` for helix, `N,P,G,S`
for turn, `E,M,A,L` for sheet, and `disordered = 1 − sum`. Anyone re-deriving this block
from a modern BioPython call will silently get a different feature. The validated sets are
recorded in the specification.

### 6.3 Why it is blocked

**B3-BLOCK-1 — 61% of the representation cannot be computed here.** The 55 NetSurfP-2.0
features need per-residue RSA, ASA, q3 secondary-structure state and disorder probability.
The release ships those values only for its own 174 human plasma/CSF proteins, and this
project's 271 proteins have **zero** identifier overlap with them. Computing the values
requires the standalone NetSurfP-2.0 package, which is:

* released only through an academic licence form whose download link is emailed, so
  obtaining it means a human accepting a licence agreement; and
* **Linux-only** — the DTU download page offers no Windows package.

Neither condition is something this session can satisfy, and the mandate's instruction is
explicit: if the published representation cannot be exactly reproduced, stop rather than
assemble something similar. **No substitute predictor, no truncated variant and no
re-derived approximation has been built.** The specification is recorded so the decision is
cheap to make.

**B3-BLOCK-2 — 2 features are normalised against the authors' cohort.** `length` is
`raw / 4563` and `molecular_weight` is `raw / 515598.2103`, where both divisors are the
maximum over the authors' own 174 proteins. The divisor is a property of their cohort, not
of the protein, and the three available choices — keep their constant, use this project's
maximum, or use the training-fold maximum — are not equivalent.

### 6.4 Decisions the PI has to make

1. Obtain NetSurfP-2.0 under an academic licence, run it on the 271 sequences, and complete
   B3 exactly as published.
2. Replace B3 with a different published descriptor set that is fully computable here —
   a change of baseline, needing its own provenance record.
3. Drop B3 and report B4 against B2 with the literature rung absent. This is the weakest
   option scientifically and must be labelled as such, because the ladder's most demanding
   comparison is then never made.
4. For B3-BLOCK-2, choose one of the three normalisation options.

---

## 7. The frozen probe

```
representation -> StandardScaler(fit on the training fold only) -> ridge(alpha = 1.0)
```

`alpha` is fixed at 1.0 and is never selected. Scaling statistics are computed from the
training fold and nowhere else: the scaler can only be constructed from a training matrix,
and tests assert that changing the held-out rows changes neither the fitted mean and scale
nor the transformed training rows, and that a whole-matrix fit gives different statistics.

The two implementations agree with `sklearn.preprocessing.StandardScaler` feature for
feature on a matrix with no constant column.

**A constant training feature.** A column whose training-fold population standard deviation
is exactly zero has no defined z-score. The frozen rule is to **drop** it, identically from
the training and the held-out matrix. Dropping is not a modelling choice: for this head it
is provably equivalent to the alternative of keeping the column as a constant zero, because
a centred zero column contributes only `alpha` to its own diagonal entry of the normal
equations and nothing to the right-hand side, so its weight solves to zero. A test
constructs both treatments and asserts the predictions agree to 1e-11, so the rule cannot
change any number the probe produces.

---

## 8. The paired component bootstrap

```
D = weighted_rho(ESM480) - weighted_rho(literature)
```

The resampling unit is the **homology component**, resampled within each held-out fold,
because proteins inside a component are held out together by construction and their errors
are not independent. Resampling proteins would treat 271 correlated observations as 271
independent ones and narrow the interval for a reason that has nothing to do with the data.

The algorithm is fixed before any result exists: resample components with replacement
within each fold keeping the fold's component count; take the resampled components' member
proteins with their held-out targets and **both** arms' predictions so the pairing is
preserved exactly; recompute each fold's rank correlation for both arms on the same
resampled rows; aggregate with the pre-declared test-size weighting; record `D`.
`B = 5000` draws, percentile 95% interval.

It produces **no p-value** and is never described as one. A draw that loses every fold to an
undefined rank correlation is counted and reported rather than silently dropped, and
misaligned folds, components or targets raise instead of returning a plausible number.

The bootstrap was validated on toy data and **not** executed on real predictions: that is
Stage 1F-B.

---

## 9. What was not done

| constraint | held |
|---|---|
| read `Delta_amine` / `Delta_carboxyl` | **no** — no contrast loader is called anywhere in this stage |
| predictive performance | **not run** |
| hyper-parameter tuning | none; `alpha = 1.0` fixed |
| feature selection | none — no ANOVA, no screening, no top-k |
| new architecture | none |
| deep-learning training | none |
| ESM fine-tuning / layer or pooling change | none |
| carboxyl rescue | none — the carboxyl branch is not touched |
| split / endpoint / estimand change | none — inherited verbatim |
| B3 substitute | **none built** |

A test asserts the last point structurally: no output file under `outputs/stage1f/`
contains a per-fold rho or a weighted aggregate, and there is no B3 builder to call.

---

## 10. Open unknowns

1. **Whether B3 can be completed at all**, pending the NetSurfP-2.0 licence decision.
2. **The normalisation choice** for `length` and `molecular_weight`.
3. **Whether the primary comparison has an adequate second arm.** If B3 stays blocked and
   is not replaced, the strongest available statement is B4 against Classic29, which is a
   weaker claim than the mandate's ladder was designed to support.
4. **Whether the ladder's rungs are far enough apart.** B3's non-NetSurfP block is
   AAC20 + 15 BioPython scalars + length; B2 is AAC20 + 9 of those + length. If B3 is
   completed, the B3-vs-B2 difference will be dominated by the 55 NetSurfP features rather
   than by the whole descriptor family, and that should be reported rather than glossed.
5. **Nothing about the biology.** This stage produced no result about the corona, and none
   of its output should be read as one.
