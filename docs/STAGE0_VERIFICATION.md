# Stage 0 — Trunk verification

```
session   MORINGA-STAGE0-20260917-TRUNK-VERIFICATION
scope     verify the experimental apparatus only
status    6 PASS / 1 FAIL / 0 UNKNOWN
commit    c81b997 (all gate results reproduced twice; see Provenance below)
machine   outputs/stage0/report.json
console   outputs/stage0/run_console.txt
reproduce python tools/stage0_verify.py --gates E,T,D,S,P,B,L    (from the repository root)
```

Stage 0 asks one question: **can the same input produce the same data, the same split,
the same embedding and the same number, with no leakage?** It does not ask whether a
protein representation predicts a corona response. No model, no mechanistic feature, no
loss and no hyper-parameter search was added. The baseline head is a closed-form ridge
at a fixed `alpha`, present only so that a number exists to be reproduced.

## Gate summary

| gate | what it establishes | status | failure class |
|---|---|---|---|
| **E** environment | one canonical interpreter; both suites executed | **PASS** | — |
| **T** test suite | every declared test executed; counts reconciled | **PASS** | — |
| **D** data + labels | contrasts reproduce from the workbook by two independent code paths | **FAIL** | data-protocol |
| **S** split | sequence-cluster grouping is deterministic and leakage-free | **PASS** | — |
| **P** representation | frozen ESM-2 is deterministic, 480-d, cached | **PASS** | — |
| **B** baseline | control/treatment pipeline runs end to end, bit-reproducibly | **PASS** | — |
| **L** controls | permutation null matches theory; leakage is detectable | **PASS** | — |

Gate D's failure is a **registered-endpoint vocabulary defect**, not a wrong label. Every
number in the PS-corona task reproduces. The task's endpoint identifier is not usable by
the rest of the repository, so the task cannot yet be registered as a dataset. Details in
escalation D1. No other gate is affected.

---

## E — environment

Canonical invocation, from the repository root:

| role | interpreter | python | key packages |
|---|---|---|---|
| test suite and all analysis | `python` → `D:\Anaconda3\python.exe` | 3.11.13 | numpy 1.26.4, scipy 1.13.1, sklearn 1.7.1, pytest 8.4.2, openpyxl 3.1.5 |
| pretrained encoder only | `D:\moringa-venv\Scripts\python.exe` | 3.11.13 | torch 2.14.0+cpu, transformers 5.17.0 |

The encoder runs in the isolated interpreter through a subprocess bridge, so the suite
interpreter needs no deep-learning stack. ESM-2 weights are present locally
(`cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D`, 136,008,798 bytes).

Two interpreters is the intended design, not an accident. What was *not* intended is that
`python` and `py -3` are different interpreters: `python` is Anaconda, `py -3` is
`D:\python\python.exe`, and the latter has no pytest and no scipy. Anything run through
`py -3` fails at import. **Use `python` from the repository root.**

Two path couplings were found and fixed during Stage 0 (both engineering, both silent):

* `esm_worker.DEFAULT_HF_HOME` was the relative `cache/huggingface`. Run from a
  subdirectory it resolves to a different, empty store, the model is reported absent, and
  the encoder re-downloads a second copy of the checkpoint. It is now anchored to
  `Path(__file__).resolve().parents[2]`. Same for the generated worker script path.
* `tools/stage0_verify.py` resolved its cache directories relative to the working
  directory, so it read one embedding store and wrote another depending on where it was
  invoked. All paths are now anchored to the repository root.

## T — the `373 claimed vs 184 verified` question, answered

`outputs/stage0/test_suite.txt` holds the raw output of both commands.

| command | executed | result |
|---|---|---|
| `python -m pytest tests -q` | **375** | 375 passed, 0 failed, 0 error, 0 skipped, exit 0 |
| `python -m unittest discover -s tests -v` | **186** | `OK`, exit 0 |

**The two numbers are not in conflict. They count different things, and the README
documents the narrower command.** `unittest discover` collects only `unittest.TestCase`
subclasses. Six test modules define plain classes with no base class, so 189 of the 375
declared test methods are never executed by it:

| module | tests |
|---|---|
| `test_pscorona.py` | 34 |
| `test_physics_corrections.py` | 34 |
| `test_analog.py` | 41 |
| `test_expertfusion.py` | 27 |
| `test_proteineffects.py` | 17 |
| `test_systemstate_and_patches.py` | 36 |
| **invisible to `unittest discover`** | **189** |
| visible (8 `unittest.TestCase` modules) | 186 |

`python -m pytest tests` collects exactly the 375 declared methods, so nothing is
undiscovered and nothing is silently skipped. The README's "94 offline tests" is stale by
281 methods; the README's `unittest discover` command is the real problem, because it
exercises 50.4% of the suite while reporting `OK`. **The README test command has been
corrected to pytest.**

The 375 includes two regression tests added in this session
(`test_clustering_does_not_depend_on_input_order`,
`test_cached_and_uncached_clustering_agree`), so the pre-existing count was 373 — which
matches the "373 claimed" figure exactly.

## D — PS-corona data and label construction

Source: `data/raw/ps_corona_brouwer_2024/12989_2024_563_MOESM2_ESM.xlsx`,
md5 `dc0b430083de1cad2223a685a9d6161e`, matching the recorded checksum.

**What reproduces.** The loader was checked against a second implementation that shares
no code with it — a direct read of the workbook in `gate_data()` — across all three
contrasts:

| check | result |
|---|---|
| rows compared (loader vs independent recomputation) | **840 / 840, 0 mismatches** |
| proteins per contrast | 280 |
| cells | 6,720 (280 × 24), **0 missing** |
| value range | 15.982 … 37.953 (log2 LFQ) |
| distinct protein ids | 280, no duplicates |
| `100_N→100_+` median Δ / reliability / high-confidence | −0.092 / 0.725 / 123 of 280 |
| `100_N→100_-` median Δ / reliability / high-confidence | +0.234 / 0.975 / 138 of 280 |
| `100_N→1000_N` median Δ / reliability / high-confidence | −0.114 / 0.975 / 139 of 280 |

The last three rows reproduce the **published table in the provenance record to the
digit**, including the reliability figures and the high-confidence counts. The audit's
pooled headline — 1,340 of 6,720 cells (19.9%) in the imputation mode, in the log2 bin
[18.98, 19.98) — also reproduces exactly.

**What is refused, correctly.** `assert_identifiable` allows the three marginal contrasts
and refuses `100_N→1000_+` (nonexistent state), `100_+→1000_N` and `100_N→1000_-`
(confounded), and identical states. `build_contrasts` refuses the `digested+serum` slice.
Every refusal was exercised and verified.

**Three findings that are not defects but do change what may be claimed.**

1. **The registered endpoint is unusable by the repository** (D1, blocking).
2. **The imputation proxy is 2.3× broader than the published headline** (D2). The
   loader's `reliability` treats every cell at or below the valley floor (log2 ≤ 21.0) as
   certainly imputed — 3,076 of 6,720 cells, 45.8% — while the audit's headline counts
   only the single dominant histogram bin, 19.9%. The `delta` label is unaffected, because
   it is an unweighted mean of condition means. `reliability` and `high_confidence` are
   built on the valley.
3. **The provenance record's per-condition imputation table does not reproduce** (D3):
   none of the 8 published values matches a condition-level mean under either definition,
   although the pooled headline does.

## S — grouped sequence-cluster split

**Sequence resolution was broken and is now fixed.** 36 of the 280 protein groups carry
UniProt accessions that are now **inactive** — deleted from the sequence source after the
2024 dataset was built. A plain UniProt stream lookup returns nothing for them, so the
first Stage 0 attempt silently resolved only 244 of 280 (87%). They are recovered from
**UniParc**, the archival sequence database, which retains the sequence and records the
source organism even after the UniProtKB entry is deleted. Coverage is now 280 of 280:
244 live + 36 recovered, with 0 unresolved. Organism was cross-checked against the fasta
header for every recovered entry; 3 accessions report only a genus or clade taxon
(`Bos`, `Pecora`), which is consistent and not a conflict.

This is an engineering fix, not a scientific choice: a lookup that quietly drops one
protein in eight would silently shrink the training set to whatever happened to still be
live. See `outputs/stage0/resolved_sequences.json` for the rule, the accessions and the
organism evidence.

**Leakage and determinism.**

| property | result |
|---|---|
| sequence units at identity 0.70 | **253** for 280 proteins (229 singletons, 22 pairs, 1 triple, 1 quadruple) |
| `assign_splits` under reordered input | **bit-identical** |
| third-party split seeds | 3, all non-degenerate, all populated |
| fold counts (196 / 42 / 42 proteins) | 128 of 280 proteins change fold between seeds 0 and 1 |
| **all three contrasts of every protein land in the same fold** | **280 / 280, 0 spanning** |

That last row is the one that matters. Each protein appears in three contrasts with an
identical sequence; if they could straddle a fold boundary, a held-out contrast would not
be independent of the training set. They cannot.

**A reproducibility defect in production code was found and fixed.** `sequence_clusters`
was order dependent: greedy clustering visits sequences in caller order, so the same
dataset handed over in a different order produced a different partition. The memoised
path (`cached_sequence_clusters`) sorts internally for its cache key, which is why the
defect stayed hidden. Membership is now a function of the set of samples, not their
arrival order, and two regression tests pin it.

## P — frozen ESM embedding

| property | result |
|---|---|
| sequences embedded | 280 of 280, width **480** (ESM-2 t12, 35M) |
| matrix shape | 280 × 480, all finite, no degenerate row |
| matrix fingerprint | `1793f00da00fcc021bf9d40b` |
| cold-cache recomputation of 5 sequences | **bit-for-bit identical**, max abs delta **0.0** |
| unknown backend | refused (`ok=False`), never fabricated |

The cache is keyed by sequence, not by protein id, because two proteins can share a
sequence. Every consumer downstream indexes by protein id, so the re-keying happens once
and explicitly; confusing the two spaces yields zero matches rather than an error, which
is how it goes wrong silently.

## B — minimal baseline pipeline

Frozen configuration: 5 grouped folds, `alpha = 1.0`, frozen ESM-2 mean-pooled features,
target `Δ = Y(target) − Y(neutral)`, seed 20240917. Arms: train-mean control and
frozen-ESM ridge.

| property | result |
|---|---|
| folds are an exact partition | yes, and no sequence unit is shared between train and test |
| rerun of the identical configuration | **bit-for-bit identical predictions** |
| train-mean control | constant within every fold, equal to that fold's training mean |
| control on the pooled statistic | **undefined** — the correct answer, see below |
| pooled statistic self-test | 4 synthetic arms with known answers all reproduced |

## L — permutation and leakage controls

| control | result |
|---|---|
| permutation null, 20 shuffles | mean −0.001, sd 0.078 against a theoretical 0.060 for n = 280 (ratio 1.31) |
| **leakage positive control** (target supplied as a feature) | **ρ = 1.000** |
| random predictor | ρ = −0.021 |

The positive control is the one that licenses the others: a target-as-feature arm scores
1.000, so this harness *can* detect leakage, and the fold-integrity and permutation
results are therefore meaningful rather than vacuous.

## Apparatus figures — not a Stage 1 result

Reported because a pipeline that produces no number is not verified, and because
`tools/stage0_stats.py` must be able to print them at all. **These are not a Stage 1
result, no effect has been established, and nothing here may be quoted as evidence about
protein representation.**

| contrast | ρ, fold-standardized | ρ per fold | naive concatenation |
|---|---|---|---|
| `Δ+ = amine − neutral` (in scope) | **+0.356** | +0.344, +0.109, +0.319, +0.573, +0.440 | −0.087 |
| `Δ− = carboxyl − neutral` (in scope) | **+0.032** | +0.009, +0.103, +0.084, +0.070, −0.112 | −0.044 |
| `100_N→1000_N` (out of Stage 1 scope) | +0.172 | +0.040, +0.273, +0.165, +0.098, +0.299 | −0.019 |

The third contrast is computed because the same code produces it and it is identifiable;
it is **out of Stage 1 scope** and is apparatus evidence only, not a second hypothesis.

### Why the two ρ columns disagree, and why it matters for Stage 1

This was the most consequential thing Stage 0 found. Concatenating each fold's held-out
predictions and correlating once is **not a valid pooled statistic** when the folds sit on
different scales, and here they do: the ridge intercept is fitted per fold, so the folds
occupy different prediction ranges while their fold-mean targets differ by several units.
The global rank order is then driven mostly by which fold a protein came from.

For `Δ+` the two statistics have **opposite signs**: −0.087 pooled against +0.356
fold-standardized, whose per-fold values are all positive. The naive statistic would have
reported a null-to-negative result from data whose every fold is positive. It also credits
the train-mean control with +0.245 on the concatenated statistic and −0.087 on the
fold-standardized one, while the control ranks nothing at all — its fold-standardized
value is correctly **undefined**.

An earlier version of this harness additionally conflated two orderings of the same
proteins — fold membership expressed in `sample_ids` order while predictions were
assembled fold by fold — which permuted the index space and made every pooled figure
meaningless. It is recorded here because it is exactly the class of failure Stage 0
exists to catch, and it was caught only because the train-mean control is *required* to
score undefined.

**Stage 1 must freeze the fold-standardized definition before looking at any result.**
`tools/stage0_verify.py` carries a four-case self-test for it, and the harness asserts
that the fold-constant control scores undefined in every contrast, so a recurrence of
this class of error fails loudly instead of producing a plausible number.

## Escalations — decisions Stage 0 must not make

### D1 — the registered endpoint is not in the repository's vocabulary (blocking)

`pscorona.dataset_card()` and the provenance record both register the endpoint as
`corona_surface_response`. `registry.ENDPOINTS` does not contain it, and
`analog.CANONICAL_ENDPOINT` cannot map it. Consequence: no `DatasetSample` can carry this
endpoint, so the PS-corona task **cannot be registered as a dataset** and no Stage 1 run
can consume it through the registry path.

Two defensible resolutions, and they are different scientific statements:

* add it as a **distinct** endpoint — a response to a surface perturbation is not an
  abundance, so the analog/evidence machinery must never equate the two; or
* declare it an **alias** of `corona_enrichment` — they are comparable enough to share
  evidence.

Stage 0 recommends the first, on the grounds that the whole point of the endpoint label is
that the contrast cancels absolute abundance. It has **not** implemented either.

### D2 — is the valley the intended definition of "measured"?

`reliability` and `high_confidence` are derived from the valley floor (45.8% of cells
certainly imputed), not from the audit's headline mode bin (19.9%). Only 51.4% of cells
count as measured anywhere in the matrix. Consequence: the high-confidence-only vs
full-data comparison that the provenance record registers as the first benchmark would
compare a **high-abundance protein subset** against all proteins, so a difference between
them would not be interpretable as "imputation sensitivity". The `delta` label is
unaffected.

### D3 — the provenance record's per-condition imputation table does not reproduce

`data/raw/PROVENANCE_ps_corona_brouwer_2024.md` §5.5 and `outputs/ps_corona_audit.json`
publish per-condition shares (15.7% … 31.4%) and derive "within serum spread 2.5 points"
and "within digested+serum spread 11.1 points". Recomputed from the same workbook, **none
of the 8 values reproduces** as a condition-level mean under either definition: the
mode-bin means are 13.81–26.07% (spreads 3.1 and 6.3 points), the valley-floor means are
31.55–61.55% (spreads 9.6 and 17.7 points). The pooled 19.9% headline *does* reproduce,
so the published table and the published headline are not describing the same operation.

The qualitative conclusion survives under both definitions — every digested condition is
more imputed than every serum condition — so the decision resting on it ("only the serum
slice is a valid training slice") is **not** affected. The quoted spread is.
`python tools/reconcile_imputation_stats.py` reproduces this.

### D4 — multi-accession protein groups

11 of 280 groups carry more than one accession (semicolon-separated); 2 include a `CON__`
contaminant; 3 span **both** Bos taurus and Sus scrofa. Resolving a group to a sequence
requires choosing one accession, which silently discards the others, and the `species`
field then attributes the whole group to one species. Stage 0 uses the first
non-contaminant accession and records that rule; whether that is right — versus expanding
to all accessions or excluding these groups — is label semantics, not engineering.

### H1 — the header does not match this deployment

The mandate describes a repository where many lines (mechanism, ESM, Analog, BAD, PLA,
PS corona, LESA, own experiment) have been pruned to one path, and refers to a handover
document that fixes the Stage 0 scope. **No such handover document exists in this
repository** (`docs/research_reviews/` does not exist; there is no `HANDOVER` or `REVIEW`
file anywhere). Meanwhile `docs/MECHANISM_COVERAGE_MATRIX.md`,
`docs/ANALOG_EXPERT.md`, `docs/EXPERT_FUSION.md` and `docs/BAD2_EXPERIMENT.md` are all
present and were modified within hours of this session starting, and
`docs/EVALUATION_RESULTS.md` still carries PLA corona results. Seventeen source modules
are not reachable from the PS-corona path.

Stage 0 executed the scope as literally specified. If the pruning was supposed to be
reflected in this working tree, it is not; if it is a plan rather than a state, the
counts above say how much is currently on disk.

## What Stage 0 does not establish

* **Nothing about protein representation.** No effect is claimed, in either direction.
* **Nothing about Stage 1 success criteria.** The "pre-registered meaningful effect"
  threshold is not defined here and must be fixed before Stage 1 runs.
* **The imputation question is not settled.** `high_confidence` is an abundance
  threshold, not a measurement-quality threshold (D2).
* **Sequence resolution uses a proxy.** One representative accession per protein group
  (D4); the recovered UniParc sequences are the accession's archived sequence and may
  differ from what the original MaxQuant search database contained.
* **Single-contrast-dependent conclusions are not checked.** Gates B and L run all three
  contrasts, but the permutation null is computed for `Δ+` only.
* **Provenance is commit-pinned.** Every result above was produced twice, by two
  independent full runs, and the two agree exactly: the same gate outcomes, the same
  pscorona source checksum, the same 280 × 480 matrix fingerprint
  `1793f00da00fcc021bf9d40b`, the same 253 sequence units, and the same permutation
  figures to every digit reported. The second run executed against commit
  **`c81b997`** with no source file modified — the only working-tree differences were an
  edit to a `.md` provenance record and the harness's own generated probe file, neither
  of which any gate reads.

## Reproducibility of the run itself

| quantity | run 1 | run 2 (clean commit) |
|---|---|---|
| gate outcomes | E,T,S,P,B,L PASS · D FAIL | **identical** |
| pscorona workbook sha256 | `696735cc980091527180…` | **identical** |
| loader vs independent recomputation | 0 mismatches / 840 rows | **0 mismatches** |
| embedding matrix fingerprint | `1793f00da00fcc021bf9d40b` | **identical** |
| sequence units at identity 0.70 | 253 | **253** |
| proteins spanning folds | 0 | **0** |
| `Δ+` fold-standardized ρ | +0.3559266 | **+0.3559266** |
| permutation null mean / sd | −0.00124 / 0.07829 | **−0.00124 / 0.07829** |
| leakage positive control | 0.99999 | **0.99999** |

Wall-clock is the one thing that did **not** reproduce, and the cause is known: this
machine also runs another project's training jobs
(`…/Desktop/EMG-project-hla-emg`, three `run_stage0_v1.py` seeds). Gate `S` took 513 s
uncontended and 2317 s under that load; gate `T` ranged 210–669 s. Results were identical
every time. Runtime is not evidence of anything here and no timeout should be tuned to a
single observation.
