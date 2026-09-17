# Session handover — Stage 0 trunk verification, then Stage 0.5 protocol freeze

```
session retired   MORINGA-STAGE0.5-20260917-PROTOCOL-FREEZE
next session      MORINGA-FIX-S1-<date>-ALIGNMENT-AND-SPLIT
written           2026-09-17
```

Read `docs/STAGE0_5_PROTOCOL_FREEZE.md` first, then `docs/STAGE0_VERIFICATION.md`. This file
records only what a successor must know that those documents do not: what changed, what is
contaminated, what must be re-verified, and what to do first.

## 0. The one thing that matters

**Stage 1 is not frozen, because the split's homology control does not hold.** Finding S1:
the declared threshold is 30% identity and a cross-fold pair was measured at **89% identity
over 79% coverage**. A Stage 1 result on this split would be reported as transfer to unseen
proteins while some held-out proteins have near-identical training homologues — the exact
claim the branch exists to test. Do not run Stage 1 until this is fixed.

`config/stage1_protocol.json` was written and deliberately **deleted**. It must not exist
while S1 stands, and `tools/stage1_protocol.py` refuses to write it.

## 1. Verified state

**All seven gates PASS after Stage 0.5**, which fixed the endpoint-vocabulary defect that
made gate D fail. 432 tests pass. The machine-readable record is
`outputs/stage0/report.json`; the raw console is `outputs/stage0/run_console.txt`.

| gate | status | one-line |
|---|---|---|
| E environment | PASS | `python` (`D:\Anaconda3`, 3.11.13) runs everything; `D:\moringa-venv` runs the encoder only |
| T test suite | PASS | pytest executes 432/432; `unittest discover` executes a subset |
| D data + labels | **PASS** | 840 contrast rows reproduce twice; endpoint+estimand ontology enforced; sign frozen |
| S split | PASS | 280 proteins → 253 units; order-independent; no unit straddles a fold |
| P representation | PASS | 280 × 480, finite, bit-reproducible from a cold cache |
| B baseline | PASS | bit-identical reruns; folds an exact partition; control correctly undefined |
| L controls | PASS | permutation null matches theory; leakage positive control ρ = 1.000 |

**The gates are green and the project is still blocked.** The gate suite verifies the
apparatus; it does not verify that the split delivers the homology separation it declares.
Stage 0.5's own audit found that it does not (§0). Green gates plus a blocking scientific
defect is the correct state to hand over.

One caveat on gate S: it certifies that clustering is deterministic and that no sequence
*unit* straddles a fold. It does not certify that the units were computed with the right
sensitivity. That is finding S1, and it is why S's PASS must not be read as "the split is
sound".

## 2. What changed in this session

Stage 0 (commit `c81b997`), 375 tests passing then:

* `src/psbinder/datasplits.py` — `sequence_clusters` is now order independent. It was a
  genuine reproducibility defect: greedy clustering followed caller order, so the same
  dataset produced different folds depending on arrival order. The memoised path sorted
  internally for its cache key, which hid the bug.
* `src/psbinder/esm_worker.py` — `DEFAULT_HF_HOME` and the generated worker path were
  relative to the working directory. Run from a subdirectory they resolve to an empty
  store and the encoder silently re-downloads a second checkpoint copy.

Stage 0.5 (commit `16b5cb3`), 432 tests passing:

* `src/psbinder/pscorona_identity.py` (new) — the protein-group identity policy.
* `src/psbinder/stage1_evaluation.py` (new) — within-fold ρ, pre-declared aggregation,
  permutation null, RMSE baseline, fold-stability reporting.
* `src/psbinder/registry.py` — `ESTIMANDS`, the `estimand` field, canonical
  `corona_enrichment`.
* `src/psbinder/analog.py` — `same_target` requires endpoint **and** estimand;
  `AnalogCase.target_match` is what admits a case.
* `src/psbinder/pscorona.py` — two-axis card, withdrawn imputation semantics,
  `registered_contrast_delta`, `low_mode_weight`, `all_replicates_above_low_mode`.
* `src/psbinder/datasplits.py` — `_cached_local_align` memoisation; `_length_guard_allows`
  extracted and made order-symmetric; both S1 defects documented in place.
* `tools/stage1_protocol.py` (new) — identity policy, label-blind feasibility audit,
  protocol definition, and the homology guard that refuses to freeze a bad split.
* `tools/calibrate_sequence_prefilter.py` (new) — S1's measurements.

Also added and committed:

* `tools/stage0_verify.py` — the gate harness. Runs are ~25 min (`S` dominates).
* `tools/stage0_stats.py` — prints the apparatus figures from `oof_predictions.json`.
* `tools/reconcile_imputation_stats.py` — reproduces the withdrawn imputation finding.
* `docs/STAGE0_VERIFICATION.md`, `docs/STAGE0_5_PROTOCOL_FREEZE.md`,
  `docs/PROCESS_HYGIENE.md` — the reports and the permanent process rule.
* `outputs/stage0/`, `outputs/stage1/` — the evidence artifacts.

`README.md` **has** been corrected to document pytest instead of `unittest discover`, with
the current test count.

`tools/audit_ps_corona.py` was examined and then **reverted to its committed state**. An
early hypothesis that it mismapped cell indices was wrong; its pooled and per-condition
figures are self-consistent with what it prints. Do not "fix" it again without new evidence.

## 3. Contaminated or superseded results

`outputs/stage0/` was overwritten several times during the session. Anything written
before the final run is superseded. Two earlier gate-B statistics were computed with a
**permuted index space** (two orderings of the same proteins were conflated) and are
meaningless; the numbers in `docs/STAGE0_VERIFICATION.md` come from the final run only.
If `report.json` and the document disagree, the document is wrong — regenerate it.

A long-running background job (`pwsh-33`) was started on stale code and had to be killed;
its Python children held a file lock on `run_console.txt` and were terminated by matching
process command lines. Two other jobs (`pwsh-28`, `pwsh-30`) completed on superseded code.
No process of *this* project should still be running — **verify rather than assume**:

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*stage0_verify*' } | Select-Object ProcessId
```

### This machine is shared with another project — do not kill broadly

While Stage 0 ran, a **different** project was training on the same machine:
`C:\Users\董伯言\Desktop\EMG-project-hla-emg`, running six processes
(`tools\run_stage0_v1.py --tag stage0v1-20260917`, seeds 0/1/2), plus later
`trunk_diag_normalization.py`, `trunk_overfit_sanity.py` and a `braindecode` environment
running `audit/phase3b/20_verify_phase3b.py`. None of those belong to this repository.

**Near-miss, recorded deliberately.** Cleaning up the stale verifier was done by killing
processes matching `*stage0_verify*`. That pattern is safe only by luck: the other
project's entry point is `run_stage0_v1.py`, so a looser pattern such as `*stage0*` would
have killed three live training runs in a project this session does not own. A blanket
`Stop-Process -Name python` would have done the same.

**Rules for the successor:** before killing any process, print the full command line and
confirm the executable path is inside this repository. Never kill by process name. On
Windows a killed wrapper can leave orphaned children holding file locks, so check for
children too. If a file lock blocks a write, identify the holder rather than deleting the
file.

**Consequence for runtimes.** The gates compete for CPU, so wall-clock is unstable:
`S` has been observed at 513 s, 1181 s and longer, and `T` at 210–669 s. Gate *results*
were identical across all of those runs; only the clock moved. Do not read a long runtime
as a hang, and do not tune a timeout to a single observation.

## 4. Repository state

`HEAD` = `16b5cb3`, working tree clean. Three commits carry this work:

| commit | content |
|---|---|
| `c81b997` | Stage 0 apparatus verification |
| `1b6eb93` | every gate re-run against that commit; identical results |
| `16b5cb3` | Stage 0.5 protocol freeze and the S1 defect |

The Stage 0 evidence is commit-pinned: all gates were run twice with identical outcomes,
checksums, embedding fingerprint and permutation figures, the second time with no source file
modified. `docs/STAGE0_VERIFICATION.md` §Provenance records the comparison.

## 5. Decisions resolved, and what now blocks

All four decisions raised by Stage 0 were **settled by Stage 0.5** and are implemented and
tested. Do not reopen them:

1. **D1** — neither a distinct endpoint nor an alias. Two axes: `endpoint =
   corona_enrichment`, `estimand = surface_response_contrast`, and the strict analog gate
   requires both.
2. **D2** — the question was dissolved rather than answered. Cell-level imputation state is
   `unknown`; the low-mode indicator is a sensitivity diagnostic and must never filter the
   primary analysis.
3. **D3** — the per-condition table is superseded, not regenerated, because the semantics it
   was evidence for were withdrawn.
4. **D4** — multi-accession groups are excluded from Stage 1's primary set. 271 of 280 groups
   are eligible; every exclusion is recorded with its reason.
5. **Sign orientation** — frozen in `registered_contrast_delta` and asserted on all 840 rows.

**What blocks instead: finding S1**, the homology defect described in §0. It is a new blocker
raised by Stage 0.5's own audit, and it supersedes the old list.

## 6. First concrete actions for the successor

1. **Fix finding S1.** The prerequisite is a faster alignment: `local_align` is a pure-Python
   Smith–Waterman costing ~65 ms on a median protein pair and ~17 s on the longest, which is
   why the calibrated prefilter cannot be shipped. Target well under 1 ms per median pair
   (vectorised or banded DP, or an external implementation). Then lower `KMER_PREFILTER` to
   0.02, apply the coverage criterion to the *aligned window* rather than raw lengths, and
   update the two tests in `tests/test_calibration_and_data.py` that currently pin the
   defective behaviour.
2. Re-run `python tools/stage1_protocol.py` and confirm the measured cross-fold identity falls
   below the declared threshold **before** freezing anything. The tool enforces this.
3. Re-run `python tools/stage0_verify.py --gates E,D` and confirm D still passes.
4. Only then is Stage 1 definable. Its protocol is already written in
   `tools/stage1_protocol.py`; freezing it is a side effect of a clean audit run.
5. Do not revisit the Stage 0.5 protocol decisions — they are settled and tested.

## 7. Traps worth knowing

* **Never kill a process by name.** `docs/PROCESS_HYGIENE.md` is a permanent rule. Another
  project on this machine runs `tools/run_stage0_v1.py` with live seeds; `*stage0*` would
  match it. Print the command line and path first.
* **`python` ≠ `py -3`.** `py -3` resolves to `D:\python\python.exe`, which has no pytest and
  no scipy.
* **`local_align` is the bottleneck for every sequence-scale analysis.** It has a memoisation
  wrapper (`datasplits._cached_local_align`) added in Stage 0.5, but the underlying routine is
  still pure Python.
* **Runtimes are load-dependent.** Gate `S` has been observed at 513 s and 2317 s with
  identical results, because three other projects train on this machine. A long runtime is not
  a hang.
* **The Stage 0 apparatus figures are not evidence.** `Delta+ ~ +0.356`, `Delta- ~ +0.032` are
  EXPLORATORY and barred from every protocol choice. Stage 1 must use seeds that did not
  produce them.

