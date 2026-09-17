# Session handover — Stage 0 trunk verification, then Stage 0.5 protocol freeze

```
session retired   MORINGA-STAGE0.6-20260917-HOMOLOGY-FIREWALL-REPLACEMENT
next session      MORINGA-STAGE1-<date>-PS-SURFACE-RESPONSE
written           2026-09-17
```

Read `docs/STAGE0_6_HOMOLOGY_FIREWALL.md` first, then `docs/STAGE0_5_PROTOCOL_FREEZE.md`
and `docs/STAGE0_VERIFICATION.md`. This file records only what a successor must know that
those documents do not: what changed, what is contaminated, what must be re-verified, and
what to do first.

## 0. The one thing that matters

**Stage 1 ran; Stage 1D then tested whether its result is a species artefact. It is not.**

```
Stage 1   amine      weighted aggregate +0.3104, null 95th 0.0840, p = 0.00498 (p_adj 0.00995)
Stage 1   carboxyl   weighted aggregate +0.0037, null 95th 0.1038, p = 0.483   -> NULL
Stage 1D  bovine-only amine +0.5116, null 95th 0.1253, 5/5 folds positive
          species-only baseline -0.0717          species eta^2 = 0.0003
```

| contrast | verdict |
|---|---|
| **amine vs neutral** | **provisional KEEP** — rank signal beyond the 30% firewall, not a species artefact |
| **carboxyl vs neutral** | **KILL** for the current hypothesis — null, sign flips across partitions, 0/5 RMSE |

Raw results: `docs/STAGE1_RESULTS.md` and `docs/STAGE1D_SPECIES_DIAGNOSTIC.md`. Machine
records: `outputs/stage1/stage1_results.json`, `outputs/stage1/stage1d_results.json`.

**What this is: ranking information, not calibrated amplitude.** Amine improves aggregate RMSE
by only 1.1% with 3/5 folds beating the baseline; bovine-only by 12.4% with 4/5. No accuracy
claim is supported on either contrast.

**Still live, in priority order:**

1. **Within-bovine imputation confound.** Stage 1D removed the *species-linked* part of the
   processed-data concern; it did **not** remove the within-bovine part. Bovine proteins are
   still 21.2% low-mode in serum-only, with 10 of 200 fully in the low mode.
2. **Calibrated magnitude.** Untested and parked.
3. Everything else — material/LESA, mechanism, analog, human transfer, generic corona — parked.

**No next step has been chosen.** Stage 1D was a diagnostic; no architecture, backbone,
mechanistic feature, material descriptor or analog layer was introduced, and no carboxyl rescue
was attempted.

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
  protocol definition, and the freeze gate.
* `tools/calibrate_sequence_prefilter.py` (new) — S1's measurements.

Stage 0.6 (the homology firewall replacement), 457 tests passing:

* `src/psbinder/homology_firewall.py` (new) — exact pairwise similarity via parasail,
  the similarity graph, connected components, fold assignment, the hard verification, and
  five regression controls.
* `tools/stage0_6_firewall.py` (new) — the runnable verification over the 271 proteins.
* `src/psbinder/datasplits.py` — the legacy path is documented as defective and barred from
  Stage 1; `_cached_local_align` memoisation kept.
* `tools/stage1_protocol.py` — binds Stage 1 to `homology_firewall` v`stage0.6` and refuses
  to freeze unless the firewall passes with no failed control and no spanning component.
* `pyproject.toml` — `homology = ["parasail>=1.3.4"]`.
* `config/stage1_protocol.json` — **written and frozen** (previously withheld).
* `tests/test_homology_firewall.py` (new) — 25 tests, including the S1 pair as a control.
* `docs/STAGE0_6_HOMOLOGY_FIREWALL.md` — the report.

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

Four commits carry this work; the tree is clean at the head of the Stage 0.6 commit.

| commit | content |
|---|---|
| `c81b997` | Stage 0 apparatus verification |
| `1b6eb93` | every gate re-run against that commit; identical results |
| `16b5cb3` | Stage 0.5 protocol freeze and the S1 defect |
| *(Stage 0.6)* | homology firewall replacement, and the Stage 1 config frozen |

The Stage 0 evidence is commit-pinned: all gates were run twice with identical outcomes,
checksums, embedding fingerprint and permutation figures, the second time with no source file
modified. `docs/STAGE0_VERIFICATION.md` §Provenance records the comparison.

**One dependency is new.** `parasail>=1.3.4` is required by `psbinder.homology_firewall` and
declared in the `homology` extra. It is installed in the suite interpreter (`D:\Anaconda3`).
Without it the firewall module cannot import and Stage 1 cannot run.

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

**Finding S1 is resolved by Stage 0.6** (§0). **Nothing blocks Stage 1.**

## 6. First concrete actions for the successor

Stage 1 is now definable. The protocol is frozen in `config/stage1_protocol.json`.

1. Re-run `python tools/stage0_6_firewall.py` (4 seconds) and confirm
   `max_cross_fold_S_short < 0.30` and 5/5 controls. Do not trust this document — trust a
   fresh run.
2. Re-run `python tools/stage0_verify.py --gates E,D` and confirm the gates still pass.
3. Read `config/stage1_protocol.json` and confirm it matches what is intended. It is frozen;
   changing it invalidates the pre-registration and must be an explicit decision.
4. Run Stage 1 against that config. The primary endpoint is the within-fold Spearman rho
   with the pre-declared test-size-weighted aggregation; the null is a label permutation; the
   mean baseline is scored on RMSE. Report every per-fold value.
5. Report the result regardless of direction. A null on Δ⁻ is as informative as a signal on
   Δ⁺, and if Δ⁺ ≈ +0.356 disappears on the separated split that is a valuable finding: the
   original signal would have been largely close-sequence transfer.

## 7. Traps worth knowing

* **Never kill a process by name.** `docs/PROCESS_HYGIENE.md` is a permanent rule. Another
  project on this machine runs `tools/run_stage0_v1.py` with live seeds; `*stage0*` would
  match it. Print the command line and path first.
* **`python` ≠ `py -3`.** `py -3` resolves to `D:\python\python.exe`, which has no pytest,
  no scipy and no parasail.
* **`parasail` is required for Stage 1** and lives in the `homology` extra
  (`pip install -e ".[homology]"`). It is installed in the suite interpreter.
* **`local_align` is still the slow pure-Python aligner** and is still used by
  `datasplits.sequence_clusters`. Do not use that path for Stage 1.
* **Do not read `pairwise_alignments.csv.gz` as JSON** — it is gzipped CSV, 36,585 rows.
* **Runtimes are load-dependent.** Gate `S` has been observed at 513 s and 2317 s with
  identical results. A long runtime is not a hang.
* **The Stage 0 apparatus figures are not evidence.** `Delta+ ~ +0.356`, `Delta- ~ +0.032`
  are EXPLORATORY and barred from every protocol choice. Stage 1 must use seeds that did not
  produce them.
* **MMseqs2 is not available here** (no win-64 build; WSL cannot reach localhost). If it
  becomes available, re-running the same alignments is a 4-second job and U6 would close.


