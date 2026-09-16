# Session handover — Stage 0 trunk verification

```
session retired   MORINGA-STAGE0-20260917-TRUNK-VERIFICATION
next session      MORINGA-STAGE1-20260918-PS-SURFACE-RESPONSE
written           2026-09-17
```

Read `docs/STAGE0_VERIFICATION.md` first. It holds the gate-by-gate result, the evidence
behind each verdict, and the four escalations that need a decision. This file records only
what a successor must know that is not in that document: what changed, what is contaminated,
what must be re-verified rather than trusted, and what to do first.

## 1. Verified state

Six of seven gates PASS and one FAILs. The machine-readable record is
`outputs/stage0/report.json`; the raw console is `outputs/stage0/run_console.txt`.

| gate | status | one-line |
|---|---|---|
| E environment | PASS | `python` (`D:\Anaconda3`, 3.11.13) runs everything; `D:\moringa-venv` runs the encoder only |
| T test suite | PASS | pytest executes 375/375; `unittest discover` executes 186 |
| D data + labels | FAIL | every number reproduces; the registered endpoint is unusable (D1) |
| S split | PASS | 280 proteins → 253 sequence units; order-independent; no unit straddles a fold |
| P representation | PASS | 280 × 480, finite, bit-reproducible from a cold cache |
| B baseline | PASS | bit-identical reruns; folds an exact partition; control correctly undefined |
| L controls | PASS | permutation null matches theory; leakage positive control ρ = 1.000 |

The one FAIL is a **vocabulary defect, not a wrong label**, and it blocks dataset
registration rather than measurement. Every Stage 0 measurement passed.

## 2. What changed in this session

Three files under version control, all verified by the full suite (375 passed):

* `src/psbinder/datasplits.py` — `sequence_clusters` is now order independent. It was a
  genuine reproducibility defect: greedy clustering followed caller order, so the same
  dataset produced different folds depending on arrival order. The memoised path sorted
  internally for its cache key, which hid the bug. Membership is now a function of the
  sample set. Cluster *labels* are positional and carry no meaning.
* `src/psbinder/esm_worker.py` — `DEFAULT_HF_HOME` and the generated worker path were
  relative to the working directory. Run from a subdirectory they resolve to an empty
  store and the encoder silently re-downloads a second checkpoint copy. Both are now
  anchored to the repository root.
* `tests/test_calibration_and_data.py` — two regression tests for the clustering fix.

New, untracked:

* `tools/stage0_verify.py` — the gate harness. Runs are ~25 min (`S` dominates).
* `tools/stage0_stats.py` — prints the apparatus figures from `oof_predictions.json`.
* `tools/reconcile_imputation_stats.py` — reproduces escalation D3.
* `docs/STAGE0_VERIFICATION.md` — the report.
* `outputs/stage0/` — `report.json`, `run_console.txt`, `contrasts.json`,
  `resolved_sequences.json`, `oof_predictions.json`, `embedding_fingerprint.json`,
  `test_suite.txt`, plus two `_audit_rerun.txt` / `_env_probe.py` scratch files.

`README.md` has **not** yet been corrected: it still documents `unittest discover` (which
runs 50.4% of the suite while reporting `OK`) and still claims "94 offline tests". Fixing
it is backlog, not blocking.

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

`HEAD` = `c81b997`. Every gate was run twice and both runs agree exactly — same outcomes,
same pscorona workbook checksum, same embedding fingerprint, same permutation figures.
The second run executed against that commit with **no source file modified**; only a `.md`
provenance record and the harness's generated `_env_probe.py` differed. The evidence in
`outputs/stage0/` is therefore commit-pinned, and `docs/STAGE0_VERIFICATION.md` §Provenance
records the comparison.

## 5. Decisions a successor must not make alone

All four are stated in full in `docs/STAGE0_VERIFICATION.md`. In short:

1. **D1 (blocking)** — `corona_surface_response` is not in `registry.ENDPOINTS`, so no
   `DatasetSample` can carry the endpoint and the task cannot be registered. Distinct
   endpoint, or alias of `corona_enrichment`? Different scientific statements.
2. **D2** — the loader's `reliability` treats 45.8% of cells as certainly imputed against
   the audit's 19.9% headline. Is the valley the intended definition of "measured"?
3. **D3** — none of the 8 per-condition imputation shares in the provenance record
   reproduces as a condition-level mean. Regenerate the table, or withdraw the spreads.
4. **D4** — 11 protein groups are multi-accession and 3 span two species. Stage 0 takes the
   first non-contaminant accession; that is a label-semantics choice.
5. **Sign orientation** — `build_contrasts(100_N, 100_+)` returns
   `mean(neutral) − mean(amine)`, the negative of the registered Stage 1 label
   `Δ+ = Y(amine) − Y(neutral)`. Rank correlation is sign blind, so Stage 0 cannot detect a
   mistake here. **Freeze the orientation in code with a test before Stage 1.**

## 6. First concrete actions for the successor

1. Re-run `python tools/stage0_verify.py --gates E,D` and confirm D still reports the same
   single FAIL. Do not trust this document — trust a fresh run.
2. Get a decision on D1, then implement it and re-run gate D to green.
3. Freeze the Stage 1 configuration in a committed file: the two charge contrasts only,
   the fold-standardized ρ as the primary endpoint, the sequence-cluster split at identity
   0.70, seed 20240917, `alpha = 1.0`, and the permutation null. Include the sign
   convention as an assertion against `build_contrasts`.
4. Fix `README.md`'s test command to pytest and its stale test count. Cheap, and it is the
   command a new session will copy.
5. Only then run Stage 1 — and fix the meaningful-effect threshold **before** looking at
   the result.

## 7. Traps worth knowing

* **`python` ≠ `py -3`.** `py -3` resolves to `D:\python\python.exe`, which has no pytest
  and no scipy. Everything fails at import through it.
* **Rank correlation on pooled held-out predictions is invalid across folds with different
  scales.** For `Δ+` the naive and fold-standardized statistics have *opposite signs*
  (−0.087 against +0.356, per-fold all positive). Stage 1 must use the fold-standardized
  definition; the harness self-tests it in four cases and asserts the fold-constant control
  scores `undefined`.
* **The train-mean control is a real check, not decoration.** It is the reason the index
  permutation above was caught. Keep it.
* **36 of 280 UniProt accessions are inactive.** They are recovered from UniParc. A plain
  UniProt stream lookup silently returns 244 of 280 — do not "simplify" the resolution.
* **Stage 0 apparatus figures are not a Stage 1 result.** `docs/STAGE0_VERIFICATION.md`
  §"Apparatus figures" explains why they are reported and what they do not show.
